// Spatial indexes and kernels for the XYZ merge and the regular UV grid.
#include <memory>
#include <new>
#include <rocprim/block/block_reduce.hpp>
#include <rocprim/device/device_radix_sort.hpp>

template <typename Key> struct SortedCells {
  Buffer<Key> keys;
  Buffer<int> ids;

  hipError_t sort(const Key *input, const int *indices, int count, int bits) {
    size_t bytes = 0;
    Buffer<uint8_t> temp;
    HIP_CHECK(keys.allocate(count));
    HIP_CHECK(ids.allocate(count));
    HIP_CHECK(rocprim::radix_sort_pairs(nullptr, bytes, input, keys.ptr, indices,
                                       ids.ptr, count, 0, bits));
    HIP_CHECK(temp.allocate(bytes));
    return rocprim::radix_sort_pairs(temp.ptr, bytes, input, keys.ptr, indices,
                                     ids.ptr, count, 0, bits);
  }
};

static __device__ int64_t xyz_key(float3 p, float cell) {
  return cell_key((int)floorf(p.x/cell), (int)floorf(p.y/cell), (int)floorf(p.z/cell));
}

static __global__ void index_xyz(const float3 *xyz, const uint8_t *valid,
                                 int h, int w, float cell, int64_t *keys, int *ids) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h*w) return;
  bool use = !valid || (i/w+1 < h && i%w+1 < w && valid[i] && valid[i+1] &&
                        valid[i+w] && valid[i+w+1]);
  keys[i] = use ? xyz_key(xyz[i], cell) : INT64_MAX;
  ids[i] = i;
}

struct XYZIndex {
  Buffer<float3> xyz;
  SortedCells<int64_t> cells;
  int count = 0, width = 0;
  float cell = 0;

  hipError_t build(const float *points, const uint8_t *valid, int h, int w, float size) {
    count = h*w;
    width = w;
    cell = size;
    Buffer<uint8_t> mask;
    Buffer<int64_t> keys;
    Buffer<int> ids;
    HIP_CHECK(xyz.upload((const float3 *)points, count));
    if (valid) HIP_CHECK(mask.upload(valid, count));
    HIP_CHECK(keys.allocate(count));
    HIP_CHECK(ids.allocate(count));
    index_xyz<<<(count-1)/256+1,256>>>(xyz.ptr, mask.ptr, h, w, cell, keys.ptr, ids.ptr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(cells.sort(keys.ptr, ids.ptr, count, 63));
    return hipDeviceSynchronize();
  }
};

extern "C" int stitch_surface_index(const float *xyz, const uint8_t *mask, int h, int w,
                                     float cell, void **handle) {
  if (h < 2 || w < 2 || (int64_t)h*w > INT32_MAX || cell <= 0)
    return hipErrorInvalidValue;
  std::unique_ptr<XYZIndex> index(new (std::nothrow) XYZIndex);
  if (!index) return hipErrorOutOfMemory;
  HIP_CHECK(index->build(xyz, mask, h, w, cell));
  *handle = index.release();
  return hipSuccess;
}

extern "C" void stitch_surface_free(void *handle) { delete (XYZIndex *)handle; }

extern "C" int stitch_surface_query(const void *handle, const float *query, int n,
                                     float radius, float *result) {
  const auto &index = *(const XYZIndex *)handle;
  if (n <= 0 || radius <= 0 || radius > index.cell) return hipErrorInvalidValue;
  Buffer<float3> q;
  Buffer<float> out;
  HIP_CHECK(q.upload((const float3 *)query, n));
  HIP_CHECK(out.allocate(7ull*n));
  match_surface<<<(n-1)/256+1,256>>>(index.xyz.ptr, index.cells.keys.ptr,
      index.cells.ids.ptr, index.count, index.width, q.ptr, n, radius, index.cell, out.ptr);
  HIP_CHECK(hipGetLastError());
  return out.download(result, 7ull*n);
}

struct XYZNeighbors {
  const int64_t *keys;
  const int *ids;
  int count;

  __device__ int begin(int x, int y, int z) const {
    int64_t key = cell_key(x,y,z);
    int lo = 0, hi = count;
    while (lo < hi) {
      int mid = lo+(hi-lo)/2;
      if (keys[mid] < key) lo = mid+1;
      else hi = mid;
    }
    return lo;
  }

  template <typename Visit> __device__ void visit(float3 p, float cell, Visit apply) const {
    int cx = (int)floorf(p.x/cell), cy = (int)floorf(p.y/cell), cz = (int)floorf(p.z/cell);
    for (int x = cx-1; x <= cx+1; ++x)
      for (int y = cy-1; y <= cy+1; ++y)
        for (int z = cz-1; z <= cz+1; ++z) {
          int64_t key = cell_key(x,y,z);
          for (int j = begin(x,y,z); j < count && keys[j] == key; ++j)
            if (!apply(ids[j])) return;
        }
  }
};

static __device__ double distance_squared(float3 a, float3 b) {
  double x = (double)a.x-b.x, y = (double)a.y-b.y, z = (double)a.z-b.z;
  return x*x+y*y+z*z;
}

static __global__ void nearest_rim(const float3 *left, int n, const float3 *right,
                                   XYZNeighbors cells, float radius, int *nearest, double *distance,
                                   double3 low, double3 high) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float3 p = left[i];
  double best = (double)radius*radius;
  int id = -1;
  cells.visit(p, radius, [&](int j) {
    float3 q = right[j];
    if (!(q.x >= low.x && q.y >= low.y && q.z >= low.z &&
          q.x <= high.x && q.y <= high.y && q.z <= high.z)) return true;
    double d = distance_squared(p,q);
    if (d < best || (d == best && (id < 0 || j < id))) {
      best = d;
      id = j;
    }
    return true;
  });
  nearest[i] = id;
  distance[i] = id < 0 ? INFINITY : sqrt(best);
}

static int query_rim(const XYZIndex &index, const float *left, int nl, int *nearest,
                     double *distance, double3 low, double3 high) {
  Buffer<float3> query;
  Buffer<int> ids;
  Buffer<double> distances;
  HIP_CHECK(query.upload((const float3 *)left, nl));
  HIP_CHECK(ids.allocate(nl));
  HIP_CHECK(distances.allocate(nl));
  XYZNeighbors cells{index.cells.keys.ptr, index.cells.ids.ptr, index.count};
  nearest_rim<<<(nl-1)/256+1,256>>>(query.ptr,nl,index.xyz.ptr,cells,index.cell,
                                    ids.ptr,distances.ptr,low,high);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(ids.download(nearest, nl));
  return distances.download(distance, nl);
}

extern "C" int stitch_nearest_rim(const float *left, int nl, const float *right, int nr,
                                  float radius, int *nearest, double *distance) {
  if (nl < 1 || nr < 1 || radius <= 0) return hipErrorInvalidValue;
  XYZIndex index;
  HIP_CHECK(index.build(right,nullptr,1,nr,radius));
  return query_rim(index,left,nl,nearest,distance,{-INFINITY,-INFINITY,-INFINITY},
                                                {INFINITY,INFINITY,INFINITY});
}

extern "C" int stitch_rim_index(const float *points, int count, float radius, void **handle) {
  if (count < 1 || radius <= 0 || !handle) return hipErrorInvalidValue;
  std::unique_ptr<XYZIndex> index(new (std::nothrow) XYZIndex);
  if (!index) return hipErrorOutOfMemory;
  HIP_CHECK(index->build(points,nullptr,1,count,radius));
  *handle = index.release();
  return hipSuccess;
}

extern "C" int stitch_rim_query(const void *handle, const float *left, int count,
                               const double *low, const double *high, int *nearest,
                               double *distance) {
  if (!handle || count < 1) return hipErrorInvalidValue;
  return query_rim(*(const XYZIndex *)handle,left,count,nearest,distance,
                   {low[0],low[1],low[2]},{high[0],high[1],high[2]});
}

// Parallel priority rounds reproduce greedy clearance order. Only retained
// winners may remove a neighbor, and points from the same chart never compete.
enum { pending = 0, retained = 1, removed = 2 };

static __global__ void deduplicate(const float3 *xyz, const int *owner,
                                  const int *clearance, XYZNeighbors cells,
                                  float radius, const uint8_t *current,
                                  uint8_t *next, int *remaining) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells.count) return;
  uint8_t state = current[i];
  if (state == pending) {
    float3 p = xyz[i];
    int priority = clearance[i];
    state = retained;
    cells.visit(p, radius, [&](int j) {
      if (owner[i] == owner[j] || current[j] == removed ||
          clearance[j] < priority || (clearance[j] == priority && j > i))
        return true;
      if (distance_squared(p, xyz[j]) > (double)radius*radius) return true;
      if (current[j] == retained) {
        state = removed;
        return false;
      }
      state = pending;
      return true;
    });
  }
  next[i] = state;
  unsigned count = __popcll(__ballot(state == pending));
  if (threadIdx.x % warpSize == 0 && count) atomicAdd(remaining, count);
}

extern "C" int stitch_deduplicate(const float *xyz, const int *owner, const int *clearance,
                                  int count, float radius, uint8_t *keep) {
  if (count < 1 || radius <= 0) return hipErrorInvalidValue;
  XYZIndex index;
  Buffer<int> source, remaining, priority;
  Buffer<uint8_t> states[2];
  HIP_CHECK(index.build(xyz, nullptr, 1, count, radius));
  HIP_CHECK(source.upload(owner, count));
  HIP_CHECK(priority.upload(clearance, count));
  HIP_CHECK(remaining.allocate(1));
  for (auto &state : states) HIP_CHECK(state.allocate(count));
  uint8_t *current = states[0].ptr, *next = states[1].ptr;
  HIP_CHECK(hipMemset(current, pending, count));
  XYZNeighbors cells{index.cells.keys.ptr, index.cells.ids.ptr, count};
  int left;
  do {
    HIP_CHECK(hipMemsetAsync(remaining.ptr, 0, sizeof(int)));
    deduplicate<<<(count-1)/256+1,256>>>(index.xyz.ptr, source.ptr, priority.ptr,
                                         cells, radius, current, next, remaining.ptr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(remaining.download(&left, 1));
    std::swap(current, next);
  } while (left);
  return hipMemcpy(keep, current, count, hipMemcpyDeviceToHost);
}

enum { fit_step = 8, fit_threads = 128 };

using CoverageKey = unsigned long long;
constexpr CoverageKey no_sample = ~CoverageKey{0};

// Bin samples for the coarse Gaussian fits and splat exact nearest-source
// coverage at full resolution. The sample ID breaks distance ties.
static __global__ void bin_uv(const float2 *uv, int n, int h, int w, int bins_w,
                              float support, uint32_t *keys, int *ids, CoverageKey *coverage) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float2 p = uv[i];
  keys[i] = min(h-1,max(0,(int)p.y))/fit_step*bins_w + min(w-1,max(0,(int)p.x))/fit_step;
  ids[i] = i;
  for (int y = max(0,(int)ceilf(p.y-support)); y <= min(h-1,(int)floorf(p.y+support)); ++y)
    for (int x = max(0,(int)ceilf(p.x-support)); x <= min(w-1,(int)floorf(p.x+support)); ++x) {
      float dx = p.x-x, dy = p.y-y;
      float d = dx*dx+dy*dy;
      if (d <= support*support)
        atomicMin(coverage+y*w+x, (CoverageKey{__float_as_uint(d)} << 32) | (uint32_t)i);
    }
}

static __global__ void uv_bin_ranges(const uint32_t *keys, int n, int2 *ranges) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t bin = keys[i];
  if (!i || keys[i-1] != bin) ranges[bin].x = i;
  if (i == n-1 || keys[i+1] != bin) ranges[bin].y = i+1;
}

struct FitSums {
  float v[18] = {};
  __device__ FitSums operator+(const FitSums &other) const {
    FitSums result;
    for (int j = 0; j < 18; ++j) result.v[j] = v[j]+other.v[j];
    return result;
  }
};

struct UVFit {
  float3 xyz, du, dv, normal;
  bool supported;
};

// Each point contributes a Gaussian to the nearby control nodes. Accumulate
// by bin to avoid contention on the weighted affine fit's moments.
static __global__ void fit_uv(const float2 *uv, const int *ids, const int2 *ranges,
                             const float3 *xyz, const float3 *normals,
                             int bins_h, int bins_w, int control_w, UVFit *fits) {
  int node = blockIdx.x, lane = threadIdx.x;
  int col = node%control_w-1, row = node/control_w-1;
  float2 p = make_float2(col*fit_step,row*fit_step);
  using Reduce = rocprim::block_reduce<FitSums, fit_threads>;
  __shared__ typename Reduce::storage_type storage;
  // A shared local origin avoids cancellation in the position moments.
  __shared__ float3 origin;
  __shared__ bool supported;
  if (!lane) {
    supported = false;
    int best = INT32_MAX;
    for (int y = max(0,row-2); y <= min(bins_h-1,row+1); ++y)
      for (int x = max(0,col-2); x <= min(bins_w-1,col+1); ++x) {
        int2 r = ranges[y*bins_w+x];
        int distance = (x-col)*(x-col)+(y-row)*(y-row);
        if (r.x < r.y && distance < best) {
          best = distance;
          origin = xyz[ids[r.x]];
          supported = true;
        }
      }
  }
  __syncthreads();
  if (!supported) {
    if (!lane) fits[node] = {};
    return;
  }

  FitSums sums;
  for (int y = max(0,row-2); y <= min(bins_h-1,row+1); ++y)
    for (int x = max(0,col-2); x <= min(bins_w-1,col+1); ++x) {
      int2 r = ranges[y*bins_w+x];
      for (int j = r.x+lane; j < r.y; j += fit_threads) {
        int id = ids[j];
        float u = (uv[id].x-p.x)/fit_step, v = (uv[id].y-p.y)/fit_step;
        float d = u*u+v*v;
        if (d >= 4) continue;
        // Taper to zero at the cutoff to keep changes in bin membership smooth.
        float taper = 1-d*0.25f;
        float weight = expf(-0.5f*d)*taper*taper;
        float3 delta = difference(xyz[id],origin), n = normals[id];
        float values[] = {delta.x,delta.y,delta.z};
        sums.v[0] += weight;
        sums.v[1] += weight*u;
        sums.v[2] += weight*v;
        sums.v[3] += weight*u*u;
        sums.v[4] += weight*u*v;
        sums.v[5] += weight*v*v;
        for (int c = 0; c < 3; ++c) {
          sums.v[6+3*c] += weight*values[c];
          sums.v[7+3*c] += weight*u*values[c];
          sums.v[8+3*c] += weight*v*values[c];
        }
        sums.v[15] += weight*n.x;
        sums.v[16] += weight*n.y;
        sums.v[17] += weight*n.z;
      }
    }
  Reduce().reduce(sums,sums,storage,rocprim::plus<FitSums>());
  if (lane) return;
  float weight = sums.v[0];
  if (weight <= 1e-8f) {
    fits[node] = {};
    return;
  }
  float u = sums.v[1]/weight, v = sums.v[2]/weight;
  float a = fmaxf(0.f,sums.v[3]/weight-u*u)+1e-4f;
  float b = sums.v[4]/weight-u*v;
  float c = fmaxf(0.f,sums.v[5]/weight-v*v)+1e-4f;
  float det = fmaxf(1e-8f,a*c-b*b);
  float pos[] = {origin.x,origin.y,origin.z};
  float du[3], dv[3];
  for (int k = 0; k < 3; ++k) {
    const float *s = sums.v+6+3*k;
    float mean = s[0]/weight;
    float ux = s[1]/weight-u*mean, vx = s[2]/weight-v*mean;
    du[k] = (c*ux-b*vx)/det;
    dv[k] = (a*vx-b*ux)/det;
    pos[k] += mean-u*du[k]-v*dv[k];
  }
  fits[node] = {make_float3(pos[0],pos[1],pos[2]), make_float3(du[0],du[1],du[2]),
                make_float3(dv[0],dv[1],dv[2]), make_float3(sums.v[15]/weight,
                sums.v[16]/weight,sums.v[17]/weight), true};
}

static __device__ float blend_weight(float d) {
  d = fabsf(d);
  if (d < 1) return (4-6*d*d+3*d*d*d)/6;
  d = fmaxf(0.f,2-d);
  return d*d*d/6;
}

static __global__ void interpolate_uv(const UVFit *fits, int cw, int h, int w,
                                     const CoverageKey *coverage, const int *owners,
                                     float3 *xyz, float3 *normals, uint8_t *valid, int *owner) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h*w) return;
  CoverageKey key = coverage[i];
  valid[i] = key != no_sample;
  owner[i] = valid[i] ? owners[(uint32_t)key] : -1;
  float3 p = {}, n = {};
  if (valid[i]) {
    float u = 1.f+(i%w)/(float)fit_step, v = 1.f+(i/w)/(float)fit_step;
    int x = (int)u-1, y = (int)v-1;
    float total = 0;
    for (int dy = 0; dy < 4; ++dy)
      for (int dx = 0; dx < 4; ++dx) {
        float s = u-x-dx, t = v-y-dy;
        float weight = blend_weight(s)*blend_weight(t);
        if (weight == 0) continue;
        UVFit fit = fits[(y+dy)*cw+x+dx];
        if (!fit.supported) continue;
        p.x += weight*(fit.xyz.x+s*fit.du.x+t*fit.dv.x);
        p.y += weight*(fit.xyz.y+s*fit.du.y+t*fit.dv.y);
        p.z += weight*(fit.xyz.z+s*fit.du.z+t*fit.dv.z);
        n.x += weight*fit.normal.x;
        n.y += weight*fit.normal.y;
        n.z += weight*fit.normal.z;
        total += weight;
      }
    if (total > 0) {
      p = make_float3(p.x/total,p.y/total,p.z/total);
      float inv = rsqrtf(fmaxf(1e-16f,inner(n,n)));
      n = make_float3(n.x*inv,n.y*inv,n.z*inv);
    } else {
      valid[i] = 0;
      owner[i] = -1;
    }
  }
  xyz[i] = p;
  normals[i] = n;
}

extern "C" int stitch_grid(const float *uv, const float *xyz, const float *normals,
                            const int *owners, int n, int h, int w, float support,
                            float *grid, float *normal_grid, uint8_t *valid, int *owner) {
  if (n < 1 || h < 1 || w < 1 || (int64_t)h*w > INT32_MAX || !isfinite(support) || support <= 0)
    return hipErrorInvalidValue;
  int pixels = h*w, point_blocks = (n-1)/256+1, pixel_blocks = (pixels-1)/256+1;
  int bh = (h-1)/fit_step+1, bw = (w-1)/fit_step+1, ch = bh+3, cw = bw+3;
  int bits = 1;
  for (int bin = bh*bw-1; bin > 1; bin >>= 1) ++bits;
  Buffer<CoverageKey> coverage;
  Buffer<UVFit> fits;
  HIP_CHECK(coverage.allocate(pixels));
  HIP_CHECK(hipMemsetAsync(coverage.ptr, 0xff, pixels*sizeof(CoverageKey)));
  HIP_CHECK(fits.allocate(ch*cw));
  {
    Buffer<float2> uv_gpu;
    Buffer<float3> xyz_gpu, normals_gpu;
    Buffer<uint32_t> keys;
    Buffer<int> ids;
    Buffer<int2> ranges;
    SortedCells<uint32_t> cells;
    HIP_CHECK(uv_gpu.upload((const float2 *)uv,n));
    HIP_CHECK(xyz_gpu.upload((const float3 *)xyz,n));
    HIP_CHECK(normals_gpu.upload((const float3 *)normals,n));
    HIP_CHECK(keys.allocate(n));
    HIP_CHECK(ids.allocate(n));
    HIP_CHECK(ranges.allocate(bh*bw));
    HIP_CHECK(hipMemsetAsync(ranges.ptr, 0, bh*bw*sizeof(int2)));
    bin_uv<<<point_blocks,256>>>(uv_gpu.ptr,n,h,w,bw,support,keys.ptr,ids.ptr,coverage.ptr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(cells.sort(keys.ptr,ids.ptr,n,bits));
    uv_bin_ranges<<<point_blocks,256>>>(cells.keys.ptr,n,ranges.ptr);
    HIP_CHECK(hipGetLastError());
    fit_uv<<<ch*cw,fit_threads>>>(uv_gpu.ptr,cells.ids.ptr,ranges.ptr,xyz_gpu.ptr,
                                 normals_gpu.ptr,bh,bw,cw,fits.ptr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
  }
  Buffer<int> sources, ownership;
  Buffer<float3> grid_gpu, directions;
  Buffer<uint8_t> mask;
  HIP_CHECK(sources.upload(owners,n));
  HIP_CHECK(ownership.allocate(pixels));
  HIP_CHECK(grid_gpu.allocate(pixels));
  HIP_CHECK(directions.allocate(pixels));
  HIP_CHECK(mask.allocate(pixels));
  interpolate_uv<<<pixel_blocks,256>>>(fits.ptr,cw,h,w,coverage.ptr,sources.ptr,
                                       grid_gpu.ptr,directions.ptr,mask.ptr,ownership.ptr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(grid_gpu.download((float3 *)grid,pixels));
  HIP_CHECK(directions.download((float3 *)normal_grid,pixels));
  HIP_CHECK(mask.download(valid,pixels));
  return ownership.download(owner,pixels);
}

static __device__ void quad_areas(const float3 *xyz, const uint8_t *mask, int w,
                                  int a, float3 &first, float3 &second) {
  if (!(mask[a] && mask[a+1] && mask[a+w] && mask[a+w+1])) return;
  float3 diagonal = difference(xyz[a+w+1],xyz[a]);
  first = area_vector(difference(xyz[a+1],xyz[a]),diagonal);
  second = area_vector(diagonal,difference(xyz[a+w],xyz[a]));
}

static __device__ float3 sum_vector(float3 a, float3 b) {
  return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);
}

static __global__ void quad_vertex_normals(const float3 *xyz, const uint8_t *mask,
                                           int h, int w, float3 *out) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= h*w || !mask[i]) return;
  int y = i/w, x = i%w;
  float3 n = {};
  if (x > 0 && y > 0) {
    float3 a = {}, b = {};
    quad_areas(xyz,mask,w,i-w-1,a,b);
    n = sum_vector(a,b);
  }
  if (x+1 < w && y > 0) {
    float3 a = {}, b = {};
    quad_areas(xyz,mask,w,i-w,a,b);
    n = sum_vector(n,b);
  }
  if (x+1 < w && y+1 < h) {
    float3 a = {}, b = {};
    quad_areas(xyz,mask,w,i,a,b);
    n = sum_vector(n,sum_vector(a,b));
  }
  if (x > 0 && y+1 < h) {
    float3 a = {}, b = {};
    quad_areas(xyz,mask,w,i-1,a,b);
    n = sum_vector(n,a);
  }
  out[i] = n;
}

static __global__ void selected_normals(const float3 *normals, const uint8_t *mask,
                                        int h, int w, const int *ids, int count,
                                        float3 *out) {
  int j = blockIdx.x*blockDim.x+threadIdx.x;
  if (j >= count) return;
  int i = ids ? ids[j] : j;
  float3 n = {};
  if (mask[i]) {
    n = normals[i];
    if (inner(n,n) < 1e-16f) {
      // Incomplete rim quads borrow the closest oriented vertex in UV.
      int x = i%w, y = i/w, best = INT32_MAX, chosen = -1;
      auto visit = [&](int xx, int yy) {
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) return;
        int k = yy*w+xx;
        if (!mask[k] || inner(normals[k],normals[k]) < 1e-16f) return;
        int d = (xx-x)*(xx-x)+(yy-y)*(yy-y);
        if (d < best || (d == best && (xx < chosen%w || (xx == chosen%w && yy < chosen/w)))) {
          best = d;
          chosen = k;
        }
      };
      int last = max(max(x,w-1-x),max(y,h-1-y));
      for (int r = 1; r <= last && (int64_t)r*r <= best; ++r) {
        for (int offset = -r; offset <= r; ++offset) {
          visit(x+offset,y-r);
          visit(x+offset,y+r);
        }
        for (int offset = 1-r; offset < r; ++offset) {
          visit(x-r,y+offset);
          visit(x+r,y+offset);
        }
      }
      if (chosen >= 0) n = normals[chosen];
    }
    float inv = rsqrtf(fmaxf(1e-16f,inner(n,n)));
    n = make_float3(n.x*inv,n.y*inv,n.z*inv);
  }
  out[j] = n;
}

extern "C" int stitch_vertex_normals(const float *xyz, const uint8_t *valid, int h, int w,
                                      const int *ids, int count, float *normals) {
  if (h < 1 || w < 1 || (int64_t)h*w > INT32_MAX || count < 1 || count > h*w ||
      (!ids && count != h*w))
    return hipErrorInvalidValue;
  Buffer<float3> points, area, out;
  Buffer<int> selected;
  Buffer<uint8_t> mask;
  HIP_CHECK(points.upload((const float3 *)xyz, (size_t)h*w));
  HIP_CHECK(mask.upload(valid, (size_t)h*w));
  if (ids) HIP_CHECK(selected.upload(ids,count));
  HIP_CHECK(area.allocate((size_t)h*w));
  HIP_CHECK(out.allocate(count));
  quad_vertex_normals<<<(h*w-1)/256+1,256>>>(points.ptr,mask.ptr,h,w,area.ptr);
  HIP_CHECK(hipGetLastError());
  selected_normals<<<(count-1)/256+1,256>>>(area.ptr,mask.ptr,h,w,selected.ptr,count,out.ptr);
  HIP_CHECK(hipGetLastError());
  return out.download((float3 *)normals,count);
}
