// Spatial indexes and kernels for the XYZ merge and the regular UV grid.
#include <memory>
#include <new>
#include <rocprim/block/block_radix_sort.hpp>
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

enum { leaf_size = 32, fit_threads = 128, fit_size = 512, fit_step = 8 };

static __device__ uint64_t interleave(uint32_t x) {
  uint64_t v = x;
  v = (v | v << 16) & 0x0000ffff0000ffffull;
  v = (v | v << 8) & 0x00ff00ff00ff00ffull;
  v = (v | v << 4) & 0x0f0f0f0f0f0f0f0full;
  v = (v | v << 2) & 0x3333333333333333ull;
  return (v | v << 1) & 0x5555555555555555ull;
}

static __global__ void index_uv(const float2 *uv, int n, uint64_t *keys, int *ids) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t x = (uint32_t)max(0, (int)(uv[i].x*16));
  uint32_t y = (uint32_t)max(0, (int)(uv[i].y*16));
  keys[i] = interleave(x) | (interleave(y) << 1);
  ids[i] = i;
}

static __global__ void uv_leaves(const float2 *uv, const int *ids, int n,
                                 float4 *bounds, int leaves) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= leaves) return;
  float4 box = make_float4(INFINITY, INFINITY, -INFINITY, -INFINITY);
  for (int j = i*leaf_size; j < min(n,(i+1)*leaf_size); ++j) {
    float2 p = uv[ids[j]];
    box = make_float4(fminf(box.x,p.x), fminf(box.y,p.y), fmaxf(box.z,p.x), fmaxf(box.w,p.y));
  }
  bounds[leaves+i] = box;
}

static __global__ void uv_level(float4 *bounds, int first) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= first) return;
  int i = j+first;
  float4 a = bounds[2*i], b = bounds[2*i+1];
  bounds[i] = make_float4(fminf(a.x,b.x), fminf(a.y,b.y), fmaxf(a.z,b.z), fmaxf(a.w,b.w));
}

static __device__ float box_distance(float2 p, float4 b) {
  float x = fmaxf(0.f,fmaxf(b.x-p.x,p.x-b.z)), y = fmaxf(0.f,fmaxf(b.y-p.y,p.y-b.w));
  return x*x+y*y;
}

static __device__ float uv_distance(float2 p, float2 q) {
  float x = p.x-q.x, y = p.y-q.y;
  return x*x+y*y;
}

struct UVIndex {
  const float2 *uv;
  const int *ids;
  const float4 *bounds;
  int n, leaves;

  __device__ void descend(float2 p, int node, int *stack, int &size) const {
    int a = 2*node, b = a+1;
    if (box_distance(p,bounds[a]) > box_distance(p,bounds[b])) {
      int swap = a;
      a = b;
      b = swap;
    }
    stack[size++] = b;
    stack[size++] = a;
  }
};

static __global__ void grid_support(UVIndex index, const int *owners, int h, int w,
                                   float radius, uint8_t *valid, int *owner) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h*w) return;
  float2 p = make_float2(i%w,i/w);
  int nearest = -1, size = 1, stack[32] = {1};
  float best = radius*radius;
  while (size) {
    int node = stack[--size];
    if (box_distance(p,index.bounds[node]) > best) continue;
    if (node < index.leaves) {
      index.descend(p,node,stack,size);
      continue;
    }
    int first = (node-index.leaves)*leaf_size;
    for (int j = first; j < min(index.n,first+leaf_size); ++j) {
      int id = index.ids[j];
      float d = uv_distance(p,index.uv[id]);
      if (d < best || (d == best && (nearest < 0 || id < nearest))) {
        nearest = id;
        best = d;
      }
    }
  }
  valid[i] = nearest >= 0;
  owner[i] = nearest < 0 ? -1 : owners[nearest];
}

struct FitSums {
  float v[24] = {};
  __device__ FitSums operator+(const FitSums &other) const {
    FitSums result;
    for (int j = 0; j < 24; ++j) result.v[j] = v[j]+other.v[j];
    return result;
  }
};

static __global__ void fit_uv(UVIndex index, const float3 *xyz, const float3 *normals,
                             int width, int nodes, float *fits) {
  int i = blockIdx.x, lane = threadIdx.x;
  if (i >= nodes) return;
  float2 p = make_float2((i%width-1)*fit_step, (i/width-1)*fit_step);
  using Sort = rocprim::block_radix_sort<uint64_t, fit_threads, 8>;
  using Reduce = rocprim::block_reduce<FitSums, fit_threads>;
  __shared__ typename Sort::storage_type sort_storage;
  __shared__ typename Reduce::storage_type reduce_storage;
  __shared__ int candidates[fit_size], count, size, stack[32];
  __shared__ uint64_t best[fit_size];
  __shared__ float limit;
  int k = min(fit_size,index.n);
  for (int j = lane; j < fit_size; j += fit_threads) best[j] = UINT64_MAX;
  if (!lane) {
    size = 1;
    stack[0] = 1;
    limit = INFINITY;
  }
  __syncthreads();

  // Retain only the nearest k after each batch of Morton leaves. Bounding
  // boxes prune all branches farther than the current kth point.
  while (true) {
    if (!lane) {
      count = 0;
      while (size && count <= fit_size-leaf_size) {
        int node = stack[--size];
        if (box_distance(p,index.bounds[node]) > limit) continue;
        if (node < index.leaves) {
          index.descend(p,node,stack,size);
          continue;
        }
        int first = (node-index.leaves)*leaf_size;
        for (int j = first; j < min(index.n,first+leaf_size); ++j)
          candidates[count++] = index.ids[j];
      }
    }
    __syncthreads();
    if (!count) break;
    uint64_t keys[8];
    for (int j = 0; j < 8; ++j) {
      int pos = lane*8+j;
      if (pos < fit_size) keys[j] = best[pos];
      else if (pos-fit_size < count) {
        int id = candidates[pos-fit_size];
        uint32_t distance = __float_as_uint(uv_distance(p,index.uv[id]));
        keys[j] = ((uint64_t)distance << 32) | (uint32_t)id;
      } else keys[j] = UINT64_MAX;
    }
    __syncthreads();
    Sort().sort(keys,sort_storage);
    for (int j = 0; j < 8 && lane*8+j < fit_size; ++j) best[lane*8+j] = keys[j];
    __syncthreads();
    if (!lane && best[k-1] != UINT64_MAX)
      limit = __uint_as_float((uint32_t)(best[k-1] >> 32));
    __syncthreads();
  }

  int nearest = (uint32_t)best[0];
  float3 origin = xyz[nearest];
  if (__uint_as_float((uint32_t)(best[0] >> 32)) > 16*fit_step*fit_step)
    p = index.uv[nearest];
  FitSums sums;
  for (int j = lane; j < k; j += fit_threads) {
    int id = (uint32_t)best[j];
    float2 q = index.uv[id];
    float x = q.x-p.x, y = q.y-p.y;
    float weight = expf(-(x*x+y*y)/(2*fit_step*fit_step));
    float3 delta = difference(xyz[id],origin), n = normals[id];
    float values[] = {delta.x,delta.y,delta.z,n.x,n.y,n.z};
    sums.v[0] += weight;
    sums.v[1] += weight*x;
    sums.v[2] += weight*y;
    sums.v[3] += weight*x*x;
    sums.v[4] += weight*x*y;
    sums.v[5] += weight*y*y;
    for (int c = 0; c < 6; ++c) {
      sums.v[6+3*c] += weight*values[c];
      sums.v[7+3*c] += weight*x*values[c];
      sums.v[8+3*c] += weight*y*values[c];
    }
  }
  Reduce().reduce(sums,sums,reduce_storage,rocprim::plus<FitSums>());
  if (lane) return;
  float a = sums.v[3]+0.1f, b = sums.v[4], c = sums.v[5]+0.1f;
  float wx = sums.v[1], wy = sums.v[2];
  float det = a*c-b*b;
  float x = (c*wx-b*wy)/det, y = (a*wy-b*wx)/det;
  float denominator = sums.v[0]-x*wx-y*wy;
  float offset[] = {origin.x,origin.y,origin.z,0,0,0};
  for (int channel = 0; channel < 6; ++channel) {
    float *s = sums.v+6+3*channel;
    fits[i*6+channel] = offset[channel]+(s[0]-x*s[1]-y*s[2])/denominator;
  }
}

// Separable cubic B-spline prefilter with mirror boundary conditions.
static __global__ void spline_factors(float *factors, int length) {
  float factor = 0.5f;
  for (int j = 0; j < length-1; ++j) {
    factors[j] = factor;
    factor = 1/(4-factor);
  }
}

static __global__ void spline_filter(float *data, int lines, int length, int line_stride,
                                    int sample_stride, const float *factors) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= 6*lines) return;
  float *p = data+(i/6)*line_stride+i%6;
  p[0] *= 1.5f;
  for (int j = 1; j < length; ++j) {
    float lower = j == length-1 ? 2.f : 1.f;
    p[j*sample_stride] = (6*p[j*sample_stride]-lower*p[(j-1)*sample_stride]) /
                         (4-lower*factors[j-1]);
  }
  for (int j = length-2; j >= 0; --j)
    p[j*sample_stride] -= factors[j]*p[(j+1)*sample_stride];
}

static __device__ float spline_weight(float d) {
  d = fabsf(d);
  if (d < 1) return (4-6*d*d+3*d*d*d)/6;
  d = fmaxf(0.f,2-d);
  return d*d*d/6;
}

static __global__ void interpolate_uv(const float *fits, int cw, int h, int w,
                                      float3 *xyz, float3 *normals) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= h*w) return;
  float u = 1.f+(i%w)/(float)fit_step, v = 1.f+(i/w)/(float)fit_step;
  int x = (int)u-1, y = (int)v-1;
  float out[6] = {};
  for (int dy = 0; dy < 4; ++dy)
    for (int dx = 0; dx < 4; ++dx) {
      float weight = spline_weight(u-x-dx)*spline_weight(v-y-dy);
      // The last padding node can have zero weight at an exact grid site.
      if (weight == 0) continue;
      const float *p = fits+6*((y+dy)*cw+x+dx);
      for (int c = 0; c < 6; ++c) out[c] += weight*p[c];
    }
  xyz[i] = make_float3(out[0],out[1],out[2]);
  float3 n = make_float3(out[3],out[4],out[5]);
  float norm = rsqrtf(fmaxf(1e-16f,inner(n,n)));
  normals[i] = make_float3(n.x*norm,n.y*norm,n.z*norm);
}

extern "C" int stitch_grid(const float *uv, const float *xyz, const float *normals,
                            const int *owners, int n, int h, int w, float support,
                            float *grid, float *normal_grid, uint8_t *valid, int *owner) {
  if (n < 1 || h < 1 || w < 1 || (int64_t)h*w > INT32_MAX || support <= 0)
    return hipErrorInvalidValue;
  int pixels = h*w, leaves = 1;
  while (leaves < (n-1)/leaf_size+1) leaves *= 2;
  int ch = (h-1)/fit_step+4, cw = (w-1)/fit_step+4;
  Buffer<float2> uv_gpu;
  Buffer<float3> xyz_gpu, normals_gpu, grid_gpu, directions;
  Buffer<int> sources, ownership;
  Buffer<float4> bounds;
  Buffer<uint8_t> mask;
  Buffer<float> fits, factors;
  SortedCells<uint64_t> cells;
  HIP_CHECK(uv_gpu.upload((const float2 *)uv,n));
  {
    Buffer<uint64_t> keys;
    Buffer<int> ids;
    HIP_CHECK(keys.allocate(n));
    HIP_CHECK(ids.allocate(n));
    index_uv<<<(n-1)/256+1,256>>>(uv_gpu.ptr,n,keys.ptr,ids.ptr);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(cells.sort(keys.ptr,ids.ptr,n,64));
    HIP_CHECK(hipDeviceSynchronize());
  }
  HIP_CHECK(bounds.allocate(2ull*leaves));
  uv_leaves<<<(leaves-1)/256+1,256>>>(uv_gpu.ptr,cells.ids.ptr,n,bounds.ptr,leaves);
  for (int first = leaves/2; first; first /= 2)
    uv_level<<<(first-1)/256+1,256>>>(bounds.ptr,first);
  HIP_CHECK(hipGetLastError());
  UVIndex index{uv_gpu.ptr,cells.ids.ptr,bounds.ptr,n,leaves};
  HIP_CHECK(sources.upload(owners,n));
  HIP_CHECK(mask.allocate(pixels));
  HIP_CHECK(ownership.allocate(pixels));
  grid_support<<<(pixels-1)/256+1,256>>>(index,sources.ptr,h,w,support,mask.ptr,ownership.ptr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(xyz_gpu.upload((const float3 *)xyz,n));
  HIP_CHECK(normals_gpu.upload((const float3 *)normals,n));
  HIP_CHECK(fits.allocate(6ull*ch*cw));
  fit_uv<<<ch*cw,fit_threads>>>(index,xyz_gpu.ptr,normals_gpu.ptr,cw,ch*cw,fits.ptr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(factors.allocate(max(ch,cw)));
  spline_factors<<<1,1>>>(factors.ptr,cw);
  spline_filter<<<(6*ch-1)/128+1,128>>>(fits.ptr,ch,cw,6*cw,6,factors.ptr);
  spline_factors<<<1,1>>>(factors.ptr,ch);
  spline_filter<<<(6*cw-1)/128+1,128>>>(fits.ptr,cw,ch,6,6*cw,factors.ptr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(grid_gpu.allocate(pixels));
  HIP_CHECK(directions.allocate(pixels));
  interpolate_uv<<<(pixels-1)/256+1,256>>>(fits.ptr,cw,h,w,grid_gpu.ptr,directions.ptr);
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
