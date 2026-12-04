#include "hip_stitch.h"
#include <hip/hip_runtime.h>
#include <math.h>

#define HIP_CHECK(call) do { hipError_t status = (call); if (status != hipSuccess) return status; } while (0)

template <typename T> struct Buffer {
  T *ptr = nullptr;
  ~Buffer() { if (ptr) (void)hipFree(ptr); }
  hipError_t allocate(size_t n) { return hipMalloc(&ptr, n * sizeof(T)); }
  hipError_t upload(const T *source, size_t n) {
    HIP_CHECK(allocate(n));
    return hipMemcpy(ptr, source, n * sizeof(T), hipMemcpyHostToDevice);
  }
  hipError_t download(T *dest, size_t n) {
    return hipMemcpy(dest, ptr, n * sizeof(T), hipMemcpyDeviceToHost);
  }
};

static __device__ int64_t cell_key(int x, int y, int z) {
  const int64_t bias = 1 << 20;
  return ((x + bias) << 42) | ((y + bias) << 21) | (z + bias);
}

__global__ void nearest_kernel(const float *points, const int64_t *keys, int n,
                               const float *query, int nq, float radius, int32_t *matches) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nq) return;
  double x = query[3*i], y = query[3*i+1], z = query[3*i+2];
  int cx = (int)floor(x/radius), cy = (int)floor(y/radius), cz = (int)floor(z/radius);
  double best = (double)radius * radius;
  int match = -1;
  for (int dx = -1; dx <= 1; ++dx)
    for (int dy = -1; dy <= 1; ++dy)
      for (int dz = -1; dz <= 1; ++dz) {
        int64_t key = cell_key(cx + dx, cy + dy, cz + dz);
        int lo = 0, hi = n;
        while (lo < hi) {
          int mid = lo + (hi - lo) / 2;
          if (keys[mid] < key) lo = mid + 1;
          else hi = mid;
        }
        for (int j = lo; j < n && keys[j] == key; ++j) {
          double a = points[3*j] - x, b = points[3*j+1] - y, c = points[3*j+2] - z;
          double distance = a*a + b*b + c*c;
          if (distance < best) { best = distance; match = j; }
        }
      }
  matches[i] = match;
}

extern "C" int stitch_nearest(const float *points, const int64_t *keys, int n,
                              const float *queries, int nq, float radius, int32_t *matches) {
  if (n <= 0 || nq <= 0 || radius <= 0) return hipErrorInvalidValue;
  Buffer<float> p, q;
  Buffer<int64_t> k;
  Buffer<int32_t> m;
  HIP_CHECK(p.upload(points, 3ull*n));
  HIP_CHECK(k.upload(keys, n));
  HIP_CHECK(q.upload(queries, 3ull*nq));
  HIP_CHECK(m.allocate(nq));
  hipLaunchKernelGGL(nearest_kernel, dim3((nq+255)/256), dim3(256), 0, 0,
                     p.ptr, k.ptr, n, q.ptr, nq, radius, m.ptr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  return m.download(matches, nq);
}

__global__ void overlap_kernel(const float *a, const float *b, int n, float cutoff,
                               uint8_t *outlier, double *sum, int32_t *rejected) {
  __shared__ double partial[256];
  __shared__ int counts[256];
  int thread = threadIdx.x;
  int i = blockIdx.x * blockDim.x + thread;
  float square = 0;
  bool bad = false;
  if (i < n) {
    float x = a[3*i] - b[3*i], y = a[3*i+1] - b[3*i+1], z = a[3*i+2] - b[3*i+2];
    square = x*x + y*y + z*z;
    bad = square > cutoff * cutoff;
    outlier[i] = bad;
  }
  partial[thread] = square;
  counts[thread] = bad;
  __syncthreads();
  for (int step = 128; step; step /= 2) {
    if (thread < step) {
      partial[thread] += partial[thread + step];
      counts[thread] += counts[thread + step];
    }
    __syncthreads();
  }
  if (thread == 0) {
    atomicAdd(sum, partial[0]);
    atomicAdd(rejected, counts[0]);
  }
}

extern "C" int stitch_overlap(const float *a, const float *b, int n, float cutoff,
                              uint8_t *outlier, double *rms, int32_t *outlier_count) {
  if (n <= 0) return hipErrorInvalidValue;
  Buffer<float> p, q;
  Buffer<uint8_t> flags;
  Buffer<double> sum;
  Buffer<int32_t> rejected;
  HIP_CHECK(p.upload(a, 3ull*n));
  HIP_CHECK(q.upload(b, 3ull*n));
  HIP_CHECK(flags.allocate(n));
  HIP_CHECK(sum.allocate(1));
  HIP_CHECK(rejected.allocate(1));
  HIP_CHECK(hipMemset(sum.ptr, 0, sizeof(double)));
  HIP_CHECK(hipMemset(rejected.ptr, 0, sizeof(int32_t)));
  hipLaunchKernelGGL(overlap_kernel, dim3((n+255)/256), dim3(256), 0, 0,
                     p.ptr, q.ptr, n, cutoff, flags.ptr, sum.ptr, rejected.ptr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(sum.download(rms, 1));
  *rms = sqrt(*rms / n);
  HIP_CHECK(rejected.download(outlier_count, 1));
  return flags.download(outlier, n);
}

__global__ void resample_kernel(const float *source, const uint8_t *mask, int sh, int sw,
                                const double *correction, int cw, const double *affine,
                                int h, int w, float *xyz, uint8_t *valid) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h*w) return;
  int y = i / w, x = i % w;
  int cy = y / 4, cx = x / 4;
  double fy = (y % 4) * 0.25, fx = (x % 4) * 0.25;
  double uv[2];
  for (int d = 0; d < 2; ++d) {
    size_t j = 2ull*(cy*cw + cx) + d;
    double top = (1-fx)*correction[j] + fx*correction[j+2];
    double bottom = (1-fx)*correction[j+2*cw] + fx*correction[j+2*cw+2];
    uv[d] = affine[d]*y + affine[d+2]*x + affine[d+4] + (1-fy)*top + fy*bottom;
  }
  valid[i] = 0;
  xyz[3*i] = xyz[3*i+1] = xyz[3*i+2] = 0;
  if (uv[0] < 0 || uv[0] > sh-1 || uv[1] < 0 || uv[1] > sw-1) return;
  y = (int)uv[0]; x = (int)uv[1];
  fy = uv[0] - y; fx = uv[1] - x;
  int next_y = min(y+1, sh-1), next_x = min(x+1, sw-1);
  int j[4] = {y*sw+x, y*sw+next_x, next_y*sw+x, next_y*sw+next_x};
  double weight[4] = {(1-fy)*(1-fx), (1-fy)*fx, fy*(1-fx), fy*fx};
  double support = 0;
  for (int k = 0; k < 4; ++k) support += weight[k]*mask[j[k]];
  if ((float)support < 1.f-1e-6f) return;
  valid[i] = 1;
  for (int d = 0; d < 3; ++d) {
    double value = 0;
    for (int k = 0; k < 4; ++k) value += weight[k]*source[3*j[k]+d];
    xyz[3*i+d] = value;
  }
}

extern "C" int stitch_resample(const float *source, const uint8_t *mask, int sh, int sw,
                               const double *correction, int ch, int cw, const double *affine,
                               int h, int w, float *xyz, uint8_t *valid) {
  if (sh <= 0 || sw <= 0 || h <= 0 || w <= 0 || ch <= (h-1)/4+1 || cw <= (w-1)/4+1)
    return hipErrorInvalidValue;
  Buffer<float> p, out;
  Buffer<uint8_t> m, flags;
  Buffer<double> c, a;
  size_t n = (size_t)h*w;
  HIP_CHECK(p.upload(source, 3ull*sh*sw));
  HIP_CHECK(m.upload(mask, (size_t)sh*sw));
  HIP_CHECK(c.upload(correction, 2ull*ch*cw));
  HIP_CHECK(a.upload(affine, 6));
  HIP_CHECK(out.allocate(3*n));
  HIP_CHECK(flags.allocate(n));
  hipLaunchKernelGGL(resample_kernel, dim3((n+255)/256), dim3(256), 0, 0,
                     p.ptr, m.ptr, sh, sw, c.ptr, cw, a.ptr, h, w, out.ptr, flags.ptr);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(out.download(xyz, 3*n));
  return flags.download(valid, n);
}

static __device__ float3 difference(float3 a, float3 b) {
  return make_float3(a.x-b.x, a.y-b.y, a.z-b.z);
}

static __device__ float inner(float3 a, float3 b) {
  return a.x*b.x + a.y*b.y + a.z*b.z;
}

static __device__ float3 area_vector(float3 a, float3 b) {
  return make_float3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}

static __device__ bool spacing_ok(float3 a, float3 b) {
  float3 edge = difference(a, b);
  float squared = inner(edge, edge);
  return squared >= 0.45f*0.45f && squared <= 1.85f*1.85f;
}

static __device__ bool shear_ok(float3 a, float3 b, float3 d, float cosine) {
  float3 u = difference(b, a), v = difference(d, a);
  float uv = inner(u, v);
  return uv*uv <= cosine*cosine*inner(u,u)*inner(v,v);
}

static __device__ bool present(const uint8_t *mask, int h, int w, int y, int x) {
  return y >= 0 && x >= 0 && y < h && x < w && mask[y*w+x];
}

static __device__ bool bad_geometry(const float3 *xyz, const uint8_t *mask,
                                      int h, int w, int y, int x, float cosine) {
  int i = y*w+x;
  for (int direction = -1; direction <= 1; direction += 2) {
    if (present(mask,h,w,y,x+direction) && !spacing_ok(xyz[i],xyz[i+direction]))
      return true;
    if (present(mask,h,w,y+direction,x) && !spacing_ok(xyz[i],xyz[i+direction*w]))
      return true;
  }
  for (int yy = max(0,y-1); yy <= min(y,h-2); ++yy)
    for (int xx = max(0,x-1); xx <= min(x,w-2); ++xx) {
      int j = yy*w+xx;
      if (mask[j] && mask[j+1] && mask[j+w] && mask[j+w+1] &&
          !shear_ok(xyz[j],xyz[j+1],xyz[j+w],cosine))
        return true;
    }
  return false;
}

// Each color has disjoint 3x3 neighborhoods. Replacing every incident
// four-connected path by a path through that neighborhood preserves the
// connectivity of any two retained vertices, including narrow bridges.
static __global__ void peel_boundary(uint8_t *mask, const float3 *xyz,
                                     const uint8_t *seam, int h, int w,
                                     int cy, int cx, float cosine, int *removed) {
  int stride = (w+2)/3;
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  int x = (i%stride)*3+cx, y = (i/stride)*3+cy;
  if (x >= w || y >= h || !mask[y*w+x] ||
      !bad_geometry(xyz,mask,h,w,y,x,cosine)) return;
  unsigned ring = 0;
  const int dy[] = {-1,-1,0,1,1,1,0,-1};
  const int dx[] = {0,1,1,1,0,-1,-1,-1};
  for (int j = 0; j < 8; ++j)
    if (present(mask,h,w,y+dy[j],x+dx[j])) ring |= 1u<<j;
  if (ring == 255 && !seam[y*w+x]) return;
  unsigned direct = ring & 0x55;
  if (!direct) return;
  unsigned reached = direct & -direct;
  for (int step = 0; step < 7; ++step)
    reached |= ring & ((reached << 1) | (reached >> 1) |
                      (reached << 7) | (reached >> 7));
  if ((reached & direct) == direct) {
    mask[y*w+x] = 0;
    atomicAdd(removed, 1);
  }
}

static __device__ bool pinhole_center(const uint8_t *mask, int h, int w, int y, int x) {
  return y > 0 && x > 0 && y < h-1 && x < w-1 && !mask[y*w+x] &&
         mask[y*w+x-1] && mask[y*w+x+1] && mask[(y-1)*w+x] && mask[(y+1)*w+x];
}

static __global__ void isolated_pinhole(float3 *xyz, const uint8_t *mask,
                                         uint8_t *fill, int h, int w, float cosine) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= h*w) return;
  fill[i] = 0;
  int y = i/w, x = i%w;
  if (!pinhole_center(mask,h,w,y,x)) return;
  // Two diagonal candidates could jointly create an unchecked quad.
  // Give the upper candidate priority so tested footprints stay independent.
  if (pinhole_center(mask,h,w,y-1,x-1) || pinhole_center(mask,h,w,y-1,x+1))
    return;
  float3 left = xyz[i-1], right = xyz[i+1], up = xyz[i-w], down = xyz[i+w];
  float3 p = make_float3((left.x+right.x+up.x+down.x)*0.25f,
                         (left.y+right.y+up.y+down.y)*0.25f,
                         (left.z+right.z+up.z+down.z)*0.25f);
  if (!spacing_ok(p,left) || !spacing_ok(p,right) ||
      !spacing_ok(p,up) || !spacing_ok(p,down)) return;
  float3 normal = area_vector(difference(right,left), difference(down,up));
  const int cells[] = {i-w-1, i-w, i-1, i};
  const int diagonal[] = {i-w-1, i-w+1, i+w-1, i+w+1};
  uint8_t quads = 0;
  for (int k = 0; k < 4; ++k) {
    if (!mask[diagonal[k]]) continue;
    int j = cells[k];
    float3 a = j == i ? p : xyz[j], b = j+1 == i ? p : xyz[j+1];
    float3 c = j+w+1 == i ? p : xyz[j+w+1], d = j+w == i ? p : xyz[j+w];
    if (!shear_ok(a,b,d,cosine) ||
        inner(area_vector(difference(b,a),difference(c,a)), normal) <= 1e-5f ||
        inner(area_vector(difference(c,a),difference(d,a)), normal) <= 1e-5f) return;
    ++quads;
  }
  if (!quads) return;
  xyz[i] = p;
  fill[i] = quads;
}

extern "C" int stitch_clean(float *xyz, uint8_t *valid, const uint8_t *seam,
                             uint8_t *pinhole, int h, int w, float cosine) {
  if (h < 2 || w < 2 || h > INT32_MAX/w || !(cosine > 0 && cosine < 1))
    return hipErrorInvalidValue;
  int count = h*w, blocks = (count-1)/256+1;
  int color_blocks = (((h+2)/3)*((w+2)/3)-1)/256+1;
  Buffer<float> points;
  Buffer<uint8_t> mask, weld, fill;
  Buffer<int> changed;
  HIP_CHECK(points.upload(xyz, 3ull*count));
  HIP_CHECK(mask.upload(valid, count));
  HIP_CHECK(weld.upload(seam, count));
  HIP_CHECK(fill.allocate(count));
  HIP_CHECK(changed.allocate(1));
  for (int pass = 0; pass < 16; ++pass) {
    HIP_CHECK(hipMemsetAsync(changed.ptr, 0, sizeof(int)));
    for (int y = 0; y < 3; ++y)
      for (int x = 0; x < 3; ++x)
        peel_boundary<<<color_blocks,256>>>(mask.ptr,(float3 *)points.ptr,weld.ptr,h,w,y,x,cosine,changed.ptr);
    HIP_CHECK(hipGetLastError());
    int removed;
    HIP_CHECK(changed.download(&removed, 1));
    if (!removed) break;
  }
  isolated_pinhole<<<blocks,256>>>((float3 *)points.ptr,mask.ptr,fill.ptr,h,w,cosine);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(points.download(xyz, 3ull*count));
  HIP_CHECK(mask.download(valid, count));
  return fill.download(pinhole, count);
}
