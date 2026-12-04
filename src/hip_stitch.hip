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
