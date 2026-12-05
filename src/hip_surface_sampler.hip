#include "hip_surface_sampler.h"
#include <hip/hip_runtime.h>
#include <limits.h>
#include <math.h>
#include <new>
#include <string.h>

static __device__ double trilinear(const uint8_t *vol, int vz, int vy, int vx,
                                   double wx, double wy, double wz) {
  if (!isfinite(wx) || !isfinite(wy) || !isfinite(wz) || wx < 0.0 ||
      wx > (double)(vx - 1) || wy < 0.0 || wy > (double)(vy - 1) || wz < 0.0 ||
      wz > (double)(vz - 1)) {
    return NAN;
  }
  int x0 = (int)floor(wx), y0 = (int)floor(wy), z0 = (int)floor(wz);
  int x1 = x0 + 1 < vx ? x0 + 1 : vx - 1;
  int y1 = y0 + 1 < vy ? y0 + 1 : vy - 1;
  int z1 = z0 + 1 < vz ? z0 + 1 : vz - 1;
  double fx = wx - x0, fy = wy - y0, fz = wz - z0;

#define VOL_AT(zz, yy, xx) ((double)vol[((size_t)(zz) * vy + (yy)) * vx + (xx)])
  double c00 = VOL_AT(z0, y0, x0) * (1 - fx) + VOL_AT(z0, y0, x1) * fx;
  double c10 = VOL_AT(z0, y1, x0) * (1 - fx) + VOL_AT(z0, y1, x1) * fx;
  double c01 = VOL_AT(z1, y0, x0) * (1 - fx) + VOL_AT(z1, y0, x1) * fx;
  double c11 = VOL_AT(z1, y1, x0) * (1 - fx) + VOL_AT(z1, y1, x1) * fx;
  double c0 = c00 * (1 - fy) + c10 * fy;
  double c1 = c01 * (1 - fy) + c11 * fy;
  return c0 * (1 - fz) + c1 * fz;
}

static __device__ double at_offset(const uint8_t *vol, int vz, int vy, int vx,
                                   const double *point, const double *normal,
                                   double offset) {
  return trilinear(vol, vz, vy, vx, point[0] + offset * normal[0],
                   point[1] + offset * normal[1], point[2] + offset * normal[2]);
}

static __device__ double recto_center(const uint8_t *vol, int vz, int vy, int vx,
                                      const double *p, const double *n, int side) {
  // Compare half-voxel shoulders around each candidate. Search the outward
  // density drop on this face only. Keep the ridge as fallback for flat CT.
  double profile[22];
  for (int i = 0; i < 22; ++i)
    profile[i] = at_offset(vol, vz, vy, vx, p, n,
                           side * (i - 2) * 0.25);
  double drop[18];
  for (int i = 0; i < 18; ++i)
    drop[i] = profile[i] - profile[i + 4];
  // Match the CPU reference for flat and numerically tied profiles.
  const double epsilon = 1e-9;
  double peak = 0.0;
  for (int i = 1; i < 17; ++i)
    peak = fmax(peak, drop[i]);
  if (peak > epsilon) {
    int best = 1;
    while (!(drop[best] >= peak - epsilon)) ++best;
    double curvature = drop[best - 1] - 2.0 * drop[best] + drop[best + 1];
    double refinement = curvature < -1e-6
        ? 0.5 * (drop[best - 1] - drop[best + 1]) / curvature : 0.0;
    return side * 0.25 * (best + fmin(0.5, fmax(-0.5, refinement)));
  }
  return 0;
}

__global__ void recto_offsets_kernel(
    const uint8_t *vol, int vz, int vy, int vx, const double *pts,
    const double *norms, const uint8_t *valid, size_t count, int side,
    double *center) {
  size_t pix = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pix < count)
    center[pix] = valid[pix] ? recto_center(vol, vz, vy, vx, pts + 3*pix,
                                          norms + 3*pix, side) : 0;
}

__global__ void trilinear_depth_stack_kernel(
    const uint8_t *__restrict__ vol, int vz, int vy, int vx,
    const double *__restrict__ pts, const double *__restrict__ norms,
    const uint8_t *__restrict__ valid, int th, int tw,
    const double *__restrict__ offsets, int n_off,
    uint8_t *__restrict__ out_img, uint8_t *__restrict__ out_msk,
    const double *center) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  int k = blockIdx.z;
  if (x >= tw || y >= th || k >= n_off)
    return;
  size_t pix = (size_t)y * tw + x;
  size_t out_idx = (size_t)k * th * tw + pix;
  if (!valid[pix]) {
    out_img[out_idx] = 0;
    out_msk[out_idx] = 0;
    return;
  }

  double off = offsets[k];
  if (center)
    off += center[pix];
  double val = at_offset(vol, vz, vy, vx, pts + 3 * pix, norms + 3 * pix, off);
  out_img[out_idx] = isfinite(val) ? (uint8_t)(val + 0.5) : 0;
  out_msk[out_idx] = isfinite(val) ? 255 : 0;
}

static int sample_stack(
    const uint8_t *h_vol, int32_t vz, int32_t vy, int32_t vx,
    const double *h_pts_xyz, const double *h_norms_xyz, const uint8_t *h_valid,
    int32_t th, int32_t tw, const double *h_offsets, int32_t n_offsets,
    uint8_t *h_out_stack, uint8_t *h_out_valid, int side) {
  if (!h_vol || !h_pts_xyz || !h_norms_xyz || !h_valid || !h_offsets ||
      !h_out_stack || !h_out_valid || vz <= 0 || vy <= 0 || vx <= 0 ||
      th <= 0 || tw <= 0 || n_offsets <= 0) {
    return (int)hipErrorInvalidValue;
  }
  const size_t max_size = (size_t)-1;
  if ((size_t)vy > max_size / (size_t)vx ||
      (size_t)vz > max_size / ((size_t)vy * (size_t)vx) ||
      (size_t)th > max_size / (size_t)tw) {
    return (int)hipErrorInvalidValue;
  }
  const size_t sv = (size_t)vz * (size_t)vy * (size_t)vx;
  const size_t sp = (size_t)th * (size_t)tw;
  if (sp > max_size / (size_t)n_offsets ||
      sp > max_size / (3 * sizeof(double)) ||
      (size_t)n_offsets > max_size / sizeof(double)) {
    return (int)hipErrorInvalidValue;
  }
  const size_t so = (size_t)n_offsets * sp;
  const size_t sxyz = sp * 3 * sizeof(double);
  const size_t soff = (size_t)n_offsets * sizeof(double);
  uint8_t *d_vol = NULL, *d_val = NULL, *d_oimg = NULL, *d_omsk = NULL;
  double *d_pts = NULL, *d_nrm = NULL, *d_off = NULL, *d_center = NULL;
  dim3 blk = {16, 16, 1};
  dim3 grd = {(unsigned int)(tw + 15) / 16, (unsigned int)(th + 15) / 16,
              (unsigned int)n_offsets};
  hipError_t err = hipSuccess;
#define HIP_TRY(call)                                                          \
  do {                                                                         \
    err = (call);                                                              \
    if (err != hipSuccess)                                                     \
      goto cleanup;                                                            \
  } while (0)
  HIP_TRY(hipMalloc((void **)&d_vol, sv));
  HIP_TRY(hipMalloc((void **)&d_pts, sxyz));
  HIP_TRY(hipMalloc((void **)&d_nrm, sxyz));
  HIP_TRY(hipMalloc((void **)&d_val, sp));
  HIP_TRY(hipMalloc((void **)&d_off, soff));
  HIP_TRY(hipMalloc((void **)&d_oimg, so));
  HIP_TRY(hipMalloc((void **)&d_omsk, so));
  HIP_TRY(hipMemcpy(d_vol, h_vol, sv, hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(d_pts, h_pts_xyz, sxyz, hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(d_nrm, h_norms_xyz, sxyz, hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(d_val, h_valid, sp, hipMemcpyHostToDevice));
  HIP_TRY(hipMemcpy(d_off, h_offsets, soff, hipMemcpyHostToDevice));
  if (side) {
    HIP_TRY(hipMalloc((void **)&d_center, sp * sizeof(double)));
    hipLaunchKernelGGL(recto_offsets_kernel, dim3((sp + 255) / 256), dim3(256),
                       0, 0, d_vol, vz, vy, vx, d_pts, d_nrm, d_val, sp,
                       side, d_center);
    HIP_TRY(hipGetLastError());
  }
  hipLaunchKernelGGL(trilinear_depth_stack_kernel, grd, blk, 0, 0, d_vol, vz,
                     vy, vx, d_pts, d_nrm, d_val, th, tw, d_off, n_offsets,
                     d_oimg, d_omsk, d_center);
#undef HIP_TRY
  err = hipGetLastError();
  if (err != hipSuccess)
    goto cleanup;
  err = hipDeviceSynchronize();
  if (err != hipSuccess)
    goto cleanup;
  err = hipMemcpy(h_out_stack, d_oimg, so, hipMemcpyDeviceToHost);
  if (err != hipSuccess)
    goto cleanup;
  err = hipMemcpy(h_out_valid, d_omsk, so, hipMemcpyDeviceToHost);
cleanup:
  if (d_center) {
    hipError_t e = hipFree(d_center);
    if (err == hipSuccess)
      err = e;
  }
  if (d_vol) {
    hipError_t e = hipFree(d_vol);
    if (err == hipSuccess)
      err = e;
  }
  if (d_pts) {
    hipError_t e = hipFree(d_pts);
    if (err == hipSuccess)
      err = e;
  }
  if (d_nrm) {
    hipError_t e = hipFree(d_nrm);
    if (err == hipSuccess)
      err = e;
  }
  if (d_val) {
    hipError_t e = hipFree(d_val);
    if (err == hipSuccess)
      err = e;
  }
  if (d_off) {
    hipError_t e = hipFree(d_off);
    if (err == hipSuccess)
      err = e;
  }
  if (d_oimg) {
    hipError_t e = hipFree(d_oimg);
    if (err == hipSuccess)
      err = e;
  }
  if (d_omsk) {
    hipError_t e = hipFree(d_omsk);
    if (err == hipSuccess)
      err = e;
  }
  return (int)err;
}

extern "C" int sample_surface_depth_stack_hip(
    const uint8_t *vol, int32_t vz, int32_t vy, int32_t vx,
    const double *pts, const double *norms, const uint8_t *valid,
    int32_t th, int32_t tw, const double *offsets, int32_t n_offsets,
    uint8_t *stack, uint8_t *coverage) {
  return sample_stack(vol, vz, vy, vx, pts, norms, valid, th, tw, offsets,
                      n_offsets, stack, coverage, 0);
}

extern "C" int sample_recto_depth_stack_hip(
    const uint8_t *vol, int32_t vz, int32_t vy, int32_t vx,
    const double *pts, const double *norms, const uint8_t *valid,
    int32_t th, int32_t tw, const double *offsets, int32_t n_offsets,
    uint8_t *stack, uint8_t *coverage, int32_t side) {
  if (side != -1 && side != 1)
    return (int)hipErrorInvalidValue;
  return sample_stack(vol, vz, vy, vx, pts, norms, valid, th, tw, offsets,
                      n_offsets, stack, coverage, side);
}

/* Each block shares 32 welded grid positions and the two measured face centers. */
__global__ void assembly_stack_kernel(const uint8_t *vol, int vz, int vy, int vx,
                                      const double *points, const double *normals,
                                      const uint8_t *valid, int n, uint8_t *stack,
                                      uint32_t *missing) {
  __shared__ double reverse[32], forward[32];
  int lane = threadIdx.x % 32;
  int pixel = blockIdx.x * 32 + lane;
  bool sample = pixel < n && valid[pixel];
  if (threadIdx.x < 32 && sample) {
    reverse[lane] = recto_center(vol, vz, vy, vx, points+3*pixel, normals+3*pixel, -1);
    forward[lane] = recto_center(vol, vz, vy, vx, points+3*pixel, normals+3*pixel, 1);
  }
  __syncthreads();
  if (pixel >= n) return;
  for (int k = threadIdx.x / 32; k < 201; k += blockDim.x / 32) {
    double value = NAN;
    if (sample) {
      double depth = k < 65 ? k - 32 : (k < 133 ? k - 99 + reverse[lane]
                                                            : k - 167 + forward[lane]);
      value = at_offset(vol, vz, vy, vx, points+3*pixel, normals+3*pixel, depth);
      if (!isfinite(value)) atomicOr(missing + pixel, 1u << (k < 65 ? 0 : k < 133 ? 1 : 2));
    }
    stack[(size_t)k*n + pixel] = isfinite(value) ? (uint8_t)(value + 0.5) : 0;
  }
}

struct AssemblySampler {
  uint8_t *host_ct = nullptr, *device_ct = nullptr;
  uint8_t *host_stack = nullptr, *device_stack = nullptr, *valid = nullptr;
  uint32_t *host_missing = nullptr, *missing = nullptr;
  double *points = nullptr, *normals = nullptr;
  size_t ct_capacity = 0;
  hipStream_t stream = nullptr;
  ~AssemblySampler() {
    if (stream) (void)hipStreamSynchronize(stream);
    if (host_ct) (void)hipHostFree(host_ct);
    if (host_stack) (void)hipHostFree(host_stack);
    if (host_missing) (void)hipHostFree(host_missing);
    if (device_ct) (void)hipFree(device_ct);
    if (device_stack) (void)hipFree(device_stack);
    if (valid) (void)hipFree(valid);
    if (missing) (void)hipFree(missing);
    if (points) (void)hipFree(points);
    if (normals) (void)hipFree(normals);
    if (stream) (void)hipStreamDestroy(stream);
  }
};

#define SAMPLE_TRY(call) do { status = (call); if (status != hipSuccess) return status; } while (0)
extern "C" void assembly_sampler_destroy(void *handle) {
  delete (AssemblySampler *)handle;
}

extern "C" int assembly_sampler_create(void **handle) {
  AssemblySampler *s = new (std::nothrow) AssemblySampler;
  if (!s) return hipErrorOutOfMemory;
  *handle = s;  // The caller owns a partially created workspace on failure.
  hipError_t status;
  SAMPLE_TRY(hipStreamCreateWithFlags(&s->stream, hipStreamNonBlocking));
  SAMPLE_TRY(hipHostMalloc(&s->host_stack, 201*1024));
  SAMPLE_TRY(hipHostMalloc(&s->host_missing, 1024*sizeof(uint32_t)));
  SAMPLE_TRY(hipMalloc(&s->device_stack, 201*1024));
  SAMPLE_TRY(hipMalloc(&s->valid, 1024));
  SAMPLE_TRY(hipMalloc(&s->missing, 1024*sizeof(uint32_t)));
  SAMPLE_TRY(hipMalloc(&s->points, 3*1024*sizeof(double)));
  SAMPLE_TRY(hipMalloc(&s->normals, 3*1024*sizeof(double)));
  return hipSuccess;
}

extern "C" int assembly_sample_tile(void *handle, const uint8_t *ct, int vz, int vy, int vx,
                                    const double *points, const double *normals,
                                    const uint8_t *valid, int n, uint8_t *stack, uint32_t *missing) {
  AssemblySampler *s = (AssemblySampler *)handle;
  if (!s || n <= 0 || n > 1024 || vx <= 0 || vy <= 0 || vz <= 0) return hipErrorInvalidValue;
  size_t ct_bytes = (size_t)vx*vy*vz;
  hipError_t status;
  if (ct_bytes > s->ct_capacity) {
    if (s->host_ct) {
      SAMPLE_TRY(hipHostFree(s->host_ct));
      s->host_ct = nullptr;
    }
    if (s->device_ct) {
      SAMPLE_TRY(hipFree(s->device_ct));
      s->device_ct = nullptr;
    }
    SAMPLE_TRY(hipHostMalloc(&s->host_ct, ct_bytes));
    SAMPLE_TRY(hipMalloc(&s->device_ct, ct_bytes));
    s->ct_capacity = ct_bytes;
  }
  memcpy(s->host_ct, ct, ct_bytes);
  SAMPLE_TRY(hipMemcpyAsync(s->device_ct, s->host_ct, ct_bytes, hipMemcpyHostToDevice, s->stream));
  SAMPLE_TRY(hipMemcpyAsync(s->points, points, 3*n*sizeof(double), hipMemcpyHostToDevice, s->stream));
  SAMPLE_TRY(hipMemcpyAsync(s->normals, normals, 3*n*sizeof(double), hipMemcpyHostToDevice, s->stream));
  SAMPLE_TRY(hipMemcpyAsync(s->valid, valid, n, hipMemcpyHostToDevice, s->stream));
  SAMPLE_TRY(hipMemsetAsync(s->missing, 0, n*sizeof(uint32_t), s->stream));
  hipLaunchKernelGGL(assembly_stack_kernel, dim3((n+31)/32), dim3(256), 0, s->stream,
                     s->device_ct, vz, vy, vx, s->points, s->normals, s->valid, n,
                     s->device_stack, s->missing);
  SAMPLE_TRY(hipGetLastError());
  SAMPLE_TRY(hipMemcpyAsync(s->host_stack, s->device_stack, 201*n, hipMemcpyDeviceToHost, s->stream));
  SAMPLE_TRY(hipMemcpyAsync(s->host_missing, s->missing, n*sizeof(uint32_t),
                           hipMemcpyDeviceToHost, s->stream));
  SAMPLE_TRY(hipStreamSynchronize(s->stream));
  memcpy(stack, s->host_stack, 201*n);
  memcpy(missing, s->host_missing, n*sizeof(uint32_t));
  return hipSuccess;
}
#undef SAMPLE_TRY
