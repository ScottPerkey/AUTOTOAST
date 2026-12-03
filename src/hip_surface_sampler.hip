#include "hip_surface_sampler.h"
#include <hip/hip_runtime.h>
#include <limits.h>
#include <math.h>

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

__global__ void recto_offsets_kernel(
    const uint8_t *vol, int vz, int vy, int vx, const double *pts,
    const double *norms, const uint8_t *valid, size_t count, int side,
    double *center) {
  size_t pix = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pix >= count)
    return;
  center[pix] = 0.0;
  if (!valid[pix])
    return;

  // Compare half-voxel shoulders around each candidate. Search the outward
  // density drop on this face only. Keep the ridge as fallback for flat CT.
  double profile[22];
  for (int i = 0; i < 22; ++i)
    profile[i] = at_offset(vol, vz, vy, vx, pts + 3 * pix, norms + 3 * pix,
                           side * (i - 2) * 0.25);
  double drop[18];
  for (int i = 0; i < 18; ++i)
    drop[i] = profile[i] - profile[i + 4];
  int best = 0;
  double strength = 0.0;
  for (int i = 1; i < 17; ++i) {
    if (drop[i] > strength) {
      strength = drop[i];
      best = i;
    }
  }
  if (best != 0) {
    double curvature = drop[best - 1] - 2.0 * strength + drop[best + 1];
    double refinement = curvature < -1e-6
        ? 0.5 * (drop[best - 1] - drop[best + 1]) / curvature : 0.0;
    center[pix] = side * 0.25 * (best + fmin(0.5, fmax(-0.5, refinement)));
  }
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
