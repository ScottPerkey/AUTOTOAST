#include "hip_circumferential_expand.h"
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

struct CircumferentialWorkspace {
  int rows;
  int patch_d;
  int patch_h;
  int patch_w;
  uint8_t *d_ct;
  uint8_t *d_mask;
  float *d_base;
  float *d_tangent;
  float *d_normal;
  float *d_origin;
  float *d_template;
  float *d_out;
  float *d_delta;
  float *d_smooth_delta;
  uint8_t *d_ok;
  float *d_quality;
};

extern "C" void circumferential_workspace_destroy(CircumferentialWorkspace *w);

static __device__ int sample_ct(const uint8_t *ct, const uint8_t *mask, int row,
                                int depth, int height, int width, float x,
                                float y, float z, float *value) {
  int x0 = (int)floorf(x);
  int y0 = (int)floorf(y);
  int z0 = (int)floorf(z);
  float fx = x - (float)x0;
  float fy = y - (float)y0;
  float fz = z - (float)z0;
  int dz, dy, dx;
  float total = 0.0f;
  for (dz = 0; dz <= 1; ++dz) {
    int iz = z0 + dz;
    if (iz < 0 || iz >= depth)
      return 0;
    for (dy = 0; dy <= 1; ++dy) {
      int iy = y0 + dy;
      if (iy < 0 || iy >= height)
        return 0;
      for (dx = 0; dx <= 1; ++dx) {
        int ix = x0 + dx;
        int index;
        float wx = dx ? fx : 1.0f - fx;
        float wy = dy ? fy : 1.0f - fy;
        float wz = dz ? fz : 1.0f - fz;
        if (ix < 0 || ix >= width)
          return 0;
        index = (((row * depth + iz) * height + iy) * width + ix);
        if (mask[index] == 0)
          return 0;
        total += wx * wy * wz * (float)ct[index];
      }
    }
  }
  *value = total;
  return 1;
}

__global__ static void circumferential_frontier_kernel(
    int rows, int depth, int height, int width, const uint8_t *ct,
    const uint8_t *mask, const float *base, const float *tangent,
    const float *normal, const float *origin, const float *profile_template,
    float step_length, float *out, float *best_delta, uint8_t *accepted,
    float *quality) {
  int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  int k, j, best_k = 0;
  float best_score = -1.0e30f;
  float bx, by, bz, tx, ty, tz, nx, ny, nz;
  float ox, oy, oz;
  if (row >= rows)
    return;
  bx = base[3 * row];
  by = base[3 * row + 1];
  bz = base[3 * row + 2];
  tx = tangent[3 * row];
  ty = tangent[3 * row + 1];
  tz = tangent[3 * row + 2];
  nx = normal[3 * row];
  ny = normal[3 * row + 1];
  nz = normal[3 * row + 2];
  ox = origin[3 * row];
  oy = origin[3 * row + 1];
  oz = origin[3 * row + 2];
  for (k = 0; k <= 12; ++k) {
    float delta = -0.75f + 0.125f * (float)k;
    float cx = bx + step_length * tx + delta * nx;
    float cy = by + step_length * ty + delta * ny;
    float cz = bz + step_length * tz + delta * nz;
    float mean_a = 0.0f, mean_b = 0.0f;
    float aa = 0.0f, bb = 0.0f, ab = 0.0f;
    float center_value = 0.0f, left_value = 0.0f, right_value = 0.0f;
    int valid = 1;
    for (j = 0; j < 13; ++j) {
      float off = (float)(j - 6);
      float v;
      float px = cx + off * nx - ox;
      float py = cy + off * ny - oy;
      float pz = cz + off * nz - oz;
      if (!sample_ct(ct, mask, row, depth, height, width, px, py, pz, &v)) {
        valid = 0;
        break;
      }
      mean_a += v;
      mean_b += profile_template[row * 13 + j];
      if (j == 5)
        left_value = v;
      if (j == 6)
        center_value = v;
      if (j == 7)
        right_value = v;
    }
    if (!valid)
      continue;
    mean_a /= 13.0f;
    mean_b /= 13.0f;
    for (j = 0; j < 13; ++j) {
      float off = (float)(j - 6);
      float v;
      float px = cx + off * nx - ox;
      float py = cy + off * ny - oy;
      float pz = cz + off * nz - oz;
      if (!sample_ct(ct, mask, row, depth, height, width, px, py, pz, &v)) {
        valid = 0;
        break;
      }
      {
        float a = v - mean_a;
        float b = profile_template[row * 13 + j] - mean_b;
        aa += a * a;
        bb += b * b;
        ab += a * b;
      }
    }
    if (!valid || aa < 16.0f || bb < 1.0e-6f)
      continue;
    {
      float corr = ab * rsqrtf(aa * bb);
      float edge = fabsf(right_value - left_value);
      float score = corr + 0.002f * edge - 0.005f * delta * delta;
      if (score > best_score) {
        best_score = score;
        best_k = k;
      }
    }
    (void)center_value;
  }
  if (best_score < 0.30f) {
    accepted[row] = 0;
    best_delta[row] = 0.0f;
    quality[row] = best_score;
    out[3 * row] = bx;
    out[3 * row + 1] = by;
    out[3 * row + 2] = bz;
    return;
  }
  best_delta[row] = -0.75f + 0.125f * (float)best_k;
  quality[row] = best_score;
  out[3 * row] = bx + step_length * tx + best_delta[row] * nx;
  out[3 * row + 1] = by + step_length * ty + best_delta[row] * ny;
  out[3 * row + 2] = bz + step_length * tz + best_delta[row] * nz;
  accepted[row] = 1;
}

// Couple each frontier row to a Gaussian neighborhood along Z. The support
// excludes failed profile fits so they cannot pull a valid segment toward zero.
__global__ static void
smooth_frontier_z_kernel(int rows, const float *base, const float *tangent,
                         const float *normal, const float *raw_delta,
                         const uint8_t *accepted, float step_length,
                         float *smooth_delta, float *out) {
  int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= rows)
    return;
  if (!accepted[row]) {
    smooth_delta[row] = 0.0f;
    return;
  }
  float sum = 0.0f, weight_sum = 0.0f;
  for (int dz = -18; dz <= 18; ++dz) {
    int j = row + dz;
    if (j < 0 || j >= rows || !accepted[j])
      continue;
    float q = (float)dz / 6.0f;
    float weight = expf(-0.5f * q * q);
    sum += weight * raw_delta[j];
    weight_sum += weight;
  }
  float delta = weight_sum > 1.0e-8f ? sum / weight_sum : raw_delta[row];
  smooth_delta[row] = delta;
  out[3 * row] =
      base[3 * row] + step_length * tangent[3 * row] + delta * normal[3 * row];
  out[3 * row + 1] = base[3 * row + 1] + step_length * tangent[3 * row + 1] +
                     delta * normal[3 * row + 1];
  out[3 * row + 2] = base[3 * row + 2] + step_length * tangent[3 * row + 2] +
                     delta * normal[3 * row + 2];
}

static int hip_ok(hipError_t error) {
  return error == hipSuccess ? 0 : (int)error;
}

extern "C" int
circumferential_workspace_create(int rows, int patch_d, int patch_h,
                                 int patch_w,
                                 CircumferentialWorkspace **output) {
  CircumferentialWorkspace *w;
  size_t voxels;
  if (rows < 1 || patch_d < 4 || patch_h < 16 || patch_w < 16 || output == NULL)
    return -1;
  w = (CircumferentialWorkspace *)calloc(1, sizeof(*w));
  if (w == NULL)
    return -2;
  w->rows = rows;
  w->patch_d = patch_d;
  w->patch_h = patch_h;
  w->patch_w = patch_w;
  voxels = (size_t)rows * (size_t)patch_d * (size_t)patch_h * (size_t)patch_w;
#define ALLOC_FIELD(name, count, type)                                         \
  do {                                                                         \
    if (hip_ok(hipMalloc((void **)&w->name, (count) * sizeof(type))))          \
      goto fail;                                                               \
  } while (0)
  ALLOC_FIELD(d_ct, voxels, uint8_t);
  ALLOC_FIELD(d_mask, voxels, uint8_t);
  ALLOC_FIELD(d_base, (size_t)rows * 3u, float);
  ALLOC_FIELD(d_tangent, (size_t)rows * 3u, float);
  ALLOC_FIELD(d_normal, (size_t)rows * 3u, float);
  ALLOC_FIELD(d_origin, (size_t)rows * 3u, float);
  ALLOC_FIELD(d_template, (size_t)rows * 13u, float);
  ALLOC_FIELD(d_out, (size_t)rows * 3u, float);
  ALLOC_FIELD(d_delta, (size_t)rows, float);
  ALLOC_FIELD(d_smooth_delta, (size_t)rows, float);
  ALLOC_FIELD(d_ok, (size_t)rows, uint8_t);
  ALLOC_FIELD(d_quality, (size_t)rows, float);
#undef ALLOC_FIELD
  *output = w;
  return 0;
fail:
  circumferential_workspace_destroy(w);
  return -3;
}

extern "C" void circumferential_workspace_destroy(CircumferentialWorkspace *w) {
  hipError_t ignored;
  if (w == NULL)
    return;
  if (w->d_ct) {
    ignored = hipFree(w->d_ct);
    (void)ignored;
  }
  if (w->d_mask) {
    ignored = hipFree(w->d_mask);
    (void)ignored;
  }
  if (w->d_base) {
    ignored = hipFree(w->d_base);
    (void)ignored;
  }
  if (w->d_tangent) {
    ignored = hipFree(w->d_tangent);
    (void)ignored;
  }
  if (w->d_normal) {
    ignored = hipFree(w->d_normal);
    (void)ignored;
  }
  if (w->d_origin) {
    ignored = hipFree(w->d_origin);
    (void)ignored;
  }
  if (w->d_template) {
    ignored = hipFree(w->d_template);
    (void)ignored;
  }
  if (w->d_out) {
    ignored = hipFree(w->d_out);
    (void)ignored;
  }
  if (w->d_delta) {
    ignored = hipFree(w->d_delta);
    (void)ignored;
  }
  if (w->d_smooth_delta) {
    ignored = hipFree(w->d_smooth_delta);
    (void)ignored;
  }
  if (w->d_ok) {
    ignored = hipFree(w->d_ok);
    (void)ignored;
  }
  if (w->d_quality) {
    ignored = hipFree(w->d_quality);
    (void)ignored;
  }
  free(w);
}

extern "C" int circumferential_expand_step(
    CircumferentialWorkspace *w, const uint8_t *ct, const uint8_t *mask,
    const float *base, const float *tangent, const float *normal,
    const float *origin, const float *profile_template, float step_length,
    float *out, float *delta, uint8_t *accepted, float *quality) {
  size_t voxels;
  hipError_t error;
  if (w == NULL || ct == NULL || mask == NULL || base == NULL ||
      tangent == NULL || normal == NULL || origin == NULL ||
      profile_template == NULL || out == NULL || delta == NULL ||
      accepted == NULL || quality == NULL || step_length <= 0.0f)
    return -1;
  voxels = (size_t)w->rows * (size_t)w->patch_d * (size_t)w->patch_h *
           (size_t)w->patch_w;
#define COPY_TO_DEVICE(dst, src, count, type)                                  \
  do {                                                                         \
    error =                                                                    \
        hipMemcpy(w->dst, src, (count) * sizeof(type), hipMemcpyHostToDevice); \
    if (error != hipSuccess)                                                   \
      return (int)error;                                                       \
  } while (0)
  COPY_TO_DEVICE(d_ct, ct, voxels, uint8_t);
  COPY_TO_DEVICE(d_mask, mask, voxels, uint8_t);
  COPY_TO_DEVICE(d_base, base, (size_t)w->rows * 3u, float);
  COPY_TO_DEVICE(d_tangent, tangent, (size_t)w->rows * 3u, float);
  COPY_TO_DEVICE(d_normal, normal, (size_t)w->rows * 3u, float);
  COPY_TO_DEVICE(d_origin, origin, (size_t)w->rows * 3u, float);
  COPY_TO_DEVICE(d_template, profile_template, (size_t)w->rows * 13u, float);
#undef COPY_TO_DEVICE
  hipLaunchKernelGGL(circumferential_frontier_kernel,
                     ((dim3){(unsigned int)(w->rows + 127) / 128, 1, 1}),
                     ((dim3){128, 1, 1}), 0, 0, w->rows, w->patch_d, w->patch_h,
                     w->patch_w, w->d_ct, w->d_mask, w->d_base, w->d_tangent,
                     w->d_normal, w->d_origin, w->d_template, step_length,
                     w->d_out, w->d_delta, w->d_ok, w->d_quality);
  error = hipGetLastError();
  if (error != hipSuccess)
    return (int)error;
  hipLaunchKernelGGL(smooth_frontier_z_kernel,
                     ((dim3){(unsigned int)(w->rows + 127) / 128, 1, 1}),
                     ((dim3){128, 1, 1}), 0, 0, w->rows, w->d_base,
                     w->d_tangent, w->d_normal, w->d_delta, w->d_ok,
                     step_length, w->d_smooth_delta, w->d_out);
  error = hipGetLastError();
  if (error != hipSuccess)
    return (int)error;
#define COPY_FROM_DEVICE(dst, src, count, type)                                \
  do {                                                                         \
    error =                                                                    \
        hipMemcpy(dst, w->src, (count) * sizeof(type), hipMemcpyDeviceToHost); \
    if (error != hipSuccess)                                                   \
      return (int)error;                                                       \
  } while (0)
  COPY_FROM_DEVICE(out, d_out, (size_t)w->rows * 3u, float);
  COPY_FROM_DEVICE(delta, d_smooth_delta, (size_t)w->rows, float);
  COPY_FROM_DEVICE(accepted, d_ok, (size_t)w->rows, uint8_t);
  COPY_FROM_DEVICE(quality, d_quality, (size_t)w->rows, float);
#undef COPY_FROM_DEVICE
  return 0;
}
