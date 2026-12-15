#include "hip_sheet_geometry.h"
#include <algorithm>
#include <hip/hip_runtime.h>
#include <math.h>
#include <memory>
#include <new>
#include <vector>

static __host__ __device__ float3 add(float3 a, float3 b) {
  return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
static __host__ __device__ float3 mul(float3 a, float s) {
  return make_float3(a.x * s, a.y * s, a.z * s);
}
static __device__ float dot(float3 a, float3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
static __device__ float3 unit(float3 a) {
  return mul(a, rsqrtf(fmaxf(dot(a, a), 1e-16f)));
}
static __device__ float3 project(float3 v, float3 n) {
  return add(v, mul(n, -dot(v, n)));
}
static __device__ float3 cross(float3 a, float3 b) {
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                     a.x * b.y - a.y * b.x);
}

static __device__ float sample(const uint8_t *tile, int w, int h, float3 p) {
  int x = (int)floorf(p.x), y = (int)floorf(p.y), z = (int)floorf(p.z);
  float fx = p.x - x, fy = p.y - y, fz = p.z - z;
  float value = 0;
  for (int k = 0; k < 2; ++k)
    for (int j = 0; j < 2; ++j) {
      const uint8_t *q = tile + ((z + k) * h + y + j) * w + x;
      value +=
          (q[0] * (1 - fx) + q[1] * fx) * (j ? fy : 1 - fy) * (k ? fz : 1 - fz);
    }
  return value;
}

static __device__ float contrast(const uint8_t *t, int w, int h, float3 p,
                                 float3 n) {
  float c = 0;
  for (int k = -1; k <= 1; ++k) {
    float3 q = add(p, mul(n, 0.65f * k));
    c += (k == 0 ? 0.5f : 0.25f) * sample(t, w, h, q);
  }
  return c - 0.5f * (sample(t, w, h, add(p, mul(n, -4))) +
                     sample(t, w, h, add(p, mul(n, 4))));
}

static __device__ float3 tensor_normal(const uint8_t *t, int w, int h, float3 p,
                                       float *coherence) {
  int center = ((int)roundf(p.z) * h + (int)roundf(p.y)) * w + (int)roundf(p.x);
  const int weight[] = {1, 4, 6, 4, 1};
  float xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
  // Separable binomial Gaussian, sigma=1 on each axis, on the six products.
  for (int z = -2; z <= 2; ++z)
    for (int y = -2; y <= 2; ++y)
      for (int x = -2; x <= 2; ++x) {
        int i = center + (z * h + y) * w + x;
        float a = t[i + 1] - t[i - 1], b = t[i + w] - t[i - w],
              c = t[i + w * h] - t[i - w * h];
        float g = weight[x + 2] * weight[y + 2] * weight[z + 2];
        xx += g * a * a;
        xy += g * a * b;
        xz += g * a * c;
        yy += g * b * b;
        yz += g * b * c;
        zz += g * c * c;
      }
  // Power iterations from all three basis vectors avoid a start orthogonal
  // to the principal eigenvector. Select the largest Rayleigh quotient.
  float lambda = 0;
  float3 winner = make_float3(0, 0, 0);
  for (int axis = 0; axis < 3; ++axis) {
    float3 n = make_float3(axis == 0, axis == 1, axis == 2);
    float3 jn;
    for (int k = 0; k <= 10; ++k) {
      jn = make_float3(xx * n.x + xy * n.y + xz * n.z,
                       xy * n.x + yy * n.y + yz * n.z,
                       xz * n.x + yz * n.y + zz * n.z);
      if (k < 10)
        n = unit(jn);
    }
    float eig = dot(n, jn);
    if (eig > lambda) {
      lambda = eig;
      winner = n;
    }
  }
  *coherence = lambda / fmaxf(xx + yy + zz, 1);
  return winner;
}

static __device__ void find_ridge(const uint8_t *t, int d, int h, int w,
                                  float3 p, float3 old, float search,
                                  float3 &snapped, float3 &normal, float &strength,
                                  float min_alignment = 0) {
  snapped = p;
  normal = old;
  strength = 0;
  if (!(p.x >= 10 && p.y >= 10 && p.z >= 10 && p.x < w - 10 &&
        p.y < h - 10 && p.z < d - 10))
    return;
  float coherence;
  float3 n = tensor_normal(t, w, h, p, &coherence);
  if (coherence < 0.32f)
    return;
  if (dot(n, old) < 0)
    n = mul(n, -1);
  // Clamp a plausible ridge normal to the transported frame. This enforces
  // the turn limit without discarding a whole supported column at a fold.
  float alignment = dot(old, old) > 0.5f ? dot(n, old) : 1.0f;
  if (alignment < 0.0f) {
    n = mul(n, -1);
    alignment = -alignment;
  }
  if (alignment < min_alignment)
    return;
  if (dot(old, old) > 0.5f && alignment < 0.94f) {
    float angle = acosf(fminf(1.0f, alignment));
    float blend = 0.348166f / fmaxf(angle, 1e-6f);
    n = unit(add(mul(old, 1.0f - blend), mul(n, blend)));
  }
  float best = -INFINITY, best_strength = 0, offset = 0;
  bool tracked = dot(old, old) > 0.5f;
  float c0 = contrast(t, w, h, p, n);
  int steps = (int)floorf(2 * search);
  for (int k = -steps; k <= steps; ++k) {
    float s = 0.5f * k;
    float c = contrast(t, w, h, add(p, mul(n, s)), n);
    float a = contrast(t, w, h, add(p, mul(n, s - 0.5f)), n);
    float b = contrast(t, w, h, add(p, mul(n, s + 0.5f)), n);
    if (c < 0.8f || c < a || c < b || 2 * c - a - b < 0.02f)
      continue;
    if (tracked && abs(k) > 1) {
      float floor_c = 0.55f * fminf(fmaxf(c0, 0.0f), c);
      int dir = k > 0 ? 1 : -1;
      bool crossed_gap = false;
      for (int m = dir; m != k; m += dir) {
        if (contrast(t, w, h, add(p, mul(n, 0.5f * m)), n) < floor_c) {
          crossed_gap = true;
          break;
        }
      }
      if (crossed_gap)
        continue;
    }
    float score = c - 1.5f * s * s;
    if (score <= best)
      continue;
    best = score;
    best_strength = c * coherence;
    offset = s + 0.25f * (b - a) / (2 * c - a - b);
  }
  if (best_strength == 0)
    return;
  snapped = add(p, mul(n, offset));
  normal = n;
  strength = best_strength;
}

static __global__ void ridge_kernel(const uint8_t *tiles, int d, int h, int w,
                                    const int *ids, const float3 *xyz,
                                    const float3 *ref, int count, float search,
                                    float3 *snapped, float3 *normals,
                                    float *strength, const uint8_t *const *tile_pointers) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  float3 p = xyz[i], old = ref[i];
  snapped[i] = p;
  normals[i] = old;
  strength[i] = 0;
  const uint8_t *tile = tile_pointers ? tile_pointers[i] :
                         ids[i] >= 0 ? tiles + (size_t)ids[i] * d * h * w : nullptr;
  if (tile)
    find_ridge(tile,d,h,w,p,old,search,snapped[i],normals[i],strength[i]);
}

#define HIP_TRY(call)                                                          \
  do {                                                                         \
    status = (call);                                                           \
    if (status != hipSuccess)                                                  \
      goto done;                                                               \
  } while (0)
#define UPLOAD(dst, src, bytes)                                                \
  do {                                                                         \
    HIP_TRY(hipMalloc((void **)&dst, bytes));                                  \
    HIP_TRY(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));                \
  } while (0)

extern "C" int sheet_ridges(const uint8_t *tiles, int tile_count, int d, int h,
                            int w, const int *ids, const float *xyz,
                            const float *reference, int count, float search,
                            float *snapped, float *normals, float *strength) {
  if (tile_count < 1 || count < 1 || d < 21 || h < 21 || w < 21 || search < 0 ||
      search > 4)
    return hipErrorInvalidValue;
  hipError_t status = hipSuccess;
  uint8_t *ct = NULL;
  int *index = NULL;
  float3 *points = NULL, *ref = NULL, *out = NULL, *n = NULL;
  float *score = NULL;
  size_t bytes = (size_t)count * sizeof(float3);
  UPLOAD(ct, tiles, (size_t)tile_count * d * h * w);
  UPLOAD(index, ids, (size_t)count * sizeof(int));
  UPLOAD(points, xyz, bytes);
  UPLOAD(ref, reference, bytes);
  HIP_TRY(hipMalloc((void **)&out, bytes));
  HIP_TRY(hipMalloc((void **)&n, bytes));
  HIP_TRY(hipMalloc((void **)&score, (size_t)count * sizeof(float)));
  ridge_kernel<<<(count + 127) / 128, 128>>>(ct, d, h, w, index, points, ref,
                                             count, search, out, n, score, nullptr);
  HIP_TRY(hipGetLastError());
  HIP_TRY(hipMemcpy(snapped, out, bytes, hipMemcpyDeviceToHost));
  HIP_TRY(hipMemcpy(normals, n, bytes, hipMemcpyDeviceToHost));
  HIP_TRY(
      hipMemcpy(strength, score, count * sizeof(float), hipMemcpyDeviceToHost));
done:
  (void)hipFree(ct);
  (void)hipFree(index);
  (void)hipFree(points);
  (void)hipFree(ref);
  (void)hipFree(out);
  (void)hipFree(n);
  (void)hipFree(score);
  return status;
}

static __device__ int neighbor(int i, int edge, int h, int w,
                               const uint8_t *valid) {
  int j = i;
  switch (edge) {
  case 0:
    if (i % w == 0)
      return -1;
    --j;
    break;
  case 1:
    if (i % w == w - 1)
      return -1;
    ++j;
    break;
  case 2:
    if (i < w)
      return -1;
    j -= w;
    break;
  case 3:
    if (i >= (h - 1) * w)
      return -1;
    j += w;
    break;
  }
  return valid[j] ? j : -1;
}

static __device__ float3 axis_vector(int i, int edge, int h, int w,
                                     const uint8_t *valid, const float3 *xyz) {
  int left = neighbor(i, edge, h, w, valid),
      right = neighbor(i, edge + 1, h, w, valid);
  float3 v = add(xyz[right < 0 ? i : right], mul(xyz[left < 0 ? i : left], -1));
  return mul(v, left >= 0 && right >= 0 ? 0.5f : 1.0f);
}

static __global__ void frames(int h, int w, const uint8_t *valid,
                              const float3 *xyz, const float3 *n, float3 *u,
                              float3 *v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h * w || !valid[i])
    return;
  float3 a = project(axis_vector(i, 0, h, w, valid, xyz), n[i]);
  float3 b = project(axis_vector(i, 2, h, w, valid, xyz), n[i]);
  float3 oriented = n[i];
  // Polar fit of the two edge directions to one orthonormal tangent frame.
  u[i] = unit(add(a, cross(b, oriented)));
  v[i] = cross(oriented, u[i]);
}

static __device__ void accumulate(float value, float *sum) {
  __shared__ float partial[128];
  int t = threadIdx.x;
  partial[t] = value;
  __syncthreads();
  for (int stride = 64; stride > 0; stride /= 2) {
    if (t < stride)
      partial[t] += partial[t + stride];
    __syncthreads();
  }
  if (t == 0)
    atomicAdd(sum, partial[0]);
}

static __global__ void rhs(int h, int w, float spacing, const uint8_t *valid,
                           const float3 *xyz, const float3 *n, const float3 *u,
                           const float3 *v, float3 *r, float3 *p, float *sum) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float3 force = make_float3(0, 0, 0);
  if (i < h * w) {
    if (valid[i]) {
      for (int edge = 0; edge < 4; ++edge) {
        int j = neighbor(i, edge, h, w, valid);
        if (j < 0)
          continue;
        const float3 *axis = edge < 2 ? u : v;
        float sign = edge % 2 ? 1 : -1;
        float3 goal = mul(add(axis[i], axis[j]), 0.5f * sign * spacing);
        force = add(force, add(add(xyz[j], mul(xyz[i], -1)), mul(goal, -1)));
      }
      force = project(force, n[i]);
    }
    r[i] = p[i] = force;
  }
  accumulate(dot(force, force), sum);
}

static __global__ void apply_system(int h, int w, const uint8_t *valid,
                                    const float3 *n, const float3 *p,
                                    float3 *ap, float *sum) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float product = 0;
  if (i < h * w && valid[i]) {
    // Small diagonal term removes the free translation of planar charts.
    float3 a = mul(p[i], 0.00005f);
    for (int edge = 0; edge < 4; ++edge) {
      int j = neighbor(i, edge, h, w, valid);
      if (j >= 0)
        a = add(a, add(p[i], mul(p[j], -1)));
    }
    ap[i] = project(a, n[i]);
    product = dot(p[i], ap[i]);
  }
  accumulate(product, sum);
}

static __global__ void cg_update(int count, const uint8_t *valid, float3 *x,
                                 float3 *r, const float3 *p, const float3 *ap,
                                 const float *rr, const float *denom,
                                 float *next) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float norm = 0;
  if (i < count && valid[i]) {
    float alpha = (*rr > 1e-14f && *denom > 1e-14f) ? *rr / *denom : 0;
    x[i] = add(x[i], mul(p[i], alpha));
    r[i] = add(r[i], mul(ap[i], -alpha));
    norm = dot(r[i], r[i]);
  }
  accumulate(norm, next);
}

static __global__ void cg_direction(int count, const uint8_t *valid,
                                    const float3 *r, float3 *p, const float *rr,
                                    const float *next) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && valid[i]) {
    float beta = *rr > 1e-14f ? *next / *rr : 0;
    p[i] = add(r[i], mul(p[i], beta));
  }
}

static __global__ void apply_step(int count, const uint8_t *valid,
                                  const float3 *n, const float3 *delta,
                                  float max_step, float3 *xyz) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && valid[i]) {
    float3 d = project(delta[i], n[i]);
    xyz[i] =
        add(xyz[i],
            mul(d, fminf(1.0f, max_step * rsqrtf(fmaxf(dot(d, d), 1e-16f)))));
  }
}

// Resolve concentrated shear and folds that the averaged ARAP edge targets
// can leave at individual cells. This update uses the original chart mask.
static __device__ float3 quad_gradient(int corner, int role, int h, int w,
                                       const uint8_t *valid, const float3 *xyz,
                                       const float3 *normal, float spacing) {
  int right = neighbor(corner, 1, h, w, valid);
  int down = neighbor(corner, 3, h, w, valid);
  if (right < 0 || down < 0 || !valid[down + 1])
    return make_float3(0, 0, 0);
  float3 u = mul(add(xyz[right], mul(xyz[corner], -1)), 1 / spacing);
  float3 v = mul(add(xyz[down], mul(xyz[corner], -1)), 1 / spacing);
  float3 n = normal[corner];
  float lu = sqrtf(fmaxf(dot(u, u), 0.04f));
  float lv = sqrtf(fmaxf(dot(v, v), 0.04f));
  float3 a = mul(u, 1 / lu), b = mul(v, 1 / lv);
  float cosine = dot(a, b);
  float shear = 2.4f * copysignf(fmaxf(0, fabsf(cosine) - 0.02f), cosine);
  // The differential shear gradient vanishes when u and v collapse onto the
  // same line. Seed a deterministic perpendicular escape direction there.
  float3 escape = make_float3(0, 0, 0);
  float3 residual = add(b, mul(a, -cosine));
  if (fabsf(cosine) > 0.45f && dot(residual, residual) < 0.04f) {
    float3 perpendicular = unit(cross(n, a));
    if (dot(perpendicular, b) < 0)
      perpendicular = mul(perpendicular, -1);
    escape = mul(add(b, mul(perpendicular, -1)), 1.5f);
  }
  float inverted = 1.5f * fminf(0, dot(cross(u, v), n) - 0.35f);
  float3 du =
      add(mul(add(b, mul(a, -cosine)), shear / lu), mul(cross(v, n), inverted));
  float3 dv =
      add(add(mul(add(a, mul(b, -cosine)), shear / lv),
              mul(cross(n, u), inverted)), escape);
  if (role == 1)
    return du;
  if (role == 2)
    return dv;
  return mul(add(du, dv), -1);
}

static __global__ void polish(int h, int w, float spacing, const uint8_t *valid,
                              const float3 *normal, const float3 *xyz,
                              float max_step, float3 *output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h * w)
    return;
  output[i] = xyz[i];
  if (!valid[i])
    return;
  float3 gradient = quad_gradient(i, 0, h, w, valid, xyz, normal, spacing);
  int left = neighbor(i, 0, h, w, valid);
  int up = neighbor(i, 2, h, w, valid);
  if (left >= 0)
    gradient = add(gradient,
                   quad_gradient(left, 1, h, w, valid, xyz, normal, spacing));
  if (up >= 0)
    gradient =
        add(gradient, quad_gradient(up, 2, h, w, valid, xyz, normal, spacing));
  for (int edge = 0; edge < 4; ++edge) {
    int j = neighbor(i, edge, h, w, valid);
    if (j < 0)
      continue;
    float3 d = mul(add(xyz[i], mul(xyz[j], -1)), 1 / spacing);
    float length = sqrtf(fmaxf(dot(d, d), 0.0001f));
    gradient = add(gradient, mul(d, (length - 1) / length));
  }
  float3 delta = project(gradient, normal[i]);
  float magnitude = sqrtf(fmaxf(dot(delta, delta), 1e-12f));
  float step = fminf(0.075f, 0.15f / magnitude);
  step = fminf(step, max_step / fmaxf(spacing * magnitude, 1e-8f));
  output[i] = add(xyz[i], mul(delta, -spacing * step));
}

static hipError_t arap_device(float3 *points, const float3 *n, const uint8_t *mask,
                              int h, int w, float spacing, int iterations, float max_step,
                              float3 *work, float *scalar) {
  int count = h * w, blocks = (count - 1) / 128 + 1;
  hipError_t status = hipSuccess;
  {
    float3 *u = work, *v = u + count, *r = v + count, *p = r + count,
           *ap = p + count, *x = ap + count;
    float *rr = scalar, *next = scalar + 1, *denom = scalar + 2;
    HIP_TRY(hipMemsetAsync(x, 0, (size_t)count * sizeof(float3)));
    HIP_TRY(hipMemsetAsync(rr, 0, sizeof(float)));
    frames<<<blocks, 128>>>(h, w, mask, points, n, u, v);
    rhs<<<blocks, 128>>>(h, w, spacing, mask, points, n, u, v, r, p, rr);
    for (int k = 0; k < iterations; ++k) {
      HIP_TRY(hipMemsetAsync(denom, 0, sizeof(float)));
      HIP_TRY(hipMemsetAsync(next, 0, sizeof(float)));
      apply_system<<<blocks, 128>>>(h, w, mask, n, p, ap, denom);
      cg_update<<<blocks, 128>>>(count, mask, x, r, p, ap, rr, denom, next);
      cg_direction<<<blocks, 128>>>(count, mask, r, p, rr, next);
      float *old = rr;
      rr = next;
      next = old;
    }
    apply_step<<<blocks, 128>>>(count, mask, n, x, max_step, points);
    for (int k = 0; k < 8; ++k) {
      float polish_limit = max_step * 0.01f;
      polish<<<blocks, 128>>>(h, w, spacing, mask, n, points,
                              polish_limit, x);
      polish<<<blocks, 128>>>(h, w, spacing, mask, n, x,
                              polish_limit, points);
    }
  }
  HIP_TRY(hipGetLastError());
done:
  return status;
}

extern "C" int sheet_arap_step(const float *xyz, const float *normals,
                               const uint8_t *valid, int h, int w,
                               float spacing, int iterations, float max_step,
                               float *output) {
  if (h < 2 || w < 2 || h > INT32_MAX / w || iterations < 1 || spacing <= 0 ||
      max_step <= 0)
    return hipErrorInvalidValue;
  int count = h * w;
  size_t bytes = (size_t)count * sizeof(float3);
  hipError_t status = hipSuccess;
  float3 *points = NULL, *n = NULL, *work = NULL;
  uint8_t *mask = NULL;
  float *scalar = NULL;
  UPLOAD(points, xyz, bytes);
  UPLOAD(n, normals, bytes);
  UPLOAD(mask, valid, (size_t)count);
  HIP_TRY(hipMalloc((void **)&work, 6 * bytes));
  HIP_TRY(hipMalloc((void **)&scalar, 3 * sizeof(float)));
  HIP_TRY(arap_device(points, n, mask, h, w, spacing, iterations, max_step, work, scalar));
  HIP_TRY(hipGetLastError());
  HIP_TRY(hipMemcpy(output, points, bytes, hipMemcpyDeviceToHost));
done:
  (void)hipFree(points);
  (void)hipFree(n);
  (void)hipFree(work);
  (void)hipFree(mask);
  (void)hipFree(scalar);
  return status;
}

static __global__ void prolong_tangent(int h, int w, int stride,
                                       const float3 *normal, const uint8_t *valid,
                                       const float3 *coarse, float3 *xyz) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h * w || !valid[i])
    return;
  int y = i / w, x = i % w;
  int cw = (w - 2) / stride + 2, ch = (h - 2) / stride + 2;
  int cy = min(y / stride, ch - 2), cx = min(x / stride, cw - 2);
  int y0 = cy * stride, x0 = cx * stride;
  // The final interval can be shorter than stride at the cropped chart edge.
  float fy = (float)(y - y0) / min(stride, h - 1 - y0);
  float fx = (float)(x - x0) / min(stride, w - 1 - x0);
  const float3 *a = coarse + cy * cw + cx;
  float3 top = add(mul(a[0], 1 - fx), mul(a[1], fx));
  float3 bottom = add(mul(a[cw], 1 - fx), mul(a[cw + 1], fx));
  float3 delta = add(mul(top, 1 - fy), mul(bottom, fy));
  xyz[i] = add(xyz[i], project(delta, normal[i]));
}

extern "C" int sheet_prolong_tangent(float *xyz, const float *normals,
                                    const uint8_t *valid, int h, int w,
                                    const float *correction, int stride) {
  if (h < 2 || w < 2 || h > INT32_MAX / w || stride < 1)
    return hipErrorInvalidValue;
  hipError_t status = hipSuccess;
  size_t count = (size_t)h * w, bytes = count * sizeof(float3);
  size_t coarse = (size_t)((h - 2) / stride + 2) * ((w - 2) / stride + 2);
  float3 *points = NULL, *n = NULL, *delta = NULL;
  uint8_t *mask = NULL;
  UPLOAD(points, xyz, bytes);
  UPLOAD(n, normals, bytes);
  UPLOAD(mask, valid, count);
  UPLOAD(delta, correction, coarse * sizeof(float3));
  prolong_tangent<<<(count + 127) / 128, 128>>>(h, w, stride, n, mask, delta, points);
  HIP_TRY(hipGetLastError());
  HIP_TRY(hipMemcpy(xyz, points, bytes, hipMemcpyDeviceToHost));
done:
  (void)hipFree(points);
  (void)hipFree(n);
  (void)hipFree(mask);
  (void)hipFree(delta);
  return status;
}

#include "hip_sheet_resident.inc"
#include "hip_sheet_trim.inc"
#include "hip_composite_snap.inc"
