#include "hip_fused_fitter.h"
#include <float.h>
#include <hip/hip_runtime.h>
#include <math.h>

#define BLOCK_THREADS 256
#define NUM_OFFSETS 9
#define WORKSPACE_DOUBLES_PER_FIT (6 + NUM_OFFSETS)

/* Fixed-reference projection bounds, shared by initialization and every Adam
 * update. Scaling toward the reference also preserves the image ROI bounds. */
#ifndef PROFILE6_NORMAL_TRUST_RADIUS
#define PROFILE6_NORMAL_TRUST_RADIUS 0.75
#endif
#define PROFILE6_TANGENTIAL_TRUST_RADIUS 1.5
__device__ void project_reference_displacement(const double *reference,
                                               const int32_t *ta,
                                               const int32_t *tb, int cols,
                                               int i, int width, int height,
                                               double *px, double *py) {
  int row = i / cols, a = row * cols + ta[i], b = row * cols + tb[i];
  double tx = reference[2 * b] - reference[2 * a];
  double ty = reference[2 * b + 1] - reference[2 * a + 1];
  double length = hypot(tx, ty);
  if (length <= 1e-12) {
    *px = reference[2 * i];
    *py = reference[2 * i + 1];
    return;
  }
  tx /= length;
  ty /= length;
  double nx = -ty, ny = tx, rx = reference[2 * i], ry = reference[2 * i + 1];
  double dx = *px - rx, dy = *py - ry, dn = dx * nx + dy * ny,
         dt = dx * tx + dy * ty;
  dn = fmax(-PROFILE6_NORMAL_TRUST_RADIUS,
            fmin(PROFILE6_NORMAL_TRUST_RADIUS, dn));
  dt = fmax(-PROFILE6_TANGENTIAL_TRUST_RADIUS,
            fmin(PROFILE6_TANGENTIAL_TRUST_RADIUS, dt));
  dx = dn * nx + dt * tx;
  dy = dn * ny + dt * ty;
  double scale = 1.0;
  if (dx > 0)
    scale = fmin(scale, ((double)(width - 17) - rx) / dx);
  if (dx < 0)
    scale = fmin(scale, (16.0 - rx) / dx);
  if (dy > 0)
    scale = fmin(scale, ((double)(height - 17) - ry) / dy);
  if (dy < 0)
    scale = fmin(scale, (16.0 - ry) / dy);
  scale = fmax(0.0, fmin(1.0, scale));
  *px = rx + scale * dx;
  *py = ry + scale * dy;
}

__device__ __forceinline__ double clamp_val(double x, double lo, double hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

__device__ __forceinline__ double relu_val(double x) {
  return x > 0.0 ? x : 0.0;
}

__device__ void bilinear_sample_grad(const double *__restrict__ img, int H,
                                     int W, double px, double py,
                                     double *out_val, double *out_dval_dpx,
                                     double *out_dval_dpy) {
  double cx = clamp_val(px, 0.0, (double)(W - 1));
  double cy = clamp_val(py, 0.0, (double)(H - 1));
  int x0 = (int)floor(cx), y0 = (int)floor(cy);
  int x1 = x0 + 1 < W ? x0 + 1 : W - 1;
  int y1 = y0 + 1 < H ? y0 + 1 : H - 1;
  double fx = cx - (double)x0, fy = cy - (double)y0;
  double v00 = img[y0 * W + x0], v10 = img[y0 * W + x1];
  double v01 = img[y1 * W + x0], v11 = img[y1 * W + x1];
  *out_val = (1.0 - fx) * (1.0 - fy) * v00 + fx * (1.0 - fy) * v10 +
             (1.0 - fx) * fy * v01 + fx * fy * v11;
  double gx = (1.0 - fy) * (v10 - v00) + fy * (v11 - v01);
  double gy = (1.0 - fx) * (v01 - v00) + fx * (v11 - v10);
  *out_dval_dpx = (px >= 0.0 && px <= (double)(W - 1)) ? gx : 0.0;
  *out_dval_dpy = (py >= 0.0 && py <= (double)(H - 1)) ? gy : 0.0;
}

__device__ double block_reduce_sum(double val, double *s_red) {
  int tid = threadIdx.x;
  s_red[tid] = val;
  __syncthreads();
  for (int stride = BLOCK_THREADS / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      s_red[tid] += s_red[tid + stride];
    __syncthreads();
  }
  double total = s_red[0];
  __syncthreads();
  return total;
}
__device__ void solve_single_fit_lds(
    const FusedBranchConfig *cfg, const double *__restrict__ fields_b,
    const double *__restrict__ ref_xy_b, const double *__restrict__ init_xy,
    const double *__restrict__ tmpl_b, const double *__restrict__ ref_u_b,
    const double *__restrict__ zs_b, double polarity,
    const uint8_t *__restrict__ free_b, const uint8_t *__restrict__ active_b,
    const int32_t *__restrict__ tan_a_b, const int32_t *__restrict__ tan_b_b,
    double *__restrict__ out_xy, double *__restrict__ out_loss,
    double *lds_pool, double *__restrict__ g_ws) {
  const int R = cfg->rows, C = cfg->cols, N = R * C;
  const int H = cfg->field_height, W = cfg->field_width, tid = threadIdx.x;
  double *xy_x = lds_pool, *xy_y = xy_x + N, *grad_x = xy_y + N,
         *grad_y = grad_x + N;
  double *norm_x = grad_y + N, *norm_y = norm_x + N, *inv_tl = norm_y + N,
         *s_red = inv_tl + N;
  double *m_x = g_ws, *m_y = m_x + N, *v_x = m_y + N, *v_y = v_x + N;
  double *best_x = v_y + N, *best_y = best_x + N;
  double *profile = best_y + N;

  for (int i = tid; i < N; i += BLOCK_THREADS) {
    double rx = ref_xy_b[2 * i], ry = ref_xy_b[2 * i + 1];
    double ix = init_xy[2 * i], iy = init_xy[2 * i + 1];
    if (free_b[i]) {
      project_reference_displacement(ref_xy_b, tan_a_b, tan_b_b, C, i, W, H,
                                     &ix, &iy);
    } else {
      ix = rx;
      iy = ry;
    }
    xy_x[i] = best_x[i] = ix;
    xy_y[i] = best_y[i] = iy;
    m_x[i] = m_y[i] = v_x[i] = v_y[i] = 0.0;
  }
  __syncthreads();

  int free_count = 0;
  for (int i = 0; i < N; ++i)
    if (free_b[i])
      free_count++;
  const double inv_free = free_count > 0 ? (1.0 / (double)free_count) : 0.0;
  const double offsets[NUM_OFFSETS] = {-6.0, -4.5, -3.0, -1.5, 0.0,
                                       1.5,  3.0,  4.5,  6.0};
  double best_loss = DBL_MAX;

  for (int iter = 0; iter <= cfg->iterations; ++iter) {
    for (int i = tid; i < N; i += BLOCK_THREADS) {
      grad_x[i] = grad_y[i] = 0.0;
      int r = i / C, ca = tan_a_b[i], cb = tan_b_b[i];
      double tx = xy_x[r * C + cb] - xy_x[r * C + ca];
      double ty = xy_y[r * C + cb] - xy_y[r * C + ca];
      double tlen = hypot(tx, ty), inv_l = tlen > 1e-8 ? (1.0 / tlen) : 1e8;
      inv_tl[i] = tlen > 1e-8 ? inv_l : 0.0;
      norm_x[i] = -(ty * inv_l);
      norm_y[i] = tx * inv_l;
    }
    __syncthreads();
    double local_free_energy = 0.0;
    for (int i = tid; i < N; i += BLOCK_THREADS) {
      int r = i / C, c = i % C;
      double px0 = xy_x[i], py0 = xy_y[i], nx = norm_x[i], ny = norm_y[i];
      const double *img0 = fields_b + ((size_t)r * 3 + 0) * H * W;
      const double *img1 = fields_b + ((size_t)r * 3 + 1) * H * W;
      const double *img2 = fields_b + ((size_t)r * 3 + 2) * H * W;
      double mean_p = 0.0;
      for (int k = 0; k < NUM_OFFSETS; ++k) {
        double val, unused_gx, unused_gy;
        bilinear_sample_grad(img0, H, W, px0 + offsets[k] * nx,
                             py0 + offsets[k] * ny, &val, &unused_gx,
                             &unused_gy);
        profile[i * NUM_OFFSETS + k] = val;
        mean_p += val;
      }
      mean_p /= (double)NUM_OFFSETS;
      double norm_sq = 0.0;
      for (int k = 0; k < NUM_OFFSETS; ++k) {
        double d = profile[i * NUM_OFFSETS + k] - mean_p;
        norm_sq += d * d;
      }
      double pnorm = sqrt(norm_sq),
             inv_pnorm = pnorm > 1e-8 ? (1.0 / pnorm) : 0.0;
      double sim = 0.0;
      for (int k = 0; k < NUM_OFFSETS; ++k) {
        sim += (profile[i * NUM_OFFSETS + k] - mean_p) * inv_pnorm *
               tmpl_b[i * NUM_OFFSETS + k];
      }

      double gx_mid, dgx_dx, dgx_dy, gy_mid, dgy_dx, dgy_dy;
      bilinear_sample_grad(img1, H, W, px0, py0, &gx_mid, &dgx_dx, &dgx_dy);
      bilinear_sample_grad(img2, H, W, px0, py0, &gy_mid, &dgy_dx, &dgy_dy);
      double signed_val = polarity * (gx_mid * nx + gy_mid * ny);
      double scaled_s = signed_val / cfg->gradient_scale,
             clamped_s = clamp_val(scaled_s, 0.0, 1.0);
      double e_img = 0.6 * (1.0 - clamped_s) + 0.2 * (1.0 - sim);
      double dx_ref = (px0 - ref_xy_b[2 * i]) / cfg->trust_radius;
      double dy_ref = (py0 - ref_xy_b[2 * i + 1]) / cfg->trust_radius;
      double v_energy = e_img + cfg->proximity_weight * 0.5 *
                                    (dx_ref * dx_ref + dy_ref * dy_ref);

      if (c > 0 && active_b[i] && active_b[i - 1]) {
        double ux = px0 - xy_x[i - 1], uy = py0 - xy_y[i - 1],
               len = fmax(hypot(ux, uy), 1e-8);
        double m_t = len / 4.0 - 1.0,
               o_t = relu_val(0.5 -
                              (ux * ref_u_b[2 * (r * (C - 1) + c - 1)] +
                               uy * ref_u_b[2 * (r * (C - 1) + c - 1) + 1]) /
                                  len);
        v_energy += 0.5 * (m_t * m_t * cfg->metric_weight +
                           o_t * o_t * cfg->orientation_weight);
      }
      if (c + 1 < C && active_b[i] && active_b[i + 1]) {
        double ux = xy_x[i + 1] - px0, uy = xy_y[i + 1] - py0,
               len = fmax(hypot(ux, uy), 1e-8);
        double m_t = len / 4.0 - 1.0,
               o_t = relu_val(0.5 - (ux * ref_u_b[2 * (r * (C - 1) + c)] +
                                     uy * ref_u_b[2 * (r * (C - 1) + c) + 1]) /
                                        len);
        v_energy += 0.5 * (m_t * m_t * cfg->metric_weight +
                           o_t * o_t * cfg->orientation_weight);
      }
      if (c > 0 && c + 1 < C && active_b[i - 1] && active_b[i] &&
          active_b[i + 1]) {
        double bux = (xy_x[i + 1] - 2.0 * px0 + xy_x[i - 1]) * 0.25,
               buy = (xy_y[i + 1] - 2.0 * py0 + xy_y[i - 1]) * 0.25;
        v_energy += cfg->bending_U_weight * 0.5 * (bux * bux + buy * buy);
      }
      if (r > 0 && r + 1 < R && active_b[i - C] && active_b[i] &&
          active_b[i + C]) {
        double dz0 = zs_b[r] - zs_b[r - 1], dz1 = zs_b[r + 1] - zs_b[r];
        double dvx = (xy_x[i + C] - px0) / dz1 - (px0 - xy_x[i - C]) / dz0;
        double dvy = (xy_y[i + C] - py0) / dz1 - (py0 - xy_y[i - C]) / dz0;
        v_energy += cfg->bending_Z_weight * 0.5 * (dvx * dvx + dvy * dvy);
      }
      if (r > 0 && active_b[i - C] && active_b[i]) {
        double dz = zs_b[r] - zs_b[r - 1], vx = (px0 - xy_x[i - C]) / dz,
               vy = (py0 - xy_y[i - C]) / dz;
        double st = sqrt(1.0 + vx * vx + vy * vy), rs = relu_val(st - 1.5);
        v_energy += 0.5 * cfg->stretch_Z_weight *
                    (rs * rs + 0.02 * (st - 1.0) * (st - 1.0));
      }
      if (r + 1 < R && active_b[i] && active_b[i + C]) {
        double dz = zs_b[r + 1] - zs_b[r], vx = (xy_x[i + C] - px0) / dz,
               vy = (xy_y[i + C] - py0) / dz;
        double st = sqrt(1.0 + vx * vx + vy * vy), rs = relu_val(st - 1.5);
        v_energy += 0.5 * cfg->stretch_Z_weight *
                    (rs * rs + 0.02 * (st - 1.0) * (st - 1.0));
      }
      if (free_b[i]) {
        local_free_energy += v_energy;
        double w = inv_free, d_esim = -0.2 * w;
        double d_es = (scaled_s > 0.0 && scaled_s < 1.0)
                          ? (-0.6 * w / cfg->gradient_scale)
                          : 0.0;
        double gx_acc = w * cfg->proximity_weight * dx_ref / cfg->trust_radius +
                        d_es * polarity * (dgx_dx * nx + dgy_dx * ny);
        double gy_acc = w * cfg->proximity_weight * dy_ref / cfg->trust_radius +
                        d_es * polarity * (dgx_dy * nx + dgy_dy * ny);
        double d_enx = d_es * polarity * gx_mid,
               d_eny = d_es * polarity * gy_mid;
        if (inv_pnorm > 0.0) {
          for (int k = 0; k < NUM_OFFSETS; ++k) {
            double val, gx, gy;
            bilinear_sample_grad(img0, H, W, px0 + offsets[k] * nx,
                                 py0 + offsets[k] * ny, &val, &gx, &gy);
            double pk_c = (profile[i * NUM_OFFSETS + k] - mean_p) * inv_pnorm;
            double coeff =
                d_esim * inv_pnorm * (tmpl_b[i * NUM_OFFSETS + k] - sim * pk_c);
            gx_acc += coeff * gx;
            gy_acc += coeff * gy;
            d_enx += coeff * gx * offsets[k];
            d_eny += coeff * gy * offsets[k];
          }
        }
        atomicAdd(&grad_x[i], gx_acc);
        atomicAdd(&grad_y[i], gy_acc);
        if (inv_tl[i] > 0.0) {
          int ca = tan_a_b[i], cb = tan_b_b[i];
          double utx = norm_y[i], uty = -norm_x[i];
          double dtx =
              inv_tl[i] * (d_enx * (utx * uty) + d_eny * (1.0 - utx * utx));
          double dty =
              inv_tl[i] * (d_enx * (-(1.0 - uty * uty)) + d_eny * (-utx * uty));
          atomicAdd(&grad_x[r * C + cb], dtx);
          atomicAdd(&grad_y[r * C + cb], dty);
          atomicAdd(&grad_x[r * C + ca], -dtx);
          atomicAdd(&grad_y[r * C + ca], -dty);
        }
        if (c > 0 && active_b[i] && active_b[i - 1]) {
          double ux = px0 - xy_x[i - 1], uy = py0 - xy_y[i - 1],
                 len = fmax(hypot(ux, uy), 1e-8);
          double dm = w * cfg->metric_weight * (len / 4.0 - 1.0) * 0.25 / len;
          atomicAdd(&grad_x[i], dm * ux);
          atomicAdd(&grad_y[i], dm * uy);
          atomicAdd(&grad_x[i - 1], -dm * ux);
          atomicAdd(&grad_y[i - 1], -dm * uy);
          double rux = ref_u_b[2 * (r * (C - 1) + c - 1)],
                 ruy = ref_u_b[2 * (r * (C - 1) + c - 1) + 1];
          double dot_u = (ux * rux + uy * ruy) / len;
          if (dot_u < 0.5) {
            double dc = -w * cfg->orientation_weight * (0.5 - dot_u);
            double dux = dc * (rux / len - dot_u * ux / (len * len)),
                   duy = dc * (ruy / len - dot_u * uy / (len * len));
            atomicAdd(&grad_x[i], dux);
            atomicAdd(&grad_y[i], duy);
            atomicAdd(&grad_x[i - 1], -dux);
            atomicAdd(&grad_y[i - 1], -duy);
          }
        }
        if (c + 1 < C && active_b[i] && active_b[i + 1]) {
          double ux = xy_x[i + 1] - px0, uy = xy_y[i + 1] - py0,
                 len = fmax(hypot(ux, uy), 1e-8);
          double dm = w * cfg->metric_weight * (len / 4.0 - 1.0) * 0.25 / len;
          atomicAdd(&grad_x[i + 1], dm * ux);
          atomicAdd(&grad_y[i + 1], dm * uy);
          atomicAdd(&grad_x[i], -dm * ux);
          atomicAdd(&grad_y[i], -dm * uy);
          double rux = ref_u_b[2 * (r * (C - 1) + c)],
                 ruy = ref_u_b[2 * (r * (C - 1) + c) + 1];
          double dot_u = (ux * rux + uy * ruy) / len;
          if (dot_u < 0.5) {
            double dc = -w * cfg->orientation_weight * (0.5 - dot_u);
            double dux = dc * (rux / len - dot_u * ux / (len * len)),
                   duy = dc * (ruy / len - dot_u * uy / (len * len));
            atomicAdd(&grad_x[i + 1], dux);
            atomicAdd(&grad_y[i + 1], duy);
            atomicAdd(&grad_x[i], -dux);
            atomicAdd(&grad_y[i], -duy);
          }
        }
        if (c > 0 && c + 1 < C && active_b[i - 1] && active_b[i] &&
            active_b[i + 1]) {
          double bux = (xy_x[i + 1] - 2.0 * px0 + xy_x[i - 1]) * 0.25,
                 buy = (xy_y[i + 1] - 2.0 * py0 + xy_y[i - 1]) * 0.25;
          double db = w * cfg->bending_U_weight * 0.25;
          atomicAdd(&grad_x[i + 1], db * bux);
          atomicAdd(&grad_y[i + 1], db * buy);
          atomicAdd(&grad_x[i], -2.0 * db * bux);
          atomicAdd(&grad_y[i], -2.0 * db * buy);
          atomicAdd(&grad_x[i - 1], db * bux);
          atomicAdd(&grad_y[i - 1], db * buy);
        }
        if (r > 0 && r + 1 < R && active_b[i - C] && active_b[i] &&
            active_b[i + C]) {
          double dz0 = zs_b[r] - zs_b[r - 1], dz1 = zs_b[r + 1] - zs_b[r];
          double dvx = w * cfg->bending_Z_weight *
                       ((xy_x[i + C] - px0) / dz1 - (px0 - xy_x[i - C]) / dz0);
          double dvy = w * cfg->bending_Z_weight *
                       ((xy_y[i + C] - py0) / dz1 - (py0 - xy_y[i - C]) / dz0);
          atomicAdd(&grad_x[i + C], dvx / dz1);
          atomicAdd(&grad_y[i + C], dvy / dz1);
          atomicAdd(&grad_x[i], -dvx / dz1 - dvx / dz0);
          atomicAdd(&grad_y[i], -dvy / dz1 - dvy / dz0);
          atomicAdd(&grad_x[i - C], dvx / dz0);
          atomicAdd(&grad_y[i - C], dvy / dz0);
        }
        if (r > 0 && active_b[i - C] && active_b[i]) {
          double dz = zs_b[r] - zs_b[r - 1], vx = (px0 - xy_x[i - C]) / dz,
                 vy = (py0 - xy_y[i - C]) / dz;
          double st = sqrt(1.0 + vx * vx + vy * vy);
          double ds =
              w * 0.5 * cfg->stretch_Z_weight *
              ((st > 1.5 ? 2.0 * (st - 1.5) : 0.0) + 0.04 * (st - 1.0)) / st;
          atomicAdd(&grad_x[i], ds * vx / dz);
          atomicAdd(&grad_y[i], ds * vy / dz);
          atomicAdd(&grad_x[i - C], -ds * vx / dz);
          atomicAdd(&grad_y[i - C], -ds * vy / dz);
        }
        if (r + 1 < R && active_b[i] && active_b[i + C]) {
          double dz = zs_b[r + 1] - zs_b[r], vx = (xy_x[i + C] - px0) / dz,
                 vy = (xy_y[i + C] - py0) / dz;
          double st = sqrt(1.0 + vx * vx + vy * vy);
          double ds =
              w * 0.5 * cfg->stretch_Z_weight *
              ((st > 1.5 ? 2.0 * (st - 1.5) : 0.0) + 0.04 * (st - 1.0)) / st;
          atomicAdd(&grad_x[i + C], ds * vx / dz);
          atomicAdd(&grad_y[i + C], ds * vy / dz);
          atomicAdd(&grad_x[i], -ds * vx / dz);
          atomicAdd(&grad_y[i], -ds * vy / dz);
        }
      }
    }
    __syncthreads();
    double total_loss = block_reduce_sum(local_free_energy, s_red) * inv_free;
    if (total_loss < best_loss) {
      best_loss = total_loss;
      for (int i = tid; i < N; i += BLOCK_THREADS) {
        best_x[i] = xy_x[i];
        best_y[i] = xy_y[i];
      }
    }
    if (iter == cfg->iterations)
      break;
    double local_g_sq = 0.0;
    for (int i = tid; i < N; i += BLOCK_THREADS)
      if (free_b[i])
        local_g_sq += grad_x[i] * grad_x[i] + grad_y[i] * grad_y[i];
    double g_norm = sqrt(block_reduce_sum(local_g_sq, s_red));
    double clip = (g_norm > cfg->grad_clip_norm)
                      ? (cfg->grad_clip_norm / (g_norm + 1e-6))
                      : 1.0;
    double bc1 = 1.0 - pow(0.9, (double)(iter + 1)),
           bc2 = 1.0 - pow(0.999, (double)(iter + 1));
    for (int i = tid; i < N; i += BLOCK_THREADS) {
      if (free_b[i]) {
        double gx = grad_x[i] * clip, gy = grad_y[i] * clip;
        m_x[i] = 0.9 * m_x[i] + 0.1 * gx;
        m_y[i] = 0.9 * m_y[i] + 0.1 * gy;
        v_x[i] = 0.999 * v_x[i] + 0.001 * gx * gx;
        v_y[i] = 0.999 * v_y[i] + 0.001 * gy * gy;
        double nx_v = xy_x[i] - cfg->learning_rate * (m_x[i] / bc1) /
                                    (sqrt(v_x[i] / bc2) + 1e-8);
        double ny_v = xy_y[i] - cfg->learning_rate * (m_y[i] / bc1) /
                                    (sqrt(v_y[i] / bc2) + 1e-8);
        double rx = ref_xy_b[2 * i], ry = ref_xy_b[2 * i + 1];
        project_reference_displacement(ref_xy_b, tan_a_b, tan_b_b, C, i, W, H,
                                       &nx_v, &ny_v);
        xy_x[i] = nx_v;
        xy_y[i] = ny_v;
      }
    }
    __syncthreads();
  }
  for (int i = tid; i < N; i += BLOCK_THREADS) {
    out_xy[2 * i] = best_x[i];
    out_xy[2 * i + 1] = best_y[i];
  }
  if (tid == 0)
    *out_loss = best_loss;
}
__global__ void fused_phase1_primary_kernel(
    FusedBranchConfig cfg, const double *__restrict__ d_fields,
    const double *__restrict__ d_reference_xy,
    const double *__restrict__ d_init_primary_xy,
    const double *__restrict__ d_template_prof,
    const double *__restrict__ d_reference_u, const double *__restrict__ d_zs,
    const double *__restrict__ d_polarity,
    const uint8_t *__restrict__ d_free_mask,
    const uint8_t *__restrict__ d_active_mask,
    const int32_t *__restrict__ d_tan_a, const int32_t *__restrict__ d_tan_b,
    double *__restrict__ d_workspace, double *__restrict__ d_out_primary_xy,
    double *__restrict__ d_out_primary_loss) {
  extern __shared__ double lds_pool[];
  int b = blockIdx.x, f = blockIdx.y, N = cfg.rows * cfg.cols;
  solve_single_fit_lds(
      &cfg,
      d_fields + (size_t)b * cfg.rows * 3 * cfg.field_height * cfg.field_width,
      d_reference_xy + (size_t)b * N * 2,
      d_init_primary_xy + ((size_t)b * 3 + f) * N * 2,
      d_template_prof + (size_t)b * N * NUM_OFFSETS,
      d_reference_u + (size_t)b * cfg.rows * (cfg.cols - 1) * 2,
      d_zs + (size_t)b * cfg.rows, d_polarity[b], d_free_mask + (size_t)b * N,
      d_active_mask + (size_t)b * N, d_tan_a + (size_t)b * N,
      d_tan_b + (size_t)b * N, d_out_primary_xy + ((size_t)b * 3 + f) * N * 2,
      d_out_primary_loss + ((size_t)b * 3 + f), lds_pool,
      d_workspace + ((size_t)b * 3 + f) * WORKSPACE_DOUBLES_PER_FIT * N);
}

__global__ void fused_phase2_stability_kernel(
    FusedBranchConfig cfg, const double *__restrict__ d_fields,
    const double *__restrict__ d_reference_xy,
    const double *__restrict__ d_out_primary_xy,
    const double *__restrict__ d_out_primary_loss,
    const double *__restrict__ d_template_prof,
    const double *__restrict__ d_reference_u, const double *__restrict__ d_zs,
    const double *__restrict__ d_polarity,
    const uint8_t *__restrict__ d_free_mask,
    const uint8_t *__restrict__ d_active_mask,
    const int32_t *__restrict__ d_tan_a, const int32_t *__restrict__ d_tan_b,
    double *__restrict__ d_workspace, int32_t *__restrict__ d_out_winner_idx,
    double *__restrict__ d_out_stab_xy, double *__restrict__ d_out_stab_loss) {
  extern __shared__ double lds_pool[];
  int b = blockIdx.x, s = blockIdx.y, C = cfg.cols, N = cfg.rows * C,
      tid = threadIdx.x;
  double l0 = d_out_primary_loss[b * 3], l1 = d_out_primary_loss[b * 3 + 1],
         l2 = d_out_primary_loss[b * 3 + 2];
  int win = (l1 < l0 && l1 <= l2) ? 1 : ((l2 < l0 && l2 < l1) ? 2 : 0);
  if (s == 0 && tid == 0)
    d_out_winner_idx[b] = win;
  const double *w_xy = d_out_primary_xy + ((size_t)b * 3 + win) * N * 2;
  const int32_t *ta = d_tan_a + (size_t)b * N, *tb = d_tan_b + (size_t)b * N;
  double shift = (s == 0) ? -2.0 : 2.0;
  double *s_init = lds_pool + 7 * N + BLOCK_THREADS;
  for (int i = tid; i < N; i += BLOCK_THREADS) {
    int r = i / C;
    double tx = w_xy[2 * (r * C + tb[i])] - w_xy[2 * (r * C + ta[i])];
    double ty = w_xy[2 * (r * C + tb[i]) + 1] - w_xy[2 * (r * C + ta[i]) + 1];
    double tl = fmax(hypot(tx, ty), 1e-8);
    s_init[2 * i] = w_xy[2 * i] + shift * (-ty / tl);
    s_init[2 * i + 1] = w_xy[2 * i + 1] + shift * (tx / tl);
  }
  __syncthreads();
  solve_single_fit_lds(
      &cfg,
      d_fields + (size_t)b * cfg.rows * 3 * cfg.field_height * cfg.field_width,
      d_reference_xy + (size_t)b * N * 2, s_init,
      d_template_prof + (size_t)b * N * NUM_OFFSETS,
      d_reference_u + (size_t)b * cfg.rows * (cfg.cols - 1) * 2,
      d_zs + (size_t)b * cfg.rows, d_polarity[b], d_free_mask + (size_t)b * N,
      d_active_mask + (size_t)b * N, ta, tb,
      d_out_stab_xy + ((size_t)b * 2 + s) * N * 2,
      d_out_stab_loss + ((size_t)b * 2 + s), lds_pool,
      d_workspace + ((size_t)b * 3 + s) * WORKSPACE_DOUBLES_PER_FIT * N);
}

enum {
  BUF_FIELDS = 0,
  BUF_REFERENCE_XY,
  BUF_INITIAL_XY,
  BUF_TEMPLATE,
  BUF_REFERENCE_U,
  BUF_ZS,
  BUF_POLARITY,
  BUF_FREE_MASK,
  BUF_ACTIVE_MASK,
  BUF_TAN_A,
  BUF_TAN_B,
  BUF_OPTIMIZER,
  BUF_PRIMARY_XY,
  BUF_PRIMARY_LOSS,
  BUF_WINNER,
  BUF_STABILITY_XY,
  BUF_STABILITY_LOSS
};

static void fused_branch_release_buffer(void *buffer) {
  hipError_t error;
  if (!buffer)
    return;
  error = hipFree(buffer);
  (void)error;
}

extern "C" void fused_branch_workspace_init(FusedBranchWorkspace *ws) {
  int i;
  if (!ws)
    return;
  for (i = 0; i < FUSED_BRANCH_BUFFER_COUNT; ++i) {
    ws->device_buffers[i] = NULL;
    ws->capacity_bytes[i] = 0;
  }
}

extern "C" int fused_branch_workspace_reserve(FusedBranchWorkspace *ws,
                                              const FusedBranchConfig *cfg) {
  size_t need[FUSED_BRANCH_BUFFER_COUNT];
  void *staged[FUSED_BRANCH_BUFFER_COUNT];
  size_t B, R, C, H, W, N;
  int i, rc;
  if (!ws || !cfg || cfg->batch_size <= 0 || cfg->rows <= 0 || cfg->cols <= 1 ||
      cfg->field_height <= 0 || cfg->field_width <= 0)
    return -1;
  B = (size_t)cfg->batch_size;
  R = (size_t)cfg->rows;
  C = (size_t)cfg->cols;
  H = (size_t)cfg->field_height;
  W = (size_t)cfg->field_width;
  N = R * C;
  need[BUF_FIELDS] = B * R * 3 * H * W * sizeof(double);
  need[BUF_REFERENCE_XY] = B * N * 2 * sizeof(double);
  need[BUF_INITIAL_XY] = B * 3 * N * 2 * sizeof(double);
  need[BUF_TEMPLATE] = B * N * NUM_OFFSETS * sizeof(double);
  need[BUF_REFERENCE_U] = B * R * (C - 1) * 2 * sizeof(double);
  need[BUF_ZS] = B * R * sizeof(double);
  need[BUF_POLARITY] = B * sizeof(double);
  need[BUF_FREE_MASK] = B * N * sizeof(uint8_t);
  need[BUF_ACTIVE_MASK] = B * N * sizeof(uint8_t);
  need[BUF_TAN_A] = B * N * sizeof(int32_t);
  need[BUF_TAN_B] = B * N * sizeof(int32_t);
  need[BUF_OPTIMIZER] = B * 3 * WORKSPACE_DOUBLES_PER_FIT * N * sizeof(double);
  need[BUF_PRIMARY_XY] = need[BUF_INITIAL_XY];
  need[BUF_PRIMARY_LOSS] = B * 3 * sizeof(double);
  need[BUF_WINNER] = B * sizeof(int32_t);
  need[BUF_STABILITY_XY] = B * 2 * N * 2 * sizeof(double);
  need[BUF_STABILITY_LOSS] = B * 2 * sizeof(double);
  for (i = 0; i < FUSED_BRANCH_BUFFER_COUNT; ++i)
    staged[i] = NULL;
  for (i = 0; i < FUSED_BRANCH_BUFFER_COUNT; ++i) {
    if (need[i] <= ws->capacity_bytes[i])
      continue;
    rc = (int)hipMalloc(&staged[i], need[i]);
    if (rc != (int)hipSuccess) {
      int j;
      for (j = 0; j < FUSED_BRANCH_BUFFER_COUNT; ++j)
        fused_branch_release_buffer(staged[j]);
      return rc;
    }
  }
  for (i = 0; i < FUSED_BRANCH_BUFFER_COUNT; ++i) {
    if (!staged[i])
      continue;
    fused_branch_release_buffer(ws->device_buffers[i]);
    ws->device_buffers[i] = staged[i];
    ws->capacity_bytes[i] = need[i];
  }
  return (int)hipSuccess;
}

extern "C" void fused_branch_workspace_free(FusedBranchWorkspace *ws) {
  int i;
  if (!ws)
    return;
  for (i = 0; i < FUSED_BRANCH_BUFFER_COUNT; ++i) {
    fused_branch_release_buffer(ws->device_buffers[i]);
    ws->device_buffers[i] = NULL;
    ws->capacity_bytes[i] = 0;
  }
}

extern "C" int launch_fused_branch_adam_two_phase_ws(
    const FusedBranchConfig *cfg, const double *h_fields,
    const double *h_reference_xy, const double *h_init_primary_xy,
    const double *h_template_prof, const double *h_reference_u,
    const double *h_zs, const double *h_polarity, const uint8_t *h_free_mask,
    const uint8_t *h_active_mask, const int32_t *h_tan_a,
    const int32_t *h_tan_b, FusedBranchWorkspace *workspace,
    double *h_out_primary_xy, double *h_out_primary_loss,
    int32_t *h_out_winner_idx, double *h_out_stab_xy, double *h_out_stab_loss) {
  size_t B, R, C, H, W, N, s_f, s_xy, s_ip, s_tm, s_ru, s_z, s_p;
  size_t s_u8, s_i32, s_pl, s_wi, s_sx, s_sl, lds_bytes;
  double *d_f, *d_rxy, *d_ip, *d_tm, *d_ru, *d_z, *d_p, *d_ws;
  double *d_opx, *d_opl, *d_osx, *d_osl;
  uint8_t *d_fm, *d_am;
  int32_t *d_ta, *d_tb, *d_wi;
  hipError_t err;
  int reserve_rc;
  if (!cfg || !workspace || !h_fields || !h_reference_xy ||
      !h_init_primary_xy || !h_template_prof || !h_reference_u || !h_zs ||
      !h_polarity || !h_free_mask || !h_active_mask || !h_tan_a || !h_tan_b ||
      !h_out_primary_xy || !h_out_primary_loss || !h_out_winner_idx ||
      !h_out_stab_xy || !h_out_stab_loss)
    return -1;
  reserve_rc = fused_branch_workspace_reserve(workspace, cfg);
  if (reserve_rc != (int)hipSuccess)
    return reserve_rc;
  B = (size_t)cfg->batch_size;
  R = (size_t)cfg->rows;
  C = (size_t)cfg->cols;
  H = (size_t)cfg->field_height;
  W = (size_t)cfg->field_width;
  N = R * C;
  s_f = B * R * 3 * H * W * sizeof(double);
  s_xy = B * N * 2 * sizeof(double);
  s_ip = B * 3 * N * 2 * sizeof(double);
  s_tm = B * N * NUM_OFFSETS * sizeof(double);
  s_ru = B * R * (C - 1) * 2 * sizeof(double);
  s_z = B * R * sizeof(double);
  s_p = B * sizeof(double);
  s_u8 = B * N * sizeof(uint8_t);
  s_i32 = B * N * sizeof(int32_t);
  s_pl = B * 3 * sizeof(double);
  s_wi = B * sizeof(int32_t);
  s_sx = B * 2 * N * 2 * sizeof(double);
  s_sl = B * 2 * sizeof(double);
  d_f = (double *)workspace->device_buffers[BUF_FIELDS];
  d_rxy = (double *)workspace->device_buffers[BUF_REFERENCE_XY];
  d_ip = (double *)workspace->device_buffers[BUF_INITIAL_XY];
  d_tm = (double *)workspace->device_buffers[BUF_TEMPLATE];
  d_ru = (double *)workspace->device_buffers[BUF_REFERENCE_U];
  d_z = (double *)workspace->device_buffers[BUF_ZS];
  d_p = (double *)workspace->device_buffers[BUF_POLARITY];
  d_fm = (uint8_t *)workspace->device_buffers[BUF_FREE_MASK];
  d_am = (uint8_t *)workspace->device_buffers[BUF_ACTIVE_MASK];
  d_ta = (int32_t *)workspace->device_buffers[BUF_TAN_A];
  d_tb = (int32_t *)workspace->device_buffers[BUF_TAN_B];
  d_ws = (double *)workspace->device_buffers[BUF_OPTIMIZER];
  d_opx = (double *)workspace->device_buffers[BUF_PRIMARY_XY];
  d_opl = (double *)workspace->device_buffers[BUF_PRIMARY_LOSS];
  d_wi = (int32_t *)workspace->device_buffers[BUF_WINNER];
  d_osx = (double *)workspace->device_buffers[BUF_STABILITY_XY];
  d_osl = (double *)workspace->device_buffers[BUF_STABILITY_LOSS];

  err = hipMemcpy(d_f, h_fields, s_f, hipMemcpyHostToDevice);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(d_rxy, h_reference_xy, s_xy, hipMemcpyHostToDevice);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(d_ip, h_init_primary_xy, s_ip, hipMemcpyHostToDevice);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(d_tm, h_template_prof, s_tm, hipMemcpyHostToDevice);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(d_ru, h_reference_u, s_ru, hipMemcpyHostToDevice);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(d_z, h_zs, s_z, hipMemcpyHostToDevice);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(d_p, h_polarity, s_p, hipMemcpyHostToDevice);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(d_fm, h_free_mask, s_u8, hipMemcpyHostToDevice);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(d_am, h_active_mask, s_u8, hipMemcpyHostToDevice);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(d_ta, h_tan_a, s_i32, hipMemcpyHostToDevice);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(d_tb, h_tan_b, s_i32, hipMemcpyHostToDevice);
  if (err != hipSuccess)
    return (int)err;

  lds_bytes = (size_t)(9 * N + BLOCK_THREADS) * sizeof(double);
  dim3 block = {BLOCK_THREADS, 1, 1};
  hipLaunchKernelGGL(fused_phase1_primary_kernel,
                     ((dim3){(unsigned int)cfg->batch_size, 3, 1}), block,
                     lds_bytes, 0, *cfg, d_f, d_rxy, d_ip, d_tm, d_ru, d_z, d_p,
                     d_fm, d_am, d_ta, d_tb, d_ws, d_opx, d_opl);
  err = hipGetLastError();
  if (err != hipSuccess)
    return (int)err;
  hipLaunchKernelGGL(fused_phase2_stability_kernel,
                     ((dim3){(unsigned int)cfg->batch_size, 2, 1}), block,
                     lds_bytes, 0, *cfg, d_f, d_rxy, d_opx, d_opl, d_tm, d_ru,
                     d_z, d_p, d_fm, d_am, d_ta, d_tb, d_ws, d_wi, d_osx,
                     d_osl);
  err = hipGetLastError();
  if (err != hipSuccess)
    return (int)err;

  err = hipMemcpy(h_out_primary_xy, d_opx, s_ip, hipMemcpyDeviceToHost);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(h_out_primary_loss, d_opl, s_pl, hipMemcpyDeviceToHost);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(h_out_winner_idx, d_wi, s_wi, hipMemcpyDeviceToHost);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(h_out_stab_xy, d_osx, s_sx, hipMemcpyDeviceToHost);
  if (err != hipSuccess)
    return (int)err;
  err = hipMemcpy(h_out_stab_loss, d_osl, s_sl, hipMemcpyDeviceToHost);
  if (err != hipSuccess)
    return (int)err;
  err = hipDeviceSynchronize();
  return (int)err;
}
