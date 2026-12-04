#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
/* Sorted packed XYZ cells, with a cell width equal to the search radius. */
int stitch_nearest(const float *points, const int64_t *keys, int count,
                   const float *queries, int query_count, float radius,
                   int32_t *matches);
/* Packed XYZ pairs. Returns squared distance so the caller can mask outliers. */
int stitch_overlap(const float *a, const float *b, int count, float cutoff,
                   uint8_t *outlier, double *rms, int32_t *outlier_count);
/* Inverse affine warp with a bilinear coarse correction and source mask. */
int stitch_resample(const float *source, const uint8_t *mask, int sh, int sw,
                    const double *correction, int ch, int cw, const double *affine,
                    int h, int w, float *xyz, uint8_t *valid);
/* Peel non-bridging boundary/seam vertices. Each nonzero pinhole entry counts
   its proposed quads, which the caller enables after verifying CT support. */
int stitch_clean(float *xyz, uint8_t *valid, const uint8_t *seam,
                 uint8_t *pinhole, int h, int w, float cosine);
#ifdef __cplusplus
}
#endif
