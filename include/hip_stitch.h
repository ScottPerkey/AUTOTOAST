#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
/* Sorted packed XYZ cells, with a cell width equal to the search radius. */
int stitch_nearest(const float *points, const int64_t *keys, int count,
                   const float *queries, int query_count, float radius,
                   int32_t *matches);
/* Triangle rasterization on the regular (s_theta,z) grid.
   Status 0 is uncovered, 1 is supported, and 2 is a layer conflict. */
int stitch_spiral_raster(const float *xyz, const float *uv, const uint8_t *mask,
                         int sh, int sw, int h, int w, float layer_distance,
                         float *result, uint8_t *status);
/* Peel non-bridging boundary/seam vertices. Each nonzero pinhole entry counts
   its proposed quads, which the caller enables after verifying CT support. */
int stitch_clean(float *xyz, uint8_t *valid, const uint8_t *seam,
                 uint8_t *pinhole, int h, int w, float cosine);
#ifdef __cplusplus
}
#endif
