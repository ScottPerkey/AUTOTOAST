#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
/* Closest point on certified quad triangles. Each hit returns distance,
   tangential residual, source UV indices, and the triangle unit normal. */
int stitch_match_surface(const float *xyz, int count, int width,
                         const int64_t *keys, const int32_t *anchors, int n,
                         const float *query, int nq, float radius, float cell,
                         float *result);
/* Triangle rasterization on a regular UV grid.
   Status 0 is uncovered, 1 is supported, and 2 is a layer conflict. */
int stitch_uv_raster(const float *xyz, const float *uv, const uint8_t *mask,
                         int sh, int sw, int h, int w, float layer_distance,
                         float *result, float *normals, uint8_t *status);
/* Peel non-bridging vertices incident to metric defects. Each nonzero pinhole entry counts
   its proposed quads, which the caller enables after verifying CT support. */
int stitch_clean(float *xyz, uint8_t *valid, const uint8_t *fold,
                 uint8_t *pinhole, int h, int w, float cosine, float min_spacing, float max_spacing);
#ifdef __cplusplus
}
#endif
