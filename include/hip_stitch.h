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
/* Cache the certified quad index on the device across directed overlap queries. */
int stitch_surface_index(const float *xyz, const uint8_t *mask, int h, int w,
                         float cell, void **handle);
void stitch_surface_free(void *handle);
int stitch_surface_query(const void *handle, const float *query, int n,
                         float radius, float *result);
/* Radius-limited XYZ nearest neighbors; misses return index -1 and infinity. */
int stitch_nearest_rim(const float *left, int nl, const float *right, int nr,
                       float radius, int *nearest, double *distance);
/* Reuse a rim index across box-clipped queries. Free it with stitch_surface_free. */
int stitch_rim_index(const float *points, int count, float radius, void **handle);
int stitch_rim_query(const void *handle, const float *left, int count,
                     const double *low, const double *high, int *nearest, double *distance);
/* Area-weighted normals for selected flat vertex IDs, or all vertices if IDs
   is null. Valid vertices lacking a quad borrow their closest UV normal. */
int stitch_vertex_normals(const float *xyz, const uint8_t *valid, int h, int w,
                          const int *ids, int count, float *normals);
/* Cross-owner suppression in descending squared clearance and ascending input
   index order. Each output is 1 for retained or 2 for suppressed. */
int stitch_deduplicate(const float *xyz, const int *owner, const int *clearance,
                       int count, float radius, uint8_t *keep);
/* Regular-grid coverage, weighted affine fits and cubic spline evaluation. */
int stitch_grid(const float *uv, const float *xyz, const float *normals,
                const int *owners, int n, int h, int w, float support,
                float *grid, float *normal_grid, uint8_t *valid, int *owner);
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
