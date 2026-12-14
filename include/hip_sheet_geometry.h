#ifndef HIP_SHEET_GEOMETRY_H
#define HIP_SHEET_GEOMETRY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed-size ZYX CT tiles; XYZ queries are local to their tile. Output normals
   are signed to the reference, and strength is zero without normal-axis NMS. */
int sheet_ridges(const uint8_t *tiles, int tile_count, int depth, int height,
                 int width, const int *tile_index, const float *xyz,
                 const float *reference, int count, float search,
                 float *snapped, float *normals, float *strength);

/* One global ARAP local/global iteration. The caller applies CT ridge
   projection between iterations. Invalid vertices do not enter the system. */
int sheet_arap_step(const float *xyz, const float *normals,
                    const uint8_t *valid, int height, int width, float spacing,
                    int iterations, float max_step, float *output);

/* Bilinear lift on the decimated UV lattice, with fine tangent projection. */
int sheet_prolong_tangent(float *xyz, const float *normals, const uint8_t *valid,
                          int height, int width, const float *correction, int stride);

/* Demand-load 84x84x52 haloed CT tiles. The availability byte marks cached
   128-cubed source chunks touching the tile, with bit index z*4+y*2+x. */
typedef int (*sheet_load_tiles)(const int *xyz_keys, int count, uint8_t *tiles,
                                uint8_t *availability);
/* Persistent CT for initial ridge queries and the bidirectional Stage 1 march.
   The trace returns 512 slots per seed, with the start at slot 255 supplied by
   the caller, and two arrays of supported lengths (left followed by right). */
int sheet_ct_create(const int *bounds, const int *volume, sheet_load_tiles load,
                    void **handle);
/* Use the complete bounded crop's stencil margin and stricter front transport. */
int sheet_ct_set_bounded(void *handle, int smoothing);
/* Mark the interior corridor around already certified chart vertices. */
int sheet_cube_block(void *handle, const float *xyz, int count);
int sheet_cube_block_radius(void *handle, const float *xyz, int count, float radius);
int sheet_cube_clear_blocks(void *handle);
/* Grow a tangent seed in both UV directions, then apply resident ARAP.
   Caller allocates (side + 2*steps)^2 output slots. Shape zero means too small. */
int sheet_cube_chart(void *handle, const float *xyz, const float *normals,
                     const uint8_t *valid, int side, int steps, int minimum,
                     int iterations, float *output, float *directions,
                     uint8_t *mask, int *shape);
int sheet_cube_chart_mode(void *handle, const float *xyz, const float *normals,
                          const uint8_t *valid, int side, int steps, int minimum,
                          int iterations, int bridge_holes, float *output,
                          float *directions, uint8_t *mask, int *shape);
void sheet_ct_free(void *handle);
int sheet_ct_trim(void *handle);
int sheet_seed_queries(void *handle, const float *xyz, int count,
                       float *points, float *normals, float *scores);
int sheet_ct_queries(void *handle, const float *xyz, const float *reference,
                     int count, float search, float *points, float *normals,
                     float *scores);
/* Pass center_xy to trace in a cylindrical seed cross-section. */
int sheet_trace_anchors(void *handle, const float *starts, const float *normals,
                        int count, const float *bounds, const float *center_xy, float *points,
                        float *directions, uint8_t *support, int *lengths);
/* Boundary peel. One pass updates the supplied mask in place; the caller
   keeps its largest connected component before requesting the next pass. */
int sheet_trim_create(const float *xyz, int height, int width, void **handle);
int sheet_trim_pass(void *handle, uint8_t *mask, int *changed);
void sheet_trim_free(void *handle);
typedef struct {
  int vertices, edges, quads, bad_spacing, bad_jacobian;
  float min_spacing, max_spacing, min_area, max_cosine;
} sheet_geometry_metrics;
int sheet_chart_metrics(const float *xyz, const uint8_t *mask, int h, int w,
                        float min_spacing, float max_spacing, int masked,
                        sheet_geometry_metrics *output);
int sheet_chart_violations(const float *xyz, const uint8_t *mask, int h, int w,
                           float min_spacing, float max_spacing, float max_cosine,
                           int orientation_only, uint8_t *output);
/* Search CT profile peaks. Flags 1 and 2 select the narrow and wide ranges.
   The output is a signed normal offset or a nonfinite value for a miss. */
int sheet_composite_shifts(void *handle, const float *xyz, const float *normals,
                           const uint8_t *flags, int count, int steps, float *shifts);
/* For marching, bridge_mask flags predicted intervals excluded from mask.
   The welded path accepts a positive fractional spacing and a null bridge_mask. */
int sheet_resident(const float *xyz, const float *normals, const uint8_t *valid,
                   int h, int w, float spacing, int steps, int iterations, int welded,
                   const int *bounds, const int *volume, sheet_load_tiles load,
                   float *output, uint8_t *mask, uint8_t *bridge_mask, int *output_width);
/* Reuse a CT directory between charts within the same bounds and source. */
int sheet_resident_cached(void *handle, const float *xyz, const float *normals,
                          const uint8_t *valid, int h, int w, float spacing,
                          int steps, int iterations, int welded, int stiff, float *output,
                          uint8_t *mask, uint8_t *bridge_mask, int *output_width);

#ifdef __cplusplus
}
#endif
#endif
