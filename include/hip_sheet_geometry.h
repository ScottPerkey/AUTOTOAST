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
/* For marching, bridge_mask flags predicted intervals excluded from mask.
   The welded path accepts a null bridge_mask. */
int sheet_resident(const float *xyz, const float *normals, const uint8_t *valid,
                   int h, int w, int spacing, int steps, int iterations, int welded,
                   const int *bounds, const int *volume, sheet_load_tiles load,
                   float *output, uint8_t *mask, uint8_t *bridge_mask, int *output_width);

#ifdef __cplusplus
}
#endif
#endif
