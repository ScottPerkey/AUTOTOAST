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

#ifdef __cplusplus
}
#endif
#endif
