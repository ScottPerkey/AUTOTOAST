#ifndef HIP_CORRIDOR_GRID_H
#define HIP_CORRIDOR_GRID_H
#include <stdint.h>
typedef struct CorridorGrid CorridorGrid;
#ifdef __cplusplus
extern "C" {
#endif
int corridor_grid_create(int triangle_capacity, int node_capacity,
                         int point_capacity, const float *origin_xyz,
                         const int32_t *dimensions, float cell_size,
                         CorridorGrid **output);
int corridor_grid_append(CorridorGrid *grid, int count, const float *triangles,
                         const int32_t *owners);
/* Lower bound to foreign triangles (owner differs), capped at cell_size.
 * owner < 0 includes every triangle. All buffers are host pointers. */
int corridor_grid_distance(CorridorGrid *grid, int count, const float *points,
                           int owner, float *distance);
int corridor_grid_triangle_min(CorridorGrid *grid, const float *triangles,
                               int count, int owner, float *minimum);
void corridor_grid_destroy(CorridorGrid *grid);
#ifdef __cplusplus
}
#endif
#endif
