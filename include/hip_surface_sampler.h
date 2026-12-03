#ifndef HIP_SURFACE_SAMPLER_H
#define HIP_SURFACE_SAMPLER_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

int sample_surface_depth_stack_hip(const uint8_t *h_vol, int32_t vz, int32_t vy,
                                   int32_t vx, const double *h_pts_xyz,
                                   const double *h_norms_xyz,
                                   const uint8_t *h_valid, int32_t th,
                                   int32_t tw, const double *h_offsets,
                                   int32_t n_offsets, uint8_t *h_out_stack,
                                   uint8_t *h_out_valid);

/* Align the stack to the outward density drop on the selected normal face. */
int sample_recto_depth_stack_hip(
    const uint8_t *vol, int32_t vz, int32_t vy, int32_t vx,
    const double *pts, const double *norms, const uint8_t *valid,
    int32_t th, int32_t tw, const double *offsets, int32_t n_offsets,
    uint8_t *stack, uint8_t *coverage, int32_t side);

#ifdef __cplusplus
}
#endif
#endif
