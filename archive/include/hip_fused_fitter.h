#ifndef HIP_FUSED_FITTER_H
#define HIP_FUSED_FITTER_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
  int32_t batch_size, rows, cols, field_height, field_width, iterations;
  double learning_rate, trust_radius, gradient_scale, metric_weight;
  double bending_U_weight, bending_Z_weight, orientation_weight;
  double stretch_Z_weight, proximity_weight, grad_clip_norm;
} FusedBranchConfig;

enum { FUSED_BRANCH_BUFFER_COUNT = 17 };

typedef struct {
  void *device_buffers[FUSED_BRANCH_BUFFER_COUNT];
  size_t capacity_bytes[FUSED_BRANCH_BUFFER_COUNT];
} FusedBranchWorkspace;

void fused_branch_workspace_init(FusedBranchWorkspace *ws);
int fused_branch_workspace_reserve(FusedBranchWorkspace *ws,
                                   const FusedBranchConfig *cfg);
void fused_branch_workspace_free(FusedBranchWorkspace *ws);

/* Host-buffer ABI. Device memory is owned by the reusable workspace. */
int launch_fused_branch_adam_two_phase_ws(
    const FusedBranchConfig *cfg, const double *h_fields,
    const double *h_reference_xy, const double *h_init_primary_xy,
    const double *h_template_prof, const double *h_reference_u,
    const double *h_zs, const double *h_polarity, const uint8_t *h_free_mask,
    const uint8_t *h_active_mask, const int32_t *h_tan_a,
    const int32_t *h_tan_b, FusedBranchWorkspace *workspace,
    double *h_out_primary_xy, double *h_out_primary_loss,
    int32_t *h_out_winner_idx, double *h_out_stab_xy, double *h_out_stab_loss);
#ifdef __cplusplus
}
#endif
#endif
