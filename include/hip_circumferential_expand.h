#ifndef HIP_CIRCUMFERENTIAL_EXPAND_H
#define HIP_CIRCUMFERENTIAL_EXPAND_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct CircumferentialWorkspace CircumferentialWorkspace;
int circumferential_workspace_create(int rows, int patch_d, int patch_h,
                                     int patch_w,
                                     CircumferentialWorkspace **output);
void circumferential_workspace_destroy(CircumferentialWorkspace *workspace);
int circumferential_expand_step(CircumferentialWorkspace *workspace,
                                const uint8_t *ct, const uint8_t *mask,
                                const float *base, const float *tangent,
                                const float *normal, const float *origin,
                                const float *profile_template,
                                float step_length, float *output, float *delta,
                                uint8_t *accepted, float *quality);
#ifdef __cplusplus
}
#endif
#endif
