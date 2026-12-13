# Official DINOVOL frozen transfer

The 3D Ink Detection Prize deadline is January 10, 2027 at 11:59 p.m.
Pacific. Its organizer-checkpoint exception covers the self-supervised
DINOVOL release used here. The supervised decoder sources are PHerc0139,
PHerc1667, and PHercParis4, outside the 13 prize evaluation scrolls.
[3D Ink Detection Prize rules](https://scrollprize.org/prizes#3d-ink-detection-prize)

## Provenance and split

- Organizer model `scrollprize/dinovol_v2_ps8_with_paris4_352500`, revision
  `6a8cccbafef191a966da815e22ff5c6eae075aae`. File
  `dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt` is the slim
  step-352500 EMA teacher checkpoint. The published Git LFS SHA-256
  `e041ca870dd2570f8a44d1dd26db1197b3f74121f62023bc774fbc9d40e51a59`
  matched the download. The model card lists PHerc0139 and PHerc0814 among
  its self-supervised pretraining scrolls. These holdouts apply to
  supervised decoder training and calibration.
  [Official EMA teacher model card](https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500)
- Villa architecture revision `4ea26d9cbfc1778c68e0875c21c1f670922deba1`.
  Strict loaded 215,859,168 backbone parameters. Frozen forward and native
  voxel prediction passed a finite-value and shape test on `gfx1201`,
  PyTorch 2.9.1+ROCm 6.4, with bfloat16 autocast.
- Dataset `ink3d_reviewed_v7`, manifest SHA-256
  `4c30d6eec44dbfbaddaa1c7c56e744fcf590921e89e4d1035cedd4d6da499057`.
  Of 6,884 audited crops, the 121 PHerc0814 crops are a whole-scroll
  development cohort. The supervised pool therefore has 6,763 crops.
  The separate 48 w044 test crops contain 291,658 reviewed surface
  pixels, including 134,309 ink pixels. The existing v7 audit excludes the
  high-resolution alias `pherc0139-w028` and geometry-overlapping crops.
  [Dataset and exclusion audit](ink3d_v7.md)

| Scroll | Supervised crops | Draws per epoch |
| --- | ---: | ---: |
| PHerc0139 | 2,413 | 256 |
| PHerc1667 | 1,790 | 256 |
| PHercParis4 | 2,560 | 256 |

## Training and evaluation

The frozen backbone operates on the entire original 128³ CT crop.
Crop-normalized CT uses the median and scaled MAD on every fourth voxel
along each axis. The decoder projects the contextual 8³-patch tokens and
packed unaveraged CT voxel values into a compact 3D convolutional head.
The 171,112 decoder parameters produce 512 separate logits per token cell,
then rearrange them into one logit per input voxel. The model consumes CT
only. It uses the meshes solely to place reviewed training labels and to
unfold benchmark predictions.

Training uses 256 draws per training scroll per epoch, deterministic
per-scroll shuffled cycles, seed 39044, `pos_weight = 1.377`, AdamW,
and weighted BCE plus Dice on the reviewed sparse targets. Ten epochs
cover all 6,763 eligible training crops. Calibration matches the
scroll-balanced prevalence of reviewed centers from a fixed 256 training
crops per scroll. The development scroll and w044 contribute no threshold
statistics. The development score is calculated on the reviewed 3D targets.

The w044 evaluation follows the v8 single-view footprint. It blends with
24-voxel Hann overlap and samples both the exact voxel and the maximum
over a ±1-voxel surface slab. Spill is peak predicted ink on labeled ink
surface pixels displaced along the normal. Both models are compared at the shared offsets −6, −4, +4 and +6 voxels
and with intermediate offsets −5 and +5 added. The v8 six-offset rerun
exactly reproduced the baseline single-view slab metrics. The requested comparison values 0.5522
AUROC and 0.5016 AP match the local v8 single-view slab run. The v8 training used all four reviewed scrolls
and 20 epochs. The comparison fixes the w044 test footprint, and the
training cohort, schedule, and architecture all differ.

## Reproduce

Place the pinned checkpoint in `checkpoints/organizer/` and the
`dinovol/` directory from the pinned Villa revision in
`checkpoints/organizer/villa-dinovol/`. Run with the ROCm Python environment.

```bash
python tools/train_dinovol_3d_ink.py --probe
python tools/train_dinovol_3d_ink.py
python tools/eval_3d_unfolded.py --w044 --checkpoint checkpoints/ink3d_v8/calibrated.pt \
  --spill-offsets -6 -5 -4 4 5 6 --output outputs/ink3d_dinovol_w044_holdout/v8_six_offsets
python -m py_compile tools/*.py
```

The run writes training and calibrated weights under
`checkpoints/ink3d_dinovol/` and reports under
`outputs/ink3d_dinovol_w044_holdout/`.

## w044 results

| Model | Exact AUROC | Exact AP | ±1 slab AUROC | ±1 slab AP | ±1 slab recall | Spill at ±4 and ±6 | Spill at ±4, ±5 and ±6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v8 single view | 0.5515 | 0.5019 | 0.5522 | 0.5016 | 59.06% | 66.66% | 67.55% |
| DINOVOL frozen transfer | 0.5422 | 0.4896 | 0.5411 | 0.4886 | 28.80% | 38.45% | 38.53% |

DINOVOL's slab AUROC and AP declined by 0.0111 and 0.0130. Spill at the
shared offsets declined by 28.21 percentage points, alongside a 30.26
point drop in slab recall. DINOVOL called 27.03% of the slab pixels ink,
compared with 54.47% for v8 and 46.05% reviewed prevalence. These rates
describe the models at their respective training-calibrated operating
points. At all six offsets, the mean peak probabilities were 0.55198 for v8
and 0.50954 for DINOVOL.

The training-only calibration used 5,841,955 reviewed centers across
768 training crops. It matched 40.353% predicted positive calls to
40.347% scroll-balanced prevalence, using a logit shift of 0.4111328125.
On the separate PHerc0814 development scroll, exact reviewed-voxel
AUROC was 0.6389 and AP was 0.5485 over 3,534,593 labeled voxels.

The full metrics are in `w044_metrics.json`. The contrast image
`w044_gt_vs_dinovol_pred_contrast.png` uses the 5th–95th prediction
percentiles for display. Its score footprint is the same as the
numeric evaluation.
