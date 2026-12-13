# Volumetric ink v6

Run from the repository root with the ROCm Python environment active and the
audited v5 reviewed crop cache present.

```bash
python tools/prepare_3d_ink_v6.py
python tools/train_3d_ink.py --v6 --epochs 18 --workers 4
python tools/train_3d_ink.py --v6 --export-calibrated --max-training-spill 0.25
python tools/eval_3d_unfolded.py --w044 --tta \
  --checkpoint checkpoints/ink3d_v6/spill_calibrated.pt \
  --output outputs/ink3d_v6_w044_holdout
python -m py_compile tools/*.py
```

The run uses all 499 reviewed v5 crops, with 323 from PHerc0139, 80 from
PHerc1667, 64 from PHercParis4, and 32 from PHerc0814. Training samples each
scroll with equal probability and applies 3D axis permutations, flips, gamma
and scanner contrast augmentation, and light noise. The 48 original w044
crops keep their CT, labels, normals and UV coordinates byte for byte. The
training audit checks PHerc0139 input boxes against the original 160³ holdout
contexts and excludes both names of the held-out segment.

The corpus contains zero PHerc0306B cubes. The local w074 and 25mm maps both
use TRACE v3B, whose training manifest includes w044. The earlier TRACE
releases share an `ink_9um` initialization trained on the same segment, which
appears as `pherc0139-w028` in the aligned pack and as `w044` in the native pack.
The v6 manifest records the local reports and checkpoint SHA-256. Training
accepts only human-reviewed targets for this holdout, which also excludes
Studio Soft-loss. [TRACE training manifest](https://github.com/Jashann/vesuvius-scrolling/blob/main/runs/trace_manifest_v3.json)
[TRACE model card](https://github.com/Jashann/vesuvius-scrolling/blob/main/MODEL_CARD.md)
[Initialization training data](https://huggingface.co/scrollprize/ink_9um#training-data)
[Label aliases](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/README.md)

Each training cube retains its reviewed centers and gains zero-target voxels
at normal distances of 2.5 through 4.5 voxels, inclusive. The rasterizer
uses the closest sampled surface point and a 1.5-voxel tangential support
radius. The resulting 12,293,723 gap voxels carry weight 0.5 in BCE and
Dice. Other unlabeled voxels carry weight zero. The reviewed centers retain
unit weight, and the normal-tolerant auxiliary loss still uses the reviewed
annotations. The class weight stays at 1.129553. The initial calibration
matches the scroll-balanced prevalence of the reviewed training centers at
threshold 0.5. The second fit raises the logit cutoff until the single-view
training spill proxy is at most 25%, weighting all scrolls equally. The fit
reads the ±4 and ±6 probes at reviewed ink points without adding loss
supervision at those locations.

The model consumes per-crop z-scored CT, z-scored 3D central-difference
gradient magnitude, and z-scored 3D Gaussian difference (`σ=1.0 − σ=2.5`
voxels). Both training and inference compute the channels with the same
PyTorch implementation using replicated crop edges. The U-Net packs each
2³ voxel neighborhood per channel into its stem and emits one ink logit per
voxel. Four-view TTA uses the original, a 90° XY rotation, an X flip and a Y
flip. Each view's probabilities are mapped back to the original crop
coordinates before averaging. Raw CT inference accepts the same `--tta` flag
with `--checkpoint checkpoints/ink3d_v6/spill_calibrated.pt`.

## Local results

The 18-epoch run used ROCm 6.4 on `gfx1201`. Each row below uses the same
48 w044 crops, 291,658 surface pixels, and 134,309 reviewed ink pixels.
The spill proxy reports how often the peak at offsets −6, −4, +4, and +6
voxels from a reviewed ink pixel reaches the 0.5 probability threshold.

| Checkpoint and inference | Exact AUROC | ±1 slab AUROC | ±1 slab recall | Exact positive fraction | Spill | Mean peak spill score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v5 prevalence calibration, single view | 0.5495 | 0.5532 | 55.62% | 41.73% | 72.32% | 0.5243 |
| v6 prevalence calibration, single view | 0.5290 | 0.5230 | 54.99% | 40.80% | 54.09% | 0.5054 |
| v6 prevalence calibration, four views | 0.5308 | 0.5240 | 55.69% | 42.31% | 55.01% | 0.5059 |
| v6 spill-capped calibration, four views | 0.5307 | 0.5238 | 25.00% | 17.21% | 20.29% | 0.4112 |

The prevalence-calibrated model missed the requested 35% spill threshold.
That result prompted the second operating-point fit, which used only the
training predictions. Both v6 operating points use the same epoch-18 model
weights. The spill-capped point meets the threshold with lower slab recall,
and the slab AUROC remains below v5's. The ground truth and probabilities for
this operating point are in
`outputs/ink3d_v6_w044_holdout/w044_gt_vs_v6_pred.png`, with numerical
metrics alongside and the prevalence-calibrated rendering in the
`prevalence_calibrated` subdirectory. The unfolded probabilities do not show
reliably legible letterforms.
