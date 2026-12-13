# Volumetric ink v5

Run from the repository root with the ROCm Python environment active.

```bash
python tools/prepare_3d_ink_v5.py
python tools/train_3d_ink.py --epochs 15 --workers 4
python tools/eval_3d_unfolded.py --w044 --output outputs/ink3d_v5_w044_holdout
```

The builder uses the v4 reviewed cache under `outputs/ink3d_native0139_pilot`.
It requires the exact cube manifest from the comparison at `99ee41e` and
registers w044 surface UV coordinates against that cache. The same 48 cube
IDs and 96³ scoring footprints use centered 128³ model inputs. The exclusion
audit checks PHerc0139 training input boxes against all original 160³ w044
context boxes. PHerc0139 training uses the native label pack. PHercParis4,
PHerc0814, and the additional PHerc1667 segments pair aligned labels with the
published level-2 CT pyramid. The original PHerc1667 crops retain the v4 native
box average. The manifest records the source URL and half-open native XYZ
bounds of each crop, including level-2 inputs. The builder samples up to 96
nonempty mask tiles per added aligned segment, retaining up to eight crops
per segment and up to 32 for PHerc0814.

Only rasterized reviewed surface centers carry exact-voxel loss. Ink and
blank papyrus both have unit supervision weight. Voxels with conflicting
binary annotations are ignored. The SE3D-ASPP model receives all voxels in
the 128³ input. It packs each 2³ neighborhood into channels, then unpacks the
output to one logit per voxel. Both entry points use per-crop CT z-scores
and subtract a saved global offset from ink logits before reporting
probabilities. Epoch logs use the class-weight log odds. The deployed
`calibrated.pt` fits a single 0.5 operating point by matching the
scroll-balanced positive call rate to the annotated prevalence on training
voxels. The auxiliary loss samples seven points over ±1.5 voxels along each
annotated normal.

The local holdout report contains exact-voxel metrics and the v4-compatible
±1 voxel max projection. Its spill proxy measures the peak probability at
±4 and ±6 voxels from labeled ink pixels. The proxy samples off-surface
voxels because the holdout has no annotated adjacent-wrap target.

The optional PHerc0306B builder uses Studio Soft-loss probabilities from
w074 and 25mm, normalized between the 50th and 99.5th percentiles. It writes
`datasets/ink3d_reviewed_v5/studio_subset.json`. The inherited Expanded9 corpus
includes w044 under both the native name and the aligned alias
`pherc0139-w028`. The reviewed+Studio arm fails the fixed-w044 exclusion
audit with these weights. All five source scrolls pass the separate prize
exclusion audit.
[Studio training records](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/blob/bf66f753176792a966bca17822629fb8821f20c8/studio-multiscroll-cpt-20261023/reference/orientation-expanded9.json)
[Grand Prize scroll list](https://scrollprize.org/prizes#2027-grand-prize)

## Local run results

The 15-epoch ROCm `gfx1201` run used 499 training cubes, with 323 from
PHerc0139, 80 from PHerc1667, 64 from PHercParis4, and 32 from PHerc0814.
The training mask contained 1,269,306 positive and 1,433,748 negative
voxels, giving `pos_weight = 1.129553`. The separately built Studio
subset has 24 cubes each from w074 and 25mm.

All rows below use the same 48 w044 crops and 291,658 scored surface
pixels, including 134,309 reviewed ink pixels. Threshold metrics use 0.5.

| Run and surface readout | AUROC | AP | Dice | Precision | Recall | Positive fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v4 reviewed native, ±1 voxel slab | 0.5194 | 0.4761 | 0.6306 | 0.4605 | 1.0000 | 100.00% |
| v5 epoch 15 calibrated, exact voxel | 0.5495 | 0.4945 | 0.4754 | 0.5001 | 0.4531 | 41.73% |
| v5 epoch 15 calibrated, ±1 voxel slab | 0.5532 | 0.4943 | 0.5269 | 0.5006 | 0.5562 | 51.16% |

The off-surface probe had a mean peak score of 0.5243 and a 72.32%
positive rate. The rendered prediction does not show reliably legible
letterforms. The operating-point fit yields a 43.96% positive rate on
scroll-balanced training voxels. The epoch logs retain the class-weight-only
measurements, which include near-saturated early slab predictions.

The calibrated checkpoint is `checkpoints/ink3d_v5/calibrated.pt`.
The two unfolded PNGs and `w044_metrics.json` are in
`outputs/ink3d_v5_w044_holdout`. The contrast view stretches only the
display. A raw CT inference smoke test on one held-out cube matched all
128³ cached-crop probabilities exactly.
