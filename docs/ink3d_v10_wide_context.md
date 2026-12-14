# Wider-context v10 3D ink benchmark

The probe ran one synchronized bfloat16 forward, backward and AdamW update on ROCm `gfx1201` with PyTorch `2.9.1+rocm6.4`. It used the frozen organizer DINOVOL initialization, trained the final block and token normalization at an initial LR of `1e-5`, and trained the 18-channel structure-tensor fusion decoder at `3e-4`. AdamW weight decay was `1e-3`. Backbone and decoder activation checkpointing were enabled. Each probe used the first completely cached training crop of its size in a fresh process. The elapsed times include first-step overhead.

| Crop | Peak allocated bytes | Peak reserved bytes | Elapsed seconds |
| --- | ---: | ---: | ---: |
| 256³ | 13,661,959,680 | 15,888,023,552 | 112.74913649499649 |
| 192³ | 6,343,263,232 | 7,346,323,456 | 68.63545096403686 |

The device reports 17,095,983,104 bytes of total VRAM. The 192³ run was selected for its larger memory margin. The cache was already complete for all 6,763 training inputs at 192³. At 256³, 6,021 training inputs lacked at least one halo chunk.

Training uses seed 39044 and draws 256 crops per scroll per epoch for 10 epochs, with AdamW and per-step cosine decay. Sparse supervision retains the pinned v7 split and 395,886 verified blank entries. Each crop computes `clamp(neg / pos, 1, 3)` over its supervised voxels. PHerc1667 uses the published 4× CT pyramid. The historical verified 128³ arm used a fixed positive weight and learning rates, so the historical comparison includes those recipe changes as well as crop size.

The loader reads cached CT into memory, cross-checks its middle 128³ cube against the frozen crop when the cache covers the input, and keeps labels in that central cube. It masks added CT halo that would cross the w044 spatial split, using the v7 registration for coarse PHerc0139. The reciprocal mask preserves the frozen input on both sides. The 192³ audit masked 33,079,775 of 33,684,717,568 training halo voxels across 40 crops. PHerc0814 had complete cache coverage. The w044 audit found 38 crops with some missing halo and seven with spatial exclusions. The two causes account for 25,847,706 of 239,075,328 halo voxels across w044.

Final-epoch calibration uses only scroll-balanced reviewed training centers. The frozen w044 comparison uses 48 crops, 24-voxel Hann overlap and 291,658 reviewed pixels. PHerc0814 uses 121 crops, 344,841 deduplicated surface centers for the surface comparison, and 3,534,593 reviewed voxels for the dense supervised comparison. The surface score pools offsets −1, 0 and +1. Spill is reported at the calibrated 0.5 operating point and at 75% recto recall, using normal offsets ±4, ±5 and ±6. Thickness counts contiguous calls at 0.5 around the central-slab peak on annotated ink, with the median taken over called strokes. The report includes the published 128³ rankings and remeasures the verified 128³ checkpoint with the shared scoring and training-only calibration.

Run the experiment with the existing `vesuvius-rocm` environment.

```sh
python tools/train_v10_wide_context.py probe 256
python tools/train_v10_wide_context.py probe 192
python tools/train_v10_wide_context.py train 192
python tools/train_v10_wide_context.py report 192
python -m py_compile tools/*.py
```

The run writes `outputs/ink3d_v10_wide_context/metrics.json` and `outputs/ink3d_v10_wide_context/w044_gt_vs_wide_pred_contrast.png`. Its checkpoints are under `checkpoints/ink3d_v10_wide_context/`.

## Frozen holdout results

| Holdout | Input | Surface AUROC | AP | Positive rate at 0.5 | Median thickness (voxels) | Spill at 0.5 | Spill at 75% recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| w044 | 128³ | 0.5805 | 0.5237 | 64.55% | 11 | 74.89% | 79.10% |
| w044 | 192³ | 0.5366 | 0.5071 | 49.44% | 11 | 58.71% | 81.87% |
| PHerc0814 | 128³ | 0.6310 | 0.4954 | 51.96% | 14 | 71.18% | 81.35% |
| PHerc0814 | 192³ | 0.6404 | 0.5281 | 33.38% | 14 | 53.34% | 80.44% |

| PHerc0814 input | Reviewed voxels | Voxel AUROC | Voxel AP | Voxel positive rate at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| 128³ | 3,534,593 | 0.6318 | 0.5510 | 49.70% |
| 192³ | 3,534,593 | 0.6348 | 0.5710 | 31.38% |

The archived 128³ surface reference is 0.5805 AUROC / 0.5237 AP on w044 and 0.6310 AUROC / 0.4954 AP on PHerc0814. The table uses the shared reevaluation of the archived verified-blank checkpoint.
