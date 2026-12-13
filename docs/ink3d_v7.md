# Volumetric ink v7

The fixed w044 slab AUROC was 0.5532 in v5 and 0.5238 at the v6 spill-capped
operating point. V6 added 12.29 million negative voxels in a band reaching
4.5 voxels from the tracked surface. This band can reach a neighboring wrap.
V6 also changed the input channels and operating point, so the comparison
cannot isolate the effect of the band. V7 removes gap supervision and puts
reviewed ink and blank papyrus labels within two voxels of their tracked
surface. The sparse raster uses unit weight and leaves zero weight everywhere
else. Voxels with conflicting annotations are discarded. Both BCE and Dice
read only the rasterized sheet band.

## Data and exclusion

The organizer's aligned pack contains 24 representations. The v5 manifest
used 15 of those representations and four additional native PHerc0139
segments. V7 reads the complete reviewed masks on all 23 eligible aligned
representations, honoring the organizer's validation masks, and includes the
four reviewed native PHerc0139 companions to cover the holdout's acquisition
protocol. PHerc1667 uses the published 4× CT pyramid. Each 128³ input is
centered on a 64-voxel grid and draws labels from its central 96³. The
largest representations are sampled across that grid up to 320 inputs each.
[Organizer label catalog](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/README.md)

The local corpus contains 6,884 crops in 6,796 distinct CT boxes. It includes
2,413 PHerc0139 crops, 121 PHerc0814 crops, 1,790 PHerc1667 crops, and 2,560
PHercParis4 crops. The native PHerc0139 pack contributes 967 of the PHerc0139
crops. The organizer bucket served the larger label batches through its Xet
transfer after per-chunk HTTP reads hit its resolver quota. The local
`label_chunks` cache stores those original label arrays and the selected
nonempty mask tile indices.
[Bucket batch downloads](https://huggingface.co/docs/huggingface_hub/en/guides/buckets#download-multiple-files-from-a-bucket)

The 48 holdout files are byte-identical to v5. The crop builder excludes
`pherc0139-w028`, the aligned name for w044, before loading any annotations.
It vetoes native PHerc0139 inputs intersecting the original 160³ holdout
context boxes. The fine PHerc0139 acquisition uses the same boxes in the
native reference frame, with a 64-voxel guard around the transformed
training bounds. The transform fits paired public meshes from the other
PHerc0139 segments. Across 21,860 corresponding geometry samples on the
withheld w044 mesh, the p99 residual was 15.46 native voxels and the maximum
was 18.27. The exclusion removed 17 native candidate boxes and another 205
in the fine scan. The cohort uses human-reviewed labels and starts with
random weights.

## Encoder audit

- The project has no `references/mednext-vesuvius-gp` checkout. The public
  MedNeXt fork provides the architecture and training recipe. Its public
  repository did not establish a usable checkpoint with a clean training
  manifest. [MedNeXt Vesuvius fork](https://github.com/erdpx/mednext-vesuvius-gp)
- The public 8–9 µm DINOVOL recipe includes the PHerc0139 fine acquisition
  and all 13 scrolls in the repository's Grand Prize exclusion list. The
  related volumetric ink nnU-Net also inherits DINO guidance and has a
  PHerc0139-trained teacher. [DINOVOL pretraining config](https://github.com/ScrollPrize/villa/blob/main/dinovol/dinovol_2/configs/pretrain_8_9um.json)
  [DINO-guided ink training](https://huggingface.co/scrollprize/ink_3d_dino_guided)
- The published leave-PHerc0139-out models have a shallow 3D stem followed
  by a 2D U-Net. The PHerc1667 ablation family uses a different 3D ResNet-50
  encoder and a depth-pooled 2D decoder. Neither directly initializes the
  dense 48-channel encoder used here. [Cross-scroll ink model card](https://huggingface.co/TequilaYuen/vesuvius-ink-9um-cross-scroll)
  [PHerc1667 architecture](https://huggingface.co/scrollprize/PHerc.1667-iteration-0#training-summary)

V7 uses a 3D residual U-Net with a 48-channel stem, two bottleneck residual
blocks per encoder level, and a volumetric decoder. It packs 4³ native
voxels into channels before the stem and emits one logit per input voxel.
Training uses per-crop CT z-scores, 3D axis permutations and flips, and gamma,
contrast and noise augmentation. Positive class weight is
`clamp(negative_voxels / positive_voxels, 1, 3)`. The deployment cutoff
matches the scroll-balanced prevalence at reviewed training centers. The
four scrolls contribute exactly one quarter of each epoch's draws. A
deterministic shuffled cycle per scroll covers the full corpus over the
20-epoch schedule. The local run draws 1,024 crops per epoch, 256 per scroll.
The 82,179,642 positive and 113,199,756 negative rasterized voxels give
`pos_weight = 1.377467`.

## Reproduce

```bash
python tools/prepare_3d_ink_v7.py
python tools/train_3d_ink.py --v7 --epochs 20 --workers 4
python tools/eval_3d_unfolded.py --w044 --tta \
  --checkpoint checkpoints/ink3d_v7/calibrated.pt \
  --output outputs/ink3d_v7_w044_holdout
python tools/eval_3d_unfolded.py --w044 \
  --checkpoint checkpoints/ink3d_v7/calibrated.pt \
  --output outputs/ink3d_v7_w044_holdout/single_view
python -m py_compile tools/*.py
```

## Local w044 results

The 20-epoch run used ROCm 6.4 on `gfx1201`. Both evaluations use the
same 48 crops, 291,658 surface pixels, and 134,309 reviewed ink pixels.
The cutoff for the final checkpoint gives 41.93% positive calls at reviewed
training centers against a scroll-balanced prevalence of 41.98%.

| Checkpoint | Exact AUROC | ±1 slab AUROC | Exact positive fraction | ±1 slab recall | Adjacent-wrap spill |
| --- | ---: | ---: | ---: | ---: | ---: |
| v5 prevalence calibration, single view | 0.5495 | 0.5532 | 41.73% | 55.62% | 72.32% |
| v6 spill-capped calibration, four views | 0.5307 | 0.5238 | 17.21% | 25.00% | 20.29% |
| v7 prevalence calibration, single view | 0.5174 | 0.5219 | 46.30% | 53.15% | 63.67% |
| v7 prevalence calibration, four views | 0.5219 | 0.5245 | 46.64% | 52.18% | 63.33% |

V7's four-view slab AUROC is close to v6's and below v5's. The holdout's
exact positive fraction is slightly above the 35–45% target. The unfolded
prediction does not show reliably legible letterforms. Both operating
metrics use the same prevalence-calibrated checkpoint.

The four-view image is
`outputs/ink3d_v7_w044_holdout/w044_gt_vs_v7_pred.png`, with a contrast
display and metrics alongside. The single-view image and metrics are in
the `single_view` subdirectory. The checkpoint is
`checkpoints/ink3d_v7/calibrated.pt`.
