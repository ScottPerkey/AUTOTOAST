# v12 sharp-label 3D ink experiment

v12 trains from scratch on two scans at 2.399–2.400 µm. The model uses the existing sign-invariant 18-channel structure-tensor normal profile, raw z-scored CT and a 3D difference of Gaussians. The profile already includes z-scored CT, so that signal occupies two input channels. Stride-one convolution retains a full-resolution path. A stride-two branch adds dilated 3D context, squeeze-and-excitation modulates the residual blocks, and FiLM conditions them on physical voxel pitch. The readout returns one logit per input voxel.

## Source audit

- **PHercParis4 (Scroll 1)**. The public S3 inventory had 82 segment directories. Eight had a matching 2.400 µm ink and supervision release. All eight are in the crop plan.
- **PHerc1667 (Scroll 4)**. The public S3 inventory had 20 segment directories. Six had a matching 2.399 µm release. All six are in the crop plan. The 3.24 µm scan had no corresponding reviewed ink-label release in those segment directories.
- **PHercParis3 (Scroll 2) and PHerc0332 (Scroll 3)**. S3 listed zero and two segment directories, respectively, with no ink-label releases. The Hugging Face bucket had three unused PHerc0332 entries without a matching reviewed-label and CT registration.
- **PHerc0139 and PHerc0814**. S3 listed eight PHerc0139 segments with a 2.399 µm label release and one PHerc0814 segment with a 2.399 µm release. The whole scrolls were excluded from training and calibration. This covers w044's high-resolution alias and uncertain overlap with other PHerc0139 wraps.
- **Other bucket entries**. PHerc0009B has one 2.401 µm S3 label release. PHerc0841 has three 2.403 µm S3 transfers sourced from a 4.681 µm annotation grid. PHerc0500P2 has one 2.215 µm S3 release. These are outside the two-scan cohort. PHercMAN5 and PHerc0343P had no S3 ink-label releases in the inspected directories. The Hugging Face bucket has source annotations for both, with mesh, pitch and provenance still to verify.
- **Local cache**. The v7 crops and registered sparse masks use native coarse CT or level-two aligned CT. Historical PNGs in the organizer's legacy tree lack paired reviewed support and verified fine-scan registration. The crop plan uses the current S3 release for the two training scans.
- **Grand Prize**. The allowlist excludes all 13 Grand Prize scrolls, including every scan of PHerc0813, PHerc1447 and PHerc0211. The manifest records full source URLs, XYZ crop bounds and SHA-256 hashes.

The source masks are the organizer's paired level-zero ink and supervision Zarr release dated 20260918. They are published annotations with reviewed support. Annotation generation may have involved inspection of model predictions and the release provides no per-pixel provenance for direct visibility. See the [Data Browser](https://scrollprize.org/data_browser), [annotation tutorial](https://scrollprize.org/tutorial5), [original label bucket](https://huggingface.co/buckets/scrollprize/datasets/tree/ink) and [prize rules](https://scrollprize.org/prizes#3d-ink-detection-prize).

## Data and evaluation

Each segment contributes up to 24 deterministic 32³ training crops in the target grid, selected from spatially distinct reviewed tiles. Only the native high-resolution CT subvolumes and local surface geometry are cached. The corresponding UV bounds, scan URLs and native XYZ bounds are in the manifest. Geometry comes from the matching fine-scan tifxyz mesh. The trainer integrates the native CT into fractional 3.5–4.0× boxes and applies target-grid Gaussian blur, contrast and gamma jitter, and Poisson and Gaussian noise on the GPU. Calibration uses 9.0 µm CT with fixed blur on the training pool. The threshold matches training center prevalence with equal weight per scan.

Projected ink uses `|d| <= 1` in target voxels. Reviewed blank papyrus in that band and immediate flanks with `1.5 <= |d| <= 4` get unit negative supervision. Conflicts and unreviewed voxels are omitted. The objective uses BCE, Dice, gradient and Laplacian terms, with finite differences restricted to supervised pairs and stencils.

The 20-epoch bfloat16 run uses gfx1201 and the pure degraded high-resolution arm. The final benchmark reuses the frozen 48-crop w044 footprint and 121-crop PHerc0814 cohort. w044 uses the v9 24-voxel Hann blend, the ±1-voxel surface slab and the v11 threshold-0.5 contiguous normal width protocol. See the [v11 benchmark](ink3d_v11.md) for view-matched references. Width is conditional on a positive prediction and should be read alongside the call fraction and probe-boundary fraction.

```sh
python tools/prepare_v12_sharp_2um.py
python tools/train_v12_sharp_2um_3d.py --smoke --workers 0
python tools/train_v12_sharp_2um_3d.py
python -m py_compile tools/*.py
```

Use the `vesuvius-rocm` environment. Checkpoints are written to `checkpoints/ink3d_v12/`. The training manifest, metrics and comparison are written to `outputs/ink3d_v12_sharp_holdout/`.

## Completed run

Training completed all 20 epochs on gfx1201 with 336 crops per epoch and 6,720 optimizer steps. Mean objective fell from 1.4020 to 1.3642. The frozen evaluation contained 291,658 w044 surface pixels and 3,534,593 reviewed PHerc0814 voxels.

| Holdout | Views | v9 AUROC / AP | v11 AUROC / AP | v12 AUROC / AP |
| --- | ---: | ---: | ---: | ---: |
| w044 | 1 | 0.5874 / 0.5467 | 0.5856 / 0.5294 | 0.4513 / 0.4226 |
| w044 | 4 | 0.5798 / 0.5488 | 0.5702 / 0.5288 | 0.4644 / 0.4316 |
| PHerc0814 | 1 | 0.6215 / 0.5329 | 0.6343 / 0.5542 | 0.4843 / 0.3906 |
| PHerc0814 | 4 | 0.6349 / 0.5415 | 0.6439 / 0.5482 | 0.4879 / 0.3976 |

At the training-calibrated threshold, median called w044 thickness was **12 voxels with one view and 13 with four views**, above the ≤4-voxel target. Probe boundaries were reached by 75.3% and 78.5% of called profiles, respectively. Four-view v11 reached a median of 13 voxels, with 78.7% reaching a probe boundary. Four-view v12 called 98.0% of reviewed w044 surface pixels positive and scored below both prior models on both holdouts.

The sampled training surface centers were 96.8% ink under equal scan weighting. The candidate sampler centers each crop near reviewed ink. A post-run count confirmed 96.2% and 97.2% positive labels among the fine surface points retained in the PHerc1667 and PHercParis4 crops, respectively, before projection. Flank negatives kept projected positive prevalence near 28%, but the training-only center calibration set a permissive logit threshold of −1.3164. The poor AUROC and AP show that the recipe also struggled with ranking. This experiment cannot isolate an architectural effect from crop selection and domain shift.

The native crop pool occupied 569 MiB. Available disk space after training and evaluation was about 16.8 GB. The exact S3 audit inventory is in `datasets/ink3d_v12_sharp/s3_label_inventory.json`.
