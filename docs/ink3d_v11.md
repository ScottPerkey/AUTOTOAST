# v11 native-voxel ink refinement

The v10 decoder compresses DINOVOL features on an 8 × 8 × 8 voxel token grid, mixes neighboring tokens, and upsamples the context trilinearly before fusing it with the 18-channel structure-tensor normal profile. At the PHerc0813 pitch of 9.362 µm, a token spans 74.9 µm per axis and a 20 µm stroke spans about 2.1 voxels. The token interpolation and learned token mixing can favor broad activation. The two spatial scales describe different quantities. The token size alone cannot explain a particular 50-voxel activation, and the published v10 AUROC of 0.7082 and AP of 0.6375 measure surface ranking on PHercParis4 and PHerc1667, with no stroke-width criterion.

For the calibrated prize v10 checkpoint, a sensitivity probe on six evenly spaced w044 cubes replaced one branch at a time with its per-channel spatial mean immediately before fusion. At reviewed centers, flattening DINOVOL changed logits by 0.36–1.07 RMS across crops. Flattening the structure-tensor profile changed them by 0.17–0.43 RMS. The DINOVOL response was 1.9–4.1 times larger in every crop. This probe characterizes the trained decoder on input the prize model saw during training.

v11 freezes the base and adds a zero-initialized logit residual. A 1 × 1 × 1 projection mixes the 18 features sampled along the local surface normal. A stride-one, padded 3 × 3 × 3 residual block and a 1 × 1 × 1 readout preserve the input voxel grid. Each correction is multiplied by the structure-tensor sheetness `(λ₁ − λ₂) / (λ₁ + ε)`.

Weighted BCE and Dice use the reviewed v7 target voxels and the 395,886 additional verified blank-wrap targets. First differences use reviewed pairs within 1.5 voxels of the annotated surface, and the six-neighbor Laplacian uses complete reviewed stencils in that band. The gradient and Laplacian coefficients are 1.0 and 0.5. Neither loss assigns ink labels outside reviewed support. Full resolution refers to the stored CT grid at model input, which is native for w044.

## Reproduce the holdout benchmark

Start from `checkpoints/ink3d_v10_ablation/verified/last.pt`. The prize v10 checkpoint includes w044 and PHerc0814 in its training set. The verified-blank ablation checkpoint uses the same fusion decoder and excludes both, enabling a held-out comparison. The training run uses the frozen 6,763 crops, 48 native w044 crops, 121 PHerc0814 crops, and the seeded, ten-epoch schedule that covers the training pool.

```sh
python tools/train_v11_sharp_3d_ink.py --smoke --workers 0
python tools/train_v11_sharp_3d_ink.py
python -m py_compile tools/*.py
```

w044 is evaluated with the v9 protocol, including 24-voxel Hann overlap and maximum response within normal offsets −1, 0, and +1. The v9 w044 reference is 0.5874 AUROC and 0.5467 AP with one view, and 0.5798 AUROC and 0.5488 AP with four views. PHerc0814 uses the same reviewed-voxel scoring as v9. Calibration uses training only. The width diagnostic counts contiguous one-voxel samples at a calibrated probability of at least 0.5 around the highest-scoring central sample and reports how often the run reaches the ±8-voxel probe boundary. This measures normal thickness. The unfolded comparison shows lateral stroke structure. The v9 four-view reference reached the 17-sample measurement ceiling at the median, and 89.8% of called profiles reached a probe boundary.

Local training artifacts are written to `outputs/ink3d_v11_sharp_w044/` and `checkpoints/ink3d_v11/`. The refinement checkpoint records the digest of the required frozen v10 ablation base.

## Completed ROCm run

All ten epochs completed on gfx1201. The w044 scores use the surface slab and the PHerc0814 scores use the reviewed voxels.

| Holdout | Views | v9 AUROC | v9 AP | v11 AUROC | v11 AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| w044 | 1 | 0.5874 | 0.5467 | 0.5856 | 0.5294 |
| w044 | 4 | 0.5798 | 0.5488 | 0.5702 | 0.5288 |
| PHerc0814 | 1 | 0.6215 | 0.5329 | 0.6343 | 0.5542 |
| PHerc0814 | 4 | 0.6349 | 0.5415 | 0.6439 | 0.5482 |

At the calibrated 0.5 threshold with four views, the median called w044 profile decreased from 17 sampled voxels for v9 to 13 for v11. Boundary-reaching profiles decreased from 89.8% to 78.7%. Ink recall on the reviewed surface also decreased from 89.2% to 77.5%. The v11 comparison still shows broad lateral activations and falls short of the two-voxel target.

The frozen verified-v10 base scored 0.5656 AUROC and 0.5219 AP on four-view w044 with the same evaluation and its own training-only calibration. The refinement improved both ranking metrics over that base. Median normal thickness increased from 12 to 13 sampled voxels, and the fraction of called profiles reaching a probe boundary increased from 66.5% to 78.7%.

## PHerc0813 native contact sheet

`python tools/search_pherc0813_v10.py sharp-letter-check` renders any missing maps from the cached surface inputs and builds `outputs/pherc0813_v10_letters/studio_sharp_letter_check.png`. Each row uses matching 128 × 128 native-pixel crops selected by joint high-frequency contrast, with a minimum certified support of 55%. Each panel uses its own 2nd and 98th percentile display limits. The companion JSON records sources, crop coordinates, support, and display limits. The dark canvas marks unsupported areas. The sheet shows fragmented and broad responses, with no clear Greek letterforms across the two models.

## Local disk audit

`df -h .` and `du -sh datasets/* checkpoints/* outputs/*` preceded deletion. Available space was 6,385,971,200 bytes before cleanup and 16,313,995,264 bytes immediately afterward. The cleanup removed the v1 and v2 distilled datasets, the superseded reviewed v5 and v6 datasets, the eight obsolete checkpoint directories, and nine intermediate `tile_*` directories. JSON files from those paths were copied byte-for-byte into `outputs/superseded_artifact_reports/` with their original relative paths. `datasets/ink3d_distilled_v3` holds the pinned prize v10 teacher crops and stays in place for reproducibility. Its frozen manifest covers the entire corpus.
