# v11 native-voxel ink refinement

The v10 decoder compresses DINOVOL features on an 8 × 8 × 8 voxel token grid, mixes neighboring tokens, and upsamples the context trilinearly before fusing it with the 18-channel structure-tensor normal profile. At the PHerc0813 pitch of 9.362 µm, a token spans 74.9 µm per axis and a 20 µm stroke spans about 2.1 voxels. The token interpolation and learned token mixing can favor broad activation. The two spatial scales describe different quantities. The token size alone cannot explain a particular 50-voxel activation, and the published v10 AUROC of 0.7082 and AP of 0.6375 measure surface ranking on PHercParis4 and PHerc1667, with no stroke-width criterion.

v11 freezes the base and adds a zero-initialized logit residual. A 1 × 1 × 1 projection mixes the 18 features sampled along the local surface normal. A stride-one, padded 3 × 3 × 3 residual block and a 1 × 1 × 1 readout preserve the input voxel grid. Each correction is multiplied by the structure-tensor sheetness `(λ₁ − λ₂) / (λ₁ + ε)`.

Weighted BCE and Dice use the reviewed v7 target voxels and the 395,886 additional verified blank-wrap targets. First differences use reviewed pairs within 1.5 voxels of the annotated surface, and the six-neighbor Laplacian uses complete reviewed stencils in that band. The gradient and Laplacian coefficients are 1.0 and 0.5. Neither loss assigns ink labels outside reviewed support. Full resolution refers to the stored CT grid at model input, which is native for w044.

## Reproduce the holdout benchmark

Start from `checkpoints/ink3d_v10_ablation/verified/last.pt`. The prize v10 checkpoint includes w044 and PHerc0814 in its training set. The verified-blank ablation checkpoint uses the same fusion decoder and excludes both, enabling a held-out comparison. The training run uses the frozen 6,763 crops, 48 native w044 crops, 121 PHerc0814 crops, and the seeded, ten-epoch schedule that covers the training pool.

```sh
python tools/train_v11_sharp_3d_ink.py --smoke --workers 0
python tools/train_v11_sharp_3d_ink.py
python -m py_compile tools/*.py
```

w044 is evaluated with the v9 protocol, including 24-voxel Hann overlap and maximum response within normal offsets −1, 0, and +1. The four-view results correspond to the v9 reference of 0.5874 AUROC and 0.5488 AP. PHerc0814 uses the same reviewed-voxel scoring as v9. Calibration uses training only. The width diagnostic counts contiguous one-voxel samples at a calibrated probability of at least 0.5 around the highest-scoring central sample and reports how often the run reaches the ±8-voxel probe boundary. This measures normal thickness. The unfolded comparison shows lateral stroke structure.

Local training artifacts are written to `outputs/ink3d_v11_sharp_w044/` and `checkpoints/ink3d_v11/`. The refinement checkpoint records the digest of the required frozen v10 ablation base.

## PHerc0813 native contact sheet

`python tools/search_pherc0813_v10.py sharp-letter-check` renders any missing maps from the cached surface inputs and builds `outputs/pherc0813_v10_letters/studio_sharp_letter_check.png`. Each row uses matching 128 × 128 native-pixel crops selected by joint high-frequency contrast, with a minimum certified support of 55%. Each panel uses its own 2nd and 98th percentile display limits. The companion JSON records sources, crop coordinates, support, and display limits. The dark canvas marks unsupported areas. The sheet shows fragmented and broad responses, with no clear Greek letterforms across the two models.

## Local disk audit

`df -h .` and `du -sh datasets/* checkpoints/* outputs/*` preceded deletion. Available space was 6,385,971,200 bytes before cleanup and 16,313,995,264 bytes immediately afterward. The cleanup removed the v1 and v2 distilled datasets, the superseded reviewed v5 and v6 datasets, the eight obsolete checkpoint directories, and nine intermediate `tile_*` directories. JSON files from those paths were copied byte-for-byte into `outputs/superseded_artifact_reports/` with their original relative paths. `datasets/ink3d_distilled_v3` holds the pinned prize v10 teacher crops and stays in place for reproducibility. Its frozen manifest covers the entire corpus.
