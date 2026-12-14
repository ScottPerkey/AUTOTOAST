# v13 autonomous in-cube ink inference

v13 takes a raw ZYX CT array and the isotropic voxel pitch. It accepts up to
267 samples and 2,500 µm per axis and returns probabilities on the exact input
grid. The production configuration fuses Studio soft-loss with calibrated v10.
The three TIFFs contain the pure splat, its binary support, and the final ink
probability. The crop JSON records model digests, shape, pitch and coverage.
The command below uses commit `22c745a`. The current CLI runs v15.
[v14 protocol and benchmark](ink3d_v14.md)
[v15 protocol and benchmark](ink3d_v15.md)

```sh
python tools/infer_3d_autonomous_splat.py \
  --ct raw_cube.npy --voxel-um 9.362 --output outputs/ink3d_v13_example
```

The fast CT-only tracer uses the dominant direction of a pooled structure tensor
to orient an oblique chart through the cube. It locates bright intensity ridges
along all chart columns, links maxima between neighboring columns, and refines
ridge depths by parabolic interpolation. Neighboring depths give a local sheet
normal. The tracer drops components smaller than 96 chart pixels and ambiguous
columns where a connected component folds over itself. It requires both normal
stacks to fit inside the crop. Component counts describe independently scored
patches and can include several fragments of the same wrap. The single dominant
chart can miss steep, weak, or interrupted wraps.

Studio samples 16 planes at the released offsets. The 9 µm hybrid network keeps
its native 17-plane input. Both use 9.362 µm depth steps, Hann overlap within
each chart, and the maximum probability across both normal polarities. The
rasterizer uses a Gaussian normal profile with σ = 0.85 voxels and truncates
voxel-center support at ±1.5 voxels in the normal direction and 0.95 voxels
tangentially. Overlapping splats take the maximum. Inside support, fusion
uses 0.75 splat and 0.25 v10. Outside support, it uses the full calibrated v10
probability. The fixed weight was selected before scoring the frozen cohorts.

## Checkpoint provenance

- Strict w044 pure splat uses `loso0139/base_seed42.pth`, a PHerc0139-excluded
  variant of the organizer's 9 µm hybrid recipe. Its documented training used
  only PHerc1667, PHercParis4, and PHerc0814. All three are outside the 13 Grand
  Prize volumes. The released organizer `ink_9um` recipe includes w044 and
  its aligned alias `pherc0139-w028`. TRACE inherits those weights. The
  cross-scroll checkpoint hash is verified before deserialization.
  [Cross-scroll model card](https://huggingface.co/TequilaYuen/vesuvius-ink-9um-cross-scroll/blob/39eab1b26c7484c2975698b03d881049f9520af6/README.md),
  [organizer recipe](https://huggingface.co/scrollprize/ink_9um/blob/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/README.md),
  [Grand Prize volumes](https://scrollprize.org/prizes#2027-grand-prize).
- The w044 fusion uses the verified-v10 ablation checkpoint and the training-only
  calibration from v11. The decoder training and calibration exclude w044.
  Its official DINOVOL backbone saw PHerc0139 in self-supervised pretraining.
  [v11 calibration and split](ink3d_v11.md),
  [DINOVOL provenance](ink3d_dinovol.md).
- The existing pinned Studio audit verifies an empty documented training
  intersection with all 13 Grand Prize volumes. PHerc0211 was used for evaluation.
  Studio and prize v10 both trained on PHerc0814, so the PHerc0814 result is an
  in-sample evaluation of the production configuration. Prize v10 also trained
  on w044. [Studio lineage](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/blob/bf66f753176792a966bca17822629fb8821f20c8/README.md),
  [v10 provenance audit](ink3d_v10.md).

## Frozen benchmark

Install the pinned cross-scroll checkpoint alongside the existing organizer
weights and run in the repository's ROCm environment.

```sh
curl -fL https://huggingface.co/TequilaYuen/vesuvius-ink-9um-cross-scroll/resolve/39eab1b26c7484c2975698b03d881049f9520af6/loso0139/base_seed42.pth \
  -o checkpoints/organizer/loso0139-base_seed42.pth
python tools/benchmark_3d_autonomous_splat.py
python -m py_compile tools/*.py
```

Inference sees only the stored 128³ CT crop. Scoring reuses the 48 frozen w044
crops, 291,658 reviewed surface pixels, 24-voxel Hann overlap, and the maximum
at normal offsets −1, 0 and +1. PHerc0814 uses the same 121 crops and sparse
reviewed voxel footprint as v9 and v11. It also reports ±1 surface ranking on
deduplicated reviewed centers. On both cohorts, thickness counts contiguous
samples at probability ≥0.5 around the central-slab maximum within a ±8 voxel
profile. The median uses profiles with a call. Spill is the fraction of reviewed
ink positions with a call at any of offsets −6, −5, −4, +4, +5, and +6. The
JSON files also report the frequency of central calls and the mean peak spill
probability. Outputs are in `outputs/ink3d_v13_autonomous_splat/`.

A synthetic 267³ cube with 15 curved ridges yielded 18 scored components and
17.1% voxel support. With a constant test detector, it placed zero ink at
distances of at least four voxels from the designed ridges. Fusion preserved
the baseline exactly outside splat support. This checks the geometry and
rasterization separately from real CT and ink-model accuracy.

### PHerc0139 w044 results

| Model | Views | Surface AUROC | Surface AP | Median thickness | Spill at 0.5 | Ink recall at 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v9 | 1 | 0.5874 | 0.5467 | — | 88.38% | 82.36% |
| v11 | 1 | 0.5856 | 0.5294 | 13 | 74.42% | 68.31% |
| v13 pure splat, PHerc0139 excluded | 1 | 0.4778 | 0.4424 | 2 | 2.84% | 0.58% |
| v13 splat + verified v10 | 1 | 0.5839 | 0.5293 | 11 | 75.10% | 70.46% |

The crop-median splat support was 2.23% of the CT grid. The pure splat met the
thickness target among the 0.58% of reviewed ink profiles it called. Fusion
recovered much of the recall and retained a broad 11-voxel median profile.
Its AUROC and AP were below both single-view references. The full reports
and unfolded images are `w044_metrics.json`,
`w044_gt_vs_v13_pred_contrast.png`, and
`w044_gt_vs_v13_pred_fusion_contrast.png`.

The Studio plus calibrated v10 CLI produced finite 267³ output on cached
native PHerc0139 CT at XYZ origin (4096, 3072, 5888). Its 94 scored
components covered 1.05% of the cube. The largest traced component
had 15,825 chart pixels. This native run leaves recovery of 10–15 continuous
wraps unverified.

### PHerc0814 production configuration check

All arms used 121 crops and 3,534,593 reviewed voxels, including 1,439,706
positive voxels. The v13 surface analysis used 344,841 deduplicated reviewed
centers.

| Model | Views | Reviewed-voxel AUROC | Reviewed-voxel AP | Surface AUROC | Surface AP | Median thickness | Spill at 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v9 holdout | 1 | 0.6215 | 0.5329 | — | — | — | — |
| v11 holdout | 1 | 0.6343 | 0.5542 | — | — | — | — |
| v11 holdout | 4 | 0.6439 | 0.5482 | — | — | — | — |
| v13 Studio pure splat, in sample | 1 | 0.4983 | 0.4070 | 0.4951 | 0.3417 | — | 0.00084% |
| v13 Studio + calibrated v10, in sample | 1 | 0.9990 | 0.9987 | 0.9992 | 0.9986 | 15 | 96.11% |

Pure Studio splat made zero calls on the reviewed surface at 0.5, leaving
median thickness undefined. Fusion marked 95.74% of reviewed surface ink,
with 87.85% of called profiles reaching the ±8 probe boundary. The crop-median
splat support was 2.32%. Training exposure makes the near-perfect in-sample
ranking unsuitable for comparison as a generalization gain over v9 or v11.
The full report is `PHerc0814_metrics.json`.
