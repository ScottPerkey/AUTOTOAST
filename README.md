# AUTOTOAST · Autonomous Tensor-Oriented Ash Sheet Tracer

AUTOTOAST reconstructs papyrus sheets from native Vesuvius Challenge CT,
flattens them on AMD ROCm, and samples CT along the surface normals for
pretrained ink inference. The benchmark snapshot is `baf8129`. The subsequent
`87b4c9c` adds `--dual-polarity` to Studio soft-loss inference.

**Starting a fresh session?** Read [Repository context](docs/CONTEXT.md) first.
[Architecture](docs/ARCHITECTURE.md) maps the active stages, source files, and
data contracts.

## Pipeline

The autonomous geometry path finds ridge seeds in native grayscale CT and
tracks them through GPU-resident CT tiles using 3D structure tensors and
subvoxel ridge queries. This differs from voxel-mask/watershed workflows at the
input to surface extraction. AUTOTOAST traces the CT signal directly instead of
first predicting a dense 3D sheet mask and separating its components. It uses
multistride HIP as-rigid-as-possible (ARAP) relaxation and spatially indexed
3D triangle corridor checks to flatten and audit the traced charts.

| Stage | Module | Work |
| --- | --- | --- |
| 1 | [`seed.py`](pipeline/seed.py) | Find CT-backed anchors and ordered seed chains. |
| 2 | [`grow.py`](pipeline/grow.py) | Grow the seed chains along the sheet in both Z directions. |
| 3 | [`certify.py`](pipeline/certify.py) | Expand circumferentially, relax UV charts, check geometry and foreign-sheet clearance, and export `.tifxyz`. |
| 4 | [`infer.py`](pipeline/infer.py) | Sample native CT normal stacks on HIP and run the selected pretrained ink model on ROCm. |
| 5 | [`stitch.py`](pipeline/stitch.py) | Register compatible certified charts where overlaps support it, relax and audit the assembly, and export XYZ arrays and OBJ with CT and ink products. |

The active sheet kernels are in [`hip_sheet_geometry.hip`](src/hip_sheet_geometry.hip)
and [`hip_sheet_resident.inc`](src/hip_sheet_resident.inc). The certificate checks
retained spacing, local orientation, and a conservative clearance bound against
other certified sheet owners. The clearance scope allows a chart to pass while
tracking an unobserved wrap or intersecting itself. Correct physical wrap
identity and letter legibility require separate evaluation. An ink render uses
pretrained models even when its geometry was reconstructed from CT alone.

## Audited benchmarks

### PHerc. 0306B · 8.640 µm

The `w074` benchmark reconstructs a roughly **41 × 17 mm strip** around a
published First Letters passage in the crushed half-scroll. The saved
reconstruction scripts used the winning mesh to define search windows, localize
seed candidates, and trim their chains. The resulting geometry was fit to the
CT. The reference-aligned UV audit reports **95.73% valid mask coverage** over
the **38.0 × 9.56 mm** official claim crop within that strip. Saved inference
includes **TRACE v3B × A-hn** and **`studio-softloss-20261023`**, with a separate
Studio render of the winning reference. These are reference-guided
reconstruction and rendering results. Autonomous discovery of the passage and
blinded legibility of AUTOTOAST's render remain separate verification steps.
PHerc. 0306B is outside the current Grand Prize eligible set.
[First Letters submission](https://github.com/SirProdigle/pherc0306b-first-letters)

Local evidence lives under `outputs/pherc0306b_w074_full/`. Start with
`reconstruct.py` and the reports in `stitched/assembly_0001/` named
`reference_claim_uv_report.json`, `04_ink_product_report.json`, and
`studio_softloss_report.json`.

### PHerc. 0813 · 9.362 µm

The autonomous wide-arc run used native CT and exported **four audited,
single-chart assemblies** from Stage 3-certified sheets. The largest,
`assembly_0001`, spans **16.56 × 26.15 mm** on the measured chart axes, with
**4,647,260 valid UV pixels** (about **4.07 cm² of sampled UV area**),
**87.2% post-ARAP mask retention**, and **39.8% strict CT ridge support**.
The ridge check uses a 0.75-native-voxel tolerance and a minimum normal
alignment of 0.90. Correct placement across neighboring wraps and independent
letter legibility remain to be verified. PHerc. 0813 is eligible for the Grand
Prize and First Letters. The upper Z third is reserved for 3D Ink Detection
Prize evaluation. [Current prize rules](https://scrollprize.org/prizes)

Local evidence lives under `outputs/pherc0813_wide_arc_test/`. The
`05_report.json` and per-assembly `stitch_report.json` record the geometry.
Studio renders are available for all four assemblies. The saved
`04_ink_product_report.json` for `assembly_0001` records the TRACE v3B × A-hn
render in both polarities.

### PHerc. 1667 · 2.399 µm

This is the native high-resolution validation benchmark. The earlier
`2125e9f` run reconstructed six certified sheets on a Radeon RX 9070 from
a 3,000 × 3,000 × 2,048-voxel region, about 4.91 mm along Z. It exercised
CT-only anchor and surface reconstruction, multiscale ARAP, clearance, and
normal-stack ink rendering at patch scale.

![Native PHerc. 1667 CT-only reconstruction and ink-render crop](assets/ct_only_5mm_three_panel.png)

## 3D volumetric ink

| Version | Change |
| --- | --- |
| v1 | Back-projected surface teacher predictions into native CT cubes and trained a voxel-spacing-conditioned 3D U-Net with ink and sheet heads. |
| v2 | Normalized pseudo-label contrast per sheet between p50 and p99.5 and expanded the PHerc1667 cube corpus. |
| v3 | Added Studio soft-loss supervision, a squeeze-and-excitation ASPP 3D ResUNet, balanced scroll sampling, and Hann-blended unfolded evaluation. |
| v4 | Evaluated reviewed PHerc0139 and PHerc1667 supervision, native versus pooled CT, normal-tolerant targets, and larger inference context on the frozen w044 footprint. |
| v5 | Trained a multi-scroll reviewed model with per-crop z-score normalization and prevalence calibration. [v5 report](docs/ink3d_v5.md) |
| v6 | Added three physics-informed CT channels, inter-wrap spill suppression, and four-view test-time augmentation. [v6 report](docs/ink3d_v6.md) |
| v7 | Expanded reviewed supervision to 6,884 crops across four scrolls and repeated the w044 benchmark. [v7 report](docs/ink3d_v7.md) |
| v8 | Added rotation- and polarity-invariant structure-tensor normal profiles to the volumetric student. |
| v9 | Fused organizer DINOVOL context with the sign-invariant structure-tensor normal-profile branch and fine-tuned the last backbone block and final norm. [DINOVOL audit](docs/ink3d_dinovol.md) |
| v10 | Kept the v9 hybrid, tested verified adjacent-wrap blank supervision, and trained a calibrated five-scroll checkpoint with reviewed and PHerc0306B distilled supervision. [v10 protocol](docs/ink3d_v10.md) |
| v13 | Traces sheets at inference time from bounded raw CT, scores dual-polarity normal stacks, splats the surface scores into 3D, and fuses calibrated v10. [v13 protocol and benchmark](docs/ink3d_v13.md) |
| v14 | Grows and certifies multiple charts in each bounded CT cube with the resident HIP tracker before scoring and splatting. [v14 protocol and benchmarks](docs/ink3d_v14.md) |

The hybrid accepts raw 128³ CT windows. Its **3×3×16 structure-tensor
normal-profile branch** uses a 3×3 tensor to sample 16 signed offsets in
eight pairs. CT, sheetness, paired means, and absolute differences give
**18 channels** for fusion with upsampled DINOVOL context. The output is
a voxel-wise ink logit.
The verified-blank arm added **395,886 reviewed blank voxel targets** across
204 training crops. This is a per-crop count and overlapping crops can include
the same physical voxel. Reviewed cross-chart registration, compatible normals,
normal separation and a nearby-ink veto constrain the supervision.

The calibrated v9 single-view benchmark gives **0.5874 AUROC / 0.5467 AP**
on the ±1 voxel w044 surface slab and **0.6215 AUROC / 0.5329 AP** across
PHerc0814 reviewed voxels. The v10 ablation uses a separate matched-seed
schedule and scores surface centers on both holdouts.

| Ablation holdout | Surface AUROC, control → verified | AP, control → verified | Adjacent-offset spill at 75% recto recall |
| --- | ---: | ---: | ---: |
| PHerc0139 w044 | 0.5776 → 0.5805 | 0.5168 → 0.5237 | 80.61% → 79.10% |
| PHerc0814 | 0.6269 → 0.6310 | 0.4911 → 0.4954 | 81.44% → 81.35% |

The control and verified arms hold out both sets. Five-scroll prize training
then incorporates those released labels and uses spatially disjoint validation
blocks on PHercParis4 and PHerc1667. The calibrated checkpoint selects epoch 12
of 25 with **0.7082 AUROC / 0.6375 AP** (mean across the two validation scrolls).
The validation blocks establish spatial separation for v10 training inputs.
Upstream backbone and teacher exposure is documented in the [v10 protocol](docs/ink3d_v10.md).

### PHerc0813 First Letters search

The native CT wrap audit found fragmented ridge support in the earlier
wide-arc assemblies. None had a fully supported 20 × 20 mm window. The
bounded interior search uses **native Z < 10,500**, including backing
chunks and all CT halos. The v9 pilot found its best connected support on
the geometry-seeded sheet at Z 6,400. The v10 search exports aligned native
UV maps for CT, Studio, organizer ink_9um, and mesh-projected volumetric ink.
It also tests larger growth from the pilot seed and ranks nine 267³ crops
by ridge-localized contrast with an adjacent-normal response penalty.
The three exported strips are at Z 6,400, 2,500, and 7,370. The best seed
expansion retains 307,864 connected pixels and 0.2306 cm² of supported mesh
area, short of the 4 cm² target.
[Wrap audit](docs/pherc0813_first_letters_audit.md) ·
[v9 pilot](docs/pherc0813_v9_pilot.md) ·
[v10 search and results](docs/pherc0813_v10_letters.md)

## Run locally

Use ROCm with an AMD `gfx1201` GPU, GNU Make, the project Python dependencies
in [`pyproject.toml`](pyproject.toml), and a ROCm-enabled Torch build. The local
workstation uses `/home/arch/.conda/envs/vesuvius-rocm/bin/python`. Model assets
live under `checkpoints/` and `models/`. CT caches and reports are local.

```bash
make
vesuvius_python=/home/arch/.conda/envs/vesuvius-rocm/bin/python
"$vesuvius_python" pipeline/run_pipeline.py --help
"$vesuvius_python" tools/smoke_offline.py
```

The offline smoke check uses a cached PHerc. 0813 chunk to exercise HIP
clearance and 65-depth CT sampling. The launcher saves `run_config.json`
with the scan and bounds, runs each numbered stage in its own process, and can
resume selected stages from that configuration. Bounds are half-open and in
native XYZ voxels. The CT array order is ZYX. `--offline` requires a populated
cache. See [architecture](docs/ARCHITECTURE.md) for outputs and stage boundaries.


## Highest-quality visual results

The supplied overview, CT detail, and highest-resolution rendered image are
included as visual references. Display contrast is for inspection;
quantitative claims remain tied to the audited reports.

![Highest-quality overview composite](assets/high_quality/result_composite.png)

![CT surface detail](assets/high_quality/result_ct_detail.png)

![Highest-resolution rendered result](assets/high_quality/banana.jpg)
