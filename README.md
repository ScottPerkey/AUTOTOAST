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

## Roadmap · 3D Ink Detection and Grand Prize feedback

The **$150,000 3D Ink Detection Prize** closes **January 10, 2027 at
11:59 p.m. Pacific**. The following work is planned.
[Prize rules](https://scrollprize.org/prizes#3d-ink-detection-prize) ·
[Challenge announcement](https://scrollprize.substack.com/p/ink-in-3d-a-150k-prize-for-the-holiday)

1. Back-project the 2.5D **TRACE v3B × A-hn** and
   **`studio-softloss-20261023`** probability maps through the certified
   `.tifxyz` coordinates and their aligned normal stacks into native 3D CT
   crops. For Stage 5 results, use the final assembly's aligned XYZ grid or
   export an equivalent `.tifxyz` before pairing it with its map. Preserve
   validity, face polarity, voxel spacing, and source coordinates with the
   resulting volumetric pseudo-labels.
2. Exclude the highest Z third of every Grand Prize evaluation volume and the
   same physical regions in alternate scans from training and teacher sampling.
   Check the full CT footprint of each training crop and teacher render,
   including normal offsets and interpolation halos, and verify teacher
   checkpoint provenance. The saved PHerc. 0813 wide-arc run straddles the
   holdout. About **19–26%** of valid vertices per assembly lie in the
   reserved region, which begins at approximately **native Z 11,329** for
   the pinned scan.
3. Train a spacing-aware volumetric student on ROCm (`gfx1201`). For the prize,
   apply one model and one set of settings to every evaluation scroll.
   Inference consumes raw CT crops at most **2.5 mm per side**, independent
   of precomputed meshes. The expected judging bar is at least **10
   consecutive legible letters** in each of at least **five** reserved scroll
   regions.
4. Feed the resulting volume `P_ink(x, y, z)` back into AUTOTOAST for the
   Grand Prize workflow. Test whether the 3D ink signal helps resolve
   ambiguous wrap transitions and identify intercolumnia, the gaps between
   columns. Compare against the CT-only baseline for correct-wrap placement
   and blinded legibility.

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
