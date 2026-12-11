# AUTOTOAST session context

Use this file as the starting point after `/new`. Geometry benchmark snapshot
`baf8129` (December 10, 2026), followed by `87b4c9c` for dual-polarity Studio
soft-loss inference. The [README](../README.md) records the full audited claims
and prize roadmap. [Architecture](ARCHITECTURE.md) describes the active code.

## Current state

- The active autonomous path traces native grayscale CT with HIP-resident 3D
  structure-tensor ridge queries, bidirectional sheet growth, and multistride
  ARAP. Stage 3 checks spacing, local orientation, and triangle clearance from
  other certified owners. Wrap identity, self-contact, and text legibility
  require additional evidence. Surface-conditioned inference uses pretrained
  models. CT-only geometry and each run's seed provenance are separate claims.
- **PHerc. 0813 (9.362 µm)** is the active Grand Prize and First Letters target.
  `outputs/pherc0813_wide_arc_test/05_report.json` records four audited
  single-chart assemblies from certified inputs. `assembly_0001` spans
  16.56 × 26.15 mm, with 4.65M valid UV pixels (~4.07 cm²), 87.2% post-ARAP
  retention, and 39.8% strict CT ridge support. Studio renders exist for all
  four. TRACE v3B × A-hn exists in both polarities for the largest. Verify
  correct-wrap placement in native cross-sections and independently assess
  letter legibility before claiming text.
- **PHerc. 0306B (8.640 µm)** is the known-passage, reference-guided benchmark.
  The `w074` reconstruction is a ~41 × 17 mm strip. The published winning
  mesh guided window selection, CT seed localization and trimming. The
  reference-UV audit measured 95.73% valid mask coverage on the 38.0 × 9.56 mm
  official claim crop. TRACE v3B × A-hn and Studio soft-loss outputs live in
  `outputs/pherc0306b_w074_full/stitched/assembly_0001/`. Refer to
  `outputs/pherc0306b_w074_full/reconstruct.py` for seed provenance. Autonomous
  discovery and blinded reading are still unverified.
- **PHerc. 1667 (2.399 µm)** is the native high-resolution benchmark. Six
  CT-only sheets were certified in a ~4.91 mm Z slab at `2125e9f`.

HerculeX is the closest external baseline for direct CT tracing on PHerc. 0813.
Its larger published area estimate is self-reported and the corresponding
meshes are unpublished. Vesuvius-Lasagna is a direct CT and ARAP baseline.
[HerculeX](https://github.com/adambetka2/HerculeX#earlier-level-mode-results) ·
[Vesuvius-Lasagna](https://github.com/nathanvendrell-cpu/vesuvius-lasagna-unroll)

## Next work

The **$150,000 3D Ink Detection Prize** closes **January 10, 2027 at
11:59 p.m. Pacific**. Use certified CT geometry and aligned ink maps to
back-project TRACE v3B × A-hn and `studio-softloss-20261023` predictions into
voxel pseudo-labels. Train a spacing-aware student on ROCm (`gfx1201`) and
evaluate unchanged across scrolls on raw, at-most-2.5 mm CT crops. Use its
output `P_ink(x, y, z)` as auxiliary evidence for wrap continuity and
intercolumnia in the Grand Prize tracer. These steps remain planned.

**Training split:** exclude the highest Z third of every Grand Prize evaluation
volume and corresponding physical regions in alternate scans. This applies
to teacher sampling, including interpolation and normal-depth halos, and to
training crops and pseudo-labels. Audit checkpoint provenance. The pinned
PHerc. 0813 scan is 16,993 voxels along Z and its holdout starts at approximately
Z 11,329. The current wide-arc outputs straddle it, with about 19–26% of
valid vertices per assembly in the reserved region.
[Official rules](https://scrollprize.org/prizes#3d-ink-detection-prize)

For Grand Prize work, measure full recto coverage and preserved-character
legibility per counted column. For First Letters on PHerc. 0813, the target
is ten independently legible letters in a single 4 cm² region.
[Grand Prize and First Letters rules](https://scrollprize.org/prizes)

## Local entry points

- `make` builds the four active HIP libraries for `gfx1201`.
- `/home/arch/.conda/envs/vesuvius-rocm/bin/python pipeline/run_pipeline.py --help`
  shows scan selection and stage execution. `tools/smoke_offline.py` exercises
  cached PHerc. 0813 clearance and normal sampling.
- `profiles/` pins each native source, spacing, and scan-specific options.
  `ct_cache/`, `checkpoints/`, and `outputs/` contain local artifacts.
  `models/` holds the local A-hn and Studio model assets.
- The documents under `archive/docs/` preserve earlier designs and runs.
  Use the current architecture document and saved JSON reports for current
  behavior and measurements.
