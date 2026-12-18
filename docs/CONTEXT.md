# AUTOTOAST session context

Use this file as the starting point after `/new`. Geometry benchmark snapshot
`baf8129` (December 10, 2026), followed by `87b4c9c` for dual-polarity Studio
soft-loss inference. The [README](../README.md) records the full audited claims
and volumetric ink progression. [Architecture](ARCHITECTURE.md) describes the active code.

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

## Volumetric ink and First Letters

The [README progression](../README.md#3d-volumetric-ink) covers v1–v10.
The active model is the DINOVOL and sign-invariant structure-tensor hybrid
with a 3×3×16 normal-profile sampler and 18 dense profile channels. The
[v10 ablation](ink3d_v10.md) added 395,886 verified blank targets and
improved AUROC and reduced the spill proxy on w044 and PHerc0814. The
five-scroll checkpoint uses both released sets for training. Its replacement
validation on spatially disjoint PHercParis4 and PHerc1667 blocks reached
0.7082 mean AUROC and 0.6375 mean AP.

The [PHerc0813 wrap audit](pherc0813_first_letters_audit.md) found fragmented
CT support in the wide-arc geometry. The [v9 pilot](pherc0813_v9_pilot.md)
and [v10 search](pherc0813_v10_letters.md) screen the interior at native
Z < 10,500, including all CT halos and backing chunks. The pinned scan
has 16,993 native Z voxels. Its upper-third evaluation region starts at
approximately Z 11,329, and the older wide-arc outputs straddle that boundary.
The First Letters target calls for ten independently legible letters in a
single 4 cm² region. [Prize rules](https://scrollprize.org/prizes)

## Local entry points

- `make` builds the four active HIP libraries for `gfx1201`.
- `/home/arch/.conda/envs/vesuvius-rocm/bin/python pipeline/run_pipeline.py --help`
  shows scan selection and stage execution. `tools/smoke_offline.py` exercises
  cached PHerc. 0813 clearance and normal sampling.
- `pipeline/scan_profiles/` pins each native source, spacing, and scan-specific options.
  `ct_cache/`, `checkpoints/`, and `outputs/` contain local artifacts.
  `models/` holds the local A-hn and Studio model assets.
- The documents under `archive/docs/` preserve earlier designs and runs.
  Use the current architecture document and saved JSON reports for current
  behavior and measurements.
