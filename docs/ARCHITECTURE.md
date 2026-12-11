# AUTOTOAST architecture

This describes the active pipeline at `baf8129` and the Studio inference
update in `87b4c9c`. Use the [session context](CONTEXT.md) for benchmark
provenance and the [README](../README.md)
for planned volumetric ink work.

## Inputs and orchestration

[`run_pipeline.py`](../pipeline/run_pipeline.py) saves the run configuration
and launches stages as separate processes. It can run overlapping CT windows,
reuse completed Stage 3 patches, and feed certified charts to Stage 5.
[`ct.py`](../pipeline/ct.py) reads the pinned level-0 OME-Zarr sources from
[`profiles/`](../profiles), verifies cached chunks by SHA-256, and supplies
bounded ROIs. Offline mode fails on a cache miss. Native CT is indexed ZYX.
Public half-open bounds and surface coordinates use world XYZ in native
voxels. Apply the selected profile's spacing to convert to physical units.

## Active stages

| Stage | Data flow |
| --- | --- |
| 1 · [Seed](../pipeline/seed.py) | Query CT ridges and trace ordered, CT-supported anchor chains. Persist `seeds.json` and `anchors_3d.json`. The usual autonomous entry point derives the seeds from CT. The 0306B benchmark used a targeted script with reference-guided seed selection. |
| 2 · [Grow](../pipeline/grow.py) | Extend each accepted chain bidirectionally along Z using CT ridge and orientation evidence. Preserve the validity footprint with `vertical/*_xyz.npy` and `*_valid.npy`. |
| 3 · [Expand and certify](../pipeline/certify.py) | March the circumferential fronts, relax the UV chart, and trim invalid geometry. Audit the retained mesh and emit the per-sheet geometry certificate, XYZ and normals arrays, validity mask, and `.tifxyz`. |
| 4 · [Sample and infer](../pipeline/infer.py) | Sample CT along normals on HIP, then use ROCm Torch in a separate runtime process for ink inference. The scan and recipe select depth offsets, sampling pitch, tile size, blending, and polarity. Stage 4 reads Stage 3 sheets or Stage 5 assemblies. |
| 5 · [Register and export](../pipeline/stitch.py) | Build a graph of compatible chart overlaps, register supported components, and optionally weld multiple charts. Single charts can pass independently. Apply CT snapping and post-ARAP acceptance checks, then save `xyz.npy`, `normals.npy`, `valid.npy`, `surface.obj`, assembly reports, native CT stacks, and selected ink products. |

The main HIP build produces four libraries from
[`hip_sheet_geometry.hip`](../src/hip_sheet_geometry.hip),
[`hip_corridor_grid.hip`](../src/hip_corridor_grid.hip),
[`hip_surface_sampler.hip`](../src/hip_surface_sampler.hip), and
[`hip_stitch.hip`](../src/hip_stitch.hip).
[`hip_sheet_resident.inc`](../src/hip_sheet_resident.inc) implements the
resident CT tile and chart operations. The Python boundary is in
[`hip.py`](../pipeline/hip.py) and [`geometry.py`](../pipeline/geometry.py).

## Geometry and measurement scope

A weighted 3D structure tensor estimates local orientation from CT gradients.
Ridge queries refine the sheet location at subvoxel positions, while orientation
and continuity constrain growth. ARAP relaxation proceeds at strides **8, 4,
2, and 1** on individual charts or welded assemblies. The geometry path works
on native CT rather than a precomputed voxel-mask segmentation.

The corridor grid bins triangles by bounding box and queries distances to
foreign-owner triangles. Stage 3 subtracts the barycentric covering radius
from sampled minimum distances to give a conservative continuous-triangle
clearance bound. The current profiles use a **4.5-native-voxel** threshold.
The audit also checks retained spacing and positive local Jacobians. This
bounds separation from the other certified owners present in the grid.
Same-sheet self-contact, omitted layers, physical wrap identity, and global
isometry are outside that scope.

Stage 5 reports each assembly's continuous chart spans, valid UV pixel count,
UV pitch, mask retention, and optional direct CT ridge support. Sampled UV
area is valid-pixel count times squared UV pitch. It differs from continuous
arc spans multiplied together and should be labeled as UV area. Ridge support
is the fraction of valid vertices meeting the distance and normal alignment
tests. It measures local CT agreement and leaves wrap identity to
cross-section validation.

## Surface and ink data

A Stage 3 `.tifxyz` export contains `x.tif`, `y.tif`, `z.tif`, `mask.tif`,
and `meta.json`. Invalid XYZ entries in the TIFFs use -1. A Stage 5 assembly
stores the same coordinate information in NumPy arrays and exports OBJ.
Use the final assembly coordinates with its maps, since registration and
relaxation can change the UV grid from the Stage 3 export.

The sampler evaluates trilinear CT at each valid surface point plus a
signed normal offset. A model's depth order determines which face it sees.
`--studio-softloss --dual-polarity` runs both normal orders on an assembly
as of `87b4c9c`. Preserve the aligned mask, pitch, polarity, depth recipe, and
checkpoint with raw probability maps when using them as teacher outputs.
Display PNGs apply contrast scaling. Use the raw probabilities for projection
or measurement.

Volumetric back-projection, student training, and ink-assisted wrap tracking
are roadmap work. The 3D Ink submission path will take raw CT crops and
predict voxel ink probabilities. AUTOTOAST can then use that volume as
additional evidence in the Grand Prize geometry workflow.
