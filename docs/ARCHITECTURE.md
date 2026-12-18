# AUTOTOAST architecture

The [session context](CONTEXT.md) describes benchmark provenance. The
[README](../README.md#3d-volumetric-ink) traces the 3D ink progression.

## Inputs and orchestration

[`run_pipeline.py`](../pipeline/run_pipeline.py) saves the run configuration
and launches stages as separate processes. It can run overlapping CT windows,
reuse completed Stage 3 patches, and feed certified charts to Stage 5.
[`ct.py`](../pipeline/ct.py) reads the pinned level-0 OME-Zarr sources from
[`pipeline/scan_profiles/`](../pipeline/scan_profiles), verifies cached chunks by SHA-256, and supplies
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

## PHerc0813 lateral checkpoint

[`expand_pherc0813_lateral.py`](../tools/expand_pherc0813_lateral.py) drives
the lateral geometry, weld, audit, and rendering steps. Its shared geometry
and rendering code lives in `pipeline/`.

The verified mesh from `3055e4f` is stored locally at
`outputs/pherc0813_lateral/band_10/stitched/assembly_0001/surface.obj.zst`.
The archive, decompressed OBJ, and 16 render hashes are recorded in
[`lateral_peak_verification.json`](../outputs/pherc0813_lateral/band_10/renders/lateral_peak_verification.json).
Decompress the archive with `zstd -d` when an OBJ is needed.

To recreate the lateral weld inputs on this workstation, restore the
checksum-verified chart arrays from their local archives before running
another weld.

```bash
python tools/store_pherc0813_lateral_trials.py restore \
  outputs/trials/pherc0813_z8600_lateral/band_{01..10} \
  --scratch /tmp/pherc0813-lateral/compact_trials
```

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
Older audit display PNGs apply contrast scaling. The bounded v10 search
uses linear 16-bit probability PNGs for its probability panels.

## Volumetric ink

Versions 1–3 rasterize aligned surface teacher maps into training volumes.
Versions 4–8 develop reviewed voxel supervision, physics-informed channels,
calibration, and sign-invariant structure-tensor profiles. The historical
experiment commands in these reports use the scripts at commit `3055e4f`.
The v9/v10 hybrid decoder in `tools/train_dinovol_st_3d_ink.py` joins eight upsampled
DINOVOL context channels with an 18-channel full-resolution profile computed
from a 3×3 structure tensor and 16 normal samples. A dense 3D head predicts one
voxel logit. The checkpoint stores the final DINOVOL block and norm, head
weights, and a calibration shift. The remaining backbone weights come from
the pinned organizer checkpoint. [Backbone provenance](ink3d_dinovol.md)

The [v10 pipeline](ink3d_v10.md) gates five-scroll training on a controlled
adjacent-wrap blank-label ablation. w044 and PHerc0814 are held out for the
ablation, then included in prize training. The final epoch-12 checkpoint
achieves 0.7082 mean AUROC and 0.6375 mean AP on spatially disjoint
PHercParis4 and PHerc1667 validation blocks.

The [PHerc0813 search](pherc0813_v10_letters.md) evaluates bounded native
267³ CT cubes in overlapping 128³ tiles. CT ridge queries supply candidate
normals for the contrast ranking. AUTOTOAST traces the resulting seed
chains and applies Stage 3 certification, followed by connected ridge
screening on the native UV grid. The v10 map trilinearly samples voxel
probabilities at each supported mesh point and takes the maximum at
normal offsets −1, 0 and +1. The bounded CT reader rejects any backing
chunk intersecting Z ≥ 10,500. The search uses the same boundary for
geometry, projection and surface-model stacks.
