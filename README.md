# Native CT papyrus pipeline

Four HIP translation units and five Python modules reconstruct and render sheets
from PHerc1667 native level-0 CT. Geometry, seeds, masks and validation use CT
only. No community geometry or label rasters are retained or loaded. The supplied
pretrained ink checkpoint is preserved unchanged, including its training metadata.

## Build and run

Run commands from this directory. The supported machine has ROCm in `/opt/rocm`,
an AMD `gfx1201` GPU, GNU Make, and Python 3.12 in the environment below.

```bash
export LD_PRELOAD=/opt/rocm/lib/libhsa-runtime64.so
export HIP_VISIBLE_DEVICES=0
PYTHON=/home/arch/.conda/envs/vesuvius-rocm/bin/python

make clean && make
"$PYTHON" -m py_compile pipeline/*.py

"$PYTHON" pipeline/run_pipeline.py \
  --output-dir outputs/example \
  --xy-bounds 9600 6400 9856 6656 \
  --z-bounds 8000 8032 --seed-z 8012 \
  --max-seeds 1 --expand-steps 8 --fit-iterations 10 \
  --offline --stages 1,2,3,4
```

That small cached-CT example has passed all four stages. For a larger run, choose
larger native bounds and omit the small-run limits. Default fitter iterations:
80; default circumferential expansion: 128 columns per side; default seed limit:
unlimited. The CLI re-executes with the required interpreter and GPU environment
when necessary. It never falls back to CPU surface sampling or CPU inference.

Bounds are **half-open**: `--xy-bounds X0 Y0 X1 Y1`, `--z-bounds Z0 Z1`.
`--seed-z` must lie inside the Z interval. Coordinates and normals are XYZ;
volumes are ZYX; distances are native voxels (2.399 micrometers each).

To resume after growth, for example:

```bash
"$PYTHON" pipeline/run_pipeline.py --output-dir outputs/example --stages 3,4
```

The saved configuration supplies omitted settings. Stages must be increasing and
unique. Stage selection resumes at stage boundaries; a stage rerun rebuilds its
own results. Use a new output directory for different bounds. Each stage also
accepts `--output-dir` directly once `run_config.json` exists.

## Dependencies

The tested environment contains Python 3.12.16, NumPy 2.5.4, SciPy 1.18.1,
OpenCV 5.0.0, tifffile 2026.10.15, Torch 2.9.1+rocm6.4, transformers 4.57.6,
and safetensors 0.8.0. To recreate it, create the named Python environment,
install a ROCm-enabled Torch build compatible with the local driver/GPU, then
install NumPy, SciPy, OpenCV, tifffile, transformers and safetensors. A CPU-only
Torch build cannot run stage 4. No scikit-image, boto3, Zarr package, external
model repository, or experiment helper is needed at runtime.

`make` uses `hipcc -O3 --offload-arch=gfx1201 -shared -fPIC -Iinclude` and
writes exactly four shared libraries to `build/`. `HIPCC` and `HIPFLAGS` may be
overridden. The application code uses procedural C11-style declarations,
structs, casts and buffers; HIP device qualifiers, runtime headers and guarded
`extern "C"` linkage require HIP's C++ compiler frontend. These are not ISO C11
translation units compilable with a plain C compiler.

## Stages

| Python module | Work and GPU dependency |
| --- | --- |
| `01_stream_and_seed.py` | On-demand native S3 Zarr v2 level-0 cache; DoG = CT − Gaussian(CT, sigma=4); gradient-normal NMS; ordered crest seed arcs. No absolute CT brightness threshold. |
| `02_grow_vertical.py` | Bidirectional profile6 Adam fitting, normalized-profile support checks, tangent-plane polish (`delta P dot n = 0`) and conservative foreign-sheet clearance >=4.5. |
| `03_expand_and_certify.py` | GPU coupled-column circumferential growth, unit arc-length resampling, tangent-plane polish, metric rejection, 15x15 elliptical opening, final geometry audit and `.tifxyz` export. No closing. |
| `04_infer_and_render.py` | GPU trilinear normal sampling; local `1667_iter5`; 256x256 tiles, stride 128, Hann blending, Reverse then Forward. |
| `run_pipeline.py` | Master CLI, configuration, stage isolation and shared array/ABI contracts. |

The four sources have matching headers in `include/`:

| Source | Shared library |
| --- | --- |
| `src/hip_fused_fitter.hip` | `build/libfused_branch_adam_profile6.so` |
| `src/hip_corridor_grid.hip` | `build/libhip_corridor_grid.so` |
| `src/hip_circumferential_expand.hip` | `build/libhip_circumferential_expand.so` |
| `src/hip_surface_sampler.hip` | `build/libhip_surface_sampler.so` |

## Inputs, outputs and certification

`ct_cache/chunks/` retains **13,284 raw chunks, 27,858,567,168 bytes** (25.95 GiB).
This includes both the named download cache and all raw chunks referenced by its
old manifest. Relative paths, source identity, sizes and SHA-256 hashes live in
`cached_native_chunks.json`; the consolidation audit is `preservation.json`.
Chunks are verified before first use per reader and never evicted. Missing chunks
are fetched from the pinned public S3 source unless `--offline` is set. Only HTTP
404 denotes source-declared fill; other request failures stop the stage. Source
metadata is checked before a first network fetch. Keep the cache manifest with
the chunks. Source reads are bounded to 64 Mi voxels, with a 64 MiB chunk LRU.

`checkpoints/1667_iter5/` is an independent byte-for-byte local copy of the
original checkpoint. Verify its 19 files with:

```bash
(cd checkpoints && sha256sum -c SHA256SUMS)
```

Outputs go exclusively to `--output-dir`: configuration, seeds and stage reports;
`vertical/*_xyz.npy` and `*_valid.npy`; then `surfaces/sheet_*/` with geometry,
certificates, `.tifxyz/` coordinate TIFFs, sampled stacks, probability TIFFs, and
`three_panel.png`. A `.tifxyz` directory contains `x.tif`, `y.tif`, `z.tif`,
`mask.tif` and `meta.json`; coordinates are world XYZ, invalid pixels use -1 sentinels.

Near-surface texture uses seven offsets **[-3..+3]**. The checkpoint separately
receives its original **62 native offsets [-31..+30]**; compressing these to seven
layers would change its input distribution. CLAHE displays offset -2, preserving
single-layer fibers and black holes. PNG panels are **1:1 CLAHE | RAW Reverse
[p2..p98] | RAW Forward [p2..p98]**. Percentiles use valid pixels only. Raw float
probabilities are saved unchanged; no high-pass filter is applied. Invalid
probabilities and display pixels are zero. Padding extends model texture context
only and never fills geometry holes.

Certificates require every retained neighbor spacing in [0.85, 1.18], positive
local oriented quad Jacobians, and continuous-triangle clearance >=4.5 against
all other exported sheet owners. Triangle clearance uses GPU distance bounds
minus a barycentric covering radius, after all edits. This is a local metric and
foreign-sheet certificate, not a proof of global isometry, same-sheet freedom
from self-contact, or clearance from undiscovered CT layers. The grid caps lower
bounds at 8 voxels; its limits are 2 million triangles and 16 million bin nodes.
Capacity exhaustion, missing CT, empty interiors and failed certificates stop
with errors. Stage 4 renders only certified sheets.

## Verified status

The final clean build and Python compilation passed. A real cached-CT smoke run
used the example bounds above, grew 30 rows from one seed, certified 1,570 valid
pixels, and completed one tile per orientation through the preserved checkpoint.
Analytic GPU trilinear interpolation, foreign-owner distances, nonfinite-query
rejection, triangle-bound behavior, checkpoint hashes and exact RAW PNG panel
scaling were checked. This validates a small run; a full-scroll harvest has not
been rerun after consolidation. A second smoke run with two seeds also passed all four stages: both sheets
certified, with 1,570 and 1,716 inference pixels. Test products are outside the
repository.

See `PIPELINE_CONTEXT.txt` for operating constraints and
`ARCHITECTURE_EXPLAINER.txt` for the dependency trace and contracts.
