# AUTOTOAST — Autonomous Tensor-Oriented Ash Sheet Tracer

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

## Theory & Mathematical Formulation

The geometry pipeline is CT-only: it detects, fits and certifies papyrus
surfaces from the native volume. The equations below describe the implemented
discrete operations; they are not claims of a global isometry certificate.

### CT-only ridge detection and seed arcs

`01_stream_and_seed.py` forms a single-scale difference-of-Gaussians response
from the CT plane, followed by gradient-normal non-maximum suppression. In
general, a multi-scale DoG is

$$
\mathrm{DoG}_{\sigma_1,\sigma_2} = G_{\sigma_1} * I - G_{\sigma_2} * I,
$$

while this implementation uses the concrete response
$$D = I-G_4*I$$
and smooths it at $\sigma=0.7$ for the ridge-gradient estimate. Contour arcs
are snapped to detected crests using the Euclidean distance transform; seed
points are resampled at four-voxel intervals. Additional autonomous CT anchor
planes are sampled every 64 Z slices (with the configured seed plane included).

### Two-phase profile-matched ridge tracking

`src/hip_fused_fitter.hip` and `02_grow_vertical.py` use a GPU Adam fit to
profile templates, followed by validation and geometric correction as growth
advances. The profile term is normalized correlation between a mean-centered
sampled normal profile and its template, combined in the fitter with signed
gradient, proximity, metric and orientation terms. The follow-up per-column
support check also uses normalized profile correlation. Tangential polishing
projects each displacement into the local tangent plane:

$$
\Delta \mathbf{P}_{\perp} = \Delta \mathbf{P} -
(\Delta \mathbf{P} \cdot \hat{\mathbf{n}})\hat{\mathbf{n}}.
$$

Failed interior columns are interpolated between supported columns; failed
boundary columns are extrapolated along the local boundary tangent. This keeps
the chart from collapsing at its ends while its validity mask records support.

```cpp
double sim = 0.0;
for (int k = 0; k < NUM_OFFSETS; ++k) {
  sim += (profile[i * NUM_OFFSETS + k] - mean_p) * inv_pnorm *
         tmpl_b[i * NUM_OFFSETS + k];
}
```

### GPU trilinear normal-stack sampling

`src/hip_surface_sampler.hip` samples the CT at sub-voxel locations along the
surface normal:

$$
I_d(u,v) = I\!\left(\mathbf{P}(u,v)+d\,\hat{\mathbf{n}}(u,v)\right),
\qquad d\in[-31,30],
$$

using trilinear interpolation of the eight surrounding voxels. Stage 4 retains
all 62 model-input offsets; its seven-layer fiber view is the subset
$d\in\{-3,-2,-1,0,1,2,3\}$. Stage 4 saves the full seven-layer stack (`fibers7.tif`) and uses its maximum intensity projection (`MIP[-3..+3]`) only for the CLAHE visualization panel.

```cpp
double wx = pts[3 * pix + 0] + off * norms[3 * pix + 0];
double wy = pts[3 * pix + 1] + off * norms[3 * pix + 1];
double wz = pts[3 * pix + 2] + off * norms[3 * pix + 2];
```

### Spatial-hash triangle clearance

`src/hip_corridor_grid.hip` bins each triangle by its full AABB in a GPU spatial
grid and evaluates point-to-triangle distances in visited cells. In
`03_expand_and_certify.py`, a barycentric net samples each candidate triangle;
subtracting the net's covering radius yields a conservative continuous-triangle
lower bound:

$$
d_{\mathrm{lower}} = d_{\mathrm{grid}} - r_{\mathrm{cover}}.
$$

The implementation subtracts `edges / count + 0.002` from the minimum sampled
grid bound. It uses these bounds for foreign-sheet clearance; same-sheet
self-contact and undiscovered CT layers are outside the certificate scope.

```python
result[start : start + len(part)] = (
    self.distances(points, owner).min(axis=1) - edges / count - 0.002
)
```

### Metric and orthogonality certification

For each valid quad, the audit forms discrete $u$ and $v$ edges and two
oriented triangle Jacobians. Both must have positive orientation against a
smoothed local reference normal. Retained edge lengths must be in
$[0.45,1.85]$ native voxels. The reported UV shear is

$$
|\cos\theta_{uv}| =
\frac{|\partial_u\mathbf{P}\cdot\partial_v\mathbf{P}|}
{\|\partial_u\mathbf{P}\|\,\|\partial_v\mathbf{P}\|}.
$$

This cosine is reported as a metric; the certificate's pass conditions are
positive local oriented Jacobians, retained-spacing bounds and foreign-triangle
clearance.

## Verified 5 mm CT-Only Reconstruction Results (PHerc1667)

At commit `2125e9f`, AUTOTOAST reconstructed six certified sheets on an
**AMD Radeon RX 9070 (`gfx1201`)**. Production geometry came entirely from raw
PHerc1667 level-0 micro-CT voxels, with zero external meshes or community
labels. The pipeline used GPU 3D structure-tensor surface anchors and
four-level coarse-to-fine GPU ARAP UV relaxation (strides 8, 4, 2, and 1).
The input region measured 3,000 × 3,000 × 2,048 native voxels (XYZ) at
2.399 µm per voxel, spanning 4.913152 mm along Z.

| Sheet | UV chart (width × height, px) | Valid pixels | Max $\lvert\cos(u,v)\rvert$ | Min. foreign-sheet clearance (voxels) | Certificate |
| --- | ---: | ---: | ---: | ---: | --- |
| `sheet_0001` | 2,045 × 612 | 861,647 | 0.3399885892868042 | 7.251518726348877 | PASS |
| `sheet_0002` | 1,761 × 284 | 298,961 | 0.33979514241218567 | 8.0 | PASS |
| `sheet_0003` | 1,881 × 1,078 | 540,120 | 0.33997663855552673 | 7.255568027496338 | PASS |
| `sheet_0004` | 1,905 × 1,171 | 1,008,435 | 0.33999040722846985 | 7.251518726348877 | PASS |
| `sheet_0005` | 1,869 × 1,254 | 1,428,009 | 0.3399994373321533 | 7.255568027496338 | PASS |
| `sheet_0006` | 1,845 × 576 | 506,114 | 0.3399699926376343 | 8.0 | PASS |

Clearances are conservative lower bounds against the other certified sheets,
capped at 8.0 voxels. The saved stage reports omit elapsed runtimes.

![Cropped CT-only reconstruction showing papyrus fibers and part of the ink-probability view](assets/ct_only_5mm_three_panel.png)

**100% CT-Only Reconstruction (AUTOTOAST Native GPU 3D Structure-Tensor Anchors
+ Multi-Grid ARAP).** Reconstructed directly from raw PHerc1667 micro-CT voxels
with zero external geometry priors. The supplied crop shows papyrus fibers and
part of the ink-probability view.

![Community-anchor baseline showing inpainted CT texture, reverse ink probability, and ground-truth ink labels](assets/reference_anchor_baseline_three_panel.png)

**Reference Anchor Diagnostic Baseline.** This early diagnostic used external
community anchor geometry to validate the U-Net ink-detection head before
AUTOTOAST adopted native CT-only 3D structure-tensor seeding. Left to right,
the panels show inpainted CT texture (slice 30), reverse-orientation ink
probability (`1667_iter5`), and community ground-truth ink labels
(`inklabels_v2`).

## PHerc. 0306B CT-Only Milestone and Grand Prize Phase

The latest hard-mode validation uses PHerc. 0306B native CT at 8.640 µm and
116 keV. Across the 41.46 × 17.21 mm `w074` claim box, autonomous CT-only
segmentation reached 95.73% valid coverage. After normalized seam smoothing at
$\sigma = 45$ px and a ±8-voxel CT ridge lock, the median signed normal offset
was +0.13 voxels. The measured geometry is in
`outputs/pherc0306b_w074_full/stitched/assembly_0001_smooth/`.

TRACE v3B × A-hn rendering reached p99.9 = 0.6463, compared with 0.630 on the
human-edited reference mesh. The render recovers clear Greek letterforms
`ΙΟΤΙΚ... Ω` with zero manual mesh edits. Geometry and rendering inputs for this
result are CT-derived; the reference mesh is used only for the stated output
comparison.

PHerc. 0306B is a crushed half-scroll and is excluded from the Grand Prize
eligibility list. Its damaged geometry makes it a hard-mode validation
benchmark, separate from the prize candidate search. The project is now moving
to the $800,000 Grand Prize phase, which requires 70%+ full-scroll unrolling.
The eligible cylinders are `PHerc. 268`, `PHerc. 1447`, `PHerc. 800`,
`PHerc. 1218`, `PHerc. 1203`, and `PHerc. 191`.

CT cleanliness ranking proceeds in two stages. Stage 1 screens all six
cylinders with a 32× pyramid and sparse probes at native resolution. A probe
counts as a ridge candidate when $|n \cdot n_{CT}| \ge 0.90$; accepted ridges
must have at least 4.5 voxels of wrap separation. Stage 2 examines the top two
candidates with five full-cross-section horizontal CT slabs, ordered from top
to bottom. The first stage ranks cheaply across the eligible set; the second
checks the leading cylinders across their full cross-sections before selection.

## References

- Seales, W. B., Parker, C. S., Segal, M., Tov, E., Shor, P., and Porath, Y.
  “From damage to discovery via virtual unwrapping: Reading the scroll from
  En-Gedi.” *Science Advances* 2(9), e1601247 (2016).
  [doi:10.1126/sciadv.1601247](https://doi.org/10.1126/sciadv.1601247).
- [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using
  X-ray CT](https://arxiv.org/abs/2304.02084) (project paper/preprint).
- [Vesuvius Challenge Open Data](https://github.com/ScrollPrize/open-data) and
  the official [Ink Detection tutorial](https://scrollprize.org/open_problems/ink_detection).
- [ThaumatoAnakalyptor](https://github.com/schillij95/ThaumatoAnakalyptor) and
  [Volume Cartographer](https://github.com/ScrollPrize/villa/tree/main/volume-cartographer),
  related open-source surface segmentation and virtual-unwrapping tools.

## Inputs, outputs and certification

`ct_cache/chunks/` retains **13,284 raw chunks, 27,858,567,168 bytes** (25.95 GiB).
This includes both the named download cache and all raw chunks referenced by its
old manifest. Relative paths, source identity, sizes and SHA-256 hashes live in
`cached_native_chunks.json`; the consolidation audit is `preservation.json`.
Chunks are verified before first use per reader and never evicted. Missing chunks
are fetched from the pinned public S3 source unless `--offline` is set. Only HTTP
404 denotes source-declared fill; other request failures stop the stage. Source
metadata is checked before a first network fetch. Keep the cache manifest with
the chunks. Source reads are bounded to 256 Mi voxels, with a 64 MiB chunk LRU.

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
layers would change its input distribution. CLAHE displays the maximum intensity projection across [-3..+3] (`MIP[-3..+3]`), preserving
single-layer fibers and black holes. PNG panels are **1:1 CLAHE | RAW Reverse
[p2..p98] | RAW Forward [p2..p98]**. Percentiles use valid pixels only. Raw float
probabilities are saved unchanged; no high-pass filter is applied. Invalid
probabilities and display pixels are zero. Padding extends model texture context
only and never fills geometry holes.

Certificates require every retained neighbor spacing in [0.45, 1.85], positive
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
