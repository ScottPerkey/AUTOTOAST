# v14 bounded HIP multi-wrap splatting

v14 takes raw uint8 or uint16 ZYX CT with an isotropic voxel pitch. It accepts
at most 267 samples and 2,500 µm per axis. The CLI command below uses commit `79d29da`. It exports the pure probability,
binary support, and final probability as TIFFs on the original grid, along
with tracing counts and checkpoint hashes in `crop.json`.

```sh
make
python tools/infer_3d_autonomous_splat.py \
  --ct raw_cube.npy --voxel-um 9.362 --surface studio --fusion prize --export-charts \
  --output outputs/ink3d_v14_hip_splat/native_267_studio_v10
```

The geometry process loads the input array into AUTOTOAST's resident HIP tile
directory. A separable binomial filter runs on the GPU for geometry. The ink
models continue to sample the raw CT. The tracker runs the 3D tensor ridge
query every three voxels in XYZ and chooses the strongest seed in each five-voxel
cell. Each seed creates a small
tangent grid, including on sheets whose normals point along the acquisition
axis. The resident front marches both tangent axes, with one-voxel ridge
search, a 0.92 normal-alignment gate, and a one-sample unsupported gap limit.
A resident voxel guard stops fronts near previously accepted charts. The
existing four-scale ARAP solver relaxes the resulting chart to unit UV
pitch. The geometry process exits before the separate Torch runtime scores
the charts.

Each accepted chart spans at least 24 pixels on both UV axes and contains at
least 576 valid vertices. Acceptance checks UV spacing and Jacobians, clips
vertices near previously certified charts, and requires a conservative
GPU triangle-to-triangle clearance bound of 4.5 voxels. The bound applies to
other accepted charts. It cannot establish physical wrap identity or precision
at missing surfaces.

Splat inference keeps the v13 normal stack offsets, dual polarity, Hann
blending, and 1.5-voxel Gaussian support. Studio retains the 128-pixel chart
window used in v13. At scored voxels, fusion weights
splat 0.75 and v10 0.25. Outside support it uses v10. The fusion can therefore
have a thick normal profile even when the pure splat is thin.

## Reproduce the benchmarks

```sh
python tools/verify_hip_cube.py --version 14 --output outputs/ink3d_v14_hip_splat/synthetic_267
python tools/verify_hip_cube.py --version 14 --native native_267_ct.npy \
  --inference outputs/ink3d_v14_hip_splat/native_267_studio_v10 \
  --output outputs/ink3d_v14_hip_splat/native_267_layered_geometry
python tools/benchmark_hip_splat.py
python tools/benchmark_hip_splat.py --version 13
python -m py_compile tools/*.py
```

The w044 run verifies the v7 manifest digest and reuses exactly 48 native
128³ crops and 291,658 reviewed surface pixels. The PHerc0139-excluded
`loso0139` 9 µm checkpoint is verified by hash. The verified-v10 decoder
and its calibration excluded w044. DINOVOL's self-supervised backbone
pretraining included PHerc0139. [v13 checkpoint provenance](ink3d_v13.md#checkpoint-provenance)

Surface coverage counts a reviewed pixel if any binary splat support
contributes to its −1, 0, or +1 normal probe after the frozen 24-voxel Hann
blend. AUROC and AP use the maximum probability in the same slab. Median
thickness counts contiguous samples at probability ≥0.5 on ink-labelled
profiles with a central call. v13's previously reported 0.58% is ink recall
at probability 0.5. The v13 replay provides the binary support comparison.

The synthetic cube uses fifteen known curved ridges. Coverage counts
reference positions within 1.5 voxels of a certified chart vertex. The
native metric uses the same distance against raw CT tensor NMS hits
independently queried at every interior voxel with zero search and a
strength floor of 4.

## Geometry results

| Cube | Certified charts | Ridge coverage within 1.5 voxels | Minimum foreign clearance bound |
| --- | ---: | ---: | ---: |
| Synthetic 267³, 15 curved layers | 15 | 90.99% | 7.249 voxels |
| PHerc0139 native 267³, XYZ (3968, 2560, 4608) | 266 | 33.00% | 4.559 voxels |
| PHerc0139 v13 comparison cube, XYZ (4096, 3072, 5888) | 203 | 32.79% | 4.562 voxels |

Each synthetic layer exceeded 90.6% coverage. No chart included vertices
assigned to different synthetic layers. Swapping the synthetic acquisition
axes recovered all 15 layers again, with 91.47% mean coverage and zero
cross-wrap charts.

The native cube was selected by inspecting CT cross-sections from locally
cached PHerc0139 cubes. It can be read offline with
`open_native_ct({"scan": "PHerc0139", "offline": True})` using half-open XYZ
bounds from (3968, 2560, 4608) to (4235, 2827, 4875). Each axis measures 2,499.654 µm. The tracer recovered
283,225 of 858,351 native CT ridge voxels, below the 70% target. The charts
follow several visible wraps across the sampled cross-sections with gaps and
fragments. A physical count of continuous recovered wraps remains unverified.
See `native_267_chart_cross_sections.png` in the output directory. On the v13
comparison cube, v14 covered 209,023 of 637,516 raw CT ridge voxels.

The Studio plus calibrated v10 inference used these same 266 certified
charts. Its finite probability volumes matched the 267³ input grid, and
binary splat support covered 8.50% of the CT grid. The native cube has no ink
ground truth in this benchmark. With `--export-charts`, the archive records
world-axis XYZ coordinates relative to the cube origin, normals in the same
order, UV validity masks, and clearance bounds.

## Frozen w044 results

| Arm | Surface splat coverage | Surface AUROC | Average precision | Median thickness (voxels) | Spill at 0.5 | Ink recall at 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v13 pure splat | 8.13% | 0.4778 | 0.4424 | 2 | 2.84% | 0.58% |
| v14 HIP pure splat | 49.48% | 0.5092 | 0.4632 | 1 | 7.72% | 7.47% |
| v13 splat + verified v10 | 8.13% | 0.5839 | 0.5293 | 11 | 75.10% | 70.46% |
| v14 HIP splat + verified v10 | 49.48% | 0.5636 | 0.5198 | 8 | 72.94% | 64.21% |

v14 splat support reached 144,307 reviewed pixels, up from 23,718 in the
v13 replay. Coverage remained below the 65% target. The pure median met the
three-voxel thickness target. The fused median decreased by three voxels and
remained above the target. Fused AUROC and AP declined with v14 under the
same probability blend. Spill measures a call at any of −6, −5, −4, +4, +5,
and +6 voxels from the reviewed ink surface.

`outputs/ink3d_v14_hip_splat/` contains `w044_metrics.json`,
`w044_v13_replay_metrics.json`, `w044_gt_vs_v14_pred_contrast.png`, and
`w044_gt_vs_v14_pred_fusion_contrast.png`. The build, Python compile check,
and existing offline clearance and surface-sampling smoke test passed.
