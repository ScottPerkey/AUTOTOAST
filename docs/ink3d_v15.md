# v15 residual HIP tracing and gated 3D splat fusion

v15 accepts raw isotropic uint8 or uint16 CT with at most 267 samples and
2,500 µm per axis. Pass 1 uses the v14 tracer and 24 × 24 minimum chart
extent. Pass 2 marks a 2.5-voxel corridor around the first charts and scans
a denser, two-voxel lattice for residual CT ridge maxima. The sweep ranks
candidates by contrast weighted by tensor coherence. A seed needs at least
15 of 25 nearby ridge samples with normal agreement of at least 0.90.
The HIP front still limits normal turns and searches within one voxel.
Pass 2 retains an isolated unsupported front sample when measured samples
bracket it along the march. Residual charts need 16 × 16 extent and at least
256 valid vertices after trimming, and a conservative triangle clearance
bound of at least 2.5 voxels from the previously certified charts.

The detector samples the original CT at the existing normal offsets and
scores both polarities. The pure splat keeps the 1.5-voxel normal support
and 0.85-voxel Gaussian standard deviation. The chart ridge confidence
combines the clipped HIP ridge strength divided by 12, squared normal
agreement, and a Gaussian penalty for the distance to the snapped ridge.
The per-voxel support is the maximum confidence rasterized with the same
Gaussian normal profile. Fusion interpolates between v10 and the pure
splat with weight `alpha * chart_ridge_support`. Voxels outside rasterized
chart support retain their v10 probabilities exactly.

## Reproduce

Use the installed ROCm Python environment for inference and benchmarking.

```sh
make
python tools/infer_3d_autonomous_splat.py \
  --ct raw_cube.npy --voxel-um 9.362 --surface studio --fusion prize \
  --export-charts --output outputs/ink3d_v15_residual_hip_splat/example
python tools/verify_hip_cube.py --output outputs/ink3d_v15_residual_hip_splat/synthetic_267
python tools/verify_hip_cube.py \
  --native outputs/ink3d_v14_hip_splat/native_267_ct.npy \
  --output outputs/ink3d_v15_residual_hip_splat/native_267_geometry
python tools/benchmark_residual_hip_splat.py
python -m py_compile tools/*.py
```

The CLI writes the pure splat, binary splat support, chart ridge support,
and final probability as four TIFFs on the input ZYX grid. `crop.json`
records the chart counts for each pass and the checkpoint digests.
`--export-charts` includes per-vertex ridge confidence in the chart archive.

The benchmark sweeps α = 0.25, 0.40 and 0.55 on 12 manifest crops each from
PHercParis4 and PHerc1667. It selects the largest summed change in AUROC
and AP on the reviewed-voxel and deduplicated surface-slab footprints.
The crops are disjoint from the evaluated holdouts and come from the
verified v10 training pool. The benchmark fixes α before scoring all
48 w044 crops and all 121 PHerc0814 crops. It compares fusion against the
same single-view verified v10 predictions on each cohort. The splat uses
the PHerc0139-excluded LOSO detector. See the previous protocols for
checkpoint exposure and the native ridge denominator.
[v13 checkpoint provenance](ink3d_v13.md#checkpoint-provenance)
[v14 coverage protocol](ink3d_v14.md#reproduce-the-benchmarks)

## Native PHerc0139 geometry

The frozen 267³ cube at XYZ origin (3968, 2560, 4608) contains 858,351 raw
CT ridge voxels under the v14 protocol. Within 1.5 voxels of a chart vertex,
v14 covered 283,225 (33.00%) and v15 covered 419,593 (48.88%). The requested
65% was unmet. Pass 1 certified 266 charts and Pass 2 added 555. The lowest
triangle clearance bound was 2.559 voxels. The native reference measures
ridge proximity. Physical wrap identity on this native cube is unverified.

On the synthetic 267³ reference, mean coverage was 90.99% across all 15
curved ridges and no chart crossed reference layers. A separate 64³ fixture
with one full ridge and one 19 × 19 ridge recovered the full ridge in Pass 1
and a 17 × 17 chart on the smaller ridge in Pass 2.

## Alpha selection and frozen w044 results

| Alpha | Validation surface AUROC / AP | Validation reviewed-voxel AUROC / AP |
| ---: | ---: | ---: |
| 0 (verified v10) | 0.7075 / 0.5603 | 0.7061 / 0.5613 |
| 0.25 | 0.7034 / 0.5611 | 0.7026 / 0.5588 |
| 0.40 | 0.6998 / 0.5597 | 0.6987 / 0.5535 |
| 0.55 | 0.6947 / 0.5561 | 0.6929 / 0.5450 |

The sweep selected α = 0.25. It improved validation surface AP by 0.0008
and lowered the other three ranking metrics compared with verified v10.

| w044 arm | Surface coverage | Surface AUROC | Surface AP | Median width at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| v14 HIP pure splat | 49.48% | 0.5092 | 0.4632 | 1 |
| v14 HIP + verified v10 | 49.48% | 0.5636 | 0.5198 | 8 |
| Verified v10 alone | — | 0.5806 | 0.5238 | 11 |
| v15 residual HIP pure splat | 65.10% | 0.5086 | 0.4619 | 1 |
| v15 residual HIP + verified v10 | 65.10% | 0.5768 | 0.5218 | 11 |

v15 covered 189,867 of 291,658 reviewed surface pixels. That was 45,560
more pixels than v14 and below the 70% target. Fusion improved both ranking
metrics over v14 fusion and fell below the matched v10 baseline and the
absolute targets of 0.5874 AUROC and 0.5488 AP. Median fused width matched
v10. The 0.5839 AUROC in the v14 report came from the v13 splat plus
verified-v10 arm. Here v10 alone is measured directly on the same crops.

## Frozen PHerc0814 results

The 121-crop benchmark includes 3,534,593 reviewed voxels and 344,841
deduplicated surface centers.

| Arm | Reviewed-voxel AUROC / AP | Surface-slab AUROC / AP |
| --- | ---: | ---: |
| Verified v10 alone | 0.63176 / 0.55099 | 0.63101 / 0.49537 |
| v15 residual HIP + verified v10 | 0.63137 / 0.54840 | 0.63001 / 0.49476 |

The gated fusion fell below verified v10 on both footprints. The full
metrics and both w044 comparison images are in
`outputs/ink3d_v15_residual_hip_splat/`. The build, Python compile check,
offline clearance and sampling smoke test, and v15 inference CLI smoke
test passed.
