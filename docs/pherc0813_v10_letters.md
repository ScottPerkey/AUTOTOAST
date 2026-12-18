# PHerc0813 v10 First Letters search

This run uses the five-scroll checkpoint `checkpoints/ink3d_v10/calibrated.pt`
associated with repository commit `c3c5567`. Its SHA-256 matches the epoch-12
training report. Inference subtracts the frozen shift of 0.7029006481 from
the model logits. The source is the pinned 9.362 µm level-0 PHerc0813 CT.
The bounded reader enforces native Z < 10,500 on every read, including
normal-depth and trilinear sampling halos. The final admissible backing chunk
ends at Z 10,496 exclusive.

## Native Z 6,400 comparison

The fixed v9 pilot window comes from geometry-seeded `sheet_0002`. The
requested 512-row window clips to 495 rows at the chart boundary, so the
original support is **171,234 pixels on a 512 × 495 native UV grid**.
The aligned PNGs in `z6400_fullres/` contain CT at d = 0, the three
Studio soft-loss −n settings at signed d = −1, 0, +1, organizer ink_9um at
+n and d = 0, and the calibrated v10 projection. The organizer polarity
follows the strongest winning-render agreement in the w074 control.
[Original pilot](pherc0813_v9_pilot.md) · [Wrap and control audit](pherc0813_first_letters_audit.md)

The surface models sample the native CT normal stack through the audited
inference recipes. The v10 projection reads 128³ native CT windows on a
96-voxel grid around the mesh and blends overlapping scores with Hann
weights. It trilinearly samples each supported XYZ
vertex at signed offsets −1, 0 and +1 and takes the maximum. It evaluates
the full support, including mesh points outside the 267³ scout cube. The
8-bit CT and 16-bit probability PNGs preserve one native UV grid cell per
pixel, with no rotation or rescaling. Probability PNG values are linear on
[0, 65535]. The support mask identifies the pixels used for inspection.

On the pilot support, the raw v10 median and p99 are 0.2674 and
0.9798. Studio medians are 0.1711–0.1769 and p99 values are 0.6067–0.6613.
Organizer ink_9um gives 0.2660 and 0.7021. These scales come from distinct
models and have separate calibrations. Visual inspection shows broad
responses and isolated high-score clusters. Letterforms remain unconfirmed.

## Expansion outcome

AUTOTOAST grew the inherited seed bidirectionally with a 2,380-row
vertical ribbon and up to 1,024 circumferential expansion steps per side,
subject to the Stage 3 width budget and CT ridge stops. A second attempt
retraced eight anchors along the original seed with and without cylindrical
guidance. The longest passing chain grew from 258 to 290 columns. Both
attempts passed the Stage 3 mesh certificate. The connected ridge screen
requires a near-center CT peak, rejects competing peaks and abrupt ridge
or normal changes, and retains the largest four-connected passing component.

| Attempt | Certified vertices | Native size (width × height) | Connected supported pixels | Supported mesh area |
| --- | ---: | ---: | ---: | ---: |
| Original seed | 1,201,890 | 705 × 1,360 | 307,864 | 0.2306 cm² |
| Extended seed | 1,610,978 | 598 × 1,073 | 240,321 | 0.1977 cm² |

The best component spans native Z 5,468.64–6,834.94 and improves
on the pilot's 0.1309 cm² of supported mesh area. The expansion falls short
of 4 cm². Mesh area sums triangles in fully supported UV cells. Counting
all passing UV pixels at nominal pitch gives 0.2698 cm² for the best
component. Studio −n at d = 0 and v10 are rendered at native UV pitch
for both expansions. The ridge screen measures local continuity, and
independent physical wrap identity and letter legibility remain unconfirmed.

## Crop sweep

The nine 267³ crops use 27 overlapping 128³ tiles each, blended using
tapered weights. The centers cover the audited depth bands with intermediate
XY positions sampled along the scout path. The highest center is Z 10,362,
the nearest feasible center to 10,400 under the full-chunk bound. The cube
width is 2.499654 mm at native pitch.

The ranking uses the best verified ridge anchor per crop. Each anchor
uses the 95th percentile minus the mean of peak ±1-voxel probabilities
across a tangent-plane grid, multiplied by a penalty for strong mean
peak response at normal offsets ±4–6 voxels. This measures localized
contrast and can assign high scores to non-letter structures.

| Rank | Native XYZ center | Verified contrast |
| ---: | --- | ---: |
| 1 | 5404, 3332, 6400 | 0.52567 |
| 2 | 2896, 3056, 2500 | 0.51427 |
| 3 | 5828, 3292, 7370 | 0.35896 |
| 4 | 2896, 3056, 4200 | 0.31378 |
| 5 | 6369, 3241, 10362 | 0.29518 |
| 6 | 2896, 3056, 3350 | 0.26393 |
| 7 | 4150, 3194, 5300 | 0.25548 |
| 8 | 6369, 3241, 8600 | 0.21565 |
| 9 | 6369, 3241, 9500 | 0.18467 |

The first-ranked seed in each of the top three crops passed AUTOTOAST
Stages 2–3. The strips in `top_fullres_strips/` retain the largest
four-connected ridge-supported component on each certified chart and
include native CT, mask, and v10 projection.

| Rank / Z | Native size (width × height) | Connected supported pixels | Supported mesh area |
| --- | ---: | ---: | ---: |
| 1 / 6,400 | 861 × 640 | 313,371 | 0.2416 cm² |
| 2 / 2,500 | 242 × 194 | 17,015 | 0.0129 cm² |
| 3 / 7,370 | 358 × 326 | 39,557 | 0.0314 cm² |

## Reproduce

Use the ROCm Python environment, native CT cache, v9 pilot inputs, the
v10 training report, and the pinned Studio, ink_9um and DINOVOL weights.

```bash
python tools/search_pherc0813_v10.py
python -m py_compile tools/*.py
```

The run writes to `outputs/pherc0813_v10_letters/`. The [JSON snapshot](../renders/pherc0813_v10_letters/render_report.json)
records native crop and mesh bounds, ranking, pixel counts, checkpoint
provenance, and probability quantiles. PNGs, model weights, cached CT and
intermediate arrays are local ignored outputs.
