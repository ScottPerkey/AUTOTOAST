# PHerc0813 First Letters audit

The audit used the native 9.362 µm CT volume `20250821151723` and the four
existing wide-arc assemblies. Their valid vertices span native Z 9501–11999
across the four meshes. The First Letters rules call for ten legible letters
in a single 4 cm² area. A 10 × 10 mm screening window covers 1 cm². The audit
used a 20 × 20 mm square for the fully supported 4 cm² window search.
[First Letters rules](https://scrollprize.org/prizes#first-letters-prizes)

## Native CT continuity

The script checked every valid neighboring UV pair for a greater than
2.5-voxel step, greater than 1.5-voxel displacement along the stored normal,
or normal dot product below 0.5. Every eighth UV row and column was sampled
over a ±12-voxel native normal profile. The screen required a local CT peak
within 2 voxels of center and excluded a second peak 2–4 voxels from that
ridge or a change in center ridge offset of 3 or more voxels between adjacent
probes. It mapped passing probes to their 8 × 8 UV cells, clipped to the
existing mesh mask, and buffered suspect edges by eight pixels. These flags
measure sampling and geometry conditions. Ridge switches can arise from
curvature, modeling error, or contact between sheets. Counts can overlap.

| Assembly | Valid UV pixels | Suspect V/U edges | CT profiles | Missing center ridge | Close double peak | Ridge-switch flags | Supported UV pixels | Largest all-pass square |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0001 | 4,647,260 | 1,025 / 1,274 | 72,660 | 23,515 | 2,072 | 6,048 | 2,434,008 (52.38%) | 80 px / 0.749 mm |
| 0002 | 4,298,279 | 1,232 / 1,457 | 67,141 | 21,952 | 1,857 | 5,504 | 2,220,475 (51.66%) | 64 px / 0.599 mm |
| 0003 | 4,026,352 | 722 / 769 | 62,914 | 22,135 | 1,709 | 5,990 | 1,981,796 (49.22%) | 64 px / 0.599 mm |
| 0004 | 3,733,053 | 501 / 762 | 58,306 | 20,488 | 1,858 | 5,968 | 1,781,504 (47.72%) | 56 px / 0.524 mm |

Native CT covered every requested normal profile. The red trace in the
fixed-Y X–Z and fixed-X Y–Z overlays is the set of assembly vertices within
0.65 voxel of the section plane. Twelve pairs per mesh sample the
ridge-switch and double-peak flags, with another six each at supported
points and missing ridges. The following examples identify individual UV anchors in the overlays.

- **0001** at (1856, 2696), multiple traced branches appear in X–Z near a
  sheet contact. At (1088, 2088), X–Z shows a tight fold while Y–Z follows a
  neighboring ridge through the contact.
- **0002** at (1544, 672), the X–Z trace breaks beside an open fold. Y–Z shows
  the surviving trace bounding the void.
- **0003** at (2480, 2112), Y–Z shows crossing trace branches at converging
  CT layers. At (1384, 24), Y–Z shows a short, thick trace at a sheet end.
- **0004** at (1816, 880), the X–Z trace has a gap across closely packed
  layers. At (488, 2704), X–Z shows a short loop with stretched trace
  pixels around the fold.

Green in each `wrap_support.png` shows the passing UV mask. Each
`wrap_mask.npz` includes the full-resolution mask, its connected-component
labels, and the subsampled flags. The largest components in assemblies
0001–0004 have 1,071,334, 556,099, 284,451, and 218,715 supported pixels.
Their half-open `[u0, v0, u1, v1]` bounds are
`[97,128,1936,2484]`, `[144,1112,1428,2576]`,
`[1776,624,2584,2144]`, and `[1176,912,2272,1552]`.
All four have fragmented support within their component bounds. No entire
10 mm or 20 mm square passed the screen. A screen failure can also indicate
a weak CT ridge, so the results describe usable screening support and
localized suspected wrap transitions.

## Bounded interior scout

A 32× CT footprint estimated the center and local radius at each depth.
At each depth, the scout evaluated 48 native probes and chose the location
with the most coherent ridge matches, then mean coherence and median
neighbor separation. AUTOTOAST stages 1–3 traced at most two seeds from
each 640³ ROI with 224 expansion steps and 32 fit iterations.

| Target | Native XYZ center | Radius fraction | Coherent probe tracks out of 9 | Mean coherence | Median separation, voxels |
| --- | --- | ---: | ---: | ---: | ---: |
| 01 | 2896, 3056, 4200 | 0.39 | 5 | 0.9388 | 8.08 |
| 02 | 5404, 3332, 6400 | 0.60 | 8 | 0.9474 | 7.31 |
| 03 | 6369, 3241, 8600 | 0.68 | 7 | 0.9729 | 6.69 |
| 04 | 2848, 3584, 11000 | 0.59 | 4 | 0.9239 | 5.98 |
| 05 | 2916, 4938, 13800 | 0.61 | 6 | 0.8667 | 8.97 |

Both sheets reached certification at each target. For ink screening the
script chose each target's largest certified sheet by valid UV count.

## Surface model protocol

Studio uses its released 16-plane clipped-uint8 input with 128-pixel tiles
on a 96-pixel step. The release's hard output joins were visible on the
control. The audit repeats the control and uses Hann-weighted overlap to
suppress seams in the candidate renders. The original control is archived
in `control_w074_release_core/`. Organizer
`ink_9um` uses seed 42 at step 75,000 with its checkpoint-configured
17-plane input, official robust patch normalization, and raw probabilities.
The latter is pinned to release revision
`7109667e2607db1b90c37c8b09cb876ea7fe7bb1`. Its published SHA-256 is
`e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab`.
The inference code is from Villa commit
`47a9c37f6f8e99afdab47bb46ad425aa726f5dc0`. The Studio digest is
`96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90`.
[Organizer surface checkpoint](https://huggingface.co/scrollprize/ink_9um)
[Studio release](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt)

Both models use each polarity and five signed native offsets, defined
relative to the stored positive normal. Each panel aligns to the local
visible fiber direction. Scoring uses pixels from one connected support
component, filters out broad intensity changes, and compares the
autocorrelation of row-wise stroke energy to the measured w074 periods.
The final rank also uses positive high-pass agreement between models and
the scorable fraction. It provides a reading order for candidate images.
The independently rendered winning w074 crop gives dark and bright
reference pixels for an additional contrast comparison. Those pixels
come from a published render and act as a proxy for ink and background.

## w074 positive control

The control used the 9.996 × 9.556 mm window
`[781, 415, 1938, 1521]` on the 8.64 µm w074 assembly. Before model
inference, the script selected the fixed-width window containing the
most dark pixels in the aligned winning render. The proxy comparison
encompasses 177,481 dark and 609,408 bright valid pixels. The registered
render provides a positive control and no manually reviewed voxel labels.
Raw percentile statistics are in `ink_report.json`, and proxy statistics
from the saved probability maps are in `winning_reference_proxy.json`.

| Model | Polarity | Best proxy offset, voxels | Mean dark probability | Mean bright probability | Difference | Proxy AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Studio | −n | +1 | 0.65938 | 0.22011 | 0.43927 | 0.95793 |
| Studio | +n | +2 | 0.21590 | 0.20659 | 0.00930 | 0.58582 |
| ink_9um | +n | 0 | 0.39040 | 0.33481 | 0.05559 | 0.67005 |
| ink_9um | −n | 0 | 0.30761 | 0.30892 | −0.00131 | 0.51572 |

The strongest periodicity-based settings had Studio at −n/+2 and
`ink_9um` at −n/−1. Their row-energy periods were 511 and 522 pixels
(4.415 and 4.510 mm). Their raw p99–p50 contrasts were 0.68826 and
0.31243. The organizer model's winning-render agreement was strongest
at +n/0, so a high periodicity score can coincide with weak pixel-wise
control agreement. Residual tile structure is still visible in portions
of the Studio control.


## Outer-arc surface windows

Each scored outer-arc window is 1068 × 1068 UV pixels
(9.999 × 9.999 mm at chart pitch). The supported fraction refers
to pixels in the selected CT-supported component. Each window had
ten conditions per model. High-pass agreement is the Pearson
correlation between the two selected probability maps after removing
broad intensity changes.

| Rank | Assembly | UV window [u0, v0, u1, v1] | Scorable | Agreement | Score |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | 0001 | [267, 1068, 1335, 2136] | 45.52% | 0.04735 | 0.00015494 |
| 2 | 0003 | [1602, 801, 2670, 1869] | 21.40% | 0.03193 | 0.00013892 |
| 3 | 0004 | [1068, 801, 2136, 1869] | 17.70% | 0.00718 | 0.00004495 |
| 4 | 0002 | [267, 1068, 1335, 2136] | 38.57% | 0.01257 | 0.00003749 |

The outer-arc renders show fragmented and largely diffuse responses.
Cross-model agreement remained below 0.05 in the four windows.

## Interior strip ranking

The scout's short strips contain about 6 mm of height. Where the band
around a w074 period fell outside the measurable lag range, ranking
used the strongest available lag alongside cross-model agreement and
scorable area. Every strip had ten settings per model.

| Interior rank | Target | Native Z | Sheet | Size, mm | Scorable | Agreement | Score |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| 1 | 01 | 4200 | 0001 | 10.00 × 5.99 | 10.80% | 0.29978 | 0.00196528 |
| 2 | 04 | 11000 | 0001 | 10.00 × 5.99 | 4.46% | 0.23150 | 0.00054131 |
| 3 | 02 | 6400 | 0001 | 10.00 × 5.98 | 21.03% | 0.14410 | 0.00040424 |
| 4 | 03 | 8600 | 0002 | 8.51 × 5.98 | 13.54% | 0.01738 | 0.00009463 |
| 5 | 05 | 13800 | 0002 | 6.82 × 5.91 | 16.05% | −0.01710 | 0.00000000 |

Target 01 had the highest cross-model agreement, but its supported
area was sparse and the bright clusters were isolated. The montage
`top_candidates.png` presents the eight highest-scoring outer and
interior windows together. It uses anonymous candidate IDs with
CT alongside the two probability views. The separate
`candidate_key.json` maps those IDs to native scout runs and UV windows.
The audit establishes a screening shortlist. Legibility remains
unconfirmed.

All local outputs are under `outputs/pherc0813_first_letters_audit/`.

```bash
python tools/audit_pherc0813_wraps.py geometry
python tools/audit_pherc0813_wraps.py scout
python tools/audit_pherc0813_wraps.py surface-ink
python tools/audit_pherc0813_wraps.py control-reference
python tools/audit_pherc0813_wraps.py scout-ink
```
