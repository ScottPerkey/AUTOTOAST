# PHerc0813 60 × 60 mm expansion scout

The ten strongest candidates and the 3055e4f anchor give **1,093.0 mm²** on the requested baseline. All 68 shortlisted regions give **1,529.6 mm²** after weighting by native CT ridge hits, or **1,549.5 mm²** by geometric footprint. The surveyed regions leave **2,070.4 mm²** to find before a 3,600 mm² expansion is supported.

Start with **L02.01** and **LB1.01** as separate charts alongside 3055e4f. They are the largest measured leads and take the running estimate to **732.9 mm²**. Trace and certify the rest of the top ten in rank order. The scout found no demonstrated same-sheet bridge through the fold or from a radial neighbor into the anchor. The exterior ridge remains unresolved and contributes zero to the totals. A 60 × 60 mm pack at physical scale also requires allowance for UV boundaries and gutters.

## Ranked regions

All ten are below the fold. Their winding numbers relative to 3055e4f are unresolved. The median native radii are measured from XY (3950, 4050) to help relocate them. Each is an adjacent chart candidate.

| Rank | Region | Median radius (vox) | Native Z | Width × height (mm) | Geometric area (mm²) | Estimated supported area (mm²) | Estimated support pixels | Flatness / 100 | P90 normal drift | Cumulative with anchor (mm²) |
| ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | L02.01 | 2,548.0 | 5,004–7,188 | 27.69 × 14.20 | 190.1 | 190.1 | 2,168,756 | 44.5 | 5.0° | 596.4 |
| 2 | LB1.01 | 2,674.0 | 5,100–7,188 | 19.12 × 12.02 | 139.4 | 136.5 | 1,557,287 | 47.6 | 5.7° | 732.9 |
| 3 | LD032.02 | 2,035.5 | 3,852–5,340 | 12.40 × 7.29 | 64.7 | 62.0 | 707,276 | 43.6 | 5.7° | 794.9 |
| 4 | LD064.01 | 2,057.5 | 4,428–5,412 | 9.14 × 5.93 | 58.1 | 58.1 | 662,948 | 42.8 | 5.9° | 853.0 |
| 5 | L02.02 | 2,365.5 | 5,652–6,732 | 12.65 × 6.70 | 55.8 | 55.8 | 636,670 | 44.6 | 5.3° | 908.8 |
| 6 | LD048.03 | 2,455.0 | 5,580–6,708 | 10.14 × 6.50 | 56.3 | 52.8 | 602,308 | 40.7 | 6.8° | 961.6 |
| 7 | LD032.05 | 2,188.0 | 4,524–5,460 | 9.34 × 7.06 | 35.3 | 35.3 | 402,920 | 42.4 | 6.4° | 996.9 |
| 8 | L02.03 | 1,999.0 | 4,068–5,100 | 5.98 × 7.09 | 35.9 | 34.4 | 392,946 | 42.6 | 6.0° | 1,031.3 |
| 9 | LB1.02 | 2,668.0 | 6,012–7,020 | 9.16 × 8.94 | 32.8 | 32.1 | 366,277 | 39.4 | 8.4° | 1,063.4 |
| 10 | LD016.02 | 2,283.0 | 4,884–5,748 | 8.96 × 5.56 | 29.5 | 29.5 | 337,083 | 42.7 | 6.4° | 1,093.0 |

## Anchor-adjacent offsets

Positive is outward and negative is inward. Each offset counts locally resolved radial CT ridges from the anchor in each usable polar bin. Winding identity across bins requires tracing.

| Offset | Bins with radial peak | Largest geometric patch (mm²) | Highest ranked passing patch | Native Z of passing patch | Estimated supported area (mm²) | Passing charts after alias screening |
| ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| -2 | 3,409 | 1.78 | — | — | — | 0 |
| -1 | 3,518 | 3.52 | A-1.01 | 7,824–8,088 | 3.44 | 4 |
| +1 | 3,518 | 6.69 | A+1.01 | 8,040–8,520 | 6.41 | 5 |
| +2 | 3,425 | 1.48 | A+2.02 | 9,936–10,032 | 1.05 | 1 |

## Coverage and scoring

- Sampled level-0 native CT at 9.362 µm. The 300 lower-Z sections span 12–7,188, and the 128 anchor sections span 7,344–10,392. Section pitch is 24 voxels axially, 1° angularly and one voxel radially from radius 800 through 3,699. The lower search stops before the 7,200–7,331 fold. The anchor-adjacent search follows the sampled polar footprint of the anchor. Depths above 10,400 are outside the requested bands.
- Connected components use four-neighbor cell adjacency, measured ridges, a polar seam at 180°, and a 15° local normal-drift limit. The radial residual gate is 5.5 native voxels projected onto the fitted normal. Outer local ridge ranks, the outer face of sustained material, and depth-seeded peaks inside that face provide lower-Z leads. Thin exterior ridges separated from the bulk by air can give convincing geometry. Their material identity remains unresolved.
- Each component receives up to 48 distributed HIP queries through `RidgeField` and `hip_sheet_geometry.hip`. A hit requires a ridge within 2.2 native voxels and a normal within 22°. Passing requires at least 65% HIP hits and four or more coherent tracks at two of up to six independent local probe sites. The software checks local separation of at least 4.5 voxels at those probe sites. The overlap screen drops a candidate when more than 5% of the smaller region's sampled vertices coincide within 4.5 voxels. These checks estimate regional quality from samples. A full-resolution trace and clearance audit are needed to certify continuity and distinguish neighboring windings.
- The area estimate is connected geometric footprint times sampled HIP hit fraction. The support-pixel estimate divides that area by the native sampling pitch squared. Width and height estimate maximum measured spans along the two grid directions. The score is `100 × exp(−P90 normal drift in degrees / 20 − P90 projected residual in voxels / 8)`. Rank uses estimated supported area, then flatness. The 406.3 mm² starting value is the supplied 14.304 × 28.406 mm chart footprint. The anchor's 2,106,049 support pixels come from its separate dense weld audit.
- The supplied anchor Z range is 7,331.604–10,399.998. The preserved compressed OBJ vertex stream spans 7,349.748–10,399.996 and provided the actual polar reference. The scout retained the requested anchor baseline.

[Native coverage](native_coverage.png) · [Area progression](cumulative_area.png) · [Example radial CT profile](radial_profile.png) · [Full audit and seeds](survey.json)

## Run and verification

The run took **81.9 s**. Sampled peak system RAM was **7.19 GB**, process-group RSS peaked at **1.65 GB**, and total VRAM peaked at **2.38 GB** on the RX 9070. The reader downloaded zero chunks. The scout streamed the compressed anchor through a pipe and produced no ASCII OBJ file. The results and sources occupy less than 1 MB of file payload. [Resource profile](memory_profile.json)

`python -m py_compile tools/*.py` passed. All 843 starting PNGs present in this checkout matched their pre-run SHA-256, along with README.md, all three high-quality assets, the anchor OBJ archive, and the prior scout results. The requested count of 887 exceeds the checkout inventory by 44. [Preservation record](preservation.json)

Run on the same cached dataset from the repository root with a fresh output directory and the DRM VRAM counter for the discrete GPU.

```bash
python tools/profile_pherc0813_run.py \
  --vram-used /sys/class/drm/card1/device/mem_info_vram_used \
  --report renders/scout_60mm/repeat/memory_profile.json \
  --max-rss-bytes 25600000000 --max-system-used-bytes 25600000000 \
  --max-vram-bytes 12800000000 \
  -- python tools/scout_clean_region.py pherc0813 --out renders/scout_60mm/repeat
```
