# PHerc0813 lower-Z atlas

The atlas contains the byte-identical `3055e4f` anchor and one connected chart each for `L02.01` and `LB1.01`. Local native CT supplied all tracing and sampling. The cache manifest and all 846 PNG files present before the run passed SHA-256 verification, including the 843 files in the prior manifest. The anchor archive, `README.md`, and `assets/high_quality/` also passed verification. [Preservation manifest](preservation.json)

| Chart | support_pixels | uv_fill_fraction | Width × height (mm) | p95 \|du · n\| seam / interior | p95 \|dv · n\| seam / interior | Peak RSS / VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|
| 3055e4f | 2,106,049 | 0.46634 | 14.30 × 28.41 | 0.27764 / 0.26165 | 0.26393 / 0.24736 | 2.76 / 9.39 |
| L02.01 | 1,361,421 | 0.24549 | 9.03 × 6.18 | 0.05183 / 0.06120 | 0.05085 / 0.05889 | 4.33 / 11.56 |
| LB1.01 | 1,858,786 | 0.36129 | 13.24 × 24.99 | 0.04398 / 0.00814 | 0.04286 / 0.00848 | 4.33 / 12.24 |
| Combined Total | 5,326,256 | 0.27360 | 54.03 × 46.98 | 0.26697 / 0.07618 | 0.25210 / 0.07215 | 4.33 / 12.24 |

Support counts vertices with full CT-stack coverage and a direct Stage 5 ridge hit. Per-chart dimensions are the longest uninterrupted arcs along the final UV axes. The combined dimensions describe the padded atlas raster at 9.362 µm per pixel. UV fill counts valid vertices over each chart rectangle or the combined raster. The source anchor area baseline was 406.3 mm². [Weld audit](atlas_audit.json)

The first L02 trace produced disconnected patches. The final L02 weld uses the recovered scout component to guide 42 overlapping native CT tile fits, followed by baseline ARAP, cleanup, and centerline locking. L02 retained 82.19% through cleanup and spans approximately 36–101° of the scout’s 36–123° polar extent. LB1 used 23 baseline traced patches and retained 99.09%. Their closest vertices are 6.45 native voxels apart. Both charts reach within two native voxels of each scouted Z endpoint.

The pooled seam and interior percentiles use exact anchor geometry with replayed anchor ownership. The original anchor report supplies its own row. The replay recovered labels for 4,198,259 anchor vertices and left 16,901 without a label. The audit records both sets of anchor statistics.

The successful stages peaked at 10.04 GB of sampled system memory. Concurrent L02 refinement and LB1 inference were halted at 12.817 GB VRAM. The sequential retries produced the delivered geometry and renders within the memory caps. [Phase measurements and aborted attempts](memory_profile.json)

The 5,771 × 5,018 raster gives each chart a 20-pixel gap to the other charts and a 20-pixel outer border. The OBJ uses anchor-relative UV units so the existing UV and normal records stay byte-identical. The material applies the normalization to address the shared texture raster. The stream contains 7,923,021 vertices and 15,581,514 faces in 316,451,628 compressed bytes. [Mesh verification](mesh_verification.json) · [Compressed OBJ](atlas.obj.zst) · [Material](atlas.mtl)

Each lower chart has four aligned native-pitch CT and four 256 × 256 tiled Studio soft-loss −n PNGs at depth offsets −1, 0, +1, and +2. Each also has eight co-registered rotated crops with the `lower_z_peak_` prefix. The atlas textures place the matching full-chart PNGs at their packed UV coordinates. [L02.01 renders](L02.01/) · [LB1.01 renders](LB1.01/) · [Atlas textures](atlas_textures/)

Base commit `ecae02c0ab6dcd467f70f1d104566a0baf38652a`.
