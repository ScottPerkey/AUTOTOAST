# PHerc0813 lower-Z atlas repair

The repair starts from `a62ab2781caa21c2fe777d1e5312ab9648efd6a4`. The compressed atlas preserves the complete `3055e4f` OBJ payload, including its vertices, UVs, normals, and faces. SHA-256 verification covered 855 protected files, including the pre-run `README.md`, `assets/high_quality/`, and all pre-existing renders outside this atlas directory. [Preservation manifest](preservation.json) · [Mesh verification](mesh_verification.json)

| Chart | Version | support_pixels | uv_fill_fraction | Width × height (mm) | p95 \|du · n\| seam / interior | p95 \|dv · n\| seam / interior | CT d0 fiber sharpness | Peak RSS / VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LB1.01 | Before | 1,858,786 | 0.36129 | 13.24 × 24.99 | 0.04398 / 0.00814 | 0.04286 / 0.00848 | 2.319 | 4.33 / 12.24 |
| LB1.01 | After | 1,887,825 | 0.36129 | 13.27 × 25.00 | 0.03875 / 0.00697 | 0.04009 / 0.00742 | 2.447 | 4.33 / 12.46 |
| L02.01 | Before | 1,361,421 | 0.24549 | 9.03 × 6.18 | 0.05183 / 0.06120 | 0.05085 / 0.05889 | 5.866 | 4.33 / 11.56 |
| L02.01 | After | 1,616,419 | 0.31135 | 17.52 × 11.57 | 0.05082 / 0.01937 | 0.04751 / 0.02126 | 7.115 | 4.33 / 12.53 |

Support requires full 65-plane CT coverage and a direct CT ridge hit within 0.75 native voxels. Width and height are the longest uninterrupted arcs along the two native UV axes. Fiber sharpness is the RMS Sobel gradient magnitude of raw `ct_d0` intensities after subtracting a mask-normalized Gaussian background (σ = 2 UV pixels). The metric excludes pixels within eight UV pixels of the chart edge. The audit includes a comparison over the same covered pixels before and after each repair. [Atlas audit](atlas_audit.json)

`LB1.01` selected native normal offsets from a ±3 voxel band at quarter-voxel increments. The fit combined local fiber contrast and normal-direction prominence, with a penalty for departing from a measured native CT ridge. The normal re-snap left the validity mask unchanged, so `valid.mean()` and `uv_fill_fraction` both stayed at `0.3612927949478342`. On identical covered pixels, gradient RMS rose by 5.5%.

`L02.01` fills all 2,970 enclosed UV gaps using multiscale interpolation in the existing cylindrical parameterization. The repair rounds the cutouts that meet the outer rim and blends the interpolated surface into the observed geometry. `valid_pixels` increased by 471,436, from 1,757,230 to 2,228,666. `support_pixels` increased by 254,998, from 1,361,421 to 1,616,419. All added pixels have full CT coverage, and 257,977 meet the strict direct-ridge support test. The added-to-original join and added interior p95 are 0.05229 / 0.04355 voxels along u and 0.04856 / 0.05230 along v. The nearest lower-chart vertices are 5.05 voxels apart.

The 5,771 × 5,018 atlas raster preserves the 20-pixel padding. The verified OBJ stream held 8,394,457 vertices and 16,591,308 faces in 335,187,710 compressed bytes. The mesh verification records the original anchor payload digest and each chart's UV bounds. [Mesh verification](mesh_verification.json)

The run verified four native CT and four Studio soft-loss PNGs per chart using 256 × 256 inference tiles at offsets −1, 0, +1 and +2, plus their co-registered `lower_z_peak_` rotated crops. The atlas packed the full-chart renders with the original anchor textures. The audit records the generated filenames and hashes, including `ct_d0.png` and `ink_studio_softloss_minus_n_d+0.png`. [LB1.01 render report](LB1.01/render_report.json) · [L02.01 render report](L02.01/render_report.json) · [Atlas audit](atlas_audit.json)

The delivered stages peaked at 4.33 GB RSS, 9.59 GB sampled system RAM and 12.53 GB VRAM. `python -m py_compile tools/*.py` passed. [Phase measurements](memory_profile.json)
