# Bounded PHerc0813 v9 First Letters pilot

The pilot evaluated the calibrated v9 checkpoint at the audited native XYZ centers (2896, 3056, 4200) and (5404, 3332, 6400), in 267³ cubes measuring 2.500 mm per side at 9.362 µm. Each cube was filled using 27 overlapping 128³ model windows. The native CT reader enforced Z < 10,500 for scout, geometry, and Studio sampling, including every halo and entire backing chunk. [PHerc0813 target audit](pherc0813_first_letters_audit.md)

Both seed methods drew from the same CT ridge candidate pool and used the same chain verification, AUTOTOAST growth, and clearance certification. Geometry ranked by native ridge score. The v9 order used the tangent-plane 95th-percentile score minus the plane mean. A normal-offset penalty suppressed candidates with a strong mean peak at ±4–6 voxels. At each depth, each method grew up to two distinct verified seed chains. The montage renders the highest-ranked certified seed with a connected CT-supported patch, using the six combinations of −n and +n at signed native offsets −1, 0, and +1.

| Native Z | Seed method | Rendered seed | Certified vertices | Connected supported pixels in render window |
| ---: | --- | --- | ---: | ---: |
| 4,200 | v9 guided | sheet 0002 | 362,248 | 17,197 |
| 4,200 | Geometry only | sheet 0001 | 423,162 | 20,223 |
| 6,400 | v9 guided | sheet 0002 | 397,985 | 30,344 |
| 6,400 | Geometry only | sheet 0002 | 570,591 | 171,234 |

The first-ranked v9 seed failed certification at both depths. The geometry method certified both chains at Z 4,200 and its second chain at Z 6,400. Geometry-only seeds produced more connected CT-supported area at both depths, with the largest margin at Z 6,400. At Z 4,200, the v9-guided +n/+1 panel reached p99 = 0.904 with a mean of 0.744 on supported pixels. At Z 6,400, the largest Studio p99 was 0.313 for v9 and 0.661 for geometry. Support counts are based on CT continuity within the rendered windows. The panels are prediction screens. Legibility remains unconfirmed.

The montage and probability maps are in `outputs/pherc0813_v9_pilot/`. Run `python tools/pilot_pherc0813_v9.py` in the ROCm environment with the cached native CT and released Studio soft-loss checkpoint.
