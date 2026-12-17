"""CT-only detection of 3D tensor-oriented ridge chains."""

import ctypes as C

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from pipeline.common import NO_PATCH_GEOMETRY, atomic_json, configuration, stage_output
from pipeline.ct import open_native_ct
from pipeline.geometry import RidgeField, unit
from pipeline.hip import ResidentCT, TileLoader, library, ptr


MIN_WIDE_COLUMNS = 120
MAX_WIDE_COLUMNS = 650


class SeedField(ResidentCT):
    def __init__(self, reader, xy, zb):
        self.reader = reader
        lib = library("libhip_sheet_geometry.so")
        p, i = C.c_void_p, C.c_int
        lib.sheet_seed_queries.argtypes = [p, p, i, p, p, p]
        lib.sheet_trace_anchors.argtypes = [p, p, p, i, p, p, p, p, p, p]
        x0, y0, x1, y1 = xy
        # A prediction can step beyond the trace bounds before it is rejected.
        bounds = [x0-16, y0-16, zb[0]-16, x1+16, y1+16, zb[1]+16]
        reader.check_xyz_z(bounds[3:])
        super().__init__(lib, TileLoader(RidgeField(reader)), bounds, reader.shape[::-1])

    def query(self, xyz):
        self.reader.check_xyz_z(xyz)
        xyz = np.ascontiguousarray(xyz, np.float32)
        points, normals = np.empty_like(xyz), np.empty_like(xyz)
        scores = np.empty(len(xyz), np.float32)
        if len(xyz):
            self.loader.check(self.lib.sheet_seed_queries(
                self.handle, ptr(xyz), len(xyz), ptr(points), ptr(normals), ptr(scores),
            ))
        self.reader.check_xyz_z(points[scores > 0])
        return points, normals, scores

    def trace_anchors(self, starts, normals, low, high, center=None):
        self.reader.check_xyz_z(starts)
        self.reader.check_xyz_z(high)
        count = len(starts)
        bounds = np.array([*low, *high], np.float32)
        points = np.empty((count, 2048, 3), np.float32)
        directions = np.empty_like(points)
        supported = np.empty((count, 2048), bool)
        lengths = np.empty((2, count), np.int32)
        self.loader.check(self.lib.sheet_trace_anchors(
            self.handle, ptr(starts), ptr(normals), count, ptr(bounds),
            None if center is None else ptr(center), ptr(points), ptr(directions),
            ptr(supported), ptr(lengths),
        ))
        points[:, 1023], directions[:, 1023], supported[:, 1023] = starts, normals, True
        chains = []
        for i, (left, right) in enumerate(lengths.T):
            span = slice(1023 - left, 1024 + right)
            self.reader.check_xyz_z(points[i, span])
            chains.append(list(zip(points[i, span], directions[i, span], supported[i, span])))
        return chains


def verified_span(chain, center):
    if len(chain) < MIN_WIDE_COLUMNS:
        return []
    pts, measured, ridge_hit = map(np.asarray, zip(*chain))
    # The tracer orients each measurement against its transported frame.
    reference = unit(ndi.gaussian_filter1d(measured, 1.25, radius=3, axis=0, mode="nearest"))
    align = (measured * reference).sum(axis=1)
    supported = ridge_hit & (align >= 0.85) & (np.abs(measured[:, 2]) <= 0.85)
    if len(pts) > MAX_WIDE_COLUMNS:
        counts = np.r_[0, supported.cumsum()]
        windows = counts[MAX_WIDE_COLUMNS:] - counts[:-MAX_WIDE_COLUMNS]
        first = windows.argmax()
        span = slice(first, first + MAX_WIDE_COLUMNS)
        pts, measured, reference, supported = (
            arr[span] for arr in (pts, measured, reference, supported)
        )
    if supported.mean() < 0.35 or np.any(align < 0.85):
        return []
    radial = pts[:, :2] - center
    angles = np.unwrap(np.arctan2(radial[:, 1], radial[:, 0]))
    if np.ptp(angles) >= 2 * np.pi:
        return []
    # Interpolate normals through low-contrast runs before the final smoothing.
    columns = np.arange(len(pts))
    good = columns[supported]
    interpolated = np.column_stack([
        np.interp(columns, good, axis[supported]) for axis in measured.T
    ])
    smoothed = unit(ndi.gaussian_filter1d(interpolated, 1.25, radius=3, axis=0, mode="nearest"))
    smoothed = np.where(((smoothed * reference).sum(axis=1) >= 0.85)[:, None],
                        smoothed, reference)
    return list(zip(pts, smoothed, supported))


def detect_seeds(field, xy, zb, z, max_seeds, *, wide=False):
    x0, y0, x1, y1 = xy
    yy, xx = np.mgrid[y0 + 12:y1 - 12:4, x0 + 12:x1 - 12:4]
    queries = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, z)))
    points, directions, score = field.query(queries)
    score[np.abs(directions[:, 2]) > 0.85] = 0
    # Limit candidates per spatial bucket so a bright region cannot dominate
    # the shortlist. Rank resulting chains by supported extent.
    buckets = set()
    shortlist = []
    limit = max(96, max_seeds * 32) if max_seeds else None
    for i in np.argsort(score)[::-1]:
        if score[i] <= 0 or (limit is not None and len(shortlist) >= limit):
            break
        bucket = tuple(np.floor(points[i, :2] / 80).astype(int))
        if bucket in buckets:
            continue
        buckets.add(bucket)
        shortlist.append(i)
    if not shortlist:
        return [], int((score > 0).sum())
    center = None
    if wide:
        # Infer the cross-section center from the distribution of CT ridges
        # in the seed plane. Quantiles exclude isolated detections.
        edges = np.percentile(points[score > 0, :2], (5, 95), axis=0)
        center = edges.mean(axis=0).astype(np.float32)
    chains = field.trace_anchors(
        points[shortlist], directions[shortlist],
        np.array([x0, y0, zb[0]]) + [4, 4, 0],
        np.array([x1, y1, zb[1]]) - [4, 4, 0], center,
    )
    seeds = []
    trees = []

    def verified_short_span(chain):
        if len(chain) < 12:
            return []
        pts = np.asarray([p[0] for p in chain], np.float32)
        traced_n = np.asarray([p[1] for p in chain], np.float32)
        raw_pts, raw_n, raw_score = field.query(pts)
        disp = np.linalg.norm(raw_pts - pts, axis=-1)
        align = np.abs(np.sum(raw_n * traced_n, axis=-1))
        ok = (raw_score > 0) & (disp <= 1.0) & (align >= 0.85) & (np.abs(raw_n[:, 2]) <= 0.85)
        best = []
        cur = []
        gaps = 0
        for idx, is_ok in enumerate(ok):
            if is_ok:
                gaps = 0
                cur.append((pts[idx], raw_n[idx], True))
                if len(cur) > len(best):
                    best = cur
            else:
                gaps += 1
                if gaps <= 3 and cur:
                    cur.append((pts[idx], traced_n[idx], False))
                else:
                    cur = []
                    gaps = 0
        while best and not best[-1][2]:
            best.pop()
        return best

    chains = [verified_span(c, center) if wide else verified_short_span(c) for c in chains]
    for chain in sorted(chains, key=lambda c: sum(p[2] for p in c), reverse=True):
        if len(chain) < 12:
            continue
        xyz = np.asarray([p[0] for p in chain])
        if any((tree.query(xyz)[0] < 8).any() for tree in trees):
            continue
        trees.append(cKDTree(xyz))
        seeds.append(dict(
            id=f"sheet_{len(seeds) + 1:04d}",
            xyz=xyz.tolist(),
            normals=[p[1].tolist() for p in chain],
            supported=[bool(p[2]) for p in chain],
            seed_z=z,
        ))
        if max_seeds and len(seeds) >= max_seeds:
            break
    return seeds, int((score > 0).sum())


def main():
    out = stage_output(__doc__)
    cfg = configuration(out)
    atomic_json(out / "run_config.json", cfg)
    reader = open_native_ct(cfg)
    try:
        with SeedField(reader, cfg["xy_bounds"], cfg["z_bounds"]) as field:
            seeds, hits = detect_seeds(
                field, cfg["xy_bounds"], cfg["z_bounds"], cfg["seed_z"], cfg["max_seeds"],
                wide=cfg["scan"] == "PHerc0813",
            )
    finally:
        reader.close()
    atomic_json(out / "seeds.json", seeds)
    atomic_json(out / "anchors_3d.json", seeds)
    atomic_json(out / "01_report.json", dict(
        tensor_sigma=1, normal_direction_nms=True, nms_queries=hits,
        seed_count=len(seeds), absolute_brightness_threshold=False,
        ct_only=True, source=reader.manifest["identity"]["source"], level=0, downloaded_chunks=reader.downloaded,
        roi_bytes_read=reader.roi_bytes_read,
    ))
    if not seeds:
        print("No oriented CT ridge chains found in the seed ROI", flush=True)
        raise SystemExit(NO_PATCH_GEOMETRY)
    print(f"Detected {len(seeds)} CT-only 3D ridge chains", flush=True)
