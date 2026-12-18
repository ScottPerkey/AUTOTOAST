"""Reconstruct nine overlapping native-CT tiles from the PHerc. 0813 scout."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, configuration, ensure_environment
from pipeline.ct import open_native_ct
from pipeline.hip import ResidentCT
from pipeline.profiles import ROOT
from pipeline.run_pipeline import run_stage
from pipeline.seed import SeedField

OUT = ROOT / "outputs/pherc0813_z8600_tiled3x3"
SCOUT = ROOT / "outputs/pherc0813_z8600_scout/fit96_step400_sheet_0001"
REQUEST = np.array([6369, 3241, 8600])
Z_STOP = 10500
HALO = 40
WIDTH = 720
STRIDE = 260


def read_json(path):
    return json.loads(path.read_text())


def check_z(xyz, halo=0):
    z = np.asarray(xyz)[..., 2]
    if not z.size or not np.isfinite(z).all() or z.max() + halo >= Z_STOP:
        raise ValueError(f"Invalid PHerc. 0813 XYZ or halo at native Z >= {Z_STOP}")


def chart(folder):
    xyz = np.load(folder / "xyz.npy")
    valid = np.load(folder / "valid.npy")
    check_z(xyz)
    return xyz, valid


def tile_guide(xyz, valid, center):
    """Place the ROI along the scout chart, extending endpoint tangents for bounds."""
    row, col = center
    vrange = np.arange(row - WIDTH // 2, row + WIDTH // 2 + 1, 8)
    urange = np.arange(col - WIDTH // 2, col + WIDTH // 2 + 1, 8)
    guides = []
    for r in vrange:
        band = valid[max(0, r - 6):r + 7]
        rr, cc = np.nonzero(band)
        if len(cc) < 40:
            continue
        columns, first = np.unique(cc, return_index=True)
        points = xyz[rr[first] + max(0, r - 6), columns].astype(float)
        profile = np.column_stack([np.interp(urange, columns, a) for a in points.T])
        for edge, other, mask in (
            (0, min(32, len(columns) - 1), urange < columns[0]),
            (-1, -min(33, len(columns)), urange > columns[-1]),
        ):
            tangent = points[edge] - points[other]
            tangent *= np.sign(columns[edge] - columns[other]) / np.linalg.norm(tangent)
            profile[mask] += (urange[mask] - columns[edge])[:, None] * tangent
        guides.append(profile)
    return np.concatenate(guides)


def guided_chain(field, baseline, normals, valid, center, low, high):
    """Follow fresh ridge hits across four-voxel scout chart columns."""
    row, col = center
    rows = np.arange(max(0, row - 64), min(baseline.shape[0], row + 65))
    columns = np.arange(max(0, col - WIDTH // 2),
                        min(baseline.shape[1], col + WIDTH // 2 + 1), 4)
    grid = np.ix_(columns, rows)
    prediction = baseline.transpose(1, 0, 2)[grid]
    reference = normals.transpose(1, 0, 2)[grid]
    usable = (valid.T[grid] & (prediction >= low).all(axis=-1)
              & (prediction < high).all(axis=-1))
    if not usable.any():
        return []
    points, directions, strength = ResidentCT.query(field, prediction[usable], reference[usable], 3.5)
    check_z(points)
    hit = np.zeros_like(usable)
    hit[usable] = ((strength > 0) & (np.linalg.norm(points - prediction[usable], axis=-1) <= 4)
                   & (np.abs(directions[:, 2]) < 0.65))
    prediction[usable] = points
    reference[usable] = directions
    length = hit.astype(np.int32)
    cost = np.zeros(hit.shape)
    back = np.full(hit.shape, -1, np.int32)
    for i in range(1, len(columns)):
        step = prediction[i, :, None] - prediction[i - 1, None, :]
        spacing = np.linalg.norm(step, axis=-1)
        dz = np.abs(step[..., 2])
        cosine = reference[i] @ reference[i - 1].T
        edge = ((spacing >= 2.7) & (spacing <= 5.3) & (dz < 1.8) & (cosine > 0.85)
                & hit[i, :, None] & hit[i - 1, None, :])
        edge_cost = cost[i - 1] + (spacing - 4)**2 + dz**2
        choices = np.where(edge, length[i - 1] * 10000 - edge_cost, -np.inf)
        link = np.flatnonzero(edge.any(axis=1))
        parent = choices[link].argmax(axis=1)
        back[i, link] = parent
        length[i, link] += length[i - 1, parent]
        cost[i, link] = edge_cost[link, parent]
    i, j = np.unravel_index(np.argmax(length * 10000 - cost), length.shape)
    chain = []
    while j >= 0 and hit[i, j]:
        chain.append((prediction[i, j], reference[i, j], True))
        j = back[i, j]
        i -= 1
    return chain[::-1]


def fresh_seed(reader, cfg, candidates, tracked, core_low, core_high, center, guide_inputs):
    """Rank contiguous ridge runs anchored to geometry on the already tracked wrap."""
    low = np.r_[cfg["xy_bounds"][:2], cfg["z_bounds"][0]]
    high = np.r_[cfg["xy_bounds"][2:], cfg["z_bounds"][1]]
    with SeedField(reader, cfg["xy_bounds"], cfg["z_bounds"]) as field:
        points, normals, scores = field.query(candidates)
        check_z(points)
        good = ((scores > 0) & (np.linalg.norm(points - candidates, axis=1) <= 4)
                & (np.abs(normals[:, 2]) < 0.65)
                & (points >= core_low).all(axis=1) & (points < core_high).all(axis=1))
        points, normals = points[good], normals[good]
        if not len(points):
            raise RuntimeError("No fresh CT ridge candidates on the tracked wrap")
        chains = field.trace_anchors(points, normals, core_low, core_high)
        guided = guided_chain(field, *guide_inputs, core_low, core_high)
        if guided:
            points = np.vstack((points, guided[len(guided) // 2][0]))
            chains.append(guided)
    ranked = []
    for point, chain in zip(points, chains):
        xyz, normals, hits = map(np.asarray, zip(*chain))
        check_z(xyz)
        distance = tracked.query(xyz)[0]
        anchor = np.argmin(np.linalg.norm(xyz - point, axis=1))
        supported = hits & (distance <= 4)
        if not supported[anchor]:
            continue
        before = np.flatnonzero(~supported[:anchor])
        after = np.flatnonzero(~supported[anchor:])
        core = slice(before[-1] + 1 if len(before) else 0,
                     anchor + after[0] if len(after) else len(xyz))
        count = core.stop - core.start
        if count >= 8:
            ranked.append((count, -np.linalg.norm(point - center), xyz[core], normals[core],
                           int(round(point[2])), distance[core]))
    if not ranked:
        raise RuntimeError("No contiguous CT ridge core on the tracked wrap")
    count, _, xyz, normals, z, distance = max(ranked, key=lambda row: row[:2])
    return dict(id="sheet_0001", xyz=xyz.tolist(), normals=normals.tolist(),
                supported=[True] * count, seed_z=z), dict(
                    query_count=len(candidates), contiguous_seed_points=count,
                    overlap_seed_points=int((distance <= 4).sum()),
                    max_overlap_seed_distance_voxels=float(distance[distance <= 4].max()),
                    native_seed_z_range=[float(xyz[:, 2].min()), float(xyz[:, 2].max())],
                    trace_bounds_xyz=[core_low.tolist(), core_high.tolist()],
                    roi_bounds_xyz=[low.tolist(), high.tolist()])


def main():
    ensure_environment()
    baseline, valid = chart(SCOUT / "surfaces/sheet_0001")
    normals = np.load(SCOUT / "surfaces/sheet_0001/normals.npy")
    if valid.sum() != 1101255:
        raise RuntimeError("Unexpected scout baseline")
    coords = np.argwhere(valid)
    distance, index = cKDTree(baseline[valid]).query(REQUEST)
    origin = coords[index]
    cfg = configuration(SCOUT)
    cfg.pop("reference_uv", None)
    cfg.update(native_z_stop=Z_STOP, fit_iterations=96, expand_steps=400,
               min_ridge_support=0.2, min_mask_retention=0.7,
               overlap_only=True, export_source_owner=True, hip_export_normals=True)
    atomic_json(OUT / "run_config.json", cfg)
    tiles = []
    previous = [baseline[valid]]
    reader = open_native_ct(cfg)
    try:
        for v in (0, -1, 1):
            for u in (0, -1, 1):
                name = f"u{u + 1:02d}_v{v + 1:02d}"
                patch = OUT / "patches" / name
                center = origin + STRIDE * np.array([v, u])
                guide = tile_guide(baseline, valid, center)
                core_low = np.floor(guide.min(axis=0)).astype(int)
                core_high = np.ceil(guide.max(axis=0)).astype(int) + 1
                core_low[2] = int(REQUEST[2]) + v * STRIDE - WIDTH // 2
                core_high[2] = core_low[2] + WIDTH
                low, high = core_low - HALO, core_high + HALO
                check_z(high)
                reader.check_chunk_z(int(high[2]) // reader.chunks[0])
                local = dict(cfg, xy_bounds=[*low[:2], *high[:2]], z_bounds=[low[2], high[2]])
                tracked_parts = []
                for cloud in previous:
                    inside = ((cloud >= low) & (cloud < high)).all(axis=1)
                    tracked_parts.append(cloud[inside])
                tracked_points = np.concatenate(tracked_parts)
                z = REQUEST[2] + v * STRIDE
                nearby = tracked_points[np.abs(tracked_points[:, 2] - z) <= 16]
                # Canonicalize query order and density across overlapping sources.
                _, unique = np.unique(np.floor(nearby / [3, 3, 2]).astype(int), axis=0, return_index=True)
                candidates = nearby[unique]
                seed, evidence = fresh_seed(reader, local, candidates, cKDTree(tracked_points),
                                            core_low, core_high, guide[len(guide) // 2],
                                            (baseline, normals, valid, center))
                local["seed_z"] = seed["seed_z"]
                patch.mkdir(parents=True, exist_ok=True)
                atomic_json(patch / "run_config.json", local)
                for filename in ("seeds.json", "anchors_3d.json"):
                    atomic_json(patch / filename, [seed])
                atomic_json(patch / "01_report.json", dict(ct_only=True, seed_count=1, **evidence))
                print(name, evidence, flush=True)
                run_stage(2, patch, timing_dir=OUT)
                check_z(np.load(patch / "vertical/sheet_0001_xyz.npy"))
                run_stage(3, patch, timing_dir=OUT)
                report, = read_json(patch / "03_report.json")["sheets"]
                if (not report["certified"] or report["clearance_threshold"] != 4.5
                        or report["uv_cosine_threshold"] != 0.35
                        or not report["metrics"]["positive_local_jacobian"]):
                    raise RuntimeError(f"Tile failed certification: {name}")
                xyz, mask = chart(patch / "surfaces/sheet_0001")
                previous.append(xyz[mask])
                tiles.append(dict(tile=name, **evidence, **report,
                                  valid_xyz_bounds=[xyz[mask].min(axis=0).tolist(),
                                                    xyz[mask].max(axis=0).tolist()]))
    finally:
        reader.close()
    with (ROOT / "build/libhip_sheet_geometry.so").open("rb") as lib:
        digest = hashlib.file_digest(lib, "sha256").hexdigest()
    atomic_json(OUT / "tile_report.json", dict(
        requested_xyz=REQUEST.tolist(), tracked_origin_xyz=baseline[tuple(origin)].tolist(),
        scout_distance_voxels=distance, scout_valid_pixels=int(valid.sum()),
        native_z_stop_exclusive=Z_STOP, tile_width_voxels=WIDTH,
        tile_stride_voxels=STRIDE, planned_overlap_voxels=WIDTH - STRIDE, bounding_halo=HALO,
        hip_sheet_geometry_sha256=digest, tiles=tiles))
    run_stage(5, OUT, ("--explicit-patches", "--skip-ink-inference"))


if __name__ == "__main__":
    main()
