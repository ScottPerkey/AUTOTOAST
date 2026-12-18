"""Grow and weld PHerc. 0813 Z=8600 tiles using native geometric certification."""
import argparse
from contextlib import closing
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import NO_PATCH_GEOMETRY, atomic_json, configuration, ensure_environment
from pipeline.ct import open_native_ct
from pipeline.geometry import unit
from pipeline.hip import ResidentCT
from pipeline.profiles import ROOT
from pipeline.run_pipeline import run_stage
from pipeline.seed import SeedField
from pipeline.stitch import MIN_NORMAL_ALIGNMENT, load_charts, registration_graph, shared_quads
from pipeline.audit_pherc0813_z8600_tiled import measure, render
from pipeline.reconstruct_pherc0813_z8600 import HALO, STRIDE, WIDTH, Z_STOP, check_z, read_json
from pipeline.widen_pherc0813_z8600 import MIN_NOVELTY, OUT as WIDE, RECIPE, render_organizer

OUT = WIDE.with_name("pherc0813_z8600_native_cert_tiled")
ANCHOR = WIDE / "patches/plus_u_inner_v00"
MATCH_DISTANCE = 2.2
SAMPLE_HALO = 40


def arrays(folder):
    xyz, normals, valid = (np.load(folder / f"{key}.npy") for key in ("xyz", "normals", "valid"))
    check_z(xyz)
    return xyz, normals, valid


def patch_arrays(path):
    return arrays(path / "surfaces/sheet_0001")


def verify_bounds(reader, high):
    # Include the seed transform padding and the outward CT sampling envelope.
    check_z(high, halo=SAMPLE_HALO)
    reader.check_chunk_z(int(high[2] + SAMPLE_HALO - 1) // reader.chunks[0])


def verify_patch(reader, path):
    cfg = configuration(path)
    if any(cfg.get(key) != value for key, value in RECIPE.items()) or cfg.get("reference_uv"):
        raise ValueError(f"Unexpected geometry recipe at {path}")
    verify_bounds(reader, np.r_[cfg["xy_bounds"][2:], cfg["z_bounds"][1]])
    folder = path / "surfaces/sheet_0001"
    xyz, _, _ = arrays(folder)
    check_z(xyz, halo=SAMPLE_HALO)
    reader.check_chunk_z(int(np.floor(xyz[..., 2].max() + SAMPLE_HALO)) // reader.chunks[0])
    seed, = read_json(path / "seeds.json")
    check_z(seed["xyz"])
    if len(seed["supported"]) != len(seed["xyz"]) or not all(seed["supported"]):
        raise ValueError(f"Seed lacks a contiguous supported span at {path}")
    certificate = read_json(folder / "geometry_certificate.json")
    metrics = certificate["metrics"]
    if (not certificate["certified"] or not metrics["unit_spacing_pass"]
            or not metrics["positive_local_jacobian"] or certificate["uv_cosine_threshold"] != .35
            or certificate["clearance_threshold"] != 4.5):
        raise ValueError(f"Unexpected native geometric certificate at {path}")
    return certificate


def transport(field, points, normals, z):
    """Follow a CT ridge axially in short tangent steps from a fitted chart."""
    points = points.copy()
    normals = normals.copy()
    live = np.ones(len(points), bool)
    gaps = np.zeros(len(points), int)
    for _ in range(int(np.ceil(abs(points[:, 2] - z).max() / 4)) + 2):
        step = np.clip(z - points[:, 2], -4., 4.)
        tangent = np.array([0., 0., 1.]) - normals[:, 2, None] * normals
        predicted = points + step[:, None] * tangent / np.maximum(tangent[:, 2, None], .3)
        check_z(predicted)
        hit_xyz, hit_n, score = ResidentCT.query(field, predicted, normals, 1.5)
        if (score > 0).any():
            check_z(hit_xyz[score > 0])
        good = live & (score > 0) & ((hit_n * normals).sum(axis=-1) >= .85)
        points = np.where(good[:, None], hit_xyz, predicted)
        normals[good] = hit_n[good]
        gaps = np.where(good, 0, gaps + 1)
        live &= gaps <= 6
        if not live.any():
            break
    return points[live & good], normals[live & good]


def seed_candidates(reader, xyz, normals, valid, parent_center, u, du, target, prior, *, core=None):
    """Trace from the incoming chart, then trim to contiguous direct ridge hits."""
    center = parent_center + STRIDE * du * u
    surface_z = xyz[valid, 2]
    rim_z = np.clip(target, surface_z.min() + 48, surface_z.max() - 48)
    sampled = valid & (abs(xyz[..., 2] - rim_z) < 9)
    eligible = np.flatnonzero(sampled)[::12]
    points, refs = xyz.reshape(-1, 3)[eligible], normals.reshape(-1, 3)[eligible]
    if not len(points):
        return []
    low = np.floor(np.r_[np.minimum(points[:, :2].min(0), center[:2]) - 470,
                         min(points[:, 2].min(), target) - 20]).astype(int)
    high = np.ceil(np.r_[np.maximum(points[:, :2].max(0), center[:2]) + 470,
                         max(points[:, 2].max(), target) + 21]).astype(int)
    verify_bounds(reader, high)
    with SeedField(reader, [*low[:2], *high[:2]], [low[2], high[2]]) as field:
        starts, refs = transport(field, points, refs, target)
        if not len(starts):
            return []
        starts = np.ascontiguousarray(starts, np.float32)
        refs = np.ascontiguousarray(refs, np.float32)
        chains = field.trace_anchors(starts, refs, low, high)
        chains += field.trace_anchors(starts, refs, low, high, np.array([5900, 3330], np.float32))
        starts = np.tile(starts, (2, 1))
        refs = np.tile(refs, (2, 1))
    candidates = []
    for start, ref, chain in zip(starts, refs, chains):
        points, measured, supported = map(np.asarray, zip(*chain))
        check_z(points)
        anchor = np.argmin(np.linalg.norm(points - start, axis=1))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        arc -= arc[anchor]
        arc *= np.sign(np.cross([0., 0., 1.], ref) @ u)
        along = arc + (start - parent_center) @ u
        expected_u = STRIDE * du
        keep = supported & (abs(along - expected_u) <= WIDTH / 2) & (abs(points[:, 2] - target) <= 12)
        if core is not None:
            keep &= ((points >= core[0]) & (points < core[1])).all(axis=1)
        cuts = np.flatnonzero(np.diff(np.r_[False, keep, False]))
        for first, last in zip(cuts[::2], cuts[1::2]):
            if last - first < 20:
                continue
            q, n = points[first:last], measured[first:last]
            distance = prior.query(q)[0]
            novelty = float(np.median(distance))
            if novelty < MIN_NOVELTY:
                continue
            rank = len(q) - .12 * abs(np.median(along[first:last]) - expected_u)
            candidates.append((rank, q, n, novelty))
    return sorted(candidates, key=lambda candidate: candidate[0], reverse=True)


DIRECTIONS = (("+v", 1, 0), ("-v", -1, 0), ("+u", 0, 1), ("-u", 0, -1))


def fit_neighbor(reader, cfg, paths, path, parent, direction, low, high,
                 points, refs, novelty, **placement):
    """Fit a supported native seed and check overlap with the accepted component."""
    mid = points[len(points) // 2]
    local = dict(cfg, xy_bounds=[*low[:2], *high[:2]], z_bounds=[low[2], high[2]],
                 seed_z=round(float(mid[2])))
    seed = dict(id="sheet_0001", xyz=points.tolist(), normals=refs.tolist(),
                supported=[True] * len(points), seed_z=local["seed_z"])
    atomic_json(path / "run_config.json", local)
    for filename in ("seeds.json", "anchors_3d.json"):
        atomic_json(path / filename, [seed])
    entry = dict(path=str(path), parent=str(parent), direction=direction,
                 seed_median_distance_voxels=novelty, seed_points=len(points),
                 roi_bounds_xyz=[low.tolist(), high.tolist()], **placement)

    print(entry, flush=True)
    try:
        run_stage(2, path, timing_dir=OUT)
        check_z(np.load(path / "vertical/sheet_0001_xyz.npy"), halo=SAMPLE_HALO)
        run_stage(3, path, timing_dir=OUT)
    except subprocess.CalledProcessError as error:
        if error.returncode != NO_PATCH_GEOMETRY:
            raise
        entry["stage_certified"] = False
    else:
        entry["native_certificate"] = verify_patch(reader, path)
        candidate, = load_charts([path])
        candidate_low, candidate_high = np.asarray(candidate.bounds)
        sources = [candidate]
        for source in load_charts(paths):
            source_low, source_high = np.asarray(source.bounds)
            # A match within 2.2 voxels requires the chart bounding boxes to be that close.
            gap = np.maximum(candidate_low - source_high, source_low - candidate_high)
            if np.all(gap <= MATCH_DISTANCE):
                sources.append(source)
        _, edges, _, _ = registration_graph(sources, MATCH_DISTANCE, dense_retry=True)
        entry["overlaps"] = [
            dict(neighbor=str(sources[j].path.parents[1]), **evidence)
            for i, j, evidence in edges if i == 0
        ]
    return entry


def grow_direction(reader, cfg, paths, report, parent, direction, *, prefix, rings, per_probe=2):
    """Search one directional frontier and retain registered native certificates."""
    name, dv, du = direction
    for ring in range(rings):
        xyz, normals, valid = patch_arrays(parent)
        points_in_parent = xyz[valid]
        center = np.median(points_in_parent, axis=0)
        n = unit(np.median(normals[valid], axis=0))
        u = unit(np.cross([0., 0., 1.], n))
        # Match the chart's +u polarity for the directional search.
        horizontal = valid[:, 1:] & valid[:, :-1]
        if np.median((xyz[:, 1:] - xyz[:, :-1])[horizontal] @ u) < 0:
            u = -u
        step_u = du * u
        prior = cKDTree(np.concatenate([x[m] for x, _, m in map(patch_arrays, paths)]))
        roi_low, roi_high = points_in_parent.min(0), points_in_parent.max(0)
        target_z = center[2] + dv * STRIDE
        planned_z_max = target_z + WIDTH / 2 + HALO + 1
        if target_z - WIDTH / 2 - HALO < cfg["z_bounds"][0] or planned_z_max > cfg["z_bounds"][1]:
            break
        accepted = None
        examined = []
        offsets = (260 * dv, 310 * dv, 205 * dv, 160 * dv) if dv else (0, -140, 140, -245, 245)
        for probe, offset in enumerate(offsets, 1):
            target = target_z + offset
            if target + 64 >= cfg["z_bounds"][1]:
                continue
            candidates = seed_candidates(reader, xyz, normals, valid, center, u, du, target, prior)
            for _, points, refs, novelty in candidates:
                mid = points[len(points) // 2]
                if any(np.linalg.norm(mid - other) < 27 for other in examined):
                    continue
                xy_shift = STRIDE * step_u[:2]
                low = np.floor(np.r_[np.minimum(roi_low[:2] + xy_shift, points[:, :2].min(0)),
                                      target_z - WIDTH / 2]).astype(int) - HALO
                high = np.ceil(np.r_[np.maximum(roi_high[:2] + xy_shift, points[:, :2].max(0)),
                                      target_z + WIDTH / 2]).astype(int) + HALO + 1
                if (low[2] < cfg["z_bounds"][0] or high[2] > cfg["z_bounds"][1]
                        or (low[:2] < cfg["xy_bounds"][:2]).any()
                        or (high[:2] > cfg["xy_bounds"][2:]).any()):
                    continue
                verify_bounds(reader, high)
                examined.append(mid)
                path = OUT / "trials" / f"{prefix}_{name}_{ring:02d}_{len(examined):02d}"
                entry = fit_neighbor(reader, cfg, paths, path, parent, name, low, high,
                                     points, refs, novelty, target_z=target, planned_center_z=target_z)
                report["attempts"].append(entry)
                if entry.get("overlaps"):
                    paths.append(path)
                    accepted = path
                report["accepted"] = [str(p) for p in paths]
                atomic_json(OUT / "tile_report.json", report)
                if accepted or len(examined) >= per_probe * probe:
                    break
            if accepted:
                break
        if not accepted:
            break
        parent = accepted


def run_geometry():
    cfg = configuration(WIDE)
    cfg.update(xy_bounds=[4200, 1300, 7600, 5400], z_bounds=[7000, 10400])
    atomic_json(OUT / "run_config.json", cfg)
    paths = [ANCHOR]
    entries = []
    with (ROOT / "build/libhip_sheet_geometry.so").open("rb") as library:
        digest = hashlib.file_digest(library, "sha256").hexdigest()
    report = dict(source_commit="1be8fc3", recipe=RECIPE, bounding_halo=HALO,
                  planned_overlap_voxels=WIDTH - STRIDE, native_z_stop_exclusive=Z_STOP,
                  max_match_distance_voxels=MATCH_DISTANCE,
                  min_abs_normal_alignment=MIN_NORMAL_ALIGNMENT,
                  hip_sheet_geometry_sha256=digest, attempts=entries)
    with closing(open_native_ct(cfg)) as reader:
        report["anchor"] = verify_patch(reader, ANCHOR)
        for direction in DIRECTIONS:
            grow_direction(reader, cfg, paths, report, ANCHOR, direction, prefix="ridge", rings=6)
    report["accepted"] = [str(path) for path in paths]
    atomic_json(OUT / "tile_report.json", report)
    weld_selection(paths)


def measured_weld(reader):
    folder, _ = assembly()
    return measure(folder, reader, write_sections=False)["supported_mesh_cm2"]


def extend_geometry(*, tips=False):
    """Search registered cross-axis neighbors and measure the welded area as it grows."""
    cfg = configuration(OUT)
    report = read_json(OUT / "tile_report.json")
    paths = [Path(path) for path in report["accepted"]]
    accepted = set(paths)
    phase = len(report["attempts"])
    prefixes = ("branch_", "guide_", "from_guide_") if tips else ("ridge_",)
    prefix = "tip" if tips else "branch"
    frontier = sorted(
        (entry for entry in report["attempts"]
         if Path(entry["path"]) in accepted and Path(entry["path"]).name.startswith(prefixes)),
        key=lambda entry: entry["native_certificate"]["metrics"]["valid_pixels"], reverse=True,
    )
    with closing(open_native_ct(cfg)) as reader:
        best_area = measured_weld(reader)
        best_paths = [Path(path) for path in report.get("weld_inputs", report["accepted"])]
        last_weld_count = len(paths)
        current_inputs = best_paths
        for index, entry in enumerate(frontier):
            parent, incoming = Path(entry["path"]), entry["direction"]
            if best_area >= 1.0:
                break
            for direction in DIRECTIONS:
                if direction[0][-1] != incoming[-1]:
                    grow_direction(reader, cfg, paths, report, parent, direction,
                                   prefix=f"{prefix}_{phase:03d}_{index:02d}",
                                   rings=2 if tips else 3, per_probe=1)
            if len(paths) - last_weld_count >= 5 or index == len(frontier) - 1:
                if len(paths) == last_weld_count:
                    continue
                weld_selection(paths)
                last_weld_count = len(paths)
                current_inputs = paths.copy()
                area = measured_weld(reader)
                print(f"Native weld with {len(paths)} charts: {area:.4f} cm² direct ridge support", flush=True)
                if area > best_area:
                    best_area = area
                    best_paths = paths.copy()
        if best_paths != current_inputs:
            weld_selection(best_paths)
        report["weld_inputs"] = [str(path) for path in best_paths]
        atomic_json(OUT / "tile_report.json", report)


def guide_geometry():
    """Use existing certified western charts as witnesses for fresh native ridge seeds."""
    cfg = configuration(OUT)
    report = read_json(OUT / "tile_report.json")
    paths = [Path(path) for path in report["accepted"]]
    best_paths = [Path(path) for path in report.get("weld_inputs", report["accepted"])]
    phase = len(report["attempts"])
    included = {Path(path).name: Path(path) for path in read_json(WIDE / "component_report.json")["included"]}
    with closing(open_native_ct(cfg)) as reader:
        initial_count = len(paths)
        best_area = measured_weld(reader)
        if best_area >= 1.0:
            return
        for name in ("u01_v01", "u00_v01", "u00_v02", "u01_v02", "u00_v00", "u01_v00"):
            guide = included[name]
            xyz, normals, valid = patch_arrays(guide)
            points_in_guide = xyz[valid]
            center = np.median(points_in_guide, axis=0)
            u = unit(np.cross([0., 0., 1.], np.median(normals[valid], axis=0)))
            prior = cKDTree(np.concatenate([x[m] for x, _, m in map(patch_arrays, paths)]))
            witness = cKDTree(points_in_guide)
            local = configuration(guide)
            low = np.r_[local["xy_bounds"][:2], local["z_bounds"][0]]
            high = np.r_[local["xy_bounds"][2:], local["z_bounds"][1]]
            verify_bounds(reader, high)
            examined = []
            chosen = False
            for offset in (0, -120, 120, 220, -220):
                target = center[2] + offset
                if not low[2] + HALO <= target < high[2] - HALO:
                    continue
                candidates = seed_candidates(reader, xyz, normals, valid, center, u, 0, target, prior,
                                             core=(low + HALO, high - HALO))
                ranked = sorted(candidates, key=lambda item: item[0] - .9 * np.median(witness.query(item[1])[0]),
                                reverse=True)
                for _, points, refs, novelty in ranked:
                    mid = points[len(points) // 2]
                    if any(np.linalg.norm(mid - other) < 35 for other in examined):
                        continue
                    examined.append(mid)
                    path = OUT / "trials" / f"guide_{phase:03d}_{name}_{len(examined):02d}"
                    entry = fit_neighbor(reader, cfg, paths, path, guide, "-u", low, high,
                                         points, refs, novelty, target_z=target, guide=str(guide))
                    report["attempts"].append(entry)
                    chosen = bool(entry.get("overlaps"))
                    if chosen:
                        paths.append(path)
                    report["accepted"] = [str(p) for p in paths]
                    atomic_json(OUT / "tile_report.json", report)
                    break
                if chosen:
                    grow_direction(reader, cfg, paths, report, path, DIRECTIONS[-1],
                                   prefix=f"from_guide_{phase:03d}_{name}", rings=2, per_probe=1)
                    break
        if len(paths) != initial_count:
            weld_selection(paths)
            area = measured_weld(reader)
            print(f"Guided native weld with {len(paths)} charts: {area:.4f} cm² direct ridge support", flush=True)
            if area < best_area:
                weld_selection(best_paths)
            else:
                best_paths = paths
        report["weld_inputs"] = [str(path) for path in best_paths]
        atomic_json(OUT / "tile_report.json", report)


def weld_selection(paths):
    cfg = configuration(OUT)
    if (any(cfg.get(key) != value for key, value in RECIPE.items())
            or cfg.get("reference_uv")
            or cfg["profile"]["geometry"]["max_surface_distance_voxels"] != MATCH_DISTANCE):
        raise ValueError("Stage 5 requires the bounded native geometry recipe")
    if not paths:
        raise ValueError("Stage 5 requires a certified tile")
    with closing(open_native_ct(cfg)) as reader:
        verify_bounds(reader, np.r_[cfg["xy_bounds"][2:], cfg["z_bounds"][1]])
        for path in paths:
            verify_patch(reader, path)
    run_stage(5, OUT, ("--explicit-patches", "--skip-ink-inference",
                       *(arg for path in paths for arg in ("--patch-dir", str(path)))))


def assembly():
    info, = read_json(OUT / "05_report.json")["assemblies"]
    return OUT / "stitched" / info["id"], info


def main():
    global OUT

    ensure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("geometry", "extend", "guide", "tips", "weld", "audit", "studio", "organizer"))
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    mode = args.mode
    if mode == "geometry":
        run_geometry()
        extend_geometry()
        guide_geometry()
        extend_geometry(tips=True)
        return
    if mode == "extend":
        extend_geometry()
        return
    if mode == "guide":
        guide_geometry()
        return
    if mode == "tips":
        extend_geometry(tips=True)
        return
    if mode == "weld":
        selection = read_json(OUT / "tile_report.json")
        weld_selection([Path(path) for path in selection.get("weld_inputs", selection["accepted"])])
        return
    folder, row = assembly()
    if mode == "audit":
        with closing(open_native_ct(configuration(OUT))) as reader:
            measurements = measure(folder, reader, write_sections=False)
        xyz, _, valid = arrays(folder)
        components = ndi.label(shared_quads(valid))[1]
        check_z(xyz, halo=SAMPLE_HALO)
        selection = read_json(OUT / "tile_report.json")
        atomic_json(OUT / "weld_audit.json", dict(
            valid_pixels=row["valid_pixels"], chart_width_mm=row["chart_width_mm"],
            chart_height_mm=row["chart_height_mm"], welded_components=components,
            new_tiles_attempted=len(selection["attempts"]),
            new_tiles_accepted=len(selection["accepted"]) - 1,
            new_tiles_welded=len(selection.get("weld_inputs", selection["accepted"])) - 1,
            target_supported_mesh_cm2=1.0,
            target_met=components == 1 and measurements["supported_mesh_cm2"] >= 1.0,
            native_z_stop_exclusive=Z_STOP, **measurements))
        return
    if mode == "studio":
        import torch
        from pipeline.infer import load_studio_model

        torch.set_num_threads(2)
        _, model = load_studio_model(torch)
        render(folder, model, torch, jobs=((-1, 0), (-1, 1), (1, 0)))
        files = ("ct_d0.png", "ink_studio_softloss_minus_n_d+0.png",
                 "ink_studio_softloss_minus_n_d+1.png", "ink_studio_softloss_plus_n_d+0.png")
    else:
        render_organizer([folder])
        files = ("ink_9um_plus_n_d0.png",)
    destination = OUT / "renders"
    destination.mkdir(exist_ok=True)
    for name in files:
        shutil.copy2(folder / name, destination / name)


if __name__ == "__main__":
    main()
