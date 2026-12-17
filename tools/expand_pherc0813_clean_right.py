"""Grow and weld PHerc. 0813 Z=8600 tiles using local crease measurements."""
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
from pipeline.stitch import load_charts, registration_graph, shared_quads
from tools.audit_pherc0813_z8600_tiled import measure, render
from tools.reconstruct_pherc0813_z8600 import HALO, STRIDE, WIDTH, Z_STOP, check_z, read_json
from tools.widen_pherc0813_z8600 import MIN_NOVELTY, OUT as WIDE, RECIPE, render_organizer

OUT = WIDE.with_name("pherc0813_z8600_curved_tiled")
ANCHOR = WIDE / "patches/plus_u_inner_v00"
ANGLE_LIMIT = 0.12
RESIDUAL_LIMIT = 0.30
SAMPLE_HALO = 40


def arrays(folder):
    xyz, normals, valid = (np.load(folder / f"{key}.npy") for key in ("xyz", "normals", "valid"))
    check_z(xyz)
    return xyz, normals, valid


def crease_metrics(xyz, normals, valid):
    """Measure turn and normal displacement on edges between interior vertices."""
    inside = ndi.binary_erosion(valid, structure=np.ones((3, 3), bool))
    magnitudes = np.linalg.norm(normals[inside], axis=-1)
    result = dict(valid_pixels=int(valid.sum()), passed=False)
    if (not len(magnitudes) or not np.isfinite(magnitudes).all()
            or np.any(magnitudes <= 0) or not np.isfinite(xyz[inside]).all()):
        return result

    turns = []
    steps = []
    for axis, key in ((1, "du"), (0, "dv")):
        x, n, m = (np.swapaxes(array, 0, axis) for array in (xyz, normals, inside))
        good = m[:-1] & m[1:]
        first, second = unit(n[:-1][good]), unit(n[1:][good])
        delta = x[1:][good] - x[:-1][good]
        dot = np.einsum("ij,ij->i", first, second)
        turns.append(np.arccos(np.clip(dot, -1, 1)))
        step = np.abs(np.einsum("ij,ij->i", delta, unit(first + second)))
        residual = float(np.quantile(step, .95)) if len(step) else None
        result[f"interior_p95_abs_{key}_dot_n_voxels"] = residual
        result[f"interior_{key}_edges"] = len(step)
        steps.append(residual)
    turn = float(np.quantile(np.concatenate(turns), .95)) if any(map(len, turns)) else None
    result["interior_p95_crease_turn_radians"] = turn
    result["passed"] = (turn is not None and turn <= ANGLE_LIMIT
                        and all(step is not None and step <= RESIDUAL_LIMIT for step in steps))
    return result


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
    xyz, normals, valid = arrays(folder)
    check_z(xyz, halo=SAMPLE_HALO)
    reader.check_chunk_z(int(np.floor(xyz[..., 2].max() + SAMPLE_HALO)) // reader.chunks[0])
    seed, = read_json(path / "seeds.json")
    check_z(seed["xyz"])
    if len(seed["supported"]) != len(seed["xyz"]) or not all(seed["supported"]):
        raise ValueError(f"Seed lacks a contiguous supported span at {path}")
    certificate = read_json(folder / "geometry_certificate.json")
    if not certificate["certified"] or certificate["metrics"]["interior_fill"]["holes"]:
        raise ValueError(f"Expected certified geometry with zero hole fills at {path}")
    return crease_metrics(xyz, normals, valid)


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


def seed_candidates(reader, xyz, normals, valid, parent_center, u, du, target, prior):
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


def run_geometry():
    cfg = configuration(WIDE)
    cfg.update(min_sheet_size_mm=[10, 10], fill_interior_holes=False)
    atomic_json(OUT / "run_config.json", cfg)
    paths = [ANCHOR]
    entries = []
    with (ROOT / "build/libhip_sheet_geometry.so").open("rb") as library:
        digest = hashlib.file_digest(library, "sha256").hexdigest()
    report = dict(source_commit="1be8fc3", recipe=RECIPE, bounding_halo=HALO,
                  planned_overlap_voxels=WIDTH - STRIDE, native_z_stop_exclusive=Z_STOP,
                  interior_crease_turn_max_radians=ANGLE_LIMIT,
                  interior_normal_step_max_voxels=RESIDUAL_LIMIT,
                  hip_sheet_geometry_sha256=digest, attempts=entries)
    with closing(open_native_ct(cfg)) as reader:
        report["anchor"] = verify_patch(reader, ANCHOR)
        if not report["anchor"]["passed"]:
            raise ValueError("The wide-strip anchor failed the local crease gate")
        # Each ray advances by one planned tile stride after an accepted fit.
        for name, dv, du in (("+v", 1, 0), ("-v", -1, 0), ("+u", 0, 1), ("-u", 0, -1)):
            parent = ANCHOR
            for ring in range(3):
                xyz, normals, valid = patch_arrays(parent)
                center = np.median(xyz[valid], axis=0)
                n = unit(np.median(normals[valid], axis=0))
                u = unit(np.cross([0., 0., 1.], n))
                # Match the chart's +u polarity for the directional search.
                horizontal = valid[:, 1:] & valid[:, :-1]
                if np.median((xyz[:, 1:] - xyz[:, :-1])[horizontal] @ u) < 0:
                    u = -u
                step_u = du * u
                prior = cKDTree(np.concatenate([x[m] for x, _, m in map(patch_arrays, paths)]))
                target_z = center[2] + dv * STRIDE
                accepted = None
                examined = []
                offsets = (260 * dv, 310 * dv, 205 * dv, 160 * dv) if dv else (0, -140, 140, -245, 245)
                for probe, offset in enumerate(offsets, 1):
                    target = target_z + offset
                    if target + WIDTH / 2 + HALO + SAMPLE_HALO >= Z_STOP:
                        continue
                    candidates = seed_candidates(reader, xyz, normals, valid, center, u, du, target, prior)
                    for _, points, refs, novelty in candidates:
                        mid = points[len(points) // 2]
                        if any(np.linalg.norm(mid - other) < 27 for other in examined):
                            continue
                        examined.append(mid)
                        path = OUT / "trials" / f"ridge_{name}_{ring:02d}_{len(examined):02d}"
                        roi_low, roi_high = xyz[valid].min(0), xyz[valid].max(0)
                        xy_shift = STRIDE * step_u[:2]
                        low = np.floor(np.r_[np.minimum(roi_low[:2] + xy_shift, points[:, :2].min(0)),
                                              target_z - WIDTH / 2]).astype(int) - HALO
                        high = np.ceil(np.r_[np.maximum(roi_high[:2] + xy_shift, points[:, :2].max(0)),
                                              target_z + WIDTH / 2]).astype(int) + HALO + 1
                        verify_bounds(reader, high)
                        local = dict(cfg, xy_bounds=[*low[:2], *high[:2]], z_bounds=[low[2], high[2]],
                                     seed_z=round(float(mid[2])))
                        seed = dict(id="sheet_0001", xyz=points.tolist(), normals=refs.tolist(),
                                    supported=[True] * len(points), seed_z=local["seed_z"])
                        atomic_json(path / "run_config.json", local)
                        for filename in ("seeds.json", "anchors_3d.json"):
                            atomic_json(path / filename, [seed])
                        entry = dict(path=str(path), parent=str(parent), direction=name, target_z=target,
                                     seed_median_distance_voxels=novelty, seed_points=len(points),
                                     roi_bounds_xyz=[low.tolist(), high.tolist()])
                        entries.append(entry)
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
                            entry["crease"] = verify_patch(reader, path)
                            if entry["crease"]["passed"]:
                                sources = list(load_charts([parent, path]))
                                groups, _, _, _ = registration_graph(sources, 2.2, dense_retry=True)
                                entry["registered_to_parent"] = len(groups) == 1 and len(groups[0]) == 2
                                if entry["registered_to_parent"]:
                                    paths.append(path)
                                    accepted = path
                        report["accepted"] = [str(p) for p in paths]
                        atomic_json(OUT / "tile_report.json", report)
                        if accepted or len(examined) >= 2 * probe:
                            break
                    if accepted:
                        break
                if not accepted:
                    break
                parent = accepted
    report["accepted"] = [str(p) for p in paths]
    atomic_json(OUT / "tile_report.json", report)
    weld_selection(paths)


def weld_selection(paths):
    cfg = configuration(OUT)
    if (any(cfg.get(key) != value for key, value in RECIPE.items())
            or cfg.get("reference_uv") or cfg.get("fill_interior_holes") is not False):
        raise ValueError("Stage 5 requires the bounded geometry recipe with hole filling disabled")
    if not paths:
        raise ValueError("Stage 5 requires a crease-gated tile")
    with closing(open_native_ct(cfg)) as reader:
        verify_bounds(reader, np.r_[cfg["xy_bounds"][2:], cfg["z_bounds"][1]])
        for path in paths:
            if not verify_patch(reader, path)["passed"]:
                raise ValueError(f"Stage 5 input failed the local crease gate: {path}")
    run_stage(5, OUT, ("--explicit-patches", "--skip-ink-inference",
                       *(arg for path in paths for arg in ("--patch-dir", str(path)))))


def assembly():
    info, = read_json(OUT / "05_report.json")["assemblies"]
    return OUT / "stitched" / info["id"], info


def main():
    global OUT

    ensure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("geometry", "weld", "audit", "studio", "organizer"))
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    mode = args.mode
    if mode == "geometry":
        run_geometry()
        return
    if mode == "weld":
        weld_selection([Path(path) for path in read_json(OUT / "tile_report.json")["accepted"]])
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
