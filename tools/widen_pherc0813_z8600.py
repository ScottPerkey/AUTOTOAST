"""Continue the PHerc. 0813 weld circumferentially with novel CT ridge seeds."""
import argparse
from contextlib import closing
import hashlib
import itertools
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import NO_PATCH_GEOMETRY, atomic_json, configuration, ensure_environment
from pipeline.ct import open_native_ct
from pipeline.hip import ResidentCT
from pipeline.profiles import ROOT
from pipeline.run_pipeline import run_stage
from pipeline.seed import SeedField
from pipeline.stitch import load_charts, registration_graph
from tools.audit_pherc0813_z8600_tiled import measure, render
from tools.reconstruct_pherc0813_z8600 import (
    HALO, OUT as BASE, SCOUT, WIDTH, Z_STOP, chart, check_z, read_json, tile_guide,
)

OUT = BASE.with_name("pherc0813_z8600_wide_strip")
ROWS = (8340, 8600, 8860)
MIN_NOVELTY = 120
TARGET_WIDTH_MM = 10
TARGET_MESH_CM2 = 0.25
SLOTS = (("minus_u", -50, 56), ("plus_u_inner", 665, 316), ("plus_u_outer", 1030, 665))
TRACE_LOW = np.array([4750, 1800, 7900])
TRACE_HIGH = np.array([7250, 5100, 9360])
RECIPE = dict(scan="PHerc0813", offline=True, native_z_stop=Z_STOP, fit_iterations=96, expand_steps=400,
              min_ridge_support=0.2, min_mask_retention=0.7,
              overlap_only=True, export_source_owner=True, hip_export_normals=True)


def retained_tiles():
    return [BASE / "patches" / f"u{u:02d}_v{v:02d}" for u, v in itertools.product((0, 1), range(3))]


def cloud(patch):
    xyz, valid = chart(patch / "surfaces/sheet_0001")
    return xyz[valid]


def trace_bank(reader, xyz, normals, valid, row_z):
    """Start native ridge traces on scout vertices and preserve their +u orientation."""
    ij = np.argwhere(valid)
    points = xyz[valid]
    refs = normals[valid]
    eligible = (abs(points[:, 2] - row_z) <= 108) & (ij[:, 1] > 44) & (ij[:, 1] < 665)
    ids = np.flatnonzero(eligible)[::30]
    bounds = [*TRACE_LOW[:2], *TRACE_HIGH[:2]], [TRACE_LOW[2], TRACE_HIGH[2]]
    with SeedField(reader, *bounds) as field:
        starts, directions, score = field.query(points[ids])
        check_z(starts)
        alignment = np.einsum("ij,ij->i", directions, refs[ids])
        good = ((score > 0) & (abs(alignment) >= 0.85)
                & (np.linalg.norm(starts - points[ids], axis=1) <= 2.5))
        starts, directions = starts[good], directions[good]
        directions *= np.where(alignment[good] < 0, -1, 1)[:, None]
        chains = field.trace_anchors(starts, directions, TRACE_LOW, TRACE_HIGH)
        # A second, transverse tracker uses two ridge queries per exported step.
        stride = slice(None, None, 5)
        transverse = field.trace_anchors(
            np.ascontiguousarray(starts[stride]), np.ascontiguousarray(directions[stride]),
            TRACE_LOW, TRACE_HIGH, np.array([5900, 3330], np.float32),
        )
    indices = ids[good]
    bank = []
    for start, index, chain in zip(np.vstack((starts, starts[stride])),
                                   np.r_[indices, indices[stride]], chains + transverse):
        points, directions, hit = map(np.asarray, zip(*chain))
        check_z(points)
        anchor = np.argmin(np.linalg.norm(points - start, axis=1))
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        u = ij[index, 1] + arc - arc[anchor]
        bank.append((points, directions, hit, u, anchor))
    return bank


def rank_seeds(bank, prior, inner, center_u, center_z):
    """Trim first, then measure each proposed core against every accepted tile."""
    ranked = []
    duplicate_count = 0
    for xyz, normal, hit, u, anchor in bank:
        use = hit & (abs(u - center_u) <= WIDTH / 2) & (abs(xyz[:, 2] - center_z) <= 125)
        edges = np.flatnonzero(np.diff(np.r_[False, use, False]))
        spans = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 10]
        if not spans:
            continue
        slices = np.concatenate([np.arange(a, b) for a, b in spans])
        distance = np.full(len(xyz), np.inf)
        inner_distance = np.full(len(xyz), np.inf)
        distance[slices] = prior.query(xyz[slices])[0]
        inner_distance[slices] = inner.query(xyz[slices])[0]
        for start, stop in spans:
            selection = slice(start, stop)
            median = float(np.median(distance[selection]))
            if median < MIN_NOVELTY:
                duplicate_count += 1
                continue
            gap = float(inner_distance[selection].min())
            rank = ((stop - start) - 0.5 * max(gap - 8, 0)
                    - 0.045 * abs(np.median(u[selection]) - center_u))
            ranked.append((rank, xyz[selection], normal[selection], u[selection],
                           dict(seed_median_distance_voxels=median,
                                seed_min_inner_distance_voxels=gap,
                                seed_contiguous_points=int(stop - start),
                                seed_u_span=[float(u[start]), float(u[stop - 1])],
                                traced_anchor_xyz=xyz[anchor].tolist())))
    ranked.sort(key=lambda record: record[0], reverse=True)
    return ranked, duplicate_count


def contiguous_paths(points, normals, hits, u, previous, anchor):
    """Extract fresh four-voxel paths from a band of oriented ridge queries."""
    if not hits.any():
        return
    length = hits.astype(np.int16)
    cost = np.zeros(hits.shape)
    parents = np.full(hits.shape, -1, np.int16)
    gaps = previous.query(points.reshape(-1, 3))[0].reshape(hits.shape)
    for col in range(1, len(points)):
        delta = points[col, :, None, :] - points[col - 1, None, :, :]
        spacing = np.linalg.norm(delta, axis=-1)
        dz = np.abs(delta[..., 2])
        cosine = normals[col] @ normals[col - 1].T
        edge = ((spacing >= 2.5) & (spacing <= 5.6) & (dz <= 2.6) & (cosine >= .85)
                & hits[col, :, None] & hits[col - 1, None, :])
        penalty = cost[col - 1] + (spacing - 4)**2 + dz**2
        score = np.where(edge, length[col - 1] * 1000 - penalty, -np.inf)
        live = np.flatnonzero(edge.any(axis=1))
        parent = score[live].argmax(axis=1)
        length[col, live] += length[col - 1, parent]
        cost[col, live] = penalty[live, parent]
        parents[col, live] = parent
    ends = np.argsort((length * 1000 - cost).ravel())[::-1]
    used = set()
    for index in ends[:600]:
        col, row = np.unravel_index(index, length.shape)
        if length[col, row] < 12:
            break
        path = []
        while row >= 0:
            path.append((col, row))
            row = parents[col, row]
            col -= 1
        cols, rows = np.asarray(path[::-1]).T
        if np.median(gaps[cols, rows]) < MIN_NOVELTY:
            continue
        key = (int(cols[0] // 8), int(cols[-1] // 8), int(points[cols[0], rows[0], 2] // 8))
        if key in used:
            continue
        used.add(key)
        pos, norm = points[cols, rows], normals[cols, rows]
        yield pos, norm, np.ones(len(cols), bool), u[cols], np.argmin(np.linalg.norm(pos - anchor, axis=1))
        if len(used) == 8:
            break


def guided_seeds(reader, bank, prior, inner, center_u, row_z):
    """Requery a narrow axial band around independent native CT traces."""
    shortlist = []
    for points, normals, hit, u, anchor in bank:
        inside = (abs(u - center_u) <= WIDTH / 2) & (abs(points[:, 2] - row_z) <= 88)
        ids = np.flatnonzero(inside)
        if len(ids) < 48 or np.ptp(ids) + 1 != len(ids):
            continue
        points, normals, u = points[ids], normals[ids], u[ids]
        novelty = prior.query(points)[0]
        if (novelty >= MIN_NOVELTY).sum() < 20:
            continue
        closest = inner.query(points)[0].min()
        # Prefer trace guides that reach incoming geometry and also sample new arc.
        score = hit[ids].sum() - 0.6 * closest - 0.15 * abs(np.median(points[:, 2]) - row_z)
        shortlist.append((score, points, normals, u, points[len(points) // 2]))
    shortlist.sort(key=lambda row: row[0], reverse=True)
    selected = []
    for row in shortlist:
        if any(np.linalg.norm(row[4] - other[4]) < 12 for other in selected):
            continue
        selected.append(row)
        if len(selected) == 16:
            break
    bounds = [*TRACE_LOW[:2], *TRACE_HIGH[:2]], [TRACE_LOW[2], TRACE_HIGH[2]]
    with SeedField(reader, *bounds) as field:
        for _, xyz, normal, u, anchor in selected:
            # Project the axial search direction onto the ridge tangent plane.
            vertical = np.array([0., 0., 1.]) - normal[:, 2, None] * normal
            vertical /= np.maximum(vertical[:, 2, None], .25)
            offsets = np.arange(-30, 31, 1.5)
            predicted = xyz[:, None, :] + offsets[None, :, None] * vertical[:, None, :]
            check_z(predicted)
            ref = np.broadcast_to(normal[:, None, :], predicted.shape)
            snapped, measured, strength = ResidentCT.query(
                field, predicted.reshape(-1, 3), ref.reshape(-1, 3), 2.5,
            )
            snapped = snapped.reshape(predicted.shape)
            measured = measured.reshape(predicted.shape)
            check_z(snapped)
            hit = ((strength.reshape(predicted.shape[:2]) > 0)
                   & (np.einsum("ijk,ijk->ij", measured, ref) >= .85)
                   & (np.linalg.norm(snapped - predicted, axis=-1) <= 2.5))
            yield from contiguous_paths(snapped, measured, hit, u, prior, anchor)


def grow_tile(reader, cfg, folder, row_z, center_u, previous_u, scout, bank, prior, inner):
    xyz, _, valid = scout
    nearest = np.argwhere(valid & (abs(xyz[..., 2] - row_z) < 1))
    row = int(np.median(nearest[:, 0]))
    guide = tile_guide(xyz, valid, np.array([row, center_u]))
    ranked, duplicates = rank_seeds(
        itertools.chain(bank, guided_seeds(reader, bank, prior, inner, center_u, row_z)),
        prior, inner, center_u, row_z,
    )
    overlap = WIDTH - abs(center_u - previous_u)
    if overlap < 260:
        raise RuntimeError(f"Planned overlap {overlap} is below 260 voxels")
    evidence = dict(tile=folder.name, center_z=row_z, center_u=center_u,
                    interval_u=[center_u - WIDTH // 2, center_u + WIDTH // 2],
                    neighbor_center_u=previous_u, planned_overlap_voxels=overlap,
                    rejected_duplicate_cores=duplicates, eligible_cores=len(ranked),
                    minimum_seed_median_distance_voxels=MIN_NOVELTY)
    trials = []
    previews = []
    for _, points, normals, _, record in ranked:
        center = points[len(points) // 2]
        if any(np.linalg.norm(center - other) < 26 for other in trials):
            continue
        trials.append(center)
        trial = OUT / "seed_previews" / folder.name / f"seed_{len(trials):02d}"
        check_z(points)
        low = np.floor(np.vstack((guide, points)).min(axis=0)).astype(int)
        high = np.ceil(np.vstack((guide, points)).max(axis=0)).astype(int) + 1
        low[2], high[2] = row_z - WIDTH // 2, row_z + WIDTH // 2
        low, high = low - HALO, high + HALO
        check_z(high, halo=16)
        reader.check_chunk_z((high[2] - 1) // reader.chunks[0])
        seed = dict(id="sheet_0001", xyz=points.tolist(), normals=normals.tolist(),
                    supported=[True] * len(points), seed_z=int(round(center[2])))
        local = dict(cfg, xy_bounds=[*low[:2], *high[:2]], z_bounds=[low[2], high[2]],
                     seed_z=seed["seed_z"])
        choice = dict(**evidence, **record, roi_bounds_xyz=[low.tolist(), high.tolist()],
                      seed_native_z_range=[float(points[:, 2].min()), float(points[:, 2].max())])
        atomic_json(trial / "run_config.json", local)
        atomic_json(trial / "seeds.json", [seed])
        atomic_json(trial / "anchors_3d.json", [seed])
        try:
            run_stage(2, trial, timing_dir=OUT)
        except subprocess.CalledProcessError as error:
            if error.returncode != NO_PATCH_GEOMETRY:
                raise
        else:
            ribbon = np.load(trial / "vertical/sheet_0001_xyz.npy")
            mask = np.load(trial / "vertical/sheet_0001_valid.npy")
            check_z(ribbon)
            spacing = inner.query(ribbon[mask][::4], workers=4)[0]
            score = np.log1p((spacing < 5).sum()) * 30 + np.log1p((spacing < 20).sum()) * 10
            score += min(110, len(points)) - 1.3 * spacing.min()
            previews.append((score, trial, choice, dict(
                vertices=int(mask.sum()), sampled_near_inner_5=int((spacing < 5).sum()),
                sampled_near_inner_20=int((spacing < 20).sum()), minimum_inner_distance=spacing.min(),
            )))
            if (spacing < 5).sum() >= 100 and len(points) >= 65:
                break
        if len(trials) >= 7:
            break
    for _, trial, choice, preview in sorted(previews, key=lambda item: item[0], reverse=True):
        print(dict(**choice, preview=preview), flush=True)
        shutil.copytree(trial, folder, dirs_exist_ok=True)
        atomic_json(folder / "01_report.json", dict(ct_only=True, seed_count=1, **choice, preview=preview))
        try:
            run_stage(3, folder, timing_dir=OUT)
        except subprocess.CalledProcessError as error:
            if error.returncode != NO_PATCH_GEOMETRY:
                raise
            continue
        report, = read_json(folder / "03_report.json")["sheets"]
        if not (report["certified"] and report["metrics"]["positive_local_jacobian"]
                and report["clearance_threshold"] == 4.5 and report["uv_cosine_threshold"] == 0.35):
            raise RuntimeError(f"Unexpected Stage 3 certificate at {folder}")
        vertices = cloud(folder)
        return dict(**choice, certified=True, attempts=len(trials), preview=preview,
                    valid_pixels=len(vertices), metrics=report["metrics"]), vertices
    return dict(**evidence, certified=False, attempts=len(trials)), None


def reconstruct(axial_centers):
    cfg = configuration(BASE)
    if any(cfg.get(key) != value for key, value in RECIPE.items()) or cfg.get("reference_uv"):
        raise ValueError("Baseline configuration differs from the bounded, reference-free recipe")
    cfg["min_sheet_size_mm"] = [TARGET_WIDTH_MM, 0]
    atomic_json(OUT / "run_config.json", cfg)
    kept = retained_tiles()
    source = SCOUT / "surfaces/sheet_0001"
    xyz, valid = chart(source)
    scout = (xyz, np.load(source / "normals.npy"), valid)
    previous = [cloud(path) for path in kept]
    inner_by_side = {-1: previous[:3], 1: previous[3:]}
    previous.extend(cloud(BASE / "patches" / f"u02_v{v:02d}") for v in range(3))
    reports = []
    paths = [*kept]
    with closing(open_native_ct(cfg)) as reader:
        bank = {z: trace_bank(reader, *scout, z) for z in axial_centers}
        for label, u, parent_u in SLOTS:
            sign = -1 if u < parent_u else 1
            inner = cKDTree(np.concatenate(inner_by_side[sign]))
            column = []
            for v in (0, 2, 1):
                folder = OUT / "patches" / f"{label}_v{v:02d}"
                prior = cKDTree(np.concatenate(previous))
                z = axial_centers[v]
                result, vertices = grow_tile(reader, cfg, folder, z, u, parent_u,
                                             scout, bank[z], prior, inner)
                reports.append(result)
                if vertices is not None:
                    previous.append(vertices)
                    column.append(vertices)
                    paths.append(folder)
            if column:
                inner_by_side[sign] = column
    with (ROOT / "build/libhip_sheet_geometry.so").open("rb") as library:
        digest = hashlib.file_digest(library, "sha256").hexdigest()
    atomic_json(OUT / "tile_report.json", dict(
        baseline=str(BASE), retained=[str(p) for p in kept],
        axial_centers=list(axial_centers),
        excluded_duplicate_column=[f"u02_v{v:02d}" for v in range(3)],
        planned_tile_width_voxels=WIDTH, bounding_halo=HALO,
        hip_sheet_geometry_sha256=digest, native_z_stop_exclusive=Z_STOP,
        new_tiles=reports))
    weld(paths, kept, cfg)


def weld(paths, kept, cfg):
    """Weld the overlap-connected continuation of the original component."""
    if any(cfg.get(key) != value for key, value in RECIPE.items()) or cfg.get("reference_uv"):
        raise ValueError("Weld configuration differs from the bounded, reference-free recipe")
    sources = list(load_charts(paths))
    groups, edges, _, _ = registration_graph(
        sources, cfg["profile"]["geometry"]["max_surface_distance_voxels"], dense_retry=True,
    )
    required = set(kept)
    runs = [source.path.parent.parent for source in sources]
    group = next((indices for indices in groups if required <= {runs[i] for i in indices}), None)
    if group is None:
        raise RuntimeError("The retained PHerc. 0813 tiles lost overlap connectivity")
    component = [runs[i] for i in group]
    atomic_json(OUT / "component_report.json", dict(
        included=[str(run) for run in component],
        disconnected=[str(run) for run in runs if run not in component],
        overlap_matches=[dict(first=runs[i].name, second=runs[j].name, matches=data["matches"],
                              median_distance_voxels=data["median_distance_voxels"])
                         for i, j, data in edges],
    ))
    run_stage(5, OUT, ("--explicit-patches", "--skip-ink-inference",
                       *(arg for folder in component for arg in ("--patch-dir", str(folder)))))


def render_organizer(assemblies):
    from PIL import Image
    import tifffile
    import torch

    from pipeline.infer import load_surface_volume
    from tools.infer_3d_autonomous_splat import SurfaceDetector

    torch.set_num_threads(2)
    detector = SurfaceDetector("ink_9um")
    for assembly in assemblies:
        stack, valid = load_surface_volume(assembly)
        indices = len(stack) // 2 + detector.offsets
        planes = np.stack([stack[i] for i in indices])
        planes[:, ~valid] = 0
        probability = detector.predict(planes, valid)
        probability[~valid] = 0
        low, high = np.percentile(probability[valid], [50, 99.9])
        scaled = np.clip((probability - low) / max(high - low, 1e-12), 0, 1)
        gray = np.where(valid, 255 - np.rint(scaled * 255), 0).astype(np.uint8)
        png = assembly / "ink_9um_plus_n_d0.png"
        tif = assembly / "ink_9um_plus_n_d0_probability.tif"
        Image.fromarray(np.stack((gray, valid.astype(np.uint8) * 255), axis=-1)).save(png)
        tifffile.imwrite(tif, probability)
        atomic_json(assembly / "organizer_ink_9um_report.json", dict(
            checkpoint="checkpoints/organizer/step-075000.pth", checkpoint_sha256=detector.sha256,
            shape=list(valid.shape), valid_pixels=int(valid.sum()), uv_pitch_voxels=1,
            polarity=1, depth_offset=0, depth_indices=indices.tolist(), tile_size=detector.width,
            probability=tif.name, image=png.name, display_percentiles_median_p999=[low, high]))


def audit_novelty():
    """Independently verify seed novelty in certification order."""
    prior = [cloud(BASE / "patches" / f"u{u:02d}_v{v:02d}")
             for u, v in itertools.product(range(3), repeat=2)]
    records = []
    for tile in read_json(OUT / "tile_report.json")["new_tiles"]:
        if not tile["certified"]:
            continue
        folder = OUT / "patches" / tile["tile"]
        seed, = read_json(folder / "seeds.json")
        points = np.asarray(seed["xyz"])
        check_z(points)
        if not all(seed["supported"]):
            raise ValueError(f"Unsupported seed core point at {folder}")
        tree = cKDTree(np.concatenate(prior))
        distance = float(np.median(tree.query(points, workers=4)[0]))
        if distance < MIN_NOVELTY or tile["planned_overlap_voxels"] < 260:
            raise ValueError(f"Novelty or planned overlap failed at {folder}")
        vertices = cloud(folder)
        stride = 32
        geometry_distance = np.median(tree.query(vertices[::stride], workers=4)[0])
        records.append(dict(tile=tile["tile"], seed_median_distance_voxels=distance,
                            certified_vertex_subsample_stride=stride,
                            median_certified_vertex_distance_voxels=geometry_distance))
        prior.append(vertices)
    return records


def main():
    global OUT

    ensure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reconstruct", "weld", "audit", "studio", "organizer"))
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--axial-centers", nargs=3, type=int, default=ROWS, metavar="Z")
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    mode = args.mode
    if mode == "reconstruct":
        check_z([0, 0, max(args.axial_centers)], halo=WIDTH // 2 + HALO + 36)
        if not all(TRACE_LOW[2] + 125 <= z < TRACE_HIGH[2] - 125 for z in args.axial_centers):
            parser.error("Axial centers must lie inside the bounded ridge search")
        reconstruct(args.axial_centers)
        return
    if mode == "weld":
        audit_novelty()
        cfg = configuration(OUT)
        kept = retained_tiles()
        new = [OUT / "patches" / row["tile"] for row in read_json(OUT / "tile_report.json")["new_tiles"]
               if row["certified"]]
        weld([*kept, *new], kept, cfg)
        return
    stitch = read_json(OUT / "05_report.json")
    assemblies = [OUT / "stitched" / row["id"] for row in stitch["assemblies"]]
    if mode == "audit":
        with closing(open_native_ct(configuration(OUT))) as reader:
            summaries = {}
            for row, assembly in zip(stitch["assemblies"], assemblies):
                measurements = measure(assembly, reader, write_sections=False)
                summaries[assembly.name] = dict(
                    chart_width_mm=row["chart_width_mm"], chart_height_mm=row["chart_height_mm"],
                    valid_pixels=row["valid_pixels"], **measurements,
                    meets_width_target=row["chart_width_mm"] >= TARGET_WIDTH_MM,
                    meets_supported_area_target=measurements["supported_mesh_cm2"] >= TARGET_MESH_CM2,
                )
        atomic_json(OUT / "weld_audit.json", dict(
            assemblies=summaries, seed_deduplication=audit_novelty(),
            target_chart_width_mm=TARGET_WIDTH_MM, target_supported_mesh_cm2=TARGET_MESH_CM2,
            native_z_stop_exclusive=Z_STOP,
            target_met=any(r["meets_width_target"] and r["meets_supported_area_target"]
                           for r in summaries.values())))
    elif mode == "studio":
        import torch
        from pipeline.infer import load_studio_model

        torch.set_num_threads(2)
        _, model = load_studio_model(torch)
        for assembly in assemblies:
            render(assembly, model, torch, jobs=((-1, 0), (-1, 1), (1, 0)))
    else:
        render_organizer(assemblies)


if __name__ == "__main__":
    main()
