"""Continue the flat upper-right PHerc. 0813 leaf with a pre-weld flatness gate."""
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

from pipeline.certify import chart_metrics
from pipeline.common import NO_PATCH_GEOMETRY, atomic_json, configuration, ensure_environment
from pipeline.ct import open_native_ct
from pipeline.geometry import unit
from pipeline.hip import ResidentCT
from pipeline.profiles import ROOT
from pipeline.run_pipeline import run_stage
from pipeline.seed import SeedField
from pipeline.stitch import largest_surface, load_charts, registration_graph
from tools.audit_pherc0813_z8600_tiled import measure, render
from tools.reconstruct_pherc0813_z8600 import HALO, Z_STOP, check_z, read_json
from tools.widen_pherc0813_z8600 import MIN_NOVELTY, OUT as WIDE, RECIPE, render_organizer

OUT = WIDE.with_name("pherc0813_z8600_clean_right")
PARENT = WIDE / "patches/plus_u_inner_v00/surfaces/sheet_0001"
WELD = WIDE / "stitched/assembly_0001"
ANGLE_LIMIT = 0.25
RESIDUAL_LIMIT = 0.30
TILE_LIMIT = 16
# Half-open row/column windows on the certified donor's upper-right leaf.
DONOR_WINDOWS = ((217, 269, 384, 484), (169, 253, 440, 492))
LEAF_EXTENSION_WINDOWS = ((160, 228, 438, 490), (240, 292, 430, 482),
                          (288, 340, 438, 474), (320, 356, 446, 482))
TRACK_LOW = np.array([5650, 3300, 7400])
TRACK_HIGH = np.array([7050, 4650, 9300])


def arrays(folder):
    xyz, normals, valid = (np.load(folder / f"{key}.npy") for key in ("xyz", "normals", "valid"))
    check_z(xyz)
    return xyz, normals, valid


def flatness(xyz, normals, valid):
    """Measure all proposed vertices and edges with two interior endpoints."""
    measured = normals[valid]
    if not len(measured) or not np.isfinite(measured).all():
        return dict(passed=False, valid_pixels=int(valid.sum()))
    median = unit(np.median(measured, axis=0))
    angle = np.arccos(np.clip(unit(measured) @ median, -1, 1))
    inside = ndi.binary_erosion(valid, structure=np.ones((3, 3), bool))
    result = dict(valid_pixels=int(valid.sum()), median_normal=median.tolist(),
                  normal_spread_p95_radians=float(np.quantile(angle, .95)))
    passed = result["normal_spread_p95_radians"] <= ANGLE_LIMIT
    for axis, key in ((1, "du"), (0, "dv")):
        x, n, m = (np.swapaxes(array, 0, axis) for array in (xyz, normals, inside))
        good = m[:-1] & m[1:]
        delta = x[1:][good] - x[:-1][good]
        normal = unit(n[1:][good] + n[:-1][good])
        value = np.abs(np.einsum("ij,ij->i", delta, normal))
        residual = float(np.quantile(value, .95)) if len(value) else None
        result[f"interior_p95_abs_{key}_dot_n_voxels"] = residual
        result[f"interior_{key}_edges"] = int(len(value))
        passed &= residual is not None and residual <= RESIDUAL_LIMIT
    return dict(result, passed=bool(passed))


def save_flat_crop(folder, xyz, normals, valid, cfg, certificate, evidence):
    """Certify the already fitted footprint with its stored HIP normals."""
    local = flatness(xyz, normals, valid)
    if not local["passed"]:
        return local
    geometry = chart_metrics(xyz, valid)
    local["geometry"] = geometry
    if not (geometry["unit_spacing_pass"] and geometry["positive_local_jacobian"]
            and geometry["maximum_abs_uv_cosine"] <= .35):
        local["passed"] = False
        return local
    dest = folder / "surfaces/sheet_0001"
    dest.mkdir(parents=True, exist_ok=True)
    for key, value in zip(("xyz", "normals", "valid"), (xyz, normals, valid)):
        np.save(dest / f"{key}.npy", value)
    inherited = dict(certificate, metrics=geometry, preweld_flatness=local)
    atomic_json(dest / "geometry_certificate.json", inherited)
    atomic_json(folder / "run_config.json", cfg)
    atomic_json(folder / "03_report.json", dict(ct_only=True, sheets=[inherited], **evidence))
    return local


def source_cores(cfg, windows):
    xyz, normals, valid = arrays(PARENT)
    original = flatness(xyz, normals, valid)
    certificate = read_json(PARENT / "geometry_certificate.json")
    owner_names = sorted(read_json(WIDE / "component_report.json")["included"])
    owner_id = owner_names.index(str(PARENT.parent.parent))
    stitched_xyz, _, stitched_valid = arrays(WELD)
    owner = np.load(WELD / "source_owner.npy")
    pixels = np.argwhere(stitched_valid & (owner == owner_id))
    tree = cKDTree(stitched_xyz[tuple(pixels.T)])
    paths, cores = [], []
    for index, (a, b, c, d) in enumerate(windows):
        region = np.s_[a:b, c:d]
        folder = OUT / "patches" / f"donor_{index:02d}"
        source = xyz[region], normals[region], valid[region]
        points = source[0][source[2]]
        low = np.floor(points.min(axis=0)).astype(int) - HALO
        high = np.ceil(points.max(axis=0)).astype(int) + HALO + 1
        check_z(high)
        provenance = dict(donor=str(PARENT), source_window_vu=[[a, b], [c, d]])
        bounds = dict(cfg, xy_bounds=[*low[:2], *high[:2]], z_bounds=[low[2], high[2]])
        metrics = save_flat_crop(folder, *source, bounds, certificate, provenance)
        if not metrics["passed"]:
            raise RuntimeError(f"Donor core failed its flatness gate: {metrics}")
        dist, match = tree.query(points)
        matches = pixels[match[dist <= 2.2]]
        if not len(matches):
            raise RuntimeError("Donor core did not match its source ownership in the wide weld")
        match_bounds = [[int(i), int(j) + 1] for i, j in zip(matches.min(0), matches.max(0))]
        cores.append(dict(**provenance, tile=folder.name, wide_weld_owner=owner_id,
                          matched_wide_vertices=len(matches), wide_weld_window_vu=match_bounds,
                          flatness=metrics))
        paths.append(folder)
    return paths, dict(donor_tile=str(PARENT), full_tile_flatness=original, cores=cores)


def trace_starts(field, xyz, normals, valid, target_z):
    """Use the certified right-hand witness and transport its rim axially if needed."""
    select = valid & (abs(xyz[..., 2] - target_z) < 35)
    select[:, :375] = False
    select[:, 515:] = False
    points, refs = xyz[select][::21], normals[select][::21]
    if len(points) < 8:
        rim_z = np.clip(target_z, 7980, 8685)
        rim = valid & (abs(xyz[..., 2] - rim_z) < 9)
        rim[:, :386] = False
        rim[:, 506:] = False
        points, refs = xyz[rim][::18].copy(), normals[rim][::18].copy()
        if not len(points):
            return points, refs
        # Move in short CT-verified axial steps before any circumferential trace.
        gaps = np.zeros(len(points), int)
        count = int(np.ceil(abs(rim_z - target_z) / 3))
        for _ in range(count):
            remaining = np.clip(target_z - points[:, 2], -3., 3.)
            tangent = np.array([0., 0., 1.]) - refs[:, 2, None] * refs
            prediction = points + remaining[:, None] * tangent / np.maximum(tangent[:, 2, None], .3)
            check_z(prediction)
            points, normal, score = ResidentCT.query(field, prediction, refs, 1.5)
            check_z(points)
            hit = (score > 0) & (np.einsum("ij,ij->i", normal, refs) > .84)
            refs[hit] = normal[hit]
            gaps = np.where(hit, 0, gaps + 1)
            enabled = gaps <= 9
            points, refs, gaps = points[enabled], refs[enabled], gaps[enabled]
            if not len(points):
                return points, refs
    points, measured, score = field.query(points)
    check_z(points)
    dot = (measured * refs).sum(axis=1)
    hit = (score > 0) & (abs(dot) >= .83) & (abs(measured[:, 2]) < .65)
    return points[hit], measured[hit] * np.where(dot[hit] < 0, -1, 1)[:, None]


def proposals(field, xyz, normals, valid, z, prior, connected, direction, *, axial=False):
    points, refs = trace_starts(field, xyz, normals, valid, z)
    if not len(points):
        return [], 0
    starts = np.ascontiguousarray(points, np.float32)
    refs = np.ascontiguousarray(refs, np.float32)
    chains = field.trace_anchors(starts, refs, TRACK_LOW, TRACK_HIGH)
    third = slice(None, None, 3)
    chains += field.trace_anchors(np.ascontiguousarray(starts[third]), np.ascontiguousarray(refs[third]),
                                  TRACK_LOW, TRACK_HIGH, np.array([5900, 3330], np.float32))
    starts = np.vstack((starts, starts[third]))
    candidates = []
    rejected = 0
    for anchor, chain in zip(starts, chains):
        p, n, support = map(np.asarray, zip(*chain))
        check_z(p)
        start = np.argmin(np.linalg.norm(p - anchor, axis=1))
        eligible = support & (abs(p[:, 2] - z) < 74) & (p[:, 1] >= 3590)
        if axial:
            eligible &= (p[:, 1] <= 3835) & (abs(p[:, 0] - anchor[0]) <= 95)
        # The directional search stays on the outward side of the donor face.
        if direction == "+u":
            eligible &= np.arange(len(p)) >= start
        boundaries = np.flatnonzero(np.diff(np.r_[False, eligible, False]))
        for left, right in zip(boundaries[::2], boundaries[1::2]):
            if right - left < 10:
                continue
            q, measured = p[left:right], n[left:right]
            distance = float(np.median(prior.query(q)[0]))
            if distance < MIN_NOVELTY:
                rejected += 1
                continue
            gap = float(connected.query(q)[0].min())
            roughness = np.quantile(np.arccos(np.clip(measured @ unit(np.median(measured, axis=0)), -1, 1)), .95)
            candidates.append((len(q) - .62 * gap - 45 * roughness, q, measured, distance, gap))
    return sorted(candidates, key=lambda row: row[0], reverse=True), rejected


def footprint(points, normals, dimensions, axial_shift=0):
    n = unit(np.median(normals, axis=0))
    u = unit(np.cross([0., 0., 1.], n))
    v = unit(np.cross(n, u))
    axes = np.stack((u, v, n)).astype(np.float32)
    center = points[len(points) // 2] + axial_shift * v
    half = .5 * np.asarray(dimensions)
    corners = center + (half * np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T) @ axes
    return center, axes, corners


def try_grow(reader, cfg, candidates, direction, z, trial_count, connected, *, axial=False):
    selected = []
    attempts = []
    for _, points, normals, distance, gap in candidates:
        center = points[len(points) // 2]
        if any(np.linalg.norm(center - other) < 35 for other in selected):
            continue
        selected.append(center)
        number = len(selected) + trial_count
        trial = OUT / "trials" / f"candidate_{number:03d}"
        shift = (160 if direction == "-v" else -160) if axial else 0
        center, axes, corners = footprint(points, normals, (360, 590 if axial else 390, 95), shift)
        low = np.floor(np.vstack((corners, points)).min(axis=0)).astype(int) - HALO
        high = np.ceil(np.vstack((corners, points)).max(axis=0)).astype(int) + 1 + HALO
        check_z(high, 36)
        reader.check_chunk_z((high[2] - 1) // reader.chunks[0])
        local = dict(cfg, xy_bounds=[*low[:2], *high[:2]], z_bounds=[low[2], high[2]],
                     seed_z=int(round(points[len(points) // 2, 2])))
        seed = dict(id="sheet_0001", xyz=points.tolist(), normals=normals.tolist(),
                    seed_z=local["seed_z"], supported=[True] * len(points))
        atomic_json(trial / "run_config.json", local)
        atomic_json(trial / "seeds.json", [seed])
        atomic_json(trial / "anchors_3d.json", [seed])
        trial_report = dict(trial=trial.name, direction=direction, requested_z=z,
                            seed_median_distance_voxels=distance, seed_minimum_anchor_gap_voxels=gap,
                            supported_seed_points=len(points), seed_xyz=points[len(points) // 2].tolist(),
                            roi_bounds_xyz=[low.tolist(), high.tolist()], footprints=[])
        attempts.append(trial_report)
        print({key: value for key, value in trial_report.items() if key != "footprints"}, flush=True)
        try:
            run_stage(2, trial, timing_dir=OUT)
            check_z(np.load(trial / "vertical/sheet_0001_xyz.npy"))
            run_stage(3, trial, timing_dir=OUT)
        except subprocess.CalledProcessError as error:
            if error.returncode != NO_PATCH_GEOMETRY:
                raise
            trial_report["stage_certified"] = False
        else:
            trial_report["stage_certified"] = True
            source = trial / "surfaces/sheet_0001"
            xyz, normal, mask = arrays(source)
            certificate = read_json(source / "geometry_certificate.json")
            trial_report["whole_fit_flatness"] = flatness(xyz, normal, mask)
            coords = (xyz - center) @ axes.T
            # These nested footprints are fixed before flatness is scored.
            dimensions = ((360, 590 if axial else 390, 95), (280, 260, 74), (216, 170, 64),
                          (160, 110, 52), (112, 76, 46))
            for i, dims in enumerate(dimensions):
                inside = mask & (xyz[..., 1] >= 3590) & (abs(coords) <= .5 * np.asarray(dims)).all(axis=-1)
                inside = largest_surface(inside)
                if not inside.any():
                    continue
                rows, cols = np.nonzero(inside)
                window = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
                vertices = xyz[inside]
                proximity = connected.query(vertices[::4], workers=4)[0]
                evidence = dict(trial=trial.name, direction=direction, dimensions_uvn=list(dims),
                                footprint_center_xyz=center.tolist(), footprint_axes_xyz=axes.tolist(),
                                close_anchor_vertices=int((proximity <= 2.2).sum()))
                metrics = flatness(xyz[window], normal[window], inside[window])
                trial_report["footprints"].append(dict(**evidence, flatness=metrics))
                if not metrics["passed"] or evidence["close_anchor_vertices"] < 8:
                    continue
                folder = OUT / "patches" / f"grown_{number:03d}_{i}"
                final = save_flat_crop(folder, xyz[window], normal[window], inside[window],
                                       local, certificate, evidence)
                if final["passed"]:
                    return attempts, folder, vertices
        if len(selected) >= 5:
            break
    return attempts, None, None


def run_geometry(*, axial=False):
    cfg = configuration(WIDE)
    if any(cfg.get(k) != v for k, v in RECIPE.items()) or cfg.get("reference_uv"):
        raise ValueError("The source run must use the guarded, reference-free recipe")
    cfg.update(xy_bounds=[*TRACK_LOW[:2], *TRACK_HIGH[:2]], z_bounds=[TRACK_LOW[2], TRACK_HIGH[2]],
               min_sheet_size_mm=[14, 0])
    atomic_json(OUT / "run_config.json", cfg)
    donors, donor_report = source_cores(cfg, DONOR_WINDOWS + LEAF_EXTENSION_WINDOWS if axial else DONOR_WINDOWS)
    xyz, normals, valid = arrays(PARENT)
    witness = [arrays(path / "surfaces/sheet_0001") for path in donors]
    anchored = [a[m] for a, _, m in witness]
    previous = []
    for path in read_json(WIDE / "component_report.json")["included"]:
        a, _, m = arrays(Path(path) / "surfaces/sheet_0001")
        previous.append(a[m])
    paths = list(donors)
    searches = []
    with (ROOT / "build/libhip_sheet_geometry.so").open("rb") as library:
        digest = hashlib.file_digest(library, "sha256").hexdigest()
    plan = (("+u", 8175), ("-v", 8030), ("+v", 8310), ("+u", 8065),
            ("+u", 8335), ("-v", 7900), ("+v", 8450), ("+u", 8240), ("+v", 8580))
    if axial:
        plan = (("-v", 7790), ("-v", 7840), ("-v", 7740), ("+v", 8700), ("+u", 8190))
    with closing(open_native_ct(cfg)) as reader, SeedField(
            reader, [*TRACK_LOW[:2], *TRACK_HIGH[:2]], [TRACK_LOW[2], TRACK_HIGH[2]]) as field:
        for direction, z in plan:
            if len(paths) >= TILE_LIMIT:
                break
            prior = cKDTree(np.concatenate(previous))
            inner = cKDTree(np.concatenate(anchored))
            ranked, rejected = proposals(field, xyz, normals, valid, z, prior, inner, direction, axial=axial)
            print(f"{direction} Z={z}: {len(ranked)} novel cores, {rejected} duplicate cores", flush=True)
            trials, folder, vertices = try_grow(reader, cfg, ranked, direction, z,
                                               sum(len(row["trials"]) for row in searches), inner, axial=axial)
            if folder is not None:
                sources = list(load_charts([*paths, folder]))
                groups, _, _, _ = registration_graph(sources, 2.2, dense_retry=True)
                if any(len(group) == len(sources) for group in groups):
                    paths.append(folder)
                    anchored.append(vertices)
                    previous.append(vertices)
                else:
                    trials[-1]["registration_rejected"] = str(folder)
                    folder = None
            searches.append(dict(direction=direction, requested_z=z, duplicate_cores_rejected=rejected,
                                 eligible_cores=len(ranked), selected=folder.name if folder else None,
                                 trials=trials))
            atomic_json(OUT / "tile_report.json", dict(
                source=donor_report, recipe=RECIPE, bounding_halo=HALO,
                normal_spread_max_radians=ANGLE_LIMIT, interior_residual_max_voxels=RESIDUAL_LIMIT,
                hip_sheet_geometry_sha256=digest, searches=searches,
                accepted=[str(path) for path in paths]))
    weld_selection(paths)


def weld_selection(paths):
    """Enforce the flatness gate again at the Stage 5 input boundary."""
    cfg = configuration(OUT)
    if any(cfg.get(k) != v for k, v in RECIPE.items()) or cfg.get("reference_uv"):
        raise ValueError("Stage 5 requires the guarded, reference-free recipe")
    if not paths or len(paths) > TILE_LIMIT:
        raise ValueError("Expected one to sixteen flat tiles")
    for path in paths:
        folder = path / "surfaces/sheet_0001"
        certificate = read_json(folder / "geometry_certificate.json")
        geometry = certificate["metrics"]
        if (not certificate["certified"] or certificate["clearance_threshold"] != 4.5
                or not geometry["positive_local_jacobian"] or geometry["maximum_abs_uv_cosine"] > .35
                or not flatness(*arrays(folder))["passed"]):
            raise ValueError(f"Stage 5 input failed its certificate or flatness gate: {path}")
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
    parser.add_argument("--axial-probes", action="store_true")
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    mode = args.mode
    if mode == "geometry":
        run_geometry(axial=args.axial_probes)
        return
    if mode == "weld":
        weld_selection([Path(path) for path in read_json(OUT / "tile_report.json")["accepted"]])
        return
    folder, row = assembly()
    if mode == "audit":
        with closing(open_native_ct(configuration(OUT))) as reader:
            measurements = measure(folder, reader, write_sections=False)
        selection = read_json(OUT / "tile_report.json")
        accepted = selection["accepted"]
        atomic_json(OUT / "weld_audit.json", dict(
            valid_pixels=row["valid_pixels"], chart_width_mm=row["chart_width_mm"],
            chart_height_mm=row["chart_height_mm"], target_width_mm=14,
            target_supported_mesh_cm2=.75, meets_width_target=row["chart_width_mm"] >= 14,
            meets_supported_area_target=measurements["supported_mesh_cm2"] >= .75,
            accepted_donor_cores=sum(Path(path).name.startswith("donor_") for path in accepted),
            accepted_new_tiles=sum(Path(path).name.startswith("grown_") for path in accepted),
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
