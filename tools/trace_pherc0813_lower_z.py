"""Trace independent PHerc0813 charts from the committed lower-Z scout."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import NO_PATCH_GEOMETRY, atomic_json, configuration, ensure_environment
from pipeline.ct import open_native_ct
from pipeline.geometry import unit
from pipeline.hip import ResidentCT
from pipeline.pherc0813_scout import (
    ANGLES, CENTER, LOWER_Z, RADII, chart_components, lower_surfaces, polar_xy, read_sections,
)
from pipeline.profiles import ROOT
from pipeline.run_pipeline import run_stage
from pipeline.seed import SeedField
from pipeline import stitch
from pipeline.stitch import largest_surface
from tools.expand_pherc0813_lateral import MIN_RETENTION
from tools.store_pherc0813_lateral_trials import ARRAY_NAMES, ARCHIVE_SUFFIX, transform, zstd

BASE = ROOT / "outputs/pherc0813_lateral/band_10"
ASSEMBLIES = Path("stitched/assembly_0001")
PITCH_MM = 0.009362
SCOUT = ROOT / "renders/scout_60mm/native_survey/survey.json"
OUT = ROOT / "outputs/pherc0813_lower_z"
NAMES = ("L02.01", "LB1.01")


def load_json(path):
    return json.loads(path.read_text())


def candidates():
    rows = load_json(SCOUT)["candidates"]
    return {row["id"]: row for row in rows if row["id"] in NAMES}


def recover_guides(reader, out, rows):
    """Recover the exact scout components before using their ridges to seed traces."""
    z = LOWER_Z[(LOWER_Z >= 4788) & (LOWER_Z <= 7356)]
    angles = np.arange(24, 136)
    sections = read_sections(reader, z, polar_xy(ANGLES[angles], np.tile(RADII, (len(angles), 1))))
    names, layers, strengths, _ = lower_surfaces(sections)
    for name, row in rows.items():
        index = names.index(row["family"])
        radius, strength = np.full((len(z), 360), np.nan), np.zeros((len(z), 360))
        radius[:, angles], strength[:, angles] = layers[index], strengths[index]
        components = chart_components(radius, strength, z, PITCH_MM)
        chart, = [c for c in components if c["cells"] == row["cells"]
                  and c["z_range"] == row["z_range"] and c["angle_range"] == row["angle_range"]
                  and np.isclose(c["area_mm2"], row["area_mm2"])]
        np.savez_compressed(out / f"{row['family']}_scout.npz",
                            vertices=chart["vertices"], normals=chart["normals"], z=z, mask=chart["mask"])


def polar(points):
    xy = np.asarray(points)[..., :2] - CENTER
    return np.stack((np.asarray(points)[..., 2], np.degrees(np.arctan2(xy[..., 1], xy[..., 0])),
                     np.linalg.norm(xy, axis=-1)), axis=-1)


class Guide:
    def __init__(self, path):
        with np.load(path) as scout:
            self.xyz = scout["vertices"]
            self.normals = scout["normals"]
            self.z = scout["z"]
            component = scout["mask"]
        nodes = np.zeros((len(self.z), 360), bool)
        for j in (0, 1):
            for i in (0, 1):
                nodes[j:j + component.shape[0], i:i + component.shape[1]] |= component
        # Recovered vertices were written in the scout's 180°-seam order.
        radius_grid = np.zeros(nodes.shape)
        radius_grid[nodes] = polar(self.xyz)[:, 2]
        radius_grid = np.roll(radius_grid, 180, axis=1)
        nodes = np.roll(nodes, 180, axis=1)
        distance, nearest = ndi.distance_transform_edt(~nodes, sampling=(24, 43), return_indices=True)
        plane = self.z, np.arange(360)
        self.radius = RegularGridInterpolator(plane, radius_grid[tuple(nearest)], bounds_error=False,
                                               fill_value=np.nan)
        self.distance = RegularGridInterpolator(plane, distance, bounds_error=False, fill_value=np.inf)
        self.node_polar = polar(self.xyz)

    def agreement(self, points, distance=44, residual=5):
        z, angle, radius = polar(points).T
        coordinates = np.column_stack((z, angle))
        return ((self.distance(coordinates) <= distance)
                & (abs(self.radius(coordinates) - radius) <= residual))

    def centers(self, row, step, seed_only):
        seed = np.asarray(row["xyz_seed"])
        origin = polar(seed)
        yield seed, True
        if seed_only:
            return
        zlo, zhi = row["z_range"]
        alo, ahi = row["angle_range"]
        grid = np.array([(z, a) for z in range(zlo + 120, zhi + 80, step)
                         for a in np.arange(alo + 2, ahi + 2, np.degrees(step / origin[2]))])
        nodes = self.node_polar[:, :2]
        choices = []
        for site in grid:
            distance = np.linalg.norm((nodes - site) * [1, origin[2] * np.pi / 180], axis=1)
            i = distance.argmin()
            if distance[i] < step * 0.62:
                choices.append(self.xyz[i])
        chosen = [seed]
        for center in sorted(choices, key=lambda point: np.linalg.norm(point - seed)):
            if min(np.linalg.norm(center - old) for old in chosen) >= step * 0.58:
                chosen.append(center)
                yield center, False


def supported_runs(hit):
    bounds = np.flatnonzero(np.diff(np.r_[False, hit, False]))
    return zip(bounds[::2], bounds[1::2])


def trace_tile(reader, cfg, guide, center, exact, width):
    lo, hi = np.floor(center - width / 2).astype(int), np.ceil(center + width / 2).astype(int)
    local = dict(cfg, xy_bounds=[*lo[:2], *hi[:2]], z_bounds=[max(lo[2], cfg["z_bounds"][0]),
                                                           min(hi[2], cfg["z_bounds"][1])])
    distance = np.linalg.norm((guide.xyz - center) * [1, 1, 1.7], axis=1)
    choice = np.argsort(distance)[:12]
    starts = np.vstack((center, guide.xyz[choice]))
    normals = np.vstack((guide.normals[choice[0]], guide.normals[choice]))
    with SeedField(reader, local["xy_bounds"], local["z_bounds"]) as field:
        positions, directions, evidence = ResidentCT.query(field, starts, normals, 2.2)
        accepted = ((evidence > 0) & (np.linalg.norm(positions - starts, axis=1) <= 2.2)
                    & (np.abs((directions * normals).sum(axis=1)) >= 0.9))
        if exact and not accepted[0]:
            return local, None
        indices = np.flatnonzero(accepted)
        traces = field.trace_anchors(positions[indices], directions[indices], lo + 30, hi - 30)
    options = []
    for index, trace in zip(indices, traces):
        if exact and index:
            continue
        xyz, normal, hit = map(np.asarray, zip(*trace))
        start, stop = local["z_bounds"]
        hit &= guide.agreement(xyz) & (xyz[:, 2] >= start) & (xyz[:, 2] < stop)
        anchor = np.argmin(np.linalg.norm(xyz - positions[index], axis=1))
        for left, right in supported_runs(hit):
            if right - left >= 20 and left <= anchor < right:
                options.append((right - left, -index, xyz[left:right], normal[left:right]))
    if not options:
        return local, None
    _, index, xyz, normal = max(options, key=lambda option: option[:2])
    local["seed_z"] = round(float(np.median(xyz[:, 2])))
    return local, dict(id="sheet_0001", xyz=xyz.tolist(), normals=unit(normal).tolist(),
                       supported=[True] * len(xyz), seed_z=local["seed_z"],
                       seed_query_xyz=starts[-index].tolist(),
                       seed_ridge_xyz=positions[-index].tolist())


def constrain_tile(folder, guide, zlo, zhi):
    """Require the traced tile to stay with the recovered scout layer."""
    chart = folder / "surfaces/sheet_0001"
    xyz, valid = (np.load(chart / f"{name}.npy") for name in ("xyz", "valid"))
    original = int(valid.sum())
    points = xyz[valid]
    valid[valid] = guide.agreement(points) & (points[:, 2] >= zlo) & (points[:, 2] <= zhi)
    mask = largest_surface(valid)
    if mask.sum() < 3500:
        return None
    np.save(chart / "valid.npy", mask)
    return dict(stage3_pixels=original, guide_retained_pixels=int(mask.sum()))


def trace(args, cfg, row):
    root = args.output / row["id"]
    root.mkdir(parents=True, exist_ok=True)
    zlo, zhi = row["z_range"]
    cfg = dict(cfg, xy_bounds=[2200, 4900, 6800, 7250], z_bounds=[zlo - 20, zhi + 21],
               mesh_z_bounds=[zlo, zhi], min_mask_retention=MIN_RETENTION,
               min_sheet_size_mm=[0, 0])
    atomic_json(root / "run_config.json", cfg)
    guide = Guide(args.output / f"{row['family']}_scout.npz")
    reports = []
    with closing(open_native_ct(cfg)) as reader:
        for i, (center, exact) in enumerate(guide.centers(row, args.step, args.seed_only)):
            folder = root / "patches" / f"tile_{i:03d}"
            result_path = folder / "trace.json"
            if result_path.is_file() and (result := load_json(result_path)).get("accepted"):
                reports.append(result)
                continue
            local, seed = trace_tile(reader, cfg, guide, center, exact, args.width)
            result = dict(tile=folder.name, center_xyz=center.tolist(), exact_scout_seed=exact,
                          accepted=False)
            if seed is not None:
                result.update(seed_points=len(seed["xyz"]), seed_query_xyz=seed["seed_query_xyz"],
                              seed_ridge_xyz=seed["seed_ridge_xyz"])
                atomic_json(folder / "run_config.json", local)
                for name in ("seeds.json", "anchors_3d.json"):
                    atomic_json(folder / name, [seed])
                try:
                    run_stage(2, folder, timing_dir=root)
                    run_stage(3, folder, timing_dir=root)
                except subprocess.CalledProcessError as error:
                    if error.returncode != NO_PATCH_GEOMETRY:
                        raise
                else:
                    gate = constrain_tile(folder, guide, zlo, zhi)
                    if gate is not None:
                        result.update(gate, accepted=True)
            atomic_json(result_path, result)
            reports.append(result)
            print(row["id"], result, flush=True)
            if exact and not result["accepted"]:
                raise RuntimeError(f"{row['id']} has no certified tile at its scout seed")
    atomic_json(root / "trace.json", reports)


def replay_anchor(out, cfg):
    """Recover anchor ownership from the frozen graph and checksum-verified trials."""
    root = out / "anchor"
    atomic_json(root / "run_config.json", cfg)
    paths = [Path(path).resolve() for path in load_json(BASE / "tile_report.json")["weld_inputs"]]
    paths.sort(key=lambda path: (path / "surfaces/sheet_0001").resolve())
    prepared = []
    manifests = {}
    for index, source in enumerate(paths):
        chart = source / "surfaces/sheet_0001"
        if all((chart / name).is_file() for name in ARRAY_NAMES):
            prepared.append(source)
            continue
        if source.parent not in manifests:
            manifests[source.parent] = load_json(source.parent / "compact_arrays.json")
        target = out / "anchor_inputs" / f"{index:03d}"
        dest = target / "surfaces/sheet_0001"
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("run_config.json", "03_report.json"):
            shutil.copyfile(source / name, target / name)
        for name in ("valid.npy", "geometry_certificate.json"):
            shutil.copyfile(chart / name, dest / name)
        for name in ARRAY_NAMES:
            relative = str((chart / name).relative_to(source.parent))
            expected = manifests[source.parent][relative]
            archive = chart / (name + ARCHIVE_SUFFIX)
            data = transform(zstd(["-d"], archive.read_bytes()), encode=False)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Corrupt anchor trial array: {archive}")
            (dest / name).write_bytes(data)
        prepared.append(target)

    original = load_json(BASE / "05_report.json")["local_surface_registration"]
    index_by_name = {str((p / "surfaces/sheet_0001").resolve()): i for i, p in enumerate(paths)}
    groups = [[index_by_name[path] for path in item["patches"]] for item in original["components"]]
    edges = [(index_by_name[row["base"]], index_by_name[row["patch"]],
              {key: value for key, value in row.items() if key not in ("base", "patch")})
             for row in original["overlaps"]]
    discover = stitch.certified_chart_paths

    def charts_in_original_order(_paths):
        for path in prepared:
            yield from discover([path])

    def frozen_registration(charts, *_args, **_kwargs):
        return groups, edges, groups, np.asarray([chart.bounds for chart in charts])

    stitch.certified_chart_paths = charts_in_original_order
    stitch.registration_graph = frozen_registration
    sys.argv = ["stitch", "--output-dir", str(root), "--explicit-patches",
                "--skip-ink-inference", "--skip-obj"]
    stitch.main()


def main():
    ensure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scout", "trace", "weld", "replay-anchor"))
    parser.add_argument("--chart", choices=NAMES)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--seed-only", action="store_true")
    parser.add_argument("--step", type=int, default=360)
    parser.add_argument("--width", type=int, default=720)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = configuration(BASE)
    if not cfg["offline"]:
        raise ValueError("This run requires offline CT")
    rows = candidates()
    if args.mode == "scout":
        with closing(open_native_ct(cfg)) as reader:
            recover_guides(reader, args.output, rows)
    elif args.mode == "replay-anchor":
        replay_anchor(args.output, cfg)
    elif not args.chart:
        parser.error("--chart is required for trace and weld")
    elif args.mode == "trace":
        trace(args, cfg, rows[args.chart])
    else:
        root = args.output / args.chart
        accepted = [root / "patches" / x["tile"] for x in load_json(root / "trace.json") if x["accepted"]]
        run_stage(5, root, ("--explicit-patches", "--skip-ink-inference", "--skip-obj",
                            *(v for folder in accepted for v in ("--patch-dir", str(folder)))))


if __name__ == "__main__":
    main()
