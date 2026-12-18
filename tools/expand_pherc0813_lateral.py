"""Advance PHerc0813 from its registered UV rims in audited lateral bands."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, configuration, ensure_environment
from pipeline.ct import open_native_ct
from pipeline.geometry import unit
from pipeline import expand_pherc0813_bottom_right as right


left, upper, native = right.left, right.upper, right.native
BASE = right.OUT
ASSEMBLY = left.ASSEMBLY
Z_BOUNDS = (7331.60400390625, 10399.998046875)
MIN_GAIN = 5000
MAX_SEAM = 0.35
MAX_EDGE = 1.85
MIN_RETENTION = 0.70


def frontier(xyz, mask, side, step):
    """Project candidate windows along the local horizontal tangent at each rim."""
    if side == "-u":
        xyz, mask = xyz[:, ::-1], mask[:, ::-1]
    rows = np.flatnonzero(mask.sum(axis=1) >= 64)
    cols = mask.shape[1] - 1 - mask[rows, ::-1].argmax(axis=1)
    inner = np.maximum(cols - 64, 0)
    has_inner = mask[rows, inner]
    edge = xyz[rows, cols][has_inner]
    tangent = unit(edge[:, :2] - xyz[rows, inner][has_inner, :2])
    # Use native Z rather than UV rows to avoid pushing slanted rims axially.
    for shift, phase in ((0, (0, 0)), (160, (160, 160)), (80, (160, 0))):
        for z in range(7480 + shift, 10241, upper.STRIDE):
            distance = abs(edge[:, 2] - z)
            nearby = np.flatnonzero(distance < 45)
            if not len(nearby):
                continue
            axially_nearest = nearby[np.argsort(distance[nearby])[:24]]
            point = np.median(edge[axially_nearest], axis=0)
            heading = unit(np.median(tangent[axially_nearest], axis=0))
            xy = np.rint(point[:2] + step * heading).astype(int)
            yield phase, np.r_[xy, round(float(point[2]))]


def geometry(args):
    source = args.source / ASSEMBLY
    xyz, normals, valid = native.arrays(source)
    cfg = configuration(BASE)
    cfg["mesh_z_bounds"] = Z_BOUNDS
    atomic_json(args.output / "run_config.json", cfg)
    previous = upper.read_json(args.source / "tile_report.json")
    with (native.ROOT / "build/libhip_sheet_geometry.so").open("rb") as library:
        digest = hashlib.file_digest(library, "sha256").hexdigest()
    if digest != previous["hip_sheet_geometry_sha256"]:
        raise ValueError("Native geometry library differs from 1499492c")
    baseline = previous["weld_inputs"]
    report = dict(source_commit=args.source_commit, source_assembly=str(source),
                  direction=args.direction, lateral_step_voxels=args.step,
                  native_z_bounds=Z_BOUNDS, hip_sheet_geometry_sha256=digest,
                  baseline=baseline, weld_inputs=baseline.copy(), tiles=[])
    report_path = args.output / "tile_report.json"
    atomic_json(report_path, report)
    paths = [Path(path) for path in baseline]
    sides = ("-u", "+u") if args.direction == "both" else (args.direction,)
    candidates = sorted(((phase, center, side) for side in sides
                         for phase, center in frontier(xyz, valid, side, args.step)),
                        key=lambda item: (item[0], item[1][2], item[2]))
    indices = np.argwhere(valid)
    registered, refs = xyz[valid], normals[valid]
    tree = cKDTree(registered)
    with closing(open_native_ct(cfg)) as reader:
        for phase, center, side in candidates:
            if len(paths) - len(baseline) >= args.charts:
                break
            if any(np.linalg.norm(center - tile["center_xyz"]) < upper.MIN_CENTER_SEPARATION
                   for tile in report["tiles"]):
                continue
            core_low, core_high = center - upper.WIDTH // 2, center + upper.WIDTH // 2
            low, high = core_low - upper.HALO, core_high + upper.HALO
            backing_stop = (upper.Z_STOP // reader.chunks[0]) * reader.chunks[0]
            high[2] = min(high[2], backing_stop - native.SAMPLE_HALO)
            core_high[2] = min(core_high[2], high[2] - upper.HALO)
            native.verify_bounds(reader, high)
            nearby = tree.query_ball_point(center, upper.WIDTH // 2, p=np.inf, return_sorted=True)
            if len(nearby) < 3000:
                continue
            options = upper.anchored_seeds(reader, registered[nearby], refs[nearby],
                                           indices[nearby, ::-1], center, core_low, core_high,
                                           guided=any(phase))
            tile = dict(center_xyz=center.tolist(), phase=list(phase), direction=side, attempts=[])
            used = []
            for _, points, refs_out, anchor_uv, anchor_xyz in options:
                within = (points[:, 2] >= Z_BOUNDS[0]) & (points[:, 2] <= Z_BOUNDS[1])
                cuts = np.flatnonzero(np.diff(np.r_[False, within, False]))
                start, stop = max(zip(cuts[::2], cuts[1::2]), key=lambda pair: pair[1] - pair[0],
                                  default=(0, 0))
                if stop - start < 20:
                    continue
                points, refs_out = points[start:stop], refs_out[start:stop]
                midpoint = points[len(points) // 2]
                if any(np.linalg.norm(midpoint - old) < 48 for old in used):
                    continue
                path = args.output / "trials" / f"tile_{len(report['tiles']):03d}_{len(used):02d}"
                used.append(midpoint)
                entry = native.fit_neighbor(
                    reader, cfg, paths, path, source, side, low, high, points, refs_out,
                    float(np.median(np.linalg.norm(points - anchor_xyz, axis=1))),
                    anchor_uv=anchor_uv.tolist(), registered_anchor_xyz=anchor_xyz.tolist())
                tile["attempts"].append(entry)
                if entry.get("overlaps"):
                    tile["selected"] = str(path)
                    paths.append(path)
                    break
                if len(used) >= 3:
                    break
            report["tiles"].append(tile)
            report["weld_inputs"] = [str(path) for path in paths]
            atomic_json(report_path, report)


def audit(args):
    folder, row = native.assembly()
    xyz, _, valid = native.arrays(folder)
    with closing(open_native_ct(configuration(args.output))) as reader:
        result = native.measure(folder, reader, write_sections=False)
    previous = upper.read_json(args.source / "weld_audit.json")
    selection = upper.read_json(args.output / "tile_report.json")
    count = len(row["placements"])
    retained = row["geometry"]["mask_retention"]
    components = ndi.label(upper.shared_quads(valid))[1]
    max_edge = max(float(np.linalg.norm((xyz[b] - xyz[a])[valid[a] & valid[b]], axis=1).max())
                   for a, b in ((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])))
    gain = result["support_pixels"] - previous["support_pixels"]
    reasons = []
    if retained < MIN_RETENTION:
        reasons.append(f"Cleanup retention {retained:.6%} is below 70%")
    if max_edge > MAX_EDGE:
        reasons.append(f"Maximum adjacent UV spacing {max_edge:.9f} exceeds 1.85 voxels")
    for axis, values in result["seam_residuals"].items():
        p95 = values["seam"]["p95"]
        if p95 > MAX_SEAM:
            reasons.append(f"{axis} seam p95 {p95:.9f} exceeds 0.35 voxels")
    if gain < MIN_GAIN:
        reasons.append(f"Net support gain {gain:,} is below 5,000 pixels")
    z_low, z_high = result["native_z_range"]
    if z_low < Z_BOUNDS[0] or z_high > Z_BOUNDS[1]:
        reasons.append(f"Native mesh Z range [{z_low}, {z_high}] exceeds the certified bounds")
    if components != 1 or count != len(selection["weld_inputs"]):
        reasons.append("Expected one connected weld containing every selected chart")
    result.update({key: row[key] for key in ("uv_fill_fraction", "chart_width_mm", "chart_height_mm")})
    result.update(welded_components=components, charts=count,
                  added_charts=count - len(selection["baseline"]), direction=selection["direction"],
                  added_charts_by_direction=Counter(tile["direction"] for tile in selection["tiles"]
                                                    if "selected" in tile),
                  max_adjacent_uv_spacing_voxels=max_edge, mask_retention=retained,
                  net_added_support_pixels=gain, rejection_reasons=reasons)
    atomic_json(args.output / "weld_audit.json", result)
    if reasons:
        raise SystemExit("\n".join(reasons))


def render(args):
    folder = args.output / ASSEMBLY
    base = BASE / ASSEMBLY
    prior = upper.read_json(BASE / "weld_audit.json")
    landmarks = np.asarray(prior["bottom_right_box"]["welded_centers_uv"])
    _, _, registration = upper.registered_crop(folder, base, landmarks)
    base_result = upper.read_json(base / "studio_bottom_right_report.json")["results"][0]
    polarity = base_result["polarity"] * (1 if min(registration["baseline_normal_dot"]) > 0 else -1)
    if args.output.resolve() == BASE.resolve():
        box = prior["bottom_right_box"]
    else:
        xyz, _, valid = native.arrays(folder)
        previous_xyz, _, previous_valid = native.arrays(args.source / ASSEMBLY)
        distance, _ = cKDTree(previous_xyz[previous_valid]).query(xyz[valid], workers=4)
        added = np.zeros_like(valid)
        added[valid] = distance > native.MATCH_DISTANCE
        box = left.gain_crop(folder, valid, added)
    left.render_flank(folder, args.output, "lateral_peak", box, polarity, "1499492c",
                      memory_report=args.output / "studio_memory.json")


def main():
    ensure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("geometry", "weld", "audit", "render"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=BASE)
    parser.add_argument("--source-commit", default="1499492c6aba0beda84712ebd51dcc629dcfe869")
    parser.add_argument("--direction", choices=("both", "-u", "+u"), default="both")
    parser.add_argument("--step", type=int, default=240)
    parser.add_argument("--charts", type=int, default=22)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.source = args.source.resolve()
    native.OUT = args.output
    if args.mode == "weld":
        paths = upper.read_json(args.output / "tile_report.json")["weld_inputs"]
        native.weld_selection([Path(path) for path in paths])
    else:
        {"geometry": geometry, "audit": audit, "render": render}[args.mode](args)


if __name__ == "__main__":
    main()
