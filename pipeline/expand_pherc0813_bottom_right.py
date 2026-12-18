"""Extend the f245b6a6 native weld on its lower-right UV flank."""
import argparse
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
from pipeline import expand_pherc0813_bottom_left as left


upper = left.upper
native = left.native
BASE = left.OUT
OUT = BASE.with_name("pherc0813_z8600_bottom_right")
SOURCE = BASE / left.ASSEMBLY
SOURCE_COMMIT = "f245b6a65c04a980392bfa604113e69b0e6991bc"
FLANK = "bottom_right"


def right_edge(xyz, valid):
    first_column = valid.shape[1] - left.FLANK_U_MAX
    rows = np.flatnonzero(valid[left.FLANK_V_MIN:, first_column:].any(axis=1)) + left.FLANK_V_MIN
    columns = valid.shape[1] - 1 - valid[rows, ::-1].argmax(axis=1)
    return xyz[rows, columns]


def flank_centers(edge, registered, chunk_depth):
    frontier = cKDTree(edge[:, 1:])
    candidates = []
    for phase in left.PHASES:
        for center in upper.centers(registered, phase=phase, chunk_depth=chunk_depth):
            distance, index = frontier.query(center[1:])
            if distance <= upper.STRIDE and center[1] > edge[index, 1]:
                candidates.append((distance, phase, center))
    return sorted(candidates, key=lambda item: -item[0])


def geometry():
    xyz, normals, valid = native.arrays(SOURCE)
    first_column = valid.shape[1] - left.FLANK_U_MAX
    mask = valid.copy()
    mask[:left.FLANK_V_MIN] = False
    mask[:, :first_column] = False
    registered, refs, uv = xyz[mask], normals[mask], np.argwhere(mask)[:, ::-1]
    cfg = configuration(BASE)
    atomic_json(OUT / "run_config.json", cfg)
    previous = upper.read_json(BASE / "tile_report.json")
    with (native.ROOT / "build/libhip_sheet_geometry.so").open("rb") as library:
        digest = hashlib.file_digest(library, "sha256").hexdigest()
    if digest != previous["hip_sheet_geometry_sha256"]:
        raise ValueError("Native geometry library differs from f245b6a6")
    baseline = previous["weld_inputs"]
    report_path = OUT / "tile_report.json"
    report = dict(source_commit=SOURCE_COMMIT, source_assembly=str(SOURCE), recipe=native.RECIPE,
                  hip_sheet_geometry_sha256=digest, source_flank_u_min=first_column,
                  source_flank_v_min=left.FLANK_V_MIN, baseline=baseline, weld_inputs=baseline.copy(),
                  baseline_tile_report=str(BASE / "tile_report.json"), tiles=[])
    if report_path.exists():
        report = upper.read_json(report_path)
    edge = right_edge(xyz, valid)
    left.trace_flank(cfg, OUT, SOURCE, FLANK, report, registered, refs, uv,
                     lambda depth: flank_centers(edge, registered, depth))


def audit(folder, row):
    selection = upper.read_json(OUT / "tile_report.json")
    centers = np.asarray([tile["center_xyz"] for tile in selection["tiles"]])
    separation = float(cKDTree(centers).query(centers, k=2)[0][:, 1].min())
    if separation < upper.MIN_CENTER_SEPARATION:
        raise ValueError("Duplicate candidate tile centers")
    baseline = upper.read_json(BASE / "weld_audit.json")
    cfg = configuration(OUT)
    xyz, _, valid = native.arrays(folder)
    with closing(open_native_ct(cfg)) as reader:
        measurement = native.measure(folder, reader, write_sections=False)
        upper.check_z(xyz, halo=upper.HALO)
        depth = reader.chunks[0]
        sampled_chunk = int(np.floor(xyz[..., 2].max() + upper.HALO)) // depth
        roi_high = max(cfg["z_bounds"][1], *(centers[:, 2] + upper.WIDTH // 2 + upper.HALO))
        roi_chunk = int(roi_high + native.SAMPLE_HALO - 1) // depth
        inherited_chunk = baseline["max_permitted_backing_chunk_z"] // depth
        highest_chunk = max(sampled_chunk, roi_chunk, inherited_chunk)
        reader.check_chunk_z(highest_chunk)
        backing_max = (highest_chunk + 1) * depth - 1

    components = ndi.label(upper.shared_quads(valid))[1]
    base_xyz, _, base_valid = native.arrays(SOURCE)
    current = np.argwhere(valid)
    points = xyz[valid]
    distances, _ = cKDTree(base_xyz[base_valid]).query(points, workers=4)
    edge = right_edge(base_xyz, base_valid)
    axial_distance, nearest = cKDTree(edge[:, 2:3]).query(points[:, 2:3])
    gain = ((distances > native.MATCH_DISTANCE) & (axial_distance <= upper.HALO)
            & (points[:, 1] > edge[nearest, 1]))
    gained_pixels = np.zeros_like(valid)
    gained_pixels[tuple(current[gain].T)] = True
    supported_gain = int(np.count_nonzero(gained_pixels & np.load(folder / "support.npy")))
    if components != 1 or not supported_gain:
        raise ValueError("Expected a single weld with newly supported bottom-right coverage")
    box = left.gain_crop(folder, valid, gained_pixels)
    atomic_json(OUT / "weld_audit.json", dict(
        **{key: row[key] for key in ("uv_fill_fraction", "chart_width_mm", "chart_height_mm")},
        welded_components=components, charts=len(row["placements"]), bottom_right_box=box,
        candidate_tile_centers=len(centers), min_candidate_center_distance_voxels=separation,
        bottom_right_new_valid_pixels=int(gain.sum()), bottom_right_new_support_pixels=supported_gain,
        net_added_support_pixels=measurement["support_pixels"] - baseline["support_pixels"],
        max_permitted_backing_chunk_z=backing_max,
        native_z_stop_exclusive=upper.Z_STOP, **measurement))


def studio(folder):
    prior = upper.read_json(BASE / "weld_audit.json")
    baseline_render = upper.read_json(SOURCE / "studio_bottom_left_report.json")
    source_centers = np.asarray(prior["bottom_left_box"]["welded_centers_uv"])
    _, _, reference = upper.registered_crop(folder, SOURCE, source_centers)
    previous_polarity = baseline_render["results"][0]["polarity"]
    polarity = previous_polarity if min(reference["baseline_normal_dot"]) > 0 else -previous_polarity
    box = upper.read_json(OUT / "weld_audit.json")["bottom_right_box"]
    left.render_flank(folder, OUT, FLANK, box, polarity, SOURCE_COMMIT[:8],
                      memory_report=OUT / "studio_memory.json")


def main():
    ensure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("geometry", "weld", "audit", "studio"))
    args = parser.parse_args()
    native.OUT = OUT
    if args.mode == "geometry":
        geometry()
    elif args.mode == "weld":
        selection = upper.read_json(OUT / "tile_report.json")
        native.weld_selection([Path(path) for path in selection["weld_inputs"]])
    elif args.mode == "audit":
        audit(*native.assembly())
    else:
        studio(native.assembly()[0])


if __name__ == "__main__":
    main()
