"""Extend the 8f8a319 native weld on its lower-left UV flank."""
import argparse
from contextlib import closing
import hashlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, configuration, ensure_environment
from pipeline.ct import open_native_ct
from pipeline import fill_pherc0813_upper_row as upper


native = upper.native
BASE = upper.OUT
OUT = BASE.with_name("pherc0813_z8600_bottom_left")
ASSEMBLY = "stitched/assembly_0001"
SOURCE_COMMIT = "8f8a319"
FLANK_U_MAX = 650
FLANK_V_MIN = 1500
PHASES = ((0, 0), (160, 160), (160, 0), (0, 160), (240, 80))
OFFSETS = (-1, 0, 1, 2)


def flank(valid):
    mask = np.zeros_like(valid)
    mask[FLANK_V_MIN:, :FLANK_U_MAX] = valid[FLANK_V_MIN:, :FLANK_U_MAX]
    return mask


def flank_centers(xyz, valid, registered, chunk_depth):
    """Rank existing lattice windows by room to grow left of the weld."""
    rows = np.flatnonzero(flank(valid).any(axis=1))
    left = xyz[rows, valid[rows].argmax(axis=1), 1:]
    frontier = cKDTree(left)
    candidates = []
    for phase in PHASES:
        for center in upper.centers(registered, phase=phase, chunk_depth=chunk_depth):
            distance, index = frontier.query(center[1:])
            if distance > upper.STRIDE or center[1] >= left[index, 0]:
                continue
            candidates.append((distance, phase, center))
    return sorted(candidates, key=lambda item: -item[0])


def geometry():
    folder = BASE / ASSEMBLY
    xyz, normals, valid = native.arrays(folder)
    mask = flank(valid)
    registered, refs, uv = xyz[mask], normals[mask], np.argwhere(mask)[:, ::-1]
    cfg = configuration(BASE)
    atomic_json(OUT / "run_config.json", cfg)
    baseline = upper.read_json(BASE / "weld_input_selection.json")["weld_inputs"]
    previous = upper.read_json(BASE / "tile_report.json")
    with (native.ROOT / "build/libhip_sheet_geometry.so").open("rb") as library:
        digest = hashlib.file_digest(library, "sha256").hexdigest()
    if digest != previous["hip_sheet_geometry_sha256"]:
        raise ValueError("Native geometry library differs from 8f8a319")
    report_path = OUT / "tile_report.json"
    report = dict(source_commit=SOURCE_COMMIT, source_assembly=str(folder), recipe=native.RECIPE,
                  hip_sheet_geometry_sha256=digest, source_flank_u_max_exclusive=FLANK_U_MAX,
                  source_flank_v_min=FLANK_V_MIN, baseline=baseline, weld_inputs=baseline.copy(),
                  baseline_tile_report=str(BASE / "tile_report.json"), tiles=[])
    if report_path.exists():
        report = upper.read_json(report_path)
    trace_flank(cfg, OUT, folder, "bottom_left", report, registered, refs, uv,
                lambda depth: flank_centers(xyz, valid, registered, depth))


def trace_flank(cfg, out, source, direction, report, registered, refs, uv, centers):
    paths = [Path(path) for path in report["weld_inputs"]]
    with closing(open_native_ct(cfg)) as reader:
        for _, phase, center in centers(reader.chunks[0]):
            if any(np.linalg.norm(center - tile["center_xyz"]) < upper.MIN_CENTER_SEPARATION
                   for tile in report["tiles"]):
                continue
            core_low = center - upper.WIDTH // 2
            core_high = center + upper.WIDTH // 2
            low, high = core_low - upper.HALO, core_high + upper.HALO
            native.verify_bounds(reader, high)
            options = upper.anchored_seeds(reader, registered, refs, uv, center,
                                           core_low, core_high, guided=any(phase))
            tile = dict(center_xyz=center.tolist(), phase=list(phase), attempts=[])
            used = []
            for _, points, normals_out, anchor_uv, anchor_xyz in options:
                midpoint = points[len(points) // 2]
                if any(np.linalg.norm(midpoint - previous) < 48 for previous in used):
                    continue
                path = out / "trials" / f"tile_{len(report['tiles']):03d}_{len(used):02d}"
                used.append(midpoint)
                entry = native.fit_neighbor(
                    reader, cfg, paths, path, source, direction, low, high, points, normals_out,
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
            atomic_json(out / "tile_report.json", report)


def audit(folder, row):
    selection = upper.read_json(OUT / "tile_report.json")
    centers = np.asarray([tile["center_xyz"] for tile in selection["tiles"]])
    separation = float(cKDTree(centers).query(centers, k=2)[0][:, 1].min())
    if separation < upper.MIN_CENTER_SEPARATION:
        raise ValueError("Duplicate candidate tile centers")
    baseline_audit = upper.read_json(BASE / "weld_audit.json")
    cfg = configuration(OUT)
    xyz, _, valid = native.arrays(folder)
    with closing(open_native_ct(cfg)) as reader:
        measurement = native.measure(folder, reader, write_sections=False)
        upper.check_z(xyz, halo=upper.HALO)
        depth = reader.chunks[0]
        sampled_chunk = int(np.floor(xyz[..., 2].max() + upper.HALO)) // depth
        roi_high = max(cfg["z_bounds"][1], *(centers[:, 2] + upper.WIDTH // 2 + upper.HALO))
        roi_chunk = int(roi_high + upper.HALO - 1) // depth
        inherited_chunk = baseline_audit["max_permitted_backing_chunk_z"] // depth
        highest_chunk = max(sampled_chunk, roi_chunk, inherited_chunk)
        reader.check_chunk_z(highest_chunk)
        backing_max = (highest_chunk + 1) * depth - 1

    components = ndi.label(upper.shared_quads(valid))[1]
    base_xyz, _, base_valid = native.arrays(BASE / ASSEMBLY)
    current = np.argwhere(valid)
    points = xyz[valid]
    distances, _ = cKDTree(base_xyz[base_valid]).query(points, workers=4)
    # Check newly covered points against the source's left edge at nearby native Z.
    rows = np.flatnonzero(flank(base_valid).any(axis=1))
    left = base_xyz[rows, base_valid[rows].argmax(axis=1)]
    axial_distance, nearest = cKDTree(left[:, 2:3]).query(points[:, 2:3])
    gain = ((distances > native.MATCH_DISTANCE) & (axial_distance <= upper.HALO)
            & (points[:, 1] < left[nearest, 1]))
    gained_pixels = np.zeros_like(valid)
    gained_pixels[tuple(current[gain].T)] = True
    supported_gain = int(np.count_nonzero(gained_pixels & np.load(folder / "support.npy")))
    if components != 1 or not supported_gain:
        raise ValueError("Expected a single weld with newly supported bottom-left coverage")
    box = gain_crop(folder, valid, gained_pixels)
    atomic_json(OUT / "weld_audit.json", dict(
        **{key: row[key] for key in ("uv_fill_fraction", "chart_width_mm", "chart_height_mm")},
        welded_components=components, charts=len(row["placements"]), bottom_left_box=box,
        candidate_tile_centers=len(centers), min_candidate_center_distance_voxels=separation,
        bottom_left_new_valid_pixels=int(gain.sum()), bottom_left_new_support_pixels=supported_gain,
        max_permitted_backing_chunk_z=backing_max,
        native_z_stop_exclusive=upper.Z_STOP, **measurement))


def gain_crop(folder, valid, gained_pixels):
    """Place the rotated detail over the largest connected gain."""
    labels, _ = ndi.label(gained_pixels)
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    detail = np.argwhere(labels == largest)
    landmarks = []
    for percentile in (10, 50, 90):
        v = np.percentile(detail[:, 0], percentile)
        strip = detail[np.abs(detail[:, 0] - v) < 10]
        center = np.median(strip, axis=0)
        landmarks.append(strip[np.argmin(np.linalg.norm(strip - center, axis=1))][::-1])
    _, _, box = upper.fiber_crop(folder, valid, np.asarray(landmarks))
    box["welded_centers_uv"] = np.asarray(landmarks).tolist()
    return box


def studio(folder):
    prior = upper.read_json(BASE / "weld_audit.json")
    source_centers = np.asarray(prior["upper_row_box"]["welded_cluster_centers_uv"])
    _, _, reference = upper.registered_crop(folder, BASE / ASSEMBLY, source_centers)
    previous_polarity = -1 if min(prior["upper_row_box"]["baseline_normal_dot"]) > 0 else 1
    polarity = previous_polarity if min(reference["baseline_normal_dot"]) > 0 else -previous_polarity
    box = upper.read_json(OUT / "weld_audit.json")["bottom_left_box"]
    render_flank(folder, OUT, "bottom_left", box, polarity, "8f8a319")


def render_flank(folder, out, flank_name, box, polarity, source_commit, *, memory_report=None):
    import torch
    from pipeline.infer import infer_studio_softloss, load_studio_model

    if memory_report is not None:
        torch.cuda.reset_peak_memory_stats()
    size = tuple(box["crop_shape"][::-1])
    transform = box["crop_to_weld_uv"]
    torch.set_num_threads(2)
    _, model = load_studio_model(torch)
    valid = np.load(folder / "valid.npy") & np.load(folder / "inference_valid.npy")
    destination = out / "renders"
    destination.mkdir(exist_ok=True)
    results, stretches = [], {}
    for d in OFFSETS:
        suffix = f"_minus_n_d{d:+d}"
        offset = -polarity * d
        result = infer_studio_softloss(folder, model, torch, suffix=suffix,
                                       polarity=polarity, depth_offset=offset)
        result["baseline_depth_offset"] = d
        results.append(result)
        ct_name = f"ct_d{d:+d}.png" if d else "ct_d0.png"
        planes = ((ct_name, folder / "surface_volume" / f"{32 + offset:02d}.tif", False),
                  (f"ink_studio_softloss{suffix}.png", result["probability"], True))
        for name, path, invert in planes:
            image, stretches[name] = upper.aligned_image(tifffile.imread(path), valid, invert)
            image.save(destination / name)
            upper.cropped(image, size, transform, Image.Resampling.BICUBIC).save(
                destination / f"{flank_name}_{name}")
    report = dict(
        shape=list(valid.shape), native_pitch_voxels=1, valid_pixels=int(valid.sum()),
        sign_and_offset_reference=f"Same -n orientation and offsets as {source_commit}",
        display_percentiles=[1, 99], display_ranges=stretches, results=results)
    report[f"{flank_name}_box"] = box
    atomic_json(folder / f"studio_{flank_name}_report.json", report)
    if memory_report is not None:
        atomic_json(memory_report, dict(
            device=torch.cuda.get_device_name(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved()))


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
