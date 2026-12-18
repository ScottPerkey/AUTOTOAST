"""Fill the upper PHerc. 0813 native weld from registered ridge anchors."""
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
from pipeline.hip import ResidentCT
from pipeline.seed import SeedField
from pipeline.stitch import shared_quads
from pipeline import expand_pherc0813_clean_right as native
from pipeline.reconstruct_pherc0813_z8600 import HALO, WIDTH, Z_STOP, check_z, read_json

BASE = native.OUT
OUT = BASE.with_name("pherc0813_z8600_upper_row_filled")
STRIDE = 320
MIN_CENTER_SEPARATION = 120
UPPER_ROWS = 1100
TARGET = 1.25
CLUSTER_UV = np.array([[215, 640], [540, 650], [815, 735]])


def centers(vertices, *, phase, chunk_depth):
    """Queue under-covered baseline windows and their immediate Y/Z neighbors."""
    projection = cKDTree(vertices[:, 1:])
    low = vertices[:, 1:].min(axis=0).astype(int)
    high = vertices[:, 1:].max(axis=0).astype(int)
    guided = any(phase)
    margin = 3 * STRIDE // 2 if guided else STRIDE // 2
    reach = WIDTH * .6 if guided else STRIDE
    minimum_registered = 3000 if guided else 4000
    grid = []
    for y in range(low[0] - margin + phase[0], high[0] + STRIDE, STRIDE):
        for z in range(low[1] - margin + phase[1], high[1] + STRIDE, STRIDE):
            distance, index = projection.query([y, z])
            if distance > reach:
                continue
            center = np.array([round(float(vertices[index, 0])), y, z])
            # Keep the ROI and backing chunks within the strict native cutoff.
            if z + WIDTH // 2 + 2 * HALO > (Z_STOP // chunk_depth) * chunk_depth:
                continue
            within = (np.abs(vertices[:, 1:] - center[1:]) < WIDTH // 2).all(axis=1)
            count = np.count_nonzero(within)
            if count >= minimum_registered:
                grid.append((distance > WIDTH / 4, count, center))
    return [center for _, _, center in sorted(grid, key=lambda item: item[:2])]


def anchored_seeds(reader, vertices, normals, uv, center, low, high, *, guided):
    inside = ((vertices >= low) & (vertices < high)).all(axis=1)
    indices = np.flatnonzero(inside)
    if not len(indices):
        return []
    distance = np.linalg.norm(vertices[indices] - center, axis=1)
    # Spread probes axially while taking the closest registered vertices in each slab.
    order = indices[np.argsort(distance)]
    probe_spacing, probe_limit = ([48, 24], 160) if guided else ([68, 32], 96)
    _, first = np.unique(np.floor(vertices[order, 1:] / probe_spacing), axis=0, return_index=True)
    indices = order[np.sort(first)[:probe_limit]]
    points, refs = vertices[indices], normals[indices]
    with SeedField(reader, [*low[:2], *high[:2]], [low[2], high[2]]) as field:
        snapped, measured, score = ResidentCT.query(field, points, refs, 1.5)
        hits = score > 0
        if not hits.any():
            return []
        anchors, directions = snapped[hits], measured[hits]
        indices = indices[hits]
        chains = field.trace_anchors(anchors, directions, low, high)
        if guided:
            chains += field.trace_anchors(anchors, directions, low, high,
                                          np.array([5900, 3330], np.float32))
    candidates = []
    for probe, chain in enumerate(chains):
        index = probe % len(indices)
        source, start = indices[index], anchors[index]
        points, refs, support = map(np.asarray, zip(*chain))
        anchor = np.argmin(np.linalg.norm(points - start, axis=1))
        # Keep the contiguous directly supported run containing the registered anchor.
        before = np.flatnonzero(~support[:anchor])
        after = np.flatnonzero(~support[anchor:])
        begin = before[-1] + 1 if len(before) else 0
        end = anchor + after[0] if len(after) else len(points)
        if end - begin < 20:
            continue
        cost = np.linalg.norm(start - center)
        candidates.append((end - begin - .20 * cost, points[begin:end], refs[begin:end],
                           uv[source], vertices[source]))
    return sorted(candidates, key=lambda item: item[0], reverse=True)


def geometry(phase, seed_v_stop):
    folder = BASE / "stitched/assembly_0001"
    xyz, normals, valid = native.arrays(folder)
    seed_mask = valid[:seed_v_stop]
    registered = xyz[:seed_v_stop][seed_mask]
    refs = normals[:seed_v_stop][seed_mask]
    uv = np.argwhere(seed_mask)[:, ::-1]
    cfg = configuration(BASE)
    atomic_json(OUT / "run_config.json", cfg)
    report_path = OUT / "tile_report.json"
    if report_path.exists():
        report = read_json(report_path)
    else:
        with (native.ROOT / "build/libhip_sheet_geometry.so").open("rb") as library:
            digest = hashlib.file_digest(library, "sha256").hexdigest()
        report = dict(source_commit="af8d7e2", source_assembly=str(folder),
                      source_upper_v_exclusive=UPPER_ROWS, recipe=native.RECIPE,
                      native_z_stop_exclusive=Z_STOP, tile_width_voxels=WIDTH,
                      tile_stride_voxels=STRIDE, planned_overlap_voxels=WIDTH - STRIDE,
                      halo_voxels=HALO, min_center_separation_voxels=MIN_CENTER_SEPARATION,
                      target_supported_mesh_cm2=TARGET, hip_sheet_geometry_sha256=digest,
                      baseline=read_json(BASE / "tile_report.json")["weld_inputs"], tiles=[])
    paths = [Path(path) for path in report["baseline"]]
    paths.extend(Path(tile["selected"]) for tile in report["tiles"] if tile.get("selected"))
    with closing(open_native_ct(cfg)) as reader:
        for center in centers(registered, phase=phase, chunk_depth=reader.chunks[0]):
            if any(np.linalg.norm(center - tile["center_xyz"]) < MIN_CENTER_SEPARATION
                   for tile in report["tiles"]):
                continue
            core_low, core_high = center - WIDTH // 2, center + WIDTH // 2
            low, high = core_low - HALO, core_high + HALO
            native.verify_bounds(reader, high)
            options = anchored_seeds(reader, registered, refs, uv, center, core_low, core_high,
                                     guided=any(phase))
            tile = dict(center_xyz=center.tolist(), phase=list(phase), seed_v_stop=seed_v_stop, attempts=[])
            used = []
            for _, points, refs_out, anchor_uv, anchor_xyz in options:
                midpoint = points[len(points) // 2]
                if any(np.linalg.norm(midpoint - previous) < 48 for previous in used):
                    continue
                path = OUT / "trials" / f"tile_{len(report['tiles']):03d}_{len(used):02d}"
                used.append(midpoint)
                entry = native.fit_neighbor(
                    reader, cfg, paths, path, folder, "upper_row", low, high, points, refs_out,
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


def cluster_geometry(folder):
    """Locate the three baseline clusters by XYZ rather than output UV offset."""
    source = BASE / "stitched/assembly_0001"
    return registered_crop(folder, source, CLUSTER_UV)


def registered_crop(folder, source, source_centers):
    """Register crop anchors and align the crop to the local CT fiber axes."""
    old_xyz, old_normals, old_valid = native.arrays(source)
    xyz, normals, valid = native.arrays(folder)
    old_uv = np.argwhere(old_valid)[:, ::-1]
    _, nearest = cKDTree(old_uv).query(source_centers)
    u, v = old_uv[nearest].T
    valid_vu = np.argwhere(valid)
    distance, nearest = cKDTree(xyz[valid]).query(old_xyz[v, u])
    centers = valid_vu[nearest][:, ::-1]
    new_u, new_v = centers.T
    signed_alignment = np.einsum("ij,ij->i", normals[new_v, new_u], old_normals[v, u])
    if np.max(distance) > 4 or np.min(np.abs(signed_alignment)) < .85:
        raise ValueError("Could not register the three baseline cluster centers")
    if not (np.all(signed_alignment > 0) or np.all(signed_alignment < 0)):
        raise ValueError("The cluster centers disagree on the baseline normal polarity")

    size, transform, details = fiber_crop(folder, valid, centers)
    return size, transform, dict(
        baseline_cluster_centers_uv=source_centers.tolist(), welded_cluster_centers_uv=centers.tolist(),
        center_match_distance_voxels=distance.tolist(), baseline_normal_dot=signed_alignment.tolist(),
        **details)


def fiber_crop(folder, valid, centers):
    ct = tifffile.imread(folder / "surface_volume/32.tif")
    x0, y0 = np.maximum(centers.min(axis=0) - 85, 0)
    x1, y1 = centers.max(axis=0) + 86
    region = np.s_[y0:y1, x0:x1]
    intact = ndi.binary_erosion(valid[region], iterations=6)
    filtered = ndi.gaussian_filter(ct[region].astype(np.float32), 1.8)
    du = filtered[1:-1, 2:] - filtered[1:-1, :-2]
    dv = filtered[2:, 1:-1] - filtered[:-2, 1:-1]
    direction = np.arctan2(dv, du)[intact[1:-1, 1:-1]]
    strength = np.hypot(du, dv)[intact[1:-1, 1:-1]]
    if not len(strength):
        raise ValueError("No valid CT interior for estimating the fiber axes")
    # The fourth angular moment treats both orthogonal fiber directions equally.
    angle = np.angle(np.sum(strength * np.exp(4j * direction))) / 4
    cosine, sine = np.cos(angle), np.sin(angle)
    basis = np.array([[cosine, -sine], [sine, cosine]])
    rotated = centers @ basis
    low = np.floor(rotated.min(axis=0) - [95, 115])
    high = np.ceil(rotated.max(axis=0) + [95, 115])
    width, height = (high - low).astype(int)
    origin = basis @ low
    transform = (cosine, -sine, origin[0], sine, cosine, origin[1])
    details = dict(
        counterclockwise_rotation_degrees=float(np.degrees(angle)),
        crop_shape=[height, width], crop_to_weld_uv=list(transform))
    return (width, height), transform, details


def cropped(image, size, transform, resample):
    return image.transform(size, Image.Transform.AFFINE, transform, resample=resample)


def aligned_image(values, valid, invert):
    low, high = np.percentile(values[valid], [1, 99])
    gray = np.rint(255 * np.clip((values.astype(np.float32) - low)
                                 / max(float(high - low), 1e-12), 0, 1)).astype(np.uint8)
    if invert:
        gray = 255 - gray
    image = Image.fromarray(np.stack((np.where(valid, gray, 0), valid.astype(np.uint8) * 255), axis=-1))
    return image, [float(low), float(high)]


def previous_ridge_fractions(previous):
    report = read_json(previous / "tile_report.json")
    paths = sorted(report["weld_inputs"])
    folder = previous / "stitched/assembly_0001"
    owners = np.load(folder / "source_owner.npy")
    valid = np.load(folder / "valid.npy") & (owners >= 0)
    ridge = np.load(folder / "direct_ridge_support.npy") & valid
    counts = np.bincount(owners[valid], minlength=len(paths))
    hits = np.bincount(owners[ridge], minlength=len(paths))
    # Shrink estimates from small ownership regions toward the overall rate.
    prior_count = 10000
    average = hits.sum() / counts.sum()
    fractions = (hits + prior_count * average) / (counts + prior_count)
    return dict(zip(paths, fractions)), float(average)


def compact_weld_inputs(selection, previous=None):
    """Retain broad registered coverage while reducing redundant source seams."""
    paths = selection["weld_inputs"]
    chosen = set(selection["baseline"])
    neighbors = {}
    for tile in selection["tiles"]:
        for entry in tile["attempts"]:
            path = entry["path"]
            if path != tile.get("selected"):
                continue
            for overlap in entry.get("overlaps", []):
                neighbor = overlap["neighbor"]
                neighbors.setdefault(path, set()).add(neighbor)
                neighbors.setdefault(neighbor, set()).add(path)
    # Coarse native YZ coverage is only used to rank input charts. Stage 5
    # independently registers, certifies, and samples the selected weld.
    cell_width = 8
    cells = {}
    for path in paths:
        xyz, _, valid = native.patch_arrays(Path(path))
        y, z = (xyz[valid, 1:].astype(int) // cell_width).T
        cells[path] = np.unique((z << 16) + y)
    quality, average = {}, 1.
    if previous:
        quality, average = previous_ridge_fractions(previous)
        baseline_report = read_json(BASE / "05_report.json")
        for overlap in baseline_report["local_surface_registration"]["overlaps"]:
            first, second = (str(Path(overlap[key]).parents[1]) for key in ("base", "patch"))
            neighbors.setdefault(first, set()).add(second)
            neighbors.setdefault(second, set()).add(first)
        chosen = {max(chosen, key=lambda path: len(cells[path]))}
    covered = np.unique(np.concatenate([cells[path] for path in chosen]))
    total = len(np.unique(np.concatenate(list(cells.values()))))
    while len(covered) < .985 * total:
        frontier = [path for path in paths if path not in chosen and neighbors.get(path, set()) & chosen]
        if not frontier:
            break
        gains = [np.setdiff1d(cells[path], covered, assume_unique=True) for path in frontier]
        best = max(range(len(frontier)), key=lambda i: (
            len(gains[i]) * quality.get(frontier[i], average)**2, len(cells[frontier[i]])))
        chosen.add(frontier[best])
        covered = np.union1d(covered, gains[best])
    return [path for path in paths if path in chosen], len(covered) / total


def audit(folder, row):
    selection = read_json(OUT / "tile_report.json")
    tile_centers = np.asarray([tile["center_xyz"] for tile in selection["tiles"]])
    nearest_separation = float(cKDTree(tile_centers).query(tile_centers, k=2)[0][:, 1].min())
    if nearest_separation < MIN_CENTER_SEPARATION:
        raise ValueError("Duplicate candidate tile centers")
    cfg = configuration(OUT)
    with closing(open_native_ct(cfg)) as reader:
        measurement = native.measure(folder, reader, write_sections=False)
        xyz, _, valid = native.arrays(folder)
        check_z(xyz, halo=HALO)
        sample_chunk = int(np.floor(xyz[..., 2].max() + HALO)) // reader.chunks[0]
        reader.check_chunk_z(sample_chunk)
        roi_high = max(cfg["z_bounds"][1], *(tile_centers[:, 2] + WIDTH // 2 + HALO))
        roi_chunk = int(roi_high + HALO - 1) // reader.chunks[0]
        reader.check_chunk_z(roi_chunk)
        backing_z_max = (max(sample_chunk, roi_chunk) + 1) * reader.chunks[0] - 1
    components = ndi.label(shared_quads(valid))[1]
    size, transform, box = cluster_geometry(folder)
    coverage = np.load(folder / "inference_valid.npy")
    for name, mask in (("valid", valid & coverage), ("direct_ridge_support", np.load(folder / "support.npy"))):
        patch = np.asarray(cropped(Image.fromarray(mask), size, transform, Image.Resampling.NEAREST))
        box[f"{name}_fill_fraction"] = float(patch.mean())
        if name == "valid":
            labels, count = ndi.label(patch)
            box["valid_components"] = count
            box["largest_valid_component_fraction"] = np.bincount(labels.ravel())[1:].max() / patch.size
            a, b, x0, c, d, y0 = transform
            weld_uv = np.asarray(box["welded_cluster_centers_uv"])
            crop_uv = (weld_uv - [x0, y0]) @ np.array([[a, b], [c, d]])
            u, v = np.floor(crop_uv + .5).astype(int).T
            center_labels = labels[v, u]
            box["cluster_centers_connected"] = bool(
                center_labels[0] and np.all(center_labels == center_labels[0]))
    atomic_json(OUT / "weld_audit.json", dict(
        **{key: row[key] for key in ("uv_fill_fraction", "chart_width_mm", "chart_height_mm")},
        welded_components=components, charts=len(row["placements"]), upper_row_box=box,
        candidate_tile_centers=len(tile_centers), min_candidate_center_distance_voxels=nearest_separation,
        max_permitted_backing_chunk_z=backing_z_max,
        target_supported_mesh_cm2=TARGET,
        target_met=components == 1 and measurement["supported_mesh_cm2"] >= TARGET,
        native_z_stop_exclusive=Z_STOP, **measurement))


def studio(folder):
    import torch
    from pipeline.infer import infer_studio_softloss, load_studio_model

    size, transform, box = cluster_geometry(folder)
    polarity = -1 if min(box["baseline_normal_dot"]) > 0 else 1
    torch.set_num_threads(2)
    _, model = load_studio_model(torch)
    valid = np.load(folder / "valid.npy") & np.load(folder / "inference_valid.npy")
    destination = OUT / "renders"
    destination.mkdir(exist_ok=True)
    ct = tifffile.imread(folder / "surface_volume/32.tif")
    planes = [("ct_d0.png", ct, False)]
    results = []
    for d in (-1, 0, 1, 2):
        result = infer_studio_softloss(folder, model, torch, suffix=f"_minus_n_d{d:+d}",
                                       polarity=polarity, depth_offset=-polarity * d)
        planes.append((f"ink_studio_softloss_minus_n_d{d:+d}.png",
                       tifffile.imread(result["probability"]), True))
        result["baseline_depth_offset"] = d
        results.append(result)
    stretches = {}
    for name, values, invert in planes:
        image, stretches[name] = aligned_image(values, valid, invert)
        image.save(destination / name)
        cropped(image, size, transform, Image.Resampling.BICUBIC).save(destination / f"upper_row_{name}")
    atomic_json(folder / "studio_upper_row_report.json", dict(
        shape=list(valid.shape), native_pitch_voxels=1, valid_pixels=int(valid.sum()),
        sign_and_offset_reference="af8d7e2 assembly_0001 stored normals",
        display_percentiles=[1, 99], display_ranges=stretches, upper_row_box=box, results=results))


def main():
    ensure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("geometry", "weld", "audit", "studio"))
    parser.add_argument("--phase", type=int, default=0, help="Offset the 320-voxel lattice in Y and Z")
    parser.add_argument("--phase-z", type=int, help="Override just the Z lattice offset")
    parser.add_argument("--seed-v-stop", type=int, default=UPPER_ROWS)
    parser.add_argument("--compact", action="store_true", help="Weld a compact set of registered charts")
    parser.add_argument("--rank-ridge-from", type=Path, help="Rank compact inputs using an audited full weld")
    args = parser.parse_args()
    native.OUT = OUT
    if args.mode == "geometry":
        phase_z = args.phase if args.phase_z is None else args.phase_z
        geometry((args.phase, phase_z), args.seed_v_stop)
    elif args.mode == "weld":
        selection = read_json(OUT / "tile_report.json")
        paths = selection["weld_inputs"]
        if args.compact or args.rank_ridge_from:
            paths, fraction = compact_weld_inputs(selection, args.rank_ridge_from)
            atomic_json(OUT / "weld_input_selection.json",
                        dict(weld_inputs=paths, coarse_native_yz_coverage_fraction=fraction,
                             prior_ridge_audit=str(args.rank_ridge_from) if args.rank_ridge_from else None))
        native.weld_selection([Path(path) for path in paths])
    elif args.mode == "audit":
        audit(*native.assembly())
    else:
        folder, _ = native.assembly()
        studio(folder)


if __name__ == "__main__":
    main()
