"""Audit source seams and render the native-resolution PHerc. 0813 weld."""
import argparse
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
from pipeline.geometry import triangles, unit
from pipeline.infer import infer_studio_softloss, load_studio_model
from pipeline.reconstruct_pherc0813_z8600 import OUT, check_z, read_json


def stats(values):
    result = dict(edges=int(values.size))
    if values.size:
        median, p95, p99 = np.percentile(values, [50, 95, 99])
        result.update(median=median, p95=p95, p99=p99, maximum=values.max(),
                      rms=np.sqrt(np.mean(values**2)))
    return result


def save_section(reader, path, start, end, normal):
    """Cut a native-pitch tangent/normal plane through a welded edge midpoint."""
    midpoint = 0.5 * (start + end)
    tangent = unit(end - start - ((end - start) @ normal) * normal)
    along, depth = np.meshgrid(np.arange(-56, 57), np.arange(-40, 41))
    samples = midpoint + along[..., None] * tangent + depth[..., None] * normal
    low = np.floor(samples.min(axis=(0, 1))).astype(int)
    high = np.floor(samples.max(axis=(0, 1))).astype(int) + 2
    check_z(high)
    ct = reader.read(low, high)
    section = ndi.map_coordinates(ct, (samples - low)[..., ::-1].reshape(-1, 3).T,
                                  order=1, prefilter=False).reshape(along.shape)
    Image.fromarray(section).save(path)
    return dict(path=path.name, center_xyz=midpoint.tolist(), horizontal_xyz=tangent.tolist(),
                vertical_xyz=normal.tolist(), shape=list(section.shape),
                read_bounds_xyz=[low.tolist(), high.tolist()])


def measure(folder, reader, *, write_sections=True):
    xyz, normals, valid, coverage, owner, ridge = (
        np.load(folder / f"{key}.npy", mmap_mode="r")
        for key in ("xyz", "normals", "valid", "inference_valid", "source_owner", "direct_ridge_support")
    )
    check_z(xyz)
    mask = valid & coverage
    support = mask & ridge
    pitch = 9.362 / 10000
    report = dict(native_z_range=[xyz[valid, 2].min(), xyz[valid, 2].max()],
                  welded_valid_pixels=int(valid.sum()), sampled_valid_pixels=int(mask.sum()),
                  support_pixels=int(support.sum()), supported_uv_cm2=support.sum() * pitch**2,
                  supported_mesh_cm2=mesh_area(xyz, support) * pitch**2,
                  sampled_mesh_cm2=mesh_area(xyz, mask) * pitch**2,
                  support_definition="Certified weld vertices with full CT stack and Stage 5 direct CT ridge hit",
                  residual_units="native voxels", seam_residuals={}, native_sections=[])
    boundary = np.zeros_like(valid)
    edges = []
    for axis, label in ((1, "horizontal_du_dot_n"), (0, "vertical_dv_dot_n")):
        a, b = (np.s_[:, :-1], np.s_[:, 1:]) if axis == 1 else (np.s_[:-1], np.s_[1:])
        anchored = valid[a] & valid[b] & (owner[a] >= 0) & (owner[b] >= 0)
        seam = anchored & (owner[a] != owner[b])
        boundary[a] |= seam
        boundary[b] |= seam
        edges.append((axis, label, a, b, anchored, seam))
    band = ndi.binary_dilation(boundary, iterations=8)
    for axis, label, a, b, anchored, seam in edges:
        normal = unit(normals[a] + normals[b])
        residual = np.abs(np.einsum("ijk,ijk->ij", xyz[b] - xyz[a], normal))
        interior = anchored & ~band[a] & ~band[b] & (owner[a] == owner[b])
        report["seam_residuals"][label] = dict(seam=stats(residual[seam]),
                                               tile_interior=stats(residual[interior]))
        if not write_sections or not seam.any():
            continue
        locations = np.argwhere(seam)
        first_owner = owner[a][seam]
        second_owner = owner[b][seam]
        pairs = np.sort(np.column_stack((first_owner, second_owner)), axis=1)
        for pair in np.unique(pairs, axis=0):
            candidates = np.flatnonzero((pairs == pair).all(axis=1))
            y, x = locations[candidates[len(candidates) // 2]]
            y2, x2 = (y, x + 1) if axis == 1 else (y + 1, x)
            path = folder / f"native_seam_{'u' if axis == 1 else 'v'}_{pair[0]}_{pair[1]}.png"
            section = save_section(reader, path, xyz[y, x], xyz[y2, x2], normal[y, x])
            section.update(owners=pair.tolist(), start_uv=[int(x), int(y)], end_uv=[int(x2), int(y2)])
            report["native_sections"].append(section)
    np.save(folder / "support.npy", support)
    atomic_json(folder / "seam_audit.json", report)
    return report


def mesh_area(xyz, mask):
    area = 0.0
    for row in range(0, len(mask) - 1, 128):
        faces = triangles(xyz[row:row + 129], mask[row:row + 129])
        area += 0.5 * np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0],
                                              faces[:, 2] - faces[:, 0]), axis=1).sum(dtype=np.float64)
    return area


def adjacent_overlap(stitch):
    """Measure the surviving coordinate spans of native chart correspondences."""
    tiles = {}
    for u in range(3):
        for v in range(3):
            name = f"u{u:02d}_v{v:02d}"
            folder = OUT / "patches" / name / "surfaces/sheet_0001"
            valid = np.load(folder / "valid.npy")
            xyz = np.load(folder / "xyz.npy")[valid]
            normals = np.load(folder / "normals.npy")[valid]
            tiles[u, v] = (name, np.argwhere(valid), xyz, normals, cKDTree(xyz))
    registered = {
        frozenset((Path(row["base"]).parents[1].name, Path(row["patch"]).parents[1].name)): row["matches"]
        for row in stitch["local_surface_registration"]["overlaps"]
    }
    records = []
    for (u, v), first in tiles.items():
        for axis, neighbor in ((1, (u + 1, v)), (0, (u, v + 1))):
            if neighbor not in tiles:
                continue
            second = tiles[neighbor]
            directions = []
            for source, target in ((first, second), (second, first)):
                name, uv, xyz, normals, _ = source
                distance, index = target[4].query(xyz, workers=4)
                alignment = np.abs(np.einsum("ij,ij->i", normals, target[3][index]))
                matched = (distance <= 2.2) & (alignment >= 0.9)
                coords = uv[matched, axis]
                directions.append(dict(tile=name, matched_vertices=int(matched.sum()),
                                       overlap_axis_uv_index_span=int(np.ptp(coords)) if len(coords) else 0,
                                       median_match_distance_voxels=float(np.median(distance[matched]))
                                       if len(coords) else None))
            names = [first[0], second[0]]
            records.append(dict(tiles=names, axis="u" if axis else "v",
                                registered_overlap_matches=registered.get(frozenset(names), 0),
                                directions=directions))
    return records


def render(folder, model, torch, *, jobs=((-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1))):
    valid = np.load(folder / "valid.npy") & np.load(folder / "inference_valid.npy")
    stack = tifffile.imread(folder / "surface_volume/32.tif")
    low, high = np.percentile(stack[valid], [1, 99])
    gray = np.rint(255 * np.clip((stack.astype(float) - low) / max(high - low, 1e-12), 0, 1)).astype(np.uint8)
    alpha = valid.astype(np.uint8) * 255
    Image.fromarray(np.stack((np.where(valid, gray, 0), alpha), axis=-1)).save(folder / "ct_d0.png")
    results = []
    for sign, d in jobs:
        label = "minus_n" if sign < 0 else "plus_n"
        result = infer_studio_softloss(folder, model, torch, suffix=f"_{label}_d{d:+d}",
                                       polarity=sign, depth_offset=d)
        image = np.asarray(Image.open(result["image"]))
        Image.fromarray(np.stack((np.where(valid, image, 0), alpha), axis=-1)).save(result["image"])
        results.append(result)
    atomic_json(folder / "studio_dual_polarity_report.json", dict(
        shape=list(valid.shape), valid_pixels=int(valid.sum()), native_pitch_voxels=1,
        depth_offset_convention="d is along the stored +n axis for both model input orders",
        invalid_pixels="alpha zero in PNGs and zero probability in TIFFs",
        ct_d0=dict(path="ct_d0.png", p1=low, p99=high), results=results))


def main():
    ensure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "studio"))
    args = parser.parse_args()
    stitch = read_json(OUT / "05_report.json")
    assemblies = [OUT / "stitched" / row["id"] for row in stitch["assemblies"]]
    if args.mode == "studio":
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Studio inference requires a ROCm GPU with bfloat16 support")
        torch.set_num_threads(2)
        _, model = load_studio_model(torch)
        for folder in assemblies:
            render(folder, model, torch)
        return

    reader = open_native_ct(configuration(OUT))
    try:
        reports = {folder.name: measure(folder, reader) for folder in assemblies}
    finally:
        reader.close()
    atomic_json(OUT / "weld_audit.json", dict(
        assemblies=reports,
        neighbor_overlap=adjacent_overlap(stitch),
        **{key: sum(report[key] for report in reports.values())
           for key in ("support_pixels", "supported_mesh_cm2", "supported_uv_cm2")}))


if __name__ == "__main__":
    main()
