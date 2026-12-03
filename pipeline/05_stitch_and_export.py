"""Register overlapping certified CT charts and export continuous UV surfaces."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from run_pipeline import PYTHON, ROOT, atomic_json, ensure_environment, environment, module

MAX_RMS = 1.5
VOXEL_MM = 0.002399


@dataclass
class Chart:
    xyz: np.ndarray
    valid: np.ndarray
    name: str

    def flipped(self, row_sign, col_sign):
        return Chart(
            self.xyz[::row_sign, ::col_sign], self.valid[::row_sign, ::col_sign], self.name,
        )


def load_charts(paths):
    folders = {
        folder.resolve()
        for path in paths
        for folder in ([path] if (path / "geometry_certificate.json").is_file()
                       else (path / "surfaces").glob("sheet_*"))
    }
    for folder in sorted(folders):
        certificate = json.loads((folder / "geometry_certificate.json").read_text())
        if certificate["certified"] and certificate["ct_only"]:
            yield Chart(
                np.load(folder / "xyz.npy", mmap_mode="r"),
                np.load(folder / "valid.npy"),
                str(folder),
            )


def overlap_slices(base_shape, patch_shape, offset):
    low = np.maximum(0, offset)
    high = np.maximum(low, np.minimum(base_shape, np.asarray(offset) + patch_shape))
    return (
        tuple(slice(int(a), int(b)) for a, b in zip(low, high)),
        tuple(slice(int(a - d), int(b - d)) for a, b, d in zip(low, high, offset)),
    )


def shared_quads(valid):
    return valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]


def overlap_metrics(base, patch, offset):
    a, b = overlap_slices(base.valid.shape, patch.valid.shape, offset)
    common = base.valid[a] & patch.valid[b]
    if min(common.shape) < 9 or common.sum() < 256:
        return None
    if common.sum() >= min(base.valid.sum(), patch.valid.sum()) - 256:
        return None  # A duplicate or contained patch cannot extend the assembly.
    quads = shared_quads(common)
    components, count = ndi.label(quads)
    if not count:
        return None
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    strip = np.argwhere(components == sizes.argmax())
    span = np.ptp(strip, axis=0) + 1
    if strip.shape[0] < 256 or min(span) < 8 or max(span) < 32:
        return None
    delta = base.xyz[a][common] - patch.xyz[b][common]
    rms = float(np.sqrt(np.mean(np.sum(delta * delta, axis=1), dtype=np.float64)))
    if not rms < MAX_RMS:
        return None
    # Reject touching folds and overlaps with isolated large mismatches.
    if np.max(np.linalg.norm(delta, axis=1)) > 3 * MAX_RMS:
        return None
    # A small translated copy of the same patch can satisfy the RMS limit.
    # Require interior area exclusive to each patch beyond the shared strip.
    for source, region in ((base, a), (patch, b)):
        exclusive = source.valid.copy()
        exclusive[region] &= ~common
        if ndi.binary_erosion(exclusive, iterations=3).sum() < 64:
            return None
    return dict(
        offset_vu=np.asarray(offset).tolist(), overlap_rms_voxels=rms,
        overlap_vertices=int(common.sum()), connected_overlap_quads=len(strip),
        overlap_span_vu=span.tolist(),
    )


def warp_registration(base, patch, base_uv, patch_uv):
    """Use a smooth inverse UV map for independently flattened overlaps."""
    # Average correspondences within small bins to suppress nearest-vertex
    # quantization and bound the size of the spline solve.
    bin_size = max(8, int(np.sqrt(np.prod(np.ptp(base_uv, axis=0) + 1) / 512)))
    _, groups = np.unique(base_uv // bin_size, axis=0, return_inverse=True)
    counts = np.bincount(groups)
    uv = [
        np.column_stack([np.bincount(groups, weights=axis) / counts for axis in points.T])
        for points in (base_uv, patch_uv)
    ]
    control, target = [points[counts >= 3] for points in uv]
    if len(control) < 16 or min(np.ptp(control, axis=0)) < 12:
        return None
    center = control.mean(axis=0)
    centered = control - center
    design = np.column_stack((centered, np.ones(len(control))))
    linear, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    matrix, shift = linear[:2], linear[2]
    scales = np.linalg.svd(matrix, compute_uv=False)
    if scales.min() < 0.6 or scales.max() > 1.65:
        return None
    residual = target - design @ linear
    keep = np.linalg.norm(residual, axis=1) <= max(
        6, 3 * np.median(np.linalg.norm(residual, axis=1)),
    )
    control, centered, residual = control[keep], centered[keep], residual[keep]
    if len(control) < 16:
        return None
    spline = RBFInterpolator(
        centered / bin_size, residual, smoothing=2, neighbors=min(24, len(centered)),
    )
    patch_corners = np.array([
        [y, x] for y in (0, patch.valid.shape[0] - 1) for x in (0, patch.valid.shape[1] - 1)
    ])
    corners = (patch_corners - shift) @ np.linalg.inv(matrix) + center
    margin = int(np.max(np.abs(residual)) / scales.min()) + 16
    if margin > 96:
        return None
    offset = np.floor(corners.min(axis=0)).astype(int) - margin
    stop = np.ceil(corners.max(axis=0)).astype(int) + margin + 1
    shape = tuple(stop - offset)
    if np.prod(shape, dtype=np.int64) > 2 * patch.valid.size + 1_000_000:
        return None

    # Evaluate the displacement on a coarse lattice. Extend it smoothly
    # toward the affine map beyond the measured strip.
    step = 4
    grid_axes = [np.arange(size // step + 2) * step + low for size, low in zip(shape, offset)]
    grid = np.stack(np.meshgrid(*grid_axes, indexing="ij"), axis=-1)
    flat = grid.reshape(-1, 2)
    distance, nearest = cKDTree(control).query(flat)
    active = distance < 64
    correction = np.zeros_like(flat, dtype=np.float64)
    # Outside densely covered UV, hold the nearest measured displacement and
    # taper it with distance to avoid unconstrained spline extrapolation.
    query = flat[active].astype(np.float64)
    neighbors = control[nearest[active]]
    factor = np.minimum(1, 12 / np.maximum(distance[active], 1))
    query = neighbors + (query - neighbors) * factor[:, None]
    taper = np.clip((64 - distance[active]) / 48, 0, 1)
    try:
        correction[active] = spline((query - center) / bin_size) * (
            taper * taper * (3 - 2 * taper)
        )[:, None]
    except np.linalg.LinAlgError:
        return None
    correction = ndi.gaussian_filter(correction.reshape(grid.shape), (1, 1, 0))

    xyz = np.zeros((*shape, 3), np.float32)
    valid = np.zeros(shape, bool)
    source_valid = patch.valid.astype(np.float32)
    for y in range(0, shape[0], 64):
        rows = np.arange(y, min(y + 64, shape[0]))
        yy, xx = np.meshgrid(rows, np.arange(shape[1]), indexing="ij")
        coordinates = np.stack((yy, xx))
        source = (coordinates.transpose(1, 2, 0) + offset - center) @ matrix + shift
        for d in range(2):
            source[..., d] += ndi.map_coordinates(
                correction[..., d], coordinates / step, order=1, prefilter=False,
            )
        source = source.transpose(2, 0, 1)
        valid[rows] = ndi.map_coordinates(
            source_valid, source, order=1, prefilter=False,
        ) >= 1 - 1e-6
        for d in range(3):
            xyz[rows, :, d] = ndi.map_coordinates(
                patch.xyz[..., d], source, order=1, prefilter=False,
            )

    if not valid.any():
        return None
    first = np.array([np.flatnonzero(valid.any(axis=i))[0] for i in (1, 0)])
    warped = crop(Chart(xyz, valid, patch.name))
    offset += first
    a, b = overlap_slices(base.valid.shape, warped.valid.shape, offset)
    common = base.valid[a] & warped.valid[b]
    if not common.any():
        return None
    delta = base.xyz[a][common] - warped.xyz[b][common]
    distance = np.linalg.norm(delta, axis=1)
    raw_rms = float(np.sqrt(np.mean(distance ** 2, dtype=np.float64)))
    outliers = distance > 3 * MAX_RMS
    if not raw_rms < MAX_RMS or outliers.mean() > 0.03:
        return None
    retained = warped.valid.copy()
    retained[b][common] = ~outliers
    warped = Chart(warped.xyz, retained, warped.name)
    metrics = overlap_metrics(base, warped, offset)
    if metrics is None:
        return None
    metrics["registration"] = "smooth_uv_warp"
    metrics["inverse_uv_affine_linear"] = matrix.tolist()
    metrics["untrimmed_overlap_rms_voxels"] = raw_rms
    metrics["excluded_overlap_outliers"] = int(outliers.sum())
    return warped, offset, metrics


def registrations(base, patch):
    """Vote for chart translations using native XYZ correspondences."""
    patch_rows, patch_cols = np.nonzero(patch.valid[::4, ::4])
    patch_uv = 4 * np.column_stack((patch_rows, patch_cols))
    samples = patch.xyz[tuple(patch_uv.T)]
    if not len(samples):
        return
    low, high = samples.min(axis=0) - 5, samples.max(axis=0) + 5
    nearby = base.valid.copy()
    for k in range(3):
        nearby &= (base.xyz[..., k] >= low[k]) & (base.xyz[..., k] <= high[k])
    base_rows, base_cols = np.nonzero(nearby)
    if not len(base_rows):
        return
    tree = cKDTree(base.xyz[nearby])
    distances, indices = tree.query(samples, distance_upper_bound=MAX_RMS)
    hit = np.isfinite(distances)
    if hit.sum() < 16:
        return
    base_uv = np.column_stack((base_rows[indices[hit]], base_cols[indices[hit]]))
    translation_found = False
    for row_sign, col_sign in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        oriented = patch.flipped(row_sign, col_sign)
        signs = np.array([row_sign, col_sign])
        origin = np.where(signs < 0, np.asarray(patch.valid.shape) - 1, 0)
        votes = base_uv - (patch_uv[hit] * signs + origin)
        offsets, counts = np.unique(votes, axis=0, return_counts=True)
        for i in np.argsort(-counts, kind="stable")[:8]:
            if counts[i] < 8:
                break
            metrics = overlap_metrics(base, oriented, offsets[i])
            if metrics:
                metrics["axis_signs_vu"] = signs.tolist()
                metrics["registration"] = "uv_translation"
                translation_found = True
                yield oriented, offsets[i], metrics
    if not translation_found and hit.sum() >= 128:
        warped = warp_registration(base, patch, base_uv, patch_uv[hit])
        if warped:
            yield warped


def merge(base, patch, offset):
    low = np.minimum(0, offset)
    high = np.maximum(base.valid.shape, offset + patch.valid.shape)
    shape = tuple(high - low)
    if np.prod(shape, dtype=np.int64) > 80_000_000:
        raise RuntimeError(f"Assembled UV chart exceeds 80 million pixels: {shape}")
    xyz = np.zeros((*shape, 3), np.float32)
    valid = np.zeros(shape, bool)
    a = overlap_slices(shape, base.valid.shape, -low)[0]
    b = overlap_slices(shape, patch.valid.shape, offset - low)[0]
    xyz[a] = base.xyz
    valid[a] = base.valid
    # Feather only where both charts cover the same UV pixels.
    weight = np.zeros(shape, np.float32)
    for source, region in ((base, a), (patch, b)):
        distance = ndi.distance_transform_edt(np.pad(source.valid, 1))[1:-1, 1:-1]
        if source is base:
            weight[region] = np.minimum(distance, 32)
        else:
            ratio = np.minimum(distance, 32)
            ratio /= np.maximum(ratio + weight[region], 1)
            common = valid[region] & patch.valid
            points = xyz[region]
            points[common] += (patch.xyz[common] - points[common]) * ratio[common, None]
            only_patch = patch.valid & ~valid[region]
            points[only_patch] = patch.xyz[only_patch]
            valid[region] |= patch.valid
    return Chart(xyz, valid, base.name)


def audit(chart):
    """Audit in axial slabs with halo rows for the orientation reference."""
    geometry = module("03_expand_and_certify")
    valid_quads = 0
    shear = 0.0
    minimum, maximum = float("inf"), 0.0
    # Every slab includes the preceding/following eight rows, so all internal
    # seam cells participate and the Gaussian reference has full support.
    for row in range(0, len(chart.valid) - 1, 128):
        region = slice(max(0, row - 8), row + 137)
        valid = chart.valid[region]
        if not shared_quads(valid).any():
            continue
        result = geometry.geometry_metrics(chart.xyz[region], valid, mask_reference=True)
        if not result["unit_spacing_pass"] or not result["positive_local_jacobian"]:
            return None
        minimum = min(minimum, result["spacing_min"])
        maximum = max(maximum, result["spacing_max"])
        shear = max(shear, result["maximum_abs_uv_cosine"])
        valid_quads += int(shared_quads(chart.valid[row:row + 129]).sum())
    if not valid_quads or ndi.label(chart.valid)[1] != 1:
        return None
    return dict(valid_quads=valid_quads, spacing_min=minimum, spacing_max=maximum,
                positive_local_jacobian=True, maximum_abs_uv_cosine=shear)


def prune_warped_seam(chart):
    """Remove resampled vertices involved in folds or out-of-range edges."""
    valid = chart.valid.copy()
    remove = np.zeros_like(valid)
    for row in range(0, len(valid) - 1, 128):
        start = max(0, row - 8)
        v = valid[start:row + 137]
        points = chart.xyz[start:row + 137]
        u, w = np.diff(points, axis=1), np.diff(points, axis=0)
        cells = shared_quads(v)
        cross = np.cross(u[:-1], w[:, :-1])
        reference = ndi.gaussian_filter(np.where(cells[..., None], cross, 0), (2, 2, 0))
        diagonal = points[1:, 1:] - points[:-1, :-1]
        bad_cells = cells & (
            (np.sum(np.cross(u[:-1], diagonal) * reference, axis=-1) <= 0)
            | (np.sum(np.cross(diagonal, w[:, :-1]) * reference, axis=-1) <= 0)
        )
        lu, lv = np.linalg.norm(u, axis=-1), np.linalg.norm(w, axis=-1)
        bad_u = v[:, :-1] & v[:, 1:] & ((lu < 0.45) | (lu > 1.85))
        bad_v = v[:-1] & v[1:] & ((lv < 0.45) | (lv > 1.85))
        core = slice(row - start, min(row + 128, len(valid) - 1) - start)
        count = len(bad_cells[core])
        local = remove[row:row + count + 1]
        local[:-1, :-1] |= bad_cells[core] | bad_u[core] | bad_v[core, :-1]
        local[:-1, 1:] |= bad_cells[core] | bad_u[core] | bad_v[core, 1:]
        local[1:, :-1] |= bad_cells[core] | bad_v[core, :-1]
        local[1:, 1:] |= bad_cells[core] | bad_v[core, 1:]
        last = bad_u[row - start + count]
        local[-1, :-1] |= last
        local[-1, 1:] |= last
    valid &= ~remove
    components, count = ndi.label(valid)
    if not count:
        return None
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    largest = sizes.argmax()
    if sizes[largest] < 0.98 * chart.valid.sum():
        return None
    return Chart(chart.xyz, components == largest, chart.name)


def crop(chart):
    rows = np.flatnonzero(chart.valid.any(axis=1))
    cols = np.flatnonzero(chart.valid.any(axis=0))
    region = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return Chart(chart.xyz[region], chart.valid[region], chart.name)


def surface_normals(chart):
    """Accumulate oriented quad area normals at incident vertices."""
    normals = np.zeros_like(chart.xyz)
    for y in range(len(chart.valid) - 1):
        x = np.flatnonzero(shared_quads(chart.valid[y:y + 2])[0])
        a, b = chart.xyz[y, x], chart.xyz[y, x + 1]
        c, d = chart.xyz[y + 1, x + 1], chart.xyz[y + 1, x]
        first = np.cross(b - a, c - a)
        second = np.cross(c - a, d - a)
        normals[y, x] += first + second
        normals[y, x + 1] += first
        normals[y + 1, x + 1] += first + second
        normals[y + 1, x] += second
    for row in normals:
        row /= np.maximum(np.linalg.norm(row, axis=-1, keepdims=True), 1e-8)
    return normals


def export_obj(path, chart, normals):
    h, w = chart.valid.shape
    indices = np.zeros(chart.valid.shape, np.int32)
    indices[chart.valid] = np.arange(1, chart.valid.sum() + 1, dtype=np.int32)
    with path.open("w") as obj:
        obj.write("# PHerc1667 native XYZ, UV aligned with surface_volume TIFFs\n")
        for y in range(h):
            x = np.flatnonzero(chart.valid[y])
            np.savetxt(obj, chart.xyz[y, x], fmt="v %.6f %.6f %.6f")
            np.savetxt(obj, np.column_stack(((x + 0.5) / w, np.full(len(x), 1 - (y + 0.5) / h))),
                       fmt="vt %.9f %.9f")
            np.savetxt(obj, normals[y, x], fmt="vn %.6f %.6f %.6f")
        for y in range(h - 1):
            x = np.flatnonzero(shared_quads(chart.valid[y:y + 2])[0])
            a, b, c, d = indices[y, x], indices[y, x + 1], indices[y + 1, x + 1], indices[y + 1, x]
            triangles = np.stack((a, b, c, a, c, d), axis=1).reshape(-1, 3)
            np.savetxt(obj, np.repeat(triangles, 3, axis=1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")


def stitch(charts):
    """Greedily extend each component using the largest verified overlaps."""
    pending = sorted(charts, key=lambda c: -int(c.valid.sum()))
    while pending:
        base = pending.pop(0)
        origin = np.zeros(2, dtype=int)
        placements = [dict(patch=base.name, offset_vu=[0, 0], axis_signs_vu=[1, 1])]
        while pending:
            matches = [
                (i, patch, offset, metrics)
                for i, candidate in enumerate(pending)
                for patch, offset, metrics in registrations(base, candidate)
            ]
            matches.sort(key=lambda m: (m[3]["overlap_rms_voxels"], -m[3]["connected_overlap_quads"]))
            for i, patch, offset, metrics in matches:
                joined = merge(base, patch, offset)
                geometry = audit(joined)
                if not geometry and metrics["registration"] == "smooth_uv_warp":
                    cleaned = prune_warped_seam(joined)
                    if cleaned is not None:
                        geometry = audit(cleaned)
                        if geometry:
                            shift = -np.minimum(0, offset)
                            a = overlap_slices(cleaned.valid.shape, base.valid.shape, shift)[0]
                            b = overlap_slices(cleaned.valid.shape, patch.valid.shape, shift + offset)[0]
                            kept_base = Chart(base.xyz, base.valid & cleaned.valid[a], base.name)
                            kept_patch = Chart(patch.xyz, patch.valid & cleaned.valid[b], patch.name)
                            retained = overlap_metrics(kept_base, kept_patch, offset)
                            if retained is None:
                                continue
                            metrics.update(retained)
                            metrics["pruned_seam_vertices"] = int(joined.valid.sum() - cleaned.valid.sum())
                            joined = cleaned
                if geometry:
                    metrics["offset_vu"] = (origin + offset).tolist()
                    placements.append(dict(patch=patch.name, **metrics))
                    origin += np.minimum(0, offset)
                    base = joined
                    pending.pop(i)
                    break
            else:
                break
        if len(placements) > 1:
            cropped = crop(base)
            first_valid = np.array([np.flatnonzero(base.valid.any(axis=i))[0] for i in (1, 0)])
            for placement in placements:
                placement["offset_vu"] = (placement["offset_vu"] - origin - first_valid).tolist()
            yield cropped, placements, geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--patch-dir", type=Path, action="append", default=[],
                        help="Additional pipeline run or certified sheet directory (repeatable)")
    args = parser.parse_args()
    ensure_environment()
    out = args.output_dir.resolve()
    for path in args.patch_dir:
        if not (path / "geometry_certificate.json").exists() and not (path / "surfaces").is_dir():
            parser.error(f"Expected a pipeline run or certified sheet directory: {path}")
    charts = list(load_charts([out, *args.patch_dir]))
    (out / "05_report.json").unlink(missing_ok=True)
    reports = []
    for chart, joins, metrics in stitch(charts):
        dest = out / "stitched" / f"assembly_{len(reports) + 1:04d}"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "stitch_report.json").unlink(missing_ok=True)
        normals = surface_normals(chart)
        np.save(dest / "xyz.npy", chart.xyz)
        np.save(dest / "normals.npy", normals)
        np.save(dest / "valid.npy", chart.valid)
        export_obj(dest / "surface.obj", chart, normals)
        subprocess.run(
            [PYTHON, str(ROOT / "pipeline/04_infer_and_render.py"), "--output-dir", str(out),
             "--assembly", str(dest)],
            check=True, env=environment(),
        )
        h, w = chart.valid.shape
        report = dict(
            id=dest.name, placements=joins, geometry=metrics, valid_pixels=int(chart.valid.sum()),
            chart_width_mm=(w - 1) * VOXEL_MM, chart_height_mm=(h - 1) * VOXEL_MM,
            target_size_reached=15 <= (w - 1) * VOXEL_MM <= 20 and (h - 1) * VOXEL_MM >= 10,
            ct_only=True, artifacts=str(dest),
        )
        atomic_json(dest / "stitch_report.json", report)
        reports.append(report)
    atomic_json(out / "05_report.json", dict(ct_only=True, input_patches=len(charts), assemblies=reports))
    if not reports:
        raise RuntimeError("No certified patch pair formed a continuous chart with overlap RMS < 1.5 voxels")


if __name__ == "__main__":
    main()
