"""Register overlapping certified CT charts and export continuous UV surfaces."""

import argparse
import ctypes as C
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from run_pipeline import (
    PYTHON, ROOT, atomic_json, check, configuration, ensure_environment, environment, library, module, ptr,
)

MAX_RMS = 1.5
VOXEL_MM = 0.002399
MAX_UV_COSINE = 0.35
MAX_CERTIFIED_SPACING = 1.85


class WeldedGeometryError(ValueError):
    pass


@dataclass
class Chart:
    xyz: np.ndarray
    valid: np.ndarray
    name: str

    @cached_property
    def world_bounds(self):
        low = np.full(3, np.inf)
        high = np.full(3, -np.inf)
        for row in range(0, len(self.valid), 128):
            section = slice(row, row + 128)
            points = self.xyz[section][self.valid[section]]
            low = np.minimum(low, points.min(axis=0, initial=np.inf))
            high = np.maximum(high, points.max(axis=0, initial=-np.inf))
        return low, high

    def flipped(self, row_sign, col_sign):
        return Chart(
            self.xyz[::row_sign, ::col_sign], self.valid[::row_sign, ::col_sign], self.name,
        )


def load_charts(paths):
    folders = set()
    for path in paths:
        if (path / "geometry_certificate.json").is_file():
            folders.add(path.resolve())
            continue
        for run in (path, *sorted((path / "patches").glob("*"))):
            surfaces = run / "surfaces"
            marker = run / "03_report.json"
            sheets = None
            if marker.is_file():
                try:
                    report = json.loads(marker.read_text())
                    sheets = {sheet["id"] for sheet in report["sheets"]
                              if sheet.get("certified") is True}
                except (ValueError, TypeError, KeyError, AttributeError):
                    # Per-sheet certificates are independently atomic.
                    pass
            folders.update(p.resolve() for p in surfaces.glob("sheet_*")
                           if sheets is None or p.name in sheets)
    for folder in sorted(folders):
        cert = folder / "geometry_certificate.json"
        if not cert.is_file():
            continue
        certificate = json.loads(cert.read_text())
        if certificate.get("certified") is True and certificate.get("ct_only") is True:
            valid = np.load(folder / "valid.npy", mmap_mode="r")
            xyz = np.load(folder / "xyz.npy", mmap_mode="r")
            if xyz.shape != (*valid.shape, 3) or valid.ndim != 2 or valid.dtype != bool:
                raise ValueError(f"Invalid certified chart array shape or mask: {folder}")
            if valid.any():
                yield Chart(xyz, valid, str(folder))


class StitchHIP:
    def __init__(self):
        self.lib = library("libhip_stitch.so")
        p, i, f = C.c_void_p, C.c_int, C.c_float
        self.lib.stitch_nearest.argtypes = [p, p, i, p, i, f, p]
        self.lib.stitch_overlap.argtypes = [p, p, i, f, p, p, p]
        self.lib.stitch_resample.argtypes = [p, p, i, i, p, i, i, p, i, i, p, p]
        self.lib.stitch_clean.argtypes = [p, p, p, p, i, i, f]
        self.benchmarks = {}
        self.joins = Counter(attempted=0, rejected_geometry=0, accepted=0)

    def nearest(self, points, samples):
        start = perf_counter()
        cells = np.floor(points.astype(np.float64) / MAX_RMS).astype(np.int64) + (1 << 20)
        keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
        order = np.argsort(keys, kind="stable")
        sorted_points, sorted_keys = points[order], keys[order]
        matches = np.empty(len(samples), np.int32)
        check(self.lib.stitch_nearest(
            ptr(sorted_points), ptr(sorted_keys), len(points), ptr(samples), len(samples),
            MAX_RMS, ptr(matches),
        ))
        hit = matches >= 0
        matches[hit] = order[matches[hit]]
        hip_seconds = perf_counter() - start
        benchmark = "nearest_large" if len(points) >= 1_000_000 else "nearest_small"
        if benchmark not in self.benchmarks and len(samples) >= 1024:
            start = perf_counter()
            distance, reference = cKDTree(points).query(samples, distance_upper_bound=MAX_RMS)
            cpu_seconds = perf_counter() - start
            np.testing.assert_array_equal(hit, np.isfinite(distance))
            np.testing.assert_allclose(
                np.linalg.norm(points[matches[hit]] - samples[hit], axis=1),
                distance[hit], atol=1e-6,
            )
            self.benchmarks[benchmark] = dict(
                cpu_seconds=cpu_seconds, hip_seconds=hip_seconds,
                speedup=cpu_seconds / hip_seconds, points=len(points), queries=len(samples),
            )
        return hit, matches

    def overlap(self, a, b):
        start = perf_counter()
        flags = np.empty(len(a), np.uint8)
        rms, count = C.c_double(), C.c_int32()
        check(self.lib.stitch_overlap(
            ptr(a), ptr(b), len(a), 3 * MAX_RMS, ptr(flags), C.byref(rms), C.byref(count),
        ))
        hip_seconds = perf_counter() - start
        outliers = flags.view(bool)
        if "overlap" not in self.benchmarks and len(a) >= 1024:
            start = perf_counter()
            delta = a - b
            squared = np.sum(delta * delta, axis=1)
            cpu_rms = np.sqrt(squared.mean(dtype=np.float64))
            cpu_flags = squared > (3 * MAX_RMS) ** 2
            cpu_seconds = perf_counter() - start
            np.testing.assert_allclose(rms.value, cpu_rms, atol=1e-6)
            np.testing.assert_array_equal(outliers, cpu_flags)
            self.benchmarks["overlap"] = dict(
                cpu_seconds=cpu_seconds, hip_seconds=hip_seconds,
                speedup=cpu_seconds / hip_seconds, vertices=len(a),
            )
        return rms.value, outliers, count.value

    def resample(self, patch, correction, shape, matrix, shift):
        xyz = np.empty((*shape, 3), np.float32)
        valid = np.empty(shape, bool)
        affine = np.ascontiguousarray(np.vstack((matrix, shift)), np.float64)
        source = np.ascontiguousarray(patch.xyz, np.float32)
        mask = np.ascontiguousarray(patch.valid)
        correction = np.ascontiguousarray(correction)
        check(self.lib.stitch_resample(
            ptr(source), ptr(mask), *mask.shape, ptr(correction), *correction.shape[:2],
            ptr(affine), *shape, ptr(xyz), ptr(valid),
        ))
        return xyz, valid


def overlap_slices(base_shape, patch_shape, offset):
    low = np.maximum(0, offset)
    high = np.maximum(low, np.minimum(base_shape, np.asarray(offset) + patch_shape))
    return (
        tuple(slice(int(a), int(b)) for a, b in zip(low, high)),
        tuple(slice(int(a - d), int(b - d)) for a, b, d in zip(low, high, offset)),
    )


def shared_quads(valid):
    return valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]


def overlap_metrics(base, patch, offset, hip):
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
    rms, _, outlier_count = hip.overlap(base.xyz[a][common], patch.xyz[b][common])
    if not rms < MAX_RMS or outlier_count:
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


def warp_registration(base, patch, base_uv, patch_uv, hip):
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

    xyz, valid = hip.resample(patch, correction, shape, matrix, (offset - center) @ matrix + shift)

    if not valid.any():
        return None
    first = np.array([np.flatnonzero(valid.any(axis=i))[0] for i in (1, 0)])
    warped = crop(Chart(xyz, valid, patch.name))
    offset += first
    a, b = overlap_slices(base.valid.shape, warped.valid.shape, offset)
    common = base.valid[a] & warped.valid[b]
    if not common.any():
        return None
    raw_rms, outliers, count = hip.overlap(base.xyz[a][common], warped.xyz[b][common])
    if not raw_rms < MAX_RMS or count > 0.03 * len(outliers):
        return None
    retained = warped.valid.copy()
    retained[b][common] = ~outliers
    warped = Chart(warped.xyz, retained, warped.name)
    metrics = overlap_metrics(base, warped, offset, hip)
    if metrics is None:
        return None
    metrics["registration"] = "smooth_uv_warp"
    metrics["inverse_uv_affine_linear"] = matrix.tolist()
    metrics["untrimmed_overlap_rms_voxels"] = raw_rms
    metrics["excluded_overlap_outliers"] = int(outliers.sum())
    return warped, offset, metrics


def registrations(base, patch, hip):
    """Vote for chart translations using native XYZ correspondences."""
    base_low, base_high = base.world_bounds
    patch_low, patch_high = patch.world_bounds
    if np.any(base_low > patch_high + MAX_RMS) or np.any(patch_low > base_high + MAX_RMS):
        return
    patch_rows, patch_cols = np.nonzero(patch.valid[::4, ::4])
    patch_uv = 4 * np.column_stack((patch_rows, patch_cols))
    samples = patch.xyz[tuple(patch_uv.T)]
    near_base = ((samples >= base_low - MAX_RMS) & (samples <= base_high + MAX_RMS)).all(axis=1)
    samples, patch_uv = samples[near_base], patch_uv[near_base]
    if not len(samples):
        return
    low, high = samples.min(axis=0) - 5, samples.max(axis=0) + 5
    nearby = base.valid.copy()
    for k in range(3):
        nearby &= (base.xyz[..., k] >= low[k]) & (base.xyz[..., k] <= high[k])
    base_rows, base_cols = np.nonzero(nearby)
    if not len(base_rows):
        return
    hit, indices = hip.nearest(base.xyz[nearby], samples)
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
            metrics = overlap_metrics(base, oriented, offsets[i], hip)
            if metrics:
                metrics["axis_signs_vu"] = signs.tolist()
                metrics["registration"] = "uv_translation"
                translation_found = True
                yield oriented, offsets[i], metrics
    if not translation_found and hit.sum() >= 128:
        warped = warp_registration(base, patch, base_uv, patch_uv[hit], hip)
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
        start, stop = max(0, row - 8), min(len(chart.valid) - 1, row + 128)
        region = slice(start, stop + 9)
        result = geometry.geometry_metrics(
            chart.xyz[region], chart.valid[region], mask_reference=True,
            quad_rows=(row - start, stop - start),
        )
        quads = result["valid_quads"]
        if ((result["valid_edges"] and not result["unit_spacing_pass"])
                or (quads and not result["positive_local_jacobian"])):
            return None
        if result["valid_edges"]:
            minimum = min(minimum, result["spacing_min"])
            maximum = max(maximum, result["spacing_max"])
        if quads:
            shear = max(shear, result["maximum_abs_uv_cosine"])
        valid_quads += quads
    if not valid_quads or ndi.label(chart.valid)[1] != 1:
        return None
    return dict(valid_quads=valid_quads, spacing_min=minimum, spacing_max=maximum,
                positive_local_jacobian=True, maximum_abs_uv_cosine=shear)


def metric_violations(chart, max_cosine):
    unit = module("02_grow_vertical").unit
    valid = chart.valid
    remove = np.zeros_like(valid)
    for row in range(0, len(valid) - 1, 128):
        start = max(0, row - 8)
        v = valid[start:row + 137]
        points = chart.xyz[start:row + 137]
        u, w = np.diff(points, axis=1), np.diff(points, axis=0)
        cells = shared_quads(v)
        cross = np.cross(u[:-1], w[:, :-1])
        reference = unit(ndi.gaussian_filter(np.where(cells[..., None], cross, 0), (2, 2, 0)))
        diagonal = points[1:, 1:] - points[:-1, :-1]
        bad_cells = cells & (
            (np.sum(np.cross(u[:-1], diagonal) * reference, axis=-1) <= 1e-6)
            | (np.sum(np.cross(diagonal, w[:, :-1]) * reference, axis=-1) <= 1e-6)
        )
        lu, lv = np.linalg.norm(u, axis=-1), np.linalg.norm(w, axis=-1)
        cosine = np.abs(np.sum(u[:-1] * w[:, :-1], axis=-1)
                        / np.maximum(lu[:-1] * lv[:, :-1], 1e-8))
        bad_cells |= cells & (cosine > max_cosine)
        bad_u = v[:, :-1] & v[:, 1:] & ((lu < 0.45) | (lu > MAX_CERTIFIED_SPACING))
        bad_v = v[:-1] & v[1:] & ((lv < 0.45) | (lv > MAX_CERTIFIED_SPACING))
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
    return remove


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
    # A few valid boundary vertices can lack an incident complete quad.
    # Borrow the nearest oriented normal there, without differentiating padding.
    missing = np.linalg.norm(normals, axis=-1) < 1e-8
    if np.any(chart.valid & missing):
        nearest = ndi.distance_transform_edt(
            missing, return_distances=False, return_indices=True,
        )
        normals[chart.valid & missing] = normals[tuple(nearest[:, chart.valid & missing])]
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    return normals


def relax_welded(chart, seam, cfg, relaxer, hip):
    geometry = module("03_expand_and_certify")
    normals = surface_normals(chart)
    proposed, _ = relaxer.relax_chart(chart.xyz, normals, chart.valid, cfg, welded=True)
    delta = proposed - chart.xyz
    valid = chart.valid
    # Keep the full update unless it introduces defects where the input was
    # sound. Existing defects still receive the full ARAP correction.
    limit = np.ones(valid.shape, np.float32)
    original_bad = metric_violations(chart, MAX_UV_COSINE)
    candidate = Chart(proposed.copy(order="C"), valid, chart.name)
    for _ in range(12):
        retry = metric_violations(candidate, MAX_UV_COSINE) & ~original_bad
        retry |= valid & ~geometry.G.in_bounds(candidate.xyz, cfg)
        if not retry.any():
            break
        retry = ndi.binary_dilation(retry) & valid
        limit[retry] *= 0.5
        candidate.xyz[retry] = chart.xyz[retry] + limit[retry, None] * delta[retry]

    # Try the locally shortened update first. A uniform reduction handles
    # defects that propagate as neighboring vertices move by different amounts.
    minimum = float(limit[valid].min())
    for fraction in (None, 0.125, 0.015625, 1 / 512, 1 / 4096):
        if fraction is not None:
            candidate = Chart(chart.xyz + fraction * delta, valid, chart.name)
        try:
            candidate, metrics = clean_weld(candidate, valid, seam, cfg, relaxer, hip)
        except WeldedGeometryError as error:
            failure = error
            continue
        metrics.update(arap_strides=[8, 4, 2, 1],
                       update_fraction=minimum if fraction is None else fraction,
                       local_backtracking=fraction is None)
        return candidate, metrics
    raise failure


def clean_weld(candidate, valid, seam, cfg, relaxer, hip):
    geometry = module("03_expand_and_certify")
    mask = np.ascontiguousarray(valid & geometry.G.in_bounds(candidate.xyz, cfg))
    fill = np.empty(mask.shape, np.uint8)
    seam = np.ascontiguousarray(seam)
    check(hip.lib.stitch_clean(ptr(candidate.xyz), ptr(mask), ptr(seam), ptr(fill),
                               *mask.shape, MAX_UV_COSINE))
    components, count = ndi.label(mask)
    if count > 1:
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        mask &= components == sizes.argmax()
    if mask.sum() < 0.98 * valid.sum():
        raise WeldedGeometryError("Post-ARAP cleanup retained less than 98% of the welded mask")

    # Recheck the four-connected rim after removing any source fragments.
    rim = ndi.generate_binary_structure(2, 1)
    rim[1, 1] = False
    rows, cols = np.nonzero(
        (fill > 0) & (ndi.convolve(mask.astype(np.uint8), rim, mode="constant") == 4)
    )
    # Verify the proposal against CT while keeping its geometry-tested XYZ.
    points = candidate.xyz[rows, cols]
    left, right = candidate.xyz[rows, cols - 1], candidate.xyz[rows, cols + 1]
    up, down = candidate.xyz[rows - 1, cols], candidate.xyz[rows + 1, cols]
    reference = geometry.G.unit(np.cross(right - left, down - up))
    snapped, measured, strength = relaxer.field.query(points, reference, 0.75)
    supported = ((strength > 0) & ((measured * reference).sum(axis=1) >= 0.9)
                 & (np.linalg.norm(snapped - points, axis=1) <= 0.75)
                 & geometry.G.in_bounds(points, cfg))
    candidate.valid = mask
    mask[rows[supported], cols[supported]] = True
    metrics = audit(candidate)
    if (metrics is None or metrics["maximum_abs_uv_cosine"] > MAX_UV_COSINE) and supported.any():
        mask[rows[supported], cols[supported]] = False
        supported[:] = False
        metrics = audit(candidate)
    if metrics is None:
        raise WeldedGeometryError("Post-ARAP geometry failed spacing, orientation or connectivity")
    if metrics["maximum_abs_uv_cosine"] > MAX_UV_COSINE:
        raise WeldedGeometryError(
            f"Post-ARAP maximum UV cosine {metrics['maximum_abs_uv_cosine']:.6f} exceeds {MAX_UV_COSINE}"
        )
    rows, cols = rows[supported], cols[supported]
    quads = sum(int(mask[rows + dy, cols + dx].sum())
                for dy in (-1, 1) for dx in (-1, 1))
    metrics.update(pruned_boundary_seam_vertices=int(valid.sum() - mask.sum()) + len(rows),
                   interior_fill=dict(holes=len(rows), quads=quads))
    return candidate, metrics


def physical_spans(chart):
    """Longest uninterrupted native arc along each UV axis, in millimeters."""
    spans = []
    for xyz, mask in ((chart.xyz, chart.valid), (chart.xyz.swapaxes(0, 1), chart.valid.T)):
        longest = 0.0
        for points, valid in zip(xyz, mask):
            boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
            edge = np.linalg.norm(np.diff(points.astype(np.float64), axis=0), axis=-1)
            prefix = np.r_[0, np.cumsum(np.where(valid[:-1] & valid[1:], edge, 0),
                                       dtype=np.float64)]
            longest = max(longest, np.max(prefix[boundaries[1::2] - 1] -
                                          prefix[boundaries[::2]], initial=0.0))
        spans.append(longest * VOXEL_MM)
    return spans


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


def stitch(charts, hip, cfg, relaxer, rejected):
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
                for patch, offset, metrics in registrations(base, candidate, hip)
            ]
            matches.sort(key=lambda m: (m[3]["overlap_rms_voxels"], -m[3]["connected_overlap_quads"]))
            for i, patch, offset, metrics in matches:
                hip.joins["attempted"] += 1
                joined = merge(base, patch, offset)
                shift = -np.minimum(0, offset)
                a = overlap_slices(joined.valid.shape, base.valid.shape, shift)[0]
                b = overlap_slices(joined.valid.shape, patch.valid.shape, shift + offset)[0]
                seam = np.zeros_like(joined.valid)
                overlap_a, overlap_b = overlap_slices(base.valid.shape, patch.valid.shape, offset)
                seam[a][overlap_a] = base.valid[overlap_a] & patch.valid[overlap_b]
                seam = ndi.binary_dilation(seam, iterations=2)
                print(f"Relaxing candidate weld of {len(placements) + 1} patches "
                      f"on {joined.valid.shape}", flush=True)
                try:
                    joined, geometry = relax_welded(joined, seam, cfg, relaxer, hip)
                    kept_base = Chart(base.xyz, base.valid & joined.valid[a], base.name)
                    kept_patch = Chart(patch.xyz, patch.valid & joined.valid[b], patch.name)
                    retained = overlap_metrics(kept_base, kept_patch, offset, hip)
                    if retained is None:
                        raise WeldedGeometryError("Post-ARAP cleanup lost the verified overlap")
                except WeldedGeometryError as error:
                    rejected.append(dict(patch=patch.name, base=base.name,
                                         uv_shape=list(joined.valid.shape), reason=str(error)))
                    print(f"Rejected weld: {error}", flush=True)
                    hip.joins["rejected_geometry"] += 1
                    continue
                hip.joins["accepted"] += 1
                metrics.update(retained)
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
    parser.add_argument("--require-full-sheet", action="store_true",
                        help="Export only assemblies spanning at least 15 mm and 1800 UV pixels on each axis")
    args = parser.parse_args()
    ensure_environment()
    out = args.output_dir.resolve()
    for path in args.patch_dir:
        if not ((path / "geometry_certificate.json").is_file()
                or (path / "surfaces").is_dir() or (path / "patches").is_dir()):
            parser.error(f"Expected a pipeline run or certified sheet directory: {path}")
    charts = list(load_charts([out, *args.patch_dir]))
    cfg = configuration(out)
    geometry = module("03_expand_and_certify")
    reader = geometry.G.S.NativeCT(offline=cfg["offline"])
    relaxer = geometry.Relaxer(reader, cfg["fit_iterations"])
    reports = []
    rejected = []
    hip = StitchHIP()
    for chart, joins, metrics in stitch(charts, hip, cfg, relaxer, rejected):
        h, w = chart.valid.shape
        width_mm, height_mm = physical_spans(chart)
        target = min(h, w) >= 1800 and min(width_mm, height_mm) >= 15
        if args.require_full_sheet and not target:
            print(f"Assembly {w} × {h} px spans {width_mm:.3f} × {height_mm:.3f} mm",
                  flush=True)
            rejected.append(dict(placements=joins, uv_shape=[h, w], width_mm=width_mm,
                                 height_mm=height_mm, geometry=metrics,
                                 shorter_axis_upper_bound_mm=(min(h, w) - 1)
                                 * MAX_CERTIFIED_SPACING * VOXEL_MM,
                                 reason="Assembly falls short of the size target"))
            continue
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
        report = dict(
            id=dest.name, placements=joins, geometry=metrics, valid_pixels=int(chart.valid.sum()),
            uv_width=w, uv_height=h, chart_width_mm=width_mm, chart_height_mm=height_mm,
            target_size_reached=target,
            ct_only=True, artifacts=str(dest),
            sampling_benchmark=json.loads((dest / "sampling_report.json").read_text()).get("benchmark"),
        )
        atomic_json(dest / "stitch_report.json", report)
        reports.append(report)
    sampling = None
    if not reports and charts:
        sample = max(charts, key=lambda chart: chart.valid.sum())
        try:
            normals = np.load(Path(sample.name) / "normals.npy", mmap_mode="r")
            _, sampling = module("04_infer_and_render").sample_assembly(
                None, reader, sample.xyz, normals, sample.valid, geometry.G,
            )
            sampling["input_chart"] = sample.name
        except FileNotFoundError as error:
            sampling = dict(unavailable=str(error))
    atomic_json(out / "05_report.json", dict(
        ct_only=True, input_patches=len(charts), assemblies=reports, rejected=rejected,
        registration_benchmarks=hip.benchmarks, join_counts=dict(hip.joins),
        input_chart_sampling_benchmark=sampling,
    ))
    if not reports:
        raise RuntimeError("No welded chart met the export requirements; inspect 05_report.json")


if __name__ == "__main__":
    main()
