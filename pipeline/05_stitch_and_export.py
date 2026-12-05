"""Assemble certified CT charts using local surface overlap and two-voxel UVs."""

import argparse
import ctypes as C
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from run_pipeline import (
    ASSEMBLY_UV_PITCH as UV_PITCH, NATIVE_VOXEL_UM, PYTHON, ROOT, atomic_json, check,
    configuration, ensure_environment, environment, library, module, ptr,
)

MIN_OVERLAP_MATCHES = 2500
MAX_SURFACE_DISTANCE = 2.5
MIN_NORMAL_ALIGNMENT = 0.90
SEARCH_RADIUS = 2 * MAX_SURFACE_DISTANCE
MIN_SPACING, MAX_SPACING = 0.45 * UV_PITCH, 1.85 * UV_PITCH
MATCH_CELL = SEARCH_RADIUS + 2 * 1.85
VOXEL_MM = NATIVE_VOXEL_UM / 1000
MAX_GAP = 12.0
MIN_GAP_MATCHES = 6
MAX_UV_COSINE = 0.35
MIN_RETENTION = 0.80
FULL_SHEET_SPAN_MM = 15.0
MERGE_RADIUS = 1.5
FIT_GRID_STEP = 8
FIT_NEIGHBORS = 512
SUPPORT_RADIUS = 1.5
RIDGE_SEARCH = 6.0
RIM = ndi.generate_binary_structure(2, 1)
RIM[1, 1] = False


class WeldedGeometryError(ValueError):
    def __init__(self, message, *, cleanup=None):
        super().__init__(message)
        self.cleanup = cleanup


@dataclass
class Chart:
    xyz: np.ndarray
    valid: np.ndarray
    name: str

    @cached_property
    def z_bounds(self):
        config = Path(self.name).parent.parent / "run_config.json"
        return json.loads(config.read_text()).get("z_bounds") if config.is_file() else None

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

    @cached_property
    def samples(self):
        y, x = np.nonzero(shared_quads(self.valid)[::4, ::4])
        y, x = y * 4, x * 4
        xyz = self.xyz[y, x]
        uv = np.column_stack((x, y))
        u = self.xyz[y, x + 1] - xyz
        v = self.xyz[y + 1, x] - xyz
        normal = np.cross(u, v)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        return xyz, uv, self.tangent_normals(uv, normal)

    def tangent_normals(self, uv, fallback):
        """Estimate the local tangent across a short, entirely valid stencil."""
        x, y = np.rint(uv).astype(np.intp).T.copy()
        h, w = self.valid.shape
        normals = fallback.copy()
        for step in (4, 1):
            inside = (x >= step) & (x < w - step) & (y >= step) & (y < h - step)
            ids = np.flatnonzero(inside)
            ix, iy = x[ids], y[ids]
            stencil = np.ones(len(ids), bool)
            for k in range(-step, step + 1):
                stencil &= self.valid[iy + k, ix] & self.valid[iy, ix + k]
            ids, ix, iy = ids[stencil], ix[stencil], iy[stencil]
            u = self.xyz[iy, ix + step] - self.xyz[iy, ix - step]
            v = self.xyz[iy + step, ix] - self.xyz[iy - step, ix]
            normal = np.cross(u, v)
            length = np.linalg.norm(normal, axis=1)
            usable = length > 1e-8
            normals[ids[usable]] = normal[usable] / length[usable, None]
            x[ids[usable]] = -1
        return normals

def load_charts(paths):
    folders = set()
    for path in paths:
        if (path / "geometry_certificate.json").is_file():
            folders.add(path.resolve())
            continue
        windows = sorted((path / "patches").glob("*"))
        windows.extend(marker.parent for marker in sorted(path.glob("*/03_report.json")))
        for run in (path, *windows):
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
        self.lib.stitch_match_surface.argtypes = [p, i, i, p, p, i, p, i, f, f, p]
        self.lib.stitch_clean.argtypes = [p, p, p, p, i, i, f, f, f]

    def match_surface(self, chart, queries, lo, hi):
        xyz = np.ascontiguousarray(chart.xyz, np.float32)
        anchors = xyz[:-1, :-1]
        eligible = shared_quads(chart.valid)
        for axis in range(3):
            eligible &= ((anchors[..., axis] >= lo[axis] - MATCH_CELL)
                         & (anchors[..., axis] <= hi[axis] + MATCH_CELL))
        y, x = np.nonzero(eligible)
        if not len(y):
            return np.full((len(queries), 7), np.inf, np.float32)
        cells = np.floor(anchors[y, x] / MATCH_CELL).astype(np.int64) + (1 << 20)
        keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        ids = (y * xyz.shape[1] + x).astype(np.int32)[order]
        result = np.empty((len(queries), 7), np.float32)
        check(self.lib.stitch_match_surface(
            ptr(xyz), chart.valid.size, xyz.shape[1], ptr(keys), ptr(ids), len(keys),
            ptr(queries), len(queries), SEARCH_RADIUS, MATCH_CELL, ptr(result),
        ))
        return result

def shared_quads(valid):
    return valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]


def overlap_for_pair(a, b, hip):
    lo = np.maximum(a.world_bounds[0], b.world_bounds[0]) - SEARCH_RADIUS
    hi = np.minimum(a.world_bounds[1], b.world_bounds[1]) + SEARCH_RADIUS
    if np.any(lo > hi):
        return None

    distances, alignments = [], []
    # Both directions use the closest point on the actual triangles. A bound
    # on the tangent component excludes tangential extrapolation past a rim.
    for query, target in ((a, b), (b, a)):
        xyz, _, normal = query.samples
        nearby = ((xyz >= lo) & (xyz <= hi)).all(axis=-1)
        if not nearby.any():
            continue
        result = hip.match_surface(target, np.ascontiguousarray(xyz[nearby]), lo, hi)
        hit = np.isfinite(result[:, 0]) & (result[:, 1] <= 0.75)
        pairs = result[hit]
        distances.append(pairs[:, 0])
        target_normal = target.tangent_normals(pairs[:, 2:4], pairs[:, 4:7])
        alignments.append(np.clip(np.sum(normal[nearby][hit] * target_normal, axis=1), -1, 1))

    if sum(map(len, distances)) < MIN_OVERLAP_MATCHES:
        return None
    distances = np.concatenate(distances)
    dots = np.concatenate(alignments)
    aligned = dots >= MIN_NORMAL_ALIGNMENT
    opposed = dots <= -MIN_NORMAL_ALIGNMENT
    polarity = 1 if aligned.sum() >= opposed.sum() else -1
    matches = aligned if polarity == 1 else opposed
    count = int(matches.sum())
    if count < MIN_OVERLAP_MATCHES:
        return None
    distance = float(np.median(distances[matches]))
    if distance > MAX_SURFACE_DISTANCE:
        return None
    signed_alignment = float(dots[matches].mean())
    return dict(matches=count, median_distance_voxels=distance,
                mean_normal_alignment=abs(signed_alignment),
                mean_signed_normal_alignment=signed_alignment, normal_polarity=polarity,
                cross_z=a.z_bounds is not None and b.z_bounds is not None
                and a.z_bounds != b.z_bounds)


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
            spacing_bounds=(MIN_SPACING, MAX_SPACING),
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


def metric_violations(chart, max_cosine, *, orientation_only=False):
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
        core = slice(row - start, min(row + 128, len(valid) - 1) - start)
        if orientation_only:
            remove[row:row + len(cells[core]), :-1] = bad_cells[core]
            continue
        lu, lv = np.linalg.norm(u, axis=-1), np.linalg.norm(w, axis=-1)
        cosine = np.abs(np.sum(u[:-1] * w[:, :-1], axis=-1)
                        / np.maximum(lu[:-1] * lv[:, :-1], 1e-8))
        bad_cells |= cells & (cosine > max_cosine)
        bad_u = v[:, :-1] & v[:, 1:] & ((lu < MIN_SPACING) | (lu > MAX_SPACING))
        bad_v = v[:-1] & v[1:] & ((lv < MIN_SPACING) | (lv > MAX_SPACING))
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


def crop_region(valid):
    rows = np.flatnonzero(valid.any(axis=1))
    cols = np.flatnonzero(valid.any(axis=0))
    return np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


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


def snap_composite(chart, normals, cfg, relaxer):
    """Search the cached CT profile along each composite vertex's unit normal."""
    geometry = module("03_expand_and_certify")
    field = relaxer.field
    volume_shape = field.reader.shape[::-1]
    usable = (chart.valid & geometry.G.in_bounds(chart.xyz, cfg)
              & (np.linalg.norm(normals, axis=-1) > 0.99))
    rows, cols = np.nonzero(usable)
    keys, inverse = np.unique(np.floor(chart.xyz[rows, cols] / field.core).astype(int),
                              axis=0, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    splits = np.searchsorted(inverse[order], np.arange(len(keys) + 1))
    offsets = np.arange(-RIDGE_SEARCH - 0.5, RIDGE_SEARCH + 1, 0.5, dtype=np.float32)
    chunk_bits = np.array([1, 2, 4])
    original = chart.xyz.copy()
    original_bad = metric_violations(chart, MAX_UV_COSINE)
    accepted = np.zeros_like(chart.valid)
    for start in range(0, len(keys), field.tiles_per_batch):
        tiles, availability = relaxer.cached_tiles(keys[start:start + field.tiles_per_batch])
        for i, (tile, available) in enumerate(zip(tiles, availability), start):
            ids = order[splits[i]:splits[i + 1]]
            y, x = rows[ids], cols[ids]
            point, normal = chart.xyz[y, x], normals[y, x]
            origin = keys[i] * field.core - field.halo
            local = (point - origin).astype(np.float32)
            centers = local[None] + offsets[:, None, None] * normal
            contrast = np.zeros(centers.shape[:2], np.float32)
            supported = np.ones(centers.shape[:2], bool)
            for delta, weight in ((0, 0.5), (-0.65, 0.25), (0.65, 0.25), (-4, -0.5), (4, -0.5)):
                sample = centers + delta * normal
                lower = np.floor(sample).astype(np.int32)
                supported &= ((lower >= 0) & (lower + 1 < tile.shape[::-1])).all(axis=-1)
                world = lower + origin
                supported &= ((world >= 0) & (world + 1 < volume_shape)).all(axis=-1)
                if available != 255:
                    first = np.maximum(origin, 0) // 128
                    # Each trilinear footprint spans at most two chunks per axis.
                    low = world // 128 - first
                    high = (world + 1) // 128 - first
                    for corner in np.ndindex(2, 2, 2):
                        bit = np.where(corner, high, low) @ chunk_bits
                        supported &= (available & (1 << np.clip(bit, 0, 7))) != 0
                contrast += weight * ndi.map_coordinates(
                    tile, sample[..., ::-1].transpose(2, 0, 1), order=1, output=np.float32,
                )
            left, center, right = contrast[:-2], contrast[1:-1], contrast[2:]
            curvature = 2 * center - left - right
            peaks = ((center >= 2) & (center >= left) & (center >= right) & (curvature >= 0.12)
                     & supported[:-2] & supported[1:-1] & supported[2:])
            # Keep sound vertices on the nearby ridge. The wider search is
            # for gaps and distorted cells in the reparameterized surface.
            wide = original_bad[y, x]
            peaks &= wide | (np.abs(offsets[1:-1, None]) <= 0.5)
            score = np.where(peaks, center - 1.5 * offsets[1:-1, None] ** 2, -np.inf)
            best = score.argmax(axis=0)
            hit = np.flatnonzero(peaks.any(axis=0))
            peak = best[hit], hit
            shift = np.clip(offsets[1:-1][best[hit]]
                            + 0.25 * (right[peak] - left[peak]) / curvature[peak],
                            -RIDGE_SEARCH, RIDGE_SEARCH)
            snapped = point[hit] + shift[:, None] * normal[hit]
            inside = geometry.G.in_bounds(snapped, cfg)
            chart.xyz[y[hit[inside]], x[hit[inside]]] = snapped[inside]
            accepted[y[hit[inside]], x[hit[inside]]] = True

    # Reject ridge switches that would add spacing, shear or fold defects.
    # Re-evaluate after each rollback because incident cells share vertices.
    while True:
        defects = metric_violations(chart, MAX_UV_COSINE) & ~original_bad
        if not defects.any():
            return int(accepted.sum())
        retry = ndi.binary_dilation(defects) & accepted
        if not retry.any():
            # The orientation reference also depends on a Gaussian stencil.
            retry = ndi.maximum_filter(defects, size=19) & accepted
            if not retry.any():
                return int(accepted.sum())
        chart.xyz[retry] = original[retry]
        accepted[retry] = False


def relax_welded(chart, normals, cfg, relaxer, hip):
    geometry = module("03_expand_and_certify")
    proposed, _ = relaxer.relax_chart(
        chart.xyz, normals, chart.valid, cfg, spacing=UV_PITCH, welded=True,
    )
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
    failed_attempts = []
    for fraction in (None, 0.125, 0.015625, 1 / 512, 1 / 4096):
        if fraction is not None:
            candidate = Chart(chart.xyz + fraction * delta, valid, chart.name)
        try:
            candidate, metrics = clean_weld(candidate, valid, cfg, relaxer, hip)
        except WeldedGeometryError as error:
            failed_attempts.append(dict(
                update_fraction=minimum if fraction is None else fraction,
                local_backtracking=fraction is None, reason=str(error), **(error.cleanup or {}),
            ))
            continue
        metrics.update(arap_strides=[8, 4, 2, 1],
                       update_fraction=minimum if fraction is None else fraction,
                       local_backtracking=fraction is None)
        return candidate, metrics
    raise WeldedGeometryError(failed_attempts[-1]["reason"], cleanup=failed_attempts)


def largest_surface(mask):
    """Keep the vertices incident to the largest edge-connected quad component."""
    quads, count = ndi.label(shared_quads(mask))
    surface = np.zeros_like(mask)
    if count:
        sizes = np.bincount(quads.ravel())
        sizes[0] = 0
        keep = quads == sizes.argmax()
        for y in (0, 1):
            for x in (0, 1):
                surface[y:y + keep.shape[0], x:x + keep.shape[1]] |= keep
    return surface


def clean_weld(candidate, valid_before, cfg, relaxer, hip):
    geometry = module("03_expand_and_certify")
    before_pixels = int(valid_before.sum())
    mask = np.ascontiguousarray(valid_before & geometry.G.in_bounds(candidate.xyz, cfg))
    fill = np.empty(mask.shape, np.uint8)
    for _ in range(3):
        folds = metric_violations(Chart(candidate.xyz, mask, candidate.name), MAX_UV_COSINE,
                                  orientation_only=True)
        check(hip.lib.stitch_clean(ptr(candidate.xyz), ptr(mask), ptr(folds), ptr(fill),
                                   *mask.shape, MAX_UV_COSINE, MIN_SPACING, MAX_SPACING))
        mask = largest_surface(mask)
        candidate.valid = mask
        metrics = audit(candidate)
        if metrics is not None and metrics["maximum_abs_uv_cosine"] <= MAX_UV_COSINE:
            break

    # A defective articulation can survive HIP's connectivity-preserving
    # pruning. Drop unresolved cells and certify the largest remaining mesh.
    while metrics is None or metrics["maximum_abs_uv_cosine"] > MAX_UV_COSINE:
        unresolved = metric_violations(candidate, MAX_UV_COSINE)
        if not unresolved.any():
            break
        mask = largest_surface(mask & ~unresolved)
        candidate.valid = mask
        metrics = audit(candidate)

    # Recheck the four-connected rim after removing any source fragments.
    rows, cols = np.nonzero(
        (fill > 0) & (ndi.convolve(mask.astype(np.uint8), RIM, mode="constant") == 4)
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
    pruned = before_pixels - int(mask.sum())
    mask[rows[supported], cols[supported]] = True
    metrics = audit(candidate)
    if (metrics is None or metrics["maximum_abs_uv_cosine"] > MAX_UV_COSINE
            or ndi.label(shared_quads(mask))[1] != 1) and supported.any():
        mask[rows[supported], cols[supported]] = False
        supported[:] = False
        metrics = audit(candidate)
    after_pixels = int(mask.sum())
    retention = after_pixels / max(1, before_pixels)
    cleanup = dict(retained_pixels=after_pixels, union_pixels=before_pixels, retention=retention)
    if metrics is None:
        raise WeldedGeometryError("Post-ARAP geometry failed spacing, orientation or connectivity",
                                  cleanup=cleanup)
    if metrics["maximum_abs_uv_cosine"] > MAX_UV_COSINE:
        raise WeldedGeometryError(
            f"Post-ARAP maximum UV cosine {metrics['maximum_abs_uv_cosine']:.6f} exceeds {MAX_UV_COSINE}",
            cleanup=cleanup,
        )
    if retention < MIN_RETENTION:
        raise WeldedGeometryError(
            f"Post-ARAP cleanup retained {retention:.2%} of the projected union mask "
            f"({after_pixels}/{before_pixels}, required {MIN_RETENTION:.0%})",
            cleanup=cleanup,
        )
    rows, cols = rows[supported], cols[supported]
    quads = sum(int(mask[rows + dy, cols + dx].sum())
                for dy in (-1, 1) for dx in (-1, 1))
    metrics.update(pruned_vertices=pruned, mask_retention=retention,
                   valid_before=before_pixels, valid_after=after_pixels,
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


def boundary_gap(a, b, rims):
    """Find paired tangent rims with a signed normal and XYZ gap limit."""
    lo = np.maximum(a.world_bounds[0], b.world_bounds[0]) - MAX_GAP
    hi = np.minimum(a.world_bounds[1], b.world_bounds[1]) + MAX_GAP
    if np.any(lo > hi):
        return None
    boundaries = []
    for chart in (a, b):
        if chart.name not in rims:
            rim = chart.valid & ~ndi.binary_erosion(chart.valid)
            rims[chart.name] = chart.xyz[rim], surface_normals(chart)[rim]
        xyz, normals = rims[chart.name]
        keep = ((xyz >= lo) & (xyz <= hi)).all(axis=1)
        boundaries.append((xyz[keep], normals[keep]))
    (left, nl), (right, nr) = boundaries
    if not len(left) or not len(right):
        return None
    distance, j = cKDTree(right).query(left, distance_upper_bound=np.nextafter(MAX_GAP, np.inf))
    i = np.flatnonzero(np.isfinite(distance))
    j = j[i]
    gap = right[j] - left[i]
    dots = np.sum(nl[i] * nr[j], axis=1)
    # Limit normal displacement from both endpoints so parallel wraps with
    # close projected rims cannot join across the scroll thickness.
    aligned = ((dots >= MIN_NORMAL_ALIGNMENT)
               & (np.abs(np.sum(nl[i] * gap, axis=1)) <= MAX_SURFACE_DISTANCE)
               & (np.abs(np.sum(nr[j] * gap, axis=1)) <= MAX_SURFACE_DISTANCE))
    i, j = i[aligned], j[aligned]
    if min(len(i), len(np.unique(j))) < MIN_GAP_MATCHES:
        return None
    return dict(matches=len(i), median_distance_voxels=float(np.median(distance[i])),
                max_distance_voxels=float(distance[i].max()),
                min_normal_dot=float(dots[aligned].min()),
                mean_signed_normal_alignment=float(dots[aligned].mean()),
                normal_polarity=1, cross_z=a.z_bounds != b.z_bounds,
                joins=(left[i], right[j], nl[i], nr[j]))


def connected_groups(charts, hip):
    """Build connected components of the local surface overlap graph."""
    neighbors = [[] for _ in charts]
    edges = []
    for i, j in combinations(range(len(charts)), 2):
        evidence = overlap_for_pair(charts[i], charts[j], hip)
        if evidence is not None:
            neighbors[i].append(j)
            neighbors[j].append(i)
            edges.append((i, j, evidence))
    def components():
        groups = []
        visited = set()
        for i in range(len(charts)):
            if i in visited:
                continue
            group = [i]
            visited.add(i)
            for j in group:
                for k in neighbors[j]:
                    if k not in visited:
                        group.append(k)
                        visited.add(k)
            groups.append(group)
        return groups

    overlap_groups = components()
    membership = {}
    for group in overlap_groups:
        membership.update((i, group[0]) for i in group)
    rims = {}
    gaps = []
    for i, j in combinations(range(len(charts)), 2):
        if membership[i] == membership[j]:
            continue
        evidence = boundary_gap(charts[i], charts[j], rims)
        if evidence is not None:
            gaps.append((i, j, evidence))
    for i, j, evidence in gaps:
        neighbors[i].append(j)
        neighbors[j].append(i)
    groups = components()
    edges.extend(gaps)
    sizes = [np.count_nonzero(chart.valid) for chart in charts]
    groups.sort(key=lambda group: sum(sizes[i] for i in group), reverse=True)
    return groups, edges, overlap_groups


def component_polarities(group, edges):
    neighbors = {i: [] for i in group}
    for i, j, evidence in edges:
        if i in neighbors and j in neighbors:
            sign = evidence["normal_polarity"]
            neighbors[i].append((j, sign))
            neighbors[j].append((i, sign))
    order = [group[0]]
    signs = {order[0]: 1}
    for i in order:
        for j, sign in neighbors[i]:
            expected = signs[i] * sign
            if j not in signs:
                signs[j] = expected
                order.append(j)
            elif signs[j] != expected:
                raise WeldedGeometryError("Inconsistent normal polarity around a chart cycle")
    return signs


def merge_component(group, charts, signs, edges):
    """Keep the most interior sample in each cross-chart XYZ neighborhood."""
    clouds, normals, clearance = [], [], []
    for i in group:
        chart = charts[i]
        clouds.append(chart.xyz[chart.valid])
        normals.append(surface_normals(chart)[chart.valid] * signs[i])
        distance = ndi.distance_transform_edt(np.pad(chart.valid, 1))[1:-1, 1:-1]
        clearance.append(distance[chart.valid])
    starts = np.r_[0, np.cumsum([len(points) for points in clouds])]
    priorities, duplicates = [], []
    for a, b in combinations(range(len(group)), 2):
        first, second = clouds[a], clouds[b]
        lo = np.maximum(first.min(axis=0), second.min(axis=0)) - MERGE_RADIUS
        hi = np.minimum(first.max(axis=0), second.max(axis=0)) + MERGE_RADIUS
        if np.any(lo > hi):
            continue
        left = np.flatnonzero(((first >= lo) & (first <= hi)).all(axis=1))
        right = np.flatnonzero(((second >= lo) & (second <= hi)).all(axis=1))
        tree = cKDTree(second[right])
        for start in range(0, len(left), 32768):
            batch = left[start:start + 32768]
            neighbors = tree.query_ball_point(first[batch], MERGE_RADIUS, workers=4)
            counts = np.fromiter(map(len, neighbors), dtype=np.intp, count=len(batch))
            i = np.repeat(batch, counts)
            if not len(i):
                continue
            j = right[np.concatenate(neighbors[counts > 0]).astype(np.intp)]
            interior = clearance[a][i] >= clearance[b][j]
            priorities.append(np.where(interior, starts[a] + i, starts[b] + j))
            duplicates.append(np.where(interior, starts[b] + j, starts[a] + i))

    # Select the highest-priority remaining samples first. A discarded
    # sample cannot suppress another sample just outside a winner's radius.
    retained = np.ones(starts[-1], bool)
    if priorities:
        winner, loser = np.concatenate(priorities), np.concatenate(duplicates)
        blocked = np.zeros_like(retained)
        while len(winner):
            blocked[loser] = True
            selected = ~blocked[winner]
            retained[loser[selected]] = False
            pending = blocked[winner] & retained[winner] & retained[loser]
            blocked[loser] = False
            winner, loser = winner[pending], loser[pending]
    keep = np.split(retained, starts[1:-1])
    placements = [
        dict(patch=charts[i].name, normal_polarity=signs[i], source_samples=len(mask),
             merged_samples=int(mask.sum()))
        for i, mask in zip(group, keep)
    ]
    xyz = np.concatenate([points[mask] for points, mask in zip(clouds, keep)])
    unit_normals = np.concatenate([n[mask] for n, mask in zip(normals, keep)])
    owners = np.repeat(group, [placement["merged_samples"] for placement in placements])
    bridges = []
    for i, j, evidence in edges:
        if i not in signs or j not in signs or "joins" not in evidence:
            continue
        a, b, na, nb = evidence["joins"]
        # Add interior support at no more than one native voxel per step.
        # Synthetic support carries no source ownership.
        intervals = np.ceil(np.linalg.norm(b - a, axis=1)).astype(np.intp)
        step, pair = np.nonzero(np.arange(1, int(MAX_GAP))[:, None] < intervals)
        weights = ((step + 1) / intervals[pair]).astype(np.float32)[:, None]
        points = a[pair] + weights * (b[pair] - a[pair])
        first, last = na[pair] * signs[i], nb[pair] * signs[j]
        normals = first + weights * (last - first)
        bridges.append((points, normals))
    if bridges:
        xyz = np.concatenate([xyz, *(points for points, _ in bridges)])
        unit_normals = np.concatenate([unit_normals, *(n for _, n in bridges)])
        owners = np.pad(owners, (0, len(xyz) - len(owners)), constant_values=-1)
    return xyz, unit_normals, owners, placements


def surface_coordinates(xyz, normals):
    """Choose a planar or cylindrical projection from the cloud's PCA frame."""
    centered = xyz - xyz.mean(axis=0, dtype=np.float64)
    _, basis = np.linalg.eigh(centered.T @ centered)
    # Sample without a fixed stride, which can align with the native rows.
    sample = slice(None)
    if len(xyz) > 65536:
        sample = np.random.default_rng(0).choice(len(xyz), 65536, replace=False)
    u, axial = basis[:, 1:].T
    if abs(u[2]) > abs(axial[2]):
        u, axial = axial, u
    if axial[2] < 0:
        axial = -axial
    across = np.cross(axial, u)
    reference = normals[sample]
    planar_dot = reference @ np.cross(u, axial)
    planar_u = -u if planar_dot.mean() < 0 else u

    # Fit a transverse circle around the longitudinal PCA axis. Use its
    # unwrapped arc only when it gives the cloud a more transverse projection.
    transverse = np.column_stack((u, across))
    xy = centered[sample] @ transverse
    squared_radius = np.sum(xy**2, axis=1)
    seed, _, rank, _ = np.linalg.lstsq(
        np.column_stack((2 * xy, np.ones(len(xy)))), squared_radius, rcond=None,
    )
    if rank == 3:
        radius = np.sqrt(max(0, seed[2] + np.dot(seed[:2], seed[:2])))
        circle = least_squares(
            lambda c: np.linalg.norm(xy - c[:2], axis=1) - c[2],
            [*seed[:2], radius], loss="soft_l1", f_scale=40,
        ).x
        radial = xy - circle[:2]
        norm = np.linalg.norm(radial, axis=1)
        radial_dot = np.sum(radial * (reference @ transverse), axis=1) / np.maximum(norm, 1e-8)
        if circle[2] > 0 and np.abs(radial_dot).mean() > np.abs(planar_dot).mean() + 0.015:
            all_radial = centered @ transverse - circle[:2]
            angle = np.arctan2(all_radial[:, 1], all_radial[:, 0])
            ordered = np.sort(angle)
            gaps = np.diff(np.r_[ordered, ordered[0] + 2 * np.pi])
            gap = gaps.argmax()
            if gaps[gap] * circle[2] > 2 * UV_PITCH:
                cut = ordered[gap] + gaps[gap] / 2
                arc = ((angle - cut) % (2 * np.pi) - np.pi) * circle[2]
                if radial_dot.mean() < 0:
                    arc = -arc
                return np.column_stack((arc, centered @ axial)), "cylindrical"
    return centered @ np.column_stack((planar_u, axial)), "pca"


def grid_surface(xyz, normals, owners, *, require_full_sheet=False):
    """Fit one smooth XYZ field and sample it over the merged cloud's support."""
    uv, parameterization = surface_coordinates(xyz, normals)
    low = np.floor(uv.min(axis=0) / UV_PITCH).astype(int)
    high = np.ceil(uv.max(axis=0) / UV_PITCH).astype(int)
    uv = uv / UV_PITCH - low
    shape = tuple((high - low + 1)[::-1])
    max_short_span = (min(shape) - 1) * MAX_SPACING * VOXEL_MM
    if require_full_sheet and max_short_span < FULL_SHEET_SPAN_MM:
        raise WeldedGeometryError(
            f"Reparameterized canvas {shape[1]} × {shape[0]} has a shorter-axis "
            f"upper bound of {max_short_span:.3f} mm"
        )
    tree = cKDTree(uv)
    valid = np.empty(shape, bool)
    owner = np.full(shape, -1, np.int32)
    for start in range(0, shape[0], 64):
        rows, cols = np.mgrid[start:min(start + 64, shape[0]), :shape[1]]
        distance, nearest = tree.query(np.stack((cols, rows), axis=-1), workers=4)
        covered = distance <= SUPPORT_RADIUS / UV_PITCH
        valid[start:start + len(rows)] = covered
        owner[start:start + len(rows)] = np.where(covered, owners[nearest], -1)
    if not shared_quads(valid).any():
        raise WeldedGeometryError("Merged component has no supported UV quads")

    # Fit a local affine surface at coarse lattice sites, then evaluate a
    # common cubic interpolant. The affine term preserves linear ramps at rims.
    step = FIT_GRID_STEP
    h, w = shape
    y, x = np.mgrid[-1:(h - 1)//step + 3, -1:(w - 1)//step + 3]
    coarse = np.column_stack((x.ravel(), y.ravel())) * step
    fits = np.zeros((len(coarse), 6), np.float32)
    k = min(FIT_NEIGHBORS, len(uv))
    for start in range(0, len(coarse), 512):
        nodes = coarse[start:start + 512]
        dist, ids = tree.query(nodes, k=np.arange(1, k + 1), workers=4)
        offsets = uv[ids] - nodes[:, None]
        # Far outside support, fit at the nearest cloud point for stable padding.
        offsets -= np.where(dist[:, :1, None] > 4 * step, offsets[:, :1], 0)
        weight = np.exp(-np.sum(offsets**2, axis=-1) / (2 * step**2))
        design = np.concatenate((np.ones((*ids.shape, 1)), offsets), axis=-1)
        weighted = design.transpose(0, 2, 1) * weight[:, None]
        values = np.concatenate((xyz[ids] - xyz[ids[:, :1]], normals[ids]), axis=-1)
        gram = weighted @ design
        gram[:, 1, 1] += 0.1
        gram[:, 2, 2] += 0.1
        fitted = np.linalg.solve(gram, weighted @ values)[:, 0]
        fitted[:, :3] += xyz[ids[:, 0]]
        fits[start:start + len(nodes)] = fitted
    fits = fits.reshape(*x.shape, 6)
    rows, cols = np.indices(shape, dtype=np.float32)
    coordinates = np.stack((rows, cols)) / step + 1
    grid = np.stack([ndi.map_coordinates(fits[..., i], coordinates, order=3)
                     for i in range(6)], axis=-1)
    xyz_grid = np.ascontiguousarray(grid[..., :3])
    normal_grid = np.ascontiguousarray(grid[..., 3:])
    normal_grid /= np.maximum(np.linalg.norm(normal_grid, axis=-1, keepdims=True), 1e-8)
    return Chart(xyz_grid, valid, "connected_sheet"), normal_grid, owner, low.tolist(), parameterization


def ownership_steps(chart, owner):
    """Measure spacing across source labels on the shared XYZ field."""
    steps = []
    for xyz, valid, labels in ((chart.xyz, chart.valid, owner),
                               (chart.xyz.swapaxes(0, 1), chart.valid.T, owner.T)):
        edges = (valid[:, :-1] & valid[:, 1:] & (labels[:, :-1] >= 0)
                 & (labels[:, 1:] >= 0) & (labels[:, :-1] != labels[:, 1:]))
        steps.append(np.linalg.norm(xyz[:, 1:][edges] - xyz[:, :-1][edges], axis=1))
    steps = np.concatenate(steps)
    if not len(steps):
        return dict(edges=0)
    return dict(edges=len(steps), median_voxels=float(np.median(steps)),
                p95_voxels=float(np.percentile(steps, 95)), maximum_voxels=float(steps.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--patch-dir", type=Path, action="append", default=[],
                        help="Additional pipeline run or certified sheet directory (repeatable)")
    parser.add_argument("--require-full-sheet", action="store_true",
                        help="Export only assemblies spanning at least 15 mm of continuous arc on each axis")
    args = parser.parse_args()
    ensure_environment()
    out = args.output_dir.resolve()
    for path in args.patch_dir:
        if not ((path / "geometry_certificate.json").is_file()
                or (path / "surfaces").is_dir() or (path / "patches").is_dir()
                or any(path.glob("*/03_report.json"))):
            parser.error(f"Expected a pipeline run or certified sheet directory: {path}")
    charts = list(load_charts([out, *args.patch_dir]))
    cfg = configuration(out)
    geometry = module("03_expand_and_certify")
    reader = geometry.G.S.NativeCT(offline=cfg["offline"])
    relaxer = geometry.Relaxer(reader, cfg["fit_iterations"])
    reports = []
    rejected = []
    hip = StitchHIP()
    diagnostics = dict(min_overlap_matches=MIN_OVERLAP_MATCHES,
                       max_median_distance_voxels=MAX_SURFACE_DISTANCE,
                       min_abs_normal_alignment=MIN_NORMAL_ALIGNMENT,
                       max_gap_voxels=MAX_GAP, min_gap_normal_dot=MIN_NORMAL_ALIGNMENT)

    groups, edges, overlap_groups = connected_groups(charts, hip)
    cross_z = {i for i, _, data in edges if data["cross_z"]}
    groups.sort(key=lambda group: (-len(group), cross_z.isdisjoint(group)))
    diagnostics["overlaps"] = [
        dict(base=charts[i].name, patch=charts[j].name, **evidence)
        for i, j, evidence in edges if "joins" not in evidence
    ]
    diagnostics["gap_bridges"] = [
        dict(base=charts[i].name, patch=charts[j].name,
             **{key: value for key, value in evidence.items() if key != "joins"})
        for i, j, evidence in edges if "joins" in evidence
    ]
    print(f"Registered {len(diagnostics['overlaps'])} overlaps and "
          f"{len(diagnostics['gap_bridges'])} gap bridges in {len(groups)} components", flush=True)
    diagnostics["components"] = [
        dict(patches=[charts[i].name for i in group],
             source_pixels=sum(int(charts[i].valid.sum()) for i in group))
        for group in groups
    ]
    overlap_edges = [(i, j, data) for i, j, data in edges if "joins" not in data]
    candidates = [(group, diagnostic, edges)
                  for group, diagnostic in zip(groups, diagnostics["components"])]
    combined = {frozenset(group) for group in groups}
    for group in sorted(overlap_groups, key=len, reverse=True):
        if frozenset(group) not in combined:
            diagnostic = dict(patches=[charts[i].name for i in group], overlap_only=True)
            candidates.append((group, diagnostic, overlap_edges))
            diagnostics["components"].append(diagnostic)
    best = None
    for group, diagnostic, component_edges in candidates:
        if best is not None:
            diagnostic["skipped"] = "Higher-priority component passed the export requirements"
            continue
        try:
            print(f"Merging component of {len(group)} charts", flush=True)
            signs = component_polarities(group, component_edges)
            xyz, cloud_normals, sources, placements = merge_component(group, charts, signs, component_edges)
            chart, normals, owner, origin, parameterization = grid_surface(
                xyz, cloud_normals, sources, require_full_sheet=args.require_full_sheet,
            )
            merged_samples = len(xyz)
            del xyz, cloud_normals, sources
            projected_pixels = int(chart.valid.sum())
            diagnostic.update(canvas_origin_uv=origin, projected_uv_shape=list(chart.valid.shape),
                              projected_valid_pixels=projected_pixels,
                              parameterization=parameterization, merged_samples=merged_samples)
            spans = physical_spans(chart)
            diagnostic.update(projected_width_mm=spans[0], projected_height_mm=spans[1])
            print(f"Component of {len(group)} charts on {chart.valid.shape}, "
                  f"{merged_samples} merged samples and {projected_pixels} grid vertices", flush=True)
            ridge_vertices = snap_composite(chart, normals, cfg, relaxer)
            diagnostic["ridge_vertices"] = ridge_vertices
            if len(group) > 1:
                diagnostic["pre_arap_source_boundary_steps"] = ownership_steps(chart, owner)
            print(f"Pre-ARAP CT ridge support: {ridge_vertices}/{projected_pixels}", flush=True)
            chart, metrics = relax_welded(chart, normals, cfg, relaxer, hip)
            region = crop_region(chart.valid)
            chart = Chart(chart.xyz[region], chart.valid[region], chart.name)
            if len(group) > 1:
                diagnostic["final_source_boundary_steps"] = ownership_steps(chart, owner[region])
            retained = np.bincount(owner[region][chart.valid] + 1, minlength=len(charts) + 1)
            for i, placement in zip(group, placements):
                placement["retained_source_pixels"] = int(retained[i + 1])
            spans = physical_spans(chart)
            target = min(spans) >= FULL_SHEET_SPAN_MM
            pixels = int(chart.valid.sum())
            diagnostic.update(retained_pixels=pixels, final_uv_shape=list(chart.valid.shape),
                              chart_width_mm=spans[0], chart_height_mm=spans[1])
            if args.require_full_sheet and not target:
                raise WeldedGeometryError("Assembly falls short of the full-sheet size target")
            reference = normals[region]
            normals = surface_normals(chart)
            flip = chart.valid & (np.sum(normals * reference, axis=-1) < 0)
            normals[flip] *= -1
            best = chart, normals, placements, metrics, spans, target
        except WeldedGeometryError as error:
            rejection = dict(patches=diagnostic["patches"], reason=str(error))
            if error.cleanup is not None:
                rejection["cleanup_attempts"] = error.cleanup
            rejected.append(rejection)
            print(f"Rejected component: {error}", flush=True)
    if not charts:
        rejected.append(dict(reason="No certified CT-only charts"))
    if best is not None:
        chart, normals, joins, metrics, (width_mm, height_mm), target = best
        h, w = chart.valid.shape
        dest = out / "stitched" / f"assembly_{len(reports) + 1:04d}"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "stitch_report.json").unlink(missing_ok=True)
        np.save(dest / "xyz.npy", chart.xyz)
        np.save(dest / "normals.npy", normals)
        np.save(dest / "valid.npy", chart.valid)
        export_obj(dest / "surface.obj", chart, normals)
        stage4 = [PYTHON, str(ROOT / "pipeline/04_infer_and_render.py"), "--assembly", str(dest)]
        subprocess.run([*stage4, "--output-dir", str(out), "--sample-only", dest.name],
                       check=True, env=environment())
        subprocess.run(stage4, check=True, env=environment())
        report = dict(
            id=dest.name, placements=joins, geometry=metrics, valid_pixels=int(chart.valid.sum()),
            uv_width=w, uv_height=h, uv_pixel_pitch_voxels=float(UV_PITCH), uv_pixel_pitch_um=UV_PITCH * VOXEL_MM * 1000,
            uv_extent_width_mm=(w - 1) * UV_PITCH * VOXEL_MM,
            uv_extent_height_mm=(h - 1) * UV_PITCH * VOXEL_MM,
            chart_width_mm=width_mm, chart_height_mm=height_mm,
            target_size_reached=target,
            ct_only=True, artifacts=str(dest),
            sampling_report=str(dest / "sampling_report.json"),
            inference_report=str(dest / "04_report.json"),
        )
        atomic_json(dest / "stitch_report.json", report)
        reports.append(report)
        print(f"Exported {w} × {h} UV pixels spanning {width_mm:.6f} × {height_mm:.6f} mm", flush=True)
    atomic_json(out / "05_report.json", dict(
        ct_only=True, input_patches=len(charts), assemblies=reports, rejected=rejected,
        input_windows=len({Path(chart.name).parent.parent for chart in charts}),
        offline=cfg["offline"], local_surface_registration=diagnostics,
    ))
    if not reports:
        raise RuntimeError("No connected component met the export requirements; inspect 05_report.json")


if __name__ == "__main__":
    main()
