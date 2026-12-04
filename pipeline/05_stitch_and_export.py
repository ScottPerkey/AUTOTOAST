"""Unroll a winding from certified CT charts in world-space spiral coordinates."""

import argparse
import ctypes as C
from collections import deque
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline, make_smoothing_spline
from scipy.spatial import cKDTree

from run_pipeline import (
    PYTHON, ROOT, atomic_json, check, configuration, ensure_environment, environment, library, module, ptr,
)

MATCH_RADIUS = 2.5
VOXEL_MM = 0.002399
MAX_UV_COSINE = 0.35
MAX_CERTIFIED_SPACING = 1.85
MIN_RETENTION = 0.98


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

    @cached_property
    def samples(self):
        return self.xyz[::4, ::4][self.valid[::4, ::4]]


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
        self.lib.stitch_nearest.argtypes = [p, p, i, p, i, f, p]
        self.lib.stitch_spiral_raster.argtypes = [p, p, p, i, i, i, i, f, p, p]
        self.lib.stitch_clean.argtypes = [p, p, p, p, i, i, f]
        self.benchmarks = {}

    def nearest(self, points, samples):
        start = perf_counter()
        points = np.ascontiguousarray(points, np.float32)
        samples = np.ascontiguousarray(samples, np.float32)
        cells = np.floor(points.astype(np.float64) / MATCH_RADIUS).astype(np.int64) + (1 << 20)
        keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
        order = np.argsort(keys, kind="stable")
        sorted_points, sorted_keys = points[order], keys[order]
        matches = np.empty(len(samples), np.int32)
        check(self.lib.stitch_nearest(
            ptr(sorted_points), ptr(sorted_keys), len(points), ptr(samples), len(samples),
            MATCH_RADIUS, ptr(matches),
        ))
        hit = matches >= 0
        matches[hit] = order[matches[hit]]
        hip_seconds = perf_counter() - start
        benchmark = "nearest_large" if len(points) >= 1_000_000 else "nearest_small"
        if benchmark not in self.benchmarks and len(samples) >= 1024:
            start = perf_counter()
            distance, reference = cKDTree(points).query(samples, distance_upper_bound=np.nextafter(MATCH_RADIUS, np.inf))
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

    def raster(self, chart, projected, shape):
        xyz = np.ascontiguousarray(chart.xyz, np.float32)
        valid = np.ascontiguousarray(chart.valid)
        output = np.empty((*shape, 3), np.float32)
        status = np.empty(shape, np.uint8)
        check(self.lib.stitch_spiral_raster(
            ptr(xyz), ptr(projected), ptr(valid), *valid.shape, *shape,
            MATCH_RADIUS / 2, ptr(output), ptr(status),
        ))
        return output, status


def shared_quads(valid):
    return valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]


def estimate_centerline(charts, z_bounds):
    """Fit a common slice center with a separate radius for each CT chart."""
    knots = np.linspace(*z_bounds, max(4, int(np.ceil(np.ptp(z_bounds) / 512)) + 1))
    samples = [chart.xyz[::8, ::8][chart.valid[::8, ::8]] for chart in charts]
    nonempty = [points for points in samples if len(points)]
    if not nonempty:
        raise WeldedGeometryError("No sampled CT points for scroll centerline estimation")
    origin = np.median([points[:, :2].mean(axis=0) for points in nonempty], axis=0)
    supported_z = np.concatenate([points[:, 2] for points in nonempty])
    local_run = np.ptp(supported_z) < 0.5 * np.ptp(z_bounds)
    if local_run:
        # Use densely spaced knots within small cached runs.
        knots = np.linspace(supported_z.min(), supported_z.max(), 6)
    if np.ptp(knots) == 0:
        raise WeldedGeometryError("Scroll centerline requires axial CT chart support")
    centers = []
    observed = []
    for z in knots:
        equations = []
        rhs = []
        for points in samples:
            xy = points[np.abs(points[:, 2] - z) <= 192, :2].astype(np.float64) - origin
            if len(xy) < 32:
                continue
            square = np.square(xy).sum(axis=1)
            # Equal weight per chart. Subtraction eliminates the unknown radius.
            weight = len(xy) ** -0.5
            equations.append(2 * (xy - xy.mean(axis=0)) * weight)
            rhs.append((square - square.mean()) * weight)
        if len(equations) < (1 if local_run else 3):
            continue
        matrix, target = np.concatenate(equations), np.concatenate(rhs)
        center, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
        if rank < 2:
            continue
        for _ in range(4):
            residual = matrix @ center - target
            scale = max(1, 1.4826 * np.median(np.abs(residual)))
            weight = np.sqrt(np.minimum(1, 2 * scale / np.maximum(np.abs(residual), 1e-6)))
            center = np.linalg.lstsq(matrix * weight[:, None], target * weight, rcond=None)[0]
        observed.append(z)
        centers.append(center + origin)
    if len(centers) < 2:
        raise WeldedGeometryError("Insufficient axial CT chart support for a scroll centerline")
    model = make_smoothing_spline if len(centers) >= 5 else CubicSpline
    z_scaled = (np.asarray(observed) - knots[0]) / (knots[-1] - knots[0])
    # Smooth independent XY components on a normalized axial domain.
    centerline = tuple(model(z_scaled, component) for component in np.asarray(centers).T)

    def evaluate(z):
        t = np.clip((z - knots[0]) / (knots[-1] - knots[0]), z_scaled[0], z_scaled[-1])
        return np.stack([spline(t) for spline in centerline], axis=-1)

    return evaluate, dict(z=knots.tolist(), xy=evaluate(knots).tolist())


def cylindrical(points, centerline):
    xy = points[..., :2] - centerline(points[..., 2])
    return np.linalg.norm(xy, axis=-1), np.arctan2(xy[..., 1], xy[..., 0])


def angular_branch(chart, centerline):
    """Choose a chart-local angular branch using the largest empty sector."""
    samples = chart.samples
    if not len(samples):
        samples = chart.xyz[chart.valid]
    radius, angle = cylindrical(samples, centerline)
    ordered = np.sort(angle)
    gaps = np.diff(ordered, append=ordered[0] + 2 * np.pi)
    cut = (ordered[np.argmax(gaps)] + 0.5 * gaps.max() + np.pi) % (2 * np.pi) - np.pi
    return float(cut), float(np.median(radius))


def overlap_for_pair(base, patch, centerline, hip):
    lo = np.maximum(base.world_bounds[0], patch.world_bounds[0]) - MATCH_RADIUS
    hi = np.minimum(base.world_bounds[1], patch.world_bounds[1]) + MATCH_RADIUS
    if np.any(lo >= hi):
        return None
    xyz = patch.samples
    samples = xyz[((xyz >= lo) & (xyz <= hi)).all(axis=-1)]
    if len(samples) < 64:
        return None
    region = base.xyz
    mask = base.valid & ((region >= lo) & (region <= hi)).all(axis=-1)
    points = region[mask]
    if len(points) < 64:
        return None
    hit, matches = hip.nearest(points, samples)
    source, target = samples[hit], points[matches[hit]]
    if len(source) < 64:
        return None
    source_r, source_t = cylindrical(source, centerline)
    target_r, target_t = cylindrical(target, centerline)
    metric_radius = np.median(source_r)
    delta_t = (target_t - source_t + np.pi) % (2 * np.pi) - np.pi
    t_origin = source_t[0]
    source_t = branch_angle(source_t, t_origin - np.pi)
    target_t = branch_angle(target_t, t_origin - np.pi)
    local_t = (source_t - t_origin) * metric_radius
    # Require a two-dimensional overlap away from either chart's entry point.
    projected = np.column_stack((local_t, source[:, 2]))
    extent = np.linalg.svd(projected - projected.mean(axis=0), compute_uv=False)
    if extent[-1] / np.sqrt(len(source)) < 8:
        return None
    radial = target_r - source_r
    if np.quantile(np.abs(radial), 0.75) > MATCH_RADIUS / 2:
        return None
    return dict(matches=len(source), rms=float(np.sqrt(np.mean(np.sum((source - target)**2, axis=1)))),
                radial_delta=float(np.median(radial)), theta_delta=float(np.median(delta_t)),
                z_delta=float(np.median(target[:, 2] - source[:, 2])),
                source_theta=float(np.median(source_t)), target_theta=float(np.median(target_t)))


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


def relax_welded(chart, seam, conflict, cfg, relaxer, hip):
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
            candidate, metrics = clean_weld(candidate, valid, seam, conflict, cfg, relaxer, hip)
        except WeldedGeometryError as error:
            failure = error
            continue
        metrics.update(arap_strides=[8, 4, 2, 1],
                       update_fraction=minimum if fraction is None else fraction,
                       local_backtracking=fraction is None)
        return candidate, metrics
    raise failure


def clean_weld(candidate, valid, seam, conflict, cfg, relaxer, hip):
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
    retention = mask.sum() / valid.sum()
    if retention < MIN_RETENTION:
        raise WeldedGeometryError(
            f"Post-ARAP cleanup retained {retention:.2%} of the projected mask "
            f"(required {MIN_RETENTION:.0%})"
        )

    # Recheck the four-connected rim after removing any source fragments.
    rim = ndi.generate_binary_structure(2, 1)
    rim[1, 1] = False
    rows, cols = np.nonzero(
        (fill > 0) & ~conflict & (ndi.convolve(mask.astype(np.uint8), rim, mode="constant") == 4)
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


def winding_groups(charts, centerline, hip):
    """Build winding components and constrain the angular lift with overlap cycles."""
    neighbors = [[] for _ in charts]
    edges = []
    for i, j in combinations(range(len(charts)), 2):
        evidence = overlap_for_pair(charts[i], charts[j], centerline, hip)
        if evidence is not None:
            neighbors[i].append(j)
            neighbors[j].append(i)
            edges.append((i, j, evidence))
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
    sizes = [np.count_nonzero(chart.valid) for chart in charts]
    groups.sort(key=lambda group: sum(sizes[i] for i in group), reverse=True)
    return groups, edges


def branch_angle(angle, cut):
    return (angle - cut) % (2 * np.pi) + cut


def winding_placements(group, edges, charts, centerline):
    # The integer lift applies to the angular branch only. Relative calibration
    # on the canvas is a weighted solve in continuous coordinates.
    cuts, radii = zip(*(angular_branch(charts[i], centerline) for i in group))
    radius = float(np.median(radii))
    indices = {chart_id: i for i, chart_id in enumerate(group)}
    constraints = []
    neighbors = [[] for _ in group]
    for i, j, evidence in edges:
        if i not in indices or j not in indices:
            continue
        a, b = indices[i], indices[j]
        t_a = branch_angle(evidence["target_theta"], cuts[a])
        t_b = branch_angle(evidence["source_theta"], cuts[b])
        turns = int(round((t_a - t_b) / (2 * np.pi)))
        neighbors[a].append((b, turns))
        neighbors[b].append((a, -turns))
        constraints.append((a, b, evidence))

    winding = {0: 0}
    pending = deque([0])
    while pending:
        a = pending.popleft()
        for b, turns in neighbors[a]:
            index = winding[a] + turns
            if b not in winding:
                winding[b] = index
                pending.append(b)
            elif winding[b] != index:
                raise WeldedGeometryError("Angular lift is inconsistent across an overlap cycle")

    matrix = np.zeros((len(constraints), len(group)))
    deltas = np.empty((len(constraints), 2))
    for k, (a, b, evidence) in enumerate(constraints):
        weight = np.sqrt(evidence["matches"]) / max(0.5, evidence["rms"])
        matrix[k, [a, b]] = [-weight, weight]
        deltas[k] = weight * np.array([radius * evidence["theta_delta"], evidence["z_delta"]])
    shifts = np.zeros((len(group), 2))
    if constraints:
        shifts[1:] = np.linalg.lstsq(matrix[:, 1:], deltas, rcond=None)[0]
    placements = [
        dict(patch=charts[i].name, angular_cut=cuts[k], winding_index=winding[k],
             correction_sz_voxels=shifts[k].tolist())
        for k, i in enumerate(group)
    ]
    return placements, radius


def project_chart(chart, placement, radius, centerline, *, bounds_only=False):
    points = chart.xyz[chart.valid]
    _, angle = cylindrical(points, centerline)
    angle = branch_angle(angle, placement["angular_cut"])
    s = radius * (angle + 2 * np.pi * placement["winding_index"])
    uv = np.column_stack((s, points[:, 2])) + placement["correction_sz_voxels"]
    low, high = np.ceil(uv.min(axis=0)).astype(int), np.floor(uv.max(axis=0)).astype(int)
    if bounds_only:
        return low, high
    angular = np.zeros(chart.valid.shape, np.float32)
    angular[chart.valid] = angle
    for axis in (0, 1):
        mask = chart.valid if axis == 0 else chart.valid.T
        values = angular if axis == 0 else angular.T
        if np.any((np.abs(np.diff(values, axis=0)) >= np.pi) & mask[1:] & mask[:-1]):
            raise WeldedGeometryError(f"No continuous angular branch on {chart.name}")
    projected = np.zeros((*chart.valid.shape, 2), np.float32)
    projected[chart.valid] = uv - low
    return projected, low, high


def separate_windings(group, edges, charts, centerline, hip):
    """Refuse transitive joins across charts with overlapping radial layers."""
    if len(group) < 2:
        return [group], []
    placements, radius = winding_placements(group, edges, charts, centerline)
    rasters = {}
    for i, placement in zip(group, placements):
        chart = charts[i]
        projected, low, high = project_chart(chart, placement, radius, centerline)
        if np.any(low > high):
            continue
        xyz, status = hip.raster(chart, projected, tuple((high - low + 1)[::-1]))
        rasters[i] = (xyz, status, low, high)

    incompatible = []
    for i, j in combinations(rasters, 2):
        a, am, alo, ahi = rasters[i]
        b, bm, blo, bhi = rasters[j]
        low, high = np.maximum(alo, blo), np.minimum(ahi, bhi)
        if np.any(low > high):
            continue
        left, right = low - alo, high - alo + 1
        first = np.s_[left[1]:right[1], left[0]:right[0]]
        left, right = low - blo, high - blo + 1
        second = np.s_[left[1]:right[1], left[0]:right[0]]
        common = (am[first] == 1) & (bm[second] == 1)
        p, q = a[first][common], b[second][common]
        radial_a, _ = cylindrical(p, centerline)
        radial_b, _ = cylindrical(q, centerline)
        if np.count_nonzero(np.abs(radial_a - radial_b) > MATCH_RADIUS) >= 16:
            incompatible.append((i, j))

    clusters = {i: {i} for i in group}
    forbidden = {frozenset(pair) for pair in incompatible}
    local_edges = [(i, j, data) for i, j, data in edges if i in clusters and j in clusters]
    for i, j, data in sorted(local_edges, key=lambda edge: -edge[2]["matches"]):
        first, second = clusters[i], clusters[j]
        if first is second or any(frozenset((a, b)) in forbidden for a in first for b in second):
            continue
        joined = first | second
        for k in joined:
            clusters[k] = joined
    components = sorted({tuple(sorted(cluster)) for cluster in clusters.values()})
    return components, incompatible


def composite_winding(group, placements, radius, charts, centerline, hip):
    # Obtain canvas bounds without keeping all projected chart grids in RAM.
    bounds = [project_chart(charts[i], placement, radius, centerline, bounds_only=True)
              for i, placement in zip(group, placements)]
    low = np.min([box[0] for box in bounds], axis=0)
    high = np.max([box[1] for box in bounds], axis=0)
    shape = tuple((high - low + 1)[::-1])
    xyz = np.zeros((*shape, 3), np.float32)
    anchor = np.zeros_like(xyz)
    weight = np.zeros(shape, np.float32)
    conflict = np.zeros(shape, bool)
    seam = np.zeros(shape, bool)
    for i, placement in zip(group, placements):
        chart = charts[i]
        projected, start, stop = project_chart(chart, placement, radius, centerline)
        if np.any(start > stop):
            continue
        raster, status = hip.raster(chart, projected, tuple((stop - start + 1)[::-1]))
        x0, y0 = start - low
        x1, y1 = stop - low + 1
        region = np.s_[y0:y1, x0:x1]
        supported = status == 1
        occupied = weight[region] > 0
        common = supported & occupied & ~conflict[region]
        # Every blended sample is within half the match radius of the first
        # observation, bounding the pairwise distance of all contributors.
        delta = raster[common] - anchor[region][common]
        conflict[region][common] = np.linalg.norm(delta, axis=1) > MATCH_RADIUS / 2
        conflict[region] |= status == 2
        supported &= ~conflict[region]
        seam[region] |= common
        anchor[region][supported & ~occupied] = raster[supported & ~occupied]
        patch_weight = np.minimum(32, ndi.distance_transform_edt(
            np.pad(supported, 1))[1:-1, 1:-1]).astype(np.float32)
        xyz[region] += raster * patch_weight[..., None]
        weight[region] += patch_weight
        placement["raster_pixels"] = int(supported.sum())
    valid = (weight > 0) & ~conflict
    np.divide(xyz, weight[..., None], out=xyz, where=valid[..., None])
    xyz[~valid] = 0
    if not shared_quads(valid).any():
        raise WeldedGeometryError("Winding has no rasterized certified quads")
    return (Chart(xyz, valid, "dominant_winding"), ndi.binary_dilation(seam, iterations=2),
            conflict, low.tolist())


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
    diagnostics = {}

    def assemble():
        if not charts:
            raise WeldedGeometryError("No certified CT-only charts")
        centerline, diagnostics["centerline"] = estimate_centerline(charts, cfg["z_bounds"])
        groups, edges = winding_groups(charts, centerline, hip)
        diagnostics["overlaps"] = [
            dict(base=charts[i].name, patch=charts[j].name, **evidence)
            for i, j, evidence in edges
        ]
        components = []
        conflicts = []
        for group in groups:
            separated, incompatible = separate_windings(group, edges, charts, centerline, hip)
            components.extend(separated)
            conflicts.extend(incompatible)
        sizes = [np.count_nonzero(chart.valid) for chart in charts]
        groups = sorted(components, key=lambda group: sum(sizes[i] for i in group), reverse=True)
        diagnostics["incompatible_radial_pairs"] = [
            [charts[i].name, charts[j].name] for i, j in conflicts
        ]
        diagnostics["winding_groups"] = [
            dict(patches=[charts[i].name for i in group],
                 z_min=min(charts[i].world_bounds[0][2] for i in group),
                 z_max=max(charts[i].world_bounds[1][2] for i in group))
            for group in groups
        ]
        group = groups[0]
        placements, radius = winding_placements(group, edges, charts, centerline)
        diagnostics["reference_radius_voxels"] = radius
        diagnostics["dominant_placements"] = placements
        chart, seam, conflict, origin = composite_winding(
            group, placements, radius, charts, centerline, hip,
        )
        spans = physical_spans(chart)
        diagnostics.update(canvas_origin_sz=origin, projected_uv_shape=list(chart.valid.shape),
                           projected_width_mm=spans[0], projected_height_mm=spans[1],
                           shorter_axis_spacing_bound_mm=(min(chart.valid.shape) - 1)
                           * MAX_CERTIFIED_SPACING * VOXEL_MM,
                           radial_conflict_pixels=int(conflict.sum()),
                           projected_valid_pixels=int(chart.valid.sum()))
        print(f"Dominant winding of {len(group)} charts on {chart.valid.shape}, "
              f"projected span {spans[0]:.3f} × {spans[1]:.3f} mm", flush=True)
        chart, metrics = relax_welded(chart, seam, conflict, cfg, relaxer, hip)
        return crop(chart), placements, metrics

    try:
        assembly = [assemble()]
    except WeldedGeometryError as error:
        rejected.append(dict(reason=str(error)))
        print(f"Rejected dominant winding: {error}", flush=True)
        assembly = []
    for chart, joins, metrics in assembly:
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
    atomic_json(out / "05_report.json", dict(
        ct_only=True, input_patches=len(charts), assemblies=reports, rejected=rejected,
        registration_benchmarks=hip.benchmarks, winding=diagnostics,
    ))
    if not reports:
        raise RuntimeError("The dominant winding did not meet the export requirements; inspect 05_report.json")


if __name__ == "__main__":
    main()
