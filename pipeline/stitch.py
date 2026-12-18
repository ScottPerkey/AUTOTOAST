"""Assemble certified CT charts using local surface overlap and two-voxel UVs."""

import argparse
from collections import defaultdict, OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from dataclasses import dataclass
from functools import cached_property
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr
from scipy.spatial import cKDTree
import tifffile

from pipeline.certify import Relaxer, chart_metrics
from pipeline.common import (
    FULL_SHEET_SPAN_MM, atomic_json, configuration, ensure_environment,
    environment, python_executable,
)
from pipeline.ct import open_native_ct
from pipeline.geometry import in_bounds as in_scan_bounds, unit
from pipeline.hip import check, library, ptr, vertex_normals
from pipeline.profiles import ROOT, assembly_pitch_voxels, is_pherc0306b, native_pitch_um, resolve_profile


MIN_OVERLAP_MATCHES = 30
MIN_NORMAL_ALIGNMENT = 0.90
MAX_GAP = 10.0
PHERC0813_MIN_RETENTION = 0.80
CENTERLINE_SMOOTHING_VOXELS = 1.5
MIN_GAP_MATCHES = 12
MAX_UV_COSINE = 0.35
MIN_RETENTION = 0.85
MIN_RIDGE_SUPPORT = 0.18
MAX_ASSEMBLIES = 5
REGISTRATION_BUCKET_VOXELS = 256
REGISTRATION_CACHE_BYTES = 512 * 1024**2
MERGE_RADIUS = 0.75
SUPPORT_RADIUS = 1.0
POLISH_RADIUS = 0.75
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
            for axis in range(3):
                points = self.xyz[section, :, axis]
                mask = self.valid[section]
                low[axis] = min(low[axis], points.min(where=mask, initial=np.inf))
                high[axis] = max(high[axis], points.max(where=mask, initial=-np.inf))
        return low, high

    @cached_property
    def samples(self):
        return self.sample_vertices(4)

    def sample_vertices(self, stride, bounds=None):
        y, x = np.nonzero(shared_quads(self.valid)[::stride, ::stride])
        y, x = y * stride, x * stride
        xyz = self.xyz[y, x]
        if bounds is not None:
            lo, hi = bounds
            inside = ((xyz >= lo) & (xyz <= hi)).all(axis=1)
            y, x, xyz = y[inside], x[inside], xyz[inside]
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

    def surface_points(self, uv):
        """Recover XYZ using the same diagonal as the HIP triangle matcher."""
        x, y = uv.T
        col = np.minimum(x.astype(np.intp), self.valid.shape[1] - 2)
        row = np.minimum(y.astype(np.intp), self.valid.shape[0] - 2)
        u, v = (x - col).astype(np.float32), (y - row).astype(np.float32)
        # Zero-weight vertices can be outside the valid chart at a triangle rim.
        points = np.stack((self.xyz[row, col], self.xyz[row + 1, col + 1],
                           self.xyz[row + (v > u), col + (u > v)]), axis=1)
        weights = np.column_stack((1 - np.maximum(u, v), np.minimum(u, v), np.abs(u - v)))
        return np.einsum("ij,ijk->ik", weights, np.where(weights[..., None] > 0, points, 0))

def certified_chart_paths(paths):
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
            yield folder


def open_chart(folder, *, mmap_mode=None):
    valid = np.load(folder / "valid.npy", mmap_mode=mmap_mode)
    xyz = np.load(folder / "xyz.npy", mmap_mode=mmap_mode)
    if xyz.shape != (*valid.shape, 3) or valid.ndim != 2 or valid.dtype != bool:
        raise ValueError(f"Invalid certified chart array shape or mask: {folder}")
    return Chart(xyz, valid, str(folder))


@dataclass(frozen=True)
class ChartSource:
    path: Path
    pixels: int
    bounds: tuple
    z_bounds: tuple | None

    @property
    def name(self):
        return str(self.path)

    def load(self):
        chart = open_chart(self.path)
        chart.z_bounds = self.z_bounds
        return chart


def load_charts(paths):
    """Read the inventory one chart at a time and retain only metadata."""
    windows = {}
    for folder in certified_chart_paths(paths):
        chart = open_chart(folder, mmap_mode="r")
        pixels = int(chart.valid.sum())
        if pixels:
            window = folder.parent.parent
            if window not in windows:
                z_bounds = chart.z_bounds
                windows[window] = tuple(z_bounds) if z_bounds is not None else None
            yield ChartSource(folder, pixels, chart.world_bounds, windows[window])


class RegistrationCharts:
    """Keep decoded arrays and stride-four samples within one host budget."""

    def __init__(self):
        self.charts = OrderedDict()
        self.bytes = 0

    def get(self, source):
        if source.path not in self.charts:
            chart = source.load()
            size = chart.xyz.nbytes + chart.valid.nbytes + sum(a.nbytes for a in chart.samples)
            while self.charts and self.bytes + size > REGISTRATION_CACHE_BYTES:
                _, (_, removed) = self.charts.popitem(last=False)
                self.bytes -= removed
            self.charts[source.path] = chart, size
            self.bytes += size
        self.charts.move_to_end(source.path)
        return self.charts[source.path][0]


class StitchHIP:
    def __init__(self, uv_pitch, max_surface_distance, *, max_gap=0.0):
        self.uv_pitch = uv_pitch
        self.max_surface_distance = max_surface_distance
        self.max_gap = max_gap
        self.search_radius = 2 * max_surface_distance
        self.lib = library("libhip_stitch.so")
        p, i, f = C.c_void_p, C.c_int, C.c_float
        self.lib.stitch_surface_index.argtypes = [p, p, i, i, f, C.POINTER(p)]
        self.lib.stitch_surface_free.argtypes = [p]
        self.lib.stitch_surface_free.restype = None
        self.lib.stitch_surface_query.argtypes = [p, p, i, f, p]
        self.lib.stitch_deduplicate.argtypes = [p, p, p, i, f, p]
        self.lib.stitch_grid.argtypes = [p, p, p, p, i, i, i, f, p, p, p, p]
        self.lib.stitch_clean.argtypes = [p, p, p, p, i, i, f, f, f]
        free, total = C.c_size_t(), C.c_size_t()
        self.lib.hipMemGetInfo.argtypes = [C.POINTER(C.c_size_t)] * 2
        check(self.lib.hipMemGetInfo(C.byref(free), C.byref(total)))
        # Account for temporary radix-sort buffers as well as other processes.
        # Resident indexes are released before merging the selected component.
        self.surface_budget = min(3 * 1024**3, free.value // 4)
        self.surfaces = OrderedDict()
        self.surface_bytes = 0

    def release_surfaces(self):
        while self.surfaces:
            self.evict_surface()

    def evict_surface(self):
        _, (handle, size) = self.surfaces.popitem(last=False)
        self.lib.stitch_surface_free(handle)
        self.surface_bytes -= size

    def match_surface(self, chart, queries):
        if chart.name not in self.surfaces:
            size = 24 * chart.valid.size
            while self.surfaces and self.surface_bytes + size > self.surface_budget:
                self.evict_surface()
            xyz = np.ascontiguousarray(chart.xyz, np.float32)
            mask = np.ascontiguousarray(chart.valid)
            handle = C.c_void_p()
            check(self.lib.stitch_surface_index(
                ptr(xyz), ptr(mask), *mask.shape, self.search_radius + 2 * 1.85, C.byref(handle),
            ))
            self.surfaces[chart.name] = handle, size
            self.surface_bytes += size
        self.surfaces.move_to_end(chart.name)
        handle, _ = self.surfaces[chart.name]
        result = np.empty((len(queries), 7), np.float32)
        check(self.lib.stitch_surface_query(
            handle, ptr(queries), len(queries), self.search_radius, ptr(result),
        ))
        return result

    def vertex_normals(self, chart, ids=None):
        return vertex_normals(chart.xyz, chart.valid, ids, lib=self.lib)

    def deduplicate(self, xyz, owners, clearance):
        retained = np.empty(len(xyz), np.uint8)
        check(self.lib.stitch_deduplicate(
            ptr(xyz), ptr(owners), ptr(clearance), len(xyz), MERGE_RADIUS, ptr(retained),
        ))
        return retained == 1

    def grid(self, uv, xyz, normals, owners, shape):
        uv = np.ascontiguousarray(uv, np.float32)
        xyz = np.ascontiguousarray(xyz, np.float32)
        normals = np.ascontiguousarray(normals, np.float32)
        owners = np.ascontiguousarray(owners, np.int32)
        grid = np.empty((*shape, 3), np.float32)
        directions = np.empty_like(grid)
        valid = np.empty(shape, bool)
        owner = np.empty(shape, np.int32)
        check(self.lib.stitch_grid(
            ptr(uv), ptr(xyz), ptr(normals), ptr(owners), len(uv), *shape,
            SUPPORT_RADIUS / self.uv_pitch, ptr(grid), ptr(directions), ptr(valid), ptr(owner),
        ))
        return grid, directions, valid, owner


def shared_quads(valid):
    return valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]


def overlap_for_pair(a, b, hip, lo, hi, *, stride=4):
    queries = []
    for query, target in ((a, b), (b, a)):
        if stride == 4:
            xyz, _, normal = query.samples
            nearby = ((xyz >= lo) & (xyz <= hi)).all(axis=1)
            xyz, normal = xyz[nearby], normal[nearby]
        else:
            xyz, _, normal = query.sample_vertices(stride, (lo, hi))
        queries.append((xyz, normal, target, len(xyz)))
    if sum(query[-1] for query in queries) < MIN_OVERLAP_MATCHES:
        return None
    distances, alignments, differences, normal_pairs = [], [], [], []
    # Both directions use the closest point on the actual triangles. A bound
    # on the tangent component excludes tangential extrapolation past a rim.
    for direction, (xyz, normal, target, count) in enumerate(queries):
        if not count:
            continue
        result = hip.match_surface(target, np.ascontiguousarray(xyz, np.float32))
        hit = (result[:, 0] <= hip.max_surface_distance) & (result[:, 1] <= 0.75)
        pairs = result[hit]
        distances.append(pairs[:, 0])
        query_normal = normal[hit]
        target_normal = target.tangent_normals(pairs[:, 2:4], pairs[:, 4:7])
        alignments.append(np.clip(np.sum(query_normal * target_normal, axis=1), -1, 1))
        delta = target.surface_points(pairs[:, 2:4]) - xyz[hit]
        differences.append(-delta if direction else delta)
        normal_pairs.append((target_normal, query_normal) if direction else
                            (query_normal, target_normal))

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
    signed_alignment = float(dots[matches].mean())
    na, nb = (np.concatenate(normals)[matches] for normals in zip(*normal_pairs))
    delta = np.concatenate(differences)[matches].ravel().astype(np.float64)
    # Each correspondence contributes three rows to the two-column system.
    # Store its normal equations so registration need not return point clouds.
    design = np.column_stack((-na.ravel(), nb.ravel())).astype(np.float64)
    gram = design.T @ design
    rhs = -(design.T @ delta)
    return dict(matches=count, median_distance_voxels=distance,
                depth_fit=dict(gram=gram.tolist(), rhs=rhs.tolist(), squared_error=float(delta @ delta)),
                mean_normal_alignment=abs(signed_alignment),
                mean_signed_normal_alignment=signed_alignment, normal_polarity=polarity,
                cross_z=a.z_bounds is not None and b.z_bounds is not None
                and a.z_bounds != b.z_bounds)


def audit(chart, uv_pitch):
    result = chart_metrics(chart.xyz, chart.valid, (0.45 * uv_pitch, 1.85 * uv_pitch))
    if (not result["unit_spacing_pass"] or not result["positive_local_jacobian"]
            or ndi.label(chart.valid)[1] != 1):
        return None
    return {name: result[name] for name in ("valid_quads", "spacing_min", "spacing_max",
                                           "positive_local_jacobian", "maximum_abs_uv_cosine")}


def metric_violations(chart, max_cosine, uv_pitch, *, orientation_only=False):
    min_spacing, max_spacing = 0.45 * uv_pitch, 1.85 * uv_pitch
    if min(chart.valid.shape) >= 2 and chart.xyz.dtype == np.float32:
        xyz, valid = np.ascontiguousarray(chart.xyz), np.ascontiguousarray(chart.valid)
        result = np.zeros_like(valid)
        violations = library("libhip_sheet_geometry.so").sheet_chart_violations
        p, i, f = C.c_void_p, C.c_int, C.c_float
        violations.argtypes = [p, p, i, i, f, f, f, i, p]
        check(violations(ptr(xyz), ptr(valid), *valid.shape, min_spacing, max_spacing,
                         max_cosine, orientation_only, ptr(result)))
        return result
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
        bad_u = v[:, :-1] & v[:, 1:] & ((lu < min_spacing) | (lu > max_spacing))
        bad_v = v[:-1] & v[1:] & ((lv < min_spacing) | (lv > max_spacing))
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


def in_bounds(xyz, cfg):
    mask = in_scan_bounds(xyz, cfg)
    if "mesh_z_bounds" in cfg:
        low, high = cfg["mesh_z_bounds"]
        mask &= (xyz[..., 2] >= low) & (xyz[..., 2] <= high)
    return mask


def snap_composite(chart, normals, cfg, cache, hip, *, radius=None, seam_band=None):
    """Search the cached CT profile along each composite vertex's unit normal."""
    if radius is None:
        radius = cfg["profile"]["geometry"]["ridge_search_voxels"]
    usable = (chart.valid & in_bounds(chart.xyz, cfg)
              & (np.linalg.norm(normals, axis=-1) > 0.99))
    original = chart.xyz.copy()
    original_bad = metric_violations(chart, MAX_UV_COSINE, hip.uv_pitch)
    xyz = np.ascontiguousarray(chart.xyz[usable], np.float32)
    reference = np.ascontiguousarray(normals[usable], np.float32)
    flags = np.ascontiguousarray(1 + original_bad[usable], np.uint8)
    if seam_band is not None:
        flags.fill(2)
    shifts = np.empty(len(xyz), np.float32)
    if len(shifts):
        p, i = C.c_void_p, C.c_int
        project = cache.lib.sheet_composite_shifts
        project.argtypes = [p, p, p, p, i, i, p]
        cache.loader.check(project(cache.handle, ptr(xyz), ptr(reference), ptr(flags),
                                   len(shifts), int(2 * radius), ptr(shifts)))
    if seam_band is not None:
        # Average nearby ridge offsets before applying them. Independent ridge
        # choices on adjacent vertices can reintroduce a normal-depth step.
        field = np.zeros_like(chart.valid, dtype=np.float32)
        found = np.zeros_like(chart.valid, dtype=np.float32)
        field[usable] = np.nan_to_num(shifts, nan=0)
        found[usable] = np.isfinite(shifts)
        weight = ndi.gaussian_filter(found, 2, mode="constant")[usable]
        shifts = ndi.gaussian_filter(field, 2, mode="constant")[usable] / np.maximum(weight, 0.35)
        shifts *= 0.25
        # One damped four-neighbor Laplacian step on the proposed surface.
        proposed = original.copy()
        proposed[usable] = xyz + shifts[:, None] * reference
        band = seam_band & usable & (ndi.convolve(chart.valid.astype(np.uint8), RIM, mode="constant") == 4)
        y, x = np.nonzero(band)
        center = proposed[y, x]
        laplacian = ((proposed[y - 1, x] - center) + (proposed[y + 1, x] - center)
                     + (proposed[y, x - 1] - center) + (proposed[y, x + 1] - center)) * 0.25
        correction = np.zeros_like(chart.valid, dtype=np.float32)
        correction[y, x] = 0.5 * np.einsum("ij,ij->i", laplacian, normals[y, x])
        smooth = band[usable]
        shifts[smooth] += correction[usable][smooth]
        np.clip(shifts, -radius, radius, out=shifts)
    rows, cols = np.nonzero(usable)
    hit = np.flatnonzero(np.isfinite(shifts) & (shifts != 0))
    snapped = xyz[hit] + shifts[hit, None] * reference[hit]
    inside = in_bounds(snapped, cfg)
    chart.xyz[rows[hit[inside]], cols[hit[inside]]] = snapped[inside]
    accepted = np.zeros_like(chart.valid)
    accepted[rows[hit[inside]], cols[hit[inside]]] = True

    # Reject ridge switches that would add spacing, shear or fold defects.
    # Re-evaluate after each rollback because incident cells share vertices.
    while True:
        defects = metric_violations(chart, MAX_UV_COSINE, hip.uv_pitch) & ~original_bad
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


def smooth_centerline_depth(depth, supported, valid, radius):
    """Denoise CT ridge shifts without averaging across depth discontinuities."""
    observed = supported & valid & np.isfinite(depth)
    if not observed.any():
        raise WeldedGeometryError("Wide-band CT profile found no papyrus centerline candidates")
    # Fill unsupported vertices from their nearest CT profile candidate. This
    # carries the measured shift through holes instead of biasing it toward 0.
    nearest = ndi.distance_transform_edt(~observed, return_distances=False,
                                         return_indices=True)
    field = np.asarray(depth[tuple(nearest)], np.float32)
    field[observed] = depth[observed]

    # A median pass removes isolated profile maxima while preserving genuine
    # chart-scale depth steps.
    median = ndi.median_filter(field, size=5, mode="nearest")
    field[valid] = median[valid]

    # Small bilateral passes smooth local noise but assign negligible weight
    # across a large normal-depth jump (for example, to a neighboring wrap).
    h, w = valid.shape
    for _ in range(2):
        numerator = field.copy()
        denominator = np.ones_like(field)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if dx == 0 and dy == 0:
                    continue
                y0, y1 = max(0, -dy), min(h, h - dy)
                x0, x1 = max(0, -dx), min(w, w - dx)
                src = field[y0:y1, x0:x1]
                dst = field[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
                pair = valid[y0:y1, x0:x1] & valid[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
                spatial = np.exp(-(dx * dx + dy * dy) / 8.0)
                weight = spatial * np.exp(-0.5 * ((dst - src) / 2.5) ** 2) * pair
                numerator[y0:y1, x0:x1] += weight * dst
                denominator[y0:y1, x0:x1] += weight
        field[valid] = (numerator / denominator)[valid]
    return np.clip(field, -radius, radius)


def wide_band_centerline_lock(chart, normals, cfg, cache, hip, owner=None):
    """Snap the welded sheet to CT-only ridge centers across a wide normal band."""
    radius = cfg["profile"]["geometry"]["centerline_radius_voxels"]
    current_normals = hip.vertex_normals(chart)
    reverse = chart.valid & (np.sum(current_normals * normals, axis=-1) < 0)
    current_normals[reverse] *= -1
    normals[chart.valid] = current_normals[chart.valid]
    usable = (chart.valid & in_bounds(chart.xyz, cfg)
              & (np.linalg.norm(normals, axis=-1) > 0.99))
    rows, cols = np.nonzero(usable)
    points = np.ascontiguousarray(chart.xyz[usable], np.float32)
    reference = np.ascontiguousarray(normals[usable], np.float32)
    shifts = np.full(len(points), np.nan, np.float32)
    if len(points):
        project = cache.lib.sheet_composite_shifts
        p, i = C.c_void_p, C.c_int
        project.argtypes = [p, p, p, p, i, i, p]
        flags = np.full(len(points), 3, np.uint8)
        cache.loader.check(project(cache.handle, ptr(points), ptr(reference), ptr(flags),
                                   len(points), int(2 * radius), ptr(shifts)))
    raw = np.full(chart.valid.shape, np.nan, np.float32)
    supported = np.zeros(chart.valid.shape, bool)
    # Vet the profile peaks against the resident trilinear CT ridge detector
    # within the scan's configured centerline search radius.
    tracked = np.full(len(points), np.nan, np.float32)
    direct_candidates = 0
    for start in range(0, len(points), 131072):
        stop = min(start + 131072, len(points))
        snapped, measured, strength = cache.query(
            points[start:stop], reference[start:stop], radius,
        )
        alignment = np.abs(np.einsum("ij,ij->i", measured, reference[start:stop]))
        delta = snapped - points[start:stop]
        depth = np.einsum("ij,ij->i", delta, reference[start:stop])
        tangent = delta - depth[:, None] * reference[start:stop]
        hit = ((strength > 0) & (alignment >= 0.9)
               & (np.linalg.norm(tangent, axis=1) <= 0.75)
               & (np.abs(depth) <= radius))
        direct_candidates += int(hit.sum())
        tracked[start:stop][hit] = depth[hit]
    # Keep a valid intensity-profile peak as a fallback where the ridge
    # detector has no candidate at this vertex.
    profile_hit = np.isfinite(shifts)
    tracked[~np.isfinite(tracked) & profile_hit] = shifts[~np.isfinite(tracked) & profile_hit]
    raw[rows, cols] = tracked
    supported[rows, cols] = np.isfinite(tracked)
    depth = smooth_centerline_depth(raw, supported, usable, radius)

    smoothing_sigma = 0.0
    if cfg["scan"] == "PHerc0813":
        smoothing_sigma = CENTERLINE_SMOOTHING_VOXELS / hip.uv_pitch
        # Low-pass the proposed centerline in XYZ so the fit removes inherited
        # Stage 3 corrugation as well as noise in the measured ridge offsets.
        # Project the update onto the original normal to preserve UV spacing.
        weight = ndi.gaussian_filter(usable.astype(np.float32), smoothing_sigma,
                                     mode="constant")
        centerline = chart.xyz[usable] + depth[usable, None] * reference
        correction = np.zeros(len(centerline), np.float32)
        field = np.zeros_like(depth)
        for axis in range(3):
            field[usable] = centerline[:, axis]
            smooth = ndi.gaussian_filter(field, smoothing_sigma, mode="constant")
            correction += (smooth[usable] / weight[usable] - points[:, axis]) * reference[:, axis]
        depth[usable] = np.clip(correction, -radius, radius)

    original = chart.xyz.copy()
    baseline_bad = metric_violations(chart, MAX_UV_COSINE, hip.uv_pitch)
    moved = usable & (np.abs(depth) > 1e-4)
    chart.xyz[moved] += depth[moved, None] * normals[moved]
    accepted = moved.copy()
    outside = moved & ~in_bounds(chart.xyz, cfg)
    chart.xyz[outside] = original[outside]
    accepted[outside] = False
    while True:
        defects = metric_violations(chart, MAX_UV_COSINE, hip.uv_pitch) & ~baseline_bad
        if not defects.any():
            break
        rollback = ndi.binary_dilation(defects) & accepted
        if not rollback.any():
            rollback = ndi.maximum_filter(defects, size=19) & accepted
            if not rollback.any():
                break
        chart.xyz[rollback] = original[rollback]
        accepted[rollback] = False

    # Recompute and lightly smooth the exported normal field after displacement.
    tracked_normals = hip.vertex_normals(chart)
    reverse = usable & (np.sum(tracked_normals * normals, axis=-1) < 0)
    tracked_normals[reverse] *= -1
    smoothed = np.stack([ndi.gaussian_filter(tracked_normals[..., axis], 0.75,
                                              mode="nearest") for axis in range(3)], axis=-1)
    length = np.linalg.norm(smoothed, axis=-1, keepdims=True)
    tracked_normals[usable] = smoothed[usable] / np.maximum(length[usable], 1e-8)
    normals[usable] = tracked_normals[usable]
    return dict(vertices=int(usable.sum()), profile_candidates=int(supported.sum()),
                direct_ridge_candidates=direct_candidates,
                moved_vertices=int(accepted.sum()), radius_voxels=radius,
                profile_step_voxels=0.5, smoothing_sigma_uv_pixels=smoothing_sigma,
                median_depth_voxels=float(np.median(depth[usable])),
                p10_depth_voxels=float(np.percentile(depth[usable], 10)),
                p90_depth_voxels=float(np.percentile(depth[usable], 90)),
                std_depth_voxels=float(np.std(depth[usable])),
                positive_jacobian_verified=not bool(
                    (metric_violations(chart, MAX_UV_COSINE, hip.uv_pitch) & ~baseline_bad).any()))


def relax_welded(chart, normals, cfg, relaxer, hip, cache, *, min_retention=MIN_RETENTION):
    proposed, _ = relaxer.relax_chart(
        chart.xyz, normals, chart.valid, cfg, spacing=hip.uv_pitch, welded=True, cache=cache,
    )
    delta = proposed - chart.xyz
    valid = chart.valid
    # Keep the full update unless it introduces defects where the input was
    # sound. Existing defects still receive the full ARAP correction.
    limit = np.ones(valid.shape, np.float32)
    original_bad = metric_violations(chart, MAX_UV_COSINE, hip.uv_pitch)
    candidate = Chart(proposed.copy(order="C"), valid, chart.name)
    for _ in range(12):
        retry = metric_violations(candidate, MAX_UV_COSINE, hip.uv_pitch) & ~original_bad
        retry |= valid & ~in_bounds(candidate.xyz, cfg)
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
            candidate, metrics = clean_weld(candidate, valid, cfg, cache, hip, min_retention=min_retention)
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


def clean_weld(candidate, valid_before, cfg, cache, hip, *, min_retention=MIN_RETENTION):
    before_pixels = int(valid_before.sum())
    mask = np.ascontiguousarray(valid_before & in_bounds(candidate.xyz, cfg))
    fill = np.empty(mask.shape, np.uint8)
    for _ in range(3):
        folds = metric_violations(Chart(candidate.xyz, mask, candidate.name), MAX_UV_COSINE, hip.uv_pitch,
                                  orientation_only=True)
        check(hip.lib.stitch_clean(ptr(candidate.xyz), ptr(mask), ptr(folds), ptr(fill),
                                   *mask.shape, MAX_UV_COSINE, 0.45 * hip.uv_pitch, 1.85 * hip.uv_pitch))
        mask = largest_surface(mask)
        candidate.valid = mask
        metrics = audit(candidate, hip.uv_pitch)
        if metrics is not None and metrics["maximum_abs_uv_cosine"] <= MAX_UV_COSINE:
            break

    # A defective articulation can survive HIP's connectivity-preserving
    # pruning. Drop unresolved cells and certify the largest remaining mesh.
    while metrics is None or metrics["maximum_abs_uv_cosine"] > MAX_UV_COSINE:
        unresolved = metric_violations(candidate, MAX_UV_COSINE, hip.uv_pitch)
        if not unresolved.any():
            break
        mask = largest_surface(mask & ~unresolved)
        candidate.valid = mask
        metrics = audit(candidate, hip.uv_pitch)

    # Recheck the four-connected rim after removing any source fragments.
    rows, cols = np.nonzero(
        (fill > 0) & (ndi.convolve(mask.astype(np.uint8), RIM, mode="constant") == 4)
    )
    # Verify the proposal against CT while keeping its geometry-tested XYZ.
    points = candidate.xyz[rows, cols]
    left, right = candidate.xyz[rows, cols - 1], candidate.xyz[rows, cols + 1]
    up, down = candidate.xyz[rows - 1, cols], candidate.xyz[rows + 1, cols]
    reference = unit(np.cross(right - left, down - up))
    snapped, measured, strength = cache.query(points, reference, 0.75)
    supported = ((strength > 0) & ((measured * reference).sum(axis=1) >= 0.9)
                 & (np.linalg.norm(snapped - points, axis=1) <= 0.75)
                 & in_bounds(points, cfg))
    pruned = before_pixels - int(mask.sum())
    mask[rows[supported], cols[supported]] = True
    metrics = audit(candidate, hip.uv_pitch)
    if (metrics is None or metrics["maximum_abs_uv_cosine"] > MAX_UV_COSINE
            or ndi.label(shared_quads(mask))[1] != 1) and supported.any():
        mask[rows[supported], cols[supported]] = False
        supported[:] = False
        metrics = audit(candidate, hip.uv_pitch)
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
    if retention < min_retention:
        raise WeldedGeometryError(
            f"Post-ARAP cleanup retained {retention:.2%} of the projected union mask "
            f"({after_pixels}/{before_pixels}, required {min_retention:.0%})",
            cleanup=cleanup,
        )
    rows, cols = rows[supported], cols[supported]
    quads = sum(int(mask[rows + dy, cols + dx].sum())
                for dy in (-1, 1) for dx in (-1, 1))
    metrics.update(pruned_vertices=pruned, mask_retention=retention,
                   valid_before=before_pixels, valid_after=after_pixels, min_mask_retention=min_retention,
                   interior_fill=dict(holes=len(rows), quads=quads))
    return candidate, metrics


def direct_ridge_support(chart, normals, cache, *, support_mask=None):
    """Recheck final vertex positions in bounded batches against native CT."""
    points = chart.xyz[chart.valid]
    references = normals[chart.valid]
    supported = 0
    hits_by_vertex = np.empty(len(points), bool) if support_mask is not None else None
    for start in range(0, len(points), 131072):
        xyz = points[start:start + 131072]
        reference = references[start:start + 131072]
        # Measure the CT normal without the tracker's reference-angle clamp.
        snapped, measured, strength = cache.query(xyz, np.zeros_like(xyz), 0.75)
        alignment = np.abs(np.einsum("ij,ij->i", measured, reference))
        hits = ((strength > 0) & (alignment >= 0.9)
                & (np.linalg.norm(snapped - xyz, axis=1) <= 0.75))
        supported += int(hits.sum())
        if hits_by_vertex is not None:
            hits_by_vertex[start:start + len(hits)] = hits
    if support_mask is not None:
        support_mask[chart.valid] = hits_by_vertex
    return dict(vertices=supported, total_vertices=len(points),
                fraction=supported / len(points), tolerance_voxels=0.75,
                minimum_normal_alignment=0.9)


def physical_spans(chart, voxel_mm):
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
        spans.append(longest * voxel_mm)
    return spans


def export_obj(path, chart, normals, scan, *, reverse_winding=False):
    h, w = chart.valid.shape
    indices = np.zeros(chart.valid.shape, np.int32)
    indices[chart.valid] = np.arange(1, chart.valid.sum() + 1, dtype=np.int32)
    with path.open("w") as obj:
        obj.write(f"# {scan} native XYZ, UV aligned with surface_volume TIFFs\n")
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
            if reverse_winding:
                triangles = triangles[:, ::-1]
            np.savetxt(obj, np.repeat(triangles, 3, axis=1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")


def boundary_gap(a, b, rims, hip, lo, hi):
    """Find paired tangent rims with a signed normal and XYZ gap limit."""
    boundaries = []
    for chart in (a, b):
        if chart.name not in rims:
            rim = chart.valid & ~ndi.binary_erosion(chart.valid)
            ids = np.flatnonzero(rim).astype(np.int32)
            # Borrow the tangent of the nearby interior where a complete
            # multi-voxel stencil exists.
            normals = hip.vertex_normals(chart, ids)
            samples, _, tangents = chart.samples
            points = chart.xyz[rim]
            if len(samples):
                distance, index = cKDTree(samples).query(points, distance_upper_bound=4)
                nearby = np.isfinite(distance)
                normals[nearby] = tangents[index[nearby]]
            rims[chart.name] = points, normals
        xyz, normals = rims[chart.name]
        keep = ((xyz >= lo) & (xyz <= hi)).all(axis=1)
        boundaries.append((xyz[keep], normals[keep]))
    (left, nl), (right, nr) = boundaries
    if min(len(left), len(right)) < MIN_GAP_MATCHES:
        return None
    # The closest rim point may be outside the normal corridor. Compare all
    # nearby candidates before selecting the closest compatible match.
    pairs = cKDTree(left).sparse_distance_matrix(cKDTree(right), hip.max_gap,
                                                 output_type="ndarray")
    i, j, distance = pairs["i"], pairs["j"], pairs["v"]
    gap = right[j] - left[i]
    dots = np.sum(nl[i] * nr[j], axis=1)
    tangent = ((np.abs(np.sum(nl[i] * gap, axis=1)) <= hip.max_surface_distance)
               & (np.abs(np.sum(nr[j] * gap, axis=1)) <= hip.max_surface_distance))
    best = None
    for polarity in (1, -1):
        compatible = np.flatnonzero(tangent & (polarity * dots >= MIN_NORMAL_ALIGNMENT))
        ranked = compatible[np.argsort(distance[compatible], kind="stable")]
        _, first = np.unique(i[ranked], return_index=True)
        hits = ranked[first]
        count = min(len(hits), len(np.unique(j[hits])))
        if count < MIN_GAP_MATCHES:
            continue
        distances = distance[hits]
        evidence = dict(matches=count, median_distance_voxels=float(np.median(distances)),
                        max_distance_voxels=float(distances.max()),
                        min_normal_dot=float((polarity * dots[hits]).min()),
                        mean_signed_normal_alignment=float(dots[hits].mean()),
                        normal_polarity=polarity, cross_z=a.z_bounds != b.z_bounds,
                        joins=(left[i[hits]], right[j[hits]], nl[i[hits]], nr[j[hits]]))
        if best is None or count > best["matches"]:
            best = evidence
    return best

def registration_buckets(bounds, margin):
    """Yield each intersecting pair in its first shared spatial bucket."""
    low, high = bounds[:, 0], bounds[:, 1]
    first = np.floor((low - margin) / REGISTRATION_BUCKET_VOXELS).astype(int)
    last = np.floor((high + margin) / REGISTRATION_BUCKET_VOXELS).astype(int)
    buckets = defaultdict(list)
    for i, (start, stop) in enumerate(zip(first, last)):
        for cell in product(*(range(a, b + 1) for a, b in zip(start, stop))):
            buckets[cell].append(i)

    for cell, indices in sorted(buckets.items()):
        if len(indices) > 1:
            yield cell, np.asarray(indices), first


def bucket_pairs(bounds, margin, cell, indices, first):
    low, high = bounds[:, 0], bounds[:, 1]
    for position, i in enumerate(indices[:-1]):
        others = indices[position + 1:]
        left = np.maximum(low[i], low[others]) - margin
        right = np.minimum(high[i], high[others]) + margin
        owned = (np.maximum(first[i], first[others]) == cell).all(axis=1)
        for k in np.flatnonzero(owned & (left <= right).all(axis=1)):
            yield int(i), int(others[k]), left[k], right[k]


def connected_groups(charts, hip, *, dense_retry=False):
    """Build connected components without retaining all source geometry."""
    neighbors = [[] for _ in charts]
    edges = []
    if not charts:
        return [], [], [], np.empty((0, 2, 3))
    bounds = np.asarray([chart.bounds for chart in charts])
    checked = 0
    for number, bucket in enumerate(registration_buckets(bounds, hip.search_radius), 1):
        cache = RegistrationCharts()
        try:
            for i, j, lo, hi in bucket_pairs(bounds, hip.search_radius, *bucket):
                a, b = cache.get(charts[i]), cache.get(charts[j])
                evidence = overlap_for_pair(a, b, hip, lo, hi)
                if evidence is None and dense_retry:
                    evidence = overlap_for_pair(a, b, hip, lo, hi, stride=1)
                checked += 1
                if evidence is not None:
                    neighbors[i].append(j)
                    neighbors[j].append(i)
                    edges.append((i, j, evidence))
        finally:
            hip.release_surfaces()
        if number % 100 == 0:
            print(f"Registration: {number:,} buckets, {checked:,} candidate pairs, "
                  f"{len(edges):,} overlaps", flush=True)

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
    if hip.max_gap <= 0:
        return overlap_groups, edges, overlap_groups, bounds
    membership = {}
    for group in overlap_groups:
        membership.update((i, group[0]) for i in group)
    gaps = []
    for bucket in registration_buckets(bounds, hip.max_gap):
        cache = RegistrationCharts()
        rims = {}
        try:
            for i, j, lo, hi in bucket_pairs(bounds, hip.max_gap, *bucket):
                separation = np.maximum(lo - hi + 2 * hip.max_gap, 0)
                if membership[i] != membership[j] and np.dot(separation, separation) <= hip.max_gap**2:
                    a, b = cache.get(charts[i]), cache.get(charts[j])
                    evidence = boundary_gap(a, b, rims, hip, lo, hi)
                    if evidence is not None:
                        gaps.append((i, j, evidence))
        finally:
            hip.release_surfaces()
    for i, j, evidence in gaps:
        neighbors[i].append(j)
        neighbors[j].append(i)
    groups = components()
    edges.extend(gaps)
    return groups, edges, overlap_groups, bounds


def register_charts(charts, max_surface_distance, max_gap, dense_retry, result):
    with result:
        hip = StitchHIP(1.0, max_surface_distance, max_gap=max_gap)
        result.send(connected_groups(charts, hip, dense_retry=dense_retry))


def registration_graph(charts, max_surface_distance, *, max_gap=0.0, dense_retry=False):
    """Run registration in its own HIP context and return the registration evidence."""
    context = get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    worker = context.Process(target=register_charts, args=(charts, max_surface_distance, max_gap, dense_retry, send))
    with receive, send:
        worker.start()
        send.close()
        try:
            return receive.recv()
        except EOFError as error:
            raise RuntimeError("Chart registration worker exited without a graph") from error
        finally:
            worker.join()


def component_polarities(group, edges):
    """Build a maximum-confidence tree, then propagate its signs by BFS."""
    neighbors = {i: [] for i in group}
    parents = {i: i for i in group}

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def confidence(edge):
        i, j, evidence = edge
        return ("joins" in evidence, -evidence["matches"],
                -abs(evidence["mean_signed_normal_alignment"]),
                evidence["median_distance_voxels"], i, j)

    candidates = [(i, j, evidence) for i, j, evidence in edges
                  if i in parents and j in parents]
    for i, j, evidence in sorted(candidates, key=confidence):
        a, b = root(i), root(j)
        if a != b:
            parents[b] = a
            sign = evidence["normal_polarity"]
            neighbors[i].append((j, sign))
            neighbors[j].append((i, sign))

    order = [group[0]]
    signs = {order[0]: 1}
    for i in order:
        for j, sign in neighbors[i]:
            if j not in signs:
                signs[j] = signs[i] * sign
                order.append(j)

    accepted, conflicts = [], []
    for i, j, evidence in candidates:
        target = accepted if signs[i] * signs[j] == evidence["normal_polarity"] else conflicts
        target.append((i, j, evidence))
    return signs, accepted, conflicts


def align_normal_depths(group, edges, signs):
    """Solve the joint XYZ least squares in a common normal polarity."""
    indices = {chart: index for index, chart in enumerate(group)}
    rows, columns, entries = [], [], []
    rhs = np.zeros(len(group))
    squared_error, matches = 0.0, 0
    for i, j, evidence in edges:
        if "depth_fit" not in evidence:
            continue
        ids = [indices[i], indices[j]]
        polarity = np.array([signs[i], signs[j]])
        fit = evidence["depth_fit"]
        rows.extend(np.repeat(ids, 2))
        columns.extend(np.tile(ids, 2))
        entries.extend((np.asarray(fit["gram"]) * np.outer(polarity, polarity)).ravel())
        rhs[ids] += np.asarray(fit["rhs"]) * polarity
        squared_error += fit["squared_error"]
        matches += evidence["matches"]
    # The pseudoinverse takes the minimum-norm solution for parallel normals
    # and leaves charts without overlap constraints at their original depth.
    gram = coo_matrix((entries, (rows, columns)), shape=(len(group), len(group))).tocsr()
    if len(group) <= 256:
        offsets = np.linalg.lstsq(gram.toarray(), rhs, rcond=1e-10)[0]
    else:
        offsets = lsmr(gram, rhs, atol=1e-10, btol=1e-10)[0]
    stats = dict(matches=matches)
    if matches:
        remaining = squared_error + offsets @ gram @ offsets - 2 * offsets @ rhs
        stats.update(rms_before_voxels=float(np.sqrt(squared_error / matches)),
                     rms_after_voxels=float(np.sqrt(max(0, remaining) / matches)))
    return dict(zip(group, offsets)), stats


def merge_component(group, charts, signs, edges, offsets, hip):
    """Keep the most interior sample in each cross-chart XYZ neighborhood."""
    counts = [charts[i].pixels for i in group]
    ends = np.cumsum(counts)
    starts = ends[:-1]
    xyz = np.empty((ends[-1], 3), np.float32)
    unit_normals = np.empty_like(xyz)
    owners = np.repeat(np.asarray(group, np.int32), counts)
    clearance = np.empty(len(xyz), np.int32) if len(group) > 1 else None
    for i, start, stop in zip(group, [0, *starts], ends):
        chart = charts[i].load()
        points = chart.xyz[chart.valid]
        ids = np.flatnonzero(chart.valid).astype(np.int32)
        normal = hip.vertex_normals(chart, ids) * signs[i]
        xyz[start:stop] = points + np.float32(offsets[i]) * normal
        unit_normals[start:stop] = normal
        if clearance is not None:
            distance = ndi.distance_transform_edt(np.pad(chart.valid, 1))[1:-1, 1:-1]
            # Squared EDT distances are integers. Preserve exact clearance ties.
            clearance[start:stop] = np.rint(distance[chart.valid]**2).astype(np.int32)
    if clearance is not None:
        retained = hip.deduplicate(xyz, owners, clearance)
        xyz, unit_normals, owners = xyz[retained], unit_normals[retained], owners[retained]
    else:
        retained = np.ones(len(xyz), bool)
    keep = np.split(retained, starts)
    placements = [
        dict(patch=charts[i].name, normal_polarity=signs[i],
             normal_depth_offset_voxels=float(offsets[i]), source_samples=len(mask),
             merged_samples=int(mask.sum()))
        for i, mask in zip(group, keep)
    ]
    bridges = []
    for i, j, evidence in edges:
        if i not in signs or j not in signs or "joins" not in evidence:
            continue
        a, b, na, nb = evidence["joins"]
        first, last = na * signs[i], nb * signs[j]
        a = a + np.float32(offsets[i]) * first
        b = b + np.float32(offsets[j]) * last
        # Add interior support at no more than one native voxel per step.
        # Synthetic support carries no source ownership.
        intervals = np.ceil(np.linalg.norm(b - a, axis=1)).astype(np.intp)
        step, pair = np.nonzero(np.arange(1, intervals.max())[:, None] < intervals)
        weights = ((step + 1) / intervals[pair]).astype(np.float32)[:, None]
        points = a[pair] + weights * (b[pair] - a[pair])
        normals = first[pair] + weights * (last[pair] - first[pair])
        bridges.append((points, normals))
    if bridges:
        xyz = np.concatenate([xyz, *(points for points, _ in bridges)])
        unit_normals = np.concatenate([unit_normals, *(n for _, n in bridges)])
        owners = np.pad(owners, (0, len(xyz) - len(owners)), constant_values=-1)
    return xyz, unit_normals, owners, placements


def surface_coordinates(xyz, normals, uv_pitch):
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
        if circle[2] > 0 and np.abs(radial_dot).mean() > np.abs(planar_dot).mean() - 0.02:
            all_radial = centered @ transverse - circle[:2]
            angle = np.arctan2(all_radial[:, 1], all_radial[:, 0])
            ordered = np.sort(angle)
            gaps = np.diff(np.r_[ordered, ordered[0] + 2 * np.pi])
            gap = gaps.argmax()
            if gaps[gap] * circle[2] > 2 * uv_pitch:
                cut = ordered[gap] + gaps[gap] / 2
                arc = ((angle - cut) % (2 * np.pi) - np.pi) * circle[2]
                if radial_dot.mean() < 0:
                    arc = -arc
                return np.column_stack((arc, centered @ axial)), "cylindrical"
    return centered @ np.column_stack((planar_u, axial)), "pca"


class ReferenceUV:
    """Map native CT points into the text frame of a tifxyz carrier."""

    def __init__(self, directory, *, flip_v=False):
        meta = json.loads((directory / "meta.json").read_text())
        xyz = np.stack([tifffile.imread(directory / f"{axis}.tif") for axis in "xyz"], axis=-1)
        valid = np.isfinite(xyz).all(axis=-1) & (xyz >= 0).all(axis=-1)
        interior = ndi.binary_erosion(valid, structure=RIM)
        y, x = np.nonzero(interior)
        scale = np.asarray(meta["scale"], np.float64)
        if not len(x) or scale.shape != (2,) or not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("Reference UV requires a valid tifxyz carrier with positive scale")
        self.xyz = xyz[y, x]
        self.uv = np.column_stack((x, y)) / scale
        du = (xyz[y, x + 1] - xyz[y, x - 1]) * (0.5 * scale[0])
        dv = (xyz[y + 1, x] - xyz[y - 1, x]) * (0.5 * scale[1])
        frame = np.stack((du, dv), axis=-1)
        self.inverse = np.linalg.pinv(frame)
        self.normals = np.cross(du, dv)
        if flip_v:
            self.uv[:, 1] *= -1
            self.inverse[:, 1] *= -1
        self.tree = cKDTree(self.xyz)

    def coordinates(self, xyz):
        uv = np.empty((len(xyz), 2), np.float64)
        for start in range(0, len(xyz), 262144):
            batch = slice(start, start + 262144)
            _, index = self.tree.query(xyz[batch], workers=4)
            delta = xyz[batch] - self.xyz[index]
            uv[batch] = self.uv[index] + np.einsum("nij,nj->ni", self.inverse[index], delta)
        return uv

    def polarity(self, chart):
        xyz, _, normals = chart.samples
        _, index = self.tree.query(xyz)
        return 1 if np.median(np.einsum("ij,ij->i", normals, self.normals[index])) >= 0 else -1


def grid_surface(xyz, normals, owners, hip, voxel_mm, *, target_size=(0, 0), reference_uv=None):
    """Fit one smooth XYZ field and sample it over the merged cloud's support."""
    start = perf_counter()
    if reference_uv is None:
        uv, parameterization = surface_coordinates(xyz, normals, hip.uv_pitch)
    else:
        uv, parameterization = reference_uv.coordinates(xyz), "reference_tifxyz"
    low = np.floor(uv.min(axis=0) / hip.uv_pitch).astype(int)
    high = np.ceil(uv.max(axis=0) / hip.uv_pitch).astype(int)
    uv = uv / hip.uv_pitch - low
    shape = tuple((high - low + 1)[::-1])
    upper_spans = (np.array(shape[::-1]) - 1) * 1.85 * hip.uv_pitch * voxel_mm
    if np.any(upper_spans < target_size):
        raise WeldedGeometryError(
            f"Reparameterized canvas span upper bounds are "
            f"{upper_spans[0]:.3f} × {upper_spans[1]:.3f} mm"
        )
    projection_seconds = perf_counter() - start
    start = perf_counter()
    xyz_grid, normal_grid, valid, owner = hip.grid(uv, xyz, normals, owners, shape)
    grid_seconds = perf_counter() - start
    print(f"Projected {len(xyz)} samples onto {shape} in {projection_seconds:.9f} s, "
          f"HIP grid {grid_seconds:.9f} s", flush=True)
    if not shared_quads(valid).any():
        raise WeldedGeometryError("Merged component has no supported UV quads")
    return Chart(xyz_grid, valid, "connected_sheet"), normal_grid, owner, low.tolist(), parameterization, dict(
        projection=projection_seconds, hip_grid=grid_seconds,
    )


def ownership_steps(chart, owner, normals=None, seam=None):
    """Measure spacing across source labels on the shared XYZ field."""
    steps = []
    depth = []
    for axis in (0, 1):
        xyz, valid, labels = (np.swapaxes(array, 0, axis) for array in (chart.xyz, chart.valid, owner))
        edges = valid[:, :-1] & valid[:, 1:] & (labels[:, :-1] != labels[:, 1:])
        edges &= (labels[:, :-1] >= 0) & (labels[:, 1:] >= 0)
        delta = xyz[:, 1:][edges] - xyz[:, :-1][edges]
        steps.append(np.linalg.norm(delta, axis=1))
        if seam is not None:
            boundary = np.swapaxes(seam, 0, axis)
            boundary[:, :-1] |= edges
            boundary[:, 1:] |= edges
        if normals is not None:
            normal = np.swapaxes(normals, 0, axis)
            normal = normal[:, :-1][edges] + normal[:, 1:][edges]
            unit = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
            depth.append(np.abs(np.einsum("ij,ij->i", delta, unit)))
    steps = np.concatenate(steps)
    if not len(steps):
        return dict(edges=0)
    stats = dict(edges=len(steps), median_voxels=float(np.median(steps)),
                 p95_voxels=float(np.percentile(steps, 95)), maximum_voxels=float(steps.max()))
    if depth:
        stats["normal_step_p95_voxels"] = float(np.percentile(np.concatenate(depth), 95))
    return stats


def polish_welded(chart, normals, owner, cfg, cache, hip):
    seam = np.zeros_like(chart.valid)
    before = ownership_steps(chart, owner, normals, seam)
    band = ndi.binary_dilation(seam, iterations=2)
    candidate = Chart(chart.xyz.copy(), chart.valid, chart.name)
    moved = snap_composite(candidate, normals, cfg, cache, hip, radius=POLISH_RADIUS, seam_band=band)
    metrics = audit(candidate, hip.uv_pitch)
    if metrics is None or metrics["maximum_abs_uv_cosine"] > MAX_UV_COSINE:
        candidate, metrics, moved = chart, {}, 0
    return candidate, metrics, dict(
        accepted_vertices=moved, search_radius_voxels=POLISH_RADIUS,
        seam_band_vertices=int((band & chart.valid).sum()), before=before,
        after=ownership_steps(candidate, owner, normals),
    )


def main():
    stage_start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--patch-dir", type=Path, action="append", default=[],
                        help="Additional pipeline run or certified sheet directory (repeatable)")
    parser.add_argument("--require-full-sheet", action="store_true",
                        help="Enforce the configured continuous arc minimum on each UV axis")
    parser.add_argument("--explicit-patches", action="store_true",
                        help="Load only the supplied patch directories, or the output directory's cached patches")
    parser.add_argument("--reference-uv", type=Path,
                        help="Orient the welded surface in a tifxyz carrier's UV frame")
    parser.add_argument("--flip-reference-v", action="store_true",
                        help="Reverse the reference's display rows while preserving normal polarity")
    parser.add_argument("--skip-ink-inference", "--skip-inference", action="store_true",
                        help="Export the mesh and sampled stack for a separate Stage 4 run")
    parser.add_argument("--skip-obj", action="store_true",
                        help="Keep the chart arrays and sampled stack for a separate mesh export")
    args = parser.parse_args()
    ensure_environment()
    out = args.output_dir.resolve()
    for path in args.patch_dir:
        if not ((path / "geometry_certificate.json").is_file()
                or (path / "surfaces").is_dir() or (path / "patches").is_dir()
                or any(path.glob("*/03_report.json"))):
            parser.error(f"Expected a pipeline run or certified sheet directory: {path}")
    patch_dirs = args.patch_dir if args.explicit_patches else [out, *args.patch_dir]
    if args.explicit_patches and not patch_dirs:
        patch_dirs = [out / "patches"]
    charts = list(load_charts(patch_dirs))
    print(f"Inventoried {len(charts):,} certified charts", flush=True)
    cfg = configuration(out)
    reference_dir = args.reference_uv or cfg.get("reference_uv")
    flip_reference_v = args.flip_reference_v or cfg.get("flip_reference_v", False)
    if flip_reference_v and not reference_dir:
        parser.error("--flip-reference-v requires --reference-uv")
    reference_uv = ReferenceUV(Path(reference_dir), flip_v=flip_reference_v) if reference_dir else None
    scan = cfg.get("scan", "PHerc1667")
    for chart_run in sorted({chart.path.parent.parent for chart in charts}):
        chart_scan = (configuration(chart_run).get("scan", "PHerc1667")
                      if (chart_run / "run_config.json").is_file() else "PHerc1667")
        if chart_scan != scan:
            raise ValueError(f"Cannot weld {chart_scan} geometry into {scan}: {chart_run}")
    support_threshold = cfg.get("min_ridge_support", MIN_RIDGE_SUPPORT)
    if not 0 <= support_threshold <= 1:
        raise ValueError("min_ridge_support must be in [0, 1]")
    support_threshold = support_threshold or MIN_RIDGE_SUPPORT
    retention_floor = PHERC0813_MIN_RETENTION if scan == "PHerc0813" else MIN_RETENTION
    min_retention = cfg.get("min_mask_retention", retention_floor)
    if not 0 <= min_retention <= 1:
        raise ValueError("min_mask_retention must be in [0, 1]")
    if scan == "PHerc0813":
        support_threshold = max(support_threshold, 0.15)
    target_span = cfg.get("min_sheet_span_mm", FULL_SHEET_SPAN_MM)
    target_size = cfg.get("min_sheet_size_mm", (target_span, target_span))
    voxel_mm = native_pitch_um(cfg) / 1000
    uv_pitch = assembly_pitch_voxels(cfg)
    reader = open_native_ct(cfg)
    if reader.native_z_stop is not None:
        for source in charts:
            reader.check_xyz_z(np.load(source.path / "xyz.npy", mmap_mode="r"))
    relaxer = Relaxer(reader, cfg["fit_iterations"])
    reports = []
    rejected = []
    max_surface_distance = cfg["profile"]["geometry"]["max_surface_distance_voxels"]
    max_gap = MAX_GAP if scan == "PHerc0813" else 0.0
    if cfg.get("overlap_only"):
        max_gap = 0.0
    if scan == "PHerc0813" and max_surface_distance == 1.0:
        # Upgrade the legacy Stage 5 tolerance in cached Stage 3 run snapshots.
        max_surface_distance = resolve_profile(scan)["geometry"]["max_surface_distance_voxels"]
    diagnostics = dict(min_overlap_matches=MIN_OVERLAP_MATCHES,
                       max_match_distance_voxels=max_surface_distance,
                       min_abs_normal_alignment=MIN_NORMAL_ALIGNMENT,
                       max_gap_voxels=max_gap, min_gap_normal_dot=MIN_NORMAL_ALIGNMENT)

    phase_start = perf_counter()
    dense_retry = scan == "PHerc0813"
    diagnostics["overlap_retry_stride"] = 1 if dense_retry else None
    groups, edges, overlap_groups, bounds = registration_graph(
        charts, max_surface_distance, max_gap=max_gap, dense_retry=dense_retry,
    )
    registration_seconds = perf_counter() - phase_start
    hip = StitchHIP(uv_pitch, max_surface_distance, max_gap=max_gap)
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
             source_pixels=sum(charts[i].pixels for i in group))
        for group in groups
    ]
    overlap_edges = [(i, j, data) for i, j, data in edges if "joins" not in data]
    candidates = [(group, diagnostic, edges)
                  for group, diagnostic in zip(groups, diagnostics["components"])]
    combined = {frozenset(group) for group in groups}
    for group in sorted(overlap_groups, key=len, reverse=True):
        if frozenset(group) not in combined:
            diagnostic = dict(patches=[charts[i].name for i in group], overlap_only=True,
                              source_pixels=sum(charts[i].pixels for i in group))
            candidates.append((group, diagnostic, overlap_edges))
            diagnostics["components"].append(diagnostic)
    # Give welded PHerc0813 components the export slots before single charts.
    # Within each class, process the largest projected source support first.
    candidates.sort(key=lambda item: (
        scan == "PHerc0813" and len(item[0]) == 1, -item[1]["source_pixels"],
    ))
    diagnostics["components"] = [diagnostic for _, diagnostic, _ in candidates]
    accepted_assemblies = []
    max_assemblies = 1 if is_pherc0306b(cfg) else MAX_ASSEMBLIES
    for group, diagnostic, component_edges in candidates:
        if len(accepted_assemblies) == max_assemblies:
            diagnostic["skipped"] = "The export limit was reached by earlier components"
            continue
        candidate_start = perf_counter()
        try:
            if args.require_full_sheet:
                # Both projections use a linear axial coordinate, including
                # for rim samples interpolated inside these XYZ bounds.
                box = bounds[group]
                diameter = np.linalg.norm(box[:, 1].max(axis=0) - box[:, 0].min(axis=0))
                max_span = (diameter + 2 * uv_pitch) * 1.85 * voxel_mm
                if max_span < max(target_size):
                    diagnostic["axial_span_upper_bound_mm"] = max_span
                    raise WeldedGeometryError(
                        f"Chart bounds limit the axial span to {max_span:.3f} mm"
                    )
            print(f"Merging component of {len(group)} charts", flush=True)
            phase_start = perf_counter()
            signs, accepted, conflicts = component_polarities(group, component_edges)
            if reference_uv is not None:
                polarity = reference_uv.polarity(charts[group[0]].load())
                signs = {index: sign * polarity for index, sign in signs.items()}
            diagnostic["dropped_polarity_edges"] = [
                dict(base=charts[i].name, patch=charts[j].name, gap_bridge="joins" in evidence,
                     observed=evidence["normal_polarity"], assigned=signs[i] * signs[j])
                for i, j, evidence in conflicts
            ]
            timings = diagnostic["wall_seconds_by_phase"] = dict(polarity=perf_counter() - phase_start)
            print(f"Dropped {len(conflicts)} conflicting cycle edges", flush=True)
            phase_start = perf_counter()
            offsets, diagnostic["normal_depth_alignment"] = align_normal_depths(group, accepted, signs)
            timings["normal_depth_alignment"] = perf_counter() - phase_start
            phase_start = perf_counter()
            xyz, cloud_normals, sources, placements = merge_component(
                group, charts, signs, accepted, offsets, hip,
            )
            timings["merge"] = perf_counter() - phase_start
            print(f"Merged {len(xyz)} samples in {timings['merge']:.9f} s", flush=True)
            chart, normals, owner, origin, parameterization, grid_timings = grid_surface(
                xyz, cloud_normals, sources, hip, voxel_mm,
                target_size=target_size if args.require_full_sheet else (0, 0),
                reference_uv=reference_uv,
            )
            reader.check_xyz_z(chart.xyz)
            timings.update(grid_timings)
            merged_samples = len(xyz)
            del xyz, cloud_normals, sources
            projected_pixels = int(chart.valid.sum())
            diagnostic.update(canvas_origin_uv=origin, projected_uv_shape=list(chart.valid.shape),
                              projected_valid_pixels=projected_pixels,
                              parameterization=parameterization, merged_samples=merged_samples)
            spans = physical_spans(chart, voxel_mm)
            diagnostic.update(projected_width_mm=spans[0], projected_height_mm=spans[1])
            print(f"Component of {len(group)} charts on {chart.valid.shape}, "
                  f"{merged_samples} merged samples and {projected_pixels} grid vertices", flush=True)
            with relaxer.ct_cache(cfg) as cache:
                phase_start = perf_counter()
                ridge_vertices = snap_composite(chart, normals, cfg, cache, hip)
                timings["ct_snap"] = perf_counter() - phase_start
                diagnostic["ridge_vertices"] = ridge_vertices
                if len(group) > 1:
                    diagnostic["pre_arap_source_boundary_steps"] = ownership_steps(chart, owner)
                print(f"Pre-ARAP CT ridge support: {ridge_vertices}/{projected_pixels}", flush=True)
                phase_start = perf_counter()
                try:
                    chart, metrics = relax_welded(
                        chart, normals, cfg, relaxer, hip, cache, min_retention=min_retention,
                    )
                finally:
                    timings["arap_and_cleanup"] = perf_counter() - phase_start
                if len(group) > 1:
                    phase_start = perf_counter()
                    region = crop_region(chart.valid)
                    chart = Chart(np.ascontiguousarray(chart.xyz[region]), chart.valid[region], chart.name)
                    owner, normals = owner[region], normals[region]
                    polish_normals = hip.vertex_normals(chart)
                    chart, polished, diagnostic["post_arap_ridge_polish"] = polish_welded(
                        chart, polish_normals, owner, cfg, cache, hip,
                    )
                    metrics.update(polished)
                    timings["post_arap_ridge_polish"] = perf_counter() - phase_start
                phase_start = perf_counter()
                diagnostic["wide_band_centerline_lock"] = wide_band_centerline_lock(
                    chart, normals, cfg, cache, hip, owner,
                )
                timings["wide_band_centerline_lock"] = perf_counter() - phase_start
            region = crop_region(chart.valid)
            chart = Chart(chart.xyz[region], chart.valid[region], chart.name)
            if len(group) > 1:
                diagnostic["final_source_boundary_steps"] = ownership_steps(
                    chart, owner[region], normals[region],
                )
            retained = np.bincount(owner[region][chart.valid] + 1, minlength=len(charts) + 1)
            for i, placement in zip(group, placements):
                placement["retained_source_pixels"] = int(retained[i + 1])
            spans = physical_spans(chart, voxel_mm)
            target = all(actual >= required for actual, required in zip(spans, target_size))
            pixels = int(chart.valid.sum())
            diagnostic.update(retained_pixels=pixels, final_uv_shape=list(chart.valid.shape),
                              chart_width_mm=spans[0], chart_height_mm=spans[1])
            if args.require_full_sheet and not target:
                raise WeldedGeometryError("Assembly falls short of the full-sheet size target")
            reference = normals[region]
            normals = hip.vertex_normals(chart)
            flip = chart.valid & (np.sum(normals * reference, axis=-1) < 0)
            normals[flip] *= -1
            support = None
            support_mask = np.zeros_like(chart.valid) if cfg.get("export_source_owner") else None
            reader.check_xyz_z(chart.xyz)
            if support_threshold:
                with relaxer.ct_cache(cfg) as cache:
                    phase_start = perf_counter()
                    support = direct_ridge_support(chart, normals, cache, support_mask=support_mask)
                    timings["ridge_audit"] = perf_counter() - phase_start
                diagnostic["final_ct_ridge_support"] = support
                print(f"Final CT ridge support: {support['vertices']}/{pixels} "
                      f"({support['fraction']:.2%})", flush=True)
                if support["fraction"] < support_threshold:
                    raise WeldedGeometryError(
                        f"Final CT ridge support {support['fraction']:.2%} "
                        f"is below {support_threshold:.0%}"
                    )
            print(f"Accepted geometry: {spans[0]:.6f} × {spans[1]:.6f} mm, "
                  f"{metrics['mask_retention']:.2%} post-ARAP retention", flush=True)
            accepted_assemblies.append((chart, normals, placements, metrics, spans, target, support,
                                        owner[region] if cfg.get("export_source_owner") else None, support_mask))
            diagnostic["assembly"] = f"assembly_{len(accepted_assemblies):04d}"
        except WeldedGeometryError as error:
            rejection = dict(patches=diagnostic["patches"], reason=str(error))
            if error.cleanup is not None:
                rejection["cleanup_attempts"] = error.cleanup
            rejected.append(rejection)
            print(f"Rejected component: {error}", flush=True)
        finally:
            diagnostic["wall_seconds"] = perf_counter() - candidate_start
    if not charts:
        rejected.append(dict(reason="No certified CT-only charts"))
    geometry_seconds = perf_counter() - stage_start
    for chart, normals, joins, metrics, (width_mm, height_mm), target, support, owner, support_mask in accepted_assemblies:
        export_start = perf_counter()
        h, w = chart.valid.shape
        dest = out / "stitched" / f"assembly_{len(reports) + 1:04d}"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "stitch_report.json").unlink(missing_ok=True)
        np.save(dest / "xyz.npy", chart.xyz)
        np.save(dest / "normals.npy", normals)
        np.save(dest / "valid.npy", chart.valid)
        if owner is not None:
            np.save(dest / "source_owner.npy", owner)
            np.save(dest / "direct_ridge_support.npy", support_mask)
        array_seconds = perf_counter() - export_start
        stage4 = [python_executable(), str(ROOT / "pipeline/04_infer_and_render.py"), "--assembly", str(dest)]

        def write_mesh():
            start = perf_counter()
            export_obj(dest / "surface.obj", chart, normals, scan, reverse_winding=flip_reference_v)
            return perf_counter() - start

        with ThreadPoolExecutor(max_workers=1) as workers:
            mesh = None if args.skip_obj else workers.submit(write_mesh)
            phase_start = perf_counter()
            subprocess.run([*stage4, "--output-dir", str(out), "--sample-only", dest.name],
                           check=True, env=environment())
            sampling_seconds = perf_counter() - phase_start
            inference_seconds = 0.0
            inference_report = None
            if not args.skip_ink_inference:
                phase_start = perf_counter()
                if cfg.get("ink_product"):
                    mode = "--ink-product-recto" if cfg.get("ink_product_recto") else "--ink-product"
                    inference_args = [mode]
                    inference_report = dest / "04_ink_product_report.json"
                else:
                    inference_args = ["--dual-polarity"] if cfg.get("dual_polarity") else []
                    inference_report = dest / "04_report.json"
                subprocess.run([*stage4, *inference_args], check=True, env=environment())
                inference_seconds = perf_counter() - phase_start
            mesh_seconds = mesh.result() if mesh is not None else 0.0
        report = dict(
            id=dest.name, placements=joins, geometry=metrics, valid_pixels=int(chart.valid.sum()),
            uv_width=w, uv_height=h, uv_fill_fraction=float(chart.valid.mean()),
            uv_pixel_pitch_voxels=float(uv_pitch), uv_pixel_pitch_um=uv_pitch * voxel_mm * 1000,
            uv_extent_width_mm=(w - 1) * uv_pitch * voxel_mm,
            uv_extent_height_mm=(h - 1) * uv_pitch * voxel_mm,
            chart_width_mm=width_mm, chart_height_mm=height_mm,
            target_size_reached=target,
            target_size_mm=target_size,
            **({"target_span_mm": target_span} if "min_sheet_size_mm" not in cfg else {}),
            wall_seconds=perf_counter() - export_start,
            wall_seconds_by_phase=dict(array_export=array_seconds, mesh_export=mesh_seconds, ct_sampling=sampling_seconds,
                                       ink_inference=inference_seconds),
            ct_only=True, artifacts=str(dest),
            sampling_report=str(dest / "sampling_report.json"),
            inference_report=str(inference_report) if inference_report else None,
        )
        if support is not None:
            report["final_ct_ridge_support"] = support
        if reference_dir:
            report["reference_uv"] = dict(path=str(Path(reference_dir).resolve()), flip_v=flip_reference_v)
        atomic_json(dest / "stitch_report.json", report)
        reports.append(report)
        print(f"Exported {w} × {h} UV pixels spanning {width_mm:.6f} × {height_mm:.6f} mm", flush=True)
    atomic_json(out / "05_report.json", dict(
        ct_only=True, input_patches=len(charts), assemblies=reports, rejected=rejected,
        input_windows=len({Path(chart.name).parent.parent for chart in charts}),
        offline=cfg["offline"], min_ridge_support=support_threshold,
        target_size_mm=target_size, registration_seconds=registration_seconds,
        **({"target_span_mm": target_span} if "min_sheet_size_mm" not in cfg else {}),
        geometry_seconds=geometry_seconds, roi_bytes_read=reader.roi_bytes_read,
        wall_seconds=perf_counter() - stage_start,
        local_surface_registration=diagnostics,
    ))
    if not reports:
        raise RuntimeError("No connected component met the export requirements; inspect 05_report.json")
