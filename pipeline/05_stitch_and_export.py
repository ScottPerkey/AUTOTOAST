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
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from run_pipeline import (
    ASSEMBLY_UV_PITCH as UV_PITCH, PYTHON, ROOT, atomic_json, check, configuration, ensure_environment, environment, library, module, ptr,
)

MAX_SURFACE_DISTANCE = 2.2
MIN_NORMAL_ALIGNMENT = 0.92
SEARCH_RADIUS = 2 * MAX_SURFACE_DISTANCE
MIN_SPACING, MAX_SPACING = 0.45 * UV_PITCH, 1.85 * UV_PITCH
MATCH_CELL = SEARCH_RADIUS + 2 * 1.85
VOXEL_MM = 0.002399
MAX_UV_COSINE = 0.35
MIN_RETENTION = 0.85
RBF_SIGMA_UV_PIXELS = 120.0
SEAM_ITERATIONS = 20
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

    @cached_property
    def uv_pitch(self):
        # Calibrate the native chart axes from measured surface arc increments.
        pitches = []
        step = 4
        for xyz, valid in ((self.xyz, self.valid), (self.xyz.swapaxes(0, 1), self.valid.T)):
            part, mask = xyz[::step], valid[::step]
            edges = mask[:, :-1] & mask[:, 1:]
            pitches.append(float(np.median(np.linalg.norm(
                np.diff(part, axis=1)[edges], axis=1,
            ))))
        return np.array(pitches)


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
        self.lib.stitch_uv_raster.argtypes = [p, p, p, i, i, i, i, f, p, p, p]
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

    def raster(self, chart, projected, shape):
        xyz = np.ascontiguousarray(chart.xyz, np.float32)
        valid = np.ascontiguousarray(chart.valid)
        output = np.empty((*shape, 3), np.float32)
        normals = np.empty_like(output)
        status = np.empty(shape, np.uint8)
        check(self.lib.stitch_uv_raster(
            ptr(xyz), ptr(projected), ptr(valid), *valid.shape, *shape,
            MAX_SURFACE_DISTANCE, ptr(output), ptr(normals), ptr(status),
        ))
        return output, normals, status


def shared_quads(valid):
    return valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]


def overlap_for_pair(a, b, hip):
    lo = np.maximum(a.world_bounds[0], b.world_bounds[0]) - SEARCH_RADIUS
    hi = np.minimum(a.world_bounds[1], b.world_bounds[1]) + SEARCH_RADIUS
    if np.any(lo > hi):
        return None

    distances, alignments = [], []
    uv_a, uv_b = [], []
    # Both directions use the closest point on the actual triangles. A bound
    # on the tangent component excludes tangential extrapolation past a rim.
    for query, target, first, second in ((a, b, uv_a, uv_b), (b, a, uv_b, uv_a)):
        xyz, uv, normal = query.samples
        nearby = ((xyz >= lo) & (xyz <= hi)).all(axis=-1)
        if not nearby.any():
            continue
        result = hip.match_surface(target, np.ascontiguousarray(xyz[nearby]), lo, hi)
        hit = np.isfinite(result[:, 0]) & (result[:, 1] <= 0.75)
        pairs = result[hit]
        distances.append(pairs[:, 0])
        target_normal = target.tangent_normals(pairs[:, 2:4], pairs[:, 4:7])
        alignments.append(np.clip(np.sum(normal[nearby][hit] * target_normal, axis=1), -1, 1))
        first.append(uv[nearby][hit])
        second.append(pairs[:, 2:4])

    if not distances or sum(map(len, distances)) < 3:
        return None
    distance = float(np.median(np.concatenate(distances)))
    dots = np.concatenate(alignments)
    alignment = float(np.abs(dots).mean())
    signed_alignment = float(dots.mean())
    if distance > MAX_SURFACE_DISTANCE or alignment < MIN_NORMAL_ALIGNMENT or signed_alignment == 0:
        return None
    base = np.concatenate(uv_a) * a.uv_pitch
    patch = np.concatenate(uv_b) * b.uv_pitch
    polarity = 1 if signed_alignment > 0 else -1
    transform, shift, residual = fit_uv(base, patch, polarity)
    evidence = dict(matches=len(base), median_distance_voxels=distance,
                    mean_normal_alignment=alignment, mean_signed_normal_alignment=signed_alignment,
                    normal_polarity=polarity, uv_residual_voxels=residual,
                    transform=transform.tolist(), shift=shift.tolist(),
                    base_center=np.median(base, axis=0).tolist())
    if a.z_bounds is not None and b.z_bounds is not None and a.z_bounds != b.z_bounds:
        keep = (np.concatenate(distances) <= MAX_SURFACE_DISTANCE) & (polarity * dots >= MIN_NORMAL_ALIGNMENT)
        try:
            forward = ThinPlateWarp(patch[keep], base[keep], b, transform, shift)
            reverse = ThinPlateWarp(base[keep], patch[keep], a, transform.T, -shift @ transform.T)
        except np.linalg.LinAlgError:
            return None
        errors = np.linalg.norm(forward(patch) - base, axis=1)
        evidence.update(registration="thin_plate_spline", rigid_uv_residual_voxels=residual,
                        uv_residual_voxels=float(np.median(errors)),
                        uv_residual_p95_voxels=float(np.percentile(errors, 95)),
                        spline_correspondences=int(keep.sum()), _warps=(forward, reverse))
    return evidence


class ThinPlateWarp:
    def __init__(self, source, target, chart, rotation, shift):
        # Keep one actual 3D correspondence per cell. The control count
        # scales with overlap area and does not follow the vertex density.
        spacing = 16.0
        cells = np.floor(source / spacing).astype(int)
        _, inverse = np.unique(cells, axis=0, return_inverse=True)
        order = np.argsort(np.linalg.norm(source / spacing - cells - 0.5, axis=1))
        _, first = np.unique(inverse[order], return_index=True)
        chosen = order[first]
        controls = source[chosen]
        values = target[chosen]

        if len(controls) < 3 or np.linalg.matrix_rank(controls - controls[0]) < 2:
            raise np.linalg.LinAlgError("Cross-window overlap has too few independent TPS controls")
        self.spacing = spacing
        self.center = controls.mean(axis=0)
        self.rotation = rotation
        self.shift = shift
        xy = controls - self.center
        # Estimate the affine continuation from overlap displacements, with
        # a ridge penalty on deviation from the rigid orientation.
        reference = self.center @ rotation + shift
        displacement = values - (xy @ rotation + reference)
        ridge = len(xy) * 300.0**2
        gradient = np.linalg.solve(xy.T @ xy + ridge * np.eye(2), xy.T @ displacement)
        self.affine = rotation + gradient
        self.offset = reference + displacement.mean(axis=0)

        high = (np.array(chart.valid.shape[::-1]) - 1) * chart.uv_pitch
        rim = []
        for axis in range(2):
            for fixed in (0., high[axis]):
                boundary = np.empty((int(high[1-axis] / 64) + 2, 2))
                boundary[:, axis] = fixed
                boundary[:, 1-axis] = np.linspace(0, high[1-axis], len(boundary))
                rim.extend(boundary)
        rim = np.unique(rim, axis=0)
        self.overlap = cKDTree(source)
        rim = rim[self.overlap.query(rim)[0] >= 128]
        knots = np.concatenate((controls, rim))
        residual = np.concatenate((values - self.linear(controls), np.zeros_like(rim)))
        self.spline = RBFInterpolator((knots - self.center) / self.spacing, residual,
                                      kernel="thin_plate_spline", smoothing=0.08)

    def linear(self, uv):
        return (uv - self.center) @ self.affine + self.offset

    def __call__(self, uv):
        # The fit uses metric UVs in voxel units; the Gaussian uses assembly pixels.
        distance = self.overlap.query(uv)[0] / UV_PITCH
        weight = np.exp(-0.5 * (distance / RBF_SIGMA_UV_PIXELS)**2)
        rigid = uv @ self.rotation + self.shift
        warped = self.linear(uv) + self.spline((uv - self.center) / self.spacing)
        return rigid + weight[:, None] * (warped - rigid)


def fit_uv(base, patch, polarity):
    """Robust rigid fit between metric UV coordinates of shared tangent points."""
    weights = np.ones(len(base))
    for _ in range(6):
        a, b = (np.average(uv, axis=0, weights=weights) for uv in (base, patch))
        u, _, vh = np.linalg.svd((patch - b).T @ (weights[:, None] * (base - a)))
        u[:, -1] *= polarity * np.sign(np.linalg.det(u @ vh))
        rotation = u @ vh
        shift = a - b @ rotation
        errors = np.linalg.norm(patch @ rotation + shift - base, axis=1)
        cutoff = max(0.75, 1.5 * np.median(errors))
        weights = np.minimum(1, cutoff / np.maximum(errors, 1e-8))
    return rotation, shift, float(np.median(errors))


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


def seam_edges(owner):
    return tuple((source[:, 1:] != source[:, :-1]) & (source[:, 1:] >= 0) & (source[:, :-1] >= 0)
                 for source in (owner, owner.T))


def seam_median(chart, edges):
    steps = [np.linalg.norm(points[:, 1:][edge] - points[:, :-1][edge], axis=1)
             for points, edge in zip((chart.xyz, chart.xyz.swapaxes(0, 1)), edges)]
    return float(np.median(np.concatenate(steps))) if any(len(step) for step in steps) else None


def diffuse_seam(chart, normals, edges, overlap):
    """Relax the seam in the source tangent frames with fixed outer anchors."""
    valid = chart.valid
    seam = np.zeros_like(valid)
    for edge, boundary, shared, mask in zip(edges, (seam, seam.T),
                                            (overlap, overlap.T), (valid, valid.T)):
        overlap_rim = (shared[:, 1:] != shared[:, :-1]) & mask[:, 1:] & mask[:, :-1]
        edge = edge | overlap_rim
        boundary[:, 1:] |= edge
        boundary[:, :-1] |= edge
    if not seam.any():
        return

    band = ndi.binary_dilation(seam, iterations=SEAM_ITERATIONS, mask=valid)
    rows, cols = np.nonzero(band)
    normal = normals[rows, cols]
    xyz = np.pad(chart.xyz, ((1, 1), (1, 1), (0, 0)))
    supported = np.pad(valid, 1)
    rows, cols = rows + 1, cols + 1
    neighbors = [(rows + dy, cols + dx) for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0))]
    weights = [supported[index][:, None] for index in neighbors]
    count = np.maximum(np.sum(weights, axis=0), 1).astype(np.float32)
    for _ in range(SEAM_ITERATIONS):
        point = xyz[rows, cols]
        residual = sum((xyz[index] - point) * weight
                       for index, weight in zip(neighbors, weights)) / count
        tangent = residual - np.sum(residual * normal, axis=1, keepdims=True) * normal
        xyz[rows, cols] = point + 0.5 * tangent
    chart.xyz[:] = xyz[1:-1, 1:-1]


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
            # for gaps and distorted cells in the feathered seam.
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


def relax_welded(chart, normals, conflict, cfg, relaxer, hip):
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
            candidate, metrics = clean_weld(candidate, valid, conflict, cfg, relaxer, hip)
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


def clean_weld(candidate, valid_before, conflict, cfg, relaxer, hip):
    geometry = module("03_expand_and_certify")
    before_pixels = int(valid_before.sum())
    mask = np.ascontiguousarray(valid_before & geometry.G.in_bounds(candidate.xyz, cfg))
    fill = np.empty(mask.shape, np.uint8)
    for _ in range(3):
        folds = metric_violations(Chart(candidate.xyz, mask, candidate.name), MAX_UV_COSINE,
                                  orientation_only=True)
        check(hip.lib.stitch_clean(ptr(candidate.xyz), ptr(mask), ptr(folds), ptr(fill),
                                   *mask.shape, MAX_UV_COSINE, MIN_SPACING, MAX_SPACING))
        # Export a single edge-connected triangle mesh. Vertex-only bridges
        # in the input mask do not connect the incident faces in the OBJ.
        quads, count = ndi.label(shared_quads(mask))
        surface = np.zeros_like(mask)
        if count:
            sizes = np.bincount(quads.ravel())
            sizes[0] = 0
            keep = quads == sizes.argmax()
            for y in (0, 1):
                for x in (0, 1):
                    surface[y:y + keep.shape[0], x:x + keep.shape[1]] |= keep
        candidate.valid = surface
        metrics = audit(candidate)
        mask = surface
        if metrics is not None and metrics["maximum_abs_uv_cosine"] <= MAX_UV_COSINE:
            break

    # Recheck the four-connected rim after removing any source fragments.
    rows, cols = np.nonzero(
        (fill > 0) & ~conflict & (ndi.convolve(mask.astype(np.uint8), RIM, mode="constant") == 4)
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


def component_placements(group, edges, charts):
    """Synchronize overlap rotations, then solve translations at overlap centers."""
    indices = {chart_id: k for k, chart_id in enumerate(group)}
    links = [(indices[i], indices[j], data) for i, j, data in edges
             if i in indices and j in indices]
    transforms = {0: np.eye(2)}
    paths = {0: ()} if any("_warps" in data for _, _, data in links) else {}
    # Initialize orientations along the best supported edges, including UV
    # handedness. Each fitted pair maps patch UV into base UV.
    # Cross-window components also compose maps along this tree.
    remaining = sorted(links, key=lambda e: -link_weight(e[2]))
    while len(transforms) < len(group):
        for i, j, data in remaining:
            if (i in transforms) == (j in transforms):
                continue
            rotation = np.asarray(data["transform"])
            forward = i in transforms
            source, target = (j, i) if forward else (i, j)
            linear = rotation if forward else rotation.T
            transforms[source] = linear @ transforms[target]
            if paths:
                shift = np.asarray(data["shift"])
                if "_warps" in data:
                    warp = data["_warps"][0 if forward else 1]
                else:
                    warp = (linear, shift if forward else -shift @ linear)
                paths[source] = (warp, *paths[target])
            break

    for i, j, data in links:
        if np.sign(np.linalg.det(transforms[i] @ transforms[j])) != data["normal_polarity"]:
            raise WeldedGeometryError("Inconsistent normal polarity around a welded chart cycle")

    angles = np.array([np.arctan2(*transforms[k][0, ::-1]) for k in range(len(group))])
    handedness = np.array([np.sign(np.linalg.det(transforms[k])) for k in range(len(group))])
    matrix = np.zeros((len(links), len(group)))
    correction = np.empty(len(links))
    for row, (i, j, data) in enumerate(links):
        weight = link_weight(data)
        matrix[row, [i, j]] = [-weight, weight]
        expected = np.asarray(data["transform"]) @ transforms[i]
        delta = np.arctan2(expected[0, 1], expected[0, 0]) - angles[j]
        correction[row] = weight * ((delta + np.pi) % (2 * np.pi) - np.pi)
    if links:
        angles[1:] += np.linalg.lstsq(matrix[:, 1:], correction, rcond=None)[0]
    c, s = np.cos(angles), np.sin(angles)
    rotations = np.stack((c, s, -s * handedness, c * handedness), axis=1).reshape(-1, 2, 2)
    offsets = np.zeros((len(group), 2))
    if links:
        rhs = []
        for row, (i, j, data) in enumerate(links):
            center = np.asarray(data["base_center"])
            patch = (center - data["shift"]) @ np.asarray(data["transform"]).T
            rhs.append(matrix[row, j] * (center @ rotations[i] - patch @ rotations[j]))
        offsets[1:] = np.linalg.lstsq(matrix[:, 1:], rhs, rcond=None)[0]
    placements = [
        dict(patch=charts[i].name, rotation=rotation.tolist(),
             offset_uv_voxels=offset.tolist(), normal_polarity=int(np.sign(np.linalg.det(rotation))),
             input_uv_pitch_voxels=charts[i].uv_pitch.tolist())
        for i, rotation, offset in zip(group, rotations, offsets)
    ]
    for k, path in paths.items():
        placements[k]["registration"] = ["thin_plate_spline" if callable(warp) else "rigid"
                                         for warp in path]
    return placements, [paths.get(k) for k in range(len(group))]


def link_weight(data):
    return np.sqrt(data["matches"]) / max(0.75, data["uv_residual_voxels"])


def project_chart(chart, placement, path):
    y, x = np.nonzero(chart.valid)
    if path is None:
        transform = np.asarray(placement["rotation"]) * chart.uv_pitch[:, None]
        offset = np.asarray(placement["offset_uv_voxels"])
        uv = np.column_stack((x, y)) @ transform + offset
    else:
        # Evaluate the smooth warp on a four-pixel lattice, then lift to
        # native vertices before rasterizing the original CT triangles.
        step = 4
        h, w = chart.valid.shape
        v, u = np.mgrid[:(h-1)//step+2, :(w-1)//step+2] * step
        grid = np.column_stack((u.ravel(), v.ravel())) * chart.uv_pitch
        for warp in path:
            grid = warp(grid) if callable(warp) else grid @ warp[0] + warp[1]
        coords = np.array([y, x], dtype=np.float64) / step
        uv = np.column_stack([
            ndi.map_coordinates(axis.reshape(u.shape), coords, order=1)
            for axis in grid.T
        ])
    uv /= UV_PITCH
    low = np.ceil(uv.min(axis=0) - 1e-8).astype(int)
    high = np.floor(uv.max(axis=0) + 1e-8).astype(int)
    projected = np.zeros((*chart.valid.shape, 2), np.float32)
    projected[chart.valid] = uv - low
    return projected, low, high


def composite_component(group, placements, paths, charts, hip):
    projections = [project_chart(charts[i], placement, path)
                   for i, placement, path in zip(group, placements, paths)]
    low = np.min([start for _, start, _ in projections], axis=0)
    high = np.max([stop for _, _, stop in projections], axis=0)
    shape = tuple((high - low + 1)[::-1])
    xyz = np.zeros((*shape, 3), np.float32)
    normals = np.zeros_like(xyz)
    anchor = np.zeros_like(xyz)
    total_weight = np.zeros(shape, np.float32)
    clearance = np.zeros(shape, np.float32)
    conflict = np.zeros(shape, bool)
    overlap = np.zeros(shape, bool)
    owner = np.full(shape, -1, np.int32)
    for i, placement, (projected, start, stop) in zip(group, placements, projections):
        chart = charts[i]
        if np.any(start > stop):
            continue
        raster, raster_normals, status = hip.raster(chart, projected, tuple((stop - start + 1)[::-1]))
        x0, y0 = start - low
        x1, y1 = stop - low + 1
        region = np.s_[y0:y1, x0:x1]
        supported = status == 1
        occupied = total_weight[region] > 0
        shared = supported & occupied
        overlap[region] |= shared
        common = shared & ~conflict[region]
        delta = raster[common] - anchor[region][common]
        conflict[region][common] = np.linalg.norm(delta, axis=1) > MAX_SURFACE_DISTANCE
        conflict[region] |= status == 2
        anchor[region][supported & ~occupied] = raster[supported & ~occupied]
        distance = ndi.distance_transform_edt(np.pad(supported, 1))[1:-1, 1:-1].astype(np.float32)
        # Accumulate every supported chart's contribution before normalizing.
        weight = distance[supported] ** 2
        xyz[region][supported] += weight[:, None] * raster[supported]
        normals[region][supported] += (
            (weight * placement["normal_polarity"])[:, None] * raster_normals[supported]
        )
        total_weight[region][supported] += weight
        # Keep the deepest chart for source-pixel accounting.
        take = distance > clearance[region]
        clearance[region][take] = distance[take]
        owner[region][take] = i
        placement["raster_pixels"] = int(supported.sum())
    valid = total_weight > 0
    if not shared_quads(valid).any():
        raise WeldedGeometryError("Component has no rasterized certified quads")
    xyz[valid] /= total_weight[valid, None]
    normals[valid] /= total_weight[valid, None]
    chart = Chart(xyz, valid, "connected_sheet")
    length = np.linalg.norm(normals, axis=-1)
    usable = valid & (length > 1e-8)
    normals[usable] /= length[usable, None]
    if np.any(valid & ~usable):
        # Opposing incident triangles can cancel at a folded overlap.
        normals[valid & ~usable] = surface_normals(chart)[valid & ~usable]
    return chart, normals, owner, conflict, overlap, low.tolist()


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
    diagnostics = dict(max_median_distance_voxels=MAX_SURFACE_DISTANCE,
                       min_mean_normal_alignment=MIN_NORMAL_ALIGNMENT)

    groups, edges = connected_groups(charts, hip)
    cross_z = {i for i, _, data in edges if "_warps" in data}
    groups.sort(key=lambda group: cross_z.isdisjoint(group))
    diagnostics["overlaps"] = [
        dict(base=charts[i].name, patch=charts[j].name,
             **{key: value for key, value in evidence.items() if not key.startswith("_")})
        for i, j, evidence in edges
    ]
    print(f"Registered {len(edges)} local overlaps in {len(groups)} components", flush=True)
    diagnostics["components"] = [
        dict(patches=[charts[i].name for i in group],
             source_pixels=sum(int(charts[i].valid.sum()) for i in group))
        for group in groups
    ]
    best = None
    best_pixels = 0
    best_cross_z = False
    for group, diagnostic in zip(groups, diagnostics["components"]):
        try:
            placements, paths = component_placements(group, edges, charts)
            chart, normals, owner, conflict, overlap, origin = composite_component(
                group, placements, paths, charts, hip,
            )
            potential_fill = (~chart.valid & ~conflict
                              & (ndi.convolve(chart.valid.astype(np.uint8), RIM,
                                              mode="constant") == 4))
            projected_pixels = int(chart.valid.sum())
            upper_bound = projected_pixels + int(potential_fill.sum())
            diagnostic.update(canvas_origin_uv=origin, projected_uv_shape=list(chart.valid.shape),
                              conflict_pixels=int(conflict.sum()), projected_valid_pixels=projected_pixels,
                              max_export_pixels=upper_bound)
            linked_across_z = not cross_z.isdisjoint(group)
            if not linked_across_z and (best_cross_z or upper_bound <= best_pixels):
                continue
            if args.require_full_sheet and (min(chart.valid.shape) < 1800
                    or (min(chart.valid.shape) - 1) * MAX_SPACING * VOXEL_MM < 15):
                raise WeldedGeometryError("Projected canvas cannot reach the full-sheet size target")
            spans = physical_spans(chart)
            diagnostic.update(projected_width_mm=spans[0], projected_height_mm=spans[1])
            print(f"Component of {len(group)} charts on {chart.valid.shape}, "
                  f"projected span {spans[0]:.3f} × {spans[1]:.3f} mm, "
                  f"{conflict.sum()} conflicting UV pixels", flush=True)
            if len(group) > 1:
                edges_at_seam = seam_edges(owner)
                feathered_step = seam_median(chart, edges_at_seam)
                diffuse_seam(chart, normals, edges_at_seam, overlap)
                diffused_step = seam_median(chart, edges_at_seam)
                ridge_vertices = snap_composite(chart, normals, cfg, relaxer)
                diagnostic["pre_arap_seam"] = dict(
                    harmonic_iterations=SEAM_ITERATIONS, ridge_vertices=ridge_vertices,
                    feathered_median_step_voxels=feathered_step,
                    diffused_median_step_voxels=diffused_step,
                    snapped_median_step_voxels=seam_median(chart, edges_at_seam),
                )
                print(f"Pre-ARAP CT ridge support: {ridge_vertices}/{projected_pixels}", flush=True)
            chart, metrics = relax_welded(chart, normals, conflict, cfg, relaxer, hip)
            region = crop_region(chart.valid)
            chart = Chart(chart.xyz[region], chart.valid[region], chart.name)
            retained = np.bincount(owner[region][chart.valid] + 1, minlength=len(charts) + 1)
            for i, placement in zip(group, placements):
                placement["retained_source_pixels"] = int(retained[i + 1])
            spans = physical_spans(chart)
            target = min(chart.valid.shape) >= 1800 and min(spans) >= 15
            pixels = int(chart.valid.sum())
            diagnostic.update(retained_pixels=pixels, final_uv_shape=list(chart.valid.shape),
                              chart_width_mm=spans[0], chart_height_mm=spans[1])
            if args.require_full_sheet and not target:
                raise WeldedGeometryError("Assembly falls short of the full-sheet size target")
            if pixels > best_pixels or (linked_across_z and not best_cross_z):
                reference = normals[region]
                normals = surface_normals(chart)
                flip = chart.valid & (np.sum(normals * reference, axis=-1) < 0)
                normals[flip] *= -1
                best = chart, normals, placements, metrics, spans, target
                best_pixels = pixels
                best_cross_z = linked_across_z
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
        subprocess.run(
            [PYTHON, str(ROOT / "pipeline/04_infer_and_render.py"), "--output-dir", str(out),
             "--assembly", str(dest)],
            check=True, env=environment(),
        )
        report = dict(
            id=dest.name, placements=joins, geometry=metrics, valid_pixels=int(chart.valid.sum()),
            uv_width=w, uv_height=h, uv_pixel_pitch_voxels=float(UV_PITCH), uv_pixel_pitch_um=UV_PITCH * VOXEL_MM * 1000,
            uv_extent_width_mm=(w - 1) * UV_PITCH * VOXEL_MM,
            uv_extent_height_mm=(h - 1) * UV_PITCH * VOXEL_MM,
            chart_width_mm=width_mm, chart_height_mm=height_mm,
            target_size_reached=target,
            ct_only=True, artifacts=str(dest),
            sampling_benchmark=json.loads((dest / "sampling_report.json").read_text()).get("benchmark"),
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
