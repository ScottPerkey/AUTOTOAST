import itertools
"""Shared XYZ geometry, CT ridge queries and normal-stack sampling."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from itertools import product

import numpy as np
from scipy import ndimage as ndi

from pipeline.hip import check, library, ptr


def scout_profile(ct, points):
    """Stage 1's native 3-D tensor coherence and normal NMS on a sampled slab.

    Points are local ZYX coordinates. The binomial stencil, coherence ratio,
    trilinear contrast and curvature thresholds match the HIP ridge detector.
    """
    ct = np.asarray(ct, dtype=np.float32)
    centers = np.rint(points).astype(np.intp)
    axis = np.arange(-2, 3)
    offsets = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    weights = np.array([1, 4, 6, 4, 1], dtype=np.float32)
    weights = np.einsum("i,j,k->ijk", weights, weights, weights).ravel()
    stencil = centers[:, None, :] + offsets.reshape(-1, 3)
    gradients = np.stack([
        ct[tuple((stencil + step).transpose(2, 0, 1))]
        - ct[tuple((stencil - step).transpose(2, 0, 1))]
        for step in np.eye(3, dtype=int)
    ], axis=-1)
    tensor = np.einsum("nki,k,nkj->nij", gradients, weights, gradients)
    eigenvalues, vectors = np.linalg.eigh(tensor)
    normals = vectors[:, :, -1]
    coherence = eigenvalues[:, -1] / np.maximum(eigenvalues.sum(axis=1), 1)

    def contrast(shift):
        samples = [ndi.map_coordinates(ct, (points + (offset + shift) * normals).T,
                                       order=1, prefilter=False)
                   for offset in (0, -0.65, 0.65, -4, 4)]
        return 0.5 * samples[0] + 0.25 * (samples[1] + samples[2]) - 0.5 * (samples[3] + samples[4])

    center, left, right = (contrast(shift) for shift in (0, -0.5, 0.5))
    curvature = 2 * center - left - right
    ridge = ((coherence >= 0.52) & (center >= 2) & (center >= left)
             & (center >= right) & (curvature >= 0.12))
    # Subvoxel maximum of the same three-sample quadratic used on the GPU.
    shift = 0.25 * (right[ridge] - left[ridge]) / curvature[ridge]
    return points[ridge] + shift[:, None] * normals[ridge], normals[ridge], coherence[ridge]


class RidgeField:
    """Batch XYZ queries against haloed native CT tiles."""

    core = np.array([64, 64, 32])
    halo = 10
    tiles_per_batch = 32

    def __init__(self, reader):
        self.reader = reader
        self.tiles = OrderedDict()
        self.prefetch = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ct-ridge-tiles")
        self.function = library("libhip_sheet_geometry.so").sheet_ridges
        self.function.argtypes = (
            [C.c_void_p] + [C.c_int] * 4 + [C.c_void_p] * 3
            + [C.c_int, C.c_float] + [C.c_void_p] * 3
        )

    def tile_batch(self, keys):
        keys = [tuple(key) for key in keys]
        missing, bounds = [], []
        for key in keys:
            if key in self.tiles:
                continue
            lo = np.asarray(key) * self.core - self.halo
            hi = lo + self.core + 2 * self.halo
            left = np.maximum(lo, 0)
            right = np.minimum(hi, self.reader.shape[::-1])
            region = tuple(slice(a, b) for a, b in zip((left-lo)[::-1], (right-lo)[::-1]))
            missing.append((key, region))
            bounds.append((left, right))
        for (key, region), ct in zip(missing, self.reader.read_many(bounds)):
            tile = np.zeros(tuple((self.core + 2*self.halo)[::-1]), np.uint8)
            tile[region] = ct
            self.tiles[key] = tile
        result = np.stack([self.tiles[key] for key in keys])
        for key in keys:
            self.tiles.move_to_end(key)
        while len(self.tiles) > 512:
            self.tiles.popitem(last=False)
        return result

    def fill_tiles(self, keys, tiles, availability, *, partial):
        """Read CT chunks directly into the caller's haloed staging buffer."""
        reader = self.reader
        shape = np.asarray(tiles.shape[1:][::-1])  # XYZ dimensions of one ZYX tile
        bounds, outputs = [], []
        availability.fill(0)
        records = reader.manifest.get("records", {})
        for i, key in enumerate(keys):
            cached = self.tiles.get(tuple(key))
            if cached is not None:
                tiles[i] = cached
                availability[i] = 255
                continue
            origin = key * self.core - self.halo
            low = np.maximum(origin, 0)
            high = np.minimum(origin + shape, reader.shape[::-1])
            reader.check_chunk_z((high[2] - 1) // reader.chunks[0])
            region = tuple(slice(a, b) for a, b in zip((low-origin)[::-1], (high-origin)[::-1]))
            if not partial:
                if np.any(high-low != shape):
                    tiles[i].fill(0)
                bounds.append((low, high))
                outputs.append(tiles[i][region])
                availability[i] = 255
                continue
            first, last = low // 128, (high - 1) // 128
            pieces = []
            for index in itertools.product(*(range(a, b + 1) for a, b in zip(first, last))):
                record = records.get(",".join(map(str, index[::-1])))
                if not record or not (reader.cache / record["path"]).is_file():
                    continue
                xyz = np.asarray(index)
                left, right = np.maximum(low, xyz*128), np.minimum(high, (xyz+1)*128)
                pieces.append((left, right))
                availability[i] |= 1 << int((xyz - first) @ [1, 2, 4])
            total = int(np.prod(last-first+1))
            if len(pieces) == total:
                if np.any(high-low != shape):
                    tiles[i].fill(0)
                bounds.append((low, high))
                outputs.append(tiles[i][region])
                availability[i] = 255
            else:
                tiles[i].fill(0)
                for left, right in pieces:
                    region = tuple(slice(a, b) for a, b in zip((left-origin)[::-1],
                                                              (right-origin)[::-1]))
                    bounds.append((left, right))
                    outputs.append(tiles[i][region])
        reader.read_many(bounds, outputs=outputs)

    def query(self, xyz, reference=None, search=1.0):
        xyz = np.ascontiguousarray(xyz, np.float32)
        ref = np.zeros_like(xyz) if reference is None else np.ascontiguousarray(reference, np.float32)
        snapped, normals = xyz.copy(), ref.copy()
        strength = np.zeros(len(xyz), np.float32)
        usable = np.flatnonzero(
            np.isfinite(xyz).all(axis=1)
            & (xyz >= self.halo).all(axis=1)
            & (xyz < self.reader.shape[::-1] - self.halo).all(axis=1)
        )
        keys, inverse = np.unique(
            np.floor(xyz[usable] / self.core).astype(int), axis=0, return_inverse=True
        )
        order = np.argsort(inverse, kind="stable")
        offsets = np.searchsorted(inverse[order], np.arange(len(keys) + 1))
        pending = None
        for start in range(0, len(keys), self.tiles_per_batch):
            end = min(start + self.tiles_per_batch, len(keys))
            tiles = self.tile_batch(keys[start:end]) if pending is None else pending.result()
            if end < len(keys):
                pending = self.prefetch.submit(self.tile_batch, keys[end:end + self.tiles_per_batch])
            selected = order[offsets[start]:offsets[end]]
            rows = usable[selected]
            ids = np.ascontiguousarray(inverse[selected] - start, np.int32)
            origins = keys[inverse[selected]] * self.core - self.halo
            local = np.ascontiguousarray(xyz[rows] - origins, np.float32)
            reference = np.ascontiguousarray(ref[rows])
            points, directions = np.empty_like(local), np.empty_like(local)
            scores = np.empty(len(rows), np.float32)
            check(self.function(
                ptr(tiles), len(tiles), *tiles.shape[1:], ptr(ids), ptr(local),
                ptr(reference), len(rows), search, ptr(points), ptr(directions), ptr(scores),
            ))
            snapped[rows] = points + origins
            normals[rows] = directions
            strength[rows] = scores
        return snapped, normals, strength


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


def tangent_part(vectors, normals):
    return vectors - np.sum(vectors * normals, axis=-1, keepdims=True) * normals


def normals(xyz):
    return unit(np.cross(np.gradient(xyz, axis=1), np.gradient(xyz, axis=0)))


def triangles(xyz, valid):
    cells = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    a, b, c, d = (
        xyz[:-1, :-1][cells],
        xyz[:-1, 1:][cells],
        xyz[1:, 1:][cells],
        xyz[1:, :-1][cells],
    )
    return np.ascontiguousarray(
        np.stack(
            [np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)], axis=1
        ).reshape(-1, 3, 3),
        np.float32,
    )


def sample_points(reader, xyz, normal, valid, offsets, *, side=0, stack=None, partial=False):
    """GPU trilinear normal stacks in small chart tiles; there is no CPU fallback."""
    lib = library("libhip_surface_sampler.so")
    function = lib.sample_recto_depth_stack_hip if side else lib.sample_surface_depth_stack_hip
    function.argtypes = [
        C.c_void_p,
        C.c_int32,
        C.c_int32,
        C.c_int32,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_int32,
        C.c_int32,
        C.c_void_p,
        C.c_int32,
        C.c_void_p,
        C.c_void_p,
    ]
    if side:
        function.argtypes += [C.c_int32]
    offsets = np.ascontiguousarray(offsets, np.float64)
    lower = min(-5, offsets.min() - 5) if side else offsets.min()
    upper = max(5, offsets.max() + 5) if side else offsets.max()
    h, w = valid.shape
    if stack is None:
        stack = np.zeros((len(offsets), h, w), np.uint8)
    coverage = np.zeros((h, w), bool)
    tiles = sampling_tiles(reader, xyz, normal, valid, lower, upper, offsets if partial else None)
    for sl, ct, local, norms, mask in tiles:
        result = np.empty((len(offsets), *mask.shape), np.uint8)
        good = np.empty_like(result)
        check(
            function(
                ptr(ct),
                *ct.shape,
                ptr(local),
                ptr(norms),
                ptr(mask),
                *mask.shape,
                ptr(offsets),
                len(offsets),
                ptr(result),
                ptr(good),
                *([side] if side else []),
            )
        )
        stack[:, sl[0], sl[1]] = result
        coverage[sl] = good.all(axis=0)
    return stack, coverage


def cached_sampling_brick(reader, lo, hi, points, normals, mask, offsets):
    """Mask stacks whose trilinear stencils touch a missing offline chunk."""
    brick = np.zeros(tuple((hi - lo)[::-1]), np.uint8)
    pitch = reader.chunks[::-1]
    available = np.ones(brick.shape, bool)
    ranges = [range(a, b + 1) for a, b in zip(lo // pitch, (hi - 1) // pitch)]
    for key in product(*ranges):
        origin = np.asarray(key) * pitch
        start = np.maximum(origin, lo)
        stop = np.minimum(origin + pitch, hi)
        dst = tuple(slice(a, b) for a, b in zip((start - lo)[::-1], (stop - lo)[::-1]))
        src = tuple(slice(a, b) for a, b in zip((start - origin)[::-1], (stop - origin)[::-1]))
        try:
            brick[dst] = reader.chunk(key[::-1])[src]
        except FileNotFoundError:
            available[dst] = False
    # Erode toward the lower corner of each trilinear stencil.
    support = available.copy()
    for axis in range(3):
        lower, upper = [slice(None)] * 3, [slice(None)] * 3
        lower[axis], upper[axis] = slice(None, -1), slice(1, None)
        support[tuple(lower)] &= support[tuple(upper)]
    active = mask.view(bool)
    local = points[active] - lo + offsets[:, None, None] * normals[active]
    indices = np.floor(local).astype(np.intp)
    inside = ((indices >= 0) & (indices < hi - lo - 1)).all(axis=-1)
    indices = np.clip(indices, 0, hi - lo - 1)
    active[active] = (inside & support[tuple(indices[..., ::-1].transpose(2, 0, 1))]).all(axis=0)
    return brick


def sampling_tiles(reader, xyz, normal, valid, lower, upper, partial_offsets=None):
    """Yield a CT support brick and local geometry for each covered UV tile."""
    reader.check_xyz_z(xyz[valid])
    h, w = valid.shape
    for y in range(0, h, 32):
        for x in range(0, w, 32):
            sl = np.s_[y : y + 32, x : x + 32]
            mask = np.ascontiguousarray(valid[sl], np.uint8)
            if not mask.any():
                continue
            points = np.ascontiguousarray(xyz[sl], np.float64)
            norms = np.ascontiguousarray(normal[sl], np.float64)
            lo = (
                np.floor(
                    np.minimum(
                        points + lower * norms, points + upper * norms
                    )[mask > 0].min(axis=0)
                ).astype(int)
                - 1
            )
            hi = (
                np.ceil(
                    np.maximum(
                        points + lower * norms, points + upper * norms
                    )[mask > 0].max(axis=0)
                ).astype(int)
                + 2
            )
            lo = np.maximum(lo, 0)
            hi = np.minimum(hi, reader.shape[::-1])
            if np.any(hi <= lo):
                continue
            try:
                ct = reader.read(lo, hi)
            except FileNotFoundError:
                if partial_offsets is None or not reader.offline:
                    raise
                ct = cached_sampling_brick(reader, lo, hi, points, norms, mask, partial_offsets)
            local = np.ascontiguousarray(points - lo, np.float64)
            yield sl, ct, local, norms, mask


def in_bounds(xyz, cfg):
    x0, y0, x1, y1 = cfg["xy_bounds"]
    z0, z1 = cfg["z_bounds"]
    return (
        (xyz[..., 0] >= x0)
        & (xyz[..., 0] < x1)
        & (xyz[..., 1] >= y0)
        & (xyz[..., 1] < y1)
        & (xyz[..., 2] >= z0)
        & (xyz[..., 2] < z1)
        & np.isfinite(xyz).all(axis=-1)
    )
