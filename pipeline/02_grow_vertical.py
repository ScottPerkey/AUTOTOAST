"""Bidirectional CT ridge growth using a transported 3D tangent frame."""

import ctypes as C
from itertools import product
import json

import numpy as np
from scipy import ndimage as ndi
from scipy.linalg import solve_banded

from run_pipeline import (
    NO_PATCH_GEOMETRY,
    atomic_json,
    check,
    configuration,
    library,
    module,
    ptr,
    stage_output,
)


S = module("01_stream_and_seed")

def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


def limit_normal_turn(previous, measured, minimum_cosine=0.94):
    """Transport normals without accepting abrupt changes onto a neighboring wrap."""
    measured = unit(measured)
    dot = np.sum(previous * measured, axis=-1, keepdims=True)
    measured = np.where(dot < 0, -measured, measured)
    dot = np.clip(np.sum(previous * measured, axis=-1, keepdims=True), -1, 1)
    angle = np.arccos(dot)
    scale = np.minimum(1.0, np.arccos(minimum_cosine) / np.maximum(angle, 1e-7))
    # Clamp the transported frame instead of dropping otherwise supported CT
    # samples; wrap jumps are prevented by limiting their geometric influence.
    return unit((1 - scale) * previous + scale * measured), np.ones(dot.shape[:-1], bool)


def reparameterize_row(points, target_spacing):
    """Smooth a row and restore uniform arc-length samples along its current path."""
    if len(points) < 3:
        return points
    smooth = ndi.gaussian_filter1d(points, 0.7, axis=0, mode="nearest")
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(smooth, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distance) > 1e-4]
    distance, smooth = distance[keep], smooth[keep]
    if len(distance) < 2:
        return points
    # Preserve the full front length. Clipping a nominal spacing ramp would
    # bunch every excess sample at the endpoint on tightly curved fronts.
    target = np.linspace(0.0, distance[-1], len(points))
    return np.stack([np.interp(target, distance, smooth[:, k]) for k in range(3)], axis=-1)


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


class Corridor:
    """Persistent GPU triangle grid, with fail-closed capacity limits.

    Foreign means a different reconstructed sheet owner. Distances are lower
    bounds capped at one grid cell; they say nothing about undiscovered sheets.
    """

    def __init__(self, cfg, triangle_capacity, node_capacity):
        self.lib = library("libhip_corridor_grid.so")
        self.handle = C.c_void_p()
        self.lib.corridor_grid_create.argtypes = [C.c_int] * 3 + [
            C.c_void_p,
            C.c_void_p,
            C.c_float,
            C.POINTER(C.c_void_p),
        ]
        self.lib.corridor_grid_destroy.argtypes = [C.c_void_p]
        self.lib.corridor_grid_append.argtypes = [
            C.c_void_p,
            C.c_int,
            C.c_void_p,
            C.c_void_p,
        ]
        self.lib.corridor_grid_distance.argtypes = [
            C.c_void_p,
            C.c_int,
            C.c_void_p,
            C.c_int,
            C.c_void_p,
        ]
        xy, zb = cfg["xy_bounds"], cfg["z_bounds"]
        origin = np.array([xy[0] - 64, xy[1] - 64, zb[0] - 64], np.float32)
        extent = np.array([xy[2], xy[3], zb[1]]) + 64 - origin
        dims = np.ascontiguousarray(np.ceil(extent / 8), np.int32)
        check(
            self.lib.corridor_grid_create(
                triangle_capacity,
                node_capacity,
                4096,
                ptr(origin),
                ptr(dims),
                8.0,
                C.byref(self.handle),
            )
        )

    def close(self):
        self.lib.corridor_grid_destroy(self.handle)

    def append_triangles(self, tri, owner):
        if len(tri):
            owners = np.full(len(tri), owner, np.int32)
            check(
                self.lib.corridor_grid_append(
                    self.handle, len(tri), ptr(tri), ptr(owners)
                )
            )

    def distances(self, xyz, owner):
        points = np.ascontiguousarray(xyz, np.float32).reshape(-1, 3)
        result = np.empty(len(points), np.float32)
        for start in range(0, len(points), 4096):
            p = np.ascontiguousarray(points[start : start + 4096])
            d = np.empty(len(p), np.float32)
            check(
                self.lib.corridor_grid_distance(
                    self.handle, len(p), ptr(p), owner, ptr(d)
                )
            )
            result[start : start + len(p)] = d
        return result.reshape(xyz.shape[:-1])

    def triangle_bounds(self, tri, owner):
        """Conservative continuous-triangle clearance from a barycentric net.

        Every triangle point is within max_edge/subdivisions of a net point.
        Subtract that radius from the GPU distance lower bound, then test 4.5.
        """
        result = np.empty(len(tri), np.float32)
        for start in range(0, len(tri), 256):
            part = tri[start : start + 256]
            edges = np.linalg.norm(part - np.roll(part, 1, axis=1), axis=-1).max(axis=1)
            count = max(1, int(np.ceil(edges.max() / 0.75)))
            if count > 64:
                raise ValueError("Malformed chart: triangle edge exceeds 48 voxels")
            uv = np.array(
                [
                    (i / count, j / count)
                    for i in range(count + 1)
                    for j in range(count + 1 - i)
                ]
            )
            points = (
                part[:, None, 0]
                + uv[None, :, 0, None] * (part[:, None, 1] - part[:, None, 0])
                + uv[None, :, 1, None] * (part[:, None, 2] - part[:, None, 0])
            )
            result[start : start + len(part)] = (
                self.distances(points, owner).min(axis=1) - edges / count - 0.002
            )
        return result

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


def ridge_front(field, base, normal, direction, length, search, front_spacing, target_z=None,
                reparameterize=True):
    """Advance in the tangent space, then apply a separate normal correction."""
    smooth = ndi.gaussian_filter1d(base, 1.5, axis=0, mode="nearest")
    front = unit(S.tangent_part(np.gradient(smooth, axis=0), normal))
    tangent = unit(np.cross(front, normal))
    tangent *= np.where((tangent * direction).sum(axis=1, keepdims=True) < 0, -1, 1)
    tangent = unit(0.55 * tangent + 0.45 * unit(S.tangent_part(direction, normal)))
    if target_z is not None:
        motion = np.sign(direction[:, 2]) * tangent[:, 2]
        advance = np.sign(direction[:, 2]) * (target_z - base[:, 2])
        length = np.clip(advance / np.maximum(motion, 0.7), 0.45, 1.55)
    predicted = base + np.asarray(length)[..., None] * tangent

    # Couple the predictor across the front. Solve for tangential shifts
    # against unit springs with a diagonal penalty on drift from the march.
    edges = np.diff(predicted, axis=0)
    along = unit(front[:-1] + front[1:])
    error = front_spacing - (edges * along).sum(axis=1)
    rhs = np.r_[-error[0], error[:-1] - error[1:], error[-1]]
    band = np.full((3, len(base)), -1.0)
    band[1] = 2.08
    band[1, [0, -1]] = 1.08
    shift = np.clip(solve_banded((1, 1), band, rhs), -0.2, 0.2)
    predicted += shift[:, None] * front
    delta = ndi.gaussian_filter1d(predicted, 0.85, axis=0, mode="nearest") - predicted
    delta[[0, -1]] = 0
    # Smooth across the front without sliding points along the front tangent.
    delta -= np.sum(delta * front, axis=-1, keepdims=True) * front
    predicted += S.tangent_part(delta, normal)

    if reparameterize:
        predicted = reparameterize_row(predicted, front_spacing)
    snapped, measured, strength = field.query(predicted, normal, search)
    hit = strength > 0
    if target_z is not None:
        hit &= np.abs(measured[:, 2]) < 0.72
    weight = ndi.gaussian_filter1d(hit.astype(float), 2, mode="nearest")
    correction = ((snapped - predicted) * measured).sum(axis=-1) * hit
    correction = ndi.gaussian_filter1d(correction, 2, mode="nearest")
    correction /= np.maximum(weight, 0.35)
    updated, turn_ok = limit_normal_turn(normal, measured)
    hit &= turn_ok
    updated = np.where(hit[:, None], updated, normal)
    updated = unit(ndi.gaussian_filter1d(updated, 1.4, axis=0, mode="nearest"))
    return predicted + np.clip(correction, -0.45, 0.45)[:, None] * normal, updated, hit


def grow(reader, seeds, cfg, folder):
    field = S.RidgeField(reader)
    sheets = []
    for owner, seed in enumerate(seeds):
        base = np.asarray(seed["xyz"], np.float32)
        normal = unit(np.asarray(seed["normals"], np.float32))
        base_valid = in_bounds(base, cfg)
        halves = []
        start = seed.get("seed_z", int(round(float(np.median(base[:, 2])))))
        for sign, stop in ((-1, cfg["z_bounds"][0] - 1), (1, cfg["z_bounds"][1])):
            previous, n = base.copy(), normal.copy()
            up = unit(S.tangent_part(np.broadcast_to([0, 0, sign], n.shape), n))
            gaps = np.zeros(len(base), np.int32)
            front = []
            last_supported = 0
            for z in range(start + sign, stop, sign):
                vertical = unit(S.tangent_part(np.broadcast_to([0, 0, sign], n.shape), n))
                up = unit(S.tangent_part(0.8 * up + 0.2 * vertical, n))
                proposed, new_n, hit = ridge_front(
                    field, previous, n, up, 1, 1.5, 4, target_z=(z - start) + base[:, 2]
                )
                new_n, turn_ok = limit_normal_turn(n, new_n)
                hit &= turn_ok
                inside = in_bounds(proposed, cfg)
                hit &= inside
                gaps = np.where(hit, 0, gaps + 1)
                supported = hit.sum() >= max(4, len(base) // 4)
                if supported:
                    last_supported = len(front) + 1
                # Carry short unsupported runs through holes. Longer runs
                # remain invalid and cannot contribute triangles.
                valid = inside & (gaps <= 20)
                front.append((proposed, new_n, valid))
                if len(front) - last_supported >= 20:
                    break
                previous, n = proposed, new_n
            halves.append(front[:last_supported])
        rows = halves[0][::-1] + [(base, normal, base_valid)] + halves[1]
        if len(rows) < 2:
            continue
        xyz, norms, valid = (np.stack(parts) for parts in zip(*rows))
        for suffix, array in (("xyz", xyz), ("normals", norms), ("valid", valid)):
            np.save(folder / f"{seed['id']}_{suffix}.npy", array)
        sheets.append(dict(
            id=seed["id"], owner=owner, rows=len(rows), columns=len(base),
            valid_vertices=int(valid.sum()), column_spacing=4,
        ))
        print(f"Grew {seed['id']}: {xyz.shape[:2]}", flush=True)
    return sheets


def main():
    out = stage_output()
    cfg = configuration(out)
    seeds = json.loads((out / "seeds.json").read_text())
    reader = S.NativeCT(offline=cfg["offline"])
    folder = out / "vertical"
    folder.mkdir(exist_ok=True)
    sheets = grow(reader, seeds, cfg, folder)
    atomic_json(out / "02_report.json", dict(
        ct_only=True, sheets=sheets, tensor_normals=True,
        tangent_predictor=True, bidirectional=True,
    ))
    if not sheets:
        print("No sheets survived tangent-plane vertical growth", flush=True)
        raise SystemExit(NO_PATCH_GEOMETRY)


if __name__ == "__main__":
    main()
