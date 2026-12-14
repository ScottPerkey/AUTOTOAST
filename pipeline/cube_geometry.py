"""Bounded CT tracing with AUTOTOAST resident ridge queries, fronts and ARAP."""

import argparse
import ctypes as C
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from pipeline.certify import chart_metrics, trim_boundary_shear
from pipeline.common import atomic_json
from pipeline.geometry import RidgeField, triangles, unit
from pipeline.hip import Corridor, ResidentCT, TileLoader, library, ptr

MIN_PATCH = 24
CLEARANCE = 4.5
SEED_SIDE = 5
SEED_SPACING = 3
MIN_SEED_STRENGTH = 4.0


def validate_crop(ct, voxel_um):
    if (ct.ndim != 3 or not all(1 <= n <= 267 for n in ct.shape)
            or not np.isfinite(voxel_um) or voxel_um <= 0 or max(ct.shape) * voxel_um > 2500):
        raise ValueError("Expected a nonempty ZYX crop at most 267 voxels and 2500 µm per axis")
    if ct.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected raw uint8 or uint16 CT")


class ArrayCT:
    """Expose only the supplied cube to the resident tile loader."""

    def __init__(self, ct):
        self.ct = (ct >> 8).astype(np.uint8) if ct.dtype == np.uint16 else ct
        self.shape = ct.shape
        self.manifest = {}

    def read_many(self, bounds, *, outputs):
        for (low, high), output in zip(bounds, outputs, strict=True):
            output[:] = self.ct[tuple(slice(a, b) for a, b in zip(low[::-1], high[::-1]))]


class CubeField(ResidentCT):
    def __init__(self, ct, *, smoothing=True):
        lib = library("libhip_sheet_geometry.so")
        p, i = C.c_void_p, C.c_int
        lib.sheet_ct_set_bounded.argtypes = [p, i]
        lib.sheet_cube_block.argtypes = [p, p, i]
        lib.sheet_cube_chart.argtypes = [p] * 4 + [i] * 4 + [p] * 4
        volume = ct.shape[::-1]
        super().__init__(lib, TileLoader(RidgeField(ArrayCT(ct))), [0, 0, 0, *volume], volume)
        try:
            self.loader.check(lib.sheet_ct_set_bounded(self.handle, smoothing))
        except BaseException:
            self.__exit__()
            raise
        self.steps = int(np.ceil(np.linalg.norm(np.asarray(volume) - 1)))
        capacity = (SEED_SIDE + 2 * self.steps) ** 2
        self.xyz = np.empty((capacity, 3), np.float32)
        self.normals = np.empty_like(self.xyz)
        self.mask = np.empty(capacity, bool)

    def block(self, points):
        points = np.ascontiguousarray(points, np.float32)
        self.loader.check(self.lib.sheet_cube_block(self.handle, ptr(points), len(points)))

    def chart(self, center, normal):
        # Use the acquisition axis closest to the local vertical tangent for
        # the UV rows while supporting any sheet orientation.
        axis = np.eye(3, dtype=np.float32)[2 if abs(normal[2]) < 0.85 else 1]
        vertical = unit(axis - (axis @ normal) * normal)
        across = unit(np.cross(vertical, normal))
        v, u = np.mgrid[-2:3, -2:3].astype(np.float32)
        proposed = (center + v[..., None] * vertical + u[..., None] * across).reshape(-1, 3)
        reference = np.repeat(normal[None], len(proposed), axis=0)
        seed, normals, score = self.query(proposed, reference, 1.0)
        valid = (score > 0) & (np.einsum("ij,ij->i", reference, normals) >= 0.90)
        if valid.sum() < 15:
            return None
        shape = np.zeros(2, np.int32)
        self.loader.check(self.lib.sheet_cube_chart(
            self.handle, ptr(seed), ptr(normals), ptr(valid), SEED_SIDE, self.steps,
            MIN_PATCH, 8, ptr(self.xyz), ptr(self.normals), ptr(self.mask), ptr(shape),
        ))
        if not shape[0]:
            return None
        count = int(shape.prod())
        return (self.xyz[:count].reshape(*shape, 3).copy(),
                self.normals[:count].reshape(*shape, 3).copy(),
                self.mask[:count].reshape(*shape).copy())


def ridge_grid(field, shape, *, stride, search, minimum_strength):
    """Query the full XYZ lattice in slabs, including every depth."""
    axes = [np.arange(8, n - 8, stride, dtype=np.float32) for n in shape[::-1]]
    points, normals, strength = [], [], []
    for z in range(0, len(axes[2]), 4):
        xyz = np.stack(np.meshgrid(*axes[:2], axes[2][z:z + 4], indexing="ij"), axis=-1).reshape(-1, 3)
        found, direction, score = field.query(xyz, np.zeros_like(xyz), search)
        keep = score >= minimum_strength
        points.append(found[keep])
        normals.append(direction[keep])
        strength.append(score[keep])
    return tuple(np.concatenate(parts) for parts in (points, normals, strength))


def certify_patch(chart, corridor, owner):
    xyz, normal, valid = chart
    if valid.sum() < MIN_PATCH ** 2:
        return None
    if owner:
        # Leave room for a triangle between its three sampled vertices.
        valid[valid] = corridor.distances(xyz[valid]) >= CLEARANCE + 0.8
    valid = trim_boundary_shear(xyz, valid, opening_radius=2)
    rows, cols = np.where(valid)
    if len(rows) < MIN_PATCH ** 2 or min(np.ptp(rows), np.ptp(cols)) + 1 < MIN_PATCH:
        return None
    box = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    xyz, normal, valid = (np.ascontiguousarray(a[box]) for a in (xyz, normal, valid))
    metrics = chart_metrics(xyz, valid)
    if not (metrics["unit_spacing_pass"] and metrics["positive_local_jacobian"]
            and metrics["maximum_abs_uv_cosine"] < 0.35):
        return None
    tri = triangles(xyz, valid)
    bound = corridor.minimum_triangle_bound(tri, owner) if owner else 8.0
    if bound < CLEARANCE:
        return None
    corridor.append_triangles(tri, owner)
    return xyz, normal, valid, bound


def trace_cube(ct, voxel_um):
    """Grow distinct bounded patches from a dense, CT-only seed lattice."""
    validate_crop(ct, voxel_um)
    start = perf_counter()
    if min(ct.shape) < MIN_PATCH:
        return [], dict(seeds=0, attempted=0, certified=0, vertices=0, seconds=0.0)
    width, height, depth = ct.shape[::-1]
    cfg = dict(xy_bounds=(0, 0, width, height), z_bounds=(0, depth))
    patches = []
    with CubeField(ct) as field:
        points, normals, strength = ridge_grid(
            field, ct.shape, stride=SEED_SPACING, search=2.5, minimum_strength=MIN_SEED_STRENGTH,
        )
        # Keep the strongest subvoxel response in each 5-voxel cell. Queries
        # in different cells still discover weaker wraps across the cube.
        order = np.argsort(-strength, kind="stable")
        cells = np.floor(points[order] / 5).astype(np.int32)
        _, unique = np.unique(cells, axis=0, return_index=True)
        chosen = order[np.sort(unique)]
        points, normals = points[chosen], normals[chosen]
        if not len(points):
            return [], dict(seeds=0, attempted=0, certified=0, vertices=0, seconds=perf_counter() - start)
        eligible = np.ones(len(points), bool)
        seeds = cKDTree(points)
        attempted = 0
        capacity = max(1, ct.size)
        corridor = Corridor(cfg, capacity, 4 * capacity, point_capacity=65536)
        try:
            for i, (point, normal) in enumerate(zip(points, normals)):
                if not eligible[i]:
                    continue
                attempted += 1
                nearby = np.asarray(seeds.query_ball_point(point, 13), dtype=np.intp)
                delta = points[nearby] - point
                same_ridge = ((np.abs(delta @ normal) < 2.5)
                              & (np.abs(normals[nearby] @ normal) >= 0.85))
                eligible[nearby[same_ridge]] = False
                patch = field.chart(point, normal)
                if patch is None:
                    continue
                result = certify_patch(patch, corridor, len(patches))
                if result is None:
                    continue
                xyz, _, valid, _ = result
                field.block(xyz[valid])
                active = np.flatnonzero(eligible)
                if len(active):
                    covered = cKDTree(xyz[valid]).query(points[active], distance_upper_bound=CLEARANCE)[0]
                    eligible[active[np.isfinite(covered)]] = False
                patches.append(result)
        finally:
            corridor.close()
    return patches, dict(seeds=len(points), attempted=attempted, certified=len(patches),
                         vertices=sum(int(p[2].sum()) for p in patches), seconds=perf_counter() - start)


def save_charts(path, patches):
    arrays = {}
    for i, (xyz, normal, valid, bound) in enumerate(patches):
        arrays.update({f"xyz_{i}": xyz, f"normal_{i}": normal, f"valid_{i}": valid, f"bound_{i}": bound})
    np.savez(path, **arrays)


def load_charts(path):
    with np.load(path, allow_pickle=False) as data:
        return [(data[f"xyz_{i}"], data[f"normal_{i}"], data[f"valid_{i}"], float(data[f"bound_{i}"]))
                for i in range(len(data.files) // 4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--voxel-um", required=True, type=float)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for i, source in enumerate(args.sources):
        if source.suffix.lower() == ".npz":
            with np.load(source, allow_pickle=False) as crop:
                ct = crop["ct"]
        else:
            ct = np.load(source, allow_pickle=False)
        patches, stats = trace_cube(ct, args.voxel_um)
        destination = args.output / f"{i:03d}.npz"
        save_charts(destination, patches)
        atomic_json(destination.with_suffix(".json"), stats)
        print(f"{source.name}: {stats}", flush=True)


if __name__ == "__main__":
    main()
