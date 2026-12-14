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
RESIDUAL_MIN_PATCH = 16
RESIDUAL_CLEARANCE = 2.5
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
        lib.sheet_cube_block_radius.argtypes = [p, p, i, C.c_float]
        lib.sheet_cube_clear_blocks.argtypes = [p]
        lib.sheet_cube_chart_mode.argtypes = [p] * 4 + [i] * 5 + [p] * 4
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

    def block(self, points, radius):
        points = np.ascontiguousarray(points, np.float32)
        self.loader.check(self.lib.sheet_cube_block_radius(self.handle, ptr(points), len(points), radius))

    def clear_blocks(self):
        self.loader.check(self.lib.sheet_cube_clear_blocks(self.handle))

    def chart(self, center, normal, minimum, *, residual):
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
        self.loader.check(self.lib.sheet_cube_chart_mode(
            self.handle, ptr(seed), ptr(normals), ptr(valid), SEED_SIDE, self.steps,
            minimum, 8, residual, ptr(self.xyz), ptr(self.normals), ptr(self.mask), ptr(shape),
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
    if any(not len(axis) for axis in axes):
        return (np.empty((0, 3), np.float32), np.empty((0, 3), np.float32),
                np.empty(0, np.float32))
    points, normals, strength = [], [], []
    for z in range(0, len(axes[2]), 4):
        xyz = np.stack(np.meshgrid(*axes[:2], axes[2][z:z + 4], indexing="ij"), axis=-1).reshape(-1, 3)
        found, direction, score = field.query(xyz, np.zeros_like(xyz), search)
        keep = score >= minimum_strength
        points.append(found[keep])
        normals.append(direction[keep])
        strength.append(score[keep])
    return tuple(np.concatenate(parts) for parts in (points, normals, strength))


def certify_patch(chart, corridor, owner, minimum, clearance, *, residual):
    xyz, normal, valid = chart
    if valid.sum() < minimum ** 2:
        return None
    if owner:
        # Leave room for a triangle between its three sampled vertices.
        valid[valid] = corridor.distances(xyz[valid]) >= clearance + 0.8
    valid = trim_boundary_shear(xyz, valid, opening_radius=1 if residual else 2)
    rows, cols = np.where(valid)
    if len(rows) < minimum ** 2 or min(np.ptp(rows), np.ptp(cols)) + 1 < minimum:
        return None
    box = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    xyz, normal, valid = (np.ascontiguousarray(a[box]) for a in (xyz, normal, valid))
    metrics = chart_metrics(xyz, valid)
    if not (metrics["unit_spacing_pass"] and metrics["positive_local_jacobian"]
            and metrics["maximum_abs_uv_cosine"] < 0.35):
        return None
    tri = triangles(xyz, valid)
    if not len(tri):
        return None
    bound = corridor.minimum_triangle_bound(tri, owner) if owner else 8.0
    if bound < clearance:
        return None
    corridor.append_triangles(tri, owner)
    return xyz, normal, valid, bound


def sweep(field, corridor, patches, candidates, *, minimum, clearance, cell_size, suppression, block_radius,
          residual=False):
    points, normals, strength = candidates
    order = np.argsort(-strength, kind="stable")
    cells = np.floor(points[order] / cell_size).astype(np.int32)
    _, unique = np.unique(cells, axis=0, return_index=True)
    chosen = order[np.sort(unique)]
    points, normals = points[chosen], normals[chosen]
    start_count = len(patches)
    eligible = np.ones(len(points), bool)
    seeds = cKDTree(points)
    attempted = 0
    for i, (point, normal) in enumerate(zip(points, normals)):
        if not eligible[i]:
            continue
        attempted += 1
        nearby = np.asarray(seeds.query_ball_point(point, suppression), dtype=np.intp)
        delta = points[nearby] - point
        same_ridge = ((np.abs(delta @ normal) < 2.5)
                      & (np.abs(normals[nearby] @ normal) >= 0.85))
        eligible[nearby[same_ridge]] = False
        patch = field.chart(point, normal, minimum, residual=residual)
        if patch is None:
            continue
        result = certify_patch(patch, corridor, len(patches), minimum, clearance, residual=residual)
        if result is None:
            continue
        xyz, _, valid, _ = result
        field.block(xyz[valid], block_radius)
        # Update only seeds near the new vertices instead of scanning the
        # entire remaining seed set for every accepted patch.
        neighbors = seeds.query_ball_point(xyz[valid], clearance)
        covered = np.fromiter((i for group in neighbors for i in group), dtype=np.intp)
        eligible[covered] = False
        patches.append(result)
    return dict(seeds=len(points), attempted=attempted, certified=len(patches) - start_count)


def chart_confidence(field, patches):
    """Measure local CT ridge contrast, tensor coherence and normal agreement."""
    confidence = []
    for xyz, normal, valid, _ in patches:
        points, reference = xyz[valid], normal[valid]
        snapped, directions, strength = field.query(points, reference, 1.0)
        alignment = np.clip(np.einsum("ij,ij->i", reference, directions), 0, 1)
        offset = np.linalg.norm(snapped - points, axis=1)
        values = np.clip(strength / (3 * MIN_SEED_STRENGTH), 0, 1)
        confidence.append((values * alignment**2 * np.exp(-0.5 * offset**2)).astype(np.float32))
    return confidence


def trace_cube(ct, voxel_um, *, version=15, confidence=None):
    """Grow bounded patches, then revisit uncovered ridges with smaller charts."""
    validate_crop(ct, voxel_um)
    start = perf_counter()
    width, height, depth = ct.shape[::-1]
    cfg = dict(xy_bounds=(0, 0, width, height), z_bounds=(0, depth))
    patches, passes = [], []
    if min(ct.shape) >= (RESIDUAL_MIN_PATCH if version == 15 else MIN_PATCH):
        with CubeField(ct) as field:
            candidates = ridge_grid(
                field, ct.shape, stride=SEED_SPACING, search=2.5, minimum_strength=MIN_SEED_STRENGTH,
            )
            capacity = ct.size
            corridor = Corridor(cfg, capacity, 4 * capacity, point_capacity=65536)
            try:
                passes.append(sweep(field, corridor, patches, candidates, minimum=MIN_PATCH,
                                    clearance=CLEARANCE, cell_size=5, suppression=13, block_radius=3.5))
                if version == 15:
                    field.clear_blocks()
                    for xyz, _, valid, _ in patches:
                        field.block(xyz[valid], RESIDUAL_CLEARANCE)
                    residual = ridge_grid(field, ct.shape, stride=2, search=0.5,
                                          minimum_strength=MIN_SEED_STRENGTH)
                    uncovered = corridor.distances(residual[0]) >= RESIDUAL_CLEARANCE
                    passes.append(sweep(
                        field, corridor, patches, tuple(values[uncovered] for values in residual),
                        minimum=RESIDUAL_MIN_PATCH, clearance=RESIDUAL_CLEARANCE, cell_size=3,
                        suppression=8, block_radius=RESIDUAL_CLEARANCE, residual=True,
                    ))
                if confidence is not None:
                    confidence.extend(chart_confidence(field, patches))
            finally:
                corridor.close()
    stats = dict(seeds=sum(p["seeds"] for p in passes), attempted=sum(p["attempted"] for p in passes),
                 certified=len(patches), vertices=sum(int(p[2].sum()) for p in patches),
                 seconds=perf_counter() - start)
    if version == 15:
        stats["passes"] = passes
    return patches, stats


def save_charts(path, patches, confidence=None):
    arrays = {}
    for i, (xyz, normal, valid, bound) in enumerate(patches):
        arrays.update({f"xyz_{i}": xyz, f"normal_{i}": normal, f"valid_{i}": valid, f"bound_{i}": bound})
    if confidence is not None:
        arrays.update({f"ridge_{i}": values for i, values in enumerate(confidence)})
    np.savez(path, **arrays)


def load_charts(path):
    with np.load(path, allow_pickle=False) as data:
        return [(data[f"xyz_{i}"], data[f"normal_{i}"], data[f"valid_{i}"], float(data[f"bound_{i}"]))
                for i in range(sum(key.startswith("xyz_") for key in data.files))]


def load_confidence(path):
    with np.load(path, allow_pickle=False) as data:
        return [data[f"ridge_{i}"] for i in range(sum(key.startswith("xyz_") for key in data.files))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--voxel-um", required=True, type=float)
    parser.add_argument("--version", type=int, choices=(14, 15), default=15)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for i, source in enumerate(args.sources):
        if source.suffix.lower() == ".npz":
            with np.load(source, allow_pickle=False) as crop:
                ct = crop["ct"]
        else:
            ct = np.load(source, allow_pickle=False)
        confidence = [] if args.version == 15 else None
        patches, stats = trace_cube(ct, args.voxel_um, version=args.version, confidence=confidence)
        destination = args.output / f"{i:03d}.npz"
        save_charts(destination, patches, confidence)
        atomic_json(destination.with_suffix(".json"), stats)
        print(f"{source.name}: {stats}", flush=True)


if __name__ == "__main__":
    main()
