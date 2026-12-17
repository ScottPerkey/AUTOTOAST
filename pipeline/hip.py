"""Shared ctypes bindings for the native HIP libraries."""

import ctypes as C
import sys

import numpy as np

from pipeline.profiles import ROOT


def ptr(array):
    if not array.flags.c_contiguous:
        raise ValueError("HIP arrays must be C contiguous")
    return C.c_void_p(array.ctypes.data)


def check(code):
    if code:
        raise RuntimeError(f"HIP operation failed with status {code}")


def library(name):
    if "torch" in sys.modules:
        raise RuntimeError("Custom HIP must run in a separate process from Torch")
    path = ROOT / "build" / name
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run make first")
    return C.CDLL(str(path))


def vertex_normals(xyz, valid, ids=None, *, lib=None):
    """Return triangle-area-weighted vertex normals on the valid mesh."""
    if lib is None:
        lib = library("libhip_stitch.so")
    p, i = C.c_void_p, C.c_int
    lib.stitch_vertex_normals.argtypes = [p, p, i, i, p, i, p]
    xyz = np.ascontiguousarray(xyz, np.float32)
    valid = np.ascontiguousarray(valid)
    result = np.empty_like(xyz) if ids is None else np.empty((len(ids), 3), np.float32)
    if result.size:
        check(lib.stitch_vertex_normals(
            ptr(xyz), ptr(valid), *valid.shape, None if ids is None else ptr(ids),
            result.size // 3, ptr(result),
        ))
    return result


class TileLoader:
    signature = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_int), C.c_int, C.c_void_p, C.c_void_p)

    def __init__(self, field, *, partial=False):
        self.error = None
        # The resident HIP directory uses a fixed twenty-voxel halo
        # around its 64×64×32 CT core.
        field.halo = 20
        shape = tuple((field.core + 2 * field.halo)[::-1])
        tile_bytes = int(np.prod(shape))

        @self.signature
        def load(keys, count, destination, availability):
            try:
                indices = np.ctypeslib.as_array(keys, shape=(count * 3,)).reshape(count, 3)
                tiles = np.ctypeslib.as_array(
                    (C.c_uint8 * (count * tile_bytes)).from_address(destination),
                ).reshape(count, *shape)
                available = np.ctypeslib.as_array((C.c_uint8 * count).from_address(availability))
                field.fill_tiles(indices, tiles, available, partial=partial)
                return 0
            except BaseException as error:
                self.error = error
                return 1

        self.callback = load

    def check(self, status):
        if self.error is not None:
            error, self.error = self.error, None
            raise error
        check(status)


class ResidentCT:
    def __init__(self, lib, loader, bounds, shape):
        self.lib = lib
        self.handle = C.c_void_p()
        p = C.c_void_p
        self.lib.sheet_ct_create.argtypes = [p, p, TileLoader.signature, C.POINTER(p)]
        self.lib.sheet_ct_free.argtypes = [p]
        self.lib.sheet_ct_free.restype = None
        self.lib.sheet_ct_trim.argtypes = [p]
        self.lib.sheet_ct_queries.argtypes = [p, p, p, C.c_int, C.c_float, p, p, p]
        bounds = np.asarray(bounds, np.int32)
        volume = np.asarray(shape, np.int32)
        check(self.lib.sheet_ct_create(
            ptr(bounds), ptr(volume), loader.callback, C.byref(self.handle),
        ))
        self.loader = loader

    def __enter__(self):
        return self

    def trim(self):
        self.loader.check(self.lib.sheet_ct_trim(self.handle))

    def query(self, xyz, reference, search):
        xyz = np.ascontiguousarray(xyz, np.float32)
        reference = np.ascontiguousarray(reference, np.float32)
        points, normals = np.empty_like(xyz), np.empty_like(xyz)
        scores = np.empty(len(xyz), np.float32)
        if len(xyz):
            self.loader.check(self.lib.sheet_ct_queries(
                self.handle, ptr(xyz), ptr(reference), len(xyz), search,
                ptr(points), ptr(normals), ptr(scores),
            ))
        return points, normals, scores

    def __exit__(self, *_):
        self.lib.sheet_ct_free(self.handle)
        self.handle = C.c_void_p()


class Corridor:
    """Persistent GPU triangle grid, with fail-closed capacity limits.

    Foreign means a different reconstructed sheet owner. Distances are lower
    bounds capped at one grid cell; they say nothing about undiscovered sheets.
    """

    def __init__(self, cfg, triangle_capacity, node_capacity, point_capacity=4096):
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
        self.point_capacity = point_capacity
        self.lib.corridor_grid_distance.argtypes = [
            C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_void_p,
        ]
        self.lib.corridor_grid_triangle_min.argtypes = [
            C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.POINTER(C.c_float),
        ]
        xy, zb = cfg["xy_bounds"], cfg["z_bounds"]
        origin = np.array([xy[0] - 64, xy[1] - 64, zb[0] - 64], np.float32)
        extent = np.array([xy[2], xy[3], zb[1]]) + 64 - origin
        dims = np.ascontiguousarray(np.ceil(extent / 8), np.int32)
        check(
            self.lib.corridor_grid_create(
                triangle_capacity,
                node_capacity,
                point_capacity,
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

    def distances(self, points, owner=-1):
        points = np.ascontiguousarray(points, np.float32)
        distance = np.empty(len(points), np.float32)
        for first in range(0, len(points), self.point_capacity):
            region = slice(first, first + self.point_capacity)
            check(self.lib.corridor_grid_distance(
                self.handle, len(points[region]), ptr(points[region]), owner, ptr(distance[region]),
            ))
        return distance

    def minimum_triangle_bound(self, triangles, owner):
        """Subtract the barycentric net covering radius on the GPU."""
        bound = C.c_float()
        check(self.lib.corridor_grid_triangle_min(
            self.handle, ptr(triangles), len(triangles), owner, C.byref(bound),
        ))
        if np.isneginf(bound.value):
            raise ValueError("Malformed chart: triangle edge exceeds 48 voxels")
        return bound.value
