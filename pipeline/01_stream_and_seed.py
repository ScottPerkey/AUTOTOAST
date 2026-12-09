"""Native S3 Zarr level-0 cache and 3D tensor-oriented ridge chains.

Only source CT is downloaded. Missing requests fail loudly; only HTTP 404 is
interpreted as the source-declared fill value. Existing chunks are never evicted.
"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import ctypes as C
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
from threading import Lock
import time

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from urllib3.util.retry import Retry

from run_pipeline import (
    NO_PATCH_GEOMETRY, ROOT, atomic_json, check, configuration, library, ptr, stage_output,
)

SOURCE = "s3://vesuvius-challenge-open-data/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/0"
BULK_WORKERS = 64
METADATA = dict(
    shape=[37076, 15229, 15229],
    chunks=[128, 128, 128],
    dtype="|u1",
    fill_value=0,
    order="C",
    filters=None,
    dimension_separator="/",
    compressor=None,
    zarr_format=2,
)


PHERC0306B_SOURCE = (
    "s3://vesuvius-challenge-open-data/PHerc0306B/volumes/"
    "20250521133212-8.640um-1.2m-116keV-masked.zarr/0"
)
PHERC0306B_METADATA = dict(METADATA, shape=[15898, 8849, 8849])


def open_native_ct(cfg):
    scan = cfg.get("scan", "PHerc1667")
    if scan == "PHerc0306B":
        return NativeCT(offline=cfg["offline"], cache=ROOT / "ct_cache/PHerc0306B",
                        source=PHERC0306B_SOURCE, metadata=PHERC0306B_METADATA)
    ranking = ROOT / "outputs/scroll_cleanliness_ranking.json"
    if scan != "PHerc1667" and ranking.is_file():
        data = json.loads(ranking.read_text())
        for entry in data.get("ranked", []):
            if entry.get("scan") == scan:
                src = entry["source"].rstrip("/") + "/0"
                meta = dict(METADATA, shape=list(entry["shape_zyx"]))
                return NativeCT(offline=cfg["offline"], cache=ROOT / "ct_cache" / scan,
                                source=src, metadata=meta)
    return NativeCT(offline=cfg["offline"])


class NativeCT:
    """Bounded ROI reads, on-demand disk caching, and a 64 MiB chunk LRU.

    Cache paths in the manifest are relative to ct_cache, making it movable.
    A chunk's SHA-256 is verified once per reader before it enters the LRU.
    """

    def __init__(self, offline=False, cache=None, *, source=SOURCE, metadata=None):
        metadata = METADATA if metadata is None else metadata
        self.cache = Path(cache) if cache else ROOT / "ct_cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        (self.cache / "chunks").mkdir(exist_ok=True)
        self.manifest_path = self.cache / "cached_native_chunks.json"
        self.manifest = (
            json.loads(self.manifest_path.read_text())
            if self.manifest_path.exists()
            else dict(
                identity=dict(source=source, metadata=metadata), chunks={}, records={}
            )
        )
        if self.manifest["identity"] != dict(source=source, metadata=metadata):
            raise ValueError(
                "Cache source must match the pinned Zarr CT identity"
            )
        self.meta = self.manifest["identity"]["metadata"]
        self.shape = np.array(self.meta["shape"])
        self.chunks = np.array(self.meta["chunks"])
        self.offline = offline
        self.memory = OrderedDict()
        self.lock = Lock()
        self.workers = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ct-chunk")
        self.session = requests.Session()
        retries = Retry(total=5, status_forcelist=(429, 500, 502, 503, 504),
                        backoff_factor=0.5)
        self.session.mount("https://", HTTPAdapter(
            pool_connections=BULK_WORKERS, pool_maxsize=BULK_WORKERS,
            max_retries=retries, pool_block=True,
        ))
        self.chunk_bytes = int(np.prod(self.chunks))
        self.url = (
            "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
            + source.split("/", 3)[3]
        )
        self.live_checked = False
        self.dirty = False
        self.downloaded = 0
        self.roi_bytes_read = 0

    def request(self, suffix):
        with self.session.get(f"{self.url}/{suffix}", timeout=(10, 60),
                              stream=True) as response:
            response.raise_for_status()
            return response.content

    def close(self):
        self.workers.shutdown()
        self.session.close()

    def chunk_ranges(self, low, high):
        """Validate half-open ZYX bounds and return the intersecting chunk ranges."""
        if np.any(low < 0) or np.any(high > self.shape) or np.any(high <= low):
            raise ValueError(f"CT bounds outside source: {low[::-1]} .. {high[::-1]}")
        return [range(int(a // c), int((b - 1) // c) + 1)
                for a, b, c in zip(low, high, self.chunks)]

    def missing(self, index):
        key = ",".join(map(str, index))
        name = self.manifest["chunks"].get(key)
        return (not name or key not in self.manifest.get("records", {})
                or not (self.cache / name).is_file())

    def reload_manifest(self):
        if self.manifest_path.is_file():
            manifest = json.loads(self.manifest_path.read_text())
            if manifest["identity"] != self.manifest["identity"]:
                raise ValueError("Cache source changed")
            self.manifest = manifest

    def prewarm(self, bounds):
        """Populate unique native chunks for XYZ boxes without allocating an ROI."""
        if self.offline:
            raise ValueError("Bulk pre-warm requires an online reader")
        start = time.perf_counter()
        keys = sorted({
            index
            for low, high in bounds
            for index in itertools.product(*self.chunk_ranges(
                np.asarray(low, int)[::-1], np.asarray(high, int)[::-1],
            ))
        })
        with (self.cache / ".chunks.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.reload_manifest()
            pending = [key for key in keys if self.missing(key)]
            print(f"CT pre-warm: {len(pending):,} missing of {len(keys):,} unique chunks",
                  flush=True)
            downloaded = fills = 0
            with ThreadPoolExecutor(max_workers=BULK_WORKERS,
                                    thread_name_prefix="ct-prewarm") as workers:
                # Checkpoint the manifest and bound queued work for large slabs.
                for offset in range(0, len(pending), 4096):
                    try:
                        for size in workers.map(self.fetch_chunk, pending[offset:offset + 4096]):
                            downloaded += size
                            fills += size == 0
                    except BaseException:
                        workers.shutdown(wait=True, cancel_futures=True)
                        raise
                    finally:
                        self.flush()
                    print(f"CT pre-warm: {min(offset + 4096, len(pending)):,}/"
                          f"{len(pending):,} chunks, {downloaded / 1e6:.1f} MB in "
                          f"{time.perf_counter() - start:.1f} s", flush=True)
        elapsed = time.perf_counter() - start
        return dict(required_chunks=len(keys), cached_chunks=len(keys) - len(pending),
                    fetched_chunks=len(pending) - fills, fill_chunks=fills,
                    payload_bytes=downloaded, wall_seconds=elapsed,
                    megabytes_per_second=downloaded / 1e6 / elapsed)

    def flush(self):
        if self.dirty:
            directory = os.open(self.cache / "chunks", os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            atomic_json(self.manifest_path, self.manifest)
            self.dirty = False

    def fetch_chunk(self, index, *, return_data=False):
        """Validate and publish a missing chunk under the cache writer lock."""
        key = ",".join(map(str, index))
        name = "chunks/" + "_".join(map(str, index)) + ".chunk"
        path = self.cache / name
        interrupted = path.exists() and key not in self.manifest["chunks"]
        with self.lock:
            if not self.live_checked:
                if json.loads(self.request(".zarray")) != self.meta:
                    raise ValueError("Live Zarr metadata differs from the pinned source")
                self.live_checked = True
        suffix = self.meta["dimension_separator"].join(map(str, index))
        try:
            data = self.request(suffix)
            payload_bytes = len(data)
        except requests.HTTPError as error:
            if error.response.status_code != 404:
                raise
            data = bytes([self.meta["fill_value"]]) * self.chunk_bytes
            payload_bytes = 0
        if len(data) != self.chunk_bytes:
            raise ValueError(f"Unexpected native CT chunk size: {key}")
        if interrupted and path.read_bytes() != data:
            raise ValueError(f"Interrupted CT chunk differs from the pinned source: {key}")
        record = dict(path=name, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        if not interrupted:
            temporary = path.with_suffix(".partial")
            with temporary.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
        with self.lock:
            self.manifest["chunks"][key] = name
            self.manifest.setdefault("records", {})[key] = record
            self.downloaded += 1
            self.dirty = True
        return data if return_data else payload_bytes

    def chunk(self, index):
        key = ",".join(map(str, index))
        with self.lock:
            if key in self.memory:
                self.memory.move_to_end(key)
                return self.memory[key]
        name = "chunks/" + "_".join(map(str, index)) + ".chunk"
        path = self.cache / self.manifest["chunks"].get(key, name)
        record = self.manifest.get("records", {}).get(key)
        if not path.exists() or (not record and key not in self.manifest["chunks"] and not self.offline):
            if self.offline:
                raise FileNotFoundError(f"Missing native CT chunk {key} (offline)")
            data = self.fetch_chunk(index, return_data=True)
        else:
            if not record:
                raise ValueError(f"No integrity record for CT chunk {key}")
            data = path.read_bytes()
            if len(data) != self.chunk_bytes or hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError(f"Native CT chunk size/hash mismatch: {path}")
        result = np.frombuffer(data, dtype=np.uint8).reshape(tuple(self.chunks))
        with self.lock:
            self.memory[key] = result
            while len(self.memory) > 32:
                self.memory.popitem(last=False)
        return result

    def read(self, low, high):
        """Read half-open XYZ bounds into a uint8 ZYX array."""
        return self.read_many([(low, high)])[0]

    def read_many(self, bounds, *, outputs=None):
        """Read chunk intersections into ZYX arrays or caller-provided views."""
        jobs = {}
        results = []
        voxels = 0
        for i, (low, high) in enumerate(bounds):
            low, high = np.asarray(low, int)[::-1], np.asarray(high, int)[::-1]
            ranges = self.chunk_ranges(low, high)
            voxels += int(np.prod(high - low, dtype=np.int64))
            if voxels > 256 * 1024 * 1024:
                raise MemoryError("Read smaller CT slabs: limit is 256 Mi voxels per read")
            shape = tuple(high - low)
            result = np.empty(shape, np.uint8) if outputs is None else outputs[i]
            if result.shape != shape or result.dtype != np.uint8:
                raise ValueError("CT destination must match its ZYX region and uint8 dtype")
            results.append(result)
            for key in itertools.product(*ranges):
                origin = np.array(key) * self.chunks
                left = np.maximum(low, origin)
                right = np.minimum(high, origin + self.chunks)
                dst = tuple(slice(a, b) for a, b in zip(left - low, right - low))
                src = tuple(slice(a, b) for a, b in zip(left - origin, right - origin))
                jobs.setdefault(key, []).append((result, dst, src))
        keys = list(jobs)

        # Only cache misses hold the process-wide writer lock. Reload under
        # that lock so an overlapping process can reuse already-published CT.
        write = not self.offline and any(self.missing(key) for key in keys)
        with ((self.cache / ".chunks.lock").open("a") if write else nullcontext()) as lock:
            if write:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.reload_manifest()
            try:
                # Keep at most eight pending payloads, independently of ROI size.
                for start in range(0, len(keys), 8):
                    batch = keys[start:start + 8]
                    with self.lock:
                        names = [",".join(map(str, key)) for key in batch]
                        cached = [self.memory.get(name) for name in names]
                        for name, data in zip(names, cached):
                            if data is not None:
                                self.memory.move_to_end(name)
                    futures = [self.workers.submit(self.chunk, key) if data is None else None
                               for key, data in zip(batch, cached)]
                    try:
                        for key, data, future in zip(batch, cached, futures):
                            chunk = future.result() if future is not None else data
                            for result, dst, src in jobs[key]:
                                result[dst] = chunk[src]
                    finally:
                        for future in futures:
                            if future is not None:
                                future.exception()
            finally:
                self.flush()
        self.roi_bytes_read += voxels
        return results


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


class TileLoader:
    signature = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_int), C.c_int, C.c_void_p, C.c_void_p)

    def __init__(self, field, *, partial=False):
        self.error = None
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


class SeedField(ResidentCT):
    def __init__(self, reader, xy, zb):
        lib = library("libhip_sheet_geometry.so")
        p, i = C.c_void_p, C.c_int
        lib.sheet_seed_queries.argtypes = [p, p, i, p, p, p]
        lib.sheet_trace_anchors.argtypes = [p, p, p, i, p, p, p, p, p]
        x0, y0, x1, y1 = xy
        # A prediction can step beyond the trace bounds before it is rejected.
        bounds = [x0-16, y0-16, zb[0]-16, x1+16, y1+16, zb[1]+16]
        super().__init__(lib, TileLoader(RidgeField(reader)), bounds, reader.shape[::-1])

    def query(self, xyz):
        xyz = np.ascontiguousarray(xyz, np.float32)
        points, normals = np.empty_like(xyz), np.empty_like(xyz)
        scores = np.empty(len(xyz), np.float32)
        if len(xyz):
            self.loader.check(self.lib.sheet_seed_queries(
                self.handle, ptr(xyz), len(xyz), ptr(points), ptr(normals), ptr(scores),
            ))
        return points, normals, scores

    def trace_anchors(self, starts, normals, low, high):
        count = len(starts)
        bounds = np.array([*low, *high], np.float32)
        points = np.empty((count, 512, 3), np.float32)
        directions = np.empty_like(points)
        supported = np.empty((count, 512), bool)
        lengths = np.empty((2, count), np.int32)
        self.loader.check(self.lib.sheet_trace_anchors(
            self.handle, ptr(starts), ptr(normals), count, ptr(bounds), ptr(points),
            ptr(directions), ptr(supported), ptr(lengths),
        ))
        points[:, 255], directions[:, 255], supported[:, 255] = starts, normals, True
        chains = []
        for i, (left, right) in enumerate(lengths.T):
            span = slice(255 - left, 256 + right)
            chains.append(list(zip(points[i, span], directions[i, span], supported[i, span])))
        return chains


def detect_seeds(field, xy, zb, z, max_seeds):
    x0, y0, x1, y1 = xy
    yy, xx = np.mgrid[y0 + 12:y1 - 12:4, x0 + 12:x1 - 12:4]
    queries = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, z)))
    points, directions, score = field.query(queries)
    score[np.abs(directions[:, 2]) > 0.75] = 0
    # Limit candidates per spatial bucket so a bright region cannot dominate
    # the shortlist. Rank resulting chains by supported extent.
    buckets = set()
    shortlist = []
    limit = max(96, max_seeds * 32) if max_seeds else None
    for i in np.argsort(score)[::-1]:
        if score[i] <= 0 or (limit is not None and len(shortlist) >= limit):
            break
        bucket = tuple(np.floor(points[i, :2] / 80).astype(int))
        if bucket in buckets:
            continue
        buckets.add(bucket)
        shortlist.append(i)
    if not shortlist:
        return [], int((score > 0).sum())
    chains = field.trace_anchors(
        points[shortlist], directions[shortlist],
        np.array([x0, y0, zb[0]]) + [4, 4, 0],
        np.array([x1, y1, zb[1]]) - [4, 4, 0],
    )
    seeds = []
    trees = []
    def verified_span(chain):
        if len(chain) < 12:
            return []
        pts = np.asarray([p[0] for p in chain], np.float32)
        traced_n = np.asarray([p[1] for p in chain], np.float32)
        raw_pts, raw_n, raw_score = field.query(pts)
        disp = np.linalg.norm(raw_pts - pts, axis=-1)
        align = np.abs(np.sum(raw_n * traced_n, axis=-1))
        ok = (raw_score > 0) & (disp <= 0.75) & (align >= 0.90) & (np.abs(raw_n[:, 2]) <= 0.75)
        best = []
        cur = []
        for idx, is_ok in enumerate(ok):
            if is_ok:
                cur.append((pts[idx], raw_n[idx], True))
                if len(cur) > len(best):
                    best = cur
            else:
                cur = []
        return best

    chains = [verified_span(c) for c in chains]
    for chain in sorted(chains, key=lambda c: sum(p[2] for p in c), reverse=True):
        if len(chain) < 12:
            continue
        xyz = np.asarray([p[0] for p in chain])
        if any((tree.query(xyz)[0] < 8).any() for tree in trees):
            continue
        trees.append(cKDTree(xyz))
        seeds.append(dict(
            id=f"sheet_{len(seeds) + 1:04d}",
            xyz=xyz.tolist(),
            normals=[p[1].tolist() for p in chain],
            supported=[bool(p[2]) for p in chain],
            seed_z=z,
        ))
        if max_seeds and len(seeds) >= max_seeds:
            break
    return seeds, int((score > 0).sum())


def main():
    out = stage_output()
    cfg = configuration(out)
    reader = open_native_ct(cfg)
    with SeedField(reader, cfg["xy_bounds"], cfg["z_bounds"]) as field:
        seeds, hits = detect_seeds(
            field, cfg["xy_bounds"], cfg["z_bounds"], cfg["seed_z"], cfg["max_seeds"],
        )
    atomic_json(out / "seeds.json", seeds)
    atomic_json(out / "anchors_3d.json", seeds)
    atomic_json(out / "01_report.json", dict(
        tensor_sigma=1, normal_direction_nms=True, nms_queries=hits,
        seed_count=len(seeds), absolute_brightness_threshold=False,
        ct_only=True, source=reader.manifest["identity"]["source"], level=0, downloaded_chunks=reader.downloaded,
        roi_bytes_read=reader.roi_bytes_read,
    ))
    if not seeds:
        print("No oriented CT ridge chains found in the seed ROI", flush=True)
        raise SystemExit(NO_PATCH_GEOMETRY)
    print(f"Detected {len(seeds)} CT-only 3D ridge chains", flush=True)


if __name__ == "__main__":
    main()
