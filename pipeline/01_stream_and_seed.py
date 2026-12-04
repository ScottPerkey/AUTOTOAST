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
import urllib.error
import urllib.request

import numpy as np
from scipy.spatial import cKDTree

from run_pipeline import (
    NO_PATCH_GEOMETRY, ROOT, atomic_json, check, configuration, library, ptr, stage_output,
)

SOURCE = "s3://vesuvius-challenge-open-data/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/0"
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


class NativeCT:
    """Bounded ROI reads, on-demand disk caching, and a 64 MiB chunk LRU.

    Cache paths in the manifest are relative to ct_cache, making it movable.
    A chunk's SHA-256 is verified once per reader before it enters the LRU.
    """

    def __init__(self, offline=False, cache=None):
        self.cache = Path(cache) if cache else ROOT / "ct_cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        (self.cache / "chunks").mkdir(exist_ok=True)
        self.manifest_path = self.cache / "cached_native_chunks.json"
        self.manifest = (
            json.loads(self.manifest_path.read_text())
            if self.manifest_path.exists()
            else dict(
                identity=dict(source=SOURCE, metadata=METADATA), chunks={}, records={}
            )
        )
        if self.manifest["identity"] != dict(source=SOURCE, metadata=METADATA):
            raise ValueError(
                "Cache source must match the pinned native level-0 CT identity"
            )
        self.meta = self.manifest["identity"]["metadata"]
        self.shape = np.array(self.meta["shape"])
        self.chunks = np.array(self.meta["chunks"])
        self.offline = offline
        self.memory = OrderedDict()
        self.lock = Lock()
        self.workers = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ct-chunk")
        self.chunk_bytes = int(np.prod(self.chunks))
        self.url = (
            "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
            + SOURCE.split("/", 3)[3]
        )
        self.live_checked = False
        self.dirty = False
        self.downloaded = 0

    def request(self, suffix):
        for attempt in range(3):
            try:
                with urllib.request.urlopen(
                    self.url + "/" + suffix, timeout=60
                ) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                if error.code == 404 or attempt == 2:
                    raise
            except (OSError, TimeoutError):
                if attempt == 2:
                    raise
            time.sleep(attempt + 1)

    def flush(self):
        if self.dirty:
            directory = os.open(self.cache / "chunks", os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            atomic_json(self.manifest_path, self.manifest)
            self.dirty = False

    def chunk(self, index):
        key = ",".join(map(str, index))
        with self.lock:
            if key in self.memory:
                self.memory.move_to_end(key)
                return self.memory[key]
        name = "chunks/" + "_".join(map(str, index)) + ".chunk"
        path = self.cache / self.manifest["chunks"].get(key, name)
        record = self.manifest.get("records", {}).get(key)
        exists = path.exists()
        # A stopped reader may have renamed a chunk before flushing its
        # manifest. Verify those unregistered bytes against the pinned source.
        interrupted = exists and not record and key not in self.manifest["chunks"]
        if not exists or (interrupted and not self.offline):
            if self.offline:
                raise FileNotFoundError(f"Missing native CT chunk {key} (offline)")
            with self.lock:
                if not self.live_checked:
                    if json.loads(self.request(".zarray")) != self.meta:
                        raise ValueError(
                            "Live Zarr metadata differs from the pinned source"
                        )
                    self.live_checked = True
            suffix = self.meta["dimension_separator"].join(map(str, index))
            try:
                data = self.request(suffix)
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                data = np.full(
                    tuple(self.chunks), self.meta["fill_value"], np.uint8
                ).tobytes()
            if len(data) != self.chunk_bytes:
                raise ValueError(f"Unexpected native CT chunk size: {key}")
            if interrupted and path.read_bytes() != data:
                raise ValueError(f"Interrupted CT chunk differs from the pinned source: {key}")
            record = dict(
                path=name, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)
            )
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

    def read_many(self, bounds):
        """Group ROI transfers by chunk, with a 256 Mi-voxel output limit."""
        jobs = {}
        results = []
        voxels = 0
        for low, high in bounds:
            low, high = np.asarray(low, int)[::-1], np.asarray(high, int)[::-1]
            if np.any(low < 0) or np.any(high > self.shape) or np.any(high <= low):
                raise ValueError(f"CT bounds outside source: {low[::-1]} .. {high[::-1]}")
            voxels += int(np.prod(high - low, dtype=np.int64))
            if voxels > 256 * 1024 * 1024:
                raise MemoryError("Read smaller CT slabs: limit is 256 Mi voxels per read")
            result = np.empty(tuple(high - low), np.uint8)
            results.append(result)
            ranges = [
                range(int(a // c), int((b - 1) // c) + 1)
                for a, b, c in zip(low, high, self.chunks)
            ]
            for key in itertools.product(*ranges):
                origin = np.array(key) * self.chunks
                left = np.maximum(low, origin)
                right = np.minimum(high, origin + self.chunks)
                dst = tuple(slice(a, b) for a, b in zip(left - low, right - low))
                src = tuple(slice(a, b) for a, b in zip(left - origin, right - origin))
                jobs.setdefault(key, []).append((result, dst, src))
        keys = list(jobs)

        def missing(index):
            key = ",".join(map(str, index))
            record = self.manifest.get("records", {}).get(key)
            return not record or not (self.cache / self.manifest["chunks"][key]).is_file()

        # Only cache misses hold the process-wide writer lock. Reload under
        # that lock so an overlapping process can reuse already-published CT.
        write = not self.offline and any(missing(key) for key in keys)
        with ((self.cache / ".chunks.lock").open("a") if write else nullcontext()) as lock:
            if write:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if self.manifest_path.is_file():
                    self.manifest = json.loads(self.manifest_path.read_text())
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
        return results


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


def trace_anchors(field, starts, normals, low, high):
    """Transport each chain tangent in 3D and snap along the tensor normal."""
    halves = []
    for sign, steps in ((-1, 255), (1, 256)):
        points, n = starts.copy(), normals.copy()
        tangent = unit(np.cross([0, 0, 1], n)) * sign
        active = np.ones(len(starts), bool)
        gaps = np.zeros(len(starts), int)
        histories = [[(p, normal, True)] for p, normal in zip(starts, normals)]
        for _ in range(steps):
            ids = np.flatnonzero(active)
            if not len(ids):
                break
            v = unit(tangent_part(tangent[ids], n[ids]))
            predicted = points[ids] + 4 * v
            snapped, new_n, strength = field.query(predicted, n[ids], search=2)
            hit = strength > 0
            gaps[ids] = np.where(hit, 0, gaps[ids] + 1)
            keep = (gaps[ids] <= 6) & ((snapped >= low) & (snapped < high)).all(axis=1)
            active[ids] = keep
            # Transport the old direction and gently favor the horizontal
            # circumferential direction in the current 3D tangent plane.
            azimuth = unit(np.cross([0, 0, 1], new_n)) * sign
            tangent[ids] = unit(0.75 * tangent_part(v, new_n) + 0.25 * azimuth)
            points[ids], n[ids] = snapped, new_n
            for index, p, normal, supported in zip(ids[keep], snapped[keep], new_n[keep], hit[keep]):
                histories[index].append((p, normal, supported))
        for history in histories:
            while not history[-1][2]:
                history.pop()
        halves.append(histories)
    return [left[:0:-1] + right for left, right in zip(*halves)]


def detect_seeds(field, xy, zb, z, max_seeds):
    x0, y0, x1, y1 = xy
    yy, xx = np.mgrid[y0 + 12:y1 - 12:4, x0 + 12:x1 - 12:4]
    queries = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, z)))
    points, directions, score = field.query(queries, search=3)
    score[np.abs(directions[:, 2]) > 0.8] = 0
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
    chains = trace_anchors(
        field, points[shortlist], directions[shortlist],
        np.array([x0, y0, zb[0]]) + [4, 4, 0],
        np.array([x1, y1, zb[1]]) - [4, 4, 0],
    )
    seeds = []
    trees = []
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
    reader = NativeCT(offline=cfg["offline"])
    seeds, hits = detect_seeds(
        RidgeField(reader), cfg["xy_bounds"], cfg["z_bounds"],
        cfg["seed_z"], cfg["max_seeds"],
    )
    atomic_json(out / "seeds.json", seeds)
    atomic_json(out / "anchors_3d.json", seeds)
    atomic_json(out / "01_report.json", dict(
        tensor_sigma=1, normal_direction_nms=True, nms_queries=hits,
        seed_count=len(seeds), absolute_brightness_threshold=False,
        ct_only=True, source=SOURCE, level=0, downloaded_chunks=reader.downloaded,
    ))
    if not seeds:
        print("No oriented CT ridge chains found in the seed ROI", flush=True)
        raise SystemExit(NO_PATCH_GEOMETRY)
    print(f"Detected {len(seeds)} CT-only 3D ridge chains", flush=True)


if __name__ == "__main__":
    main()
