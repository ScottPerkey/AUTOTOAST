"""Native Zarr I/O with bounded ROI reads and a persistent chunk cache."""

import atexit
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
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
from urllib3.util.retry import Retry

from pipeline.common import atomic_json
from pipeline.profiles import ROOT, resolve_profile

_DEFAULT_PROFILE = resolve_profile()
SOURCE = _DEFAULT_PROFILE["source"]
METADATA = _DEFAULT_PROFILE["metadata"]
BULK_WORKERS = 64


def open_native_ct(cfg):
    profile = resolve_profile(cfg)
    return NativeCT(offline=cfg["offline"], cache=ROOT / profile["cache_dir"],
                    source=profile["source"], metadata=profile["metadata"],
                    native_z_stop=cfg.get("native_z_stop"))


def log_accessed_chunks(path, chunks):
    if chunks:
        with open(path, "a") as log:
            fcntl.flock(log, fcntl.LOCK_EX)
            log.writelines(f"{z},{y},{x}\n" for z, y, x in sorted(chunks))


class NativeCT:
    """Bounded ROI reads, on-demand disk caching, and a 64 MiB chunk LRU.

    Cache paths in the manifest are relative to ct_cache, making it movable.
    A chunk's SHA-256 is verified once per reader before it enters the LRU.
    """

    def __init__(self, offline=False, cache=None, *, source=SOURCE, metadata=None, native_z_stop=None):
        metadata = METADATA if metadata is None else metadata
        self.cache = Path(cache) if cache else ROOT / _DEFAULT_PROFILE["cache_dir"]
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
        if native_z_stop is not None and not 0 < native_z_stop <= self.shape[0]:
            raise ValueError("Invalid native CT Z limit")
        self.native_z_stop = native_z_stop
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
        chunk_log = os.environ.get("AUTOTOAST_CT_CHUNK_LOG")
        self.accessed_chunks = set() if chunk_log else None
        if chunk_log:
            atexit.register(log_accessed_chunks, chunk_log, self.accessed_chunks)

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
        self.check_chunk_z((high[0] - 1) // self.chunks[0])
        return [range(int(a // c), int((b - 1) // c) + 1)
                for a, b, c in zip(low, high, self.chunks)]

    def check_xyz_z(self, xyz):
        if self.native_z_stop is None:
            return
        z = np.asarray(xyz)[..., 2]
        if not np.isfinite(z).all() or np.any(z >= self.native_z_stop):
            raise ValueError(f"Native CT coordinate reaches forbidden Z >= {self.native_z_stop}")

    def check_chunk_z(self, index_z):
        if self.native_z_stop is not None and (index_z + 1) * self.chunks[0] > self.native_z_stop:
            raise ValueError(f"Native CT chunk intersects forbidden Z >= {self.native_z_stop}")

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
        self.check_chunk_z(index[0])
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
        self.check_chunk_z(index[0])
        key = ",".join(map(str, index))
        with self.lock:
            if self.accessed_chunks is not None:
                self.accessed_chunks.add(index)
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
