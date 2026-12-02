"""Native S3 Zarr level-0 cache and brightness-independent DoG ridge seeds.

Only source CT is downloaded. Missing requests fail loudly; only HTTP 404 is
interpreted as the source-declared fill value. Existing chunks are never evicted.
"""

from collections import OrderedDict
import hashlib
import itertools
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
from scipy import ndimage as ndi

from run_pipeline import ROOT, atomic_json, configuration, stage_output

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
            atomic_json(self.manifest_path, self.manifest)
            self.dirty = False

    def chunk(self, index):
        key = ",".join(map(str, index))
        if key in self.memory:
            self.memory.move_to_end(key)
            return self.memory[key]
        name = "chunks/" + "_".join(map(str, index)) + ".chunk"
        path = self.cache / self.manifest["chunks"].get(key, name)
        record = self.manifest.get("records", {}).get(key)
        if not path.exists():
            if self.offline:
                raise FileNotFoundError(f"Missing native CT chunk {key} (offline)")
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
            record = dict(
                path=name, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)
            )
            temporary = path.with_suffix(".partial")
            temporary.write_bytes(data)
            temporary.replace(path)
            self.manifest["chunks"][key] = name
            self.manifest.setdefault("records", {})[key] = record
            self.downloaded += 1
            self.dirty = True
        if not record:
            raise ValueError(f"No integrity record for CT chunk {key}")
        data = path.read_bytes()
        if (
            len(data) != int(np.prod(self.chunks))
            or hashlib.sha256(data).hexdigest() != record["sha256"]
        ):
            raise ValueError(f"Native CT chunk size/hash mismatch: {path}")
        result = np.frombuffer(data, dtype=np.uint8).reshape(tuple(self.chunks))
        self.memory[key] = result
        while len(self.memory) > 32:
            self.memory.popitem(last=False)
        return result

    def read(self, low, high):
        """Read half-open XYZ bounds into a uint8 ZYX array (<=64 Mi voxels)."""
        low, high = np.asarray(low, int)[::-1], np.asarray(high, int)[::-1]
        if np.any(low < 0) or np.any(high > self.shape) or np.any(high <= low):
            raise ValueError(f"CT bounds outside source: {low[::-1]} .. {high[::-1]}")
        if np.prod(high - low, dtype=np.int64) > 256 * 1024 * 1024:
            raise MemoryError("Read a smaller CT slab: limit is 64 Mi voxels per read")
        result = np.empty(tuple(high - low), np.uint8)
        ranges = [
            range(int(a // c), int((b - 1) // c) + 1)
            for a, b, c in zip(low, high, self.chunks)
        ]
        try:
            for key in itertools.product(*ranges):
                chunk = self.chunk(key)
                origin = np.array(key) * self.chunks
                left, right = np.maximum(low, origin), np.minimum(
                    high, origin + self.chunks
                )
                dst = tuple(
                    slice(int(a), int(b)) for a, b in zip(left - low, right - low)
                )
                src = tuple(
                    slice(int(a), int(b)) for a, b in zip(left - origin, right - origin)
                )
                result[dst] = chunk[src]
        finally:
            self.flush()
        return result


def detect_seeds(image, origin, z, max_seeds=0):
    """DoG crests, gradient-normal NMS, and ordered 4-voxel seed arcs.

    A contrast threshold is estimated from the DoG, never absolute CT brightness.
    Contours order the candidate arcs; normal searches snap them to actual NMS
    crests. Geometry is obtained solely from this CT plane.
    """
    image = image.astype(np.float32)
    dog = image - ndi.gaussian_filter(image, 4, mode="nearest")
    gy, gx = np.gradient(ndi.gaussian_filter(dog, 0.7))
    length = np.hypot(gx, gy)
    nx, ny = gx / np.maximum(length, 1e-6), gy / np.maximum(length, 1e-6)
    yy, xx = np.indices(image.shape, dtype=np.float32)
    plus = ndi.map_coordinates(dog, [yy + ny, xx + nx], order=1, mode="nearest")
    minus = ndi.map_coordinates(dog, [yy - ny, xx - nx], order=1, mode="nearest")
    threshold = max(2.0, float(np.median(np.abs(dog - np.median(dog)))) * 1.5)
    crest = (dog > threshold) & (dog >= plus) & (dog >= minus)
    contours, _ = cv2.findContours(
        (dog > threshold).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    seeds = []
    distance, nearest = ndi.distance_transform_edt(~crest, return_indices=True)
    candidates = []
    for contour in sorted(contours, key=len, reverse=True):
        points = contour[:, 0].astype(np.float64)
        if len(points) < 64:
            continue
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        windows = []
        for begin in np.arange(0, max(1.0, arc[-1] - 64), 512.0):
            span = min(2044.0, arc[-1] - begin)
            if span < 64.0:
                continue
            positions = begin + np.arange(0, span + 0.01, 4.0)
            if positions[-1] > arc[-1]:
                continue
            xy = np.stack(
                [np.interp(positions, arc, points[:, i]) for i in range(2)], axis=1
            )
            ix = np.rint(xy[:, 0]).astype(int)
            iy = np.rint(xy[:, 1]).astype(int)
            if (distance[iy, ix] > 8).mean() > 0.15:
                continue
            xy = np.stack([nearest[1, iy, ix], nearest[0, iy, ix]], axis=1).astype(
                float
            )
            xy = ndi.gaussian_filter1d(xy, 0.8, axis=0)
            step = np.diff(xy, axis=0)
            lengths = np.linalg.norm(step, axis=1)
            if lengths.min() < 1.8 or lengths.max() > 6.5:
                continue
            direction = step / lengths[:, None]
            alignment = (direction[:-1] * direction[1:]).sum(axis=1)
            if alignment.min() < 0.45:
                continue
            if (xy.min(axis=0) < 16).any() or (
                xy.max(axis=0) > np.array(image.shape[::-1]) - 17
            ).any():
                continue
            # Reparameterize the snapped crest at the fitter's native 4-voxel spacing.
            curve_arc = np.r_[0.0, np.cumsum(lengths)]
            target = np.arange(0, curve_arc[-1] + 0.01, 4.0)
            if len(target) < 12:
                continue
            xy = np.stack(
                [np.interp(target, curve_arc, xy[:, i]) for i in range(2)], axis=1
            )
            tangent = np.gradient(xy, axis=0)
            normal = np.c_[-tangent[:, 1], tangent[:, 0], np.zeros(len(xy))]
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
            xyz = np.c_[xy + origin, np.full(len(xy), z)]
            windows.append((float(alignment.mean()), xyz, normal))
        for w in windows:
            candidates.append(w)
    for _, xyz, normal in sorted(candidates, key=lambda item: (len(item[1]), item[0]), reverse=True):
        if any(
            np.min(
                np.linalg.norm(
                    np.asarray(s["xyz"])[:, None, :] - xyz[None, :, :], axis=-1
                )
            )
            < 8
            for s in seeds
        ):
            continue
        seeds.append(
            dict(
                id=f"sheet_{len(seeds)+1:04d}",
                xyz=xyz.tolist(),
                normals=normal.tolist(),
            )
        )
        if max_seeds and len(seeds) >= max_seeds:
            break
    return seeds, dict(
        dog_sigma=4,
        contrast_threshold=threshold,
        nms_pixels=int(crest.sum()),
        seed_count=len(seeds),
        absolute_brightness_threshold=False,
    )


def main():
    out = stage_output()
    cfg = configuration(out)
    reader = NativeCT(offline=cfg["offline"])
    x0, y0, x1, y1 = cfg["xy_bounds"]
    z0, z1 = cfg["z_bounds"]
    sz = cfg["seed_z"]
    # Generate autonomous CT-only anchors every 64 Z-slices across the volume
    anchor_zs = sorted(set([sz] + list(range(z0 + 32, z1 - 32, 64))), key=lambda zz: abs(zz - sz))
    all_anchors = []
    primary_seeds = []
    report = {}
    for az in anchor_zs:
        img = reader.read([x0, y0, az], [x1, y1, az + 1])[0]
        plane_seeds, rep = detect_seeds(img, [x0, y0], az, 0)
        if az == sz:
            report = rep
            primary_seeds = plane_seeds[:cfg["max_seeds"]] if cfg["max_seeds"] else plane_seeds
        all_anchors.extend(plane_seeds)
    seeds = primary_seeds if primary_seeds else all_anchors[: (cfg["max_seeds"] or len(all_anchors))]
    atomic_json(out / "anchors_3d.json", all_anchors)
    report["anchor_planes"] = len(anchor_zs)
    report["total_3d_anchors"] = len(all_anchors)
    if not seeds:
        raise RuntimeError(
            "No CT ridge seeds found; choose a larger or different native ROI"
        )
    atomic_json(out / "seeds.json", seeds)
    atomic_json(
        out / "01_report.json",
        dict(
            report,
            ct_only=True,
            source=SOURCE,
            level=0,
            downloaded_chunks=reader.downloaded,
        ),
    )
    print(f"Detected {len(seeds)} CT-only seed arcs", flush=True)


if __name__ == "__main__":
    main()
