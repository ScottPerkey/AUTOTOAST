"""Prepare a bounded, native-CT crop pool using the official fine-grid review masks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fsspec
import numpy as np
from scipy.ndimage import map_coordinates
import tifffile
import zarr
from zarr.core.buffer import default_buffer_prototype
from zarr.storage import MemoryStore

from pipeline.common import atomic_json
from tools import experiment_3d_ink as pilot
from tools.prepare_3d_ink_v5 import EXCLUDED, VOLUMES, aligned_key, list_bucket
from tools.prepare_3d_ink_v7 import DATASET as REVIEWED_DATASET
from pipeline.profiles import ROOT

DATASET = ROOT / "datasets/ink3d_v12_sharp"
SCANS = ("PHerc1667", "PHercParis4")
RELEASE = "20260918"
SIZE = 32
SEED = 42
MARGIN = 4
CROPS_PER_SEGMENT = 24


def open_array(url):
    fs = fsspec.filesystem("http")
    return zarr.open_array(fs.get_mapper(url), mode="r")


def open_mask(url):
    """Load the small compressed label shard once and decode only touched UV chunks."""
    meta_bytes = pilot.fetch(f"{url}/zarr.json")
    meta = json.loads(meta_bytes)
    outer = meta["chunk_grid"]["configuration"]["chunk_shape"]
    if any(n > c for n, c in zip(meta["shape"], outer)):
        raise ValueError(f"Expected a single compressed annotation shard at {url}")
    buffer = default_buffer_prototype().buffer.from_bytes
    store = MemoryStore({"zarr.json": buffer(meta_bytes), "c/0/0": buffer(pilot.fetch(f"{url}/c/0/0"))})
    return zarr.open_array(store, mode="r")


def source_rows():
    if set(SCANS) & EXCLUDED:
        raise ValueError("Grand Prize training source")
    catalog = json.loads((REVIEWED_DATASET / "surfaces.json").read_text())
    rows = []
    for item in catalog:
        scan = item["scan"]
        if scan not in SCANS:
            continue
        time, mesh_pitch, pitch = VOLUMES[scan]
        root = item["mesh"].split("/mesh/")[0]
        rows.append(dict(scan=scan, segment=item["segment"], mesh=item["mesh"], voxel_um=float(pitch),
                         labels=f"{root}/ink-labels/{mesh_pitch}um-volume-{time}/{RELEASE}",
                         volume=f"{pilot.S3}/{aligned_key(scan)}"))
    if len(rows) != 14:
        raise ValueError("Expected 14 registered fine-grid training sources")
    return rows


def surface_patch(axes, scale, origin, ink, reviewed):
    """Map annotated fine-grid UV pixels into native XYZ and estimate unit normals."""
    uv = np.argwhere(reviewed)[::2] + origin
    labels = ink[tuple((uv - origin).T)]
    raster = (uv * scale).T
    # Bilinear geometry samples on either side of each UV point provide tangents.
    samples = []
    for dy, dx in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)):
        coords = raster + (np.array([dy, dx]) * scale)[:, None]
        samples.append(np.stack([map_coordinates(axis, coords, order=1, prefilter=False, cval=-1)
                                 for axis in axes], axis=1))
    center, top, bottom, left, right = samples
    normals = np.cross(right - left, bottom - top)
    magnitude = np.linalg.norm(normals, axis=1)
    valid = (np.stack(samples) >= 0).all(axis=(0, 2)) & (magnitude > 1e-5)
    return center[valid], normals[valid] / magnitude[valid, None], labels[valid]


def prepare_segment(item):
    segment, root, pitch = item["segment"], item["labels"], item["voxel_um"]
    print(f"Preparing {segment}", flush=True)
    ink = open_mask(f"{root}/inklabels.zarr/0")
    review = open_mask(f"{root}/supervision.zarr/0")
    coarse_ink = open_mask(f"{root}/inklabels.zarr/3")[:]
    coarse_review = open_mask(f"{root}/supervision.zarr/3")[:]
    labels_meta = pilot.source_json(f"{root}/inklabels.zarr/zarr.json")
    levels = labels_meta["attributes"]["ome"]["multiscales"][0]["datasets"]
    if levels[0]["coordinateTransformations"][0]["scale"] != [pitch, pitch] or ink.shape != review.shape:
        raise ValueError(f"Unexpected fine annotation grid for {segment}")
    meta = pilot.source_json(f"{item['mesh']}/meta.json")
    scale = np.asarray(meta["scale"][::-1])
    with ThreadPoolExecutor(3) as pool:
        axes = list(pool.map(lambda axis: tifffile.imread(io.BytesIO(pilot.fetch(f"{item['mesh']}/{axis}.tif"))),
                             "xyz"))
    if not np.array_equal(np.rint(np.asarray(axes[0].shape) / scale), ink.shape):
        raise ValueError(f"Grid mismatch for {segment}: {axes[0].shape}, {scale}, {ink.shape}")

    rng = np.random.default_rng(SEED)
    # Select spatially distinct coarse tiles, then obtain all targets from level zero.
    locations = np.argwhere((coarse_ink > 0) & (coarse_review > 0))
    rng.shuffle(locations)
    fine_width = int(np.ceil(SIZE * 9.0 / pitch))
    window = fine_width + 2 * MARGIN
    ct = open_array(f"{item['volume']}/0")
    rows, used = [], set()
    for location in locations:
        tile = tuple(location // 24)
        if tile in used:
            continue
        used.add(tile)
        center_yx = 8 * location + 4
        lo_uv = np.maximum(center_yx - fine_width, 0)
        hi_uv = np.minimum(center_yx + fine_width, ink.shape)
        area = tuple(slice(a, b) for a, b in zip(lo_uv, hi_uv))
        target = ink[area] > 0
        reviewed = review[area] > 0
        points, normals, labels = surface_patch(axes, scale, lo_uv, target, reviewed)
        if not labels.any():
            continue
        positive = points[labels]
        center = positive[np.argmin(np.sum((positive - np.median(positive, axis=0)) ** 2, axis=1))]
        low = np.rint(center).astype(int) - window // 2
        high = low + window
        if (low < 0).any() or (high[::-1] > ct.shape).any():
            continue
        inside = ((points >= low + MARGIN + 4) & (points < high - MARGIN - 4)).all(axis=1)
        count = np.bincount(labels[inside], minlength=2)
        if count.min() < 50:
            continue
        bounds = tuple(slice(a, b) for a, b in zip(low[::-1], high[::-1]))
        file = f"{segment}-{len(rows):02d}.npz"
        path = DATASET / file
        if not path.exists():
            if shutil.disk_usage(DATASET).free < 10 * 2**30:
                raise RuntimeError("Free space dropped below the 10 GiB floor")
            volume = ct[bounds]
            if volume.shape != (window,) * 3 or volume.dtype != np.uint8 or not volume.any():
                raise ValueError(f"Unexpected native CT for {segment} at {low}")
            temp = path.with_suffix(".partial")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, ct=volume, points=(points[inside] - low).astype(np.float32),
                                    normals=normals[inside].astype(np.float32), labels=labels[inside])
            temp.replace(path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        rows.append(dict(file=file, source=item, low_xyz=low.tolist(), high_xyz=high.tolist(),
                         sha256=digest, uv_bounds=[lo_uv.tolist(), hi_uv.tolist()]))
        if len(rows) == CROPS_PER_SEGMENT:
            break
    if len(rows) != CROPS_PER_SEGMENT:
        raise ValueError(f"{segment} yielded only {len(rows)} reviewed crops")
    print(f"{segment}: {len(rows)} native crops", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    DATASET.mkdir(parents=True, exist_ok=True)
    sources = source_rows()
    inventory = {name: list_bucket(f"ink/{name}") for name in list_bucket("ink")}
    atomic_json(DATASET / "audit.json", dict(official_bucket=inventory, sources=sources, excluded=sorted(EXCLUDED),
                                           held_out=["PHerc0814", "PHerc0139"]))
    with ThreadPoolExecutor(args.workers) as pool:
        rows = [row for segment in pool.map(prepare_segment, sources) for row in segment]
    atomic_json(DATASET / "manifest.json", dict(rows=rows, seed=SEED, crop_size=SIZE,
                                              crops_per_segment=CROPS_PER_SEGMENT))


if __name__ == "__main__":
    main()
