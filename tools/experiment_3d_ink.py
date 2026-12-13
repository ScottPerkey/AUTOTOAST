"""Compare reviewed ink supervision on native and pooled CT after v3 finishes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numcodecs
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata
import tifffile
import torch
from urllib3.util.retry import Retry

from pipeline.common import atomic_json
from pipeline.ct import open_native_ct
from pipeline.profiles import native_pitch_um, resolve_profile
from tools.distill_3d_ink import CUBE, box_average, project
from tools.infer_3d_ink import load_checkpoint, predict_crop
from tools.train_3d_ink import (
    Validation, atomic_checkpoint, masked_loss, mixed_precision, normal_slab_logits,
    normal_tolerant_ink_loss,
)

OUT = ROOT / "outputs/ink3d_native0139_pilot"
V3 = ROOT / "checkpoints/ink3d_distilled_v3"
S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
LABELS = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/labels"
PROFILE = resolve_profile("PHerc0139")
CT = PROFILE["source"].split("/", 3)[3]
SEGMENTS = {
    "w035": "20260317000000-w035_2026031718",
    "w039": "20260302000000-w039_2026030210",
    "w040": "20250831000000-w040_2025083102",
    "w041": "20260108000000-w041_2026010816",
    "w044": "20260115000000-w044_2026011522",
}
POOLED_SEGMENTS = {
    "pherc1667-w028": "20251208130119-w028_20251208130119156_flatboi",
    "pherc1667-w031": "20251223230000-w031_2025122323_flatboi",
}
POOLED_PROFILE = resolve_profile("PHerc1667")
POOLED_CT = POOLED_PROFILE["source"].split("/", 3)[3]
NATIVE_SCAN, POOLED_SCAN = "PHerc0139", "PHerc1667"
PITCH = native_pitch_um(NATIVE_SCAN)
POOLED_PITCH = native_pitch_um(POOLED_SCAN) * 4
CONTEXT = 160
MARGIN = (CONTEXT - CUBE) // 2
PILOT_EPOCHS = 4
SEED = 440139
TEST = "w044"
SOURCES = {}

SESSION = requests.Session()
retry = Retry(total=4, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
SESSION.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=retry))


def fetch(url):
    response = SESSION.get(url, timeout=(10, 60))
    response.raise_for_status()
    return response.content


def source_json(url):
    info = json.loads(fetch(url))
    SOURCES[url] = info
    return info


def wait_for_v3():
    seen = -1
    while True:
        metrics = [json.loads(line) for line in (V3 / "metrics.jsonl").read_text().splitlines(keepends=True)
                   if line.endswith("\n")]
        epoch = metrics[-1]["epoch"]
        active = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", "autotoast-ink3d-v3.service"],
            check=False,
        ).returncode == 0
        if epoch != seen:
            print(f"v3 has completed epoch {epoch}/25", flush=True)
            seen = epoch
        if epoch >= 25 and not active:
            last = torch.load(V3 / "last.pt", map_location="cpu", weights_only=True)
            if last["epoch"] != 25 or last["metrics"] != metrics[-1]:
                raise RuntimeError("v3 final metrics and checkpoint differ")
            atomic_json(OUT / "v3_completed.json", dict(
                final=metrics[-1], best=max(metrics, key=lambda x: x["balanced_ink_score"]),
            ))
            return
        if not active:
            raise RuntimeError(f"v3 service stopped at epoch {epoch}")
        time.sleep(60)


def zarr_plane_chunk(base, meta, y, x, depth, *, read=fetch):
    cc = meta["chunks"]
    raw = read(f"{base}/0.{y}.{x}")
    codec = numcodecs.get_codec(meta["compressor"])
    return np.frombuffer(codec.decode(raw), dtype=np.dtype(meta["dtype"])).reshape(cc)[depth]


def nonempty_mask_tiles(mask, metadata, depth):
    # A bucket index gives a content hash per chunk. Skip a chunk only
    # when its hash matches the contents of a decoded empty chunk.
    leaf = mask.split("/resolve/", 1)[1] + "/0"
    url = "https://huggingface.co/api/buckets/scrollprize/datasets/tree/" + leaf + "?limit=1000"
    hashes = {}
    while url:
        response = SESSION.get(url, timeout=(10, 60))
        response.raise_for_status()
        for entry in response.json():
            key = entry["path"].rsplit("/", 1)[-1].split(".")
            if len(key) == 3 and key[0] == "0":
                hashes[(int(key[1]), int(key[2]))] = entry["xetHash"]
        url = response.links.get("next", {}).get("url")
    grid = set(product(*(range((n + 127) // 128) for n in metadata["shape"][1:])))
    if hashes.keys() != grid or not all(hashes.values()):
        raise ValueError(f"Incomplete public supervision chunk index: {mask}")
    empty = None
    for y, x in sorted(grid)[:8]:
        if not zarr_plane_chunk(f"{mask}/0", metadata, y, x, depth).any():
            empty = hashes[y, x]
            break
    SOURCES[mask + "/0/index"] = dict(
        chunks=len(hashes),
        sha256=sha256(json.dumps(sorted([*k, v] for k, v in hashes.items())).encode()).hexdigest(),
    )
    return sorted(key for key, digest in hashes.items() if digest != empty)


def labelled_pixels(segment, pool, *, pack=None, validation=False, max_tiles=None, local_aligned=None):
    factor = 4 if segment in POOLED_SEGMENTS else 1
    corpus, depth, stack = (
        ("aligned-scrollprizeorg-21slices", 10, 21) if factor == 4
        else ("native9-scrollprizeorg-21slices", 14, 28)
    )
    if pack is not None:
        corpus, depth, stack = pack, 10, 21
    prefix = f"{LABELS}/{corpus}/{segment}/{segment}"
    mask = f"{prefix}_supervision_mask.zarr"
    ink = f"{prefix}_inklabels.zarr"
    read_bytes, metadata = fetch, source_json
    if local_aligned is not None:
        if corpus != "aligned-scrollprizeorg-21slices":
            raise ValueError("A local aligned-label cache requires the aligned pack")
        root = f"{LABELS}/{corpus}/"

        def read_bytes(url):
            return (local_aligned / url.removeprefix(root)).read_bytes()

        def metadata(url):
            return json.loads(read_bytes(url))

    masks = metadata(f"{mask}/0/.zarray")
    labels = metadata(f"{ink}/0/.zarray")
    if (masks["shape"] != labels["shape"] or masks["chunks"] != [stack, 128, 128]
            or labels["chunks"] != masks["chunks"]):
        raise ValueError(f"Unexpected published annotation grid for {segment}")
    if local_aligned is not None:
        grid = set(product(*(range((n + 127) // 128) for n in masks["shape"][1:])))
        index = local_aligned / segment / "tiles.json"
        if index.exists():
            tiles = [tuple(point) for point in json.loads(index.read_text())]
            if not tiles or len(set(tiles)) != len(tiles) or not set(tiles) <= grid:
                raise ValueError(f"Invalid local label tile index: {index}")
        else:
            tiles = sorted(grid)
    elif factor == 4 or pack is not None:
        tiles = nonempty_mask_tiles(mask, masks, depth)
    else:
        # The native release has a supervision pyramid. Visit candidate
        # full-resolution chunks and one surrounding chunk in each direction.
        coarse = source_json(f"{mask}/4/.zarray")
        full_grid = np.array([(n + 127) // 128 for n in masks["shape"][1:]])
        coarse_grid = [range((n + 127) // 128) for n in coarse["shape"][1:]]
        tiles = set()
        for y, x in product(*coarse_grid):
            coarse_yx = np.argwhere(zarr_plane_chunk(f"{mask}/4", coarse, y, x, depth))
            tiles.update(map(tuple, (coarse_yx + [128 * y, 128 * x]) * 16 // 128))
        tiles = sorted({
            (y + dy, x + dx) for y, x in tiles for dy, dx in product(range(-1, 2), repeat=2)
            if 0 <= y + dy < full_grid[0] and 0 <= x + dx < full_grid[1]
        })

    veto = f"{prefix}_validation_mask.zarr/0"
    if validation:
        veto_metadata = metadata(f"{veto}/.zarray")
        if veto_metadata["shape"] != masks["shape"] or veto_metadata["chunks"] != masks["chunks"]:
            raise ValueError(f"Validation mask differs from supervision grid: {segment}")
    if max_tiles is not None and len(tiles) > max_tiles:
        indices = np.random.default_rng(SEED).choice(len(tiles), max_tiles, replace=False)
        tiles = [tiles[i] for i in indices]

    def read(tile):
        y, x = tile
        supervised = zarr_plane_chunk(f"{mask}/0", masks, y, x, depth, read=read_bytes)
        if not supervised.any():
            return None
        positive = zarr_plane_chunk(f"{ink}/0", labels, y, x, depth, read=read_bytes)
        # The aligned pack uses unit-valued masks. Native labels retain
        # their image encoding, with reviewed supervision at 128 or above.
        threshold = 1 if factor == 4 or pack is not None else 128
        keep = supervised >= threshold
        if validation:
            keep &= zarr_plane_chunk(veto, veto_metadata, y, x, depth, read=read_bytes) == 0
        local = np.argwhere(keep)
        indices = tuple(local.T)
        if not np.isin(positive[indices], (0, 1, 255)).all():
            raise ValueError(f"Expected binary reviewed labels: {segment}")
        return local + [y * 128, x * 128], positive[indices] > 0

    loaded = [pair for pair in pool.map(read, sorted(tiles)) if pair is not None]
    uv, positive = map(np.concatenate, zip(*loaded))
    if np.any(uv >= masks["shape"][1:]):
        raise RuntimeError(f"Annotation beyond canvas: {segment}")
    return uv, positive, masks["shape"][1:]


def surface(segment, pool, *, with_uv=False):
    pooled = segment in POOLED_SEGMENTS
    factor = 4 if pooled else 1
    scan, slug, volume = (
        (POOLED_SCAN, POOLED_SEGMENTS[segment], "20251217075048-2.399um")
        if pooled else (NATIVE_SCAN, SEGMENTS[segment], "20250728140407-9.362um")
    )
    root = f"{S3}/{scan}/segments/{slug}"
    base = f"{root}/mesh/{slug.split('-')[0]}-on-{volume}.tifxyz"
    if pooled:
        acquisition = volume.split("-")[0]
        label_root = f"{LABELS}/aligned-scrollprizeorg-21slices/{segment}"
        attrs = source_json(f"{label_root}/{segment}_inklabels.zarr/.zattrs")
        if (not attrs["source_surface_volume"].startswith(root + "/surface-volumes/")
                or not attrs["source_surface_volume"].endswith(f"-volume-{acquisition}.zarr")
                or attrs["source_surface_volume_level"] != 2
                or attrs["annotation_center_channel"] != 10
                or not np.allclose(attrs["output_resolution_um_zyx"], POOLED_PITCH, rtol=0, atol=1e-6)):
            raise ValueError(f"Pooled label source differs from the native CT mesh: {segment}")
    annotations = labelled_pixels(segment, pool)
    return register_surface(segment, pool, base, factor, annotations, with_uv=with_uv)


def register_surface(segment, pool, base, factor, annotations, *, with_uv=False):
    meta = source_json(f"{base}/meta.json")
    axes = list(pool.map(lambda axis: tifffile.imread(io.BytesIO(fetch(f"{base}/{axis}.tif"))), "xyz"))
    uv, positive, shape = annotations
    mesh_scale = np.array(meta["scale"][::-1])
    scale = mesh_scale * factor
    pixel_center = mesh_scale * (factor - 1) / 2
    if not np.array_equal(np.rint(np.array(axes[0].shape) / scale).astype(int), shape):
        raise ValueError(f"Mesh UV size differs from annotation canvas: {segment}")

    def sample(pixel_yx):
        coords = (pixel_yx * scale + pixel_center).T
        return np.stack([map_coordinates(axis, coords, order=1, prefilter=False, cval=-1)
                         for axis in axes], axis=-1)

    coords = uv * scale + pixel_center
    valid = np.logical_and.reduce([(np.isfinite(axis) & (axis >= 0)) for axis in axes]).astype(np.float32)
    offsets = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    keep = np.ones(len(uv), dtype=bool)
    for off in offsets:
        keep &= map_coordinates(valid, (coords + off * scale).T,
                                order=1, prefilter=False) >= 0.9999
    uv, positive = uv[keep], positive[keep]
    xyz = sample(uv)
    dy = sample(uv + [1, 0]) - sample(uv - [1, 0])
    dx = sample(uv + [0, 1]) - sample(uv - [0, 1])
    normal = np.cross(dx, dy)
    length = np.linalg.norm(normal, axis=-1)
    keep = np.isfinite(length) & (length > 1e-5)
    print(f"{segment} registered {int(keep.sum()):,} supervised pixels", flush=True)
    # Match the centers of factor³ box-averaged native CT voxels.
    result = ((xyz[keep] - (factor - 1) / 2) / factor, normal[keep] / length[keep, None], positive[keep])
    return (*result, uv[keep], shape) if with_uv else result


def prepared_surfaces():
    folder = OUT / "annotations"
    folder.mkdir(exist_ok=True)
    for segments, name in ((SEGMENTS, "sources.json"), (POOLED_SEGMENTS, "pooled_sources.json")):
        report = folder / name
        if report.is_file():
            SOURCES.update(json.loads(report.read_text()))
            continue
        with ThreadPoolExecutor(max_workers=16) as pool:
            for segment in segments:
                points, normals, labels = surface(segment, pool)
                np.savez_compressed(folder / f"{segment}.npz", points=points, normals=normals, labels=labels)
        atomic_json(report, SOURCES)
    return SOURCES


def candidate_plan(shape, pooled_shape):
    rng = np.random.default_rng(SEED)
    plan = {"train": [], "test": []}
    holdout = []
    for segment in (TEST, *(s for s in SEGMENTS if s != TEST), *POOLED_SEGMENTS):
        pooled = segment in POOLED_SEGMENTS
        volume_shape = pooled_shape if pooled else shape
        with np.load(OUT / "annotations" / f"{segment}.npz", allow_pickle=False) as cached:
            points, normals, labels = (cached[key] for key in ("points", "normals", "labels"))
        split = "test" if segment == TEST else "train"
        maximum = 24 if pooled else 48 if split == "test" else 96
        candidates = groups(points, labels, rng, maximum)
        for low, indices in candidates:
            high = low + CONTEXT
            if np.any(low < 0) or np.any(high > volume_shape):
                continue
            if split == "train" and not pooled and any(
                np.all(low < test_high) and np.all(test_low < high)
                for test_low, test_high in holdout
            ):
                continue
            if split == "test":
                holdout.append((low, high))
            plan[split].append((segment, low, points[indices] - low, normals[indices], labels[indices]))
        print(f"{segment} planned {sum(item[0] == segment for item in plan[split])} {split} cubes", flush=True)
    if (len(plan["test"]) < 8 or len(plan["train"]) < 32
            or len({p[0] for p in plan["train"]}) < 2
            or not any(p[0] in POOLED_SEGMENTS for p in plan["train"])):
        raise ValueError(f"Too few disjoint annotated boxes: {dict((k, len(v)) for k, v in plan.items())}")
    return plan


def groups(points, positive, rng, maximum):
    # Stride 96 makes the supervised central boxes disjoint within a segment.
    bins = np.floor((points + 0.5) / CUBE).astype(int)
    order = np.lexsort(bins.T)
    boundaries = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(bins[order], axis=0), axis=1)), len(order)]
    candidates = []
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        ids = order[begin:end]
        labels = positive[ids]
        if labels.sum() < 24 or (~labels).sum() < 24:
            continue
        core = bins[ids[0]] * CUBE
        candidates.append((core - MARGIN, ids))
    return [candidates[i] for i in rng.permutation(len(candidates))[:maximum]]


def pooled_reader(reader):
    # A 32³ output block is aligned with a 128³ native chunk. Cache the
    # pooled blocks so context cubes can share them without inflating RAM.
    @lru_cache(maxsize=1024)
    def pooled_chunk(zyx):
        return box_average(reader.chunk(zyx), 4)

    def read(low):
        first = low[::-1] // 32
        if np.any(low % 32) or CONTEXT % 32:
            raise ValueError("Pooled cube is not aligned to the cached CT grid")
        output = np.empty((CONTEXT,) * 3, np.uint8)
        for offset in product(range(CONTEXT // 32), repeat=3):
            index = tuple(first + offset)
            region = tuple(slice(c * 32, (c + 1) * 32) for c in offset)
            output[region] = pooled_chunk(index)
        return output

    return read


def build_cubes():
    path = OUT / "cubes"
    path.mkdir(exist_ok=True)
    if (path / "manifest.json").is_file():
        return json.loads((path / "manifest.json").read_text())
    for source, profile in ((CT, PROFILE), (POOLED_CT, POOLED_PROFILE)):
        if source_json(f"{S3}/{source}/.zarray") != profile["metadata"]:
            raise ValueError(f"Native CT source changed: {source}")
    readers = {scan: open_native_ct({"scan": scan, "offline": False})
               for scan in (NATIVE_SCAN, POOLED_SCAN)}
    try:
        prepared_surfaces()
        native = readers[NATIVE_SCAN]
        pooled = readers[POOLED_SCAN]
        plan = candidate_plan(native.shape[::-1], pooled.shape[::-1] // 4)
        read_pooled = pooled_reader(pooled)
        for scan, reader, factor in ((NATIVE_SCAN, native, 1), (POOLED_SCAN, pooled, 4)):
            boxes = [(low * factor, (low + CONTEXT) * factor) for items in plan.values()
                     for segment, low, *_ in items if (segment in POOLED_SEGMENTS) == (factor == 4)]
            reader.prewarm(boxes)
        manifest = {}
        for split, items in plan.items():
            manifest[split] = []
            for index, (segment, low, points, normals, labels) in enumerate(items):
                is_pooled = segment in POOLED_SEGMENTS
                factor = 4 if is_pooled else 1
                name = f"{split}-{segment}-{index:04d}.npz"
                ct = read_pooled(low) if is_pooled else native.read(low, low + CONTEXT)
                # Supervise the 96³ center common to the full comparison.
                ink, sheet, weight = project(points - MARGIN, normals, labels, np.full(3, CUBE))
                np.savez_compressed(path / name, ct=ct, ink=ink, sheet=sheet, weight=weight,
                                    points=points, normals=normals, labels=labels)
                manifest[split].append(dict(
                    file=name, segment=segment, scan=POOLED_SCAN if is_pooled else NATIVE_SCAN,
                    low_xyz=(low * factor).tolist(), high_xyz=((low + CONTEXT) * factor).tolist(),
                    factor=factor, voxel_um=POOLED_PITCH if is_pooled else PITCH,
                ))
            print(f"Saved {len(items)} {split} cubes", flush=True)
        manifest["sources"] = SOURCES
        atomic_json(path / "manifest.json", manifest)
        return manifest
    finally:
        for reader in readers.values():
            reader.close()


def load_item(row, device, width):
    with np.load(OUT / "cubes" / row["file"], allow_pickle=False) as data:
        margin = (CONTEXT - width) // 2
        region = (slice(margin, margin + width),) * 3
        ct = torch.from_numpy(data["ct"][region].copy()).to(device, torch.float32)[None, None] / 255
        targets = [torch.from_numpy(data[k])[None, None] for k in ("ink", "sheet", "weight")]
        points = torch.from_numpy(data["points"] - margin).to(device, torch.float32)
        normals = torch.from_numpy(data["normals"]).to(device, torch.float32)
        labels = torch.from_numpy(data["labels"]).to(device, torch.float32)
    return ct, targets, points, normals, labels


def core_logits(outputs, width):
    margin = (width - CUBE) // 2
    region = (slice(None), slice(None)) + (slice(margin, margin + CUBE),) * 3
    return {name: data[region] for name, data in outputs.items()}


@torch.inference_mode()
def evaluate(model, rows, device, width, spacing):
    model.eval()
    accumulator = Validation()
    prediction, truth = [], []
    for row in rows:
        ct, (ink, sheet, weight), points, normals, labels = load_item(row, device, width)
        with mixed_precision(device):
            outputs = model(ct, spacing)
        accumulator.add(core_logits(outputs, width), (ink, sheet), weight)
        # Same annotated coordinates even if context differs. Drop points
        # whose normal offsets leave the common 96³ footprint.
        margin = (width - CUBE) // 2
        inside = ((points >= margin + 1) & (points <= margin + CUBE - 2)).all(dim=1)
        probability = normal_slab_logits(
            outputs["ink_logits"], points[inside], normals[inside], (-1, 0, 1)
        ).sigmoid()
        prediction.append(probability.cpu().numpy())
        truth.append(labels[inside].cpu().numpy())
    scores, labels = np.concatenate(prediction), np.concatenate(truth).astype(bool)
    selected = scores >= 0.5
    tp = int((selected & labels).sum())
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not (positives and negatives):
        raise ValueError("The holdout needs supervised ink and background")
    auc = (rankdata(scores)[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    ranked = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[ranked])), len(scores) - 1]
    found = np.cumsum(labels[ranked])[ends]
    ap = np.sum(np.diff(np.r_[0, found]) * found / (ends + 1)) / positives
    return dict(
        **accumulator.metrics(), surface_pixels=len(labels), surface_prevalence=float(labels.mean()),
        surface_auroc=float(auc), surface_ap=float(ap),
        surface_precision_at_05=tp / int(selected.sum()) if selected.any() else 0,
        surface_recall_at_05=tp / int(labels.sum()),
    )


def train_variant(name, initial, width, tolerance, train, test, device, spacing, provenance):
    model = deepcopy(initial).train()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    pos_weight = torch.tensor(12.0, device=device)
    groups = [np.array([i for i, row in enumerate(train) if row["scan"] == scan])
              for scan in (NATIVE_SCAN, POOLED_SCAN)]
    groups = [indices for indices in groups if len(indices)]
    draws_per_epoch = provenance["draws_per_epoch"]
    pitch_tensors = {pitch: torch.tensor([pitch], device=device) for pitch in (PITCH, POOLED_PITCH)}
    for epoch in range(1, PILOT_EPOCHS + 1):
        model.train()
        draws = rng.permutation(np.concatenate([
            rng.choice(indices, size=draws_per_epoch // len(groups), replace=True) for indices in groups
        ]))
        for step, i in enumerate(draws, 1):
            row = train[i]
            ct, targets, points, normals, labels = load_item(row, device, width)
            ink, sheet, weight = (target.to(device) for target in targets)
            optimizer.zero_grad(set_to_none=True)
            with mixed_precision(device):
                outputs = model(ct, pitch_tensors[row["voxel_um"]])
            core = core_logits(outputs, width)
            ink_loss = masked_loss(core["ink_logits"], ink, weight, pos_weight)
            if tolerance:
                ink_loss = normal_tolerant_ink_loss(
                    outputs["ink_logits"], ink_loss, points, normals, labels, pos_weight,
                    margin=(width - CUBE) // 2,
                )
            loss = (ink_loss + masked_loss(core["sheet_logits"], sheet, weight)) / 2
            loss.backward()
            optimizer.step()
            if step == 1 or step % 100 == 0:
                print(f"{name} epoch {epoch}/{PILOT_EPOCHS} step {step}/{len(draws)} "
                      f"loss={loss.item():.4f}", flush=True)
        print(f"{name} finished training epoch {epoch}/{PILOT_EPOCHS}", flush=True)
    state = dict(version=2, model=model.state_dict(), window_size=width, epoch=PILOT_EPOCHS,
                 normal_tolerance=tolerance, **provenance)
    atomic_checkpoint(OUT / f"{name}.pt", state)
    return dict(input_width=width, **evaluate(model, test, device, width, spacing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-labels", action="store_true",
                        help="Prepare reviewed annotations and audit the split without training")
    args = parser.parse_args()
    if args.prepare_labels:
        prepared_surfaces()
        native = source_json(f"{S3}/{CT}/.zarray")
        pooled = source_json(f"{S3}/{POOLED_CT}/.zarray")
        candidate_plan(np.array(native["shape"][::-1]), np.array(pooled["shape"][::-1]) // 4)
        return

    wait_for_v3()
    dataset = build_cubes()
    device = torch.device("cuda")
    model, state = load_checkpoint(V3 / "best.pt", device)
    spacing = torch.tensor([PITCH], device=device)
    native_train = [row for row in dataset["train"] if row["scan"] == NATIVE_SCAN]
    dataset_hash = sha256((OUT / "cubes" / "manifest.json").read_bytes()).hexdigest()
    provenance = dict(
        model_config=state["model_config"], manifest_sha256=dataset_hash, base_epoch=state["epoch"],
        base_manifest_sha256=state["manifest_sha256"], draws_per_epoch=2 * (len(dataset["train"]) // 2),
    )
    report = dict(
        v3_epoch=state["epoch"], native_train_cubes=len(native_train),
        pooled_train_cubes=len(dataset["train"]) - len(native_train), test_cubes=len(dataset["test"]),
        holdout=f"{NATIVE_SCAN} {TEST}", epochs_per_arm=PILOT_EPOCHS, **provenance, metrics={},
    )
    report["metrics"]["v3"] = evaluate(model, dataset["test"], device, CUBE, spacing)
    atomic_json(OUT / "comparison.json", report)
    context_width = CONTEXT
    for name, train, context, tolerance in (
        ("reviewed_native", native_train, False, False),
        ("reviewed_native_and_pooled", dataset["train"], False, False),
        ("normal_tolerance", dataset["train"], False, True),
        ("more_context", dataset["train"], True, False),
        ("all_upgrades", dataset["train"], True, True),
    ):
        width = context_width if context else CUBE
        try:
            metrics = train_variant(name, model, width, tolerance, train, dataset["test"],
                                    device, spacing, provenance)
        except torch.OutOfMemoryError:
            if width != 160:
                raise
            metrics = None
        if metrics is None:
            torch.cuda.empty_cache()
            context_width = 128
            print(f"{name}: retrying context at 128³ after accelerator memory exhaustion", flush=True)
            metrics = train_variant(name, model, context_width, tolerance, train, dataset["test"],
                                    device, spacing, provenance)
        report["metrics"][name] = metrics
        atomic_json(OUT / "comparison.json", report)

    # Exercise the exact same checkpoint via the raw-CT inference entry point.
    sample = dataset["test"][0]
    crop = OUT / "combined_holdout_inference"
    rendered = predict_crop(sample["scan"], sample["low_xyz"], sample["high_xyz"],
                            OUT / "all_upgrades.pt", device, crop, expected_manifest=dataset_hash)
    if rendered["window_size"] != report["metrics"]["all_upgrades"]["input_width"]:
        raise ValueError("Exported input window differs from the tested combined model")
    report["raw_ct_smoke_crop"] = str(crop.relative_to(ROOT))
    atomic_json(OUT / "comparison.json", report)
    print("Completed all five comparisons on the fixed PHerc0139 holdout", flush=True)


if __name__ == "__main__":
    main()
