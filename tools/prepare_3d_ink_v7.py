"""Extract dense reviewed ink_9um crops with a frozen w044 exclusion."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
from itertools import product
import io
import json
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, ensure_environment

if __name__ == "__main__":
    ensure_environment()

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import tifffile

from pipeline.ct import NativeCT, open_native_ct
from pipeline.profiles import ROOT
from tools import experiment_3d_ink as pilot
from tools.prepare_3d_ink_v5 import (
    ALIGNED, DATASET as V5_DATASET, EXCLUDED, PILOT_DIGEST, REVIEWED, VOLUMES, WINDOW,
    aligned_key, aligned_source, fixed_rows, list_bucket, validate_holdout, validate_rows,
)

DATASET = ROOT / "datasets/ink3d_reviewed_v7"
STRIDE = 64
CORE = 96
BAND = 2.0
HOLDOUT_ALIAS = "pherc0139-w028"
HOLDOUT_SLUG = pilot.SEGMENTS[pilot.TEST]
NATIVE_SEGMENTS = set(pilot.SEGMENTS) - {pilot.TEST}
FINE_139 = ("20260102150214", "2.399", "2.399")
ALIGNED_VOLUMES = {**VOLUMES, pilot.NATIVE_SCAN: FINE_139}
SCAN_BY_PREFIX = {scan.lower(): scan for scan in REVIEWED}
REGISTRATION_MARGIN = 64
MIN_CROPS = 3000
MAX_PER_REPRESENTATION = 320
CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=bool)


def aligned_catalog(pool):
    entries = list_bucket(f"ink_9um/labels/{ALIGNED}")
    if len(entries) != 24:
        raise ValueError("The published ink_9um aligned catalog changed")

    def inspect(segment):
        scan = SCAN_BY_PREFIX[segment.split("-", 1)[0]]
        time, pitch, _ = ALIGNED_VOLUMES[scan]
        folder = f"{pilot.LABELS}/{ALIGNED}/{segment}"
        attrs = pilot.source_json(f"{folder}/{segment}_inklabels.zarr/.zattrs")
        match = re.fullmatch(
            rf"{pilot.S3}/{scan}/segments/([^/]+)/surface-volumes/[^/]+-volume-{time}\.zarr",
            attrs["source_surface_volume"],
        )
        if (not match or attrs["source_surface_volume_level"] != 2
                or attrs["annotation_center_channel"] != 10
                or not np.allclose(attrs["output_resolution_um_zyx"], 4 * float(pitch), atol=1e-6, rtol=0)):
            raise ValueError(f"Cannot reconcile the aligned label grid: {segment}")
        slug = match[1]
        if (segment == HOLDOUT_ALIAS) != (slug == HOLDOUT_SLUG):
            raise ValueError(f"Unrecognized w044 alias: {segment} -> {slug}")
        files = list_bucket(f"ink_9um/labels/{ALIGNED}/{segment}")
        mesh = mesh_path(scan, slug, f"{time}-{pitch}um")
        return dict(segment=segment, scan=scan, slug=slug, mesh=mesh,
                    validation=f"{segment}_validation_mask.zarr" in files,
                    label_source=attrs["source_surface_volume"], voxel_um=4 * float(pitch))

    return list(pool.map(inspect, sorted(entries)))


def mesh_path(scan, slug, volume):
    return f"{pilot.S3}/{scan}/segments/{slug}/mesh/{slug.split('-')[0]}-on-{volume}.tifxyz"


def cache_surfaces(output, pool):
    manifest = output / "surfaces.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    catalog = aligned_catalog(pool)
    directory = output / "surfaces"
    directory.mkdir(exist_ok=True)
    prior = pilot.OUT / "annotations"
    source_records = prior / "pooled_sources.json"
    pooled_audit = json.loads(source_records.read_text()) if source_records.exists() else {}

    def prepare(item):
        segment = item["segment"]
        if segment == HOLDOUT_ALIAS:
            return
        path = directory / f"{segment}.npz"
        if path.exists():
            return
        if segment in pilot.POOLED_SEGMENTS and not item["validation"]:
            prefix = f"{pilot.LABELS}/{ALIGNED}/{segment}/{segment}"
            attrs = pilot.SOURCES[f"{prefix}_inklabels.zarr/.zattrs"]
            index = pooled_audit.get(f"{prefix}_supervision_mask.zarr/0/index")
            if (index and attrs == pooled_audit.get(f"{prefix}_inklabels.zarr/.zattrs")
                    and (prior / path.name).exists()):
                path.hardlink_to(prior / path.name)
                print(f"{segment} reused the full registered organizer mask", flush=True)
                return
        label_cache = output / "label_chunks"
        labels = pilot.labelled_pixels(
            segment, pool, pack=ALIGNED, validation=item["validation"],
            local_aligned=label_cache if (label_cache / segment).is_dir() else None,
        )
        points, normals, targets = pilot.register_surface(segment, pool, item["mesh"], 4, labels)
        temporary = path.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez(stream, points=points.astype(np.float32), normals=normals.astype(np.float32),
                     labels=targets)
        temporary.replace(path)

    with ThreadPoolExecutor(max_workers=3) as segments:
        list(segments.map(prepare, catalog))
    atomic_json(manifest, catalog)
    return catalog


def paired_mesh(item, pool):
    """Find geometric correspondences between the coarse and fine 0139 acquisitions."""
    native = mesh_path(pilot.NATIVE_SCAN, item["slug"], "20250728140407-9.362um")
    fine = item["mesh"]
    paths = [f"{mesh}/{axis}.tif" for mesh in (native, fine) for axis in "xyz"]
    axes = list(pool.map(lambda path: tifffile.imread(io.BytesIO(pilot.fetch(path))), paths))
    coarse, high = np.stack(axes[:3]), np.stack(axes[3:])
    yx = np.argwhere((coarse >= 0).all(axis=0) & np.isfinite(coarse).all(axis=0))[::5]
    # The paired public tifxyz grids preserve the unfolded origin and physical scale.
    coords = (yx * (pilot.PITCH / float(FINE_139[1]))).T
    valid = (high >= 0).all(axis=0) & np.isfinite(high).all(axis=0)
    keep = map_coordinates(valid.astype(np.float32), coords, order=1, prefilter=False) >= 0.9999
    high_xyz = np.stack([map_coordinates(axis, coords[:, keep], order=1, prefilter=False)
                         for axis in high], axis=1)
    coarse_xyz = coarse[:, yx[keep, 0], yx[keep, 1]].T
    if len(high_xyz) < 1000:
        raise ValueError(f"Too few paired geometry points: {item['segment']}")
    return high_xyz, coarse_xyz


def register_139(catalog, pool):
    pairs = {item["segment"]: paired_mesh(item, pool) for item in catalog if item["scan"] == pilot.NATIVE_SCAN}
    fine, native = map(np.concatenate, zip(*(pair for segment, pair in pairs.items() if segment != HOLDOUT_ALIAS)))
    design = np.column_stack((fine, np.ones(len(fine))))
    keep = np.ones(len(fine), dtype=bool)
    for _ in range(5):
        affine, _, rank, _ = np.linalg.lstsq(design[keep], native[keep], rcond=None)
        error = np.linalg.norm(design @ affine - native, axis=1)
        keep = error <= 4 * np.median(error)
    scale = np.linalg.svd(affine[:3], compute_uv=False)
    if rank != 4 or not np.allclose(scale, float(FINE_139[1]) / pilot.PITCH, rtol=0.08):
        raise ValueError("Invalid coarse-to-fine 0139 registration")
    error_p99 = {}
    for segment, (fine, native) in pairs.items():
        error = np.linalg.norm(fine @ affine[:3] + affine[3] - native, axis=1)
        error_p99[segment] = float(np.percentile(error, 99))
    if max(error_p99.values()) >= REGISTRATION_MARGIN / 2:
        raise ValueError(f"Published meshes do not support the overlap guard: {error_p99}")
    return dict(fine_to_native_xyz=affine.tolist(), registration_margin=REGISTRATION_MARGIN,
                paired_mesh_residual_p99=error_p99)


def intersects_holdout(low, high, affine, held_low, held_high):
    corners = np.where(CORNERS, high, low)
    mapped = corners @ affine[:3] + affine[3]
    lo = mapped.min(axis=0) - REGISTRATION_MARGIN
    hi = mapped.max(axis=0) + REGISTRATION_MARGIN
    return bool(np.any(np.all((lo < held_high) & (held_low < hi), axis=1)))


def binary_voxels(xyz, labels):
    """Discard any voxel receiving both an ink and a blank annotation."""
    ids = np.ravel_multi_index(xyz[:, ::-1].T, (WINDOW,) * 3)
    codes = np.unique(ids * 2 + labels)
    voxels = codes // 2
    good = np.ones(len(codes), dtype=bool)
    conflicts = voxels[1:] == voxels[:-1]
    good[:-1] &= ~conflicts
    good[1:] &= ~conflicts
    return voxels[good].astype(np.int32), (codes[good] % 2).astype(np.uint8)


def sheet_targets(points, normals, labels):
    """Rasterize only reviewed papyrus at signed normal distance within two voxels."""
    original = np.floor(points + 0.5).astype(np.int64)
    center, center_labels = binary_voxels(original, labels)
    aux = np.isin(np.ravel_multi_index(original[:, ::-1].T, (WINDOW,) * 3), center)
    xyz, targets = [], []
    for offset in (-2, -1, 0, 1, 2):
        nearest = np.floor(points + offset * normals + 0.5).astype(np.int64)
        distance = np.einsum("ij,ij->i", nearest - points, normals)
        keep = aux & (np.abs(distance) <= BAND)
        xyz.append(nearest[keep])
        targets.append(labels[keep])
    indices, target = binary_voxels(np.concatenate(xyz), np.concatenate(targets))
    # Unit weight at these indices is implicit. Every other voxel has weight zero.
    return dict(supervised_indices=indices, ink_target=target, center_indices=center,
                center_labels=center_labels, points=points[aux], normals=normals[aux], labels=labels[aux])


def candidates(points, labels, shape, held_low, held_high, *, affine=None, native=False):
    tree = cKDTree(points)
    centers = np.unique(np.floor_divide(points.astype(np.int32), STRIDE), axis=0) * STRIDE + STRIDE // 2
    vetoes = 0
    allowed = []
    for center in centers:
        low, high = center - WINDOW // 2, center + WINDOW // 2
        if np.any(low < 0) or np.any(high > shape):
            continue
        overlap = (native and np.any(np.all((low < held_high) & (held_low < high), axis=1)))
        if overlap or (affine is not None and intersects_holdout(low * 4, high * 4, affine, held_low, held_high)):
            vetoes += 1
            continue
        indices = np.asarray(tree.query_ball_point(center, CORE / 2, p=np.inf, return_sorted=False))
        target = labels[indices]
        if target.sum() >= 24 and (len(target) - target.sum()) >= 24:
            allowed.append((low, indices))
    if len(allowed) > MAX_PER_REPRESENTATION:
        # Spread the budget across the ordered spatial grid of large representations.
        indices = np.linspace(0, len(allowed) - 1, MAX_PER_REPRESENTATION, dtype=int)
        allowed = [allowed[index] for index in indices]
    return allowed, vetoes


def crop_row(output, reader, item, low, points, normals, labels, source, *, factor):
    x, y, z = low
    file = f"train-{item['segment']}-{x}-{y}-{z}.npz"
    high = low + WINDOW
    path = output / file
    if path.exists():
        with np.load(path, allow_pickle=False) as cached:
            target, centers = cached["ink_target"], cached["center_labels"]
            if not np.isin(target, (0, 1)).all() or not np.isin(centers, (0, 1)).all():
                raise ValueError(f"Invalid cached reviewed targets: {path}")
    else:
        arrays = sheet_targets(points - low.astype(np.float32), normals, labels)
        target, centers = arrays["ink_target"], arrays["center_labels"]
        if not len(centers) or not target.any() or np.all(target):
            return None
        temporary = path.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez(stream, ct=reader.read(low, high), **arrays)
        temporary.replace(path)
    pos = int(target.sum())
    return dict(file=file, scan=item["scan"], segment=item["segment"], source=source, split="train",
                kind="reviewed", factor=factor, low_xyz=(low * factor).tolist(), high_xyz=(high * factor).tolist(),
                voxel_um=item["voxel_um"], pos_supervised=pos, neg_supervised=int(target.size - pos),
                center_positive=int(centers.sum()), centers=len(centers))


def holdout_boxes():
    rows = fixed_rows()["test"]
    return np.array([r["low_xyz"] for r in rows]), np.array([r["high_xyz"] for r in rows])


def extract_segment(output, reader, item, surface, source, held_low, held_high, *, affine=None, factor=4):
    segment = item["segment"]
    with np.load(surface, allow_pickle=False) as data:
        points, normals, labels = (data[k] for k in ("points", "normals", "labels"))
    # Ensure a single float32 geometry representation for augmenting all reviewed sources.
    points, normals = points.astype(np.float32, copy=False), normals.astype(np.float32, copy=False)
    plan, blocked = candidates(points, labels, reader.shape[::-1], held_low, held_high,
                               affine=affine, native=factor == 1)
    print(f"{segment}: {len(plan)} planned crops and {blocked} guarded holdout vetoes", flush=True)
    if plan:
        reader.prewarm([(low, low + WINDOW) for low, _ in plan])
    rows = []
    for low, ids in plan:
        row = crop_row(output, reader, item, low, points[ids], normals[ids], labels[ids], source, factor=factor)
        if row is not None:
            rows.append(row)
    return rows, blocked


def validate_v7(manifest):
    rows, audit = manifest["rows"], manifest["audit"]
    if (manifest["version"] != 7 or manifest["window_size"] != WINDOW
            or audit["pilot_sha256"] != PILOT_DIGEST or set(audit["excluded_scrolls"]) != EXCLUDED
            or len({row["file"] for row in rows}) != len(rows)):
        raise ValueError("Invalid v7 provenance or duplicate crop files")
    tests = [row for row in rows if row["split"] == "test"]
    train = [row for row in rows if row["split"] == "train"]
    contexts = {(row["source"], tuple(row["low_xyz"])) for row in train}
    if len(contexts) < MIN_CROPS or len(tests) + len(train) != len(rows):
        raise ValueError("Incomplete v7 training and holdout corpus")
    aligned_segments = {row["segment"] for row in train if row["factor"] == 4}
    native_segments = {row["segment"] for row in train if row["factor"] == 1}
    expected_segments = {item["segment"] for item in manifest["representations"]} - {HOLDOUT_ALIAS}
    if ({row["scan"] for row in train} != REVIEWED or len(expected_segments) != 23
            or aligned_segments != expected_segments or native_segments != NATIVE_SEGMENTS):
        raise ValueError("Expected every eligible aligned representation and all four scrolls")
    validate_holdout(tests)
    held_low, held_high = holdout_boxes()
    affine = np.array(audit["fine_to_native_xyz"])
    if (affine.shape != (4, 3) or not np.isfinite(affine).all()
            or audit["registration_margin"] != REGISTRATION_MARGIN):
        raise ValueError("Invalid fine 0139 overlap transform")
    for row in train:
        scan, segment = row["scan"], row["segment"]
        factor = row["factor"]
        expected = f"s3://vesuvius-challenge-open-data/{aligned_key(scan, ALIGNED_VOLUMES)}/2"
        if factor == 1:
            expected = pilot.PROFILE["source"]
        low, high = np.array(row["low_xyz"]), np.array(row["high_xyz"])
        if (row["kind"] != "reviewed" or "teacher" in row or segment in {HOLDOUT_ALIAS, pilot.TEST}
                or row["source"] != expected or factor not in (1, 4) or np.any(low < 0)
                or np.any(high - low != factor * WINDOW) or Path(row["file"]).name != row["file"]
                or (factor == 4 and not segment.startswith(scan.lower() + "-"))
                or (factor == 1 and (scan != pilot.NATIVE_SCAN or segment not in NATIVE_SEGMENTS))):
            raise ValueError(f"Ineligible v7 source: {row}")
        if factor == 1 and np.any(np.all((low < held_high) & (held_low < high), axis=1)):
            raise ValueError(f"Native CT intersects the original w044 context: {row}")
        if scan == pilot.NATIVE_SCAN and factor == 4 and intersects_holdout(low, high, affine, held_low, held_high):
            raise ValueError(f"0139 input intersects the guarded native w044 holdout: {row}")


def build(output, catalog, pool):
    path = output / "manifest.json"
    if path.exists():
        validate_v7(json.loads(path.read_text()))
        return
    registration_path = output / "registration.json"
    if not registration_path.exists():
        atomic_json(registration_path, register_139(catalog, pool))
    registration = json.loads(registration_path.read_text())
    affine = np.array(registration["fine_to_native_xyz"])
    held_low, held_high = holdout_boxes()
    original = json.loads((V5_DATASET / "manifest.json").read_text())
    validate_rows(original)
    rows, vetoes = [], Counter()
    for scan in sorted(REVIEWED):
        source, metadata = aligned_source(scan, ALIGNED_VOLUMES)
        reader = NativeCT(cache=ROOT / "ct_cache" / f"{scan}_ink9um_level2",
                          source=source, metadata=metadata)
        try:
            for item in catalog:
                segment = item["segment"]
                if item["scan"] != scan or segment == HOLDOUT_ALIAS:
                    continue
                prepared, blocked = extract_segment(
                    output, reader, item, output / "surfaces" / f"{segment}.npz",
                    source, held_low, held_high, affine=affine if scan == pilot.NATIVE_SCAN else None,
                )
                vetoes[segment] = blocked
                rows.extend(prepared)
                print(f"{segment}: {len(rows)} total written crops", flush=True)
        finally:
            reader.close()
    native = open_native_ct({"scan": pilot.NATIVE_SCAN, "offline": False})
    try:
        for segment in sorted(NATIVE_SEGMENTS):
            item = dict(segment=segment, scan=pilot.NATIVE_SCAN, voxel_um=pilot.PITCH)
            source = pilot.OUT / "annotations" / f"{segment}.npz"
            prepared, blocked = extract_segment(output, native, item, source, pilot.PROFILE["source"],
                                                held_low, held_high, factor=1)
            rows.extend(prepared)
            vetoes[segment] = blocked
            print(f"{segment}: {len(rows)} total written crops", flush=True)
    finally:
        native.close()
    for row in original["rows"]:
        if row["split"] == "test":
            old, new = V5_DATASET / row["file"], output / row["file"]
            if not new.exists():
                new.hardlink_to(old)
            elif not new.samefile(old):
                raise ValueError(f"Existing holdout differs from the frozen v5 input: {new}")
            rows.append(row)
    audit = dict(original["audit"], **registration, vetoes=dict(vetoes),
                 excluded_aligned_segment=HOLDOUT_ALIAS, encoder_initialization="random",
                 band_voxels=BAND, stride=STRIDE, representation_crop_limit=MAX_PER_REPRESENTATION)
    manifest = dict(version=7, window_size=WINDOW, audit=audit, rows=rows, representations=catalog)
    validate_v7(manifest)
    atomic_json(path, manifest)
    print(json.dumps(dict(train=Counter(r["scan"] for r in rows if r["split"] == "train"), holdout=48)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATASET)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--surfaces-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            catalog = cache_surfaces(args.output, pool)
            if not args.surfaces_only:
                build(args.output, catalog, pool)


if __name__ == "__main__":
    main()
