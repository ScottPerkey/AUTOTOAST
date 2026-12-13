"""Build reviewed 128³ crops and audit the fixed v4 w044 holdout."""

import argparse
import fcntl
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, ensure_environment

if __name__ == "__main__":
    ensure_environment()

import numpy as np
from scipy.spatial import cKDTree

from pipeline.ct import NativeCT, open_native_ct
from pipeline.profiles import ROOT, resolve_profile
from tools import experiment_3d_ink as pilot
from tools.distill_3d_ink import (
    CUBE, STUDIO_PROVENANCE, candidate_assemblies, load_surface, verify_studio_checkpoint,
)

DATASET = ROOT / "datasets/ink3d_reviewed_v5"
PILOT_DIGEST = "486392323a10782ea4d3f4c71c86797a1748454bd30260c44591f9a51c8cf719"
WINDOW = 128
HALO = (WINDOW - CUBE) // 2
REVIEWED = {"PHerc0139", "PHercParis4", "PHerc0814", "PHerc1667"}
DISTILLED = "PHerc0306B"
PRIZES = "https://scrollprize.org/prizes"
EXCLUDED = set(STUDIO_PROVENANCE["grand_prize_scrolls"])
ALIGNED = "aligned-scrollprizeorg-21slices"
HF_TREE = "https://huggingface.co/api/buckets/scrollprize/datasets/tree/"
STUDIO_ROWS = (STUDIO_PROVENANCE["pretraining_recipe"].replace(
    "github.com/", "raw.githubusercontent.com/").replace("/tree/main/", "/main/")
    + "/reference/orientation-expanded9.json")
VOLUMES = {
    "PHercParis4": ("20260411134726", "2.4", "2.400"),
    "PHerc0814": ("20260309142202", "2.399", "2.399"),
    "PHerc1667": ("20251217075048", "2.399", "2.399"),
}
DISTILLED_ROOTS = ("pherc0306b_w074", "pherc0306b_25mm")


def list_bucket(path):
    url = f"{HF_TREE}{path}?recursive=false&limit=1000"
    response = pilot.SESSION.get(url, timeout=(10, 60))
    response.raise_for_status()
    if "next" in response.links:
        raise ValueError(f"Unexpected paginated labeled directory: {path}")
    return [entry["path"].rsplit("/", 1)[-1] for entry in response.json()]


def exclusion_audit():
    response = pilot.fetch(PRIZES).decode()
    section = re.split(r'id="2027-grand-prize"', response)[-1].split("Submission criteria and requirements")[0]
    found = set(re.findall(r'/data_browser/(PHerc\w+)', section))
    if found != EXCLUDED:
        raise ValueError(f"Organizer's Grand Prize list changed: {sorted(found)}")
    teacher = json.loads(pilot.fetch(STUDIO_ROWS))
    # Expanded9's internal w028 alias is the very same physical w044 segment.
    blocked = sorted(row["id"] for row in teacher if row["scroll"] == pilot.NATIVE_SCAN
                     and row["id"] in {"w044", "pherc0139-w028"})
    if set(blocked) != {"w044", "pherc0139-w028"}:
        raise ValueError("Recheck the teacher records and the physical w044 aliases")
    if (REVIEWED | {DISTILLED}) & found:
        raise ValueError("Training sources overlap the Grand Prize list")
    return dict(rules=PRIZES, excluded_scrolls=sorted(found), reviewed_scrolls=sorted(REVIEWED),
                distilled_scroll=DISTILLED, studio_holdout_rows=blocked,
                studio_reference=STUDIO_ROWS, studio_eligible_for_w044=False)


def fixed_rows():
    path = pilot.OUT / "cubes/manifest.json"
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != PILOT_DIGEST:
        raise ValueError("v4 cube manifest differs from the comparison report")
    source = json.loads(contents)
    if len(source["test"]) != 48 or any(
        row["scan"] != pilot.NATIVE_SCAN or row["segment"] != pilot.TEST for row in source["test"]
    ):
        raise ValueError("Expected exactly 48 native w044 crops")
    return source


def surface_targets(points, labels):
    """Rasterize just the annotated centers, discarding conflicting binary labels."""
    xyz = np.floor(points + 0.5).astype(np.int64)
    if np.any(xyz < 0) or np.any(xyz >= WINDOW):
        raise ValueError("Annotation outside the input crop")
    ids, inverse = np.unique(np.ravel_multi_index(xyz[:, ::-1].T, (WINDOW,) * 3), return_inverse=True)
    labels = labels.astype(np.float32)
    mass = np.bincount(inverse, weights=labels) / np.bincount(inverse)
    keep = (mass == 0) | (mass == 1) if np.isin(labels, (0, 1)).all() else np.ones(len(ids), bool)
    target = np.zeros((WINDOW,) * 3, dtype=np.float16)
    weight = np.zeros(target.shape, dtype=np.uint8)
    target.flat[ids[keep]] = mass[keep]
    weight.flat[ids[keep]] = 1
    return target, weight, keep[inverse]


def store(output, row, ct, points, normals, labels, **extra):
    if ct.shape != (WINDOW,) * 3 or ct.dtype != np.uint8:
        raise ValueError(f"Wrong CT shape or dtype: {row}")
    points, normals, labels = (a.astype(np.float32) for a in (points, normals, labels))
    target, weight, keep = surface_targets(points, labels)
    supervised = int(weight.sum())
    positives = int(np.count_nonzero(target >= 0.5))
    if supervised == 0:
        raise ValueError(f"No annotated centers: {row}")
    row.update(pos_supervised=positives, neg_supervised=supervised - positives)
    path = output / row["file"]
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, ct=ct, ink_target=target, loss_weight=weight,
                            points=points, normals=normals, labels=labels, aux_keep=keep, **extra)
    temporary.replace(path)
    return row


def pilot_crops(output, source, pool):
    uv_path = output / "w044_uv.npz"
    if not uv_path.exists():
        points, _, labels, uv, shape = pilot.surface(pilot.TEST, pool, with_uv=True)
        with np.load(pilot.OUT / "annotations/w044.npz", allow_pickle=False) as old:
            if not np.array_equal(points, old["points"]) or not np.array_equal(labels, old["labels"]):
                raise ValueError("w044 annotations differ from the v4 cache")
        np.savez_compressed(uv_path, points=points, uv=uv, shape=shape)
    with np.load(uv_path, allow_pickle=False) as cached:
        tree = cKDTree(cached["points"])
        uv, uv_shape = cached["uv"], cached["shape"]
    lo = (pilot.CONTEXT - WINDOW) // 2
    region = (slice(lo, lo + WINDOW),) * 3
    for split in ("train", "test"):
        for old in source[split]:
            row = dict(old, split=split, kind="reviewed", source=resolve_profile(old["scan"])["source"])
            row["low_xyz"] = (np.array(old["low_xyz"]) + lo * old["factor"]).tolist()
            row["high_xyz"] = (np.array(old["high_xyz"]) - lo * old["factor"]).tolist()
            with np.load(pilot.OUT / "cubes" / row["file"], allow_pickle=False) as data:
                extra = {}
                if split == "test":
                    distance, index = tree.query(data["points"] + old["low_xyz"])
                    if np.any(distance > 1e-6):
                        raise ValueError(f"Could not recover original unfolded coordinates: {row['file']}")
                    extra.update(uv=uv[index], uv_shape=uv_shape)
                yield store(output, row, data["ct"][region], data["points"] - lo,
                            data["normals"], data["labels"], **extra)


def aligned_key(scan, volumes=VOLUMES):
    time, _, pitch = volumes[scan]
    return f"{scan}/volumes/{time}-{pitch}um-0.2m-78keV-masked.zarr"


def aligned_source(scan, volumes=VOLUMES):
    key = aligned_key(scan, volumes)
    source = f"s3://vesuvius-challenge-open-data/{key}/2"
    metadata = pilot.source_json(f"{pilot.S3}/{key}/2/.zarray")
    if (metadata["dtype"], metadata["compressor"], metadata["dimension_separator"]) != ("|u1", None, "/"):
        raise ValueError(f"Unexpected pooled CT encoding: {source}")
    attrs = pilot.source_json(f"{pilot.S3}/{key}/.zattrs")
    level = next(x for x in attrs["multiscales"][0]["datasets"] if x["path"] == "2")
    if level["coordinateTransformations"] != [{"scale": [4.0] * 3, "type": "scale"}]:
        raise ValueError(f"Unexpected pooled CT grid: {source}")
    return source, metadata


def reviewed_aligned(output, scan, reader, pool, *, max_tiles):
    time, mesh_pitch, _ = VOLUMES[scan]
    bucket = f"ink_9um/labels/{ALIGNED}"
    for segment in list_bucket(bucket):
        if not segment.startswith(scan.lower() + "-") or segment in pilot.POOLED_SEGMENTS:
            continue
        path = f"{bucket}/{segment}"
        attrs = pilot.source_json(f"{pilot.LABELS}/{ALIGNED}/{segment}/{segment}_inklabels.zarr/.zattrs")
        match = re.fullmatch(rf"{pilot.S3}/{scan}/segments/([^/]+)/surface-volumes/[^/]+-volume-{time}\.zarr",
                             attrs["source_surface_volume"])
        pitch = 4 * float(mesh_pitch)
        if (not match or attrs["source_surface_volume_level"] != 2
                or attrs["annotation_center_channel"] != 10
                or not np.allclose(attrs["output_resolution_um_zyx"], pitch, atol=1e-6, rtol=0)):
            raise ValueError(f"Cannot reconcile labeled surface and CT source: {segment}")
        slug = match[1]
        base = f"{pilot.S3}/{scan}/segments/{slug}/mesh/{slug.split('-')[0]}-on-{time}-{mesh_pitch}um.tifxyz"
        cache = output / f".{segment}_surface.npz"
        if not cache.exists():
            names = list_bucket(path)
            annotations = pilot.labelled_pixels(
                segment, pool, pack=ALIGNED, validation=f"{segment}_validation_mask.zarr" in names,
                max_tiles=max_tiles,
            )
            points, normals, labels = pilot.register_surface(segment, pool, base, 4, annotations)
            np.savez_compressed(cache, points=points, normals=normals, labels=labels)
        with np.load(cache, allow_pickle=False) as saved:
            points, normals, labels = (saved[key] for key in ("points", "normals", "labels"))
        yield segment, slug, pitch, points, normals, labels


def sampled_crops(output, reader, scan, segment, slug, spacing, points, normals, labels,
                  *, source, kind, limit, factor=1, native_step=1):
    rng = np.random.default_rng(pilot.SEED)
    candidates = pilot.groups(points, labels >= 0.5, rng, len(points))
    emitted = 0
    for planned_low, indices in candidates:
        low = planned_low + pilot.MARGIN - HALO
        high = low + WINDOW
        if np.any(low < 0) or np.any(high * factor > reader.shape[::-1]):
            continue
        row = dict(file=f"train-{segment}-{emitted:03d}.npz", scan=scan, segment=segment,
                   source=source, kind=kind, split="train", volume_segment=slug,
                   low_xyz=(low * native_step).tolist(), high_xyz=(high * native_step).tolist(),
                   factor=native_step, voxel_um=spacing)
        ct = reader.read(low * factor, high * factor)
        if factor > 1:
            ct = pilot.box_average(ct, factor)
        yield store(output, row, ct, points[indices] - low, normals[indices], labels[indices])
        emitted += 1
        if emitted == limit:
            break
    if not emitted:
        raise ValueError(f"No eligible supervised crops in {segment}")


def distilled_crops(output, reader):
    verify_studio_checkpoint()
    config = resolve_profile(DISTILLED)
    for name in DISTILLED_ROOTS:
        for folder, geometry in candidate_assemblies(ROOT / "outputs" / name):
            points, normals, labels, provenance, contrast = load_surface(folder, geometry, studio_only=True)
            # Use the high-contrast stroke anchors and the low-response blank anchors.
            keep = (labels >= contrast["cutoff"]) | (labels <= 0.1)
            folder_id = f"{name}-{folder.name}"
            for row in sampled_crops(output, reader, DISTILLED, folder_id, folder_id, config["voxel_um"],
                                     points[keep], normals[keep], labels[keep], source=config["source"],
                                     kind="studio_softloss", limit=24):
                yield dict(row, teacher=provenance, normalization=contrast)


def validate_holdout(test):
    original = fixed_rows()
    if len(test) != 48:
        raise ValueError("The holdout must contain exactly 48 crops")
    for row, old in zip(test, original["test"]):
        margin = (pilot.CONTEXT - WINDOW) // 2
        if (any(row[k] != old[k] for k in ("file", "scan", "segment", "voxel_um", "factor"))
                or row["low_xyz"] != (np.asarray(old["low_xyz"]) + margin).tolist()
                or row["high_xyz"] != (np.asarray(old["high_xyz"]) - margin).tolist()):
            raise ValueError(f"Changed holdout crop: {row}")
    return original["test"]


def validate_rows(manifest):
    rows, audit = manifest["rows"], manifest["audit"]
    if (manifest["version"] != 5 or manifest["window_size"] != WINDOW
            or audit["pilot_sha256"] != PILOT_DIGEST or set(audit["excluded_scrolls"]) != EXCLUDED
            or len({row["file"] for row in rows}) != len(rows)):
        raise ValueError("Invalid v5 provenance or duplicate crops")
    original_test = validate_holdout([row for row in rows if row["split"] == "test"])
    test_lo = np.array([row["low_xyz"] for row in original_test])
    test_hi = np.array([row["high_xyz"] for row in original_test])
    training = [row for row in rows if row["split"] == "train"]
    if {row["scan"] for row in training if row["kind"] == "reviewed"} != REVIEWED:
        raise ValueError("Every reviewed scroll must be represented")
    source_ids = {scan: {f"s3://vesuvius-challenge-open-data/{aligned_key(scan)}/2"}
                  for scan in VOLUMES}
    for scan in (pilot.NATIVE_SCAN, pilot.POOLED_SCAN, DISTILLED):
        source_ids.setdefault(scan, set()).add(resolve_profile(scan)["source"])
    for row in rows:
        scan = row["scan"]
        expected = {DISTILLED} if row["kind"] == "studio_softloss" else REVIEWED
        if (row["kind"] not in {"reviewed", "studio_softloss"} or scan not in expected or scan in EXCLUDED
                or row["source"] not in source_ids[scan]
                or row["split"] not in {"train", "test"} or Path(row["file"]).name != row["file"]
                or np.any(np.array(row["low_xyz"]) < 0)
                or not np.all(np.array(row["high_xyz"]) - row["low_xyz"] == WINDOW * row["factor"])):
            raise ValueError(f"Ineligible source or crop: {row}")
    for row in training:
        if row["scan"] == pilot.NATIVE_SCAN and (
            row["source"] != pilot.PROFILE["source"] or row["segment"] == pilot.TEST
            or np.any(np.all((row["low_xyz"] < test_hi) & (test_lo < row["high_xyz"]), axis=1))
        ):
            raise ValueError(f"Training overlaps or cannot be aligned to the original w044 holdout: {row}")


def build_reviewed(output, audit):
    source = fixed_rows()
    rows = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for scan in VOLUMES:
            volume, metadata = aligned_source(scan)
            reader = NativeCT(cache=ROOT / "ct_cache" / f"{scan}_ink9um_level2",
                              source=volume, metadata=metadata)
            try:
                for segment, slug, spacing, points, normals, labels in reviewed_aligned(
                    output, scan, reader, pool, max_tiles=96
                ):
                    group = list(sampled_crops(output, reader, scan, segment, slug, spacing, points, normals,
                                               labels, source=volume, kind="reviewed",
                                               limit=32 if scan == "PHerc0814" else 8, native_step=4))
                    rows.extend(group)
                    print(f"{segment}: {len(group)} reviewed cubes", flush=True)
            finally:
                reader.close()
        rows.extend(pilot_crops(output, source, pool))
    manifest = dict(version=5, window_size=WINDOW, audit=audit, rows=rows,
                    annotation_sources={**source["sources"], **pilot.SOURCES})
    validate_rows(manifest)
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps(dict(reviewed=Counter(row["scan"] for row in rows if row["split"] == "train"),
                          holdout=48)), flush=True)


def build_studio(output, audit):
    reader = open_native_ct({"scan": DISTILLED, "offline": True})
    try:
        distilled = list(distilled_crops(output, reader))
    finally:
        reader.close()
    if {row["segment"].rsplit("-assembly_", 1)[0] for row in distilled} != set(DISTILLED_ROOTS):
        raise ValueError("Expected Studio cubes from both w074 and 25mm")
    atomic_json(output / "studio_subset.json", dict(audit=audit, rows=distilled))
    print(f"Prepared {len(distilled)} Studio cubes. Eligible for w044: "
          f"{audit['studio_eligible_for_w044']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATASET)
    parser.add_argument("--subset", choices=("all", "reviewed", "studio"), default="all")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    audit = dict(exclusion_audit(), pilot_sha256=PILOT_DIGEST)
    with ExitStack() as stack:
        for subset, build in (("reviewed", build_reviewed), ("studio", build_studio)):
            if args.subset not in ("all", subset):
                continue
            lock = stack.enter_context((output / f".{subset}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = output / ("manifest.json" if subset == "reviewed" else "studio_subset.json")
            if manifest.exists():
                if json.loads(manifest.read_text())["audit"] != audit:
                    raise ValueError(f"Existing {subset} manifest has an outdated audit: {manifest}")
            else:
                build(output, audit)


if __name__ == "__main__":
    main()
