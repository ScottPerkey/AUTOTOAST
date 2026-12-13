"""Distill existing certified local ink renders into masked ZYX CT cubes."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import tifffile
from PIL import Image, ImageDraw

from pipeline.common import atomic_json, configuration, ensure_environment
from pipeline.infer import STUDIO_CHECKPOINT_SHA256, STAGE_CLI
from pipeline.ct import open_native_ct
from pipeline.profiles import ROOT, native_pitch_um, resolve_profile

CUBE = 96
LEGACY_STRIDES = {"PHerc0306B": 96, "PHerc1667": 32}
STRIDES = {**LEGACY_STRIDES, "PHerc0306B": 24}
PREVIOUS_DATASET = ROOT / "datasets/ink3d_distilled_v2"
DATASET = ROOT / "datasets/ink3d_distilled_v3"
BLOCK_CUBES = 4
BLOCK_SIZE = BLOCK_CUBES * CUBE
LEGACY_MANIFEST_VERSION = 3
MANIFEST_VERSION = 4
MIN_INK_FRACTION, MAX_INK_FRACTION = 0.01, 0.15
MIN_INK_SCORE = 0.45
TRACE_SHA256 = "812ffe2b42b3293974052ebbee60a0fe939ca2bfc3f03a517a0bc2e2339e5da2"
TRACE_W044_REFERENCE = "https://github.com/Jashann/vesuvius-scrolling/blob/main/docs/TRACE.md#2-data"
S1_CHECKPOINT = "checkpoints/1667_iter5"
# TRACE v3B uses the organizer-permitted ink_9um initialization. The PHerc1667
# iteration-5 checkpoint was fine-tuned on PHerc1667 segment l_2.
# https://github.com/Jashann/vesuvius-scrolling/blob/main/docs/TRACE.md
# https://huggingface.co/scrollprize/PHerc.1667-iteration-5
TRACE_MAPS = {
    "pherc0306b_w074_full": ("trace_probability_sharpened.tif", "04_depth_sharpen_report.json"),
    "pherc0306b_w074": ("trace_probability_plus.tif", "04_ink_product_report.json"),
    "pherc0306b_25mm": ("trace_probability_plus.tif", "04_trace_only_report.json"),
}
S1_ROOTS = (
    "recto_5mm_verify", "recto_clean_15mm", "square_5mm_test", "post_stitch_verify",
    "recto_anchor_patch_a", "recto_anchor_patch_b", "recto_anchor_patch_c",
    "recto_stitch_verify", "recto_independent_patch", "recto_15mm_verify",
    "arap_5mm_verify", "clean_test_1024", "goal_a_20mm",
    "full_half_scroll_4800z", "full_half_scroll_v1", "full_scroll_11k_v1",
    "stage3_baseline.ZH6xvH", "stage3_final.IEtcPO", "stage3_resident.gs9fV1",
    "stitch_post_arap_smoke.R9X9c4", "stitch_resident_final.pUWSoc",
)
TRAINING_ROOTS = {"PHerc0306B": tuple(TRACE_MAPS), "PHerc1667": S1_ROOTS}


STUDIO_MAP = "studio_softloss_probability.tif"
STUDIO_REPORT = "studio_softloss_report.json"
STUDIO_CHECKPOINT = (
    ROOT / "models/studio-softloss-20261023/studio-softloss-20261023-ema.safetensors"
)
STUDIO_UPSTREAM = "https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt"
# Soft-loss keeps the same corpus as continued pretraining and inherits the scratch Studio model.
STUDIO_PROVENANCE = {
    "sha256": STUDIO_CHECKPOINT_SHA256,
    "softloss_recipe": STUDIO_UPSTREAM + "/tree/main/studio-softloss-20261023",
    "pretraining_recipe": STUDIO_UPSTREAM + "/tree/main/studio-multiscroll-cpt-20261023",
    "scratch_recipe": STUDIO_UPSTREAM + "#base-studio-training-details",
    "rules": "https://scrollprize.org/prizes#3d-ink-detection-prize",
    "training_scrolls": [
        "PHerc0814", "PHerc0841", "PHerc0009B", "PHercParis4", "PHerc0172", "PHerc0139",
        "PHerc1667", "PHerc0500P2", "PHercMAN5", "PHerc0343P",
    ],
    "training_fragments": [1, 2, 3, 5, 6],
    "held_out_evaluation_scroll": "PHerc0211",
    "grand_prize_scrolls": [
        "PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268", "PHerc0358",
        "PHerc0800", "PHerc0813", "PHerc0826", "PHerc1203", "PHerc1218", "PHerc1447",
        "PHerc1545",
    ],
}


def verify_studio_checkpoint():
    if describe(STUDIO_CHECKPOINT)["sha256"] != STUDIO_CHECKPOINT_SHA256:
        raise ValueError(f"Unexpected Studio release weights: {STUDIO_CHECKPOINT}")
    # Expanded9 maps fragments 1–3, 5 and 6 to these physical parent scrolls.
    fragment_parents = {"PHercParis2", "PHercParis1", "PHerc1667", "PHerc0051"}
    training_scrolls = set(STUDIO_PROVENANCE["training_scrolls"]) | fragment_parents
    if training_scrolls & set(STUDIO_PROVENANCE["grand_prize_scrolls"]):
        raise ValueError("The Studio training corpus intersects the Grand Prize scroll list")


def teacher_inputs(folder, *, legacy=False):
    root = folder.parents[1]
    if root.name in TRACE_MAPS:
        if not legacy:
            return [(folder / STUDIO_MAP, folder / STUDIO_REPORT)]
        name, report = TRACE_MAPS[root.name]
        return [(folder / name, folder / report)]
    if folder.parent.name == "surfaces":
        return [(folder / "forward_probability.tif", root / "04_report.json"),
                (folder / "distill_forward_probability.tif", folder / "04_distill_teacher_report.json")]
    return [(folder / name, folder / "04_report.json")
            for name in ("tta_probability.tif", "forward_probability.tif")]


def ct_factor(voxel_um):
    """Match the training CT grid for fine scans near 2.4 µm."""
    return 4 if 2.0 <= voxel_um <= 3.0 else 1


def box_average(ct, factor):
    """Low-pass with a voxel box before decimation, rounding back to uint8."""
    if factor == 1:
        return ct
    z, y, x = (n // factor for n in ct.shape)
    blocks = ct.reshape(z, factor, y, factor, x, factor)
    total = blocks.sum(axis=(1, 3, 5), dtype=np.uint16)
    return ((total + factor**3 // 2) // factor**3).astype(np.uint8)


def validation_block(block):
    x, y, z = block
    return (3 * x + 7 * y + 11 * z) % 5 == 0


def spatial_split(block):
    return "val" if validation_block(block) else "train"


def cube_partition(origin):
    """Return a split only if all blocks touched by the half-open cube agree."""
    block = tuple(i // BLOCK_SIZE for i in origin)
    last = tuple((i + CUBE - 1) // BLOCK_SIZE for i in origin)
    split = spatial_split(block)
    touched = product(*(range(a, b + 1) for a, b in zip(block, last)))
    return block, split if all(spatial_split(other) == split for other in touched) else None


def local_path(path):
    resolved = path.resolve()
    if resolved != path:
        raise ValueError(f"Unexpected symlink in training inputs: {path}")
    return path.relative_to(ROOT).as_posix()


def candidate_assemblies(root):
    report = root / "05_report.json"
    run = read_report(report) if report.is_file() else {}
    accepted = {item["id"]: item for item in run.get("assemblies", ())} if run.get("ct_only") else {}
    for folder in sorted(root.glob("stitched/assembly_*")):
        stitch = folder / "stitch_report.json"
        item = accepted.get(folder.name)
        if (item and item.get("geometry", {}).get("positive_local_jacobian")
                and stitch.is_file() and read_report(stitch).get("ct_only")):
            yield folder, (report, stitch)
        else:
            print(f"Skip {local_path(folder)}: no accepted geometry in stitch reports", flush=True)
    for folder in sorted(root.glob("surfaces/sheet_*")):
        cert = folder / "geometry_certificate.json"
        report = read_report(cert) if cert.is_file() else {}
        if report.get("certified") is True and report.get("ct_only") is True:
            yield folder, (cert,)


def read_report(path):
    local_path(path)
    return json.loads(path.read_text())


def describe(path):
    name = local_path(path)
    with path.open("rb") as stream:
        return {"path": name, "sha256": file_digest(stream, "sha256").hexdigest()}


def audit_trace_w044():
    """Audit the recto TRACE maps proposed for the strict w044 training set."""
    audit = {}
    for root in ("pherc0306b_w074", "pherc0306b_25mm"):
        folder = ROOT / "outputs" / root / "stitched/assembly_0001"
        probability, report = (folder / name for name in TRACE_MAPS[root])
        entry = dict(eligible=False, probability=local_path(probability))
        if probability.is_file() and report.is_file():
            metadata = read_report(report)
            checkpoint = metadata.get("trace", metadata)
            entry.update(report=describe(report), checkpoint_sha256=checkpoint.get("sha256"))
        if entry.get("checkpoint_sha256") == TRACE_SHA256:
            entry.update(blocked_training_segments=["w044"], reference=TRACE_W044_REFERENCE)
        else:
            entry["reason"] = "Missing TRACE provenance or unverified checkpoint lineage"
        audit[root] = entry
    return audit


def studio_probability(folder, *, render=False):
    teacher, report = folder / STUDIO_MAP, folder / STUDIO_REPORT
    if render and not (teacher.is_file() and report.is_file()):
        subprocess.run([sys.executable, str(STAGE_CLI), "--assembly", str(folder),
                        "--studio-softloss"], check=True)
    metadata = read_report(report)
    if (metadata.get("checkpoint_sha256") != STUDIO_CHECKPOINT_SHA256
            or not any(item.get("polarity") == 1
                       and item.get("checkpoint_sha256") == STUDIO_CHECKPOINT_SHA256
                       and Path(item["probability"]).name == STUDIO_MAP
                       for item in metadata.get("results", ()))):
        raise ValueError(f"Unexpected Studio checkpoint or recto polarity: {report}")
    return teacher, report


def contrast_normalize(probability):
    p50, p99_5 = np.percentile(probability, (50, 99.5))
    normalized = np.clip((probability - p50) / max(p99_5 - p50, 1e-4), 0.0, 1.0)
    cutoff = max(MIN_INK_SCORE, float(np.percentile(normalized, 95)))
    return normalized, dict(p50=float(p50), p99_5=float(p99_5), cutoff=cutoff)


def load_surface(folder, geometry, *, studio_only=False):
    teacher, report = studio_probability(folder, render=True)
    trace, trace_report = teacher_inputs(folder, legacy=True)[0]
    trace_files = []
    if not studio_only and trace.is_file():
        metadata = read_report(trace_report)
        checkpoint = metadata.get("trace", metadata)
        if (checkpoint.get("sha256") != TRACE_SHA256
                or Path(checkpoint.get("checkpoint", "")).name != "trace_v3b.pth"):
            raise ValueError(f"Unexpected TRACE checkpoint: {trace_report}")
        trace_files = [trace, trace_report]

    xyz, normals, valid = (folder / f"{name}.npy" for name in ("xyz", "normals", "valid"))
    files = [teacher, report, *trace_files, xyz, normals, valid, *geometry]
    mask_path = folder / "inference_valid.npy"
    if mask_path.is_file():
        files.append(mask_path)
    if not all(path.is_file() for path in files):
        print(f"Skip {local_path(folder)}: missing paired geometry", flush=True)
        return None
    provenance = [describe(path) for path in files]

    points = np.load(xyz, mmap_mode="r", allow_pickle=False)
    vectors = np.load(normals, mmap_mode="r", allow_pickle=False)
    mask = np.load(valid, allow_pickle=False).astype(bool)
    probability = tifffile.imread(teacher)
    if (mask.ndim != 2 or points.shape != (*mask.shape, 3)
            or vectors.shape != points.shape or probability.shape != mask.shape):
        raise ValueError(f"Geometry/teacher shape mismatch: {folder}")
    if mask_path.is_file():
        inferred = np.load(mask_path, allow_pickle=False)
        if inferred.shape != mask.shape:
            raise ValueError(f"Inference validity shape mismatch: {folder}")
        mask &= inferred.astype(bool)
    if (not np.isfinite(probability[mask]).all()
            or np.any((probability[mask] < 0) | (probability[mask] > 1))):
        raise ValueError(f"Invalid teacher probabilities: {folder}")
    # The historical TRACE exports use zero for uncovered pixels, including
    # outside the sharpened w074 claim footprint. Use Studio there.
    trace_pixels = 0
    if trace_files:
        auxiliary = tifffile.imread(trace)
        if (auxiliary.shape != mask.shape or not np.isfinite(auxiliary[mask]).all()
                or np.any((auxiliary[mask] < 0) | (auxiliary[mask] > 1))):
            raise ValueError(f"Invalid TRACE probabilities: {trace}")
        both = mask & (auxiliary > 0)
        trace_pixels = int(both.sum())
        probability[both] = 0.5 * (probability[both] + auxiliary[both])
    if not mask.any():
        print(f"Skip {local_path(folder)}: empty teacher support", flush=True)
        return None
    points = points[mask].astype(np.float32)
    vectors = vectors[mask].astype(np.float32)
    probability = probability[mask].astype(np.float32)
    lengths = np.linalg.norm(vectors, axis=1)
    usable = np.isfinite(points).all(axis=1) & np.isfinite(lengths) & (lengths >= 1e-6)
    invalid_geometry = len(points) - int(np.count_nonzero(usable))
    if not usable.any():
        print(f"Skip {local_path(folder)}: no usable normal vectors", flush=True)
        return None
    if invalid_geometry:
        print(f"{local_path(folder)}: excluded {invalid_geometry} invalid geometry pixels", flush=True)
        points, vectors, lengths, probability = (a[usable] for a in (points, vectors, lengths, probability))
    normalized, contrast = contrast_normalize(probability)
    contrast.update(valid_pixels=len(points), invalid_geometry_pixels=invalid_geometry,
                    trace_overlap_pixels=trace_pixels)
    targets = normalized if studio_only else normalized >= contrast["cutoff"]
    return points, vectors / lengths[:, None], targets, provenance, contrast


def project(points, normals, positive, size):
    """Rasterize XYZ normal segments into ZYX arrays once per spatial block."""
    shape = tuple(size[::-1])
    ink = np.zeros(shape, np.uint8)
    sheet = np.zeros(shape, np.uint8)
    weight = np.zeros(shape, np.uint8)
    for depth in np.arange(-3, 3.5, 0.5, dtype=np.float32):
        xyz = np.floor(points + depth * normals + 0.5).astype(np.int32)
        valid = ((xyz >= 0) & (xyz < size)).all(axis=1)
        zyx = tuple(xyz[valid, ::-1].T)
        weight[zyx] = 1
        if abs(depth) <= 1:
            sheet[zyx] = 1
            ink[tuple(xyz[valid & positive, ::-1].T)] = 1
    return ink, sheet, weight


def cube_groups(points):
    tiles = np.floor((points + 0.5) / CUBE).astype(np.int32)
    order = np.lexsort(tiles.T)
    sorted_tiles = tiles[order]
    edges = np.r_[0, np.flatnonzero(np.any(np.diff(sorted_tiles, axis=0), axis=1)) + 1,
                  len(points)]
    return {tuple(sorted_tiles[a]): order[a:b] for a, b in zip(edges[:-1], edges[1:])}


def windows_by_block(points, groups, stride, shape, factor, counts):
    candidates = set()
    for indices in groups.values():
        local = points[indices]
        first = np.ceil((local.min(axis=0) - CUBE - 2.5) / stride).astype(int)
        last = np.floor((local.max(axis=0) + 3.5) / stride).astype(int)
        candidates.update(product(*(range(a, b + 1) for a, b in zip(first, last))))
    blocks = {}
    for tile in sorted(candidates):
        origin = tuple(i * stride for i in tile)
        if any(x < 0 or (x + CUBE) * factor > n for x, n in zip(origin, shape)):
            counts["out_of_bounds"] += 1
            continue
        block, split = cube_partition(origin)
        if split is None:
            counts["split_boundary"] += 1
            continue
        blocks.setdefault(block, []).append((origin, split))
    return blocks


def distill_surface(reader, read_ct, folder, surface, scan, factor, destination, generation):
    points, normals, positive, provenance, contrast = surface
    # Box-averaged voxels are centered in each factor³ native input block.
    points = (points - (factor - 1) / 2) / factor
    groups = cube_groups(points)
    spacing = native_pitch_um(scan) * factor
    source = local_path(folder)
    counts = Counter()
    blocks = windows_by_block(points, groups, STRIDES[scan], reader.shape[::-1], factor, counts)
    for block, windows in blocks.items():
        origins = np.array([origin for origin, _ in windows])
        start, stop = origins.min(axis=0), origins.max(axis=0) + CUBE
        first, last = (start - 3) // CUBE, (stop + 2) // CUBE
        adjacent = [groups[key] for key in product(*(range(a, b + 1) for a, b in zip(first, last)))
                    if key in groups]
        if not adjacent:
            continue
        indices = np.concatenate(adjacent)
        local = points[indices] - start
        size = stop - start
        arrays = project(local, normals[indices], positive[indices], size)
        for origin, split in windows:
            xyz = np.asarray(origin)
            low, high = xyz * factor, (xyz + CUBE) * factor
            region = tuple(slice(a, a + CUBE) for a in (xyz - start)[::-1])
            ink, sheet, weight = (array[region] for array in arrays)
            sheet_count = int(np.count_nonzero(sheet))
            if sheet_count < 128:
                counts["too_little_sheet"] += 1
                continue
            ink_count = int(np.count_nonzero(ink))
            if not MIN_INK_FRACTION <= ink_count / sheet_count <= MAX_INK_FRACTION:
                counts["ink_outside_density_range"] += 1
                continue
            ranges = reader.chunk_ranges(low[::-1], high[::-1])
            if any(reader.missing(key) for key in product(*ranges)):
                counts["missing_cache"] += 1
                continue
            try:
                ct = read_ct(low, high)
            except FileNotFoundError:
                counts["missing_cache"] += 1
                continue
            name = f"{folder.parents[1].name}_{folder.name}_{'_'.join(map(str, origin))}.npz"
            np.savez_compressed(destination / name, ct_uint8=ct, ink_target=ink,
                                sheet_target=sheet, loss_weight=weight, voxel_um=np.float32(spacing))
            counts[split] += 1
            yield dict(file=f"{generation}/{name}", scan=scan, source=source, split=split,
                       block_xyz=block, low_xyz=low.tolist(), high_xyz=high.tolist(),
                       voxel_um=round(spacing, 6), factor=factor, teacher=provenance[0]["path"],
                       ink_voxels=ink_count, sheet_voxels=sheet_count)
    print(f"{source}: {dict(counts)}, cutoff={contrast['cutoff']:.3f}", flush=True)


def write_contact_sheet(path, destination, rows):
    """Show three orthogonal views of each selected 3D pseudo-label cube."""
    samples = []
    shown = set()
    for root in ("pherc0306b_w074_full", "pherc0306b_w074", "pherc0306b_25mm", "recto_5mm_verify",
                 "recto_clean_15mm", "square_5mm_test", "post_stitch_verify"):
        pool = [row for row in rows if Path(row["source"]).parts[1] == root
                and (row["scan"], tuple(row["low_xyz"])) not in shown]
        if not pool:
            continue
        sample = max(pool, key=lambda row: row["ink_voxels"])
        shown.add((sample["scan"], tuple(sample["low_xyz"])))
        samples.append(sample)
    panel = 192
    image = Image.new("RGB", (3 * (panel + 12) + 12, 59 + len(samples) * (panel + 41)), "#16191e")
    draw = ImageDraw.Draw(image)
    draw.text((12, 12), "3D ink targets | orthogonal maximum-intensity projections", fill="white")
    for axis, plane in enumerate(("XY", "XZ", "YZ")):
        draw.text((12 + axis * (panel + 12), 35), plane, fill="white")
    for i, row in enumerate(samples):
        with np.load(destination / Path(row["file"]).name, allow_pickle=False) as data:
            ink, sheet = data["ink_target"], data["sheet_target"]
        top = 57 + i * (panel + 41)
        draw.text((12, top), f"{row['scan']}  {row['source'].removeprefix('outputs/')}  "
                  f"{row['ink_voxels'] / row['sheet_voxels']:.1%} ink", fill="white")
        for axis in range(3):
            gray = np.maximum(ink.max(axis=axis) * 255, sheet.max(axis=axis) * 36)
            tile = Image.fromarray(gray).resize((panel, panel), Image.Resampling.NEAREST)
            image.paste(tile, (12 + axis * (panel + 12), top + 19))
    image.save(path)


def load_manifest(dataset, *, legacy=False):
    strides = LEGACY_STRIDES if legacy else STRIDES
    version = LEGACY_MANIFEST_VERSION if legacy else MANIFEST_VERSION
    payload = (dataset / "manifest.json").read_bytes()
    manifest = json.loads(payload)
    if (manifest["version"], manifest["cube_size"], manifest["block_cubes"]) != (
        version, CUBE, BLOCK_CUBES,
    ):
        raise ValueError("Unsupported distilled dataset manifest")
    if manifest.get("strides") != strides:
        raise ValueError("Unexpected distilled dataset strides")
    if not legacy and manifest.get("studio_provenance") != STUDIO_PROVENANCE:
        raise ValueError("Missing or mismatched Studio provenance audit")
    files = set()
    for row in manifest["cubes"]:
        scan = row["scan"]
        source = Path(row["source"])
        parent = source.parts[:2]
        file = Path(row["file"])
        if (scan not in TRAINING_ROOTS or len(source.parts) != 4
                or parent[0] != "outputs" or parent[1] not in TRAINING_ROOTS[scan]
                or source.parts[2] not in ("stitched", "surfaces") or ".." in source.parts
                or row["source"] not in manifest["sources"] or file in files
                or len(file.parts) != 2 or not file.parts[0].startswith("cubes-")
                or file.suffix != ".npz" or (dataset / file).resolve() != dataset / file):
            raise ValueError(f"Unexpected dataset source or file: {row}")
        pair = {teacher.as_posix(): report.as_posix() for teacher, report in teacher_inputs(source, legacy=legacy)}
        provenance = manifest["sources"][row["source"]]
        if (row["teacher"] not in pair or provenance[0]["path"] != row["teacher"]
                or provenance[1]["path"] != pair[row["teacher"]]):
            raise ValueError(f"Unexpected teacher provenance: {row}")
        if not (dataset / file).is_file():
            raise FileNotFoundError(dataset / file)
        if scan == "PHerc0306B" and not legacy and row.get("trace_teacher") is not None:
            trace, report = teacher_inputs(source, legacy=True)[0]
            if (row["trace_teacher"] != trace.as_posix()
                    or [item["path"] for item in provenance[2:4]]
                    != [trace.as_posix(), report.as_posix()]):
                raise ValueError(f"Unexpected TRACE provenance: {row}")
        files.add(file)
        pitch = native_pitch_um(scan)
        factor = ct_factor(pitch)
        size = CUBE * factor
        low, high = row["low_xyz"], row["high_xyz"]
        stride = strides[scan] * factor
        if (row["factor"] != factor or len(low) != 3 or len(high) != 3
                or any(type(v) is not int or v < 0 or v % stride for v in low)
                or high != [v + size for v in low] or row["voxel_um"] != round(pitch * factor, 6)):
            raise ValueError(f"Unexpected dataset grid: {row}")
        block, split = cube_partition(tuple(v // factor for v in low))
        if list(block) != row["block_xyz"] or split is None or split != row["split"]:
            raise ValueError(f"Unexpected dataset split: {row}")
        ink, sheet = row["ink_voxels"], row["sheet_voxels"]
        if not (128 <= sheet <= CUBE**3 and MIN_INK_FRACTION <= ink / sheet <= MAX_INK_FRACTION):
            raise ValueError(f"Unexpected ink density: {row}")
    return manifest["cubes"], sha256(payload).hexdigest()


def main():
    ensure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATASET)
    parser.add_argument("--retain-from", type=Path, default=PREVIOUS_DATASET)
    args = parser.parse_args()
    args.retain_from = args.retain_from.resolve()
    if args.output.resolve() == args.retain_from:
        parser.error("The v3 output must differ from the retained v2 source")
    verify_studio_checkpoint()
    args.output.mkdir(parents=True, exist_ok=True)
    generation = f"cubes-{uuid4().hex}"
    rows, sources, contrast = [], {}, {}
    with TemporaryDirectory(dir=args.output, prefix=".building-") as temporary:
        destination = Path(temporary) / generation
        destination.mkdir()
        retained, digest = load_manifest(args.retain_from, legacy=True)
        previous = json.loads((args.retain_from / "manifest.json").read_text())
        for row in retained:
            if row["scan"] != "PHerc1667":
                continue
            name = Path(row["file"]).name
            source = row["source"]
            copyfile(args.retain_from / row["file"], destination / name)
            rows.append(dict(row, file=f"{generation}/{name}"))
            sources[source] = previous["sources"][source]
            contrast[source] = previous["contrast"][source]

        scan = "PHerc0306B"
        reader = open_native_ct({"scan": scan, "offline": True})
        try:
            for name in TRAINING_ROOTS[scan]:
                root = ROOT / "outputs" / name
                config_path = root / "run_config.json"
                local_path(config_path)
                cfg = configuration(root)
                if (cfg["scan"] != scan or cfg.get("source_level", 0) != 0
                        or cfg["profile"]["source"] != resolve_profile(scan)["source"]):
                    raise ValueError(f"Unexpected CT identity for {root}")
                for folder, geometry in candidate_assemblies(root):
                    surface = load_surface(folder, geometry)
                    if surface is None:
                        continue
                    source = local_path(folder)
                    provenance, contrast[source] = surface[-2:]
                    sources[source] = provenance + [describe(config_path)]
                    trace = teacher_inputs(folder, legacy=True)[0][0]
                    trace_source = local_path(trace) if trace.is_file() else None
                    rows.extend(dict(row, trace_teacher=trace_source) for row in distill_surface(
                        reader, reader.read, folder, surface, scan, 1, destination, generation
                    ))
                    del surface
            if reader.downloaded:
                raise RuntimeError("Offline CT reader downloaded chunks")
        finally:
            reader.close()
        counts = Counter((row["scan"], row["split"]) for row in rows)
        if any(not counts[scan, split] for scan in TRAINING_ROOTS for split in ("train", "val")):
            raise RuntimeError(f"Both scrolls need cached train and validation cubes: {counts}")
        for scan in TRAINING_ROOTS:
            unique = {tuple(row["low_xyz"]) for row in rows if row["scan"] == scan}
            if len(unique) < 1000:
                raise RuntimeError(f"Need at least 1,000 distinct {scan} cube origins: {len(unique)}")
        contact = Path(temporary) / "gt_stroke_check.png"
        write_contact_sheet(contact, destination, rows)
        destination.rename(args.output / generation)
        contact.replace(args.output / contact.name)
        atomic_json(args.output / "manifest.json", dict(
            version=MANIFEST_VERSION, cube_size=CUBE, block_cubes=BLOCK_CUBES,
            sources=sources, contrast=contrast, strides=STRIDES, cubes=rows,
            studio_provenance=STUDIO_PROVENANCE, retained_manifest_sha256=digest,
        ))
    print(f"Wrote {len(rows)} cubes to {args.output}: {dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
