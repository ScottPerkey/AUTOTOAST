"""Distill existing certified local ink renders into masked ZYX CT cubes."""

import argparse
from collections import Counter
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import tifffile

from pipeline.common import atomic_json, configuration
from pipeline.ct import open_native_ct
from pipeline.profiles import ROOT, native_pitch_um, resolve_profile

CUBE = 96
TRAINING_ROOTS = {
    "PHerc0306B": ("pherc0306b_w074_full", "pherc0306b_25mm",
                   "pherc0306b_w074", "pherc0306b_product_smoke"),
    "PHerc1667": ("recto_15mm_verify", "recto_5mm_verify", "recto_clean_15mm"),
}
DATASET = ROOT / "datasets/ink3d_distilled"
BLOCK_CUBES = 4
MANIFEST_VERSION = 2
# Audit the upstream training data as well as the scan supplying the pixels.
# A-hn (including TRACE × A-hn products) used PHerc1447 labels in Z 11000–14500.
# Studio soft-loss used Expanded9, whose full upstream lineage is unaudited here.
# TRACE v3B uses the organizer-permitted ink_9um initialization and its
# documented fine-tuning scrolls are outside the Grand Prize set.
# https://github.com/Jashann/vesuvius-scrolling/blob/main/docs/TRACE.md
# https://huggingface.co/scrollprize/PHerc.1667-iteration-5
TEACHERS = {
    "pherc0306b_w074_full": ("trace_probability_sharpened.tif", "04_depth_sharpen_report.json"),
    "pherc0306b_25mm": ("ink_probability_s1_plus.tif", "04_ink_comparison_report.json"),
    "pherc0306b_w074": ("trace_probability_plus.tif", "04_ink_product_report.json"),
    "recto_15mm_verify": ("tta_probability.tif", "04_report.json"),
    "recto_5mm_verify": ("forward_probability.tif", "04_report.json"),
    "recto_clean_15mm": ("tta_probability.tif", "04_report.json"),
}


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


def spatial_block(tile):
    return tuple(int(i) // BLOCK_CUBES for i in tile)


def spatial_split(block):
    # Assign the entire spatial block, independent of surface, teacher or run.
    x, y, z = block
    return "val" if (3 * x + 7 * y + 11 * z) % 5 == 0 else "train"


def local_path(path):
    resolved = path.resolve()
    if resolved != path:
        raise ValueError(f"Unexpected symlink in training inputs: {path}")
    return path.relative_to(ROOT).as_posix()


def candidate_assemblies(root):
    report = root / "05_report.json"
    run = read_report(report) if report.is_file() else {}
    accepted = {item["id"]: item for item in run["assemblies"]} if run.get("ct_only") else {}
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
        else:
            print(f"Skip {local_path(folder)}: no certified sheet", flush=True)


def read_report(path):
    local_path(path)
    return json.loads(path.read_text())


def describe(path):
    name = local_path(path)
    with path.open("rb") as stream:
        return {"path": name, "sha256": file_digest(stream, "sha256").hexdigest()}


def load_surface(folder, geometry):
    root = folder.parents[1]
    name, report_name = TEACHERS[root.name]
    teacher = folder / name
    report = (root if root.name == "recto_5mm_verify" else folder) / report_name
    xyz, normals, valid = (folder / f"{name}.npy" for name in ("xyz", "normals", "valid"))
    files = [teacher, report, xyz, normals, valid, *geometry]
    if not all(path.is_file() for path in files):
        print(f"Skip {local_path(folder)}: missing paired geometry or teacher map", flush=True)
        return None
    mask_path = folder / "inference_valid.npy"
    if mask_path.is_file():
        files.append(mask_path)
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
    points = points[mask].astype(np.float32)
    vectors = vectors[mask].astype(np.float32)
    probability = probability[mask].astype(np.float32)
    lengths = np.linalg.norm(vectors, axis=1)
    if (not len(points) or not np.isfinite(points).all()
            or not np.isfinite(lengths).all() or np.any(lengths < 1e-6)
            or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))):
        raise ValueError(f"Invalid teacher probabilities or surface samples: {folder}")
    return points, vectors / lengths[:, None], probability, provenance


def project(points, normals, probability):
    """Rasterize normal segments in target-grid XYZ into ZYX target arrays."""
    shape = (CUBE,) * 3
    ink = np.zeros(shape, np.float32)
    sheet = np.zeros(shape, np.uint8)
    weight = np.zeros(shape, np.uint8)
    # Half-voxel sampling limits holes from rounding diagonal normal segments.
    for depth in np.arange(-3, 3.5, 0.5, dtype=np.float32):
        xyz = np.floor(points + depth * normals + 0.5).astype(np.int32)
        valid = ((xyz >= 0) & (xyz < CUBE)).all(axis=1)
        zyx = tuple(xyz[valid, ::-1].T)
        weight[zyx] = 1
        if abs(depth) <= 1:
            sheet[zyx] = 1
            np.maximum.at(ink, zyx, probability[valid])
    return ink.astype(np.float16), sheet, weight


def cube_groups(points):
    tiles = np.floor((points + 0.5) / CUBE).astype(np.int32)
    order = np.lexsort(tiles.T)
    sorted_tiles = tiles[order]
    edges = np.r_[0, np.flatnonzero(np.any(np.diff(sorted_tiles, axis=0), axis=1)) + 1,
                  len(points)]
    return {tuple(sorted_tiles[a]): order[a:b] for a, b in zip(edges[:-1], edges[1:])}


def distill_surface(reader, folder, surface, scan, factor, destination, generation):
    points, normals, probability, provenance = surface
    # Box-averaged voxels are centered in each factor³ native input block.
    points = (points - (factor - 1) / 2) / factor
    groups = cube_groups(points)
    spacing = native_pitch_um(scan) * factor
    source = local_path(folder)
    counts = Counter()
    candidates = set(groups)
    # Include tiles touched only by normal projections near a tile boundary.
    for tile, indices in groups.items():
        origin = np.array(tile) * CUBE
        local = points[indices] - origin
        axes = [[0] + [-1] * bool(np.any(axis < 2.5))
                + [1] * bool(np.any(axis >= CUBE - 3.5)) for axis in local.T]
        candidates.update(tuple(origin // CUBE + shift) for shift in product(*axes))

    for tile in sorted(candidates):
        origin = np.array(tile) * CUBE
        low, high = origin * factor, (origin + CUBE) * factor
        if np.any(low < 0) or np.any(high > reader.shape[::-1]):
            counts["out_of_bounds"] += 1
            continue
        adjacent = [groups[key] for shift in product((-1, 0, 1), repeat=3)
                    if (key := tuple(np.array(tile) + shift)) in groups]
        indices = np.concatenate(adjacent)
        local = points[indices] - origin
        within = np.all((local >= -3.5) & (local < CUBE + 2.5), axis=1)
        indices = indices[within]
        ink, sheet, weight = project(local[within], normals[indices], probability[indices])
        if sheet.sum() < 128:
            counts["too_little_sheet"] += 1
            continue
        ranges = reader.chunk_ranges(low[::-1], high[::-1])
        if any(reader.missing(key) for key in product(*ranges)):
            counts["missing_cache"] += 1
            continue
        try:
            ct = box_average(reader.read(low, high), factor)
        except FileNotFoundError:
            counts["missing_cache"] += 1
            continue
        block = spatial_block(tile)
        split = spatial_split(block)
        name = f"{folder.parents[1].name}_{folder.name}_{'_'.join(map(str, tile))}.npz"
        np.savez_compressed(destination / name, ct_uint8=ct, ink_target=ink,
                            sheet_target=sheet, loss_weight=weight, voxel_um=np.float32(spacing))
        counts[split] += 1
        yield dict(file=f"{generation}/{name}", scan=scan, source=source, split=split,
                   block_xyz=block, low_xyz=low.tolist(), high_xyz=high.tolist(),
                   voxel_um=round(spacing, 6), factor=factor, teacher=provenance[0]["path"])
    print(f"{source}: {dict(counts)}", flush=True)
    print(f"  teacher: {next(item['path'] for item in provenance if item['path'].endswith('.tif'))}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATASET)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    generation = f"cubes-{uuid4().hex}"
    rows, sources = [], {}
    with TemporaryDirectory(dir=args.output, prefix=".building-") as temporary:
        destination = Path(temporary) / generation
        destination.mkdir()
        for scan, roots in TRAINING_ROOTS.items():
            factor = ct_factor(native_pitch_um(scan))
            reader = open_native_ct({"scan": scan, "offline": True})
            try:
                for name in roots:
                    root = ROOT / "outputs" / name
                    local_path(root)
                    if not (root / "run_config.json").is_file():
                        print(f"Skip {name}: missing run configuration", flush=True)
                        continue
                    local_path(root / "run_config.json")
                    cfg = configuration(root)
                    if (cfg["scan"] != scan or cfg.get("source_level", 0) != 0
                            or cfg["profile"]["source"] != resolve_profile(scan)["source"]):
                        raise ValueError(f"Unexpected CT identity for {root}")
                    for folder, geometry in candidate_assemblies(root):
                        if name not in TEACHERS:
                            print(f"Skip {local_path(folder)}: no eligible teacher map", flush=True)
                            continue
                        surface = load_surface(folder, geometry)
                        if surface is None:
                            continue
                        sources[local_path(folder)] = surface[-1] + [describe(root / "run_config.json")]
                        rows.extend(distill_surface(reader, folder, surface, scan, factor,
                                                    destination, generation))
                        del surface
                if reader.downloaded:
                    raise RuntimeError("Offline CT reader downloaded chunks")
            finally:
                reader.close()
        counts = Counter((row["scan"], row["split"]) for row in rows)
        if any(not counts[scan, split] for scan in TRAINING_ROOTS for split in ("train", "val")):
            raise RuntimeError(f"Both scrolls need cached train and validation cubes: {counts}")
        destination.rename(args.output / generation)
        atomic_json(args.output / "manifest.json", dict(
            version=MANIFEST_VERSION, cube_size=CUBE, block_cubes=BLOCK_CUBES,
            sources=sources, cubes=rows,
        ))
    print(f"Wrote {len(rows)} cubes to {args.output}: {dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
