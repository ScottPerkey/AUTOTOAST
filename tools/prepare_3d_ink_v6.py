"""Add inter-wrap supervision to the complete audited v5 reviewed crop set."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, ensure_environment

if __name__ == "__main__":
    ensure_environment()

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from pipeline.profiles import ROOT
from tools.distill_3d_ink import audit_trace_w044
from tools.prepare_3d_ink_v5 import (
    DATASET as REVIEWED_DATASET, WINDOW, validate_rows,
)

DATASET = ROOT / "datasets/ink3d_reviewed_v6"
GAP_MIN, GAP_MAX, GAP_WEIGHT = 2.5, 4.5, 0.5
TANGENT_MAX = 1.5
HOLDOUT_ALIASES = ("w044", "pherc0139-w028")


def inter_wrap_mask(points, normals, shape):
    """Test the local normal distance to the nearest sampled surface point."""
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths < 1e-6):
        raise ValueError("Inter-wrap supervision requires finite, nonzero normals")
    centers = np.zeros(shape, dtype=bool)
    rounded = np.floor(points + 0.5).astype(np.int64)
    centers[tuple(rounded[:, ::-1].T)] = True
    # Include every voxel that can meet both the normal and tangent bounds.
    radius = int(np.ceil(np.hypot(GAP_MAX, TANGENT_MAX) + 0.5))
    zyx = np.nonzero(maximum_filter(centers, size=2 * radius + 1))
    xyz = np.stack(zyx[::-1], axis=1)
    distances, indices = cKDTree(points).query(xyz, distance_upper_bound=np.hypot(GAP_MAX, TANGENT_MAX) + 1e-6)
    close = np.isfinite(distances)
    xyz, indices = xyz[close], indices[close]
    vector = xyz - points[indices]
    distance = np.abs(np.einsum("ij,ij->i", vector, normals[indices]) / lengths[indices])
    tangent_squared = np.square(distances[close]) - np.square(distance)
    gap = (distance >= GAP_MIN) & (distance <= GAP_MAX) & (tangent_squared <= TANGENT_MAX**2)
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(xyz[gap, ::-1].T)] = True
    return mask


def convert_crop(source, output, row):
    with np.load(source / row["file"], allow_pickle=False) as crop:
        arrays = dict(crop)
    weight = arrays["loss_weight"].astype(np.float16)
    gap = inter_wrap_mask(arrays["points"], arrays["normals"], weight.shape)
    gap &= weight == 0
    arrays["ink_target"][gap] = 0
    weight[gap] = GAP_WEIGHT
    arrays["loss_weight"] = weight
    path = output / row["file"]
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    return dict(row, gap_supervised=int(gap.sum()))


def validate_v6(manifest):
    if manifest["version"] != 6 or manifest["window_size"] != WINDOW:
        raise ValueError("Expected the v6 reviewed training manifest")
    validate_rows(dict(manifest, version=5))
    for row in manifest["rows"]:
        if row["kind"] != "reviewed" or "teacher" in row:
            raise ValueError(f"Strict w044 training requires reviewed supervision: {row['file']}")
        if row["split"] == "train":
            if row["gap_supervised"] <= 0:
                raise ValueError(f"Missing inter-wrap negatives: {row['file']}")
            if row["scan"] == "PHerc0139" and row["segment"] in HOLDOUT_ALIASES:
                raise ValueError(f"Training includes a w044 alias: {row['file']}")


def build(source, output, workers):
    original = (source / "manifest.json").read_bytes()
    manifest = json.loads(original)
    validate_rows(manifest)
    if any(row["kind"] != "reviewed" for row in manifest["rows"]):
        raise ValueError("Expected only reviewed crops in the source manifest")
    manifest.update(version=6, reviewed_manifest_sha256=sha256(original).hexdigest(),
                    gap_supervision=dict(min_offset=GAP_MIN, max_offset=GAP_MAX,
                                         tangent_radius=TANGENT_MAX, weight=GAP_WEIGHT))
    manifest["audit"].update(trace_w044=audit_trace_w044(), w044_aliases=list(HOLDOUT_ALIASES))
    print(json.dumps(manifest["audit"]["trace_w044"]), flush=True)
    training = [row for row in manifest["rows"] if row["split"] == "train"]
    holdout = [row for row in manifest["rows"] if row["split"] == "test"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        updated = []
        for row in pool.map(lambda row: convert_crop(source, output, row), training):
            updated.append(row)
            if len(updated) % 50 == 0:
                print(f"Prepared {len(updated)}/{len(training)} reviewed training cubes", flush=True)
    for row in holdout:
        # Preserve the exact frozen evaluation inputs without duplicating their CT.
        original_crop = source / row["file"]
        copied_crop = output / row["file"]
        if not copied_crop.exists():
            copied_crop.hardlink_to(original_crop)
        elif not copied_crop.samefile(original_crop):
            raise ValueError(f"Existing holdout differs from the source crop: {copied_crop}")
    manifest["rows"] = updated + holdout
    validate_v6(manifest)
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps(dict(train=Counter(row["scan"] for row in updated), holdout=len(holdout),
                          gap_supervised=sum(row["gap_supervised"] for row in updated))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed", type=Path, default=REVIEWED_DATASET)
    parser.add_argument("--output", type=Path, default=DATASET)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.output / "manifest.json").exists():
            validate_v6(json.loads((args.output / "manifest.json").read_text()))
        else:
            build(args.reviewed.resolve(), args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()
