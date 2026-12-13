"""Mine verified blank centers from independently reviewed adjacent charts."""
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.spatial import cKDTree

from pipeline.common import atomic_json
from tools.experiment_3d_ink import OUT as NATIVE_REVIEW
from tools.prepare_3d_ink_v7 import DATASET, WINDOW, sheet_targets
from tools.train_v10_ablation import OUTPUT, cohorts


def registered_charts(rows):
    """Index only annotated pixels from the exact acquisition and resolution."""
    charts = {}
    for segment in sorted({row["segment"] for row in rows}):
        factor = next(row["factor"] for row in rows if row["segment"] == segment)
        folder = DATASET / "surfaces" if factor == 4 else NATIVE_REVIEW / "annotations"
        path = folder / f"{segment}.npz"
        with np.load(path, allow_pickle=False) as src:
            points, normals, labels = (src[k] for k in ("points", "normals", "labels"))
        if not np.isin(labels, (0, 1)).all():
            raise ValueError(f"Expected registered human binary labels in {path}")
        # Bins allow local retrieval without a whole-chart nearest-neighbor index.
        bins = (points // 64).astype(np.int32)
        order = np.lexsort(bins.T)
        sorted_bins = bins[order]
        edges = np.r_[0, 1 + np.flatnonzero((sorted_bins[1:] != sorted_bins[:-1]).any(axis=1)), len(bins)]
        cells = {tuple(sorted_bins[start]): order[start:end]
                 for start, end in zip(edges[:-1], edges[1:])}
        charts[segment] = (points, normals, labels, cells)
    return charts


def crop_annotations(chart, low):
    points, normals, labels, cells = chart
    limits = zip(low // 64, (low + WINDOW) // 64)
    indices = [cells[cell] for cell in product(*(range(a, b + 1) for a, b in limits)) if cell in cells]
    if not indices:
        return None
    indices = np.concatenate(indices)
    local = points[indices] - low.astype(np.float32)
    keep = ((local >= -.5) & (local < WINDOW - .5)).all(axis=1)
    if not keep.any():
        return None
    return local[keep], normals[indices[keep]], labels[indices[keep]]


def reviewed_targets(crop):
    if "supervised_indices" in crop:
        return crop["supervised_indices"], crop["ink_target"]
    # w044 is stored in the older v5 dense schema. Apply the same v9 band.
    targets = sheet_targets(crop["points"], crop["normals"], crop["labels"].astype(np.uint8))
    return targets["supervised_indices"], targets["ink_target"]


def mine(rows, *, supplemental_charts=()):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"], row["factor"]].append(row)
    result, evidence = {}, Counter()
    for (source, factor), group in groups.items():
        peers = [r for r in supplemental_charts if (r["source"], r["factor"]) == (source, factor)]
        charts = registered_charts(group + peers)
        for row in group:
            low = np.array(row["low_xyz"]) // row["factor"]
            segment = row["segment"]
            footprint = {key: local for key, chart in charts.items()
                         if (local := crop_annotations(chart, low)) is not None}
            additions = []
            if segment in footprint and len(footprint) > 1:
                primary, primary_normals, _ = footprint[segment]
                tree = cKDTree(primary)
                for other, (xyz, normals, labels) in footprint.items():
                    if other == segment or not (~labels.astype(bool)).any():
                        continue
                    blank = labels == 0
                    xyz, normals = xyz[blank], normals[blank]
                    distance, nearest = tree.query(xyz)
                    delta = xyz - primary[nearest]
                    reference = primary_normals[nearest]
                    along = abs(np.einsum("ij,ij->i", delta, reference))
                    lateral = np.linalg.norm(delta - (delta * reference).sum(1)[:, None] * reference, axis=1)
                    aligned = abs(np.einsum("ij,ij->i", normals, reference))
                    adjacent = (along >= 4) & (distance <= 12) & (lateral <= 1.5) & (aligned >= .9)
                    if adjacent.any():
                        additions.append((other, xyz[adjacent]))
            indices = np.empty(0, np.int32)
            if additions:
                with np.load(DATASET / row["file"], allow_pickle=False) as crop:
                    occupied, _ = reviewed_targets(crop)
                conflicting = np.concatenate([xyz[labels == 1] for xyz, _, labels in footprint.values()])
                ink = cKDTree(conflicting)
                accepted = []
                for other, xyz in additions:
                    rounded = np.floor(xyz + .5).astype(np.int64)
                    # Veto any reviewed ink within a v9 normal-band rasterization radius.
                    allowed = ink.query(rounded, distance_upper_bound=2.75)[0] == np.inf
                    ids = np.ravel_multi_index(rounded[allowed, ::-1].T, (WINDOW,) * 3)
                    ids = np.setdiff1d(ids, occupied)
                    if len(ids):
                        evidence[f"{row['scan']} / {segment} <- {other}"] += len(ids)
                        accepted.append(ids)
                if accepted:
                    indices = np.unique(np.concatenate(accepted)).astype(np.int32)
            result[row["file"]] = indices
        print(f"{group[0]['scan']} factor={group[0]['factor']}: processed {len(group)} crops", flush=True)
        del charts
    return result, evidence


def main():
    rows, _, _ = cohorts()
    negatives, evidence = mine(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "verified_negatives.npz"
    partial = path.with_suffix(".partial")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, **negatives)
    partial.replace(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    by_scroll = {}
    for scan in sorted({row["scan"] for row in rows}):
        count = [len(negatives[row["file"]]) for row in rows if row["scan"] == scan]
        by_scroll[scan] = dict(crops=len(count), changed_crops=sum(n > 0 for n in count), added_voxels=sum(count))
    report = dict(archive_sha256=digest, by_scroll=by_scroll, chart_pair_evidence=dict(evidence))
    atomic_json(OUTPUT / "mining.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
