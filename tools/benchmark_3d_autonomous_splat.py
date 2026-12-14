"""Score v13 on the immutable w044 and PHerc0814 cohorts."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, ensure_environment

if __name__ == "__main__":
    ensure_environment()

import numpy as np
import torch

from tools.eval_3d_unfolded import reviewed_metrics, w044_comparison
from tools.infer_3d_autonomous_splat import ROOT, SPLAT_WEIGHT, SurfaceDetector, V10, fuse_fixed, predict_v13_splat
from tools.infer_3d_ink import V8_OVERLAP
from tools.prepare_3d_ink_v5 import CUBE, WINDOW
from tools.train_3d_ink import normal_slab_logits
from tools.train_dinovol_3d_ink import normal_width, score_w044_volumes, width_summary
from tools.train_v10_ablation import DATASET, MANIFEST_SHA, OFFSETS, cohorts, unique_surface_points

OUTPUT = ROOT / "outputs/ink3d_v13_autonomous_splat"
ARMS = ("pure_splat", "v10_fusion")


def predict_arms(crop, row, surface, v10):
    ct = crop["ct"]
    pure, covered, stats = predict_v13_splat(ct, row["voxel_um"], surface)
    return (pure, fuse_fixed(pure, covered, v10.cube(ct), SPLAT_WEIGHT)), stats


def trace_summary(stats):
    return {key: dict(median=float(np.median(values)), min=float(np.min(values)), max=float(np.max(values)))
            for key, values in ((key, [row[key] for row in stats]) for key in stats[0])}


def w044(rows, surface, v10, output):
    margin = (WINDOW - CUBE - V8_OVERLAP) // 2
    region = (slice(margin, WINDOW - margin),) * 3
    stats = []
    volumes = {name: [] for name in ARMS}
    for index, row in enumerate(rows, 1):
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            predictions, trace = predict_arms(crop, row, surface, v10)
        for name, volume in zip(ARMS, predictions):
            volumes[name].append(volume[region].copy())
        stats.append(trace)
        print(f"w044 {index}/{len(rows)} {trace}", flush=True)
    results = {}
    for name, values in volumes.items():
        metrics, images = score_w044_volumes(DATASET, rows, values, measure_width=True)
        tag = "" if name == "pure_splat" else "_fusion"
        w044_comparison(output / f"w044_gt_vs_v13_pred{tag}_contrast.png", images,
                        version=13, stretch=True, prediction_title=f"v13 {'splat' if not tag else 'splat + verified v10'}")
        results[name] = metrics
    return dict(arms=results, tracing=trace_summary(stats))


@torch.inference_mode()
def pherc0814(rows, surface, v10):
    stats, voxel_labels, surface_labels = [], [], []
    samples = {arm: defaultdict(list) for arm in ARMS}
    for index, (row, keep) in enumerate(zip(rows, unique_surface_points(rows)), 1):
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            predictions, trace = predict_arms(crop, row, surface, v10)
            voxel_labels.append(crop["ink_target"])
            indices = crop["supervised_indices"]
            points = torch.from_numpy(crop["points"][keep]).cuda()
            normals = torch.from_numpy(crop["normals"][keep]).cuda()
            labels = crop["labels"][keep]
            surface_labels.append(labels)
        for arm, volume in zip(ARMS, predictions):
            values = samples[arm]
            values["reviewed"].append(volume.ravel()[indices])
            if len(labels):
                logits = torch.from_numpy(volume).cuda()[None, None].logit(eps=1e-7)
                values["surface"].append(normal_slab_logits(logits, points, normals, (-1, 0, 1)).sigmoid().cpu().numpy())
                if labels.any():
                    spill = normal_slab_logits(logits, points[labels], normals[labels], OFFSETS)
                    values["spill"].append(spill.sigmoid().cpu().numpy())
                    width, censored = normal_width(logits, points[labels], normals[labels])
                    values["width"].append(width)
                    values["censored"].append(censored)
        stats.append(trace)
        print(f"PHerc0814 {index}/{len(rows)} {trace}", flush=True)
    results = {}
    for arm, values in samples.items():
        combined = {key: np.concatenate(parts) for key, parts in values.items()}
        spill = combined["spill"]
        results[arm] = dict(
            reviewed_voxels=reviewed_metrics(np.concatenate(voxel_labels), combined["reviewed"]),
            surface_slab=reviewed_metrics(np.concatenate(surface_labels), combined["surface"]),
            spill_all=dict(offsets_voxels=OFFSETS, mean_peak_probability=float(spill.mean()),
                           positive_fraction_at_05=float((spill >= 0.5).mean())),
            normal_width_at_05=width_summary(combined["width"], combined["censored"]),
        )
    return dict(crops=len(rows), arms=results, tracing=trace_summary(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("w044", "PHerc0814", "both"), default="both")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    _, development, test = cohorts()
    torch.set_num_threads(4)
    configurations = (
        ("w044", test, "loso0139", True, w044,
         "Pure splat excluded PHerc0139. Fusion decoder excluded w044. DINOVOL backbone had self-supervised exposure."),
        ("PHerc0814", development, "studio", False, pherc0814,
         "In-sample configuration check. Studio and prize v10 training included PHerc0814."),
    )
    for name, rows, detector, verified, evaluate, exposure in configurations:
        if args.cohort not in (name, "both"):
            continue
        surface = SurfaceDetector(detector)
        v10 = V10(verified=verified)
        result = evaluate(rows, surface, v10, args.output) if verified else evaluate(rows, surface, v10)
        result.update(manifest_sha256=MANIFEST_SHA, surface=detector, surface_sha256=surface.sha256,
                      v10_sha256=v10.sha256, v10_logit_shift=v10.shift, v10_views=v10.views,
                      w_splat=SPLAT_WEIGHT, provenance=exposure)
        atomic_json(args.output / f"{name}_metrics.json", result)
        del surface, v10
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
