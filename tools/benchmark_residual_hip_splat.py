"""Select v15 alpha on non-holdout crops and score the frozen holdouts."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, ensure_environment

if __name__ == "__main__":
    ensure_environment()

import numpy as np
import torch

from pipeline.cube_geometry import load_charts, load_confidence
from tools.eval_3d_unfolded import reviewed_metrics, w044_comparison
from tools.infer_3d_autonomous_splat import (
    ALPHAS, ROOT, SurfaceDetector, V10, fuse, predict_gated_splat, trace_hip_crops,
)
from tools.infer_3d_ink import V8_OVERLAP
from tools.prepare_3d_ink_v5 import CUBE, WINDOW
from tools.train_3d_ink import normal_slab_logits
from tools.train_dinovol_3d_ink import score_w044_volumes
from tools.train_v10_ablation import DATASET, MANIFEST_SHA, cohorts, unique_surface_points

OUTPUT = ROOT / "outputs/ink3d_v15_residual_hip_splat"


def validation_rows(train):
    """Draw 12 reproducible crops per scroll, excluding both benchmarks."""
    rng = np.random.default_rng(15044)
    result = []
    for scan in ("PHercParis4", "PHerc1667"):
        pool = sorted((row for row in train if row["scan"] == scan), key=lambda row: row["file"])
        result.extend(pool[i] for i in sorted(rng.choice(len(pool), 12, replace=False)))
    return result


def trace_rows(rows, directory):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["voxel_um"]].append((i, DATASET / row["file"]))
    paths = {}
    for pitch, group in groups.items():
        destination = directory / str(pitch)
        trace_hip_crops([source for _, source in group], destination, pitch)
        paths.update((i, destination / f"{j:03d}.npz") for j, (i, _) in enumerate(group))
    return paths


def predictions(crop, row, source, detector, v10):
    ct = crop["ct"]
    pure, support, ridge, _ = predict_gated_splat(
        ct, row["voxel_um"], detector, charts=load_charts(source), confidence=load_confidence(source),
    )
    return pure, support, ridge, v10.cube(ct)


def score_reviewed(rows, paths, detector, v10, alphas, name):
    scans = defaultdict(list)
    for i, row in enumerate(rows):
        scans[row["scan"]].append(i)
    masks = {}
    for indices in scans.values():
        masks.update(zip(indices, unique_surface_points([rows[i] for i in indices]), strict=True))
    labels, voxels = [], []
    slab_scores, voxel_scores = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        mask = masks[i]
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            pure, _, ridge, baseline = predictions(crop, row, paths[i], detector, v10)
            indices = crop["supervised_indices"]
            voxels.append(crop["ink_target"])
            points = torch.from_numpy(crop["points"][mask]).cuda()
            normals = torch.from_numpy(crop["normals"][mask]).cuda()
            labels.append(crop["labels"][mask])
        for alpha in (0.0, *alphas):
            volume = fuse(pure, ridge, baseline, alpha) if alpha else baseline
            voxel_scores[alpha].append(volume.ravel()[indices])
            if len(points):
                logits = torch.from_numpy(volume).cuda()[None, None].logit(eps=1e-7)
                slab_scores[alpha].append(normal_slab_logits(logits, points, normals, (-1, 0, 1))
                                          .sigmoid().cpu().numpy())
        print(f"{name} scoring {i + 1}/{len(rows)}", flush=True)
    labels, voxels = np.concatenate(labels), np.concatenate(voxels)
    return {
        alpha: dict(surface_slab=reviewed_metrics(labels, np.concatenate(slab_scores[alpha])),
                    reviewed_voxels=reviewed_metrics(voxels, np.concatenate(voxel_scores[alpha])))
        for alpha in (0.0, *alphas)
    }


def select_alpha(results):
    def improvement(alpha):
        return sum(results[alpha][footprint][metric] - results[0.0][footprint][metric]
                   for footprint in ("surface_slab", "reviewed_voxels") for metric in ("auroc", "ap"))

    return max(ALPHAS, key=improvement)


def score_w044(rows, paths, detector, v10, alpha, output):
    margin = (WINDOW - CUBE - V8_OVERLAP) // 2
    region = (slice(margin, WINDOW - margin),) * 3
    baseline_volumes, pure_volumes, fused_volumes, supports = [], [], [], []
    for i, row in enumerate(rows):
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            pure, support, ridge, baseline = predictions(crop, row, paths[i], detector, v10)
        for batch, volume in ((baseline_volumes, baseline), (pure_volumes, pure),
                              (fused_volumes, fuse(pure, ridge, baseline, alpha)), (supports, support)):
            batch.append(volume[region].copy())
        print(f"w044 scoring {i + 1}/{len(rows)}", flush=True)
    baseline, _ = score_w044_volumes(DATASET, rows, baseline_volumes, measure_width=True)
    pure, pure_images = score_w044_volumes(DATASET, rows, pure_volumes, measure_width=True,
                                         support_volumes=supports)
    fusion, fusion_images = score_w044_volumes(DATASET, rows, fused_volumes, measure_width=True)
    for suffix, images, title in (("", pure_images, "v15 residual HIP splat"),
                                  ("_fusion", fusion_images, "v15 gated splat + verified v10")):
        w044_comparison(output / f"w044_gt_vs_v15_pred{suffix}_contrast.png", images,
                        version=15, stretch=True, prediction_title=title)
    return dict(v10=baseline, pure_splat=pure, v10_fusion=fusion)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train, development, test = cohorts()
    validation = validation_rows(train)
    torch.set_num_threads(4)
    with TemporaryDirectory(prefix="autotoast-v15-") as temp:
        directory = Path(temp)
        validation_paths = trace_rows(validation, directory / "validation")
        detector, v10 = SurfaceDetector("loso0139"), V10(verified=True)
        provenance = dict(version=15, surface=detector.name, surface_sha256=detector.sha256,
                          manifest_sha256=MANIFEST_SHA, v10_sha256=v10.sha256,
                          v10_logit_shift=v10.shift, v10_views=v10.views)
        results = score_reviewed(validation, validation_paths, detector, v10, ALPHAS, "validation")
        alpha = select_alpha(results)
        atomic_json(args.output / "alpha_sweep.json", dict(
            provenance, alpha=alpha, crops=[row["file"] for row in validation], arms=results,
        ))
        print(f"Selected alpha={alpha:.2f} on PHercParis4 and PHerc1667", flush=True)

        w044_paths = trace_rows(test, directory / "w044")
        arms = score_w044(test, w044_paths, detector, v10, alpha, args.output)
        fused, baseline = (arms[arm]["surface_slab"] for arm in ("v10_fusion", "v10"))
        targets = dict(
            coverage=arms["pure_splat"]["surface_splat_coverage"]["fraction"] >= 0.70,
            auroc=fused["auroc"] > max(0.5874, baseline["auroc"]),
            ap=fused["ap"] > max(0.5488, baseline["ap"]),
        )
        atomic_json(args.output / "w044_metrics.json", dict(provenance, alpha=alpha, arms=arms, targets=targets))

        paths = trace_rows(development, directory / "PHerc0814")
        results = score_reviewed(development, paths, detector, v10, (alpha,), "PHerc0814")
        targets = {
            footprint: {metric: results[alpha][footprint][metric] > results[0.0][footprint][metric]
                        for metric in ("auroc", "ap")}
            for footprint in ("surface_slab", "reviewed_voxels")
        }
        atomic_json(args.output / "PHerc0814_metrics.json", dict(
            provenance, alpha=alpha, crops=len(development), targets=targets,
            arms=dict(v10=results[0.0], v10_fusion=results[alpha]),
        ))


if __name__ == "__main__":
    main()
