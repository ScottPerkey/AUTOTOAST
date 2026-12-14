"""Run v14 and the v13 support replay on the frozen PHerc0139 w044 holdout."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, ensure_environment

if __name__ == "__main__":
    ensure_environment()

import numpy as np

from pipeline.cube_geometry import load_charts
from tools.infer_3d_autonomous_splat import (
    ROOT, SPLAT_WEIGHT, SurfaceDetector, V10, fuse_fixed, predict_splat, predict_v13_splat, trace_hip_crops,
)
from tools.infer_3d_ink import V8_OVERLAP
from tools.prepare_3d_ink_v5 import CUBE, WINDOW
from tools.train_v10_ablation import DATASET, MANIFEST_SHA, cohorts
from tools.train_dinovol_3d_ink import score_w044_volumes
from tools.eval_3d_unfolded import w044_comparison

OUTPUT = ROOT / "outputs/ink3d_v14_hip_splat"


def evaluate(rows, geometry, output, version):
    surface = SurfaceDetector("loso0139")
    v10 = V10(verified=True)
    margin = (WINDOW - CUBE - V8_OVERLAP) // 2
    region = (slice(margin, WINDOW - margin),) * 3
    pure_volumes, fusion_volumes, supports, tracing = [], [], [], []
    for i, row in enumerate(rows):
        charts = stats = None
        if geometry is not None:
            source = geometry / f"{i:03d}.npz"
            charts = load_charts(source)
            stats = json.loads(source.with_suffix(".json").read_text())
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            ct = crop["ct"]
        if charts is None:
            pure, support, raster = predict_v13_splat(ct, row["voxel_um"], surface)
        else:
            pure, support, raster = predict_splat(ct, row["voxel_um"], surface, charts=charts)
        fusion = fuse_fixed(pure, support, v10.cube(ct), SPLAT_WEIGHT)
        tracing.append(dict(raster, **(stats or {})))
        pure_volumes.append(pure[region].copy())
        fusion_volumes.append(fusion[region].copy())
        supports.append(support[region].copy())
        print(f"v{version} w044 {i + 1}/{len(rows)}: {tracing[-1]}", flush=True)
    pure, pure_images = score_w044_volumes(DATASET, rows, pure_volumes, measure_width=True,
                                         support_volumes=supports)
    fusion, fusion_images = score_w044_volumes(DATASET, rows, fusion_volumes, measure_width=True)
    if version == 14:
        for suffix, images, name in (("", pure_images, "v14 HIP splat"),
                                     ("_fusion", fusion_images, "v14 HIP splat + verified v10")):
            w044_comparison(output / f"w044_gt_vs_v14_pred{suffix}_contrast.png", images,
                            version=14, stretch=True, prediction_title=name)
    return dict(version=version, arms=dict(pure_splat=pure, v10_fusion=fusion), tracing=tracing,
                manifest_sha256=MANIFEST_SHA, surface="loso0139", surface_sha256=surface.sha256,
                v10_sha256=v10.sha256, v10_logit_shift=v10.shift, v10_views=v10.views, w_splat=SPLAT_WEIGHT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--version", type=int, choices=(13, 14), default=14)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    _, _, rows = cohorts()
    with TemporaryDirectory(prefix="autotoast-w044-") as temp:
        geometry = None
        if args.version == 14:
            geometry = Path(temp)
            pitches = {row["voxel_um"] for row in rows}
            if len(pitches) != 1:
                raise ValueError("Expected a single native voxel pitch for w044")
            trace_hip_crops([DATASET / row["file"] for row in rows], geometry, pitches.pop(), version=14)
        result = evaluate(rows, geometry, args.output, args.version)
    filename = "w044_metrics.json" if args.version == 14 else "w044_v13_replay_metrics.json"
    atomic_json(args.output / filename, result)


if __name__ == "__main__":
    main()
