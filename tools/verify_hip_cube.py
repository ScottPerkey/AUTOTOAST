"""Measure bounded HIP chart recovery against synthetic layers and native CT ridges."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, ensure_environment

if __name__ == "__main__":
    ensure_environment()

import numpy as np
from scipy.spatial import cKDTree

from pipeline.cube_geometry import CubeField, MIN_SEED_STRENGTH, load_charts, ridge_grid, save_charts, trace_cube
from tools.infer_3d_autonomous_splat import sha256

SIDE = 267
VOXEL_UM = 9.362
DISTANCE = 1.5


def synthetic_cube():
    z, y = np.indices((SIDE, SIDE), dtype=np.float32)
    bend = 4 * np.sin(z / 40) + 5 * np.sin(y / 36) + 0.00035 * (y - 133) ** 2
    centers = np.arange(19, 258, 16, dtype=np.float32)
    depth = centers[:, None, None] + bend
    ct = np.full((SIDE,) * 3, 35, np.float32)
    x = np.arange(SIDE, dtype=np.float32)
    for layer in depth:
        ct += 150 * np.exp(-0.5 * ((x - layer[..., None]) / 1.4) ** 2)
    return np.rint(ct).astype(np.uint8), depth


def nearest_chart_distances(patches, points):
    if not patches:
        return np.full(len(points), np.inf)
    return cKDTree(np.concatenate([xyz[valid] for xyz, _, valid, _ in patches])).query(
        points, workers=4, distance_upper_bound=DISTANCE,
    )[0]


def synthetic_metrics(patches, depth):
    z, y = np.indices(depth.shape[1:], dtype=np.float32)
    layer_coverage = []
    for x in depth:
        xyz = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        xyz = xyz[(xyz[:, 0] >= 0) & (xyz[:, 0] < SIDE)]
        layer_coverage.append(float(np.isfinite(nearest_chart_distances(patches, xyz)).mean()))
    cross_wrap = 0
    for xyz, _, valid, _ in patches:
        x, y, z = xyz[valid].T
        index = np.rint([z, y]).astype(int)
        ids = np.abs(depth[:, *index] - x).argmin(axis=0)
        cross_wrap += int(np.ptp(ids) > 0)
    return dict(reference_layers=len(depth), layer_coverage=layer_coverage,
                layers_reconstructed_at_70_percent=sum(f >= .70 for f in layer_coverage),
                mean_layer_coverage=float(np.mean(layer_coverage)), cross_wrap_patches=cross_wrap)


def native_metrics(ct, patches):
    # At each voxel, use the independently evaluated zero-radius tensor NMS.
    # This shares the CT ridge definition with seeding and uses a distinct
    # grid and search radius. It does not assign physical wrap identities.
    with CubeField(ct, smoothing=False) as field:
        points, _, _ = ridge_grid(field, ct.shape, stride=1, search=0,
                                  minimum_strength=MIN_SEED_STRENGTH)
    voxels = np.unique(np.rint(points).astype(np.int16), axis=0)
    covered = np.isfinite(nearest_chart_distances(patches, voxels))
    return dict(ridge_voxels=len(voxels), covered_ridge_voxels=int(covered.sum()),
                ridge_coverage=float(covered.mean()) if len(covered) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, help="Raw native 267³ CT (.npy)")
    parser.add_argument("--inference", type=Path, help="Native v14 or v15 output directory from --export-charts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", type=int, choices=(14, 15), default=15)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.native:
        ct, depth = np.load(args.native, allow_pickle=False), None
        if ct.shape != (SIDE,) * 3 or ct.dtype not in (np.uint8, np.uint16):
            parser.error("Expected a 267³ raw uint8 or uint16 native CT")
    else:
        ct, depth = synthetic_cube()
    if args.inference:
        metadata = json.loads((args.inference / "crop.json").read_text())
        if not args.native or metadata["version"] != args.version or metadata["ct_sha256"] != sha256(args.native):
            parser.error("The exported charts must come from inference on the supplied native CT")
        patches = load_charts(args.inference / "charts.npz")
        tracing = metadata["geometry"]
    else:
        patches, tracing = trace_cube(ct, VOXEL_UM, version=args.version)
        save_charts(args.output / "charts.npz", patches)
    metric = native_metrics(ct, patches) if depth is None else synthetic_metrics(patches, depth)
    report = dict(shape=ct.shape, voxel_um=VOXEL_UM, distance_voxels=DISTANCE,
                  minimum_foreign_triangle_bound=min((p[3] for p in patches), default=None),
                  tracing=tracing, **metric)
    atomic_json(args.output / "metrics.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
