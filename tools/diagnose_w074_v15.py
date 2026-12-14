"""Compare bounded raw-CT 3D ink volumes on the saved w074 passage."""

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
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
import tifffile
import torch

from pipeline.ct import open_native_ct
from pipeline.cube_geometry import load_charts, load_confidence
from pipeline.infer import infer_studio_softloss
from tools.eval_3d_unfolded import ASSEMBLY, SCAN, surface_metrics, surface_points
from tools.infer_3d_autonomous_splat import (
    ROOT, SurfaceDetector, V10, fuse, predict_gated_splat, sha256, trace_hip_crops,
)
from tools.train_dinovol_3d_ink import width_summary

OUTPUT = ROOT / "outputs/pherc0306b_w074_v15_studio_check"
# Two overlapping native cubes around the interior of the historical w074 control.
ORIGINS = np.array([(3060, 3697, 9474), (3090, 3493, 9439)])
SIZE = 256
VOXEL_UM = 8.64
ALPHA = 0.25
LABEL = "In-sample proxy visual diagnostic"
ARMS = {
    "v10": "v10 alone",
    "splat": "AUTOTOAST + Studio splat alone",
    "fused": "AUTOTOAST + Studio + v10 fused",
}
PROBES = np.arange(-8, 9)


def predict_volumes(work):
    """Complete all three volume predictions before opening any saved mesh assets."""
    sources = []
    reader = open_native_ct(dict(scan=SCAN, offline=True))
    try:
        for index, origin in enumerate(ORIGINS):
            source = work / f"ct_{index}.npy"
            np.save(source, reader.read(origin, origin + SIZE))
            sources.append(source)
        downloads = reader.downloaded
    finally:
        reader.close()

    geometry = work / "geometry"
    trace_hip_crops(sources, geometry, VOXEL_UM, version=15)
    detector = SurfaceDetector("studio")
    baseline = V10()
    models = dict(studio_sha256=detector.sha256, v10_sha256=baseline.sha256,
                  v10_logit_shift=baseline.shift, v10_views=baseline.views)
    tiles = []
    for index, (source, origin) in enumerate(zip(sources, ORIGINS, strict=True)):
        ct = np.load(source, allow_pickle=False)
        charts = geometry / f"{index:03d}.npz"
        print(f"Tile {index + 1}: scoring autonomous charts with dual-polarity Studio", flush=True)
        pure, support, ridge, stats = predict_gated_splat(
            ct, VOXEL_UM, detector, charts=load_charts(charts), confidence=load_confidence(charts),
        )
        print(f"Tile {index + 1}: calibrated v10 and gated fusion", flush=True)
        v10 = baseline.cube(ct)
        for name, volume in dict(v10=v10, splat=pure, fused=fuse(pure, ridge, v10, ALPHA),
                                 support=support).items():
            if not np.isfinite(volume).all():
                raise ValueError(f"Nonfinite {name} volume in tile {index + 1}")
            np.save(work / f"{index}_{name}.npy", volume)
        tiles.append(dict(low_xyz=origin.tolist(), high_xyz_exclusive=(origin + SIZE).tolist(),
                          shape_zyx=list(ct.shape), ct_npy_sha256=sha256(source),
                          geometry=json.loads(charts.with_suffix(".json").read_text()), **stats))
    return dict(tiles=tiles, models=models, ct_downloads=downloads)


def reference_render(work):
    """Run the full saved mesh's synchronized CT stack with the locked Studio recipe."""
    folder = work / "reference"
    folder.mkdir()
    for name in ("surface_volume", "valid.npy", "inference_valid.npy"):
        (folder / name).symlink_to(ASSEMBLY / name)
    detector = SurfaceDetector("studio")
    report = infer_studio_softloss(folder, detector.model, torch, polarity=-1, depth_offset=1)
    path = Path(report["probability"])
    report = {key: value for key, value in report.items() if key not in ("probability", "image")}
    report.update(probability_sha256=sha256(path), mesh=str(ASSEMBLY.relative_to(ROOT)))
    return tifffile.imread(path), report


def project_volumes(work):
    shape, uv, xyz, normals = surface_points(ASSEMBLY, ORIGINS.min(axis=0), (ORIGINS + SIZE).max(axis=0))
    local = xyz[:, None, :] - ORIGINS
    # Assign overlap to the cube with the largest margin around the whole normal probe.
    reach = abs(normals[:, None, :]) * max(PROBES)
    margin = (np.minimum(local, SIZE - 1 - local) - reach).min(axis=2)
    tile = margin.argmax(axis=1)
    keep = margin.max(axis=1) >= 0
    if not keep.any():
        raise ValueError("No w074 points have a full normal probe inside a CT tile")
    uv, xyz, normals, tile = uv[keep], xyz[keep], normals[keep], tile[keep]
    profiles = {name: np.empty((len(PROBES), len(uv)), np.float32) for name in ARMS}
    splat_support = np.zeros(len(uv), bool)
    for index, origin in enumerate(ORIGINS):
        select = tile == index
        xyz_probe = xyz[select] - origin + PROBES[:, None, None] * normals[select]
        coords = xyz_probe[..., ::-1].transpose(2, 0, 1)
        for name, samples in profiles.items():
            volume = np.load(work / f"{index}_{name}.npy", mmap_mode="r")
            samples[:, select] = map_coordinates(volume, coords, order=1, prefilter=False)
        support = np.load(work / f"{index}_support.npy", mmap_mode="r")
        samples = map_coordinates(support, coords[:, 7:10], order=1, prefilter=False, output=np.float32)
        splat_support[select] = (samples > 0).any(axis=0)
    return shape, uv, profiles, splat_support, np.bincount(tile, minlength=len(ORIGINS)).tolist()


def score(teacher, profile, supported):
    central = profile[7:10]
    values = central.max(axis=0)
    metrics = surface_metrics(teacher, values)
    metrics["scored_pixels"] = metrics.pop("validation_pixels")
    metrics["auroc_vs_reference"] = metrics.pop("ink_auroc")
    peak = central.argmax(axis=0) + 7
    sample = np.arange(len(PROBES))[:, None]
    below = profile < 0.5
    low = np.where(below & (sample <= peak), sample, -1).max(axis=0)
    high = np.where(below & (sample >= peak), sample, len(PROBES)).min(axis=0)
    width = width_summary(np.maximum(high - low - 1, 0), (low == -1) | (high == len(PROBES)))
    median = width["median_voxel_samples"]
    return values, dict(**metrics, coverage_pct=100 * float(supported.mean()),
                        median_normal_stroke_thickness_voxels=median,
                        median_normal_stroke_thickness_um=median * VOXEL_UM if median is not None else None,
                        normal_width_at_05=width)


def render(path, shape, uv, panels):
    y, x = np.unravel_index(uv, shape)
    bounds = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
    x, y = x - bounds[0], y - bounds[1]
    w, h = int(x.max()) + 1, int(y.max()) + 1
    panel_width = max(300, w)
    canvas = Image.new("RGB", (4 * panel_width + 5 * 12, h + 95), "#22252b")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=20)
    note = ImageFont.load_default(size=14)
    draw.text((12, 9), f"{SCAN} w074  |  {LABEL}", font=title, fill="white")
    ranges = {}
    for i, (name, (caption, values)) in enumerate(panels.items()):
        left = 12 + i * (panel_width + 12)
        lo, hi = map(float, np.percentile(values, [50, 99.9]))
        ranges[name] = [lo, hi]
        gray = 255 - np.rint(255 * np.clip((values - lo) / max(hi - lo, 1e-12), 0, 1))
        plane = np.full((h, w), 105, np.uint8)
        plane[y, x] = gray.astype(np.uint8)
        draw.text((left, 41), caption, font=note, fill="white")
        canvas.paste(Image.fromarray(plane), (left, 62))
        draw.text((left, h + 70), f"White {lo:.3f}  |  Black {hi:.3f}", font=note, fill="#dddfe4")
    canvas.save(path)
    return bounds, ranges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with TemporaryDirectory(prefix=".w074-v15-", dir=args.output) as directory:
        work = Path(directory)
        summary = predict_volumes(work)
        torch.cuda.empty_cache()
        reference, recipe = reference_render(work)
        shape, uv, profiles, support, counts = project_volumes(work)
        if reference.shape != shape:
            raise ValueError("Studio reference and saved mesh UV shapes differ")
        teacher = reference.ravel()[uv]
        panels = {"reference": ("Reference Studio -n/+1", teacher)}
        metrics = {}
        for name, label in ARMS.items():
            mask = support if name == "splat" else np.ones(len(uv), bool)
            values, metrics[name] = score(teacher, profiles[name], mask)
            panels[name] = label, values
        bounds, ranges = render(work / "w074_4panel.png", shape, uv, panels)
        summary.update(
            diagnostic=LABEL, scan=SCAN, passage="w074", voxel_um=VOXEL_UM, alpha=ALPHA,
            reference=recipe, arms=metrics, scored_pixels=len(uv), scored_pixels_per_tile=counts,
            splat_supported_pixels=int(support.sum()), uv_bounds_xyxy=bounds,
            projection="Trilinear probability, maximum over stored-normal offsets -1, 0, +1 voxels",
            overlap="Assign each pixel to the tile with greatest edge clearance for its full normal probe",
            coverage_definition="Model support on the common scored footprint. Splat requires positive "
                                "interpolated support at any of -1, 0, +1. Dense v10 and fusion cover all pixels.",
            ranking_footprint="All scored pixels, including zeros outside pure splat support",
            auroc_target="Existing Studio contrast-normalized ink proxy threshold on the scored footprint",
            thickness_definition="Median among called profiles of contiguous samples >=0.5 around the "
                                 "strongest central slab sample, using a +/-8-voxel probe",
            display="Per-panel median to p99.9 stretch, dark ink, gray outside the scored footprint",
            display_white_black=ranges,
        )
        atomic_json(work / "summary.json", summary)
        for name in ("w074_4panel.png", "summary.json"):
            (work / name).replace(args.output / name)


if __name__ == "__main__":
    main()
