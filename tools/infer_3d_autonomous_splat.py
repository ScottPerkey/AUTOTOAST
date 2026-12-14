"""Trace local papyrus sheets and predict ink from a bounded raw ZYX CT cube."""

import argparse
import hashlib
import json
import shutil
from itertools import product
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, ensure_environment, environment, python_executable

if __name__ == "__main__":
    ensure_environment()

import numpy as np
from scipy import ndimage as ndi
import tifffile

from pipeline.cube_geometry import load_charts, load_confidence, validate_crop

ROOT = Path(__file__).resolve().parents[1]
LOSO = ROOT / "checkpoints/organizer/loso0139-base_seed42.pth"
LOSO_SHA = "598e65ae7d6655d0e51dbca8dde5280887ed2e309587e64cd3028914ce0364bf"
VERIFIED = ROOT / "checkpoints/ink3d_v10_ablation/verified/last.pt"
VERIFIED_SHA = "f44840095fbb94515d1dd304b44ee1e6a5964b75a758a832e530e8988bcc90be"
VERIFIED_SHIFT = 0.4892578125
SPLAT_WEIGHT = 0.75  # v13/v14 benchmark replay
ALPHAS = (0.25, 0.40, 0.55)
DEFAULT_ALPHA = 0.25


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def chart_basis(ct):
    """Estimate the dominant sheet normal from a pooled CT structure tensor."""
    pooled = ct[::2, ::2, ::2].astype(np.float32)
    gradients = [ndi.gaussian_filter(pooled, 1, order=order).ravel()
                 for order in np.eye(3, dtype=int)]
    tensor = np.asarray([[np.dot(a, b) for b in gradients] for a in gradients])
    _, vectors = np.linalg.eigh(tensor)
    normal = vectors[:, -1]
    normal *= np.sign(normal[np.argmax(np.abs(normal))])
    # Keep the tangent frame fixed relative to the acquisition axes.
    up = np.eye(3)[0 if abs(normal[0]) < 0.85 else 1]
    up -= np.dot(up, normal) * normal
    up /= np.linalg.norm(up)
    basis = np.stack((normal, up, np.cross(normal, up)), axis=1).astype(np.float32)
    return basis


def trace_v13_sheets(ct):
    """Join bright, subvoxel ridges across neighboring columns in an oblique chart."""
    if min(ct.shape) < 7:
        return
    basis = chart_basis(ct)
    corners = np.asarray(list(product(*[(0, n - 1) for n in ct.shape])))
    corners = corners @ basis
    low = np.floor(corners.min(axis=0)).astype(int)
    high = np.ceil(corners.max(axis=0)).astype(int)
    center = basis @ low.astype(np.float32)
    chart = ndi.affine_transform(ct, basis, offset=center, output_shape=tuple(high - low + 1),
                                 output=np.float32, order=1, mode="constant", cval=np.nan)
    smooth = ndi.gaussian_filter(chart, (0.7, 1.0, 1.0), radius=(2, 2, 2))
    middle = smooth[2:-2]
    before, after = smooth[1:-3], smooth[3:-1]
    scale = float(np.percentile(ct[::4, ::4, ::4], 95) - np.percentile(ct[::4, ::4, ::4], 5))
    peaks = ((middle > before) & (middle >= after)
             & (middle - np.maximum(smooth[:-4], smooth[4:]) > max(0.025 * scale, 0.5)))
    # A chart may move by one depth sample between adjacent columns.
    connectivity = np.zeros((3, 3, 3), bool)
    connectivity[:, 0, 1] = connectivity[:, 2, 1] = True
    connectivity[:, 1, 0] = connectivity[:, 1, 2] = True
    connectivity[1, 1, 1] = True
    components, count = ndi.label(peaks, structure=connectivity)
    sizes = np.bincount(components.ravel())
    del chart, peaks
    for label, box in enumerate(ndi.find_objects(components, count), 1):
        if sizes[label] < 96:
            continue
        d, v, u = np.where(components[box] == label)
        v += box[1].start
        u += box[2].start
        d += box[0].start + 2
        # Reject ambiguous chart columns when a connected component folds back.
        width = box[2].stop - box[2].start
        height = box[1].stop - box[1].start
        ids = (v - box[1].start) * width + u - box[2].start
        unique = np.bincount(ids, minlength=height * width)[ids] == 1
        d, v, u, ids = (a[unique] for a in (d, v, u, ids))
        if len(d) < 96:
            continue
        left, peak, right = smooth[d - 1, v, u], smooth[d, v, u], smooth[d + 1, v, u]
        shift = np.clip(0.5 * (left - right) / (left + right - 2 * peak), -0.5, 0.5)
        depth = np.full((height, width), np.nan, np.float32)
        depth.flat[ids] = d + shift
        padded = np.pad(depth, 1, constant_values=np.nan)
        points = np.stack((d + shift, v, u), axis=1).astype(np.float32) @ basis.T + center
        slopes = []
        for minus, plus in ((padded[:-2, 1:-1], padded[2:, 1:-1]),
                            (padded[1:-1, :-2], padded[1:-1, 2:])):
            back, forward = (depth - minus).flat[ids], (plus - depth).flat[ids]
            slopes.append(np.where(np.isfinite(back) & np.isfinite(forward), (back + forward) / 2,
                                   np.where(np.isfinite(back), back, np.nan_to_num(forward))))
        normals = np.stack((np.ones(len(d)), -slopes[0], -slopes[1]), axis=1).astype(np.float32)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        yield points, normals @ basis.T, ids, depth.shape


def splat(probability, covered, points, normals, scores, *, ridge_volume=None, confidence=None):
    """Rasterize a Gaussian normal profile with a hard 1.5-voxel support."""
    nearest = np.rint(points).astype(np.int32)
    shape = np.asarray(probability.shape)
    for offset in product(range(-2, 3), repeat=3):
        if sum(abs(a) == 2 for a in offset) > 1:
            continue
        indices = nearest + offset
        delta = indices - points
        normal_distance = np.einsum("ij,ij->i", delta, normals)
        tangent_sq = np.einsum("ij,ij->i", delta, delta) - normal_distance**2
        keep = ((np.abs(normal_distance) <= 1.5) & (tangent_sq <= 0.95**2)
                & ((indices >= 0) & (indices < shape)).all(axis=1))
        target = tuple(indices[keep].T)
        profile = np.exp(-0.5 * (normal_distance[keep] / 0.85)**2)
        np.maximum.at(probability, target, scores[keep] * profile)
        covered[target] = True
        if ridge_volume is not None:
            np.maximum.at(ridge_volume, target, confidence[keep] * profile)


class SurfaceDetector:
    def __init__(self, name):
        import torch

        from pipeline.infer import STUDIO_CHECKPOINT_SHA256, load_studio_model

        self.name = name
        self.torch = torch
        if name == "studio":
            _, self.model = load_studio_model(torch)
            self.sha256 = STUDIO_CHECKPOINT_SHA256
            self.width = 128
            self.offsets = np.arange(7, -9, -1)
            self.preprocess = lambda tile: np.minimum(tile, 200).astype(np.float32) / 255
            return

        from tools.audit_pherc0813_wraps import INK_SHA

        path, expected = (LOSO, LOSO_SHA) if name == "loso0139" else (
            ROOT / "checkpoints/organizer/step-075000.pth", INK_SHA)
        self.sha256 = sha256(path)
        if self.sha256 != expected:
            raise ValueError(f"Unexpected surface checkpoint digest: {path}")
        upstream = ROOT / "checkpoints/organizer/villa-ink"
        sys.path[:0] = [str(upstream / x) for x in ("ink-detection", "vesuvius/src")]
        from koine_machines.inference.infer import (
            TargetHeadWrapper, inference_depth_from_config, infer_target_name_from_config,
            normalize_training_config_for_inference, roi_size_from_config,
        )
        from koine_machines.models.input_padding import configured_input_pad_depth
        from koine_machines.models.make_model import make_model
        from vesuvius.image_proc.intensity.normalization import normalize_robust

        state = torch.load(path, map_location="cpu", weights_only=False)
        cfg = normalize_training_config_for_inference(state["config"])
        model = make_model(cfg)
        model.load_state_dict(state["model"], strict=True)
        self.model = TargetHeadWrapper(model, target_name=infer_target_name_from_config(cfg),
                                       input_pad_depth_to=configured_input_pad_depth(cfg)).cuda().eval()
        self.width = roi_size_from_config(cfg)
        if inference_depth_from_config(cfg) != 17:
            raise ValueError("Expected the released 17-plane ink_9um recipe")
        self.offsets = np.arange(-8, 9)
        self.preprocess = normalize_robust

    def predict(self, stack, valid):
        from pipeline.infer import studio_hann

        torch = self.torch
        width = self.width
        stride = 96 if self.name == "studio" else width // 2
        height, columns = valid.shape
        starts = [sorted({*range(0, max(1, n - width), stride), max(0, n - width)})
                  for n in valid.shape]
        acc = np.zeros(valid.shape, np.float32)
        weights = np.zeros_like(acc)
        hann = studio_hann(width)
        regions = [np.s_[y:min(y + width, height), x:min(x + width, columns)]
                   for y, x in product(*starts) if valid[y:y + width, x:x + width].any()]
        for first in range(0, len(regions), 4):
            group = regions[first:first + 4]
            tiles = []
            for region in group:
                tile = stack[(slice(None), *region)]
                h, w = tile.shape[1:]
                tile = np.pad(tile, ((0, 0), (0, width - h), (0, width - w)), mode="edge")
                tiles.append(self.preprocess(tile))
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                raw = self.model(torch.from_numpy(np.stack(tiles))[:, None].cuda()).float()
                if raw.shape != (len(group), 1, width, width):
                    raise ValueError(f"Unexpected surface detector output {raw.shape}")
                values = raw[:, 0].sigmoid().cpu().numpy()
            for region, prediction in zip(group, values):
                h, w = acc[region].shape
                blend = hann[:h, :w]
                acc[region] += prediction[:h, :w] * blend
                weights[region] += blend
        return np.divide(acc, weights, out=acc, where=weights > 0)


def predict_splat(ct, voxel_um, detector, *, charts):
    components = (
        (xyz[mask][:, ::-1], normal[mask][:, ::-1], np.flatnonzero(mask), mask.shape, None)
        for xyz, normal, mask, _ in charts
    )
    probability, covered, _, stats = score_charts(ct, voxel_um, detector, components)
    return probability, covered, stats


def predict_gated_splat(ct, voxel_um, detector, *, charts, confidence):
    components = (
        (xyz[mask][:, ::-1], normal[mask][:, ::-1], np.flatnonzero(mask), mask.shape, ridge)
        for (xyz, normal, mask, _), ridge in zip(charts, confidence, strict=True)
    )
    ridge_volume = np.zeros(ct.shape, np.float32)
    return score_charts(ct, voxel_um, detector, components, ridge_volume=ridge_volume)


def predict_v13_splat(ct, voxel_um, detector):
    components = ((*chart, None) for chart in trace_v13_sheets(ct))
    probability, covered, _, stats = score_charts(ct, voxel_um, detector, components)
    return probability, covered, stats


def score_charts(ct, voxel_um, detector, components, *, ridge_volume=None):
    validate_crop(ct, voxel_um)
    # Convert full-range uint16 CT to the uint8 scale used by the surface models.
    ct8 = (ct >> 8).astype(np.uint8) if ct.dtype == np.uint16 else ct
    probability = np.zeros(ct.shape, np.float32)
    covered = np.zeros(ct.shape, bool)
    sheets = scored = 0
    for points, normals, ids, shape, confidence in components:
        sheets += 1
        # Both polarities must have the same valid footprint. No CT padding.
        reach = np.max(np.abs(detector.offsets)) * np.abs(normals) * (9.362 / voxel_um)
        fits = ((points - reach >= 0) & (points + reach <= np.asarray(ct.shape) - 1)).all(axis=1)
        if not fits.any():
            continue
        points, normals, ids = points[fits], normals[fits], ids[fits]
        valid = np.zeros(shape, bool)
        valid.flat[ids] = True
        scores = np.zeros(len(points), np.float32)
        for sign in (1, -1):
            stack = np.zeros((len(detector.offsets), *shape), np.uint8)
            for layer, offset in zip(stack, detector.offsets):
                samples = points + (9.362 / voxel_um * sign * offset) * normals
                layer.flat[ids] = ndi.map_coordinates(ct8, samples.T, order=1, prefilter=False)
            np.maximum(scores, detector.predict(stack, valid).flat[ids], out=scores)
        splat(probability, covered, points, normals, scores, ridge_volume=ridge_volume,
              confidence=confidence[fits] if confidence is not None else None)
        scored += 1
    return probability, covered, ridge_volume, dict(
        traced_components=sheets, scored_components=scored, covered_fraction=float(covered.mean()),
    )


class V10:
    def __init__(self, *, verified=False, views=1):
        import torch

        from tools.train_v10_ablation import gpu_setup, model
        from tools.train_dinovol_st_3d_ink import predict

        gpu_setup()
        self.torch, self.predict, self.views = torch, predict, views
        self.backbone, self.decoder = model()
        if verified:
            self.sha256 = sha256(VERIFIED)
            if self.sha256 != VERIFIED_SHA:
                raise ValueError("Verified-v10 checkpoint digest changed")
            state = torch.load(VERIFIED, map_location="cpu", weights_only=True)
            self.shift = VERIFIED_SHIFT
        else:
            import json

            path = ROOT / "checkpoints/ink3d_v10/calibrated.pt"
            self.sha256 = sha256(path)
            report = json.loads((ROOT / "outputs/ink3d_v10/final_report.json").read_text())
            if self.sha256 != report["calibrated_sha256"]:
                raise ValueError("Calibrated v10 checkpoint differs from its training report")
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.shift = state["calibration"]["logit_shift"]
        expected = {key for key, _ in self.backbone.named_parameters()
                    if key.startswith((f"blocks.{len(self.backbone.blocks) - 1}.", "norm."))}
        missing, unexpected = self.backbone.load_state_dict(state["backbone_stage"], strict=False)
        if unexpected or set(state["backbone_stage"]) != expected or expected.intersection(missing):
            raise ValueError("Incomplete v10 fine-tuned stage")
        self.decoder.load_state_dict(state["decoder"])
        self.backbone.eval()
        self.decoder.eval()

    def cube(self, ct):
        from tools.infer_3d_ink import context_window, tile_plan

        torch = self.torch
        total = np.zeros(ct.shape, np.float32)
        weights = np.zeros_like(total)
        with torch.inference_mode():
            plan = tile_plan(ct.shape, 128, overlap=24, fade=24)
            for region, weight in plan:
                tile, inner = context_window(ct, region, 128, 128)
                tensor = torch.from_numpy(np.ascontiguousarray(tile)).cuda()[None, None]
                logits = self.predict(self.backbone, self.decoder, tensor, views=self.views, shift=self.shift)
                probability = (logits[0, 0][inner] - self.shift).sigmoid().cpu().numpy()
                total[region] += probability * weight
                weights[region] += weight
        return total / weights


def fuse_fixed(splat_volume, covered, baseline, weight):
    if not 0 <= weight <= 1:
        raise ValueError("Expected splat weight in [0, 1]")
    fusion = baseline.copy()
    fusion[covered] = weight * splat_volume[covered] + (1 - weight) * baseline[covered]
    return fusion


def fuse(splat_volume, chart_ridge_support, baseline, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("Expected alpha in [0, 1]")
    weight = alpha * chart_ridge_support
    return baseline + weight * (splat_volume - baseline)


def trace_hip_crops(sources, output, voxel_um, *, version=15):
    """Run geometry in a dedicated ROCm process before loading Torch models."""
    subprocess.run(
        [python_executable(), "-m", "pipeline.cube_geometry", "--output", str(Path(output).resolve()),
         "--voxel-um", str(voxel_um), "--version", str(version),
         *(str(Path(path).resolve()) for path in sources)],
        cwd=ROOT, env=environment(), check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct", type=Path, required=True, help="Raw ZYX .npy or TIFF")
    parser.add_argument("--voxel-um", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--surface", choices=("studio", "ink_9um", "loso0139"), default="studio")
    parser.add_argument("--fusion", choices=("none", "prize", "verified"), default="prize")
    parser.add_argument("--alpha", "--w-splat", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--export-charts", action="store_true", help="Save certified XYZ, normals and validity")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 0 <= args.alpha <= 1:
        parser.error("--alpha must be in [0, 1]")
    ct = np.load(args.ct, allow_pickle=False) if args.ct.suffix.lower() == ".npy" else tifffile.imread(args.ct)
    validate_crop(ct, args.voxel_um)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".v15-") as temp:
        geometry = Path(temp) / "geometry"
        source = Path(temp) / "ct.npy"
        np.save(source, ct)
        trace_hip_crops([source], geometry, args.voxel_um)
        charts = load_charts(geometry / "000.npz")
        trace = json.loads((geometry / "000.json").read_text())
        detector = SurfaceDetector(args.surface)
        pure, covered, ridge_support, stats = predict_gated_splat(
            ct, args.voxel_um, detector, charts=charts, confidence=load_confidence(geometry / "000.npz"),
        )
        metadata = dict(version=15, axes="ZYX", voxel_um=args.voxel_um, shape=ct.shape, ct_sha256=sha256(args.ct),
                        surface=args.surface, surface_sha256=detector.sha256, fusion=args.fusion,
                        alpha=args.alpha, geometry=trace, **stats)
        destination = Path(temp) / "prediction"
        destination.mkdir()
        if args.export_charts:
            shutil.copyfile(geometry / "000.npz", destination / "charts.npz")
        tifffile.imwrite(destination / "splat_probability_3d.tif", pure, photometric="minisblack")
        tifffile.imwrite(destination / "splat_support_3d.tif", covered.astype(np.uint8), photometric="minisblack")
        tifffile.imwrite(destination / "chart_ridge_support_3d.tif", ridge_support, photometric="minisblack")
        result = pure
        if args.fusion != "none":
            v10 = V10(verified=args.fusion == "verified")
            result = fuse(pure, ridge_support, v10.cube(ct), args.alpha)
            metadata.update(v10_sha256=v10.sha256, v10_logit_shift=v10.shift)
        tifffile.imwrite(destination / "ink_probability_3d.tif", result, photometric="minisblack")
        atomic_json(destination / "crop.json", metadata)
        destination.rename(args.output)


if __name__ == "__main__":
    main()
