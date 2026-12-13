"""Compare raw-CT 3D ink against recto Studio on the w074 validation surface."""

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
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata
import tifffile
import torch

from pipeline.profiles import ROOT
from tools.distill_3d_ink import (
    BLOCK_SIZE, CUBE, DATASET, PREVIOUS_DATASET, contrast_normalize, load_manifest, studio_probability,
    validation_block,
)
from tools.infer_3d_ink import (
    CHECKPOINTS, V8_OVERLAP, axis_weights, load_checkpoint,
    predict_crop, predict_window,
)
from tools.train_3d_ink import normal_slab_logits

SCAN = "PHerc0306B"
ASSEMBLY = ROOT / "outputs/pherc0306b_w074_full/stitched/assembly_0001"
# Intersection of the historical wide mosaic and w074 validation block (8, 11, 24).
# This default also holds out the CT context that the model sees.
LOW_XYZ, HIGH_XYZ = (3093, 4424, 9216), (3456, 4608, 9600)
OLD_CUTS_XYZ = ((3373, 3653), (), (9368, 9648))


def surface_points(folder, low, high):
    xyz = np.load(folder / "xyz.npy", mmap_mode="r", allow_pickle=False)
    normals = np.load(folder / "normals.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(folder / "valid.npy", allow_pickle=False).astype(bool)
    inferred = folder / "inference_valid.npy"
    if inferred.is_file():
        valid &= np.load(inferred, allow_pickle=False).astype(bool)
    # Crop by the center first so only the evaluated points need to be copied.
    valid &= np.all((xyz >= low) & (xyz < high), axis=-1)
    uv = np.flatnonzero(valid)
    points = xyz[valid]
    vectors = normals[valid]
    lengths = np.linalg.norm(vectors, axis=1)
    good = np.isfinite(lengths) & (lengths >= 1e-6)
    return valid.shape, uv[good], points[good], vectors[good] / lengths[good, None]


def unfold(volume, points, normals, first_center, step):
    offsets = points[None] + np.arange(-1, 2)[:, None, None] * normals[None]
    # Trilinear support is wholly inside the crop and the validation partition.
    coordinates = (offsets - first_center) / step
    inside = ((coordinates >= 0) & (coordinates <= np.array(volume.shape[::-1]) - 1)).all(axis=(0, 2))
    support_low = (np.floor(coordinates) * step + first_center).astype(int)
    support_high = (np.ceil(coordinates) * step + first_center).astype(int)
    blocks = support_low // BLOCK_SIZE
    # Require every trilinear footprint to stay inside a validation block.
    same_block = (blocks == support_high // BLOCK_SIZE).all(axis=(0, 2))
    x, y, z = blocks.transpose(2, 0, 1)
    held_out = same_block & np.all(validation_block((x, y, z)), axis=0)
    prediction = np.zeros(len(points), np.float32)
    for plane in coordinates[:, inside]:
        sample = map_coordinates(volume, plane[:, ::-1].T, order=1, prefilter=False)
        prediction[inside] = np.maximum(prediction[inside], sample)
    return prediction, inside, inside & held_out


def surface_metrics(teacher, prediction):
    normalized, contrast = contrast_normalize(teacher)
    ink = normalized >= contrast["cutoff"]
    pos = int(ink.sum())
    neg = len(ink) - pos
    auroc = (rankdata(prediction)[ink].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else None
    pearson = float(np.corrcoef(teacher, prediction)[0, 1]) if teacher.std() and prediction.std() else None
    return dict(pearson_r=pearson, ink_auroc=auroc, validation_pixels=len(ink),
                studio_ink_pixels=pos, studio_threshold=contrast)


def join_gradients(volume, crop, low):
    """Compare adjacent-plane jumps at joins with jumps in nearby parallel planes."""
    reports = []
    for axis, ranges in enumerate(crop["tile_ranges_zyx"]):
        cuts = {start + crop["overlap_voxels"] // 2: "hann_overlap_center" for start, _ in ranges[1:]}
        for native in OLD_CUTS_XYZ[2 - axis]:
            coord = (native - low[2 - axis]) // crop["native_grid_step"]
            if 3 <= coord < volume.shape[axis] - 2:
                cuts[coord] = "historical_join"
        planes = np.moveaxis(volume, axis, 0)
        for coord, kind in sorted(cuts.items()):
            neighbors = [i for i in range(max(1, coord - 4), min(len(planes), coord + 5)) if i != coord]
            jump = float(np.mean(np.abs(planes[coord] - planes[coord - 1])))
            nearby = float(np.median([np.mean(np.abs(planes[i] - planes[i - 1])) for i in neighbors]))
            reports.append(dict(axis="ZYX"[axis], kind=kind, voxel_index=coord,
                                mean_plane_jump=jump, nearby_median_jump=nearby,
                                ratio=jump / nearby if nearby else None))
    return reports


def comparison_png(path, shape, uv, values):
    y, x = np.unravel_index(uv, shape)
    height, width = int(np.ptp(y)) + 1, int(np.ptp(x)) + 1
    canvas = Image.new("RGB", (2 * width + 36, height + 48), "#16191e")
    draw = ImageDraw.Draw(canvas)
    for column, (label, probability) in enumerate(values):
        panel = np.zeros((height, width), dtype=np.uint8)
        display, _ = contrast_normalize(probability)
        panel[y - y.min(), x - x.min()] = np.rint(display * 255).astype(np.uint8)
        left = 12 + column * (width + 12)
        draw.text((left, 10), label, fill="white")
        canvas.paste(Image.fromarray(panel), (left, 30))
    canvas.save(path)


def reviewed_metrics(labels, scores):
    labels = labels.astype(bool)
    positives, total = int(labels.sum()), len(labels)
    selected = scores >= 0.5
    found = int((selected & labels).sum())
    calls = int(selected.sum())
    auroc = None
    if 0 < positives < total:
        auroc = float((rankdata(scores)[labels].sum(dtype=np.float64) - positives * (positives + 1) / 2)
                      / (positives * (total - positives)))
    ranked = np.argsort(-scores, kind="stable")
    boundaries = np.r_[np.flatnonzero(np.diff(scores[ranked])), total - 1]
    cumulative = np.cumsum(labels[ranked])[boundaries]
    ap = (float(np.sum(np.diff(np.r_[0, cumulative]) * cumulative / (boundaries + 1)) / positives)
          if positives else None)
    return dict(pixels=total, positive_pixels=positives, prevalence=positives / total, auroc=auroc, ap=ap,
                dice_at_05=2 * found / (positives + calls) if positives + calls else 0.0,
                precision_at_05=found / calls if calls else 0.0,
                recall_at_05=found / positives if positives else 0.0,
                predicted_positive_fraction_at_05=calls / total)


def w044_prediction(model, ct, voxel_um, device, shift, tta):
    ct = torch.from_numpy(ct).to(device)[None, None]
    spacing = torch.tensor([voxel_um], device=device)
    return predict_window(ct, model, spacing, ink_logit_shift=shift, tta=tta)["ink_logits"]


def blended_w044_predictions(volumes, origins, stride, overlap):
    """Blend overlapping prediction supports on the native ZYX grid."""
    size = stride + overlap
    band = axis_weights(overlap, size + overlap, size + 2 * overlap, fade=overlap)
    weights = band[:, None, None] * band[None, :, None] * band[None, None, :]
    for origin in origins:
        weighted = np.zeros_like(weights)
        coverage = np.zeros_like(weights)
        for source, volume in zip(origins, volumes):
            low = np.maximum(origin, source)
            high = np.minimum(origin + size, source + size)
            if np.any(low >= high):
                continue
            dst = tuple(slice(a, b) for a, b in zip(low - origin, high - origin))
            src = tuple(slice(a, b) for a, b in zip(low - source, high - source))
            weighted[dst] += volume[src] * weights[src]
            coverage[dst] += weights[src]
        if np.any(coverage <= 0):
            raise RuntimeError("Uncovered voxel in w044 Hann blend")
        yield weighted / coverage


@torch.inference_mode()
def evaluate_w044(model, dataset, rows, device, shift, *, collect_image=False, tta=False,
                  spill_offsets=(-6, -4, 4, 6)):
    """Score the fixed v4 surface footprint with both the exact voxel and the v4 slab."""
    from tools.prepare_3d_ink_v5 import HALO, WINDOW

    model.eval()
    blend = model.input_channels == 18
    margin = 0
    if blend:
        margin = (WINDOW - CUBE - V8_OVERLAP) // 2
        support = (slice(margin, WINDOW - margin),) * 3
        origins = np.asarray([row["low_xyz"][::-1] for row in rows])
        if np.any((origins - origins[0]) % CUBE) or any(row["factor"] != 1 for row in rows):
            raise ValueError("Expected frozen native w044 crops on the 96-voxel grid")
        volumes = []
        for row in rows:
            with np.load(dataset / row["file"], allow_pickle=False) as crop:
                logits = w044_prediction(model, crop["ct"], row["voxel_um"], device, shift, tta)
            volumes.append(logits[0, 0][support].sigmoid().cpu().numpy())
        blended = blended_w044_predictions(volumes, origins + margin, CUBE, V8_OVERLAP)

    samples = {name: [] for name in ("labels", "exact", "v4_slab", "spill", "uv")}
    for row in rows:
        with np.load(dataset / row["file"], allow_pickle=False) as crop:
            points = torch.from_numpy(crop["points"]).to(device)
            normals = torch.from_numpy(crop["normals"]).to(device)
            inside = ((points >= HALO + 1) & (points <= HALO + CUBE - 2)).all(dim=1)
            mask = inside.cpu().numpy()
            if collect_image:
                samples["uv"].append(crop["uv"][mask])
                shape = tuple(crop["uv_shape"])
            samples["labels"].append(crop["labels"][mask])
            if not blend:
                logits = w044_prediction(model, crop["ct"], row["voxel_um"], device, shift, tta)
        points, normals = points[inside] - margin, normals[inside]
        if blend:
            logits = torch.from_numpy(next(blended)).to(device)[None, None].logit(eps=1e-7)
        voxel = (points + 0.5).floor().long()
        x, y, z = voxel.T
        samples["exact"].append(logits[0, 0, z, y, x].sigmoid().cpu().numpy())
        samples["v4_slab"].append(normal_slab_logits(logits, points, normals, (-1, 0, 1)).sigmoid().cpu().numpy())
        ink = torch.from_numpy(samples["labels"][-1] > 0.5).to(device)
        probes = normal_slab_logits(logits, points[ink], normals[ink], spill_offsets)
        samples["spill"].append(probes.sigmoid().cpu().numpy())

    labels, exact, slab, spill = (np.concatenate(samples[k]) for k in ("labels", "exact", "v4_slab", "spill"))
    if len(rows) == 48 and (len(labels), int(labels.sum())) != (291658, 134309):
        raise ValueError(f"v4 held-out surface footprint changed: {len(labels)} pixels, {labels.sum()} ink")
    metrics = dict(crops=len(rows), exact_voxel=reviewed_metrics(labels, exact),
                   v4_surface_slab=reviewed_metrics(labels, slab),
                   adjacent_wrap_proxy=dict(offsets_voxels=list(spill_offsets), ink_surface_pixels=len(spill),
                                            mean_peak_probability=float(spill.mean()),
                                            positive_fraction_at_05=float((spill >= 0.5).mean())))
    if blend:
        metrics["hann_overlap_voxels"] = V8_OVERLAP
    images = (shape, np.concatenate(samples["uv"]), labels, exact, slab) if collect_image else None
    return metrics, images


def w044_comparison(path, images, *, version, stretch=False, prediction_title=None):
    _, uv, labels, _, slab = images
    y, x = (uv - uv.min(axis=0)).T
    height, width = int(y.max()) + 1, int(x.max()) + 1
    canvas = Image.new("RGB", (2 * width + 36, height + 104), "#22252b")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=30)
    note_font = ImageFont.load_default(size=23)
    low, high = np.percentile(slab, (5, 95)) if stretch else (0.0, 1.0)
    display = np.clip((slab - low) / max(high - low, 1e-6), 0, 1)
    for i, (name, values) in enumerate((
        ("w044 reviewed ground truth", labels), (prediction_title or f"v{version} unfolded ink prediction", display),
    )):
        panel = np.full((height, width, 3), (34, 37, 43), dtype=np.uint8)
        panel[y, x] = np.rint(255 * values[:, None]).astype(np.uint8)
        left = 12 + i * (width + 12)
        draw.text((left, 8), name, font=title_font, fill="white")
        canvas.paste(Image.fromarray(panel), (left, 51))
    scale = f"prediction scale: black {low:.3f}, white {high:.3f}"
    draw.text((12, height + 62), f"48 fixed crops | gray canvas = unscored | {scale}",
              font=note_font, fill="white")
    canvas.save(path)


def main_w044(args):
    from tools.train_3d_ink_v5 import read_manifest

    device = torch.device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    version = checkpoint["version"]
    if version not in (5, 6, 7, 8):
        raise ValueError("Expected a reviewed checkpoint for w044")
    if version == 8 and "calibration" not in checkpoint:
        raise ValueError("The v8 holdout requires the training-only calibrated checkpoint")
    if args.dataset is None:
        if version in (7, 8):
            from tools.prepare_3d_ink_v7 import DATASET as V7_DATASET
            args.dataset = V7_DATASET
        elif version == 6:
            from tools.prepare_3d_ink_v6 import DATASET as V6_DATASET
            args.dataset = V6_DATASET
        else:
            from tools.prepare_3d_ink_v5 import DATASET as REVIEWED_DATASET
            args.dataset = REVIEWED_DATASET
    rows, digest = read_manifest(args.dataset, args.variant, version=version)
    if checkpoint["manifest_sha256"] != digest:
        raise ValueError("Expected a checkpoint for this exact dataset and arm")
    test = [row for row in rows if row["split"] == "test"]
    metrics, images = evaluate_w044(model, args.dataset, test, device, checkpoint["ink_logit_shift"],
                                    collect_image=True, tta=args.tta, spill_offsets=args.spill_offsets)
    args.output.mkdir(parents=True, exist_ok=True)
    image = args.output / f"w044_gt_vs_v{version}_pred.png"
    contrast_image = args.output / f"w044_gt_vs_v{version}_pred_contrast.png"
    w044_comparison(image, images, version=version)
    w044_comparison(contrast_image, images, version=version, stretch=True)
    metrics.update(checkpoint=str(args.checkpoint.resolve()), epoch=checkpoint["epoch"], variant=args.variant,
                   manifest_sha256=digest, image=str(image.resolve()),
                   contrast_image=str(contrast_image.resolve()), calibration=checkpoint.get("calibration"),
                   tta_views=4 if args.tta else 1)
    atomic_json(args.output / "w044_metrics.json", metrics)
    print(json.dumps(metrics, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset", type=Path, help="Dataset used by the checkpoint")
    parser.add_argument("--w044", action="store_true", help="Score the fixed reviewed w044 holdout")
    parser.add_argument("--tta", action="store_true", help="Average four XY rotation and flip views")
    parser.add_argument("--spill-offsets", nargs="+", type=int, default=(-6, -4, 4, 6),
                        help="Normal offsets in voxels for the w044 adjacent-wrap proxy")
    parser.add_argument("--variant", choices=("reviewed", "reviewed+studio"), default="reviewed")
    parser.add_argument("--legacy-dataset", action="store_true", help="Use the v2 distillation manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--low-xyz", nargs=3, type=int, default=LOW_XYZ)
    parser.add_argument("--high-xyz", nargs=3, type=int, default=HIGH_XYZ)
    args = parser.parse_args()
    if args.w044:
        from tools.train_3d_ink_v5 import CHECKPOINTS as V5_CHECKPOINTS
        calibrated = V5_CHECKPOINTS / "calibrated.pt"
        args.checkpoint = args.checkpoint or (calibrated if calibrated.is_file() else V5_CHECKPOINTS / "last.pt")
        return main_w044(args)
    args.dataset = args.dataset or DATASET
    args.checkpoint = args.checkpoint or CHECKPOINTS / "best.pt"
    dataset = PREVIOUS_DATASET if args.legacy_dataset and args.dataset == DATASET else args.dataset
    _, manifest_digest = load_manifest(dataset.resolve(), legacy=args.legacy_dataset)
    low, high = np.array(args.low_xyz), np.array(args.high_xyz)
    teacher_path, _ = studio_probability(ASSEMBLY)
    shape, uv, points, normals = surface_points(ASSEMBLY, low, high)
    if not len(uv):
        parser.error("Crop contains no valid w074 surface pixels")
    crop = predict_crop(SCAN, low, high, args.checkpoint, torch.device(args.device),
                        args.output / "volume", expected_manifest=manifest_digest, tta=args.tta)
    volume = tifffile.memmap(args.output / "volume/ink_probability_3d.tif", mode="r")
    teacher = tifffile.imread(teacher_path).ravel()[uv]
    prediction, inside, held_out = unfold(volume, points, normals,
                                          np.array(crop["first_center_xyz"]), crop["native_grid_step"])
    if not held_out.any():
        raise ValueError("No w074 validation pixels have full trilinear support")
    metrics = surface_metrics(teacher[held_out], prediction[held_out])
    metrics.update(
        low_xyz=low.tolist(), high_xyz=high.tolist(), manifest_sha256=manifest_digest,
        studio_probability=str(teacher_path.relative_to(ROOT)), projected_pixels=int(inside.sum()),
        projection_offset_voxels=[-1, 0, 1],
        crop_is_single_validation_block=bool(
            np.array_equal(low // BLOCK_SIZE, (high - 1) // BLOCK_SIZE)
            and validation_block(low // BLOCK_SIZE)
        ),
        join_gradients=join_gradients(volume, crop, low),
    )
    atomic_json(args.output / "surface_metrics.json", metrics)
    panels = [("2.5D Studio teacher", teacher), ("3D U-Net unfolded prediction", prediction)]
    comparison_png(args.output / "w074_side_by_side.png", shape, uv[inside],
                   [(name, values[inside]) for name, values in panels])
    comparison_png(args.output / "w074_validation_side_by_side.png", shape, uv[held_out],
                   [(name, values[held_out]) for name, values in panels])
    print(f"w074 held-out pixels={metrics['validation_pixels']} "
          f"Pearson r={metrics['pearson_r']} ink AUROC={metrics['ink_auroc']}", flush=True)


if __name__ == "__main__":
    main()
