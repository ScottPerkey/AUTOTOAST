"""Compare raw-CT 3D ink against recto Studio on the w074 validation surface."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, ensure_environment

if __name__ == "__main__":
    ensure_environment()

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata
import tifffile
import torch

from pipeline.profiles import ROOT
from tools.distill_3d_ink import (
    BLOCK_SIZE, DATASET, PREVIOUS_DATASET, contrast_normalize, load_manifest, studio_probability,
    validation_block,
)
from tools.infer_3d_ink import CHECKPOINTS, predict_crop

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS / "best.pt")
    parser.add_argument("--dataset", type=Path, default=DATASET, help="Dataset used by the checkpoint")
    parser.add_argument("--legacy-dataset", action="store_true", help="Use the v2 distillation manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--low-xyz", nargs=3, type=int, default=LOW_XYZ)
    parser.add_argument("--high-xyz", nargs=3, type=int, default=HIGH_XYZ)
    args = parser.parse_args()
    dataset = PREVIOUS_DATASET if args.legacy_dataset and args.dataset == DATASET else args.dataset
    _, manifest_digest = load_manifest(dataset.resolve(), legacy=args.legacy_dataset)
    low, high = np.array(args.low_xyz), np.array(args.high_xyz)
    teacher_path, _ = studio_probability(ASSEMBLY)
    shape, uv, points, normals = surface_points(ASSEMBLY, low, high)
    if not len(uv):
        parser.error("Crop contains no valid w074 surface pixels")
    crop = predict_crop(SCAN, low, high, args.checkpoint, torch.device(args.device),
                        args.output / "volume", expected_manifest=manifest_digest)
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
