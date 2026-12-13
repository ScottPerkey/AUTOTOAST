"""Predict ZYX ink and sheet probabilities from cached raw CT with overlapping tiles."""

import argparse
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import atomic_json, ensure_environment

if __name__ == "__main__":
    ensure_environment()

import numpy as np
from PIL import Image
import tifffile
import torch

from pipeline.ct import open_native_ct
from pipeline.profiles import available_scans, native_pitch_um
from tools.distill_3d_ink import CUBE, box_average, ct_factor
from tools.train_3d_ink import CHECKPOINTS, InkUNet3D, ct_features, mixed_precision

MAX_SIDE_UM = 2420
FADE = 16
OVERLAP = 32
V8_OVERLAP = 24
HEADS = ("ink", "sheet")
INFERENCE_WINDOWS = (CUBE, 128, 160)


def axis_tiles(length, width, overlap=OVERLAP):
    """Return half-open tiles with the requested overlap between neighbors."""
    if width <= overlap:
        raise ValueError("Tile width must exceed the overlap")
    tiles = []
    for start in range(0, length, width - overlap):
        stop = min(start + width, length)
        tiles.append((start, stop))
        if stop == length:
            break
    return tiles


def axis_weights(start, stop, length, fade=FADE):
    # A half-sample shift keeps every included voxel strictly positive.
    phase = (np.arange(fade, dtype=np.float32) + 0.5) / fade
    ramp = 0.5 - 0.5 * np.cos(np.pi * phase)
    weights = np.ones(stop - start, dtype=np.float32)
    if start > 0:
        weights[:fade] *= ramp
    if stop < length:
        weights[-fade:] *= ramp[::-1]
    return weights


def tile_plan(shape, width, *, overlap=OVERLAP, fade=FADE):
    axes = [axis_tiles(n, width, overlap) for n in shape]
    for bounds in product(*axes):
        region = tuple(slice(start, stop) for start, stop in bounds)
        z, y, x = (axis_weights(start, stop, length, fade)
                   for (start, stop), length in zip(bounds, shape))
        yield region, z[:, None, None] * y[None, :, None] * x[None, None, :]


def context_window(ct, core, window_size, core_size=CUBE):
    """Read a CT halo around the trained output core, padding at crop edges."""
    halo = (window_size - core_size) // 2
    context = tuple(slice(max(0, sl.start - halo), min(n, sl.stop + halo))
                    for sl, n in zip(core, ct.shape))
    pad, inner = [], []
    for center, full in zip(core, context):
        length = center.stop - center.start
        extra_left = (core_size - length) // 2
        extra_right = core_size - length - extra_left
        pad.append((extra_left + halo - (center.start - full.start),
                    extra_right + halo - (full.stop - center.stop)))
        inner.append(slice(extra_left + halo, extra_left + halo + length))
    window = ct[context]
    if any(left or right for left, right in pad):
        window = np.pad(window, pad, mode="edge")
    return window, tuple(inner)


@torch.inference_mode()
def predict_window(ct, model, spacing, *, normalization="zscore", ink_logit_shift=0.0, tta=False):
    """Return calibrated logits, averaging aligned probabilities for four XY views."""
    features = ct_features(ct, model.input_channels, normalization)
    views = ((0, ()), (1, ()), (0, (-1,)), (0, (-2,))) if tta else ((0, ()),)
    total = {}
    for turns, flips in views:
        view = features.rot90(turns, (-2, -1)) if turns else features
        if flips:
            view = view.flip(flips)
        with mixed_precision(ct.device):
            outputs = model(view, spacing)
        for head, values in outputs.items():
            logits = values.float()
            if head == "ink_logits":
                logits = logits - ink_logit_shift
            if not tta:
                total[head] = logits
                continue
            if flips:
                logits = logits.flip(flips)
            if turns:
                logits = logits.rot90(-turns, (-2, -1))
            probability = logits.sigmoid()
            if head in total:
                total[head] += probability
            else:
                total[head] = probability
    if tta:
        return {head: (probability / len(views)).logit(eps=1e-7) for head, probability in total.items()}
    return total


@torch.inference_mode()
def sliding_windows(ct, model, device, voxel_um, *, window_size=CUBE,
                    ct_normalization="unit", ink_logit_shift=0.0, heads=HEADS, tta=False):
    probabilities = [np.zeros(ct.shape, dtype=np.float32) for _ in heads]
    coverage = np.zeros_like(probabilities[0])
    spacing = torch.tensor([voxel_um], device=device)
    direct = ct_normalization == "zscore" and ct.shape == (window_size,) * 3
    whole = (slice(None),) * 3
    v8 = model.input_channels == 18
    core_size = window_size if v8 else CUBE
    overlap, fade = (V8_OVERLAP, V8_OVERLAP) if v8 else (OVERLAP, FADE)
    plan = ((whole, 1.0),) if direct else tile_plan(ct.shape, core_size, overlap=overlap, fade=fade)
    for region, weight in plan:
        window, inner = (ct, whole) if direct else context_window(ct, region, window_size, core_size)
        tensor = torch.from_numpy(window).to(device)[None, None]
        predictions = predict_window(tensor, model, spacing, normalization=ct_normalization,
                                     ink_logit_shift=ink_logit_shift, tta=tta)
        for head, volume in zip(heads, probabilities):
            prob = predictions[f"{head}_logits"][0, 0][inner].sigmoid().cpu().numpy()
            volume[region] += prob * weight
        coverage[region] += weight
    if coverage.min() <= 0:
        raise RuntimeError("Uncovered voxel in Hann window blend")
    for volume in probabilities:
        volume /= coverage
    return probabilities


def tiled_inference(reader, low, high, model, device, factor, pitch, destination, **window_config):
    window_size = window_config.get("window_size", CUBE)
    shape = tuple(((high - low + factor - 1) // factor)[::-1].tolist())
    tile_width = int(MAX_SIDE_UM // (pitch * factor))
    if tile_width < window_size:
        raise ValueError("The inference window exceeds the physical tile limit")
    overlap = V8_OVERLAP if model.input_channels == 18 else OVERLAP
    fade = V8_OVERLAP if overlap == V8_OVERLAP else FADE
    tiles = [axis_tiles(n, tile_width, overlap) for n in shape]
    count = int(np.prod([len(axis) for axis in tiles]))
    heads = window_config.get("heads", HEADS)
    paths = [destination / f".{name}.f32" for name in (*heads, "coverage")]
    *volumes, coverage = (np.memmap(path, dtype=np.float32, mode="w+", shape=shape) for path in paths)
    for index, (region, weight) in enumerate(tile_plan(shape, tile_width, overlap=overlap, fade=fade), 1):
        start, stop = (np.array([getattr(sl, prop) for sl in region[::-1]])
                       for prop in ("start", "stop"))
        native_low = low + start * factor
        native_high = np.minimum(low + stop * factor, high)
        ct = reader.read(native_low, native_high)
        # A partial decimation bin uses only samples within the requested crop.
        if factor > 1:
            pad = tuple((0, -n % factor) for n in ct.shape)
            if any(right for _, right in pad):
                ct = np.pad(ct, pad, mode="edge")
            ct = box_average(ct, factor)
        for accumulator, prediction in zip(
            volumes, sliding_windows(ct, model, device, pitch * factor, **window_config)
        ):
            accumulator[region] += prediction * weight
        coverage[region] += weight
        print(f"Processed tile {index}/{count}", flush=True)
    # Limit the normalization working set even for larger Z ranges.
    minimum = float("inf")
    for z in range(shape[0]):
        minimum = min(minimum, float(coverage[z].min()))
        if minimum <= 0:
            raise RuntimeError("Uncovered voxel in Hann tile blend")
        for volume in volumes:
            volume[z] /= coverage[z]
    return volumes, minimum, tiles, paths


def load_checkpoint(checkpoint, device):
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("GPU inference requires a PyTorch accelerator with bfloat16 support")
    torch.set_num_threads(2)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = dict(state["model_config"])
    if state["version"] == 1:
        config["architecture"] = "residual"
    elif state["version"] not in (2, 5, 6, 7, 8):
        raise ValueError("Unsupported volumetric ink checkpoint")
    if state.get("window_size", CUBE) not in INFERENCE_WINDOWS:
        raise ValueError("Unsupported checkpoint inference window")
    if state["version"] == 8:
        from tools.train_3d_ink_v5 import NormalProfileInkUNet3D

        model = NormalProfileInkUNet3D(**config).to(device)
    else:
        model = InkUNet3D(**config).to(device)
    if state["version"] in (5, 6, 7, 8):
        if state["ct_normalization"] != "zscore" or state["window_size"] != 128:
            raise ValueError("Unsupported reviewed checkpoint normalization or inference window")
        if state["version"] == 6 and model.input_channels != 3:
            raise ValueError("The v6 checkpoint must use three CT channels")
        if state["version"] == 8 and model.input_channels != 18:
            raise ValueError("The v8 checkpoint must use 18 normal-profile features")
        model.to(memory_format=torch.channels_last_3d)
    model.load_state_dict(state["model"])
    return model.eval(), state


def predict_crop(scan, low, high, checkpoint, device, output, *, expected_manifest=None, tta=False):
    low = np.asarray(low, dtype=int)
    high = np.asarray(high, dtype=int)
    if np.any(low < 0) or np.any(high <= low):
        raise ValueError("Expected nonnegative native XYZ bounds with positive lengths")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    model, state = load_checkpoint(checkpoint, device)
    if expected_manifest is not None and state["manifest_sha256"] != expected_manifest:
        raise ValueError(f"Checkpoint and evaluation dataset manifest differ: {checkpoint}")
    pitch = native_pitch_um(scan)
    factor = ct_factor(pitch)
    window_config = dict(window_size=state.get("window_size", CUBE),
                         ct_normalization=state.get("ct_normalization", "unit"),
                         ink_logit_shift=state.get("ink_logit_shift", 0.0),
                         heads=HEADS if model.sheet is not None else ("ink",), tta=tta)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".inference-") as temporary:
        destination = Path(temporary) / "prediction"
        destination.mkdir()
        reader = open_native_ct({"scan": scan, "offline": True})
        try:
            reader.chunk_ranges(low[::-1], high[::-1])
            volumes, coverage, tiles, scratch = tiled_inference(
                reader, low, high, model, device, factor, pitch, Path(temporary), **window_config
            )
            if reader.downloaded:
                raise RuntimeError("Offline CT reader downloaded chunks")
        finally:
            reader.close()
        v8 = state["version"] == 8
        metadata = dict(axes="ZYX", scan=scan, low_xyz=low.tolist(), high_xyz=high.tolist(),
                        first_center_xyz=(low + (factor - 1) / 2).tolist(),
                        native_grid_step=factor, voxel_um=round(pitch * factor, 6),
                        checkpoint=str(checkpoint.resolve()), epoch=state["epoch"],
                        manifest_sha256=state["manifest_sha256"], offline=True,
                        max_tile_side_um=MAX_SIDE_UM, tile_ranges_zyx=tiles,
                        overlap_voxels=V8_OVERLAP if v8 else OVERLAP,
                        **window_config, output_core_size=window_config["window_size"] if v8 else CUBE,
                        hann_fade_voxels=V8_OVERLAP if v8 else FADE, min_tile_weight=coverage)
        for name, volume in zip(window_config["heads"], volumes):
            path = destination / f"{name}_probability_3d.tif"
            mapped = tifffile.memmap(path, shape=volume.shape, dtype=np.float32,
                                     bigtiff=volume.nbytes >= 2**32 - 2**25,
                                     photometric="minisblack", metadata=metadata)
            for z in range(volume.shape[0]):
                mapped[z] = volume[z]
            mapped.flush()
            del mapped
        Image.fromarray(np.rint(255 * volumes[0].max(axis=0)).astype(np.uint8)).save(
            destination / "ink_max_projection.png")
        atomic_json(destination / "crop.json", metadata)
        shape = volumes[0].shape
        del volumes, volume
        for path in scratch:
            path.unlink()
        destination.rename(output)
    print(f"Wrote ZYX {shape} probabilities to {output}", flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", required=True, choices=available_scans())
    parser.add_argument("--low-xyz", nargs=3, type=int, required=True)
    parser.add_argument("--high-xyz", nargs=3, type=int, required=True, help="Exclusive bounds")
    from tools.train_3d_ink_v5 import CHECKPOINTS as V5_CHECKPOINTS

    parser.add_argument("--checkpoint", type=Path, default=V5_CHECKPOINTS / "calibrated.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--tta", action="store_true", help="Average four XY rotation and flip views")
    args = parser.parse_args()
    predict_crop(args.scan, args.low_xyz, args.high_xyz, args.checkpoint,
                 torch.device(args.device), args.output, tta=args.tta)


if __name__ == "__main__":
    main()
