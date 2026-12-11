"""Predict ZYX ink and sheet probabilities from a bounded, cached raw CT crop."""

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
from tools.train_3d_ink import CHECKPOINTS, InkUNet3D, mixed_precision

MAX_SIDE_UM = 2500
STRIDE = 64


def window_starts(length):
    last = max(0, length - CUBE)
    return sorted(set([*range(0, last, STRIDE), last]))


@torch.inference_mode()
def sliding_windows(reader, low, high, model, device, factor, voxel_um):
    shape = tuple((high - low + factor - 1) // factor)[::-1]
    ink = np.zeros(shape, dtype=np.float32)
    sheet = np.zeros_like(ink)
    coverage = np.zeros_like(ink)
    taper = np.maximum(np.hanning(CUBE).astype(np.float32), 0.05)
    weights = taper[:, None, None] * taper[None, :, None] * taper[None, None, :]
    spacing = torch.tensor([voxel_um], device=device)
    windows = [window_starts(n) for n in shape]
    for index, start in enumerate(product(*windows), 1):
        end = tuple(min(a + CUBE, n) for a, n in zip(start, shape))
        lengths = tuple(b - a for a, b in zip(start, end))
        native_low = low + np.array(start[::-1]) * factor
        native_high = np.minimum(low + np.array(end[::-1]) * factor, high)
        ct = reader.read(native_low, native_high)
        # A partial final decimation bin uses only in-crop samples.
        pad = tuple((0, -n % factor) for n in ct.shape)
        if any(right for _, right in pad):
            ct = np.pad(ct, pad, mode="edge")
        ct = box_average(ct, factor)
        pad = tuple(((CUBE - n) // 2, (CUBE - n + 1) // 2) for n in lengths)
        if any(left or right for left, right in pad):
            ct = np.pad(ct, pad, mode="edge")
        tensor = torch.from_numpy(ct).to(device=device, dtype=torch.float32)[None, None] / 255
        inner = tuple(slice(left, left + n) for (left, _), n in zip(pad, lengths))
        region = tuple(slice(a, b) for a, b in zip(start, end))
        with mixed_precision(device):
            predictions = model(tensor, spacing)
        window_weight = weights[inner]
        for name, volume in (("ink_logits", ink), ("sheet_logits", sheet)):
            prob = predictions[name][0, 0][inner].float().sigmoid().cpu().numpy()
            volume[region] += prob * window_weight
        coverage[region] += window_weight
        if index == 1 or index % 25 == 0:
            print(f"Processed {index}/{np.prod([len(axis) for axis in windows])} windows", flush=True)
    ink /= coverage
    sheet /= coverage
    return ink, sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", required=True, choices=available_scans())
    parser.add_argument("--low-xyz", nargs=3, type=int, required=True)
    parser.add_argument("--high-xyz", nargs=3, type=int, required=True, help="Exclusive bounds")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS / "best.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    low, high = np.array(args.low_xyz), np.array(args.high_xyz)
    pitch = native_pitch_um(args.scan)
    if np.any(high <= low) or np.any((high - low) * pitch > MAX_SIDE_UM):
        parser.error("Each crop side must be greater than zero and at most 2.5 mm")
    if args.output.exists():
        parser.error("Choose a new output directory")
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("GPU inference requires a PyTorch accelerator with bfloat16 support")
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["version"] != 1:
        raise ValueError("Unsupported volumetric ink checkpoint")
    model = InkUNet3D(**state["model_config"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    factor = ct_factor(pitch)
    reader = open_native_ct({"scan": args.scan, "offline": True})
    try:
        reader.chunk_ranges(low[::-1], high[::-1])
        ink, sheet = sliding_windows(reader, low, high, model, device, factor, pitch * factor)
        if reader.downloaded:
            raise RuntimeError("Offline CT reader downloaded chunks")
    finally:
        reader.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".inference-") as temporary:
        destination = Path(temporary) / "prediction"
        destination.mkdir()
        metadata = dict(axes="ZYX", scan=args.scan, low_xyz=low.tolist(), high_xyz=high.tolist(),
                        first_center_xyz=(low + (factor - 1) / 2).tolist(),
                        native_grid_step=factor, voxel_um=round(pitch * factor, 6),
                        checkpoint=str(args.checkpoint.resolve()), epoch=state["epoch"],
                        manifest_sha256=state["manifest_sha256"], offline=True)
        for name, volume in (("ink", ink), ("sheet", sheet)):
            tifffile.imwrite(destination / f"{name}_probability_3d.tif", volume,
                             photometric="minisblack", metadata=metadata)
        Image.fromarray(np.rint(255 * ink.max(axis=0)).astype(np.uint8)).save(
            destination / "ink_max_projection.png")
        atomic_json(destination / "crop.json", metadata)
        destination.rename(args.output)
    print(f"Wrote ZYX {ink.shape} probabilities to {args.output}", flush=True)


if __name__ == "__main__":
    main()
