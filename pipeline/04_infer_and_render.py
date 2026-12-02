"""GPU normal stacks, local 1667_iter5 inference, and unfiltered RAW panels.

The sampler worker loads custom HIP without Torch. The parent loads Torch only
for tiled inference. A seven-layer [-3,+3] stack preserves near-surface texture;
the checkpoint separately receives its original 62 native depths [-31,+30].
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import tifffile
from scipy import ndimage as ndi

from run_pipeline import (
    PYTHON,
    ROOT,
    atomic_json,
    configuration,
    ensure_environment,
    environment,
    module,
)


def sample_worker(out, name):
    cfg = configuration(out)
    folder = out / "surfaces" / name
    certificate = json.loads((folder / "geometry_certificate.json").read_text())
    if not certificate["certified"]:
        raise RuntimeError(f"Refusing uncertified surface {name}")
    geometry = module("02_grow_vertical")
    reader = module("01_stream_and_seed").NativeCT(offline=cfg["offline"])
    xyz = np.load(folder / "xyz.npy")
    normal = np.load(folder / "normals.npy")
    valid = np.load(folder / "valid.npy")
    # One GPU call family covers both stacks. No scipy CT interpolation exists.
    offsets = np.arange(-31, 31, dtype=float)
    stack, coverage = geometry.sample_points(reader, xyz, normal, valid, offsets)
    valid &= coverage
    if not valid.any():
        raise RuntimeError(f"{name}: full 62-depth CT coverage is empty")
    stack[:, ~valid] = 0
    tifffile.imwrite(folder / "depth62.tif", stack)
    tifffile.imwrite(folder / "fibers7.tif", stack[28:35])  # offsets -3,-2,...,+3
    np.save(folder / "inference_valid.npy", valid)
    atomic_json(
        folder / "sampling_report.json",
        dict(
            device="HIP GPU trilinear",
            cpu_fallback=False,
            texture_offsets=list(range(-3, 4)),
            model_offsets=list(range(-31, 31)),
            valid_pixels=int(valid.sum()),
        ),
    )


def tile_starts(size):
    return sorted(set([*range(0, size - 255, 128), size - 256]))


def percentile_image(values, valid):
    """Display p2..p98 over valid pixels; leave saved probabilities untouched."""
    low, high = np.percentile(values[valid], [2, 98])
    image = np.zeros(valid.shape, np.uint8)
    image[valid] = np.rint(
        np.clip((values[valid] - low) / max(float(high - low), 1e-8), 0, 1) * 255
    ).astype(np.uint8)
    return image, [float(low), float(high)]


def infer_surface(folder, model, torch, functional):
    stack = tifffile.imread(folder / "depth62.tif")
    valid = np.load(folder / "inference_valid.npy")
    if stack.shape != (62, *valid.shape) or not valid.any():
        raise ValueError("Expected a nonempty 62-depth surface stack")
    h, w = valid.shape
    ph, pw = max(256, h), max(256, w)
    # Nearest texture extends model context only, never geometry or exported masks.
    nearest = ndi.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    context = stack[:, nearest[0], nearest[1]]
    volume = np.pad(context, ((0, 0), (0, ph - h), (0, pw - w)), mode="edge")
    window = np.maximum(np.outer(np.hanning(256), np.hanning(256)), 1e-4).astype(
        np.float32
    )
    panels = []
    ranges = []
    counts = []
    for reverse in (True, False):
        accumulated = np.zeros((ph, pw), np.float32)
        weights = np.zeros_like(accumulated)
        count = 0
        for y in tile_starts(ph):
            for x in tile_starts(pw):
                # Tiles without original valid pixels contribute no output.
                if not valid[y : min(y + 256, h), x : min(x + 256, w)].any():
                    continue
                tile = volume[:, y : y + 256, x : x + 256]
                if reverse:
                    tile = tile[::-1]
                data = np.ascontiguousarray(
                    np.clip(tile.astype(np.float32), 0, 200) / 255.0
                )
                tensor = torch.from_numpy(data)[None, None].to("cuda")
                with torch.inference_mode(), torch.autocast(
                    "cuda", dtype=torch.bfloat16
                ):
                    logits = model(tensor).logits.float()
                    if logits.ndim != 4 or logits.shape[:2] != (1, 1):
                        raise ValueError(
                            f"Unexpected checkpoint output: {logits.shape}"
                        )
                    probability = (
                        functional.interpolate(
                            logits,
                            size=(256, 256),
                            mode="bilinear",
                            align_corners=False,
                        )
                        .sigmoid()[0, 0]
                        .cpu()
                        .numpy()
                    )
                accumulated[y : y + 256, x : x + 256] += probability * window
                weights[y : y + 256, x : x + 256] += window
                count += 1
        if (weights[:h, :w][valid] <= 0).any():
            raise RuntimeError("Tiling left uncovered valid pixels")
        probability = (accumulated / np.maximum(weights, 1e-8))[:h, :w]
        probability[~valid] = 0
        if not np.isfinite(probability).all():
            raise RuntimeError("Model returned nonfinite probabilities")
        label = "reverse" if reverse else "forward"
        tifffile.imwrite(folder / (label + "_probability.tif"), probability)
        display, limits = percentile_image(probability, valid)
        panels.append(display)
        ranges.append(limits)
        counts.append(count)
    fibers = tifffile.imread(folder / "fibers7.tif")
    # A single native depth keeps black air holes crisp; do not project/average.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
        fibers.max(axis=0)
    )  # -2 voxels
    clahe[~valid] = 0
    canvas = np.concatenate([clahe, *panels], axis=1)
    if not cv2.imwrite(str(folder / "three_panel.png"), canvas):
        raise OSError("PNG export failed")
    return dict(
        id=folder.name,
        tiles_reverse_forward=counts,
        valid_pixels=int(valid.sum()),
        panel_order=[
            "1:1 CLAHE (offset -2)",
            "RAW Reverse [p2..p98]",
            "RAW Forward [p2..p98]",
        ],
        raw_percentile_ranges_reverse_forward=ranges,
        probability_filtering="none",
        pixels_per_native_voxel=1,
        invalid_probability_zero=True,
        image=str((folder / "three_panel.png").resolve()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-only", metavar="SHEET_ID", help=argparse.SUPPRESS)
    args = parser.parse_args()
    ensure_environment()
    out = args.output_dir.resolve()
    if args.sample_only:
        sample_worker(out, args.sample_only)
        return
    report = json.loads((out / "03_report.json").read_text())
    names = [s["id"] for s in report["sheets"] if s["certified"]]
    if not names:
        raise RuntimeError("No certified surfaces available")
    # Sampling subprocesses exit before any model load, avoiding runtime overlap.
    for name in names:
        subprocess.run(
            [
                PYTHON,
                str(Path(__file__).resolve()),
                "--output-dir",
                str(out),
                "--sample-only",
                name,
            ],
            env=environment(),
            check=True,
        )
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModel

    if not torch.cuda.is_available():
        raise RuntimeError("ROCm Torch GPU is unavailable; CPU inference is disabled")
    torch.set_num_threads(2)
    checkpoint = ROOT / "checkpoints/1667_iter5"
    model = (
        AutoModel.from_pretrained(
            str(checkpoint), trust_remote_code=True, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    results = [
        infer_surface(out / "surfaces" / name, model, torch, functional)
        for name in names
    ]
    atomic_json(
        out / "04_report.json",
        dict(
            ct_only=True,
            checkpoint="checkpoints/1667_iter5",
            tile_size=256,
            stride=128,
            blending="Hann",
            sheets=results,
        ),
    )
    print(f"Rendered {len(results)} certified surfaces", flush=True)


if __name__ == "__main__":
    main()
