"""Recto-aligned GPU normal stacks and sliding local checkpoint inference."""


import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.special import expit

from run_pipeline import (
    ASSEMBLY_UV_PITCH,
    PYTHON,
    ROOT,
    atomic_json,
    check,
    configuration,
    ensure_environment,
    environment,
    module,
    library,
    ptr,
)


SLIDES = tuple(range(-3, 4))
MODEL_OFFSETS = np.arange(-31, 31)
SLIDING_OFFSETS = np.arange(-34, 34)
RECTO_DROP_EPSILON = 1e-9
SURFACE_DEPTH = 65
TILE_SIZE = 256
TILE_STRIDE = 128
TTA_TRANSFORMS = ((0, False), (1, False), (0, True), (1, True))
BACKGROUND_SIGMA = 48


def cpu_assembly_tile(ct, xyz, normals, mask):
    """SciPy reference for the three fused stacks, including recto offsets."""
    points, directions = xyz[mask], normals[mask]

    def sample(depth):
        coordinates = points[None, :, :] + depth[..., None] * directions[None, :, :]
        return ndi.map_coordinates(
            ct, coordinates[..., ::-1].transpose(2, 0, 1), order=1,
            prefilter=False, output=np.float64, cval=np.nan,
        )

    stacks = [sample(np.arange(-32, 33)[:, None])]
    for side in (-1, 1):
        profile = sample(side * (np.arange(22)[:, None] - 2) * 0.25)
        drops = profile[:-4] - profile[4:]
        search = np.where(np.isfinite(drops[1:17]), drops[1:17], -np.inf)
        peak = search.max(axis=0)
        # Keep the first of numerically tied candidates, as in the HIP sampler.
        best = 1 + (search >= peak - RECTO_DROP_EPSILON).argmax(axis=0)
        ix = np.arange(len(best))
        strength = drops[best, ix]
        left, right = drops[best - 1, ix], drops[best + 1, ix]
        curvature = left - 2 * strength + right
        refinement = np.divide(0.5 * (left - right), curvature, out=np.zeros_like(curvature),
                               where=curvature < -1e-6)
        center = np.where(peak > RECTO_DROP_EPSILON,
                          side * 0.25 * (best + refinement.clip(-0.5, 0.5)), 0)
        stacks.append(sample(SLIDING_OFFSETS[:, None] + center))
    return np.concatenate(stacks)


def sample_assembly(folder, reader, xyz, normal, valid, geometry):
    paths, stacks = [], []
    if folder is not None:
        paths = [folder / name for name in
                 (".unshifted.tif", "reverse_recto_depth68.tif", "forward_recto_depth68.tif")]
        stacks = [tifffile.memmap(path, shape=(depth, *valid.shape), dtype=np.uint8,
                                 bigtiff=True, photometric="minisblack")
                  for path, depth in zip(paths, (65, 68, 68))]
    lib = library("libhip_surface_sampler.so")
    p = C.c_void_p
    lib.assembly_sampler_create.argtypes = [C.POINTER(p)]
    lib.assembly_sampler_destroy.argtypes = [p]
    lib.assembly_sampler_destroy.restype = None
    lib.assembly_sample_tile.argtypes = [p, p] + [C.c_int] * 3 + [p] * 3 + [C.c_int, p, p]
    handle = p()
    inference = np.zeros_like(valid) if folder is not None else None
    benchmark = dict(tiles=0, valid_pixels=0, cpu_seconds=0.0, hip_seconds=0.0)
    try:
        check(lib.assembly_sampler_create(C.byref(handle)))
        tiles = geometry.sampling_tiles(reader, xyz, normal, valid, -39, 38)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ct-assembly-tiles") as prefetch:
            pending = prefetch.submit(next, tiles, None)
            while (tile := pending.result()) is not None:
                pending = prefetch.submit(next, tiles, None)
                sl, ct, points, normals, mask = tile
                pixels = mask.size
                result = np.empty((201, *mask.shape), np.uint8)
                missing = np.empty(mask.shape, np.uint32)
                start = perf_counter()
                check(lib.assembly_sample_tile(
                    handle, ptr(ct), *ct.shape, ptr(points), ptr(normals), ptr(mask), pixels,
                    ptr(result), ptr(missing),
                ))
                hip_seconds = perf_counter() - start
                active = mask.view(bool)
                if benchmark["tiles"] < 8 and np.count_nonzero(active) >= 128:
                    start = perf_counter()
                    reference = cpu_assembly_tile(ct, points, normals, active)
                    benchmark["cpu_seconds"] += perf_counter() - start
                    benchmark["hip_seconds"] += hip_seconds
                    benchmark["tiles"] += 1
                    benchmark["valid_pixels"] += int(active.sum())
                    rounded = np.nan_to_num(reference + 0.5).astype(np.uint8)
                    # The CPU and HIP may round opposite ways at an exact half-step.
                    np.testing.assert_allclose(result[:, active].astype(np.int16), rounded, atol=1, rtol=0)
                if folder is None:
                    if benchmark["tiles"] == 8:
                        break
                    continue
                current = active.copy()
                for bit, stack, source in zip((1, 2, 4), stacks, (result[:65], result[65:133], result[133:])):
                    current &= (missing & bit) == 0
                    source[:, ~current] = 0
                    stack[(slice(None), *sl)] = source
                inference[sl] = current
    finally:
        lib.assembly_sampler_destroy(handle)
    if folder is not None:
        volume = folder / "surface_volume"
        volume.mkdir(exist_ok=True)
        for i, layer in enumerate(stacks[0]):
            tifffile.imwrite(volume / f"{i:02d}.tif", layer)
        tifffile.imwrite(folder / "fibers7.tif", stacks[0][29:36])
        for stack in stacks:
            stack.flush()
        paths[0].unlink()
    if benchmark["tiles"]:
        benchmark["speedup"] = benchmark["cpu_seconds"] / benchmark["hip_seconds"]
    return inference, benchmark


def sample_worker(out, folder, assembly):
    cfg = configuration(out)
    if not assembly:
        certificate = json.loads((folder / "geometry_certificate.json").read_text())
        if not certificate["certified"]:
            raise RuntimeError(f"Refusing uncertified surface {folder.name}")
    geometry = module("02_grow_vertical")
    reader = module("01_stream_and_seed").NativeCT(offline=cfg["offline"])
    xyz = np.load(folder / "xyz.npy", mmap_mode="r")
    normal = np.load(folder / "normals.npy", mmap_mode="r")
    valid = np.load(folder / "valid.npy")
    benchmark = None
    if assembly:
        valid, benchmark = sample_assembly(folder, reader, xyz, normal, valid, geometry)
    else:
        stack, coverage = geometry.sample_points(reader, xyz, normal, valid, MODEL_OFFSETS)
        valid &= coverage
        stack[:, ~valid] = 0
        tifffile.imwrite(folder / "depth62.tif", stack)
        tifffile.imwrite(folder / "fibers7.tif", stack[28:35])
        del stack
        for name, side in (("reverse", -1), ("forward", 1)):
            stack = tifffile.memmap(
                folder / f"{name}_recto_depth68.tif",
                shape=(len(SLIDING_OFFSETS), *valid.shape), dtype=np.uint8,
                bigtiff=True, photometric="minisblack",
            )
            _, coverage = geometry.sample_points(
                reader, xyz, normal, valid, SLIDING_OFFSETS, side=side, stack=stack,
            )
            valid &= coverage
            stack.flush()
    if not valid.any():
        raise RuntimeError(f"{folder.name}: full sliding-stack CT coverage is empty")
    np.save(folder / "inference_valid.npy", valid)
    atomic_json(
        folder / "sampling_report.json",
        dict(
            device="HIP GPU fused trilinear" if assembly else "HIP GPU trilinear",
            benchmark=benchmark,
            recto_faces={"reverse": -1, "forward": 1},
            recto_search="outward CT density drop with quarter-voxel sampling and quadratic peak refinement",
            texture_offsets=SLIDES,
            model_offsets=MODEL_OFFSETS.tolist(),
            sliding_offsets=SLIDES,
            valid_pixels=int(valid.sum()),
        ),
    )


def tile_starts(size):
    last = max(0, size - TILE_SIZE)
    return sorted({*range(0, last + 1, TILE_STRIDE), last})


def surface_tiles(valid):
    h, w = valid.shape
    tiles = [
        (y, x) for y in tile_starts(h) for x in tile_starts(w)
        if valid[y:y + TILE_SIZE, x:x + TILE_SIZE].any()
    ]
    hann = np.hanning(TILE_SIZE)
    window = np.maximum(np.outer(hann, hann), 1e-4).astype(np.float32)
    return tiles, window


def percentile_image(values, valid):
    """Display p2..p98 over valid pixels; leave saved probabilities untouched."""
    low, high = np.percentile(values[valid], [2, 98])
    image = np.zeros(valid.shape, np.uint8)
    image[valid] = np.rint(
        np.clip((values[valid] - low) / max(float(high - low), 1e-8), 0, 1) * 255
    ).astype(np.uint8)
    return image, [float(low), float(high)]


def masked_clahe(values, valid, clip_limit=2.0, tiles=8):
    """Equalize local uint8 histograms and interpolate their transfer curves."""
    h, w = valid.shape
    rows, cols = (np.linspace(0, size, min(size, tiles) + 1, dtype=int)
                  for size in (h, w))
    luts = np.zeros((len(rows) - 1, len(cols) - 1, 256), np.float32)
    occupied = np.zeros(luts.shape[:2], bool)
    levels = np.arange(256)
    for y, (top, bottom) in enumerate(zip(rows, rows[1:])):
        for x, (left, right) in enumerate(zip(cols, cols[1:])):
            tile = np.s_[top:bottom, left:right]
            pixels = values[tile][valid[tile]]
            if not pixels.size:
                continue
            occupied[y, x] = True
            histogram = np.bincount(pixels, minlength=256)
            limit = max(1, int(clip_limit * pixels.size / 256))
            clipped = np.minimum(histogram, limit)
            batch, remainder = divmod(int((histogram - clipped).sum()), 256)
            clipped += batch
            if remainder:
                clipped[levels[::256 // remainder][:remainder]] += 1
            luts[y, x] = np.cumsum(clipped) * (255 / pixels.size)
    image = np.zeros_like(values)
    if not occupied.any():
        return image
    # Empty tiles borrow a transfer curve made entirely from valid pixels.
    nearest = ndi.distance_transform_edt(~occupied, return_distances=False, return_indices=True)
    luts = luts[tuple(nearest)]

    def interpolation(bounds, size):
        centers = (bounds[:-1] + bounds[1:] - 1) / 2
        t = np.interp(np.arange(size), centers, np.arange(len(centers)))
        low = t.astype(np.intp)
        return low, np.minimum(low + 1, len(centers) - 1), t - low

    y0, y1, dy = interpolation(rows, h)
    x0, x1, dx = interpolation(cols, w)
    for y in range(h):
        x = np.flatnonzero(valid[y])
        p = values[y, x]
        top = luts[y0[y], x0[x], p] * (1 - dx[x]) + luts[y0[y], x1[x], p] * dx[x]
        bottom = luts[y1[y], x0[x], p] * (1 - dx[x]) + luts[y1[y], x1[x], p] * dx[x]
        image[y, x] = np.rint(top * (1 - dy[y]) + bottom * dy[y]).astype(np.uint8)
    return image


def infer_slide(stack, valid, nearest, tiles, window, shift, reverse, model, torch, functional):
    h, w = valid.shape
    accumulated = np.zeros((max(256, h), max(256, w)), np.float32)
    weights = np.zeros_like(accumulated)
    depth = stack[shift + 3:shift + 65]
    if reverse:
        depth = depth[::-1]
    for y, x in tiles:
        # Repeat edge pixels when the original chart is smaller than a tile.
        rows = np.minimum(np.arange(y, y + 256), h - 1)
        cols = np.minimum(np.arange(x, x + 256), w - 1)
        iy, ix = nearest[:, rows[:, None], cols[None, :]]
        data = np.clip(depth[:, iy, ix].astype(np.float32), 0, 200) / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(data))[None, None].to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tensor).logits.float()
            if logits.ndim != 4 or logits.shape[:2] != (1, 1):
                raise ValueError(f"Unexpected checkpoint output: {logits.shape}")
            probability = functional.interpolate(
                logits, size=(256, 256), mode="bilinear", align_corners=False,
            ).sigmoid()[0, 0].cpu().numpy()
        accumulated[y:y + 256, x:x + 256] += probability * window
        weights[y:y + 256, x:x + 256] += window
    if (weights[:h, :w][valid] <= 0).any():
        raise RuntimeError("Tiling left uncovered valid pixels")
    probability = accumulated[:h, :w] / np.maximum(weights[:h, :w], 1e-8)
    if not np.isfinite(probability[valid]).all():
        raise RuntimeError("Model returned nonfinite probabilities")
    probability[~valid] = 0
    return probability


def local_sharpness(probability, nearest, support):
    context = probability[nearest[0], nearest[1]]
    laplacian = np.abs(ndi.gaussian_laplace(context, 1.0))
    return ndi.gaussian_filter(laplacian, 2.0) / support


def load_surface_volume(folder):
    paths = [folder / "surface_volume" / f"{i:02d}.tif" for i in range(SURFACE_DEPTH)]
    stack = np.stack([tifffile.imread(path) for path in paths])
    if stack.ndim != 3 or stack.dtype != np.uint8:
        raise ValueError("Expected 65 matching 2-D uint8 surface TIFFs")
    valid = np.any(stack != 0, axis=0)
    for name in ("valid.npy", "inference_valid.npy"):
        path = folder / name
        if path.is_file():
            mask = np.load(path)
            if mask.shape != valid.shape:
                raise ValueError(f"{name} does not match the surface TIFF dimensions")
            valid &= mask.astype(bool)
    if not valid.any():
        raise ValueError("The surface volume has no valid pixels")
    return stack, valid


def normalized_tile(depth, valid):
    """Normalize across the selected depth and valid UV pixels in one tile."""
    h, w = valid.shape
    tile = np.zeros((len(depth), TILE_SIZE, TILE_SIZE), np.float32)
    samples = depth[:, valid].astype(np.float32)
    mean = samples.mean(dtype=np.float64)
    deviation = samples.std(dtype=np.float64)
    interior = tile[:, :h, :w]
    interior[:, valid] = (samples - mean) / max(deviation, 1e-6)
    return tile


def dihedral_logits(tile, model, torch, functional):
    total = None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for rotation, flip in TTA_TRANSFORMS:
            transformed = tile.rot90(rotation, (-2, -1))
            if flip:
                transformed = transformed.flip((-1,))
            logits = model(transformed.contiguous()).logits.float()
            if logits.ndim != 4 or logits.shape[:2] != (1, 1):
                raise ValueError(f"Unexpected checkpoint output: {logits.shape}")
            if flip:
                logits = logits.flip((-1,))
            logits = logits.rot90(-rotation, (-2, -1))
            total = logits if total is None else total + logits
        return functional.interpolate(
            total / len(TTA_TRANSFORMS), size=(TILE_SIZE, TILE_SIZE),
            mode="bilinear", align_corners=False,
        )[0, 0].cpu().numpy()


def infer_assembly(folder, model, torch, functional):
    start = perf_counter()
    stack, valid = load_surface_volume(folder)
    stem = next(
        layer for layer in model.modules()
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Conv3d))
    )
    volumetric = isinstance(stem, torch.nn.Conv3d)
    depth = model.config.input_depth if volumetric else stem.in_channels
    if not 1 <= depth <= SURFACE_DEPTH or (volumetric and stem.in_channels != 1):
        raise ValueError(f"Unsupported checkpoint input: {stem.in_channels} channels, depth {depth}")
    if getattr(model.config, "input_size", TILE_SIZE) != TILE_SIZE:
        raise ValueError(f"Expected a checkpoint with {TILE_SIZE}-pixel input tiles")
    # For even depths, retain the extra sample on the negative-offset side.
    first = SURFACE_DEPTH // 2 - depth // 2
    layers = stack[first:first + depth]
    tiles, window = surface_tiles(valid)
    accumulated = np.zeros(valid.shape, np.float32)
    weights = np.zeros_like(accumulated)
    print(f"{folder.name}: TIFF layers {first:02d}..{first + depth - 1:02d}, "
          f"{len(tiles)} tiles, {len(TTA_TRANSFORMS)} TTA views", flush=True)
    inference_start = perf_counter()
    for i, (y, x) in enumerate(tiles, start=1):
        region = np.s_[y:y + TILE_SIZE, x:x + TILE_SIZE]
        mask = valid[region]
        h, w = mask.shape
        tile = torch.from_numpy(normalized_tile(layers[(slice(None), *region)], mask))[None]
        if volumetric:
            tile = tile.unsqueeze(1)
        logits = dihedral_logits(tile.to("cuda"), model, torch, functional)
        blend = window[:h, :w]
        accumulated[region] += logits[:h, :w] * blend
        weights[region] += blend
        if i % 16 == 0 or i == len(tiles):
            print(f"{folder.name}: inferred {i}/{len(tiles)} tiles", flush=True)
    inference_seconds = perf_counter() - inference_start
    if (weights[valid] <= 0).any() or not np.isfinite(accumulated[valid]).all():
        raise RuntimeError("Uncovered valid pixels or nonfinite ink logits")
    probability = np.zeros_like(accumulated)
    probability[valid] = expit(accumulated[valid] / weights[valid])
    support = ndi.gaussian_filter(valid.astype(np.float32), BACKGROUND_SIGMA)
    background = ndi.gaussian_filter(probability, BACKGROUND_SIGMA)
    residual = np.zeros_like(probability)
    residual[valid] = probability[valid] - background[valid] / support[valid]

    center = SURFACE_DEPTH // 2
    texture = masked_clahe(stack[center - 3:center + 4].max(axis=0), valid)
    raw_panel, probability_range = percentile_image(probability, valid)
    high_pass, residual_range = percentile_image(residual, valid)
    sharpened = masked_clahe(high_pass, valid)
    tifffile.imwrite(folder / "tta_probability.tif", probability)
    tifffile.imwrite(folder / "high_pass_residual.tif", residual)
    image = folder / "three_panel.png"
    if not cv2.imwrite(str(image), np.concatenate([texture, raw_panel, sharpened], axis=1)):
        raise OSError("PNG export failed")
    device = torch.cuda.get_device_properties(0)
    return dict(
        id=folder.name,
        input="surface_volume/00.tif..64.tif",
        uv_shape=list(valid.shape),
        checkpoint_input_channels=stem.in_channels,
        checkpoint_input_depth=depth,
        layer_indices=[first, first + depth - 1],
        tiles=len(tiles),
        model_evaluations=len(tiles) * len(TTA_TRANSFORMS),
        tta=[dict(rot90=k, horizontal_flip=flip) for k, flip in TTA_TRANSFORMS],
        normalization="valid-only z-score across depth and UV per tile; masked inputs zero",
        probability_fusion="inverse-transform and average TTA logits, Hann blend, then sigmoid",
        valid_pixels=int(valid.sum()),
        probability_mean=float(probability[valid].mean(dtype=np.float64)),
        probability_percentiles_p2_p98=probability_range,
        high_pass_sigma_uv_pixels=BACKGROUND_SIGMA,
        high_pass_percentiles_p2_p98=residual_range,
        high_pass_clahe=dict(clip_limit=2.0, tiles=[8, 8], valid_only=True),
        panel_order=["Recto texture (center seven-layer MIP, CLAHE)",
                     "TTA probability (p2–p98)", "High-pass ink residual (p2–p98, CLAHE)"],
        pixels_per_native_voxel=1 / ASSEMBLY_UV_PITCH,
        invalid_probability_zero=True,
        device=device.name,
        gpu_architecture=device.gcnArchName,
        rocm_version=torch.version.hip,
        inference_seconds=inference_seconds,
        elapsed_seconds=perf_counter() - start,
        probability=str((folder / "tta_probability.tif").resolve()),
        high_pass_residual=str((folder / "high_pass_residual.tif").resolve()),
        image=str(image.resolve()),
    )


def infer_surface(folder, model, torch, functional, *, uv_pitch=1):
    valid = np.load(folder / "inference_valid.npy")
    h, w = valid.shape
    nearest = ndi.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True,
    )
    tiles, window = surface_tiles(valid)
    support = np.maximum(ndi.gaussian_filter(valid.astype(np.float32), 2.0), 0.25)
    panels, ranges = [], []
    for reverse, name in ((True, "reverse"), (False, "forward")):
        stack = tifffile.memmap(folder / f"{name}_recto_depth68.tif", mode="r")
        if stack.shape != (68, h, w) or not valid.any():
            raise ValueError("Expected a nonempty 68-depth recto stack")
        # Reuse scratch on disk so seven probability maps do not have to fit in RAM.
        scratch = folder / ".sliding_probabilities.tif"
        probability = tifffile.memmap(
            scratch, shape=(len(SLIDES), h, w), dtype=np.float32, bigtiff=True,
        )
        sharpest = np.zeros(valid.shape, np.float32)
        try:
            for i, shift in enumerate(SLIDES):
                print(f"{folder.name}: {name} offset {shift:+d}, {len(tiles)} tiles", flush=True)
                probability[i] = infer_slide(
                    stack, valid, nearest, tiles, window, shift, reverse, model, torch, functional,
                )
                np.maximum(sharpest, local_sharpness(probability[i], nearest, support), out=sharpest)
            fused = np.zeros_like(sharpest)
            for layer in probability:
                sharpness = local_sharpness(layer, nearest, support)
                # Keep a floor on the weight so faint smooth predictions survive.
                weight = 0.75 + 0.25 * (sharpness + 1e-6) / (sharpest + 1e-6)
                np.maximum(fused, layer * weight, out=fused)
        finally:
            del probability
            scratch.unlink(missing_ok=True)
        tifffile.imwrite(folder / f"{name}_probability.tif", fused)
        display, limits = percentile_image(fused, valid)
        panels.append(display)
        ranges.append(limits)

    fibers = tifffile.imread(folder / "fibers7.tif")
    clahe = masked_clahe(fibers.max(axis=0), valid)
    if not cv2.imwrite(str(folder / "three_panel.png"), np.concatenate([clahe, *panels], axis=1)):
        raise OSError("PNG export failed")
    return dict(
        id=folder.name,
        tiles_reverse_forward=[len(tiles) * len(SLIDES)] * 2,
        valid_pixels=int(valid.sum()),
        panel_order=["1:1 CLAHE MIP[-3..+3]", "Fused Reverse [p2..p98]", "Fused Forward [p2..p98]"],
        percentile_ranges_reverse_forward=ranges,
        probability_fusion="local Gaussian-Laplacian sharpness-weighted maximum",
        sliding_offsets=SLIDES,
        pixels_per_native_voxel=1 / uv_pitch,
        invalid_probability_zero=True,
        image=str((folder / "three_panel.png").resolve()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-only", metavar="SHEET_ID", help=argparse.SUPPRESS)
    parser.add_argument("--assembly", type=Path, help="Infer directly from an existing stitched surface volume")
    args = parser.parse_args()
    if args.output_dir is None and (args.sample_only or not args.assembly):
        parser.error("--output-dir is required for sampling or patch inference")
    ensure_environment()
    out = args.output_dir.resolve() if args.output_dir else None
    if args.sample_only:
        folder = args.assembly or out / "surfaces" / args.sample_only
        sample_worker(out, folder, args.assembly is not None)
        return
    if args.assembly:
        folders = [args.assembly]
    else:
        report = json.loads((out / "03_report.json").read_text())
        folders = [out / "surfaces" / s["id"] for s in report["sheets"] if s["certified"]]
    if not folders:
        raise RuntimeError("No certified surfaces available")
    # Sampler subprocesses exit before the model loads.
    if not args.assembly:
        for folder in folders:
            argv = [PYTHON, str(Path(__file__).resolve()), "--output-dir", str(out),
                    "--sample-only", folder.name]
            subprocess.run(argv, env=environment(), check=True)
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
    infer = infer_assembly if args.assembly else infer_surface
    results = [infer(folder, model, torch, functional) for folder in folders]
    atomic_json(
        (args.assembly or out) / "04_report.json",
        dict(
            ct_only=True,
            checkpoint="checkpoints/1667_iter5",
            tile_size=TILE_SIZE,
            stride=TILE_STRIDE,
            blending="Hann",
            sheets=results,
        ),
    )
    print(f"Rendered {len(results)} certified surfaces", flush=True)


if __name__ == "__main__":
    main()
