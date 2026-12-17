"""Recto-aligned GPU normal stacks and sliding local checkpoint inference."""


import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.special import expit

from benchmarks.presets import W074_CROP
from pipeline.common import (
    AIR_GAP_RIDGE_MAX, LEGACY_ASSEMBLY_UV_PITCH, atomic_json, configuration,
    ensure_environment, environment, python_executable,
)
from pipeline.ct import open_native_ct
from pipeline.geometry import sample_points
from pipeline.profiles import ROOT, assembly_pitch_voxels, is_coarse_scroll, resolve_profile

STAGE_CLI = ROOT / "pipeline/04_infer_and_render.py"


SLIDES = tuple(range(-3, 4))
MODEL_OFFSETS = np.arange(-31, 31)
SLIDING_OFFSETS = np.arange(-34, 34)
SURFACE_DEPTH = 65
PRODUCT_DEPTH = 41
TRACE_SHA256 = "812ffe2b42b3293974052ebbee60a0fe939ca2bfc3f03a517a0bc2e2339e5da2"
TRACE_URL = "https://github.com/Jashann/vesuvius-scrolling/releases/download/v1.0/v3B_best.pth"
TILE_SIZE = 256
TILE_STRIDE = 128
INK_COMPARISON_STRIDE = 160
TTA_TRANSFORMS = ((0, False), (1, False), (0, True), (1, True))
PRODUCT_RECTO_TILE = 256
PRODUCT_RECTO_STRIDE = 128
PRODUCT_RECTO_TTA = tuple((rotation, flip) for rotation in range(4) for flip in (False, True))
STUDIO_TILE_SIZE = 256
STUDIO_TILE_STRIDE = 128
STUDIO_DEPTH = 16
STUDIO_CHECKPOINT_SHA256 = "96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90"
BACKGROUND_SIGMA = 48
TILE_BATCH_SIZE = 8
INTACT_PERCENTILE = 35


def sample_assembly(folder, reader, xyz, normal, valid, normal_pitch_voxels):
    """Export a full UV grid with direct CT samples at each physical depth."""
    volume = folder / "surface_volume"
    volume.mkdir(exist_ok=True)
    scratch = folder / ".surface_stack.tif"
    stack = tifffile.memmap(scratch, shape=(SURFACE_DEPTH, *valid.shape),
                            dtype=np.uint8, bigtiff=True, photometric="minisblack")
    try:
        offsets = (np.arange(SURFACE_DEPTH) - SURFACE_DEPTH // 2) * normal_pitch_voxels
        _, coverage = sample_points(
            reader, xyz, normal, valid, offsets, stack=stack, partial=reader.offline,
        )
        invalid = ~coverage

        def write_layer(i):
            layer = stack[i]
            layer[invalid] = 0
            tifffile.imwrite(volume / f"{i:02d}.tif", layer)

        with ThreadPoolExecutor(max_workers=4) as workers:
            for _ in workers.map(write_layer, range(len(stack))):
                pass
        tifffile.imwrite(folder / "fibers7.tif", stack[29:36], photometric="minisblack")
    finally:
        del stack
        scratch.unlink(missing_ok=True)
    return coverage


def sample_worker(out, folder, assembly):
    cfg = configuration(out)
    if not assembly:
        certificate = json.loads((folder / "geometry_certificate.json").read_text())
        if not certificate["certified"]:
            raise RuntimeError(f"Refusing uncertified surface {folder.name}")
    reader = open_native_ct(cfg)
    xyz = np.load(folder / "xyz.npy", mmap_mode="r")
    normal = np.load(folder / "normals.npy", mmap_mode="r")
    valid = np.load(folder / "valid.npy")
    if assembly:
        normal_pitch_um = cfg["profile"]["ink"]["model_pitch_um"]
        normal_pitch_voxels = assembly_pitch_voxels(cfg)
        (folder / "sampling_report.json").unlink(missing_ok=True)
        valid = sample_assembly(folder, reader, xyz, normal, valid, normal_pitch_voxels)
    else:
        stack, coverage = sample_points(reader, xyz, normal, valid, MODEL_OFFSETS)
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
            _, coverage = sample_points(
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
            device="HIP GPU trilinear",
            **(dict(normal_pitch_um=normal_pitch_um, normal_pitch_voxels=normal_pitch_voxels,
                    surface_depth=SURFACE_DEPTH, uv_pitch_voxels=assembly_pitch_voxels(cfg))
               if assembly else dict(
                   recto_faces={"reverse": -1, "forward": 1},
                   recto_search="outward CT density drop with quarter-voxel sampling and quadratic peak refinement",
                   texture_offsets=SLIDES, model_offsets=MODEL_OFFSETS.tolist(), sliding_offsets=SLIDES,
               )),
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
    return tiles, hann_window(TILE_SIZE)


def hann_window(size):
    hann = np.hanning(size)
    # Keep positive weight along exposed borders and supplemental tiles.
    return np.maximum(np.outer(hann, hann), 1e-4).astype(np.float32)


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
    def prepare(position):
        y, x = position
        # Repeat edge pixels when the original chart is smaller than a tile.
        rows = np.minimum(np.arange(y, y + TILE_SIZE), h - 1)
        cols = np.minimum(np.arange(x, x + TILE_SIZE), w - 1)
        iy, ix = nearest[:, rows[:, None], cols[None, :]]
        return np.clip(depth[:, iy, ix].astype(np.float32), 0, 200) / 255.0

    def predict(batch):
        logits = model(batch.unsqueeze(1)).logits.float()
        if logits.ndim != 4 or logits.shape[:2] != (len(batch), 1):
            raise ValueError(f"Unexpected checkpoint output: {logits.shape}")
        return functional.interpolate(
            logits, size=(TILE_SIZE, TILE_SIZE), mode="bilinear", align_corners=False,
        ).sigmoid()[:, 0].cpu().numpy()

    for positions, maps in tile_batches(tiles, prepare, predict, torch):
        for (y, x), probability in zip(positions, maps):
            region = np.s_[y:y + TILE_SIZE, x:x + TILE_SIZE]
            accumulated[region] += probability * window
            weights[region] += window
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
    # Stage 5 writes uncompressed planes. Map them separately to avoid holding
    # both the full native stack and its resampled float copy in host RAM.
    stack = []
    for path in paths:
        try:
            layer = tifffile.memmap(path, mode="r")
        except ValueError:
            layer = tifffile.imread(path)
        stack.append(layer)
    shape = stack[0].shape
    if len(shape) != 2 or any(layer.shape != shape or layer.dtype != np.uint8 for layer in stack):
        raise ValueError("Expected 65 matching 2-D uint8 surface TIFFs")
    valid = np.ones(shape, bool)
    has_mask = False
    for name in ("valid.npy", "inference_valid.npy"):
        path = folder / name
        if path.is_file():
            mask = np.load(path)
            if mask.shape != valid.shape:
                raise ValueError(f"{name} does not match the surface TIFF dimensions")
            valid &= mask.astype(bool)
            has_mask = True
    if not has_mask:
        valid.fill(False)
        for layer in stack:
            valid |= layer != 0
    if not valid.any():
        raise ValueError("The surface volume has no valid pixels")
    return stack, valid


def normalized_tile(depth, valid, ridge, ct_valid):
    """Fit the tile z-score to bright papyrus and zero masked model inputs."""
    h, w = valid.shape
    threshold = max(AIR_GAP_RIDGE_MAX, np.percentile(ridge[ct_valid], INTACT_PERCENTILE))
    intact = valid & (ridge > threshold)
    if not intact.any():
        return None
    samples = depth[:, intact]
    mean = samples.mean(dtype=np.float64)
    deviation = samples.std(dtype=np.float64)
    tile = np.zeros((len(depth), TILE_SIZE, TILE_SIZE), np.float32)
    interior = tile[:, :h, :w]
    interior[:, valid] = (depth[:, valid] - mean) / max(deviation, 1e-6)
    return tile


def dihedral_logits(tile, model, functional):
    total = None
    for rotation, flip in TTA_TRANSFORMS:
        transformed = tile.rot90(rotation, (-2, -1))
        if flip:
            transformed = transformed.flip((-1,))
        logits = model(transformed.contiguous()).logits.float()
        if logits.ndim != 4 or logits.shape[:2] != (len(tile), 1):
            raise ValueError(f"Unexpected checkpoint output: {logits.shape}")
        if flip:
            logits = logits.flip((-1,))
        logits = logits.rot90(-rotation, (-2, -1))
        total = logits if total is None else total + logits
    return functional.interpolate(
        total / len(TTA_TRANSFORMS), size=(TILE_SIZE, TILE_SIZE),
        mode="bilinear", align_corners=False,
    )[:, 0].cpu().numpy()


def tile_batches(tiles, prepare, predict, torch):
    if not tiles:
        return
    with ThreadPoolExecutor(max_workers=4) as workers, torch.inference_mode(), \
            torch.autocast("cuda", dtype=torch.bfloat16):
        offset, batch_size = 0, TILE_BATCH_SIZE
        pending = [workers.submit(prepare, tile) for tile in tiles[:batch_size]]
        while offset < len(tiles):
            prepared = [job.result() for job in pending]
            end = offset + len(prepared)
            pending = [workers.submit(prepare, tile) for tile in tiles[end:end + batch_size]]
            positions = [position for position, tile in zip(tiles[offset:end], prepared)
                         if tile is not None]
            offset = end
            if not positions:
                continue
            batch = np.stack([tile for tile in prepared if tile is not None])
            start = 0
            for size, logits in fit_tile_batch(batch, predict, torch):
                if size < len(batch):
                    batch_size = min(batch_size, size)
                yield positions[start:start + size], logits
                start += size


def fit_tile_batch(batch, predict, torch):
    try:
        tensor = torch.from_numpy(batch).to("cuda")
        logits = predict(tensor)
    except torch.OutOfMemoryError:
        if len(batch) == 1:
            raise
    else:
        yield len(batch), logits
        return
    tensor = None
    torch.cuda.empty_cache()
    mid = len(batch) // 2
    yield from fit_tile_batch(batch[:mid], predict, torch)
    yield from fit_tile_batch(batch[mid:], predict, torch)


def uv_transform(image, shape, scale):
    """Map pixel centers around the same origin at a specified physical pitch."""
    return cv2.warpAffine(image, np.array([[scale, 0, 0], [0, scale, 0]]),
                          shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def model_uv_stack(stack, valid, uv_pitch, model_pitch_voxels):
    step = model_pitch_voxels / uv_pitch
    if step == 1:
        return (stack * valid).astype(np.float32), valid
    shape = tuple(int(np.ceil((size - 1) / step)) + 1 for size in valid.shape)
    def resample(values):
        return uv_transform(ndi.gaussian_filter(values, max(0, (step - 1) / 2)), shape, step)

    support = resample(valid.astype(np.float32))
    model_valid = support > 1e-4
    def resample_layer(layer):
        return np.divide(resample(layer.astype(np.float32) * valid), support,
                         out=np.zeros(shape, np.float32), where=model_valid)

    layers = np.empty((len(stack), *shape), np.float32)

    def store_layer(i):
        layers[i] = resample_layer(stack[i])

    with ThreadPoolExecutor(max_workers=4) as workers:
        for _ in workers.map(store_layer, range(len(stack))):
            pass
    return layers, model_valid


def prepare_assembly(folder, model, torch, profile):
    model_pitch_um = profile["ink"]["model_pitch_um"]
    model_pitch_voxels = model_pitch_um / profile["voxel_um"]
    report_path = folder / "sampling_report.json"
    sampling = json.loads(report_path.read_text()) if report_path.is_file() else {}
    if sampling.get("normal_pitch_um") != model_pitch_um:
        raise ValueError(f"Use Stage 5 sampling to regenerate the 65-layer {model_pitch_um:g} µm surface volume")
    uv_pitch = sampling.get("uv_pitch_voxels", LEGACY_ASSEMBLY_UV_PITCH)
    stack, full_valid = load_surface_volume(folder)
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
    center = SURFACE_DEPTH // 2
    ridge = np.maximum.reduce(stack[center - 1:center + 2])
    papyrus = full_valid & (ridge > AIR_GAP_RIDGE_MAX)
    if not papyrus.any():
        raise ValueError("The surface volume has no bright papyrus")
    layers, valid = model_uv_stack(stack[first:first + depth], papyrus, uv_pitch, model_pitch_voxels)
    ridge_layers, ct_valid = model_uv_stack(ridge[None], full_valid, uv_pitch, model_pitch_voxels)
    texture = masked_clahe(np.maximum.reduce(stack[center - 3:center + 4]), full_valid)
    return stem, first, layers, valid, ridge_layers[0], ct_valid, papyrus, full_valid, texture, uv_pitch


def infer_assembly(folder, model, torch, functional, prepared, profile, *, reverse_depth=False, suffix=""):
    start = perf_counter()
    stem, first, layers, model_valid, model_ridge, ct_valid, papyrus, full_valid, texture, uv_pitch = prepared
    depth = len(layers)
    volumetric = isinstance(stem, torch.nn.Conv3d)
    valid = model_valid.copy()
    layer_indices = [first, first + depth - 1]
    if reverse_depth:
        layers = layers[::-1]
        layer_indices.reverse()
    tiles, window = surface_tiles(valid)
    accumulated = np.zeros(valid.shape, np.float32)
    weights = np.zeros_like(accumulated)
    print(f"{folder.name}: TIFF layers {layer_indices[0]:02d}..{layer_indices[1]:02d}, "
          f"{len(tiles)} tiles, {len(TTA_TRANSFORMS)} TTA views", flush=True)
    inference_start = perf_counter()

    def prepare(position):
        y, x = position
        region = np.s_[y:y + TILE_SIZE, x:x + TILE_SIZE]
        return normalized_tile(
            layers[(slice(None), *region)], valid[region], model_ridge[region], ct_valid[region],
        )

    def predict(batch):
        return dihedral_logits(batch.unsqueeze(1) if volumetric else batch, model, functional)

    done = 0
    for positions, maps in tile_batches(tiles, prepare, predict, torch):
        for (y, x), logits in zip(positions, maps):
            region = np.s_[y:y + TILE_SIZE, x:x + TILE_SIZE]
            h, w = valid[region].shape
            blend = window[:h, :w]
            accumulated[region] += logits[:h, :w] * blend
            weights[region] += blend
        done += len(positions)
        print(f"{folder.name}: inferred {done}/{len(tiles)} tiles", flush=True)
    inference_seconds = perf_counter() - inference_start
    valid &= weights > 0
    if not valid.any() or not np.isfinite(accumulated[valid]).all():
        raise RuntimeError("No usable tiles or nonfinite ink logits")
    probability = np.zeros_like(accumulated)
    probability[valid] = expit(accumulated[valid] / weights[valid])
    model_shape = probability.shape
    model_pitch_um = profile["ink"]["model_pitch_um"]
    step = uv_pitch / (model_pitch_um / profile["voxel_um"])
    support = uv_transform(valid.astype(np.float32), full_valid.shape, step)
    probability = uv_transform(probability, full_valid.shape, step)
    valid = papyrus & (support > 0)
    if not valid.any():
        raise RuntimeError("The physical UV grid left no supported export pixels")
    probability[valid] /= support[valid]
    probability[~valid] = 0
    support = ndi.gaussian_filter(valid.astype(np.float32), BACKGROUND_SIGMA)
    background = ndi.gaussian_filter(probability, BACKGROUND_SIGMA)
    residual = np.zeros_like(probability)
    residual[valid] = probability[valid] - background[valid] / support[valid]

    image = folder / f"three_panel{suffix}.png"
    probability_path = folder / f"tta_probability{suffix}.tif"
    residual_path = folder / f"high_pass_residual{suffix}.tif"

    def sharpen():
        high_pass, limits = percentile_image(residual, valid)
        return masked_clahe(high_pass, valid), limits

    with ThreadPoolExecutor(max_workers=4) as workers:
        raw_panel = workers.submit(percentile_image, probability, valid)
        sharpened = workers.submit(sharpen)
        files = [workers.submit(tifffile.imwrite, path, values) for path, values in (
            (probability_path, probability), (residual_path, residual),
        )]
        raw, probability_range = raw_panel.result()
        high, residual_range = sharpened.result()
        if not cv2.imwrite(str(image), np.concatenate([texture, raw, high], axis=1)):
            raise OSError("PNG export failed")
        for file in files:
            file.result()
    device = torch.cuda.get_device_properties(0)
    evaluations = done * len(TTA_TRANSFORMS)
    input_bytes = evaluations * depth * TILE_SIZE**2 * np.dtype(np.float32).itemsize
    return dict(
        id=folder.name,
        input="surface_volume/00.tif..64.tif",
        uv_shape=list(valid.shape),
        model_uv_shape=list(model_shape),
        model_uv_pitch_um=model_pitch_um,
        model_normal_pitch_um=model_pitch_um,
        checkpoint_sample_span_um=(depth - 1) * model_pitch_um,
        checkpoint_depth_extent_um=depth * model_pitch_um,
        checkpoint_input_channels=stem.in_channels,
        checkpoint_stem_weight_shape=list(stem.weight.shape),
        checkpoint_input_depth=depth,
        layer_indices=layer_indices,
        depth_direction="against stored normals" if reverse_depth else "along stored normals",
        tiles=done,
        model_evaluations=evaluations,
        logical_model_input_bytes=input_bytes,
        autocast_dtype="bfloat16",
        tta=[dict(rot90=k, horizontal_flip=flip) for k, flip in TTA_TRANSFORMS],
        normalization="per-tile z-score across depth and UV above valid ridge percentile",
        normalization_ridge_percentile=INTACT_PERCENTILE,
        air_gap_ridge_max=AIR_GAP_RIDGE_MAX,
        air_gap_pixels=int((full_valid & ~papyrus).sum()),
        ct_valid_pixels=int(full_valid.sum()),
        bright_pixels_without_inference=int((papyrus & ~valid).sum()),
        probability_fusion="inverse-transform and average TTA logits, Hann blend, then sigmoid",
        valid_pixels=int(valid.sum()),
        probability_mean=float(probability[valid].mean(dtype=np.float64)),
        probability_above_0_95=int(np.count_nonzero(probability > 0.95)),
        probability_at_one=int(np.count_nonzero(probability == 1)),
        probability_percentiles_p2_p98=probability_range,
        high_pass_sigma_uv_pixels=BACKGROUND_SIGMA,
        high_pass_percentiles_p2_p98=residual_range,
        high_pass_contrast=float(residual_range[1] - residual_range[0]),
        high_pass_clahe=dict(clip_limit=2.0, tiles=[8, 8], valid_only=True),
        panel_order=["Recto texture (center seven-layer MIP, CLAHE)",
                     "TTA probability (p2–p98)", "High-pass ink residual (p2–p98, CLAHE)"],
        pixels_per_native_voxel=1 / uv_pitch,
        invalid_probability_zero=True,
        device=device.name,
        gpu_architecture=device.gcnArchName,
        rocm_version=torch.version.hip,
        inference_seconds=inference_seconds,
        elapsed_seconds=perf_counter() - start,
        probability=str(probability_path.resolve()),
        high_pass_residual=str(residual_path.resolve()),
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

def load_studio_model(torch):
    """Load Priyank Aranke's released Studio soft-loss model from local files."""
    from safetensors.torch import load_file

    checkpoint = ROOT / "models/studio-softloss-20261023/studio-softloss-20261023-ema.safetensors"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Download the Studio checkpoint to {checkpoint}")
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != STUDIO_CHECKPOINT_SHA256:
        raise ValueError(f"Studio soft-loss checkpoint SHA-256 mismatch: {checkpoint}")
    source = ROOT / "models/studio-softloss-20261023/model.py"
    if not source.is_file():
        raise FileNotFoundError(f"Missing upstream Studio model definition: {source}")
    import importlib.util
    spec = importlib.util.spec_from_file_location("studio_softloss_model", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.DeepResidualUNet(deeper=False)
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    return checkpoint, model.eval().to("cuda")


def studio_tile_starts(size):
    last = max(0, size - STUDIO_TILE_SIZE)
    return sorted({*range(0, last + 1, STUDIO_TILE_STRIDE), last})


def studio_hann(size):
    window = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(size) + 0.5) / size)
    return np.outer(window, window).astype(np.float32)


def infer_studio_softloss(folder, model, torch, *, suffix="", claim_crop=False, polarity=1,
                         depth_offset=0):
    """Infer the 16-plane Studio input with uint8 clipping and Hann blending."""
    layers, valid = load_surface_volume(folder)
    if len(layers) != SURFACE_DEPTH:
        raise ValueError("Studio inference requires the synchronized 65-plane stack")
    h, w = valid.shape
    center = SURFACE_DEPTH // 2 + depth_offset
    # The released recipe reads planes 23 down to 8. On our centered stack this
    # is +7 through -8 along the stored +normal axis (polarity +1).
    indices = center + (np.arange(7, -9, -1) if polarity > 0 else np.arange(-7, 9, 1))
    if len(indices) != STUDIO_DEPTH or indices.min() < 0 or indices.max() >= SURFACE_DEPTH:
        raise ValueError("The 65-plane stack cannot provide the released Studio depth window")
    depth = np.stack([layers[i] for i in indices])
    tiles = [(y, x) for y in studio_tile_starts(h) for x in studio_tile_starts(w)
             if valid[y:min(y + STUDIO_TILE_SIZE, h),
                      x:min(x + STUDIO_TILE_SIZE, w)].any()]
    window = studio_hann(STUDIO_TILE_SIZE)
    accumulated = np.zeros((h, w), np.float32)
    weights = np.zeros_like(accumulated)

    def prepare(position):
        y, x = position
        region = np.s_[y:y + STUDIO_TILE_SIZE, x:x + STUDIO_TILE_SIZE]
        tile = np.zeros((STUDIO_DEPTH, STUDIO_TILE_SIZE, STUDIO_TILE_SIZE), depth.dtype)
        local = valid[region]
        th, tw = local.shape
        tile[:, :th, :tw] = np.where(local, depth[:, region[0], region[1]], 0)
        return np.minimum(tile, 200).astype(np.float32) / 255.0

    def predict(batch):
        inputs = batch[:, None]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs).float()
        if logits.ndim != 4 or logits.shape[:2] != (len(batch), 1):
            raise ValueError(f"Unexpected Studio checkpoint output: {tuple(logits.shape)}")
        return logits[:, 0].sigmoid().cpu().numpy()

    sign_tag = "+n" if polarity > 0 else "-n"
    print(f"{folder.name}: Studio soft-loss {sign_tag}, layers {indices[0]}..{indices[-1]}, "
          f"{len(tiles)} tiles, 256 px Hann blend", flush=True)
    for first in range(0, len(tiles), 1):
        position = tiles[first]
        batch = prepare(position)[None]
        for _, probability in fit_tile_batch(batch, predict, torch):
            y, x = position
            region = np.s_[y:min(y + STUDIO_TILE_SIZE, h), x:min(x + STUDIO_TILE_SIZE, w)]
            th, tw = accumulated[region].shape
            blend = window[:th, :tw]
            accumulated[region] += probability[0, :th, :tw] * blend
            weights[region] += blend
        if (first + 1) % 128 == 0:
            print(f"  {first + 1}/{len(tiles)} tiles", flush=True)
    if np.any(weights[valid] <= 0):
        raise RuntimeError("Studio Hann tiling left valid pixels uncovered")
    probability = np.divide(accumulated, np.maximum(weights, 1e-12),
                            out=np.zeros_like(accumulated), where=weights > 0)
    probability[~valid] = 0
    probability_path = folder / f"studio_softloss_probability{suffix}.tif"
    tifffile.imwrite(probability_path, probability)

    # The historical w074 comparison uses its synchronized claim bounds.
    x0, y0, x1, y1 = W074_CROP if claim_crop else (0, 0, w, h)
    crop = probability[y0:y1, x0:x1]
    crop_valid = valid[y0:y1, x0:x1]
    if crop.shape != (y1 - y0, x1 - x0) or not crop_valid.any():
        raise ValueError(f"Studio render bounds are outside the valid surface: {crop.shape}")
    low, high = np.percentile(crop[crop_valid], [50, 99.9])
    gray = np.full(crop.shape, 255, np.uint8)
    gray[crop_valid] = 255 - np.rint(
        np.clip((crop[crop_valid] - low) / max(float(high - low), 1e-12), 0, 1) * 255
    ).astype(np.uint8)
    image_folder = folder.parent if suffix == "_reference" else folder
    if claim_crop:
        label = "reference" if suffix == "_reference" else "autotoast"
        image_path = image_folder / f"claim_box_studio_{label}.png"
    else:
        image_path = folder / f"ink_studio_softloss{suffix}.png"
    if not cv2.imwrite(str(image_path), gray):
        raise OSError(f"Could not write Studio claim crop: {image_path}")
    return dict(
        checkpoint=str((ROOT / "models/studio-softloss-20261023"
                        / "studio-softloss-20261023-ema.safetensors").resolve()),
        checkpoint_sha256=STUDIO_CHECKPOINT_SHA256, polarity=polarity, depth_offset=depth_offset,
        depth_indices=indices.tolist(),
        input_normalization="clip uint8 at 200, divide by 255", tile_size=STUDIO_TILE_SIZE,
        stride=STUDIO_TILE_STRIDE, blending="pixel-centered 2-D Hann weighted probability average",
        autocast_dtype="bfloat16", tile_count=len(tiles), probability=str(probability_path.resolve()),
        image=str(image_path.resolve()), crop_xyxy=[x0, y0, x1, y1], crop_shape=list(gray.shape),
        display_percentiles_median_p999=[float(low), float(high)],
    )


def sample_reference_mesh(assembly, mesh_dir):
    """Interpolate cached w074 carrier coordinates onto the assembly's 8.64 µm UV grid."""
    cfg = configuration(assembly.parents[1])
    reader = open_native_ct(cfg)
    mesh_dir = Path(mesh_dir)
    destination = assembly / "studio_reference"
    destination.mkdir(exist_ok=True)
    target_shape = np.load(assembly / "valid.npy", mmap_mode="r").shape
    source_xyz = np.stack([tifffile.imread(mesh_dir / f"{axis}.tif") for axis in "xyz"], axis=-1)
    source_valid = np.isfinite(source_xyz).all(axis=-1) & (source_xyz >= 0).all(axis=-1)
    if not source_valid.any():
        raise ValueError("Reference w074 mesh has no valid coordinates")
    nearest = ndi.distance_transform_edt(~source_valid, return_distances=False, return_indices=True)
    filled = source_xyz.copy()
    filled[~source_valid] = source_xyz[nearest[0][~source_valid], nearest[1][~source_valid]]
    scale = 115.741 * 0.1728
    if abs(scale - 20.0) > 0.001:
        raise ValueError("Unexpected reference claim-frame mesh scale")
    height, width = target_shape
    xyz = np.lib.format.open_memmap(destination / "xyz.npy", mode="w+", dtype=np.float32,
                                    shape=(height, width, 3))
    valid = np.lib.format.open_memmap(destination / "valid.npy", mode="w+", dtype=bool,
                                      shape=(height, width))
    for y0 in range(0, height, 96):
        y1 = min(y0 + 96, height)
        yy, xx = np.mgrid[y0:y1, 0:width]
        coords = np.stack((yy / scale, xx / scale))
        support = ndi.map_coordinates(source_valid.astype(np.float32), coords, order=1,
                                      mode="constant", cval=0)
        valid[y0:y1] = support > 0.999
        for axis in range(3):
            xyz[y0:y1, :, axis] = ndi.map_coordinates(
                filled[..., axis], coords, order=1, mode="nearest",
            )
    xyz.flush(); valid.flush()
    normals = np.lib.format.open_memmap(destination / "normals.npy", mode="w+", dtype=np.float32,
                                        shape=(height, width, 3))
    for y0 in range(0, height, 96):
        y1 = min(y0 + 96, height)
        lo, hi = max(0, y0 - 1), min(height, y1 + 1)
        plane = np.asarray(xyz[lo:hi])
        dx = np.gradient(plane, axis=1)[y0 - lo:y1 - lo]
        dy = np.gradient(plane, axis=0)[y0 - lo:y1 - lo]
        normal = np.cross(dx, dy)
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
        normals[y0:y1] = normal.astype(np.float32)
    ref_normals = np.asarray(normals[::8, ::8]).reshape(-1, 3)
    own_normals = np.asarray(np.load(assembly / "normals.npy", mmap_mode="r")[::8, ::8]).reshape(-1, 3)
    overlap = np.asarray(valid[::8, ::8]).reshape(-1) & np.load(assembly / "valid.npy", mmap_mode="r")[::8, ::8].reshape(-1)
    if overlap.any() and np.median(np.sum(ref_normals[overlap] * own_normals[overlap], axis=1)) < 0:
        normals[:] *= -1
        normals.flush()
    del xyz, valid, normals
    coverage = sample_assembly(
        destination, reader, np.load(destination / "xyz.npy", mmap_mode="r"),
        np.load(destination / "normals.npy", mmap_mode="r"),
        np.load(destination / "valid.npy"), 1.0,
    )
    np.save(destination / "inference_valid.npy", coverage)
    reader.close()
    return destination


def native_ink_tiles(coverage, valid, size, stride, *, extend_edges=True):
    """Use the published CT coverage rule and optionally extend edge coverage."""
    h, w = valid.shape
    if not extend_edges:
        return [(y, x) for y in range(0, h - size + 1, stride)
                for x in range(0, w - size + 1, stride)
                if np.count_nonzero(coverage[y:y + size, x:x + size]) >= size**2 / 4], 0
    ys = sorted(set([*range(0, max(h - size + 1, 1), stride), max(0, h - size)]))
    xs = sorted(set([*range(0, max(w - size + 1, 1), stride), max(0, w - size)]))
    tiles, deferred = [], []
    covered = np.zeros_like(valid)
    for y in ys:
        for x in xs:
            region = np.s_[y:y + size, x:x + size]
            if np.count_nonzero(coverage[region]) >= size**2 / 4:
                tiles.append((y, x))
                covered[region] = True
            elif valid[region].any():
                deferred.append((y, x))
    supplemental = 0
    for y, x in deferred:
        region = np.s_[y:y + size, x:x + size]
        if np.any(valid[region] & ~covered[region]):
            tiles.append((y, x))
            covered[region] = True
            supplemental += 1
    return tiles, supplemental


def infer_native_ink(folder, layers, valid, texture, orders, torch, *, model_name,
                     comparison, checkpoint, members, load_member, forward, size, stride,
                     depth, clip_max, blend, blending, normalization, reverse_before_slicing,
                     batch_size, autocast_dtype, product=False, recto_only=False):
    start = perf_counter()
    center = len(layers) // 2
    relative_offsets = np.arange(depth) - depth // 2
    ascending = center + relative_offsets
    descending = center - relative_offsets if reverse_before_slicing else ascending[::-1]
    layer_indices = {1: ascending, -1: descending}
    tiles, supplemental = native_ink_tiles(
        valid & (layers[center] > 0), valid, size, stride, extend_edges=not product or recto_only,
    )
    if not tiles:
        if not (valid & (layers[center] > 0)).any():
            raise ValueError(f"{model_name}: no valid CT coverage")
        tiles = [(0, 0)]
    weight = np.zeros(valid.shape, np.float32)
    accumulated = [np.zeros_like(weight) for _ in orders]
    for y, x in tiles:
        region = np.s_[y:y + size, x:x + size]
        h, w = weight[region].shape
        weight[region] += blend[:h, :w]

    def predict(inputs):
        with torch.inference_mode(), torch.autocast("cuda", dtype=autocast_dtype):
            image = inputs.float().mul_(1 / 255.0)
            transforms = PRODUCT_RECTO_TTA if recto_only else ((0, False),)
            total = 0
            for rotation, flip in transforms:
                view = image.rot90(rotation, (-2, -1)) if rotation else image
                logits = forward(view.flip((-1,)) if flip else view)
                if logits.ndim != 4 or logits.shape[:2] != (len(inputs), 1):
                    raise ValueError(f"Unexpected checkpoint output: {logits.shape}")
                probabilities = logits.float().sigmoid()
                if probabilities.shape[-2:] != (size, size):
                    probabilities = torch.nn.functional.interpolate(
                        probabilities, size=(size, size), mode="bilinear", align_corners=False,
                    )
                if flip:
                    probabilities = probabilities.flip((-1,))
                if rotation:
                    probabilities = probabilities.rot90(-rotation, (-2, -1))
                total = total + probabilities
            return (total / len(transforms))[:, 0].cpu().numpy()

    passes = []
    results = []
    for member in members:
        load_member(member)
        for (sign, suffix), total in zip(orders, accumulated):
            member_sum = np.zeros_like(total) if product else total
            inference_start = perf_counter()
            indices = layer_indices[sign]
            print(f"{folder.name} {member.name} {suffix}: {len(tiles)} tiles, "
                  f"layers {indices[0]}..{indices[-1]}", flush=True)
            for first in range(0, len(tiles), batch_size):
                positions = tiles[first:first + batch_size]
                inputs = np.zeros((len(positions), depth, size, size), np.uint8)
                for j, (y, x) in enumerate(positions):
                    for k, layer in enumerate(indices):
                        pixels = layers[layer][y:y + size, x:x + size]
                        h, w = pixels.shape
                        inputs[j, k, :h, :w] = np.minimum(pixels, clip_max)
                offset = 0
                for fitted_size, probabilities in fit_tile_batch(inputs, predict, torch):
                    for (y, x), probability in zip(positions[offset:offset + fitted_size], probabilities):
                        region = np.s_[y:y + size, x:x + size]
                        h, w = total[region].shape
                        member_sum[region] += probability[:h, :w] * blend[:h, :w]
                    offset += fitted_size
                if (first + len(positions)) % 64 == 0:
                    print(f"  {first + len(positions)}/{len(tiles)} tiles", flush=True)
            if product:
                np.divide(member_sum, weight, out=member_sum, where=weight > 0)
                total += member_sum.astype(np.float16)
            seconds = perf_counter() - inference_start
            print(f"  completed in {seconds:.3f} s", flush=True)
            passes.append(dict(member=member.name, polarity=sign, wall_seconds=seconds,
                               layer_indices=indices.tolist()))

    metadata = dict(
        checkpoint=str(checkpoint), ensemble=[member.name for member in members],
        tile_size=size, stride=stride, blending=blending, input_normalization=normalization,
        autocast_dtype=str(autocast_dtype).removeprefix("torch."),
        tiles_per_member_and_polarity=len(tiles), supplemental_tiles=supplemental, passes=passes,
        wall_seconds=perf_counter() - start,
    )
    if recto_only:
        metadata["tta_views"] = len(PRODUCT_RECTO_TTA)
    if product:
        if any(not np.isfinite(total).all() for total in accumulated):
            raise RuntimeError("A-hn prediction contains nonfinite values")
        return [(total / len(members)).astype(np.float16) for total in accumulated], weight > 0, metadata

    background_weight = ndi.gaussian_filter(valid.astype(np.float32), BACKGROUND_SIGMA)
    if np.any(weight[valid] <= 0):
        raise RuntimeError(f"{model_name} tiling left uncovered valid pixels")
    for (sign, suffix), total in zip(orders, accumulated):
        if not np.isfinite(total[valid]).all():
            raise RuntimeError(f"{model_name} prediction contains nonfinite valid pixels")
        probability = np.divide(total, len(members) * weight, out=np.zeros_like(total), where=valid)
        raw, limits = percentile_image(probability, valid)
        background = ndi.gaussian_filter(probability, BACKGROUND_SIGMA)
        residual = np.zeros_like(probability)
        residual[valid] = probability[valid] - background[valid] / background_weight[valid]
        high_pass, _ = percentile_image(residual, valid)
        image = folder / f"three_panel{suffix}.png"
        if not cv2.imwrite(str(image), np.concatenate([texture, raw, masked_clahe(high_pass, valid)], axis=1)):
            raise OSError(f"PNG export failed: {image}")
        probability_name = f"ink_probability{suffix}" if comparison else f"{model_name}_probability{suffix}"
        probability_path = folder / f"{probability_name}.tif"
        tifffile.imwrite(probability_path, probability)
        results.append(dict(image=str(image), polarity=sign, probability=str(probability_path),
                            probability_range=limits, layer_indices=layer_indices[sign].tolist()))
    return dict(metadata, results=results, wall_seconds=perf_counter() - start)


def load_trace():
    # The submission pins villa at a329895ea5e9bde78752e60dbc0a4878dd2ab909.
    villa_src = Path(os.environ.get("VILLA_SRC", ROOT / "checkpoints/villa/vesuvius/src"))
    checkpoint = ROOT / "checkpoints/trace_v3b.pth"
    if not (villa_src / "vesuvius/ink_detection").is_dir():
        raise FileNotFoundError(f"Set VILLA_SRC to the pinned villa vesuvius/src directory: {villa_src}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Download {TRACE_URL} to {checkpoint}")
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != TRACE_SHA256:
            raise ValueError(f"TRACE v3B checkpoint SHA-256 mismatch: {checkpoint}")
    sys.path.insert(0, str(villa_src))
    from vesuvius.ink_detection.inference import infer as villa

    args = villa.normalize_inference_paths(
        villa.parse_args(["/dev/null", str(checkpoint), "/dev/null", "--no-compile"]),
    )
    config = villa.configure_model(args)
    if (config.input_depth, config.patch_size, config.preprocessing) != (17, 128, "tifxyz_robust"):
        raise ValueError("Unexpected TRACE v3B input configuration")
    return checkpoint, villa, config.model.eval()


def trace_normalize(inputs, torch):
    """Villa percentile clipping and median/MAD scaling, independently per tile."""
    values = inputs.flatten(1).float()
    sorted_values = values.sort(dim=1).values
    limits = []
    for percentile in (0.01, 0.99):
        index = percentile * (values.shape[1] - 1)
        lower = int(index)
        limits.append(sorted_values[:, lower].lerp(sorted_values[:, lower + 1], index - lower))
    lo, hi = limits
    clipped = sorted_values.clamp(lo[:, None], hi[:, None])
    mid = clipped.shape[1] // 2
    median = (clipped[:, mid - 1] + clipped[:, mid])[:, None] * 0.5
    deviation = (clipped - median).abs()
    mad = (deviation.kthvalue(mid, dim=1).values + deviation.kthvalue(mid + 1, dim=1).values) * 0.7413
    std = values.std(dim=1, unbiased=False)
    span = (hi - lo) * 0.5
    fallback = torch.where(std >= 1e-6, std, torch.where(span >= 1e-6, span, 1.0))
    scale = torch.where(torch.isfinite(mad) & (mad >= 1e-6), mad, fallback)
    return ((values.clamp(lo[:, None], hi[:, None]) - median) / scale[:, None]).reshape_as(inputs)


def trace_view(window, model, villa, torch, size=128, stride=64):
    """One villa grid orientation, with mirror4 averaging before the uint8 stitch."""
    h, w = window.shape[-2:]
    nonempty = window.any(axis=0)
    blocks = [(b.y0, b.x0, b.valid_h, b.valid_w)
              for b in villa.iter_blocks((h, w), size, stride, None, (1, 1))
              if nonempty[b.y0:b.y0 + b.valid_h, b.x0:b.x0 + b.valid_w].any()]
    blend = villa.compute_importance_map_2d(patch_size=(size, size), mode="hann").numpy()
    total = np.zeros((h, w), np.float32)
    weight = np.zeros_like(total)

    def predict(inputs):
        image = trace_normalize(inputs, torch)[:, None]
        probabilities = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for axes in ((), (-2,), (-1,), (-2, -1)):
                logits = model(image.flip(axes) if axes else image)
                probability = logits.float().sigmoid()
                if probability.shape[-2:] != (size, size):
                    probability = torch.nn.functional.interpolate(
                        probability, size=(size, size), mode="bilinear", align_corners=False,
                    )
                probabilities.append(probability.flip(axes) if axes else probability)
        return (sum(probabilities) / len(probabilities))[:, 0].cpu().numpy()

    for first in range(0, len(blocks), TILE_BATCH_SIZE):
        batch = blocks[first:first + TILE_BATCH_SIZE]
        inputs = np.zeros((len(batch), len(window), size, size), np.uint8)
        for tile, (y, x, bh, bw) in zip(inputs, batch):
            tile[:, :bh, :bw] = window[:, y:y + bh, x:x + bw]
        offset = 0
        for count, maps in fit_tile_batch(inputs, predict, torch):
            for probability, (y, x, bh, bw) in zip(maps, batch[offset:offset + count]):
                region = np.s_[y:y + bh, x:x + bw]
                total[region] += probability[:bh, :bw] * blend[:bh, :bw]
                weight[region] += blend[:bh, :bw]
            offset += count
    np.divide(total, weight, out=total, where=weight > 0)
    if not np.isfinite(total).all():
        raise RuntimeError("TRACE v3B prediction contains nonfinite values")
    return (np.clip(total, 0, 1) * 255).astype(np.uint8)


def trace_polarity(layers, sign, model, villa, torch, size=128, stride=64):
    """Average the reference row bands, depth windows, and two mirror4 grids."""
    depth, height, width = layers.shape
    center = depth // 2
    output = np.zeros((height, width), np.float32)
    for top in range(0, height, 1400):
        bottom = min(top + 1400, height)
        lo, hi = max(0, top - 192), min(height, bottom + 192)
        if not layers[center, lo:hi].any():
            continue
        depth_maps = []
        for delta in (-1, 0, 1):
            indices = center + sign * (delta + np.arange(-8, 9))
            window = layers[indices, lo:hi]
            print(f"TRACE {sign:+d}: rows {top}..{bottom - 1}, window {indices[0]}..{indices[-1]}",
                  flush=True)
            views = []
            for rotation in (0, 1):
                view = trace_view(np.rot90(window, rotation, axes=(1, 2)), model, villa, torch,
                                  size, stride)
                restored = np.rot90(view, -rotation)[top - lo:bottom - lo]
                views.append(restored.astype(np.float32) / 255)
            depth_maps.append((views[0] + views[1]) / 2)
        output[top:bottom] = np.mean(depth_maps, axis=0)
    return output.astype(np.float16)


def trace_depth_projection(layers, model, villa, torch, size=256, stride=128):
    """Max-project recto TRACE predictions from five centered 17-slice windows."""
    depth, height, width = layers.shape
    center = depth // 2
    output = np.zeros((height, width), np.float16)
    for top in range(0, height, 1400):
        bottom = min(top + 1400, height)
        lo, hi = max(0, top - 192), min(height, bottom + 192)
        if not layers[center, lo:hi].any():
            continue
        projections = []
        for delta in range(-2, 3):
            indices = center + delta + np.arange(-8, 9)
            window = layers[indices, lo:hi]
            print(f"TRACE +1: rows {top}..{bottom - 1}, window {indices[0]}..{indices[-1]}",
                  flush=True)
            views = [trace_view(np.rot90(window, rotation, axes=(1, 2)), model, villa,
                                torch, size, stride) for rotation in (0, 1)]
            restored = (views[0].astype(np.float32)
                        + np.rot90(views[1], -1).astype(np.float32)) / 510
            projections.append(restored[top - lo:bottom - lo])
        output[top:bottom] = np.maximum.reduce(projections)
    return output


def ink_greyscale(values, valid):
    low, high = np.percentile(values[valid].astype(np.float32), [50, 99.9])
    image = np.full(valid.shape, 255, np.uint8)
    if high > low:
        tone = (values[valid].astype(np.float32) - low) / (high - low)
        image[valid] = np.rint(255 * (1 - np.clip(tone, 0, 1))).astype(np.uint8)
    return image, [float(low), float(high)]


def trace_depth_sharpen(folder, torch):
    """Max-project seven centered TRACE windows and multiply by mean A-hn."""
    layers, valid = load_surface_volume(folder)
    ahn_path = folder / "ahn_mean_probability_plus.tif"
    if not ahn_path.is_file():
        raise FileNotFoundError(f"A-hn mean probability is missing: {ahn_path}")
    ahn = tifffile.imread(ahn_path).astype(np.float32)
    if ahn.shape != valid.shape:
        # The exported A-hn product is on the assembly UV grid; map the source
        # TIFF stack and mask onto that same grid before running TRACE.
        h, w = ahn.shape
        layers = [cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR) for layer in layers]
        valid = cv2.resize(valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    layers = np.stack(layers)
    trace_model = load_trace()
    checkpoint, villa, model = trace_model
    model.to("cuda")
    center = len(layers) // 2
    maps = []
    for delta in range(-3, 4):
        indices = center + delta + np.arange(-8, 9)
        print(f"TRACE depth {delta:+d}: layers {indices[0]}..{indices[-1]}", flush=True)
        views = [trace_view(np.rot90(layers[indices], rotation, axes=(1, 2)), model, villa,
                            torch, 256, 128) for rotation in (0, 1)]
        maps.append((views[0].astype(np.float32) + np.rot90(views[1], -1).astype(np.float32)) / 510)
    trace = np.maximum.reduce(maps)
    valid &= layers[center] > 0
    trace[~valid] = 0
    product = trace * ahn
    grey, limits = ink_greyscale(product, valid)
    rect = W074_CROP
    x0, y0, x1, y1 = rect
    if not cv2.imwrite(str(folder / "ink_product_sharpened.png"), grey):
        raise OSError("Could not save sharpened ink product")
    if not cv2.imwrite(str(folder / "claim_box_sharpened.png"), grey[y0:y1, x0:x1]):
        raise OSError("Could not save sharpened claim box")
    tifffile.imwrite(folder / "trace_probability_sharpened.tif", trace)
    tifffile.imwrite(folder / "product_probability_sharpened.tif", product)
    atomic_json(folder / "04_depth_sharpen_report.json", dict(
        checkpoint=str(checkpoint), sha256=TRACE_SHA256, depth_offsets=list(range(-3, 4)),
        window_depth=17, tile_size=256, stride=128, autocast_dtype="bfloat16",
        fusion="pixel-wise maximum across centered depth windows, multiplied by saved A-hn mean",
        stretch_p50_p999=limits, claim_box=list(rect), valid_pixels=int(valid.sum()),
    ))


def render_trace_product(folder, layers, texture, valid, support, orders, maps, ahn,
                         common, first, start, trace_model, torch, *, recto_only=False,
                         matched_claim=False):
    checkpoint, villa, model = trace_model
    model.to("cuda")
    layers = np.stack(layers)
    valid = valid & support & (layers[PRODUCT_DEPTH // 2] > 0)
    if not valid.any():
        raise ValueError("No valid CT pixels have A-hn tile coverage")
    results = []
    trace_start = perf_counter()
    size, stride = (PRODUCT_RECTO_TILE, PRODUCT_RECTO_STRIDE) if recto_only else (128, 64)
    for (sign, suffix), ahn_mean in zip(orders, maps):
        if matched_claim:
            if ahn_mean.shape != valid.shape or layers.shape[1:] != valid.shape:
                raise ValueError("Matched TRACE/A-hn requires identical surface grid shapes")
            trace = trace_depth_projection(layers, model, villa, torch, size, stride)
        else:
            trace = trace_polarity(layers, sign, model, villa, torch, size, stride)
        trace[~valid] = 0
        ahn_mean[~valid] = 0
        product = (trace.astype(np.float32) * ahn_mean).astype(np.float16)
        grey, limits = ink_greyscale(product, valid)
        if matched_claim:
            rect = W074_CROP
            x0, y0, x1, y1 = rect
            if x1 > valid.shape[1] or y1 > valid.shape[0]:
                raise ValueError(f"Claim box {rect} is outside matched grid {valid.shape[::-1]}")
            crop = np.s_[y0:y1, x0:x1]
            crop_valid = valid[crop]
            trace_grey, trace_limits = ink_greyscale(trace[crop], crop_valid)
            product_grey, limits = ink_greyscale(product[crop], crop_valid)
            trace_path = folder / "claim_box_trace_only.png"
            product_path = folder / "claim_box_product_matched.png"
            for path, image in ((trace_path, trace_grey), (product_path, product_grey)):
                if not cv2.imwrite(str(path), image):
                    raise OSError(f"Could not save matched claim crop: {path}")
            for name, values in (("trace_probability_plus.tif", trace),
                                 ("ahn_mean_probability_plus.tif", ahn_mean),
                                 ("product_probability_plus.tif", product)):
                tifffile.imwrite(folder / name, values.astype(np.float32))
            atomic_json(folder / "04_matched_claim_report.json", dict(
                **common, grid_shape=list(valid.shape), depth_offsets=list(range(-2, 3)),
                trace_window_depth=17, ahn_checkpoint="hn4_s0_final", polarity=1,
                tile_size=256, stride=128, autocast_dtype="bfloat16",
                claim_box=list(rect), trace_stretch_p50_p999=trace_limits,
                product_stretch_p50_p999=limits, zero_resizing=True,
                outputs=[str(trace_path), str(product_path)],
            ))
            continue
        ink = folder / f"ink_product{suffix}.png"
        panels = folder / f"three_panel_product{suffix}.png"
        for path, image in ((ink, grey), (panels, np.concatenate(
                [texture, ink_greyscale(trace, valid)[0], grey], axis=1))):
            if not cv2.imwrite(str(path), image):
                raise OSError(f"PNG export failed: {path}")
        for name, values in (("trace", trace), ("ahn_mean", ahn_mean), ("product", product)):
            tifffile.imwrite(folder / f"{name}_probability{suffix}.tif", values.astype(np.float32))
        center = first + PRODUCT_DEPTH // 2
        results.append(dict(
            polarity=sign, image=str(ink), panels=str(panels), stretch_p50_p999=limits,
            trace_layer_ranges=[[center + sign * (delta - 8), center + sign * (delta + 8)]
                                for delta in (-1, 0, 1)],
        ))
    atomic_json(folder / "04_ink_product_report.json", dict(
        **common, surface_layers=[first, first + PRODUCT_DEPTH - 1], normal_offsets=[-20, 20],
        tone_pixels=int(valid.sum()), ahn=ahn, trace=dict(
            checkpoint=str(checkpoint), source=TRACE_URL, sha256=TRACE_SHA256,
            tile_size=size, stride=stride, layer_window_depth=17, center_offsets=[-1, 0, 1],
            preprocessing="Villa p1/p99 clipping and median/MAD scaling", autocast_dtype="bfloat16",
            blending="Hann", tta_views=8, row_band=1400, row_context=192,
            wall_seconds=perf_counter() - trace_start,
        ), panel_order=["Center CT with CLAHE", "TRACE v3B", "TRACE v3B × mean A-hn"],
        results=results, wall_seconds=perf_counter() - start,
    ))


def load_s1(torch):
    from transformers import AutoModel

    checkpoint = ROOT / "checkpoints/1667_iter5"
    model = AutoModel.from_pretrained(
        str(checkpoint), trust_remote_code=True, local_files_only=True,
    ).eval().to("cuda")
    return checkpoint, model


def infer_coarse_assembly(folder, cfg, torch, *, dual_polarity, reverse_depth, compare, product,
                     recto_only=False, matched_claim=False):
    start = perf_counter()
    pitch = resolve_profile(cfg)["voxel_um"]
    sampling = json.loads((folder / "sampling_report.json").read_text())
    if (sampling["normal_pitch_um"] != pitch or sampling["uv_pitch_voxels"] != 1
            or sampling.get("normal_pitch_voxels", 1) != 1):
        raise ValueError(f"A-hn inference requires a native {pitch:g} µm surface stack")
    layers, valid = load_surface_volume(folder)
    if not np.array_equal(valid, np.load(folder / "valid.npy")):
        raise ValueError("The full assembly lacks CT sampling coverage")
    texture = masked_clahe(layers[len(layers) // 2], valid)

    checkpoint = ROOT / "models/pherc0306b-ink-ahn"
    sys.path.insert(0, str(checkpoint / "code/v8in_loader"))
    from ink8um import InkDetector
    from ink8um.inference import gkern
    from safetensors.torch import load_file

    seeds = ((0,) if matched_claim else
             (cfg["ahn_seed"],) if "ahn_seed" in cfg and not product else range(3))
    members = [checkpoint / "checkpoints" / f"hn4_s{seed}_final" for seed in seeds]
    params = [json.loads((member / "config.json").read_text()) for member in members]
    if not all(param == params[0] for param in params):
        raise ValueError("A-hn ensemble members disagree on the model configuration")
    model = InkDetector(**params[0]).eval().to("cuda")

    def load_member(member):
        model.load_state_dict(load_file(member / "model.safetensors"), strict=True)

    # The published 64-pixel source tile is expanded to 256 pixels inside the model.
    # Wide comparison tiles keep that internal grid and change the source field of view.
    size = PRODUCT_RECTO_TILE if recto_only else model.input_upsample_hw if compare else model.tile_size
    stride = PRODUCT_RECTO_STRIDE if recto_only else INK_COMPARISON_STRIDE if compare else model.stride
    gaussian = gkern(size, nsig=3)
    common = dict(ct_only=True, inference_pitch_um=pitch, valid_pixels=int(valid.sum()),
                  gpu_architecture=torch.cuda.get_device_properties(0).gcnArchName)
    if product:
        trace_model = load_trace()
        first = (SURFACE_DEPTH - PRODUCT_DEPTH) // 2
        product_layers = layers[first:first + PRODUCT_DEPTH]
        orders = ((1, "_plus"), (-1, "_minus"))
        if recto_only:
            orders = orders[:1]
        # Channels-last uses the ROCm convolution kernels for the 3D backbone.
        for parameter in model.parameters():
            if parameter.ndim == 5:
                parameter.data = parameter.data.contiguous(memory_format=torch.channels_last_3d)
            elif parameter.ndim == 4:
                parameter.data = parameter.data.contiguous(memory_format=torch.channels_last)
        maps, support, ahn = infer_native_ink(
            folder, product_layers, valid, texture, orders, torch, model_name="ahn",
            comparison=False, checkpoint=checkpoint, members=members, load_member=load_member,
            forward=lambda inputs: model(inputs[:, None].contiguous(memory_format=torch.channels_last_3d)),
            size=size, stride=stride, depth=model.in_depth, clip_max=model.clip_max,
            blend=(gaussian / gaussian.max()).astype(np.float32), blending="±3σ Gaussian",
            normalization="clip uint8 at 200, divide by 255, then model InstanceNorm3d",
            reverse_before_slicing=True, batch_size=4, autocast_dtype=torch.bfloat16,
            product=True, recto_only=recto_only,
        )
        ahn["model_input_shape"] = [model.input_upsample_depth, model.input_upsample_hw,
                                    model.input_upsample_hw]
        for run in ahn["passes"]:
            run["layer_indices"] = [first + index for index in run["layer_indices"]]
        del load_member, model
        render_trace_product(folder, product_layers, texture, valid, support, orders, maps, ahn,
                             common, first, start, trace_model, torch, recto_only=recto_only,
                             matched_claim=matched_claim)
        return
    if compare:
        ahn_orders = ((1, "_ahn_plus"), (-1, "_ahn_minus"))
    elif dual_polarity:
        ahn_orders = ((1, "_plus"), (-1, "_minus"))
    else:
        ahn_orders = ((-1 if reverse_depth else 1, ""),)
    ahn = infer_native_ink(
        folder, layers, valid, texture, ahn_orders, torch, model_name="ahn",
        comparison=compare, checkpoint=checkpoint, members=members, load_member=load_member, forward=model,
        size=size, stride=stride, depth=model.in_depth, clip_max=model.clip_max,
        blend=(gaussian / gaussian.max()).astype(np.float32), blending="±3σ Gaussian",
        normalization="clip uint8 at 200, divide by 255, then model InstanceNorm3d",
        reverse_before_slicing=True, batch_size=4, autocast_dtype=torch.float16,
    )
    ahn["model_input_shape"] = [model.input_upsample_depth, model.input_upsample_hw,
                                model.input_upsample_hw]
    if not compare:
        atomic_json(folder / "04_report.json", {**common, **ahn, "wall_seconds": perf_counter() - start})
        return

    # Release A-hn weights before loading the second GPU checkpoint.
    del load_member, model
    s1_checkpoint, s1_model = load_s1(torch)
    s1_size = s1_model.config.input_size
    s1 = infer_native_ink(
        folder, layers, valid, texture, ((1, "_s1_plus"), (-1, "_s1_minus")), torch,
        model_name="s1", comparison=True, checkpoint=s1_checkpoint, members=[s1_checkpoint],
        load_member=lambda _: None, forward=lambda inputs: s1_model(inputs).logits,
        size=s1_size, stride=INK_COMPARISON_STRIDE, depth=s1_model.config.input_depth,
        clip_max=200, blend=hann_window(s1_size), blending="Hann",
        normalization="clip uint8 at 200 and divide by 255",
        reverse_before_slicing=False, batch_size=TILE_BATCH_SIZE, autocast_dtype=torch.bfloat16,
    )
    s1["model_input_shape"] = [s1_model.config.input_depth, s1_size, s1_size]
    atomic_json(folder / "04_ink_comparison_report.json", dict(
        **common, ahn=ahn, s1=s1, wall_seconds=perf_counter() - start,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-only", metavar="SHEET_ID", help=argparse.SUPPRESS)
    parser.add_argument("--assembly", type=Path, help="Infer directly from an existing stitched surface volume")
    parser.add_argument("--official-first-letters", action="store_true",
                        help="Run SirProdigle's published TRACE v3B × three-seed A-hn recipe")
    parser.add_argument("--official-reference-mesh", type=Path,
                        help="Sample the full cached tifxyz reference mesh before official inference")
    parser.add_argument("--studio-softloss", action="store_true",
                        help="Run Priyank Aranke's 16-plane Studio soft-loss detector")
    parser.add_argument("--studio-reference-mesh", type=Path,
                        help="Also sample this cached tifxyz mesh and render the reference comparison")
    parser.add_argument("--studio-sample-reference-mesh", type=Path, help=argparse.SUPPRESS)
    polarity = parser.add_mutually_exclusive_group()
    polarity.add_argument("--reverse-depth", action="store_true",
                          help="Feed the assembly TIFFs in descending depth order")
    polarity.add_argument("--dual-polarity", action="store_true",
                          help="Render both assembly depth orders and select by residual contrast")
    polarity.add_argument("--compare-ink-models", action="store_true",
                          help="Compare both checkpoints and depth orders on 256-pixel PHerc. 0306B tiles")
    polarity.add_argument("--ink-product", action="store_true",
                          help="Render TRACE v3B × three-seed A-hn in both PHerc. 0306B depth orders")
    polarity.add_argument("--ink-product-recto", action="store_true",
                          help="Render the PHerc. 0306B +n product on 256-pixel tiles")
    polarity.add_argument("--trace-depth-sharpen", action="store_true",
                          help="Max-project TRACE v3B windows centered at depths -3..+3 and multiply by saved A-hn")
    polarity.add_argument("--matched-claim-product", action="store_true",
                          help="Run +n TRACE v3B and hn4_s0_final on one grid and save matched claim crops")
    args = parser.parse_args()
    if args.official_first_letters:
        if not args.assembly or args.output_dir or args.sample_only:
            parser.error("--official-first-letters requires --assembly and takes no --output-dir")
        if any((args.reverse_depth, args.dual_polarity, args.compare_ink_models,
                args.ink_product, args.ink_product_recto, args.trace_depth_sharpen,
                args.matched_claim_product, args.studio_softloss)):
            parser.error("--official-first-letters cannot be combined with other inference modes")
        ensure_environment()
        from benchmarks.official_first_letters import run_official_recipe
        run_official_recipe(args.assembly.resolve(), args.official_reference_mesh.resolve()
                            if args.official_reference_mesh else None)
        return
    if args.studio_sample_reference_mesh:
        if not args.assembly:
            parser.error("Reference mesh sampling requires --assembly")
        ensure_environment()
        sample_reference_mesh(args.assembly.resolve(), args.studio_sample_reference_mesh.resolve())
        return
    if args.studio_softloss:
        if not args.assembly or args.sample_only or args.output_dir:
            parser.error("--studio-softloss requires --assembly and takes no --output-dir")
        if any((args.reverse_depth, args.compare_ink_models,
                args.ink_product, args.ink_product_recto, args.trace_depth_sharpen,
                args.matched_claim_product)):
            parser.error("--studio-softloss cannot be combined with other inference modes")
    product = args.ink_product or args.ink_product_recto or args.matched_claim_product
    if (args.reverse_depth or args.dual_polarity or args.compare_ink_models or product or args.trace_depth_sharpen) and (not args.assembly or args.sample_only):
        parser.error("Depth-order options require assembly inference")
    if args.output_dir is None and (args.sample_only or not args.assembly):
        parser.error("--output-dir is required for sampling or patch inference")
    ensure_environment()
    if args.studio_softloss:
        assembly = args.assembly.resolve()
        if args.studio_reference_mesh:
            reference = assembly / "studio_reference"
            if not (reference / "surface_volume/00.tif").is_file():
                subprocess.run(
                    [python_executable(), str(STAGE_CLI), "--assembly", str(assembly),
                     "--studio-sample-reference-mesh", str(args.studio_reference_mesh.resolve())],
                    env=environment(), check=True,
                )
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("ROCm Torch GPU is unavailable; Studio inference requires HIP")
        torch.set_num_threads(2)
        device = torch.cuda.get_device_properties(0)
        if not device.gcnArchName.startswith("gfx1201") or not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"Studio mode requires bf16 on gfx1201; found {device.gcnArchName}")
        checkpoint, model = load_studio_model(torch)
        run_config = assembly.parents[1] / "run_config.json"
        claim_crop = bool(args.studio_reference_mesh) or (
            run_config.is_file()
            and configuration(run_config.parent)["scan"] == "PHerc0306B"
            and np.load(assembly / "valid.npy", mmap_mode="r").shape == (1927, 4900)
        )
        results = [infer_studio_softloss(assembly, model, torch, claim_crop=claim_crop, polarity=1)]
        if args.dual_polarity:
            results.append(infer_studio_softloss(assembly, model, torch, suffix="_minus", claim_crop=claim_crop, polarity=-1))
        if args.studio_reference_mesh:
            results.append(infer_studio_softloss(assembly / "studio_reference", model, torch,
                                                 suffix="_reference", claim_crop=True))
        atomic_json(assembly / "studio_softloss_report.json", dict(
            checkpoint=str(checkpoint.resolve()), checkpoint_sha256=STUDIO_CHECKPOINT_SHA256,
            model="DeepResidualUNet(deeper=False)", device=device.name,
            gpu_architecture=device.gcnArchName, autocast_dtype="bfloat16", results=results,
        ))
        return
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
            argv = [python_executable(), str(STAGE_CLI), "--output-dir", str(out),
                    "--sample-only", folder.name]
            subprocess.run(argv, env=environment(), check=True)
    model_start = perf_counter()
    import torch
    import torch.nn.functional as functional
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm Torch GPU is unavailable; CPU inference is disabled")
    torch.set_num_threads(2)
    if args.assembly:
        run_dir = args.assembly.resolve().parents[1]
        cfg = configuration(run_dir) if (run_dir / "run_config.json").exists() else {}
        profile = resolve_profile(cfg)
        coarse_mode = args.compare_ink_models or product or args.trace_depth_sharpen
        if (is_coarse_scroll(cfg) and coarse_mode) or profile["ink"]["default_mode"] == "ahn":
            if args.trace_depth_sharpen:
                trace_depth_sharpen(args.assembly, torch)
                return
            infer_coarse_assembly(args.assembly, cfg, torch, dual_polarity=args.dual_polarity,
                             reverse_depth=args.reverse_depth, compare=args.compare_ink_models,
                             product=product,
                             recto_only=args.ink_product_recto or args.matched_claim_product,
                             matched_claim=args.matched_claim_product)
            return
        if coarse_mode:
            parser.error("The requested ink mode requires a coarse (~8-10 um) assembly")

    checkpoint, model = load_s1(torch)
    model_seconds = perf_counter() - model_start
    summary = {}
    if args.assembly:
        preparation_start = perf_counter()
        prepared = prepare_assembly(args.assembly, model, torch, profile)
        summary["assembly_preparation_seconds"] = perf_counter() - preparation_start
        orders = ((False, "_plus"), (True, "_minus")) if args.dual_polarity else (
            (args.reverse_depth, ""),)
        results = [
            infer_assembly(args.assembly, model, torch, functional, prepared, profile,
                           reverse_depth=reverse, suffix=suffix)
            for reverse, suffix in orders
        ]
        if args.dual_polarity:
            winner = max(results, key=lambda result: result["high_pass_contrast"])
            for key, name in (("image", "three_panel.png"), ("probability", "tta_probability.tif"),
                              ("high_pass_residual", "high_pass_residual.tif")):
                destination = args.assembly / name
                temporary = destination.with_suffix(destination.suffix + ".partial")
                shutil.copyfile(winner[key], temporary)
                temporary.replace(destination)
            summary.update(
                selected_depth_direction=winner["depth_direction"],
                selection_metric="unclipped high-pass residual p98 minus p2 on inferred bright papyrus",
            )
    else:
        results = [infer_surface(folder, model, torch, functional) for folder in folders]
    atomic_json(
        (args.assembly or out) / "04_report.json",
        dict(
            ct_only=True,
            checkpoint=str(checkpoint.relative_to(ROOT)),
            tile_size=TILE_SIZE,
            stride=TILE_STRIDE,
            blending="Hann",
            model_load_seconds=model_seconds,
            sheets=results,
            **summary,
        ),
    )
    print(f"Rendered {len(results)} certified surfaces", flush=True)
