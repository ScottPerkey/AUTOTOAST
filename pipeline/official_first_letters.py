"""Port of SirProdigle/pherc0306b-first-letters' published TRACE × A-hn recipe.

The upstream recipe is split across submission/code/ink_v2.py, ink_v8.py,
fuse_v7.py and make_claim_image_v2.py (rather than a file named
04_infer_and_render.py).  The copied official helpers in this directory retain
their upstream inference arithmetic; this module supplies local stack I/O and
the two requested output windows.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
TRACE_SHA = "812ffe2b42b3293974052ebbee60a0fe939ca2bfc3f03a517a0bc2e2339e5da2"
AHN_SHA = (
    "9a2812843924c50cafaa2b598f62c92ceca9f0d1f5d05b7bbf25764814ec7009",
    "5c2740c1f33ee5db73ca97425669607a2ffe4ae9af8b9d09d61f1c43165e60ad",
    "a294716b083769e8116d5f8d3cfa6a09378ca5c7e51c32225d04703266ad8ce7",
)
AUTO_CROP = (250, 415, 4648, 1521)  # x0, y0, x1, y1


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def load_official_helpers():
    """Load the copied upstream fast runner against this checkout's pinned Villa."""
    import torch

    villa_src = ROOT / "checkpoints/villa/vesuvius/src"
    if not (villa_src / "vesuvius/ink_detection").is_dir():
        raise FileNotFoundError(f"Pinned Villa source missing: {villa_src}")
    sys.path.insert(0, str(villa_src))
    sys.path.insert(0, str(ROOT / "pipeline"))
    fast = importlib.import_module("official_fastink")
    # zoomlib's original `import fastink as FI` resolves to the byte-for-byte
    # upstream copy above, while its CK path is redirected to our hash-checked
    # local TRACE release file.
    sys.modules["fastink"] = fast
    zoom = importlib.import_module("official_zoomlib")
    zoom.CK["trace"] = str(ROOT / "checkpoints/trace_v3b.pth")
    if sha256(Path(zoom.CK["trace"])) != TRACE_SHA:
        raise ValueError("TRACE v3B checkpoint SHA-256 mismatch")

    model_dir = ROOT / "models/pherc0306b-ink-ahn/code/v8in_loader"
    os.environ["V8_DIR"] = str(model_dir)
    sys.path.insert(0, str(model_dir))
    ahn = importlib.import_module("official_ink_v8")
    return torch, fast, zoom, ahn


def build_reference_stack(assembly: Path, mesh_dir: Path, work: Path):
    """Sample exactly the official 41 planes on the full 20-voxel UV carrier."""
    from run_pipeline import configuration, module

    mesh_dir = Path(mesh_dir)
    cached_stack = work / "surface_volume"
    if (all((cached_stack / f"{i:02d}.tif").is_file() for i in range(41)
            ) and all((work / name).is_file() for name in
                      ("reference_xyz.npy", "reference_valid.npy", "reference_normals.npy"))):
        shape = tifffile.imread(cached_stack / "20.tif").shape
        return cached_stack, shape
    axes = [tifffile.imread(mesh_dir / f"{axis}.tif") for axis in "xyz"]
    source_xyz = np.stack(axes, axis=-1)
    source_valid = np.isfinite(source_xyz).all(axis=-1) & (source_xyz >= 0).all(axis=-1)
    if not source_valid.any():
        raise ValueError(f"Reference mesh has no valid XYZ points: {mesh_dir}")
    source_h, source_w = source_valid.shape
    height, width = source_h * 20, source_w * 20
    from scipy import ndimage as ndi
    nearest = ndi.distance_transform_edt(~source_valid, return_distances=False,
                                         return_indices=True)
    filled = source_xyz.copy()
    filled[~source_valid] = source_xyz[nearest[0][~source_valid], nearest[1][~source_valid]]
    xyz_path, valid_path = work / "reference_xyz.npy", work / "reference_valid.npy"
    xyz = np.lib.format.open_memmap(xyz_path, mode="w+", dtype=np.float32,
                                    shape=(height, width, 3))
    valid = np.lib.format.open_memmap(valid_path, mode="w+", dtype=bool,
                                      shape=(height, width))
    for y0 in range(0, height, 96):
        y1 = min(y0 + 96, height)
        yy, xx = np.mgrid[y0:y1, 0:width]
        coords = np.stack((yy / 20.0, xx / 20.0))
        support = ndi.map_coordinates(source_valid.astype(np.float32), coords, order=1,
                                      mode="constant", cval=0)
        valid[y0:y1] = support > 0.999
        for axis in range(3):
            xyz[y0:y1, :, axis] = ndi.map_coordinates(
                filled[..., axis], coords, order=1, mode="nearest",
            )
    xyz.flush()
    valid.flush()
    normals = np.lib.format.open_memmap(work / "reference_normals.npy", mode="w+",
                                        dtype=np.float32, shape=(height, width, 3))
    for y0 in range(0, height, 96):
        y1 = min(y0 + 96, height)
        lo, hi = max(0, y0 - 1), min(height, y1 + 1)
        plane = np.asarray(xyz[lo:hi])
        dx = np.gradient(plane, axis=1)[y0 - lo:y1 - lo]
        dy = np.gradient(plane, axis=0)[y0 - lo:y1 - lo]
        normal = np.cross(dx, dy)
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
        normals[y0:y1] = normal.astype(np.float32)

    # Match the local assembly's +n convention on their shared UV grid.
    own_normals = np.load(assembly / "normals.npy", mmap_mode="r")
    overlap = np.asarray(valid[:own_normals.shape[0]:8, :own_normals.shape[1]:8])
    dots = np.sum(np.asarray(normals[:own_normals.shape[0]:8,
                                   :own_normals.shape[1]:8]) *
                  np.asarray(own_normals[::8, ::8]), axis=-1)
    if overlap.any() and np.median(dots[overlap]) < 0:
        normals[:] *= -1
        normals.flush()

    cfg = configuration(assembly.parents[1])
    stage = module("01_stream_and_seed")
    reader = stage.open_native_ct(cfg)
    geometry = module("02_grow_vertical")
    scratch = work / ".reference_stack.tif"
    stack = tifffile.memmap(scratch, shape=(41, height, width), dtype=np.uint8,
                            bigtiff=True, photometric="minisblack")
    offsets = np.arange(-20, 21, dtype=np.float32)
    (work / "surface_volume").mkdir(exist_ok=True)
    try:
        _, coverage = geometry.sample_points(
            reader, xyz, normals, valid, offsets, stack=stack, partial=reader.offline,
        )
        invalid = ~coverage
        for layer in range(41):
            pixels = stack[layer]
            pixels[invalid] = 0
            tifffile.imwrite(work / "surface_volume" / f"{layer:02d}.tif", pixels)
    finally:
        del stack
        scratch.unlink(missing_ok=True)
        reader.close()
    del xyz, valid, normals
    return work / "surface_volume", (height, width)


def trace_map(volume: np.ndarray, *, torch, fast, zoom, work: Path,
              progress_name: str) -> np.memmap:
    """Official ink_v2 row-window execution: d=-1,0,+1; forward; overlap .5; TTA8."""
    depth, height, width = volume.shape
    output_path = work / "trace_probability.f16.npy"
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float16,
                                       shape=(height, width))
    model = fast.VillaFast(zoom.CK["trace"], compile=None, device="cuda")
    zoom._M["trace"] = model
    tile, context, band = 128, 192, 1400
    for y0 in range(0, height, band):
        y1 = min(height, y0 + band)
        r0, r1 = max(0, y0 - context), min(height, y1 + context)
        window = np.asarray(volume[:, r0:r1, :])
        maps = []
        for delta in (-1, 0, 1):
            probabilities = []
            center = 20 + delta
            for rotation in (0, 1):
                rotated = np.ascontiguousarray(
                    np.rot90(window, rotation, axes=(1, 2)),
                )
                # Same wrapper arithmetic as submission/code/ink_v2.py -> zoomlib.villa_map.
                layers = rotated[center - 8:center + 9]
                prediction, _ = model.predict(
                    None, 0, window=(layers, layers), overlap=0.5, batch=8,
                    tta="mirror4",
                )
                probabilities.append(np.rot90(prediction.astype(np.float32) / 255.0,
                                              -rotation))
            maps.append((probabilities[0] + probabilities[1]) / 2.0)
        result = np.mean(maps, axis=0)
        output[y0:y1] = result[y0 - r0:y1 - r0].astype(np.float16)
        output.flush()
        print(f"TRACE {progress_name}: rows {y0}:{y1}/{height}", flush=True)
    del model
    return output


def ahn_ensemble(stack_hwd: np.ndarray, output_rect, *, torch, ahn, work: Path,
                 progress_name: str) -> np.memmap:
    """Official ink_v8/fuse_v7 arithmetic, including map and ensemble fp16 steps."""
    from safetensors.torch import load_file

    height, width, depth = stack_hwd.shape
    if depth != 41:
        raise ValueError(f"Official render needs 41 layers, received {depth}")
    tile = 64
    # ink_v8.py uses the surface CT slice (12:24 center layer) and admits tiles
    # with >=25% CT coverage on its global 21-pixel origin grid.
    points = ahn.positions(np.asarray(stack_hwd[:, :, 20]) > 0, 0.25, stride=21)
    if output_rect is not None:
        x0, y0, x1, y1 = output_rect
        points = points[(points[:, 0] + tile > y0) & (points[:, 0] < y1) &
                        (points[:, 1] + tile > x0) & (points[:, 1] < x1)]
    if not len(points):
        raise ValueError(f"No official A-hn tiles cover {progress_name}")
    # v8 uses layers 8..31 in stored order, uint8 clipped at 200, /255 in the
    # copied part_sums function; A-hn has one identity pass per seed.
    st = np.minimum(stack_hwd[:, :, 8:32], 200).astype(np.uint8, copy=False)
    model_dir = ROOT / "models/pherc0306b-ink-ahn"
    members = [model_dir / "checkpoints" / f"hn4_s{seed}_final" for seed in range(3)]
    hashes = [sha256(member / "model.safetensors") for member in members]
    if tuple(hashes) != AHN_SHA:
        raise ValueError(f"Published A-hn checkpoint hashes differ: {hashes}")
    params = json.loads((members[0] / "config.json").read_text())
    model = ahn.InkDetector(**params).eval().to("cuda")
    ensemble = np.zeros((height, width), np.float32)
    common_den = None
    for index, member in enumerate(members):
        model.load_state_dict(load_file(member / "model.safetensors"), strict=True)
        y_base, numerator, denominator = ahn.part_sums(
            model, st, points, "id", batch=4, device="cuda", nsig=3,
        )
        if common_den is None:
            common_den = denominator
        elif not np.array_equal(common_den, denominator):
            raise RuntimeError("A-hn seeds produced different official stitch weights")
        member_map = np.full((height, width), np.nan, np.float16)
        rows = slice(y_base, y_base + numerator.shape[0])
        region = np.divide(numerator, np.maximum(denominator, 1e-9),
                           out=np.zeros_like(numerator), where=denominator > 1e-9)
        member_map[rows] = np.where(denominator > 1e-9, region, np.nan).astype(np.float16)
        # submission/code/ink_v8.py writes each member map float16 before fuse_v7.
        ensemble += member_map.astype(np.float32)
        del member_map, numerator, denominator, region
        torch.cuda.empty_cache()
        print(f"A-hn seed {index}: {progress_name}, {len(points)} tiles complete", flush=True)
    del model
    ensemble = (ensemble / 3).astype(np.float16)
    path = work / "ahn_mean.f16.npy"
    saved = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16,
                                     shape=(height, width))
    saved[:] = ensemble
    saved.flush()
    return saved


def render_window(volume_path: Path, shape, output_path: Path, *, rect,
                  work: Path, progress_name: str):
    torch, fast, zoom, ahn = load_official_helpers()
    height, width = shape
    volume = np.stack([tifffile.memmap(volume_path / f"{i:02d}.tif", mode="r")
                       for i in range(41)], axis=0)
    volume = np.asarray(volume)
    stack_hwd = np.moveaxis(volume, 0, -1)
    trace = trace_map(volume, torch=torch, fast=fast, zoom=zoom, work=work,
                      progress_name=progress_name)
    ahn_map = ahn_ensemble(stack_hwd, rect, torch=torch, ahn=ahn, work=work,
                           progress_name=progress_name)
    valid = (volume[20] > 0) & np.isfinite(ahn_map)
    # Official fuse_v7: float32 product of float16 TRACE and float16 mean A-hn,
    # saved to float16 before the grey display rule.
    product = (trace.astype(np.float32) * ahn_map.astype(np.float32)).astype(np.float16)
    if rect is None:
        shown = np.ones((height, width), bool)
        shown_valid = valid
    else:
        x0, y0, x1, y1 = rect
        shown = np.zeros((height, width), bool)
        shown[y0:y1, x0:x1] = True
        shown_valid = valid & shown
    if not shown_valid.any():
        raise ValueError(f"No valid fused probability pixels in {progress_name}")
    lo, hi = np.percentile(product[shown_valid].astype(np.float32), [50, 99.9])
    if hi <= lo:
        raise ValueError(f"Degenerate official tone range for {progress_name}: {lo}, {hi}")
    gray = np.full((height, width), 255, np.uint8)
    tone = np.clip((product.astype(np.float32) - lo) / (hi - lo), 0, 1)
    gray[shown_valid] = np.rint(255 * (1 - tone[shown_valid])).astype(np.uint8)
    if rect is not None:
        x0, y0, x1, y1 = rect
        gray = gray[y0:y1, x0:x1]
    gray = np.ascontiguousarray(gray[::-1])  # official claim image's reading orientation
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), gray):
        raise OSError(f"Could not write official recipe image: {output_path}")
    return dict(path=str(output_path), output_shape=list(gray.shape), source_shape=[height, width],
                crop_xyxy=list(rect) if rect else None, valid_pixels=int(shown_valid.sum()),
                tone_median_p999=[float(lo), float(hi)],
                trace="TRACE v3B; forward (+n); centers 19,20,21; each 17 layers; overlap 0.5; TTA8",
                ahn="mean of hn4_s0/s1/s2; layers 8..31 ascending; 64 px, stride 21; >=25% center CT; ±3σ Gaussian; identity",
                fusion="float16 mean A-hn × float16 TRACE probability, float16 product",
                display="linear grayscale from shown-area median to p99.9; no threshold; vertically flipped to reading orientation")


def run_official_recipe(assembly: Path, reference_mesh: Path | None = None):
    start = perf_counter()
    assembly = Path(assembly)
    if reference_mesh:
        ref_work = reference_mesh / ".official_recipe_work"
        ref_work.mkdir(exist_ok=True)
        surface, shape = build_reference_stack(assembly, reference_mesh, ref_work)
        result_ref = render_window(surface, shape,
                                  reference_mesh / "official_recipe_reference.png",
                                  rect=None, work=ref_work, progress_name="reference")
    else:
        result_ref = None
    torch, _, _, _ = load_official_helpers()
    if not torch.cuda.is_available():
        raise RuntimeError("The official inference recipe requires CUDA/HIP GPU support")
    stack_dir = assembly / "surface_volume"
    # The official render spans 41 planes. AUTOTOAST sampled 65 at ±32, so its
    # official centered render is the unchanged 41-plane subset [12:53].
    if len(list(stack_dir.glob("*.tif"))) == 65:
        auto_work = assembly / ".official_recipe_work"
        auto_work.mkdir(exist_ok=True)
        auto_stack = auto_work / "surface_volume"
        auto_stack.mkdir(exist_ok=True)
        for i, source in enumerate(range(12, 53)):
            tifffile.imwrite(auto_stack / f"{i:02d}.tif",
                             tifffile.memmap(stack_dir / f"{source:02d}.tif", mode="r"))
        stack_dir = auto_stack
    shape = tifffile.imread(stack_dir / "20.tif").shape
    result_auto = render_window(stack_dir, shape,
                                assembly / "official_recipe_autotoast_crop.png",
                                rect=AUTO_CROP, work=assembly / ".official_recipe_work",
                                progress_name="AUTOTOAST")
    report = dict(source="SirProdigle/pherc0306b-first-letters", trace_checkpoint_sha256=TRACE_SHA,
                  ahn_checkpoint_sha256=list(AHN_SHA), reference=result_ref,
                  autotoast=result_auto, elapsed_seconds=perf_counter() - start,
                  ct_downloads=0)
    (assembly / "official_recipe_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
