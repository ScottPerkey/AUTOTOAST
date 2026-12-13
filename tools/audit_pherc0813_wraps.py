"""Audit native CT support for PHerc0813 surface charts and compare surface ink."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.stats import rankdata

from benchmarks.presets import W074_CROP
from pipeline.common import NO_PATCH_GEOMETRY, atomic_json, environment, python_executable
from pipeline.ct import NativeCT, open_native_ct
from pipeline.geometry import sample_points
from pipeline.profiles import ROOT, resolve_profile

BASE = ROOT / "outputs/pherc0813_wide_arc_test/stitched"
CONTROL = ROOT / "outputs/pherc0306b_w074_full/stitched/assembly_0001"
OUTPUT = ROOT / "outputs/pherc0813_first_letters_audit"
OFFSETS = np.arange(-12, 13)
PITCH = 9.362
STRIDE = 8


def surface(folder, region=np.s_[:, :]):
    return tuple(np.load(folder / f"{key}.npy", mmap_mode="r")[region]
                 for key in ("xyz", "normals", "valid"))


def mark_edges(xyz, normals, valid):
    rejected = np.zeros_like(valid)
    counts = []
    for axis in (0, 1):
        a, b = (np.s_[:-1], np.s_[1:]) if axis == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        delta = xyz[b] - xyz[a]
        dot = np.einsum("ijk,ijk->ij", normals[a], normals[b])
        normal_step = np.einsum("ijk,ijk->ij", delta, normals[a])
        bad = (np.linalg.norm(delta, axis=-1) > 2.5) | (abs(normal_step) > 1.5) | (dot < 0.5)
        bad &= valid[a] & valid[b]
        rejected[a] |= bad
        rejected[b] |= bad
        counts.append(int(bad.sum()))
    return rejected, counts


def ridge_flags(stack, covered):
    smoothed = ndi.gaussian_filter1d(stack.astype(np.float32), 0.7, axis=0)
    peaks = (smoothed[1:-1] > smoothed[:-2]) & (smoothed[1:-1] >= smoothed[2:])
    dark_left = ndi.minimum_filter1d(smoothed, 5, axis=0, origin=2)[1:-1]
    dark_right = ndi.minimum_filter1d(smoothed, 5, axis=0, origin=-2)[1:-1]
    peaks &= smoothed[1:-1] - np.maximum(dark_left, dark_right) >= 7
    depth = OFFSETS[1:-1, None, None]
    central = peaks & (abs(depth) <= 2)
    closest = np.argmin(np.where(central, abs(depth), 99), axis=0)
    position = OFFSETS[1:-1][closest]
    near = central.any(axis=0)
    competitors = (peaks & (abs(depth - position) >= 2)
                   & (abs(depth - position) <= 4)).any(axis=0)
    switch = np.zeros_like(covered)
    for a, b in ((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])):
        change = near[a] & near[b] & covered[a] & covered[b] & (abs(position[a] - position[b]) >= 3)
        switch[a] |= change
        switch[b] |= change
    return near, competitors, switch


def sections(reader, xyz, valid, strata, out):
    """Save native fixed-Y X–Z and fixed-X Y–Z views at distributed UV anchors."""
    uv = np.argwhere(valid[::STRIDE, ::STRIDE])
    targets = []
    for name, mask in strata.items():
        hits = uv[mask[tuple(uv.T)]]
        if len(hits):
            targets.extend((name, p * STRIDE) for p in hits[np.linspace(0, len(hits)-1, min(6, len(hits))).astype(int)])
    if not targets:
        return []
    montage = Image.new("RGB", (353, 184 * len(targets)), "#22252b")
    draw = ImageDraw.Draw(montage)
    flat = xyz[valid]
    records = []
    for index, (name, (v, u)) in enumerate(targets):
        center = np.rint(xyz[v, u]).astype(int)
        record = dict(category=name, uv=[int(u), int(v)], xyz=center.tolist(), cuts={})
        draw.text((4, 184 * index), f"{name} | u={u} v={v} | X-Z then Y-Z", fill="white")
        for column, fixed in enumerate((1, 0)):
            low, high = center - 80, center + 81
            low[fixed], high[fixed] = center[fixed], center[fixed] + 1
            axis = ("YZ", "XZ")[fixed]
            slab = flat[(np.abs(flat[:, fixed] - center[fixed]) < .65)
                        & ((flat >= low - 1) & (flat < high + 1)).all(axis=1)]
            try:
                ct = reader.read(low, high).squeeze()
            except FileNotFoundError:
                record["cuts"][axis] = False
                continue
            image = Image.fromarray(ct).convert("RGB")
            overlay = ImageDraw.Draw(image)
            for point in np.rint(slab - low).astype(int):
                overlay.point((point[1 - fixed], point[2]), fill=(255, 90, 55))
            montage.paste(image, (4 + 174 * column, 184 * index + 18))
            record["cuts"][axis] = True
        records.append(record)
    montage.save(out / "native_sections.png")
    return records


def audit(folder, reader, out):
    xyz, normals, valid = surface(folder)
    rejected, edges = mark_edges(xyz, normals, valid)
    grid = np.s_[::STRIDE, ::STRIDE]
    stack, covered = sample_points(reader, xyz[grid], normals[grid], valid[grid], OFFSETS, partial=True)
    ridge, competing, switch = ridge_flags(stack, covered)
    flags = dict(missing_ct=valid[grid] & ~covered, missing_center_ridge=covered & ~ridge,
                 nearby_double_ridge=covered & ridge & competing, ridge_switch=covered & switch)
    good = valid[grid] & ~np.logical_or.reduce(list(flags.values()))
    # Every native UV pixel still has to pass the full-resolution edge test.
    support = np.repeat(np.repeat(good, STRIDE, axis=0), STRIDE, axis=1)[:valid.shape[0], :valid.shape[1]]
    support = valid & support & ~ndi.maximum_filter(rejected, size=2 * STRIDE + 1)
    labels, n = ndi.label(support)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    components = np.flatnonzero(sizes >= 10000)
    regions = []
    boxes = ndi.find_objects(labels, max_label=n)
    for tag in sorted(components, key=lambda t: sizes[t], reverse=True):
        v, u = boxes[tag - 1]
        regions.append(dict(component=int(tag), pixels=int(sizes[tag]),
                            uv=[u.start, v.start, u.stop, v.stop]))
    pictures = sections(reader, xyz, valid, {"supported": good, **flags}, out)
    np.savez_compressed(out / "wrap_mask.npz", support=support, components=labels,
                        grid_stride=STRIDE, **flags)
    result = dict(valid_pixels=int(valid.sum()), suspect_edges_v_u=edges,
                  native_profiles=int(covered.sum()), profile_flags={k: int(v.sum()) for k,v in flags.items()},
                  supported_pixels=int(support.sum()), substantial_components=regions, sections=pictures)
    atomic_json(out / "wrap_report.json", result)
    print(folder.name, {k:v for k,v in result.items() if k not in {"sections","substantial_components"}},
          flush=True)
    return result


def run_geometry():
    reader = open_native_ct(dict(scan="PHerc0813", offline=True))
    results = {}
    try:
        for folder in sorted(BASE.glob("assembly_000[1-4]")):
            out = OUTPUT / folder.name
            out.mkdir(parents=True, exist_ok=True)
            results[folder.name] = audit(folder, reader, out)
    finally:
        reader.close()
    if len(results) != 4:
        raise ValueError("Expected four PHerc0813 assemblies")
    atomic_json(OUTPUT / "wrap_report.json", results)
    summarize_support()


def summarize_support():
    """Render the full UV support and measure a conservative square footprint."""
    import cv2

    result = {}
    for folder in sorted(BASE.glob("assembly_000[1-4]")):
        out = OUTPUT / folder.name
        valid = surface(folder)[2]
        with np.load(out / "wrap_mask.npz") as data:
            support = data["support"]
            canvas = np.zeros((*valid.shape, 3), np.uint8)
            canvas[valid] = (112, 80, 60)
            canvas[support] = (64, 172, 142)
            display = Image.fromarray(canvas)
            display.thumbnail((1300, 1300))
            display.save(out / "wrap_support.png")
            distance = cv2.distanceTransform(np.pad(support.astype(np.uint8), 1),
                                             cv2.DIST_C, 3)
            half = int(distance.max())
            square = 2 * half - 1 if half else 0
            # A maximal even square is feasible exactly when a 2×2 block
            # of centers all admit the maximal odd square.
            maxima = distance == half
            if half and (maxima[:-1,:-1] & maxima[1:,:-1] & maxima[:-1,1:] & maxima[1:,1:]).any():
                square += 1
            result[folder.name] = dict(supported_pixels=int(support.sum()),
                                      largest_fully_supported_square_px=square,
                                      largest_fully_supported_square_mm=square * PITCH / 1000)
    atomic_json(OUTPUT / "wrap_support_summary.json", result)

def scout():
    """Probe five depth bands and three interior radii, then trace five ROIs."""
    from contextlib import closing
    import subprocess

    from tools.scout_clean_region import footprint, probe, slab_plan

    out = OUTPUT / "scout"
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
    else:
        profile = resolve_profile({"scan": "PHerc0813"})
        source = profile["source"].rsplit("/", 1)[0] + "/5"
        with closing(open_native_ct(dict(scan="PHerc0813", offline=True))) as reader:
            metadata = json.loads(reader.request("../5/.zarray"))
            with closing(NativeCT(cache=out / "pyramid", source=source, metadata=metadata)) as coarse:
                plan = []
                for z, preferred in zip((4200, 6400, 8600, 11000, 13800), (.45, .60, .74, .53, .67)):
                    center, angles, radius = footprint(coarse, z)
                    hits = []
                    for direction in np.linspace(-np.pi, np.pi, 16, endpoint=False):
                        outer = radius[np.cos(angles - direction) >= np.cos(np.pi / 12)]
                        if not len(outer):
                            continue
                        normal = np.array([np.cos(direction), np.sin(direction)])
                        for fraction in (preferred - .06, preferred, preferred + .06):
                            xy = center + fraction * np.percentile(outer, 97) * normal
                            xyz = np.rint([*xy, z]).astype(int)
                            bounds, inputs = slab_plan(xyz, normal)
                            score = probe(reader.read(*bounds), *inputs, bright_only=True)
                            hits.append((score, float(fraction), xyz.tolist()))
                    score, fraction, xyz = max(hits)
                    plan.append(dict(center_xyz=xyz, radial_fraction=fraction,
                                     coherence_matches=score[0], mean_coherence=score[1],
                                     median_neighbor_separation=score[2], sites=len(hits)))
                coarse.flush()
        atomic_json(plan_path, plan)
    results = []
    for i, target in enumerate(plan, 1):
        x, y, z = target["center_xyz"]
        run = out / f"target_{i:02d}"
        run.mkdir(exist_ok=True)
        command = [python_executable(), str(ROOT / "pipeline/run_pipeline.py"), "--output-dir", str(run),
                   "--scan", "PHerc0813", "--xy-bounds", *map(str, (x-320,y-320,x+320,y+320)),
                   "--z-bounds", str(z-320), str(z+320), "--seed-z", str(z),
                   "--stages", "1,2,3", "--offline", "--no-tile-patches", "--no-ink-product",
                   "--max-seeds", "2", "--expand-steps", "224", "--fit-iterations", "32",
                   "--min-ridge-support", ".15"]
        if (run / "03_report.json").exists():
            status = 0
        else:
            with (run / "run.log").open("w") as log:
                status = subprocess.run(command, cwd=ROOT, env=environment(), stdout=log,
                                        stderr=subprocess.STDOUT, timeout=360).returncode
        if status not in (0, NO_PATCH_GEOMETRY):
            raise RuntimeError(f"Scout {run.name} failed with status {status}; see {run / 'run.log'}")
        folders = sorted((run / "surfaces").glob("sheet_*"))
        results.append(dict(**target, target=run.name, status=status, sheets=[p.name for p in folders]))
        print(run.name, results[-1], flush=True)
        atomic_json(out / "traces.json", results)

INK_SHA = "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"


def models():
    import torch

    from pipeline.infer import load_studio_model

    organizer = ROOT / "checkpoints/organizer"
    upstream = organizer / "villa-ink"
    sys.path[:0] = [str(upstream / x) for x in ("ink-detection", "vesuvius/src")]
    from koine_machines.inference.infer import (
        TargetHeadWrapper, inference_depth_from_config, infer_target_name_from_config,
        normalize_training_config_for_inference, roi_size_from_config,
    )
    from koine_machines.models.input_padding import configured_input_pad_depth
    from koine_machines.models.make_model import make_model
    from vesuvius.image_proc.intensity.normalization import normalize_robust

    path = organizer / "step-075000.pth"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != INK_SHA:
            raise ValueError("Organizer ink_9um SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = normalize_training_config_for_inference(payload["config"])
    independent = make_model(config)
    independent.load_state_dict(payload["model"], strict=True)
    independent = TargetHeadWrapper(independent, target_name=infer_target_name_from_config(config),
                                    input_pad_depth_to=configured_input_pad_depth(config))
    depth = inference_depth_from_config(config)
    if depth != 17:
        raise ValueError(f"Expected 17 organizer model planes, got {depth}")
    _, studio = load_studio_model(torch)
    return ((studio, 128, np.arange(7, -9, -1), lambda tile: np.minimum(tile, 200).astype(np.float32) / 255),
            (independent.cuda().eval(), roi_size_from_config(config), np.arange(-8, 9), normalize_robust))


def predict_studio(model, planes, valid, preprocess):
    """Predict in 128-pixel Studio tiles with a 96-pixel step and tapered overlap."""
    import torch

    from pipeline.infer import studio_hann

    height, width = valid.shape
    planes[:, ~valid] = 0
    padded = np.pad(planes, ((0, 0), (16, 16 + (-height % 96)),
                             (16, 16 + (-width % 96))), mode="reflect")
    windows = [(y, x) for y in range(0, height, 96) for x in range(0, width, 96)
               if valid[max(0, y-16):y+112, max(0, x-16):x+112].any()]
    result = np.zeros(padded.shape[1:], np.float32)
    weights = np.zeros_like(result)
    blend = studio_hann(128)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for first in range(0, len(windows), 2):
            group = windows[first:first + 2]
            tiles = np.stack([preprocess(padded[:, y:y+128, x:x+128]) for y, x in group])
            logits = model(torch.from_numpy(tiles)[:, None].cuda())
            probability = logits[:, 0].float().sigmoid().cpu().numpy()
            for (y, x), prediction in zip(group, probability):
                dst = np.s_[y:y+128, x:x+128]
                result[dst] += prediction * blend
                weights[dst] += blend
    cut = np.s_[16:16+height, 16:16+width]
    if np.any(weights[cut][valid] == 0):
        raise RuntimeError("Studio overlap left valid pixels uncovered")
    return np.divide(result[cut], weights[cut], where=weights[cut] > 0,
                     out=np.zeros(valid.shape, np.float32))

def predict_map(stack, valid, recipe, d, polarity, *, studio):
    import torch
    from pipeline.infer import studio_hann

    model, tile, depth, preprocess = recipe
    h, w = valid.shape
    planes = stack[12 + d + polarity * depth]
    if studio:
        return predict_studio(model, planes, valid, preprocess)
    blend = studio_hann(tile)
    acc = np.zeros(valid.shape, np.float32)
    weights = np.zeros_like(acc)
    windows = []
    for y in range(0, max(1, h - tile + tile // 2), tile // 2):
        for x in range(0, max(1, w - tile + tile // 2), tile // 2):
            y, x = min(y, max(0, h-tile)), min(x, max(0, w-tile))
            yh, xw = min(h-y, tile), min(w-x, tile)
            if valid[y:y+yh, x:x+xw].any():
                windows.append((y, x, yh, xw))
    batch_size = 4
    for first in range(0, len(windows), batch_size):
        group = windows[first:first + batch_size]
        batch = []
        for y, x, yh, xw in group:
            values = planes[:, y:y+yh, x:x+xw].copy()
            values[:, ~valid[y:y+yh, x:x+xw]] = 0
            values = np.pad(values, ((0,0), (0,tile-yh), (0,tile-xw)), mode="edge")
            batch.append(preprocess(values))
        inputs = torch.from_numpy(np.stack(batch))[:, None].cuda()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs).float()
        if tuple(logits.shape) != (len(group), 1, tile, tile):
            raise ValueError(f"Unexpected inference output shape {logits.shape}")
        for (y, x, yh, xw), prediction in zip(group, logits[:, 0].sigmoid().cpu().numpy()):
            acc[y:y+yh, x:x+xw] += prediction[:yh, :xw] * blend[:yh, :xw]
            weights[y:y+yh, x:x+xw] += blend[:yh, :xw]
    if np.any(weights[valid] == 0):
        raise RuntimeError("Surface inference left valid pixels uncovered")
    return np.divide(acc, weights, where=weights > 0, out=np.zeros_like(acc))


def fiber_angle(image, mask):
    """Fit the dominant nearly horizontal local fiber direction from CT gradients."""
    signal = ndi.gaussian_filter(image.astype(np.float32), (1.2, 5))
    dy, dx = np.gradient(signal)
    inside = ndi.minimum_filter(mask, size=13)
    if not inside.any():
        return 0.0
    angle = np.degrees(np.arctan2(-dx[inside], dy[inside]))
    angle = (angle + 90) % 180 - 90
    peaks, edges = np.histogram(angle, bins=np.arange(-45.5, 46.5), weights=np.hypot(dx[inside], dy[inside]))
    return float((edges[:-1] + .5)[np.argmax(ndi.gaussian_filter1d(peaks, 2))])


def rotate(image, angle, order=1):
    return ndi.rotate(image, angle, reshape=False, order=order, prefilter=False)


def masked_blur(image, mask, sigma):
    weight = ndi.gaussian_filter(mask.astype(np.float32), sigma)
    return ndi.gaussian_filter(image * mask, sigma) / np.maximum(weight, 1e-4)


def ink_features(prob, mask, angle, lag=None):
    measured = prob[mask]
    p05, p50, p95, p99 = np.percentile(measured, (5, 50, 95, 99))
    mask = rotate(mask, angle, order=0)
    prob = rotate(prob, angle)
    fine = masked_blur(prob, mask, 3)
    middle = masked_blur(prob, mask, 20)
    cloud = masked_blur(prob, mask, 90)
    core = mask & (ndi.gaussian_filter(mask.astype(np.float32), 16) >= .7)
    strokes = fine - middle
    # Lines should exhibit recurrent bands of localized stroke energy after
    # fiber alignment. Compare their row autocorrelation to the control.
    columns = np.maximum(core.sum(axis=1), 1)
    row = (abs(strokes) * core).sum(axis=1) / columns
    row -= ndi.gaussian_filter1d(row, 85)
    usable = columns > 30
    row *= usable
    lags = np.arange(70, min(550, len(row)//2))
    corr = []
    for k in lags:
        keep = usable[k:] & usable[:-k]
        a, b = row[k:][keep], row[:-k][keep]
        corr.append(float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)))
    if len(lags):
        sel = np.ones(len(lags), bool) if lag is None else abs(lags-lag) <= max(30, lag*.2)
        idx = int(np.argmax(np.where(sel, corr, -np.inf))) if np.any(sel) else int(np.argmax(corr))
        period, periodicity = int(lags[idx]), corr[idx]
    else:
        period, periodicity = None, 0.0
    stroke_rms = float(np.sqrt(np.mean(strokes[core]**2))) if core.any() else 0.0
    cloud_rms = float(np.sqrt(np.mean((middle-cloud)[core]**2))) if core.any() else 0.0
    return dict(p05=p05, p50=p50, p95=p95, p99=p99, contrast_p95_p05=p95-p05,
                contrast_p99_p50=p99-p50, stroke_rms=stroke_rms, cloud_rms=cloud_rms,
                line_period_px=period, periodicity=periodicity)


def best_windows(labels):
    """Find one window per scale, using a strip where the scout UV is short."""
    candidates = []
    h, w = labels.shape
    for mm in (10, 20):
        target = round(mm * 1000 / PITCH)
        height, width = min(h, target), min(w, target)
        if min(height, width) < 256 or (mm == 20 and min(height, width) < target):
            continue
        best = None
        for v in sorted({*range(0, h - height + 1, max(64, height // 4)), h - height}):
            for u in sorted({*range(0, w - width + 1, max(64, width // 4)), w - width}):
                counts = np.bincount(labels[v:v + height, u:u + width].ravel())
                counts[0] = 0
                tag = int(counts.argmax())
                item = (int(counts[tag]), u, v, tag)
                if best is None or item > best:
                    best = item
        count, u, v, tag = best
        if count and (mm == 10 or count == height * width):
            candidates.append((u, v, u + width, v + height, tag))
    return candidates


def tile_label(path, name, bounds, stack, valid, score_mask, recipes, *, control=None, pitch=PITCH):
    path.mkdir(parents=True, exist_ok=True)
    angle = fiber_angle(stack[12], valid)
    measurements = {}
    maps = {}
    scratch = path / ".predictions"
    scratch.mkdir(exist_ok=True)
    rotated_support = rotate(score_mask, angle, order=0)
    for model, recipe in zip(("studio", "ink_9um"), recipes):
        rows = []
        for polarity in (1, -1):
            for d in (-2, -1, 0, 1, 2):
                key = f"{model}_{polarity:+}_{d:+}"
                cached = scratch / f"{key}.npy"
                if cached.exists():
                    probability = np.load(cached)
                else:
                    probability = predict_map(stack, valid, recipe, d, polarity, studio=model == "studio")
                    temporary = cached.with_suffix(".partial")
                    with temporary.open("wb") as stream:
                        np.save(stream, probability)
                    temporary.replace(cached)
                print(f"{name} {key} complete", flush=True)
                reference = control[model] if control else None
                period = reference["line_period_px"] if reference else None
                lag = round(period * 8.64 / pitch) if period is not None else None
                stats = ink_features(probability, score_mask, angle, lag)
                strength = stats["stroke_rms"] / max(stats["stroke_rms"] + stats["cloud_rms"], 1e-6)
                stats.update(polarity=polarity, offset_native_voxels=d,
                             score=max(stats["periodicity"], 0) * strength * stats["stroke_rms"])
                rows.append(stats)
                maps[model, polarity, d] = probability
        best = max(rows, key=lambda r:r["score"])
        measurements[model] = dict(best=best, offsets=rows)
        print(name, model, best, flush=True)
    studio = measurements["studio"]["best"]
    independent = measurements["ink_9um"]["best"]
    a, b = (maps[model, best["polarity"], best["offset_native_voxels"]]
            for model, best in (("studio",studio), ("ink_9um",independent)))
    av = (a-masked_blur(a, score_mask, 20))[score_mask]
    bv = (b-masked_blur(b, score_mask, 20))[score_mask]
    agreement = float(np.corrcoef(av, bv)[0,1]) if min(av.std(),bv.std()) > 0 else 0
    score = float(np.sqrt(studio["score"] * independent["score"]) * max(0, agreement)
                  * np.sqrt(score_mask.mean()))
    for ident, image, window, stats in (("ct", stack[12], valid, None), ("studio",a,score_mask,studio),
                                        ("ink_9um",b,score_mask,independent)):
        low, high = np.percentile(image[window], (5, 95)) if stats is None else (stats["p50"], stats["p99"])
        panel = (255 * np.clip((image.astype(np.float32)-low) / max(high-low,1e-6),0,1)).astype(np.uint8)
        panel = rotate(panel, angle)
        panel[~(rotate(valid,angle,order=0) if ident == "ct" else rotated_support)] = 42
        Image.fromarray(panel).save(path / f"{ident}.png")
    np.savez_compressed(path / "probabilities.npz", valid=valid, scoring_support=score_mask,
                        **{f"{m}_{p:+}_{d:+}": image.astype(np.float16) for (m,p,d),image in maps.items()})
    result = dict(name=name, uv=list(bounds), pitch_um=pitch, fiber_rotation_deg=angle,
                  scorable_fraction=float(score_mask.mean()), highpass_agreement=agreement,
                  height_mm=valid.shape[0]*pitch/1000, width_mm=valid.shape[1]*pitch/1000,
                  score=score, models=measurements)
    atomic_json(path / "ink_report.json", result)
    for filename in scratch.glob("*.npy"):
        filename.unlink()
    scratch.rmdir()
    return result


def prepare_ink(stage):
    """Collect native surface stacks in a process that has not loaded Torch."""
    from contextlib import closing

    jobs = [(folder, OUTPUT / folder.name) for folder in sorted(BASE.glob("assembly_000[1-4]"))]
    if stage == "scout-ink":
        jobs = []
        for run in sorted((OUTPUT / "scout").glob("target_*")):
            sheets = sorted((run / "surfaces").glob("sheet_*"))
            if sheets:
                folder = max(sheets, key=lambda s: np.load(s / "valid.npy").sum())
                jobs.append((folder, run / folder.name))
    rows = []
    with closing(open_native_ct(dict(scan="PHerc0813", offline=True))) as reader:
        for folder, work in jobs:
            work.mkdir(parents=True, exist_ok=True)
            if not (work / "wrap_mask.npz").exists():
                audit(folder, reader, work)
            with np.load(work / "wrap_mask.npz") as wrap:
                labels = wrap["components"]
            for i, (u, v, x, y, tag) in enumerate(best_windows(labels), 1):
                path = work / f"window_{i:02d}"
                path.mkdir(exist_ok=True)
                stack_path = path / "surface_input.npz"
                if not stack_path.exists():
                    cut = np.s_[v:y, u:x]
                    xyz, normal, valid = surface(folder, cut)
                    stack, covered = sample_points(reader, xyz, normal, valid, OFFSETS, partial=True)
                    support = covered & (labels[cut] == tag)
                    if not support.any():
                        continue
                    temporary = stack_path.with_suffix(".partial")
                    with temporary.open("wb") as stream:
                        np.savez_compressed(stream, stack=stack, valid=covered, support=support)
                    temporary.replace(stack_path)
                rows.append(dict(name=str(path.relative_to(OUTPUT)), uv=[u, v, x, y]))
    atomic_json(OUTPUT / f"{stage}_windows.json", rows)


def ink(stage):
    import subprocess
    import tifffile

    if stage != "control":
        subprocess.run([python_executable(), str(Path(__file__).resolve()), f"prepare-{stage}"],
                       cwd=ROOT, env=environment(), check=True)
    recipes = models()
    path = OUTPUT / "control_w074"
    if not (path / "ink_report.json").exists():
        x0, y0, x1, y1 = control_bounds()
        cut = np.s_[y0:y1, x0:x1]
        valid = np.load(CONTROL / "inference_valid.npy")[cut]
        stack = np.stack([tifffile.memmap(CONTROL / "surface_volume" / f"{32+d:02d}.tif", mode="r")[cut]
                          for d in OFFSETS])
        tile_label(path, "PHerc0306B w074", (x0, y0, x1, y1), stack, valid, valid, recipes, pitch=8.64)
    control = {k: v["best"] for k, v in json.loads((path / "ink_report.json").read_text())["models"].items()}
    if stage == "control":
        return
    rows = []
    for job in json.loads((OUTPUT / f"{stage}_windows.json").read_text()):
        path = OUTPUT / job["name"]
        report = path / "ink_report.json"
        if report.exists():
            result = json.loads(report.read_text())
        else:
            with np.load(path / "surface_input.npz") as crop:
                result = tile_label(path, job["name"], job["uv"], crop["stack"], crop["valid"],
                                    crop["support"], recipes, control=control)
        rows.append(result)
    atomic_json(OUTPUT / f"{stage}_ranking.json", sorted(rows, key=lambda r: r["score"], reverse=True))
    montage()

def montage():
    rows = []
    for name in ("surface-ink", "scout-ink"):
        path = OUTPUT / f"{name}_ranking.json"
        if path.exists():
            rows.extend(json.loads(path.read_text()))
    rows.sort(key=lambda r:r["score"], reverse=True)
    rows = rows[:8]
    if not rows:
        return
    views = []
    identifiers = {}
    for i, row in enumerate(rows,1):
        name = f"Candidate {i:02d}"
        identifiers[name] = row["name"]
        panels = []
        for kind in ("ct", "studio", "ink_9um"):
            img = Image.open(OUTPUT / row["name"] / f"{kind}.png").convert("RGB")
            img.thumbnail((400, 400))
            panels.append(img)
        panel = Image.new("RGB", (1232, max(im.height for im in panels)+30), "#22252b")
        ImageDraw.Draw(panel).text((8,8), name, fill="white")
        for j, im in enumerate(panels):
            panel.paste(im, (8+j*408, 25))
        views.append(panel)
    atlas = Image.new("RGB", (1232, sum(im.height for im in views)+25), "#22252b")
    ImageDraw.Draw(atlas).text((8,6), "CT fiber view                              Ink view A                               Ink view B", fill="white")
    offset = 25
    for im in views:
        atlas.paste(im, (0, offset))
        offset += im.height
    atlas.save(OUTPUT / "top_candidates.png")
    atomic_json(OUTPUT / "candidate_key.json", identifiers)

def winning_reference():
    root = CONTROL.parents[1] / "reference"
    source = json.loads((root / "claim.json").read_text())["claim_box_image_px"]
    image = Image.open(root / "claim.png").convert("L")
    return np.array(image.crop(tuple(source[key] for key in ("x0", "y0", "x1", "y1"))))


def control_bounds():
    """Select a fixed-width positive window from the winning render before inference."""
    x0, y0, _, y1 = W074_CROP
    reference = winning_reference()
    width = round(10_000 / 8.64)
    cumulative = np.r_[0, (reference[8:-8] < 128).sum(axis=0).cumsum()]
    offset = int(np.argmax(cumulative[width:] - cumulative[:-width]))
    return x0 + offset, y0, x0 + offset + width, y1


def score_control_reference():
    """Measure separation against the aligned winning-render dark/bright regions."""
    path = OUTPUT / "control_w074"
    x0, y0, x1, y1 = json.loads((path / "ink_report.json").read_text())["uv"]
    u, v, _, _ = W074_CROP
    reference = winning_reference()[y0-v:y1-v, x0-u:x1-u]
    with np.load(path / "probabilities.npz") as volume:
        valid = volume["valid"].copy()
        if valid.shape != reference.shape:
            raise ValueError("Local w074 reference crop is out of registration")
        valid[:8] = valid[-8:] = False
        valid[:, :8] = valid[:, -8:] = False
        dark = valid & (reference < 128)
        bright = valid & (reference > 220)
        keep = dark | bright
        target = dark[keep]
        n_ink, n_background = int(dark.sum()), int(bright.sum())
        stats = {}
        for name in sorted(set(volume.files) - {"valid", "scoring_support"}):
            prediction = volume[name][keep].astype(np.float32)
            ink, background = prediction[target], prediction[~target]
            ranks = rankdata(prediction)
            auc = ((ranks[target].sum(dtype=np.float64) - n_ink*(n_ink+1)/2)
                   / (n_ink*n_background))
            stats[name] = dict(ink_mean=float(ink.mean()), background_mean=float(background.mean()),
                               contrast=float(ink.mean()-background.mean()), reference_proxy_auc=float(auc))
    atomic_json(path / "winning_reference_proxy.json",
                dict(dark_pixels=n_ink, bright_pixels=n_background, conditions=stats))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("geometry", "scout", "control", "surface-ink", "scout-ink", "support-summary", "control-reference",
                                          "prepare-surface-ink", "prepare-scout-ink"))
    args = parser.parse_args()
    if args.stage == "geometry":
        run_geometry()
    elif args.stage == "scout":
        scout()
    elif args.stage == "support-summary":
        summarize_support()
    elif args.stage == "control-reference":
        score_control_reference()
    elif args.stage.startswith("prepare-"):
        prepare_ink(args.stage.removeprefix("prepare-"))
    else:
        ink(args.stage)


if __name__ == "__main__":
    main()
