"""Bounded PHerc0813 candidate sweep and native UV renders with calibrated v10."""
import argparse
from contextlib import closing
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from pipeline.common import NO_PATCH_GEOMETRY, atomic_json, environment, python_executable
from pipeline.ct import open_native_ct
from pipeline.geometry import sample_points, triangles
from pipeline.seed import SeedField, verified_span
from tools.audit_pherc0813_wraps import OFFSETS, mark_edges, models, predict_map, ridge_flags, surface
from tools.pilot_pherc0813_v9 import (
    OUTPUT as PILOT, ROOT, SIZE, Z_STOP, contrast, target_cfg, tile_starts,
)

OUTPUT = ROOT / "outputs/pherc0813_v10_letters"
CHECKPOINT = ROOT / "checkpoints/ink3d_v10/calibrated.pt"
PILOT_RUN = PILOT / "z6400_geometry"
PITCH = 9.362
EXPANSION = OUTPUT / "z6400_fullres/expanded"
CENTERS = ((2896, 3056, 2500), (2896, 3056, 3350), (2896, 3056, 4200),
           (4150, 3194, 5300), (5404, 3332, 6400), (5828, 3292, 7370),
           (6369, 3241, 8600), (6369, 3241, 9500), (6369, 3241, 10362))


def load_json(path):
    return json.loads(path.read_text())


def cube_low(center):
    return np.asarray(center) - SIZE // 2


def candidate_config(center, reader):
    cfg = target_cfg(center)
    safe_end = Z_STOP // int(reader.chunks[0]) * int(reader.chunks[0])
    # Keep the native ridge tiles and sampler halos inside safe chunks.
    cfg["z_bounds"][1] = min(cfg["z_bounds"][1], safe_end - 64)
    return cfg


class Volumetric:
    def __init__(self):
        import torch
        from tools.train_v10_ablation import gpu_setup, model
        from tools.train_dinovol_st_3d_ink import predict

        gpu_setup()
        self.torch, self.predict = torch, predict
        self.backbone, self.decoder = model()
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        with CHECKPOINT.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        expected_digest = load_json(ROOT / "outputs/ink3d_v10/final_report.json")["calibrated_sha256"]
        if digest != expected_digest:
            raise ValueError("Checkpoint differs from the final training report")
        expected = {name for name, _ in self.backbone.named_parameters()
                    if name.startswith((f"blocks.{len(self.backbone.blocks) - 1}.", "norm."))}
        missing, extra = self.backbone.load_state_dict(state["backbone_stage"], strict=False)
        if extra or set(state["backbone_stage"]) != expected or expected.intersection(missing):
            raise ValueError("Incomplete v10 fine-tuned stage")
        self.decoder.load_state_dict(state["decoder"])
        self.backbone.eval()
        self.decoder.eval()
        self.shift = state["calibration"]["logit_shift"]
        self.metadata = dict(checkpoint=str(CHECKPOINT.relative_to(ROOT)), checkpoint_sha256=digest,
                             epoch=state["epoch"], logit_shift=self.shift)
        axis = np.maximum(np.hanning(128).astype(np.float32), .025)
        self.blend = axis[:, None, None] * axis[None, :, None] * axis[None, None, :]

    def tile(self, ct):
        with self.torch.inference_mode():
            tile = self.torch.from_numpy(np.ascontiguousarray(ct)).cuda()[None, None]
            logits = self.predict(self.backbone, self.decoder, tile)
            return (logits - self.shift).sigmoid()[0, 0].cpu().numpy()

    def cube(self, ct):
        total = np.zeros(ct.shape, np.float32)
        weight = np.zeros_like(total)
        for start in product(tile_starts(), repeat=3):
            cut = tuple(slice(lo, lo + 128) for lo in start)
            total[cut] += self.tile(ct[cut]) * self.blend
            weight[cut] += self.blend
        return total / weight

    def project(self, reader, xyz, normal, mask):
        # Evaluate native tiles near the probes and blend their overlapping
        # predictions on the mesh before taking the maximum over depth.
        points = xyz[mask][None] + np.arange(-1, 2)[:, None, None] * normal[mask][None]
        flat = points.reshape(-1, 3)
        safe_end = Z_STOP // int(reader.chunks[0]) * int(reader.chunks[0])
        limits = reader.shape[::-1].copy()
        limits[2] = safe_end
        if np.any(flat < 0) or np.any(flat >= limits - 1):
            raise ValueError("Projection probes exceed bounded native CT")
        stride = 96
        keys = np.unique(np.floor(flat / stride).astype(int), axis=0)
        candidates = {tuple(np.clip(key * stride - 16, 0, limits - 128))
                      for shift in product((-1, 0, 1), repeat=3)
                      for key in keys + shift}
        tree = cKDTree(flat)
        work = []
        for low in sorted(candidates):
            ids = tree.query_ball_point(np.asarray(low) + 63.5, 63.5, p=np.inf)
            if ids:
                work.append((low, np.asarray(ids)))
        total = np.zeros(len(flat), np.float32)
        weight = np.zeros_like(total)
        for number, (origin, indices) in enumerate(work, 1):
            low = np.asarray(origin)
            local = flat[indices] - low
            prob = self.tile(reader.read(low, low + 128))
            measured = ndi.map_coordinates(prob, local[:, ::-1].T, order=1, prefilter=False)
            blend = np.maximum(np.sin(np.pi * local / 127) ** 2, 1e-5).prod(axis=1)
            total[indices] += measured * blend
            weight[indices] += blend
            if number % 50 == 0:
                print(f"Projected {number}/{len(work)} native tiles", flush=True)
        if np.any(weight == 0):
            raise RuntimeError("Uncovered mesh projection probe")
        result = np.zeros(mask.shape, np.float32)
        result[mask] = (total / weight).reshape(3, -1).max(axis=0)
        return result


def infer():
    model = Volumetric()
    atomic_json(OUTPUT / "checkpoint.json", model.metadata)
    with closing(open_native_ct(target_cfg(CENTERS[0]))) as reader:
        for center in CENTERS:
            low = cube_low(center)
            path = OUTPUT / f"z{center[2]}_probability.npy"
            if not path.exists():
                prob = model.cube(reader.read(low, low + SIZE))
                with path.with_suffix(".partial").open("wb") as stream:
                    np.save(stream, prob)
                path.with_suffix(".partial").replace(path)
            print(f"Scored 267³ at {center}", flush=True)


def geometry_stage(run, stage):
    with (run / f"{stage}.log").open("w") as log:
        status = subprocess.run(
            [python_executable(), str(ROOT / "pipeline" / f"{stage}.py"), "--output-dir", str(run)],
            cwd=ROOT, env=environment(), stdout=log, stderr=subprocess.STDOUT,
        ).returncode
    if status not in (0, NO_PATCH_GEOMETRY):
        raise RuntimeError(f"{run.name}/{stage} exited {status}, see {run / (stage + '.log')}")
    return status == 0


def grow(run):
    return (geometry_stage(run, "02_grow_vertical")
            and geometry_stage(run, "03_expand_and_certify"))


def expansion():
    selection = load_json(PILOT_RUN / "surface_selection.json")
    seed = next(s for s in load_json(PILOT_RUN / "seeds.json") if s["id"] == selection["seed"])
    cfg = target_cfg(CENTERS[4])
    cfg.update(xy_bounds=[3850, 1750, 6900, 5100], z_bounds=[5220, 7600],
               expand_steps=1024, max_seeds=1)
    EXPANSION.mkdir(parents=True, exist_ok=True)
    atomic_json(EXPANSION / "run_config.json", cfg)
    atomic_json(EXPANSION / "seeds.json", [seed])
    grow(EXPANSION)


def choose_candidate(center, reader):
    z = center[2]
    cfg = candidate_config(center, reader)
    low = cube_low(center)
    prob = np.load(OUTPUT / f"z{z}_probability.npy", mmap_mode="r")
    queries = np.stack(np.meshgrid(*(np.arange(a + 24, a + SIZE - 24, step)
                                     for a, step in zip(low, (12, 12, 16))), indexing="ij"),
                       axis=-1).reshape(-1, 3)
    queries = queries[queries[:, 2] < cfg["z_bounds"][1]]
    with SeedField(reader, cfg["xy_bounds"], cfg["z_bounds"]) as field:
        xyz, normal, geometry = field.query(queries)
        keep = (geometry > 0) & (abs(normal[:, 2]) <= .85)
        xyz, normal = xyz[keep], normal[keep]
        rank, peaks, mean, adjacent = contrast(prob, xyz - low, normal)
        # Leave enough vertical halo even when the upper crop extends past
        # the highest safe ribbon bound.
        eligible = (xyz[:, 2] >= cfg["z_bounds"][0]) & (xyz[:, 2] < cfg["z_bounds"][1])
        shortlist, buckets = [], set()
        for index in np.argsort(-rank, kind="stable"):
            if not eligible[index]:
                continue
            key = tuple(np.floor(xyz[index] / 32).astype(int))
            if key not in buckets:
                shortlist.append(index)
                buckets.add(key)
            if len(shortlist) == 48:
                break
        bounds = np.asarray(cfg["xy_bounds"]).reshape(2, 2)
        a = np.r_[bounds[0] + 4, cfg["z_bounds"][0]]
        b = np.r_[bounds[1] - 4, cfg["z_bounds"][1]]
        chains = []
        seeds = []
        if shortlist:
            midpoint = np.percentile(xyz[:, :2], (5, 95), axis=0).mean(axis=0).astype(np.float32)
            chains = field.trace_anchors(xyz[shortlist], normal[shortlist], a, b, midpoint)
        for i, chain in zip(shortlist, chains):
            chain = verified_span(chain, midpoint)
            if not chain:
                continue
            points, normals, supported = map(np.asarray, zip(*chain))
            seeds.append(dict(id=f"sheet_{len(seeds)+1:04d}", xyz=points.tolist(),
                              normals=normals.tolist(), supported=supported.tolist(),
                              seed_z=round(float(xyz[i, 2])), candidate_xyz=xyz[i].tolist(),
                              contrast=float(rank[i]), peak=float(peaks[i]), sheet_mean=float(mean[i]),
                              adjacent_mean=float(adjacent[i])))
            if len(seeds) == 2:
                break
    run = OUTPUT / f"sweep_z{z}"
    atomic_json(run / "run_config.json", cfg)
    atomic_json(run / "seeds.json", seeds)
    return dict(center_xyz=center, cube_low=low.tolist(), cube_high_exclusive=(low + SIZE).tolist(),
                ridge_candidates=len(xyz), peak_candidate_contrast=float(rank.max()) if len(rank) else None,
                verified_contrast=seeds[0]["contrast"] if seeds else None, run=run.name)


def wide_expansion():
    """Extend the original seed in both directions on the native CT ridge."""
    selection = load_json(PILOT_RUN / "surface_selection.json")
    original = next(s for s in load_json(PILOT_RUN / "seeds.json") if s["id"] == selection["seed"])
    cfg = target_cfg(CENTERS[4])
    cfg.update(xy_bounds=[1500, 1200, 7250, 6500], z_bounds=[5120, 7680],
               expand_steps=1024, max_seeds=1)
    original_xyz = np.asarray(original["xyz"], np.float32)
    original_normal = np.asarray(original["normals"], np.float32)
    anchor = np.argmin(np.linalg.norm(original_xyz - original["candidate_xyz"], axis=1))
    scroll_center = np.array([3974, 3974], np.float32)
    anchors = np.unique(np.r_[anchor, np.linspace(0, len(original_xyz) - 1, 7, dtype=int)])
    extended = []
    diagnostics = []
    with closing(open_native_ct(cfg)) as reader, SeedField(reader, cfg["xy_bounds"], cfg["z_bounds"]) as field:
        for center in (scroll_center, None):
            chains = field.trace_anchors(original_xyz[anchors], original_normal[anchors],
                                         [1504, 1204, 5120], [7246, 6496, 7680], center)
            for index, raw in zip(anchors, chains):
                chain = verified_span(raw, scroll_center)
                retained = bool(chain and (np.linalg.norm(
                    np.asarray([p for p, _, _ in chain]) - original_xyz[index], axis=1) < 2).any())
                diagnostics.append(dict(anchor_column=int(index), cylindrical=center is not None,
                                        raw_columns=len(raw), verified_columns=len(chain), anchor_retained=retained))
                if retained and len(chain) > len(original_xyz):
                    extended.append(chain)
    run = EXPANSION.parent / "expanded_wide"
    atomic_json(run / "run_config.json", cfg)
    atomic_json(run / "attempt.json", dict(verified_extended_chain=bool(extended), trials=diagnostics))
    if extended:
        points, normals, supported = map(np.asarray, zip(*max(extended, key=len)))
        seed = dict(original, xyz=points.tolist(), normals=normals.tolist(), supported=supported.tolist(),
                    seed_z=round(float(np.median(points[:, 2]))))
        atomic_json(run / "seeds.json", [seed])
        grow(run)


def save_image(path, image, mask, probability=False):
    if probability:
        image = np.rint(np.clip(image, 0, 1) * 65535).astype(np.uint16)
    Image.fromarray(np.where(mask, image, 0)).save(path)


def prepare_surface(reader, folder, destination, *, pilot=False):
    destination.mkdir(parents=True, exist_ok=True)
    if pilot:
        selection = load_json(PILOT_RUN / "surface_selection.json")
        pilot_cfg = load_json(PILOT_RUN / "run_config.json")
        if pilot_cfg["native_z_stop"] != Z_STOP or pilot_cfg["profile"]["source"] != reader.manifest["identity"]["source"]:
            raise ValueError("Pilot stack does not use the bounded pinned CT source")
        cut = tuple(slice(*pair) for pair in selection["window_vu"])
        xyz, normal, valid = surface(folder, cut)
        cut = tuple(slice(s.start, s.start + length) for s, length in zip(cut, valid.shape))
        with np.load(PILOT_RUN / "studio_input.npz") as data:
            stack, covered, support = (data[k] for k in ("stack", "covered", "support"))
        if support.sum() != 171234 or not np.all(valid[support] & covered[support]):
            raise ValueError("Original pilot window no longer matches certified coverage")
    else:
        xyz, normal, valid = surface(folder)
        stack, covered = sample_points(reader, xyz, normal, valid, OFFSETS)
        passing = np.zeros(valid.shape, bool)
        # Bound allocations from full-resolution profile diagnostics.
        for start in range(0, len(valid), 128):
            stop = min(start + 128, len(valid))
            lo, hi = max(0, start-1), min(stop+1, len(valid))
            window = slice(lo, hi)
            near, competing, switch = ridge_flags(stack[:, window], covered[window])
            bad, _ = mark_edges(xyz[window], normal[window], covered[window])
            passing[start:stop] = (covered[window] & near & ~competing & ~switch & ~bad)[start-lo:stop-lo]
        labels, count = ndi.label(passing)
        if not count:
            return None
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        support = labels == counts.argmax()
        cut = ndi.find_objects(support.astype(np.uint8))[0]
        xyz, normal = xyz[cut], normal[cut]
        stack, covered, support = stack[:, cut[0], cut[1]], covered[cut], support[cut]

    # Sum supported mesh cells in batches to avoid a full triangle buffer.
    area = 0.0
    for start in range(0, len(support) - 1, 128):
        tri = triangles(xyz[start:start+129], support[start:start+129])
        area += np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1).sum(dtype=np.float64) / 2
    points = xyz[support]
    summary = dict(mesh=str(folder.relative_to(ROOT)), window_vu=[[s.start, s.stop] for s in cut],
                   height=int(support.shape[0]), width=int(support.shape[1]), pitch_um=PITCH,
                   support_pixels=int(support.sum()), supported_mesh_cm2=area * (PITCH / 10000)**2,
                   supported_uv_cm2=int(support.sum()) * (PITCH / 10000)**2,
                   native_z_min=float(points[:, 2].min()), native_z_max=float(points[:, 2].max()),
                   native_z_stop=Z_STOP, certified_vertices=int(valid.sum()) if not pilot else selection["certified_vertices"])
    temporary = destination / "surface_input.partial"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, xyz=xyz, normal=normal, stack=stack, covered=covered, support=support)
    temporary.replace(destination / "surface_input.npz")
    save_image(destination / "ct_d0.png", stack[12], support)
    save_image(destination / "support.png", support.astype(np.uint8) * 255, support)
    atomic_json(destination / "geometry.json", summary)
    print(destination.name, summary, flush=True)
    return summary


def prepare_pilot():
    with closing(open_native_ct(target_cfg(CENTERS[4]))) as reader:
        prepare_surface(reader, PILOT_RUN / "surfaces/sheet_0002", EXPANSION.parent, pilot=True)
        for run in (EXPANSION, EXPANSION.parent / "expanded_wide"):
            sheet = run / "surfaces/sheet_0002"
            if (sheet / "geometry_certificate.json").exists() and load_json(sheet / "geometry_certificate.json")["certified"]:
                prepare_surface(reader, sheet, run)


def sweep():
    with closing(open_native_ct(target_cfg(CENTERS[0]))) as reader:
        ranking = [choose_candidate(center, reader) for center in CENTERS]
        ranking.sort(key=lambda row: -1 if row["verified_contrast"] is None else row["verified_contrast"], reverse=True)
        for rank, row in enumerate(ranking, 1):
            row["rank"] = rank
        atomic_json(OUTPUT / "ranking.json", ranking)
        selected = 0
        for row in ranking:
            if selected == 3 or row["verified_contrast"] is None:
                break
            run = OUTPUT / row["run"]
            row["grown"] = grow(run)
            if row["grown"]:
                for seed in load_json(run / "seeds.json"):
                    sheet = run / "surfaces" / seed["id"]
                    certificate = sheet / "geometry_certificate.json"
                    if not certificate.exists() or not load_json(certificate)["certified"]:
                        continue
                    destination = OUTPUT / "top_fullres_strips" / f"rank{row['rank']:02d}_z{row['center_xyz'][2]}"
                    summary = prepare_surface(reader, sheet, destination)
                    if summary is not None:
                        row.update(strip=str(destination.relative_to(OUTPUT)), sheet=seed["id"],
                                   selected_seed_contrast=seed["contrast"], geometry=summary)
                        selected += 1
                        break
            atomic_json(OUTPUT / "ranking.json", ranking)


def render(paths):
    model = Volumetric()
    with closing(open_native_ct(target_cfg(CENTERS[4]))) as reader:
        for path in paths:
            metadata = path / "v10_projection.json"
            if ((path / "v10_3d.png").exists() and metadata.exists()
                    and load_json(metadata).get("tile_blend") == "hann"):
                continue
            with np.load(path / "surface_input.npz") as data:
                xyz, normal, support = (data[k] for k in ("xyz", "normal", "support"))
            projected = model.project(reader, xyz, normal, support)
            save_image(path / "v10_3d.png", projected, support, probability=True)
            atomic_json(metadata, dict(
                **model.metadata, native_offsets=[-1, 0, 1], reduction="max",
                native_context=128, tile_stride=96, tile_blend="hann", p50=float(np.median(projected[support])),
                p99=float(np.quantile(projected[support], .99))))
            print(f"Rendered v10 {path}", flush=True)


def render_surface_models(paths, *, sharp_pair=False):
    recipes = None
    for path in paths:
        pilot = path == EXPANSION.parent
        offsets = (1,) if sharp_pair else (-1, 0, 1) if pilot else (0,)
        jobs = [(f"studio_minus_n_d{d:+d}", d, -1, True) for d in offsets]
        if pilot or sharp_pair:
            jobs.append(("ink_9um_plus_n_d0", 0, 1, False))
        missing = [job for job in jobs if not (path / f"{job[0]}.png").exists()]
        if not missing:
            continue
        if recipes is None:
            recipes = models()
        with np.load(path / "surface_input.npz") as data:
            stack, covered, support = (data[k] for k in ("stack", "covered", "support"))
        for name, d, sign, is_studio in missing:
            destination = path / f"{name}.png"
            prob = predict_map(stack, covered, recipes[0 if is_studio else 1], d, sign, studio=is_studio)
            save_image(destination, prob, support, probability=True)
            print(f"Rendered {destination}", flush=True)


def sharp_letter_check():
    paths = [EXPANSION.parent]
    for z in (2500, 7370):
        path, = (OUTPUT / "top_fullres_strips").glob(f"*_z{z}")
        paths.append(path)
    render_surface_models(paths, sharp_pair=True)

    side = 128
    names = ("studio_minus_n_d+1.png", "ink_9um_plus_n_d0.png")
    left, top, step = 88, 48, side + 12
    canvas = Image.new("RGB", (left + 2 * step, top + 3 * step), "#22252b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    for column, name in enumerate(("Studio -n, d = +1", "ink_9um +n, d = 0")):
        draw.text((left + column * step, 26), name, fill="white", font=font)
    draw.text((12, 7), "PHerc0813  |  native UV  |  9.362 um/px", fill="white", font=font)
    metadata = []
    for row, (z, path) in enumerate(zip((6400, 2500, 7370), paths)):
        support = np.asarray(Image.open(path / "support.png")) > 0
        maps = [np.asarray(Image.open(path / name), dtype=np.float32) / 65535 for name in names]
        coverage = ndi.uniform_filter(support.astype(np.float32), side, mode="constant")
        count = np.maximum(coverage, 1e-6)
        contrast = np.zeros_like(coverage)
        local_support = np.maximum(ndi.gaussian_filter(support.astype(np.float32), 3), 1e-6)
        for probability in maps:
            background = ndi.gaussian_filter(probability * support, 3) / local_support
            detail = (probability - background) * support
            second = ndi.uniform_filter(detail**2, side, mode="constant") / count
            contrast += np.sqrt(np.maximum(second, 0))
        half = side // 2
        interior = np.s_[half:support.shape[0]-half+1, half:support.shape[1]-half+1]
        score = np.where(coverage[interior] >= 0.55, contrast[interior], -np.inf)
        if not np.isfinite(score).any():
            raise ValueError(f"No supported {side}-pixel window at Z={z}")
        v, u = (int(i) for i in np.unravel_index(score.argmax(), score.shape))
        cut = np.s_[v:v+side, u:u+side]
        valid = support[cut]
        y = top + row * step
        draw.text((12, y + 54), f"Z {z:,}", fill="white", font=font)
        panels = []
        for column, (name, image) in enumerate(zip(names, maps)):
            probability = image[cut]
            low, high = map(float, np.percentile(probability[valid], (2, 98)))
            gray = np.rint(255 * np.clip((probability - low) / max(high - low, 1e-6), 0, 1)).astype(np.uint8)
            panel = np.repeat(gray[..., None], 3, axis=-1)
            panel[~valid] = (34, 37, 43)
            canvas.paste(Image.fromarray(panel), (left + column * step, y))
            panels.append(dict(source=str((path / name).relative_to(OUTPUT)), display_probability=[low, high]))
        metadata.append(dict(z=z, crop_vu=[[v, v + side], [u, u + side]],
                             support_fraction=float(valid.mean()), panels=panels))
    canvas.save(OUTPUT / "studio_sharp_letter_check.png")
    atomic_json(OUTPUT / "studio_sharp_letter_check.json", dict(
        pixel_scale=1, pitch_um=PITCH, contrast="Sum of masked high-pass probability RMS, Gaussian sigma 3 px",
        minimum_support_fraction=0.55, display_percentiles=[2, 98], rows=metadata))


def verify_outputs():
    ranking = load_json(OUTPUT / "ranking.json")
    strips = [OUTPUT / row["strip"] for row in ranking if "strip" in row]
    if len(ranking) != len(CENTERS) or len(strips) != 3:
        raise RuntimeError("Expected all nine crop scores and three certified strips")
    pilot = EXPANSION.parent
    expansions = [p for p in (EXPANSION, pilot / "expanded_wide") if (p / "geometry.json").exists()]
    if not expansions:
        raise RuntimeError("Missing supported expansion")
    renders = {}
    for path in (pilot, *expansions, *strips):
        geometry = load_json(path / "geometry.json")
        if path == pilot and geometry["support_pixels"] != 171234:
            raise ValueError("Original pilot support count changed")
        expected = {"ct_d0", "support", "v10_3d"}
        if path == pilot:
            expected.update({"ink_9um_plus_n_d0", *(f"studio_minus_n_d{d:+d}" for d in (-1, 0, 1))})
        elif path in expansions:
            expected.add("studio_minus_n_d+0")
        panels = {}
        with Image.open(path / "support.png") as im:
            mask = np.array(im) != 0
        if mask.sum() != geometry["support_pixels"]:
            raise ValueError(f"Inconsistent support in {path}")
        for name in sorted(expected):
            with Image.open(path / f"{name}.png") as im:
                im.load()
                if im.size != (geometry["width"], geometry["height"]):
                    raise ValueError(f"Incorrect dimensions for {path / name}")
                pixels = np.asarray(im)
            if np.any(pixels[~mask]):
                raise ValueError(f"Nonzero values outside support for {path / name}")
            if name not in {"support", "ct_d0"}:
                p50, p99 = np.quantile(pixels[mask] / 65535, (.5, .99))
                panels[name] = dict(p50=float(p50), p99=float(p99))
        projection = load_json(path / "v10_projection.json")
        if projection["tile_blend"] != "hann":
            raise ValueError(f"Unblended projection at {path}")
        renders[str(path.relative_to(OUTPUT))] = dict(
            **geometry, projection=projection, probability_panels=panels)
    atomic_json(OUTPUT / "report.json", dict(
        source=target_cfg(CENTERS[4])["profile"]["source"], native_z_stop=Z_STOP,
        last_permitted_chunk_end_exclusive=10496, crop_size=SIZE, ranking=ranking, renders=renders,
        wide_expansion_attempt=load_json(pilot / "expanded_wide/attempt.json"),
        expanded_at_least_4_cm2=any(renders[str(p.relative_to(OUTPUT))]["supported_mesh_cm2"] >= 4
                                   for p in expansions)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = ("expansion", "wide-expansion", "prepare-pilot", "infer", "sweep",
              "pilot-volumetric", "pilot-surface", "strip-volumetric", "verify")
    parser.add_argument("stage", choices=("all", *stages, "sharp-letter-check"), default="all", nargs="?")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        for stage in stages:
            subprocess.run([python_executable(), __file__, stage], cwd=ROOT, env=environment(), check=True)
    elif args.stage.startswith("pilot-"):
        paths = [p for p in (EXPANSION.parent, EXPANSION, EXPANSION.parent / "expanded_wide")
                 if (p / "surface_input.npz").exists()]
        (render if args.stage.endswith("volumetric") else render_surface_models)(paths)
    elif args.stage == "strip-volumetric":
        render(sorted(p.parent for p in (OUTPUT / "top_fullres_strips").glob("*/surface_input.npz")))
    elif args.stage == "sharp-letter-check":
        sharp_letter_check()
    else:
        {"expansion": expansion, "wide-expansion": wide_expansion, "prepare-pilot": prepare_pilot,
         "infer": infer, "sweep": sweep, "verify": verify_outputs}[args.stage]()


if __name__ == "__main__":
    main()
