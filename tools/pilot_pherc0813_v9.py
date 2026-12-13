"""Compare guided and geometry-only single-sheet growth below native Z 10,500."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from pipeline.common import NO_PATCH_GEOMETRY, atomic_json, environment, python_executable
from pipeline.ct import open_native_ct
from pipeline.geometry import sample_points, unit
from pipeline.profiles import ROOT, resolve_profile
from pipeline.seed import SeedField, verified_span
from tools.audit_pherc0813_wraps import OFFSETS, mark_edges, predict_map, ridge_flags, surface

OUTPUT = ROOT / "outputs/pherc0813_v9_pilot"
V9 = ROOT / "checkpoints/ink3d_v9_dinovol_st/calibrated.pt"
TARGETS = ((2896, 3056, 4200), (5404, 3332, 6400))
SIZE = 267
Z_STOP = 10500
DEPTHS = (-1, 0, 1)
SIDES = (-1, 1)
METHODS = ("v9", "geometry")


def target_cfg(center):
    x, y, z = center
    return dict(scan="PHerc0813", profile=resolve_profile("PHerc0813"), source_level=0,
                native_z_stop=Z_STOP, offline=True, xy_bounds=[x-320, y-320, x+320, y+320],
                z_bounds=[z-320, z+320], seed_z=z, max_seeds=2, expand_steps=224,
                fit_iterations=32, ct_only=True, min_ridge_support=.15)


def tile_starts():
    # The trained model expects 128^3. The 32-voxel overlap and tapered weights
    # give all 267^3 native voxels predictions without changing model context.
    return (0, 96, SIZE - 128)


def infer(target):
    from itertools import product

    import torch

    from tools.train_v10_ablation import gpu_setup, model
    from tools.train_dinovol_st_3d_ink import predict

    gpu_setup()
    backbone, decoder = model()
    state = torch.load(V9, map_location="cpu", weights_only=True)
    missing, unexpected = backbone.load_state_dict(state["backbone_stage"], strict=False)
    expected = {name for name, _ in backbone.named_parameters()
                if name.startswith((f"blocks.{len(backbone.blocks) - 1}.", "norm."))}
    if unexpected or set(state["backbone_stage"]) != expected or expected.intersection(missing):
        raise ValueError("Invalid v9 fine-tuned stage")
    decoder.load_state_dict(state["decoder"])
    decoder.eval()
    shift = state["calibration"]["logit_shift"]
    low = np.array(target) - SIZE // 2
    with closing(open_native_ct(target_cfg(target))) as reader:
        ct = reader.read(low, low + SIZE)
    weights = np.maximum(np.hanning(128).astype(np.float32), .025)
    blend = weights[:, None, None] * weights[None, :, None] * weights[None, None, :]
    total = np.zeros(ct.shape, np.float32)
    cover = np.zeros_like(total)
    with torch.inference_mode():
        for start in product(tile_starts(), repeat=3):
            cut = tuple(slice(lo, lo + 128) for lo in start)
            tile = torch.from_numpy(np.ascontiguousarray(ct[cut])).cuda()[None, None]
            prob = (predict(backbone, decoder, tile) - shift).sigmoid()[0, 0].cpu().numpy()
            total[cut] += prob * blend
            cover[cut] += blend
    np.save(OUTPUT / f"z{target[2]}_v9_probability.npy", total / cover)
    with V9.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    atomic_json(OUTPUT / f"z{target[2]}_inference.json", dict(
        native_xyz_low=low.tolist(), native_xyz_high_exclusive=(low + SIZE).tolist(),
        source=target_cfg(target)["profile"]["source"], checkpoint=str(V9.relative_to(ROOT)),
        checkpoint_sha256=digest, epoch=state["epoch"], logit_shift=shift, tile_starts=list(tile_starts())))
    print(f"Scored native 267³ cube at Z {target[2]}", flush=True)


def contrast(prob, xyz, normals):
    t1 = unit(np.cross(normals, [0, 0, 1]))
    t2 = unit(np.cross(normals, t1))
    du, dv = np.meshgrid(np.arange(-12, 13, 4), np.arange(-12, 13, 4))
    plane = xyz[:, None] + du.ravel()[None, :, None] * t1[:, None] + dv.ravel()[None, :, None] * t2[:, None]

    def sample(depths):
        coords = plane[None] + np.array(depths)[:, None, None, None] * normals[None, :, None]
        return ndi.map_coordinates(prob, coords[..., ::-1].transpose(3, 0, 1, 2), order=1, prefilter=False)

    central = sample((-1, 0, 1)).max(axis=0)
    peak = np.quantile(central, .95, axis=1)
    sheet_mean = central.mean(axis=1)
    adjacent = sample((-6, -5, -4, 4, 5, 6)).max(axis=0).mean(axis=1)
    # Flat saturation has low peak-to-mean contrast. Strong adjacent
    # responses also reduce the fraction of signal localized on this sheet.
    score = (peak - sheet_mean) * np.clip(1 - adjacent / np.maximum(peak, 1e-6), 0, 1)
    return score, peak, sheet_mean, adjacent


def choose_seeds(target):
    cfg = target_cfg(target)
    z = target[2]
    low = np.array(target) - SIZE // 2
    prob = np.load(OUTPUT / f"z{z}_v9_probability.npy", mmap_mode="r")
    # Leave room for full tangent and normal probes even on oblique ridges.
    queries = np.stack(np.meshgrid(*(np.arange(a + 24, a + SIZE - 24, step)
                                     for a, step in zip(low, (12, 12, 16))), indexing="ij"), axis=-1).reshape(-1, 3)
    with closing(open_native_ct(cfg)) as reader, SeedField(reader, cfg["xy_bounds"], cfg["z_bounds"]) as field:
        xyz, normal, geometry = field.query(queries)
        keep = (geometry > 0) & (abs(normal[:, 2]) <= .85)
        xyz, normal, geometry = xyz[keep], normal[keep], geometry[keep]
        if not len(xyz):
            raise RuntimeError(f"No native CT ridge candidates at Z {z}")
        rank, peaks, mean, adjacent = contrast(prob, xyz - low, normal)
        bounds = np.asarray(cfg["xy_bounds"]).reshape(2, 2)
        chain_low = np.r_[bounds[0] + 4, cfg["z_bounds"][0]]
        chain_high = np.r_[bounds[1] - 4, cfg["z_bounds"][1]]
        center = np.percentile(xyz[:, :2], (5, 95), axis=0).mean(axis=0).astype(np.float32)
        for method, scores in zip(METHODS, (rank, geometry)):
            run = OUTPUT / f"z{z}_{method}"
            run.mkdir(exist_ok=True)
            seeds, trees, shortlist, buckets = [], [], [], set()
            for index in np.argsort(-scores, kind="stable"):
                key = tuple(np.floor(xyz[index] / 32).astype(int))
                if key not in buckets:
                    shortlist.append(index)
                    buckets.add(key)
                if len(shortlist) == 48:
                    break
            chains = field.trace_anchors(xyz[shortlist], normal[shortlist], chain_low, chain_high, center)
            for index, chain in zip(shortlist, chains):
                chain = verified_span(chain, center)
                if not chain:
                    continue
                points, normals, supported = map(np.asarray, zip(*chain))
                if any((tree.query(points)[0] < 8).any() for tree in trees):
                    continue
                trees.append(cKDTree(points))
                seeds.append(dict(id=f"sheet_{len(seeds)+1:04d}", xyz=points.tolist(),
                                  normals=normals.tolist(), supported=supported.tolist(),
                                  seed_z=int(round(xyz[index, 2])), candidate_xyz=xyz[index].tolist(),
                                  geometry_score=float(geometry[index]), peak=float(peaks[index]),
                                  sheet_mean=float(mean[index]), adjacent_mean=float(adjacent[index]),
                                  v9_contrast=float(rank[index])))
                if len(seeds) == cfg["max_seeds"]:
                    break
            atomic_json(run / "run_config.json", cfg)
            atomic_json(run / "seeds.json", seeds)
            atomic_json(run / "shortlist.json", [
                dict(xyz=xyz[i].tolist(), geometry_score=float(geometry[i]), v9_contrast=float(rank[i]),
                     peak=float(peaks[i]), sheet_mean=float(mean[i]), adjacent_mean=float(adjacent[i]))
                for i in shortlist
            ])
            print(f"Z {z} {method}: {len(seeds)} verified seed chains from {len(xyz)} ridge candidates", flush=True)


def grow(target):
    for method in METHODS:
        run = OUTPUT / f"z{target[2]}_{method}"
        if not json.loads((run / "seeds.json").read_text()):
            continue
        for stage in ("02_grow_vertical", "03_expand_and_certify"):
            with (run / f"{stage}.log").open("w") as log:
                status = subprocess.run(
                    [python_executable(), str(ROOT / "pipeline" / f"{stage}.py"), "--output-dir", str(run)],
                    cwd=ROOT, env=environment(), stdout=log, stderr=subprocess.STDOUT,
                ).returncode
            if status == NO_PATCH_GEOMETRY:
                break
            if status:
                raise RuntimeError(f"{run.name} {stage} failed, see its log")


def prepare_render(target):
    with closing(open_native_ct(target_cfg(target))) as reader:
        for method in METHODS:
            run = OUTPUT / f"z{target[2]}_{method}"
            report = run / "03_report.json"
            if not report.exists():
                continue
            seeds = json.loads((run / "seeds.json").read_text())
            items = {row["id"]: row for row in json.loads(report.read_text())["sheets"]}
            for seed in seeds:
                item = items.get(seed["id"])
                if not item or not item["certified"]:
                    continue
                xyz, normal, valid = surface(run / "surfaces" / item["id"])
                distance = np.full(valid.shape, np.inf, np.float32)
                distance[valid] = np.linalg.norm(xyz[valid] - np.array(seed["candidate_xyz"]), axis=1)
                yy, xx = np.unravel_index(distance.argmin(), valid.shape)
                cut = np.s_[max(0, yy-256):yy+256, max(0, xx-256):xx+256]
                xyz, normal, valid = xyz[cut], normal[cut], valid[cut]
                stack, covered = sample_points(reader, xyz, normal, valid, OFFSETS, partial=True)
                near, competing, switch = ridge_flags(stack, covered)
                bad, edges = mark_edges(xyz, normal, covered)
                components, count = ndi.label(covered & near & ~competing & ~switch & ~bad)
                areas = np.bincount(components.ravel(), minlength=count + 1)
                if not count:
                    continue
                areas[0] = 0
                support = components == areas.argmax()
                np.savez_compressed(run / "studio_input.npz", stack=stack, covered=covered, support=support)
                atomic_json(run / "surface_selection.json", dict(seed=seed["id"], native_xyz=seed["candidate_xyz"],
                            window_vu=[[s.start, s.stop] for s in cut], input_pixels=int(covered.sum()),
                            connected_supported_pixels=int(support.sum()), flagged_edges=edges,
                            certified_vertices=item["metrics"]["valid_pixels"],
                            native_z_min=float(xyz[covered, 2].min()), native_z_max=float(xyz[covered, 2].max())))
                break


def render():
    import torch
    from pipeline.infer import load_studio_model

    _, studio = load_studio_model(torch)
    recipe = (studio, 128, np.arange(7, -9, -1), lambda tile: np.minimum(tile, 200).astype(np.float32) / 255)
    tile, gap, title = 172, 4, 25
    methods_width = 7 * (tile + gap)
    montage = Image.new("RGB", (2 * methods_width, len(TARGETS) * (tile + 2 * title)), "#151515")
    draw = ImageDraw.Draw(montage)
    result = {}
    for i, target in enumerate(TARGETS):
        y = i * (tile + 2 * title)
        for j, method in enumerate(METHODS):
            x = j * methods_width
            run = OUTPUT / f"z{target[2]}_{method}"
            draw.text((x + 4, y + 4), f"Z {target[2]}  |  {method}", fill="white")
            path = run / "studio_input.npz"
            if not path.exists():
                draw.text((x + 4, y + title), "No CT-supported certified sheet", fill="white")
                result[run.name] = dict(rendered=False)
                continue
            with np.load(path, allow_pickle=False) as data:
                stack, valid, support = (data[k] for k in ("stack", "covered", "support"))
            panels = {"CT": stack[12] / 255}
            maps = {}
            for side in SIDES:
                for d in DEPTHS:
                    label = f"{side:+d}n  d={d:+d}"
                    pred = predict_map(stack, valid, recipe, d, side, studio=True)
                    maps[f"side{side:+d}_d{d:+d}"] = pred
                    panels[label] = pred
            np.savez_compressed(run / "studio_probabilities.npz", **maps)
            result[run.name] = dict(rendered=True, **json.loads((run / "surface_selection.json").read_text()),
                                    panels={k: dict(mean=float(v[support].mean()), p99=float(np.quantile(v[support], .99)))
                                            for k, v in maps.items()})
            for k, (label, values) in enumerate(panels.items()):
                left = x + k * (tile + gap)
                draw.text((left + 4, y + title), label, fill="white")
                image = Image.fromarray(np.where(support, values * 255, 0).astype(np.uint8))
                image.thumbnail((tile, tile), Image.Resampling.LANCZOS)
                montage.paste(image, (left, y + 2 * title))
    montage.save(OUTPUT / "v9_vs_geom_montage.png")
    atomic_json(OUTPUT / "pilot_report.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all",
                        choices=("all", "infer", "seeds", "grow", "prepare-render", "render"))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        # Keep the native HIP libraries and PyTorch in separate processes.
        for stage in ("infer", "seeds", "grow", "prepare-render", "render"):
            subprocess.run([python_executable(), __file__, stage], cwd=ROOT, env=environment(), check=True)
    elif args.stage == "render":
        render()
    else:
        stage = {"infer": infer, "seeds": choose_seeds, "grow": grow, "prepare-render": prepare_render}[args.stage]
        for target in TARGETS:
            stage(target)


if __name__ == "__main__":
    main()
