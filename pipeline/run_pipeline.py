"""Master CLI and shared contracts for the CT-only pipeline stages.

Public coordinates are native level-0 XYZ voxels; NumPy volumes are ZYX.
Each stage runs in a fresh process so custom HIP and Torch never share a runtime.
"""

import argparse
import ctypes as C
import importlib.util
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/arch/.conda/envs/vesuvius-rocm/bin/python"
PRELOAD = "/opt/rocm/lib/libhsa-runtime64.so"
NO_PATCH_GEOMETRY = 2
LEGACY_ASSEMBLY_UV_PITCH = 2
NATIVE_VOXEL_UM = 2.399
PHERC0306B_VOXEL_UM = 8.64
MODEL_PITCH_UM = 7.91
MODEL_PITCH_VOXELS = MODEL_PITCH_UM / NATIVE_VOXEL_UM
AIR_GAP_RIDGE_MAX = 60
FULL_SHEET_SPAN_MM = 15.0
STAGES = (
    "01_stream_and_seed",
    "02_grow_vertical",
    "03_expand_and_certify",
    "04_infer_and_render",
    "05_stitch_and_export",
)


def is_pherc0306b(cfg):
    return cfg.get("scan") == "PHerc0306B"


def native_pitch_um(cfg):
    scan = cfg.get("scan", "PHerc1667")
    if scan == "PHerc1667":
        return NATIVE_VOXEL_UM
    if scan == "PHerc0306B":
        return PHERC0306B_VOXEL_UM
    if scan == "PHerc0813":
        return 9.362
    ranking = ROOT / "outputs/scroll_cleanliness_ranking.json"
    if ranking.is_file():
        for entry in json.loads(ranking.read_text()).get("ranked", []):
            if entry.get("scan") == scan and "voxel_um" in entry:
                return float(entry["voxel_um"])
    raise ValueError(f"Unknown native voxel pitch for scan {scan}")


def is_coarse_scroll(cfg):
    return native_pitch_um(cfg) >= 6.0

def assembly_pitch_voxels(cfg):
    if is_coarse_scroll(cfg):
        return 1.0
    return MODEL_PITCH_UM / native_pitch_um(cfg)


def environment():
    env = os.environ.copy()
    env.update(LD_PRELOAD=PRELOAD, HIP_VISIBLE_DEVICES="0")
    return env


def ensure_environment():
    """Re-exec before importing any GPU runtime, including direct stage calls."""
    if (
        Path(sys.executable).resolve() != Path(PYTHON).resolve()
        or os.environ.get("HIP_VISIBLE_DEVICES") != "0"
        or PRELOAD not in os.environ.get("LD_PRELOAD", "").split(":")
    ):
        os.execve(PYTHON, [PYTHON, *sys.argv], environment())


def json_scalar(value):
    """Convert NumPy scalars wherever the JSON encoder encounters them."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.generic):
        scalar = value.item()
        if not isinstance(scalar, np.generic):
            return scalar
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False, default=json_scalar) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            suffix=".partial", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def module(name):
    """Import a numbered stage without extra helper Python files."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "pipeline" / (name + ".py")
    )
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def ptr(array):
    if not array.flags.c_contiguous:
        raise ValueError("HIP arrays must be C contiguous")
    return C.c_void_p(array.ctypes.data)


def check(code):
    if code:
        raise RuntimeError(f"HIP operation failed with status {code}")


def library(name):
    if "torch" in sys.modules:
        raise RuntimeError("Custom HIP must run in a separate process from Torch")
    path = ROOT / "build" / name
    if not path.is_file():
        raise FileNotFoundError(f"{path}: run make first")
    return C.CDLL(str(path))


def configuration(output):
    return json.loads((Path(output) / "run_config.json").read_text())


def stage_output():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ensure_environment()
    return args.output_dir.resolve()


def patch_windows(low, high, width, overlap):
    span = high - low
    count = max(1, (span - overlap + width - overlap - 1) // (width - overlap))
    if count == 1:
        return [(low, high)]
    return [
        (start, start + width)
        for start in (low + i * (span - width) // (count - 1) for i in range(count))
    ]


def expanded_windows(low, high, base, width, overlap):
    """Extend both ends of the original window lattice and preserve its IDs."""
    windows = patch_windows(*base, width, overlap)
    left, right = [], []
    edge = windows[0][0]
    while low < edge:
        edge = max(low, edge - (width - overlap))
        left.append((edge, min(high, edge + width)))
    edge = windows[-1][1]
    while high > edge:
        edge = min(high, edge + width - overlap)
        right.append((max(low, edge - width), edge))
    return list(dict.fromkeys([*reversed(left), *windows, *right]))


def run_stage(stage, out, extra=(), *, timing_dir=None):
    print(f"Stage {stage}: {STAGES[stage - 1]} ({out})", flush=True)
    start = perf_counter()
    result = subprocess.run(
        [PYTHON, str(ROOT / "pipeline" / (STAGES[stage - 1] + ".py")),
         "--output-dir", str(out), *extra],
        env=environment(),
    )
    with ((timing_dir or out) / "stage_timings.jsonl").open("a") as log:
        log.write(json.dumps(dict(stage=stage, output_dir=str(out), exit_status=result.returncode,
                                  wall_seconds=perf_counter() - start)) + "\n")
    result.check_returncode()


def completed_patch(path):
    """Validate the Stage 3 completion marker and the arrays it certifies."""
    try:
        report = json.loads((path / "03_report.json").read_text())
        if report["ct_only"] is not True or not isinstance(report["sheets"], list):
            return False
        for sheet in report["sheets"]:
            name = sheet["id"]
            if not name.startswith("sheet_") or Path(name).name != name:
                return False
            if sheet["certified"] is not True:
                if sheet["certified"] is False:
                    continue
                return False
            folder = path / "surfaces" / name
            cert = json.loads((folder / "geometry_certificate.json").read_text())
            if cert != sheet or cert["ct_only"] is not True or cert["metrics"]["valid_pixels"] <= 0:
                return False
            valid = np.load(folder / "valid.npy", mmap_mode="r")
            if valid.ndim != 2 or valid.dtype != np.bool_:
                return False
            for filename in ("xyz.npy", "normals.npy"):
                array = np.load(folder / filename, mmap_mode="r")
                if array.shape != (*valid.shape, 3) or array.dtype != np.float32:
                    return False
        return bool(report["sheets"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError, EOFError):
        return False


def tile_windows(cfg):
    x0, y0, x1, y1 = cfg["xy_bounds"]
    z0, z1 = cfg["z_bounds"]
    if is_pherc0306b(cfg):
        return product(
            patch_windows(z0, z1, 1024, 512),
            patch_windows(y0, y1, 1600, 640),
            patch_windows(x0, x1, 2000, 720),
        )
    if cfg.get("target_slab"):
        # Retain the lower scout window on both horizontal axes and the
        # original first depth window so its completed geometry can be reused.
        return product(
            patch_windows(z0, z1, 2048, 1365),
            [(y0, y0 + 3000), (y0 + 1976, y1)],
            [(x0, x0 + 3000), (x0 + 1976, x1)],
        )
    base = cfg.get("tile_base_bounds", cfg)
    bx0, by0, bx1, by1 = base["xy_bounds"]
    return product(
        expanded_windows(z0, z1, base["z_bounds"], 2048, 1024),
        expanded_windows(y0, y1, (by0, by1), 3000, 1024),
        expanded_windows(x0, x1, (bx0, bx1), 3000, 1024),
    )


def prewarm_tiles(out, cfg):
    source = module(STAGES[0])
    reader = source.open_native_ct(dict(cfg, offline=False))
    x0, y0, x1, y1 = cfg["xy_bounds"]
    z0, z1 = cfg["z_bounds"]
    # Include the complete halo of the ridge tiles that can intersect the
    # seed search bounds, and the Stage 5 normal sampling depth.
    margin = source.RidgeField.core + source.RidgeField.halo + 16 + 128
    low = np.maximum((x0, y0, z0) - margin, 0)
    high = np.minimum((x1, y1, z1) + margin, reader.shape[::-1])
    try:
        stats = reader.prewarm([(low, high)])
    finally:
        reader.close()
    stats.update(low_xyz=low.tolist(), high_xyz=high.tolist())
    atomic_json(out / "ct_prewarm_report.json", stats)
    print(f"CT pre-warm complete: {stats['payload_bytes'] / 1e6:.1f} MB in "
          f"{stats['wall_seconds']:.2f} s ({stats['megabytes_per_second']:.2f} MB/s)",
          flush=True)


def patch_resume_stage(patch, cfg):
    """Reuse completed upstream inputs when retrying an unfinished patch."""
    try:
        saved = configuration(patch)
        if saved.get("scan", "PHerc1667") != cfg.get("scan", "PHerc1667"):
            return 1
        if any(saved.get(key) != cfg[key] for key in
               ("xy_bounds", "z_bounds", "seed_z", "max_seeds", "source_level")):
            return 1
        seed_report = json.loads((patch / "01_report.json").read_text())
        seeds = json.loads((patch / "seeds.json").read_text())
        if seed_report["seed_count"] != len(seeds):
            return 1
        if not seeds:
            return None
    except (OSError, ValueError, TypeError, KeyError):
        return 1

    try:
        report_path = patch / "02_report.json"
        if report_path.stat().st_mtime_ns < (patch / "01_report.json").stat().st_mtime_ns:
            return 2
        report = json.loads(report_path.read_text())
        if not all((patch / "vertical" / f"{sheet['id']}_{suffix}.npy").is_file()
                   for sheet in report["sheets"] for suffix in ("xyz", "valid")):
            return 2
        return 3 if report["sheets"] else None
    except (OSError, ValueError, TypeError, KeyError):
        return 2


def tiled_patches(out, cfg, stages):
    x0, y0, x1, y1 = cfg["xy_bounds"]
    z0, z1 = cfg["z_bounds"]
    windows = {
        out / "patches" / f"z{za}_{zb}_y{ya}_{yb}_x{xa}_{xb}": (xa, ya, xb, yb, za, zb)
        for (za, zb), (ya, yb), (xa, xb) in tile_windows(cfg)
    }
    print(f"Tiled reconstruction: {len(windows)} target windows", flush=True)
    # Reuse completed windows from earlier expansions, including edge
    # windows that moved when a later expansion extended the lattice farther.
    reused = set()
    for patch in sorted((out / "patches").glob("*")):
        if ((cfg.get("target_slab") or is_pherc0306b(cfg)) and patch not in windows) or not completed_patch(patch):
            continue
        saved = configuration(patch)
        xa, ya, xb, yb = saved["xy_bounds"]
        za, zb = saved["z_bounds"]
        if (saved.get("scan", "PHerc1667") == cfg.get("scan", "PHerc1667")
                and x0 <= xa < xb <= x1 and y0 <= ya < yb <= y1 and z0 <= za < zb <= z1):
            reused.add(patch)
            print(f"Reusing Stage 3 results: {patch}", flush=True)
            if 4 in stages and not any(stage < 4 for stage in stages):
                run_stage(4, patch, timing_dir=out)
            yield patch
    for patch, (xa, ya, xb, yb, za, zb) in windows.items():
        if patch in reused:
            continue
        if any(stage < 5 for stage in stages):
            patch_cfg = dict(cfg, xy_bounds=[xa, ya, xb, yb], z_bounds=[za, zb],
                             seed_z=(za + zb) // 2)
            resume = patch_resume_stage(patch, patch_cfg) if 1 in stages else 1
            if resume is None:
                print(f"Reusing empty upstream result: {patch}", flush=True)
                continue
            atomic_json(patch / "run_config.json", patch_cfg)
            for stage in (s for s in stages if resume <= s < 5):
                try:
                    run_stage(stage, patch, timing_dir=out)
                except subprocess.CalledProcessError as error:
                    if error.returncode != NO_PATCH_GEOMETRY or stage not in (1, 2, 3):
                        raise
                    print(f"Patch has no usable geometry: {patch}", flush=True)
                    break
            else:
                if completed_patch(patch):
                    yield patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--xy-bounds", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1")
    )
    parser.add_argument("--z-bounds", nargs=2, type=int, metavar=("Z0", "Z1"))
    parser.add_argument("--scout-report", type=Path,
                        help="Use the selected cube in a PHerc1667 scout report")
    parser.add_argument("--min-ridge-support", type=float,
                        help="Require this fraction of final vertices to pass native CT ridge verification")
    parser.add_argument("--min-mask-retention", type=float,
                        help="Minimum fraction of chart pixels retained during Stage 5 cleanup")
    ink_mode = parser.add_mutually_exclusive_group()
    ink_mode.add_argument("--ink-product", action=argparse.BooleanOptionalAction, default=None,
                          help="Run TRACE v3B × three-seed A-hn in both PHerc. 0306B depth orders")
    ink_mode.add_argument("--ink-product-recto", action="store_true",
                          help="Run the PHerc. 0306B +n product on 256-pixel tiles")
    parser.add_argument("--reference-uv", type=Path,
                        help="Orient Stage 5 in a tifxyz carrier's UV frame")
    parser.add_argument("--flip-reference-v", action=argparse.BooleanOptionalAction, default=None,
                        help="Reverse the reference's display rows while preserving normal polarity")
    parser.add_argument("--target-slab", action="store_true",
                        help="Use a 2 × 2 × 4 grid in the lower 9.83 mm of the selected scout cube")
    parser.add_argument("--seed-z", type=int)
    _scan_choices = ["PHerc1667", "PHerc0306B"]
    if (ROOT / "outputs/scroll_cleanliness_ranking.json").is_file():
        _scan_choices.extend(
            r["scan"] for r in json.loads((ROOT / "outputs/scroll_cleanliness_ranking.json").read_text()).get("ranked", [])
            if r.get("scan") not in _scan_choices
        )
    parser.add_argument("--scan", choices=tuple(_scan_choices))
    parser.add_argument("--stages", default="1,2,3,4")
    parser.add_argument("--patch-dir", action="append", type=Path, default=[],
                        help="Additional certified sheet or run directory for stage 5 (repeatable)")
    parser.add_argument("--tile-patches", action=argparse.BooleanOptionalAction, default=None,
                        help="Run stages 1–4 on overlapping native CT windows before stage 5")
    parser.add_argument("--require-full-sheet", action=argparse.BooleanOptionalAction, default=None,
                        help="Require continuous arcs on both Stage 5 UV axes")
    parser.add_argument("--min-sheet-span-mm", type=float,
                        help="Require this continuous Stage 5 arc length on each UV axis")
    parser.add_argument("--min-sheet-size-mm", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"),
                        help="Require these continuous U and V arc lengths at Stage 5")
    parser.add_argument("--dual-polarity", action=argparse.BooleanOptionalAction, default=None,
                        help="Infer both depth orders on the Stage 5 assembly")
    parser.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail on a missing cached chunk",
    )
    parser.add_argument(
        "--max-seeds", type=int, default=0, help="0 means all detected seeds"
    )
    parser.add_argument(
        "--expand-steps", type=int, default=1024, help="Maximum native-voxel columns per side"
    )
    parser.add_argument("--fit-iterations", type=int, default=96, help="GPU CG iterations per ARAP solve")
    args = parser.parse_args()
    ensure_environment()
    try:
        stages = [int(s) for s in args.stages.split(",")]
    except ValueError:
        parser.error("--stages must be a comma-separated list from 1,2,3,4,5")
    if not stages or stages != sorted(set(stages)) or not set(stages) <= set(range(1, len(STAGES) + 1)):
        parser.error("--stages must be unique and increasing, using 1..5")
    out = args.output_dir.resolve()
    # Output cleanup must never be able to overwrite the retained inputs.
    protected = [
        ROOT / d
        for d in ("ct_cache", "checkpoints", "models", "pipeline", "src", "include", "build")
    ]
    if out == ROOT or any(
        out == p or p in out.parents or out in p.parents for p in protected
    ):
        parser.error(
            "Choose an output directory outside the preserved input/code folders"
        )
    if args.max_seeds < 0 or args.expand_steps < 0 or args.fit_iterations < 1:
        parser.error("Invalid seed/expansion/iteration limit")
    config_path = out / "run_config.json"
    prior = configuration(out) if config_path.exists() else None
    scan = args.scan or (prior or {}).get("scan", "PHerc1667")
    if prior and scan != prior.get("scan", "PHerc1667"):
        parser.error("Scan differs from the saved run; use a new output directory")
    if scan == "PHerc0306B" and args.scout_report:
        parser.error("Scout reports currently apply to PHerc1667")
    xy = args.xy_bounds or (prior and prior["xy_bounds"])
    zb = args.z_bounds or (prior and prior["z_bounds"])
    seed = args.seed_z if args.seed_z is not None else (prior and prior["seed_z"])
    tiled = (args.tile_patches if args.tile_patches is not None
             else bool(prior and prior.get("tile_patches")))
    require_full_sheet = (args.require_full_sheet if args.require_full_sheet is not None
                          else bool(prior and prior.get("require_full_sheet")))
    min_sheet_span_mm = args.min_sheet_span_mm
    if min_sheet_span_mm is None:
        min_sheet_span_mm = (prior or {}).get("min_sheet_span_mm", FULL_SHEET_SPAN_MM)
    elif args.require_full_sheet is False:
        parser.error("--min-sheet-span-mm requires the full-sheet size gate")
    else:
        require_full_sheet = True
    if not np.isfinite(min_sheet_span_mm) or min_sheet_span_mm <= 0:
        parser.error("--min-sheet-span-mm must be positive and finite")
    min_sheet_size = args.min_sheet_size_mm or (prior or {}).get("min_sheet_size_mm")
    if min_sheet_size is not None:
        if (args.min_sheet_span_mm is not None or args.require_full_sheet is False
                or not all(np.isfinite(v) and v > 0 for v in min_sheet_size)):
            parser.error("--min-sheet-size-mm requires two positive dimensions and the size gate")
        require_full_sheet = True
    dual_polarity = (args.dual_polarity if args.dual_polarity is not None
                     else bool(prior and prior.get("dual_polarity")))
    scout = str(args.scout_report.resolve()) if args.scout_report else (prior or {}).get("scout_report")
    min_ridge_support = args.min_ridge_support
    if min_ridge_support is None:
        min_ridge_support = (prior or {}).get("min_ridge_support", 0.70 if scout else 0)
    if not 0 <= min_ridge_support <= 1:
        parser.error("--min-ridge-support must be between 0 and 1")
    if args.scout_report:
        if args.xy_bounds or args.z_bounds or args.seed_z is not None:
            parser.error("--scout-report supplies the bounds and seed Z")
        report = json.loads(Path(scout).read_text())
        selected = report.get("selected")
        scout_region = module("scout_clean_region")
        dimensions = report.get("slab_voxels_xyz", [scout_region.CUBE] * 3)
        if (report.get("source") != scout_region.S.SOURCE or not selected
                or selected["mean_ridge_coherence"] < scout_region.COHERENCE
                or selected["weakest_plane_continuity"] <= 0
                or selected["coherence_qualified_continuity"] < report.get("min_continuity", 0)):
            parser.error("--scout-report needs a qualifying PHerc1667 slab")
        x0, y0, z0 = selected["low_xyz"]
        x1, y1, z1 = selected["high_xyz"]
        if [x1 - x0, y1 - y0, z1 - z0] != dimensions:
            parser.error("The scouted bounds differ from the reported slab dimensions")
        xy, zb, seed = [x0, y0, x1, y1], [z0, z1], (z0 + z1) // 2
        if args.tile_patches is None:
            tiled = True
        if args.require_full_sheet is None:
            require_full_sheet = True
    target_slab = args.target_slab or bool(prior and prior.get("target_slab"))
    if target_slab:
        if not scout or args.xy_bounds or args.z_bounds or args.seed_z is not None:
            parser.error("--target-slab uses the scout bounds and a midpoint seed")
        selected = json.loads(Path(scout).read_text())["selected"]
        x0, y0, z0 = selected["low_xyz"]
        x1, y1, _ = selected["high_xyz"]
        if x1 - x0 != module("scout_clean_region").CUBE or y1 - y0 != x1 - x0:
            parser.error("--target-slab is the legacy 16 mm XY tiling layout")
        xy, zb = [x0, y0, x1, y1], [z0, z0 + 4096]
        tiled, seed = True, sum(zb) // 2
    if seed is None and tiled and zb is not None:
        seed = sum(zb) // 2
    if xy is None or zb is None or seed is None:
        parser.error("A new run requires --xy-bounds, --z-bounds and --seed-z")
    if (
        min(*xy, *zb) < 0
        or xy[2] <= xy[0]
        or xy[3] <= xy[1]
        or not zb[0] <= seed < zb[1]
    ):
        parser.error("Bounds are half-open and seed-z must lie within z-bounds")
    config = dict(
        xy_bounds=xy,
        z_bounds=zb,
        seed_z=seed,
        offline=args.offline,
        max_seeds=args.max_seeds,
        expand_steps=args.expand_steps,
        fit_iterations=args.fit_iterations,
        tile_patches=tiled,
        require_full_sheet=require_full_sheet,
        min_sheet_span_mm=min_sheet_span_mm,
        dual_polarity=dual_polarity,
        ct_only=True,
        source_level=0,
        scan=scan,
    )
    if min_sheet_size is not None:
        config["min_sheet_size_mm"] = min_sheet_size
    if target_slab:
        config["target_slab"] = True
    if scout:
        config["scout_report"] = scout
    if scout or min_ridge_support:
        config["min_ridge_support"] = min_ridge_support
    if prior:
        if xy != prior["xy_bounds"] or zb != prior["z_bounds"]:
            px0, py0, px1, py1 = prior["xy_bounds"]
            x0, y0, x1, y1 = xy
            pz0, pz1 = prior["z_bounds"]
            if not target_slab and not (tiled and prior.get("tile_patches") and x0 <= px0 and y0 <= py0
                    and x1 >= px1 and y1 >= py1 and zb[0] <= pz0 and zb[1] >= pz1):
                parser.error("Saved bounds can only expand in a tiled run")
        if not target_slab and seed != prior["seed_z"]:
            parser.error("seed-z differs from the saved run; use a new output directory")
        if tiled and prior.get("tile_patches"):
            config["tile_base_bounds"] = prior.get("tile_base_bounds", {
                "xy_bounds": prior["xy_bounds"], "z_bounds": prior["z_bounds"],
            })
        # Resume preserves settings unless an option was explicitly supplied.
        explicit = {arg.split("=", 1)[0] for arg in sys.argv[1:]}
        for key in ("ahn_seed", "min_mask_retention"):
            if key in prior:
                config[key] = prior[key]
        for key in ("offline", "max_seeds", "expand_steps", "fit_iterations"):
            flags = {"--" + key.replace("_", "-")}
            if key == "offline":
                flags.add("--no-offline")
            if not flags.intersection(explicit):
                config[key] = prior[key]
    if args.min_mask_retention is not None:
        if not 0 <= args.min_mask_retention <= 1:
            parser.error("--min-mask-retention must be in [0, 1]")
        config["min_mask_retention"] = args.min_mask_retention
    recto_only = args.ink_product_recto or (
        args.ink_product is None and (prior or {}).get("ink_product_recto", False)
    )
    ink_product = recto_only or (args.ink_product if args.ink_product is not None
                                else (prior or {}).get("ink_product"))
    if ink_product:
        if not is_coarse_scroll(config):
            parser.error("--ink-product requires a coarse (~8-10 um) scroll")
        config["ink_product"] = True
    if recto_only:
        config["ink_product_recto"] = True
    reference_uv = args.reference_uv or (prior or {}).get("reference_uv")
    flip_reference_v = (args.flip_reference_v if args.flip_reference_v is not None
                        else (prior or {}).get("flip_reference_v", False))
    if flip_reference_v and not reference_uv:
        parser.error("--flip-reference-v requires --reference-uv")
    if reference_uv:
        config["reference_uv"] = str(Path(reference_uv).resolve())
        config["flip_reference_v"] = flip_reference_v
    if is_pherc0306b(config) and 4 in stages:
        parser.error("PHerc0306B ink inference runs on the Stage 5 assembly")
    atomic_json(config_path, config)
    if tiled and not config["offline"] and any(stage < 4 for stage in stages):
        prewarm_tiles(out, config)
    patches = args.patch_dir + (list(tiled_patches(out, config, stages)) if tiled else [])
    patch_args = [part for path in patches for part in ("--patch-dir", str(path))]
    if target_slab or (tiled and is_pherc0306b(config)):
        patch_args.append("--explicit-patches")
    if require_full_sheet:
        patch_args.append("--require-full-sheet")
    for stage in stages:
        if stage == 5 or not tiled:
            run_stage(stage, out, patch_args if stage == 5 else ())
    print(f"Completed stages {stages}; outputs: {out}", flush=True)


if __name__ == "__main__":
    main()
