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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/arch/.conda/envs/vesuvius-rocm/bin/python"
PRELOAD = "/opt/rocm/lib/libhsa-runtime64.so"
NO_PATCH_GEOMETRY = 2
ASSEMBLY_UV_PITCH = 2
NATIVE_VOXEL_UM = 2.399
MODEL_PITCH_UM = 7.91
MODEL_PITCH_VOXELS = MODEL_PITCH_UM / NATIVE_VOXEL_UM
STAGES = (
    "01_stream_and_seed",
    "02_grow_vertical",
    "03_expand_and_certify",
    "04_infer_and_render",
    "05_stitch_and_export",
)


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


def run_stage(stage, out, extra=()):
    print(f"Stage {stage}: {STAGES[stage - 1]} ({out})", flush=True)
    subprocess.run(
        [PYTHON, str(ROOT / "pipeline" / (STAGES[stage - 1] + ".py")),
         "--output-dir", str(out), *extra],
        env=environment(), check=True,
    )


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


def tiled_patches(out, cfg, stages):
    x0, y0, x1, y1 = cfg["xy_bounds"]
    z0, z1 = cfg["z_bounds"]
    base = cfg.get("tile_base_bounds", cfg)
    bx0, by0, bx1, by1 = base["xy_bounds"]
    windows = product(
        expanded_windows(z0, z1, base["z_bounds"], 2048, 1024),
        expanded_windows(y0, y1, (by0, by1), 3000, 1024),
        expanded_windows(x0, x1, (bx0, bx1), 3000, 1024),
    )
    # Reuse any completed windows from earlier expansions, including edge
    # windows that moved when a later expansion extended the lattice farther.
    reused = set()
    for patch in sorted((out / "patches").glob("*")):
        if not completed_patch(patch):
            continue
        saved = configuration(patch)
        xa, ya, xb, yb = saved["xy_bounds"]
        za, zb = saved["z_bounds"]
        if x0 <= xa < xb <= x1 and y0 <= ya < yb <= y1 and z0 <= za < zb <= z1:
            reused.add(patch)
            print(f"Reusing Stage 3 results: {patch}", flush=True)
            if 4 in stages and not any(stage < 4 for stage in stages):
                run_stage(4, patch)
            yield patch
    for (za, zb), (ya, yb), (xa, xb) in windows:
        patch = out / "patches" / f"z{za}_{zb}_y{ya}_{yb}_x{xa}_{xb}"
        if patch in reused:
            continue
        if any(stage < 5 for stage in stages):
            atomic_json(patch / "run_config.json", dict(
                cfg, xy_bounds=[xa, ya, xb, yb], z_bounds=[za, zb],
                seed_z=(za + zb) // 2,
            ))
            for stage in (s for s in stages if s < 5):
                try:
                    run_stage(stage, patch)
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
    parser.add_argument("--seed-z", type=int)
    parser.add_argument("--stages", default="1,2,3,4")
    parser.add_argument("--patch-dir", action="append", type=Path, default=[],
                        help="Additional certified sheet or run directory for stage 5 (repeatable)")
    parser.add_argument("--tile-patches", action=argparse.BooleanOptionalAction, default=None,
                        help="Run stages 1–4 on overlapping native CT windows before stage 5")
    parser.add_argument("--require-full-sheet", action=argparse.BooleanOptionalAction, default=None,
                        help="Require a stage 5 assembly spanning 15 mm of continuous arc on both axes")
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
        for d in ("ct_cache", "checkpoints", "pipeline", "src", "include", "build")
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
    xy = args.xy_bounds or (prior and prior["xy_bounds"])
    zb = args.z_bounds or (prior and prior["z_bounds"])
    seed = args.seed_z if args.seed_z is not None else (prior and prior["seed_z"])
    tiled = (args.tile_patches if args.tile_patches is not None
             else bool(prior and prior.get("tile_patches")))
    require_full_sheet = (args.require_full_sheet if args.require_full_sheet is not None
                          else bool(prior and prior.get("require_full_sheet")))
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
        ct_only=True,
        source_level=0,
    )
    if prior:
        if xy != prior["xy_bounds"] or zb != prior["z_bounds"]:
            px0, py0, px1, py1 = prior["xy_bounds"]
            x0, y0, x1, y1 = xy
            pz0, pz1 = prior["z_bounds"]
            if not (tiled and prior.get("tile_patches") and x0 <= px0 and y0 <= py0
                    and x1 >= px1 and y1 >= py1 and zb[0] <= pz0 and zb[1] >= pz1):
                parser.error("Saved bounds can only expand in a tiled run")
        if seed != prior["seed_z"]:
            parser.error("seed-z differs from the saved run; use a new output directory")
        if tiled and prior.get("tile_patches"):
            config["tile_base_bounds"] = prior.get("tile_base_bounds", {
                "xy_bounds": prior["xy_bounds"], "z_bounds": prior["z_bounds"],
            })
        # Resume preserves settings unless an option was explicitly supplied.
        explicit = {arg.split("=", 1)[0] for arg in sys.argv[1:]}
        for key in ("offline", "max_seeds", "expand_steps", "fit_iterations"):
            flags = {"--" + key.replace("_", "-")}
            if key == "offline":
                flags.add("--no-offline")
            if not flags.intersection(explicit):
                config[key] = prior[key]
    atomic_json(config_path, config)
    patches = args.patch_dir + (list(tiled_patches(out, config, stages)) if tiled else [])
    patch_args = [part for path in patches for part in ("--patch-dir", str(path))]
    if require_full_sheet:
        patch_args.append("--require-full-sheet")
    for stage in stages:
        if stage == 5 or not tiled:
            run_stage(stage, out, patch_args if stage == 5 else ())
    print(f"Completed stages {stages}; outputs: {out}", flush=True)


if __name__ == "__main__":
    main()
