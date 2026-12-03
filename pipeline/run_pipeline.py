"""Master CLI and shared contracts for the CT-only pipeline stages.

Public coordinates are native level-0 XYZ voxels; NumPy volumes are ZYX.
Each stage runs in a fresh process so custom HIP and Torch never share a runtime.
"""

import argparse
import ctypes as C
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/arch/.conda/envs/vesuvius-rocm/bin/python"
PRELOAD = "/opt/rocm/lib/libhsa-runtime64.so"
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


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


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
        ct_only=True,
        source_level=0,
    )
    if prior:
        for key in ("xy_bounds", "z_bounds", "seed_z"):
            if config[key] != prior[key]:
                parser.error(
                    f"{key} differs from the saved run; use a new output directory"
                )
        # Resume preserves settings unless an option was explicitly supplied.
        explicit = {arg.split("=", 1)[0] for arg in sys.argv[1:]}
        for key in ("offline", "max_seeds", "expand_steps", "fit_iterations"):
            flags = {"--" + key.replace("_", "-")}
            if key == "offline":
                flags.add("--no-offline")
            if not flags.intersection(explicit):
                config[key] = prior[key]
    atomic_json(config_path, config)
    patch_args = [part for path in args.patch_dir for part in ("--patch-dir", str(path))]
    for stage in stages:
        print(f"Stage {stage}: {STAGES[stage-1]}", flush=True)
        subprocess.run(
            [
                PYTHON,
                str(ROOT / "pipeline" / (STAGES[stage - 1] + ".py")),
                "--output-dir",
                str(out),
            ] + (patch_args if stage == 5 else []),
            env=environment(),
            check=True,
        )
    print(f"Completed stages {stages}; outputs: {out}", flush=True)


if __name__ == "__main__":
    main()
