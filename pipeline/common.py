"""Shared process setup and atomic run configuration I/O."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile

from pipeline.profiles import resolve_profile

NO_PATCH_GEOMETRY = 2
LEGACY_ASSEMBLY_UV_PITCH = 2
AIR_GAP_RIDGE_MAX = 60
FULL_SHEET_SPAN_MM = 15.0


def python_executable():
    """Use an explicit interpreter or the Python that launched this process."""
    requested = os.environ.get("AUTOTOAST_PYTHON") or sys.executable
    executable = shutil.which(requested)
    if executable is None:
        raise FileNotFoundError(f"Python interpreter is unavailable: {requested}")
    return os.path.abspath(executable)


def environment():
    env = os.environ.copy()
    preload = env.get("AUTOTOAST_PRELOAD")
    if preload:
        inherited = env.get("LD_PRELOAD", "")
        # Preserve existing preloads across direct calls and child stages.
        paths = dict.fromkeys((preload + ":" + inherited).replace(" ", ":").split(":"))
        env["LD_PRELOAD"] = ":".join(path for path in paths if path)
    return env


def ensure_environment():
    """Apply process-level settings before loading a GPU runtime."""
    executable = python_executable()
    env = environment()
    if (executable != os.path.abspath(sys.executable)
            or env.get("LD_PRELOAD") != os.environ.get("LD_PRELOAD")):
        os.execve(executable, [executable, *sys.orig_argv[1:]], env)


def json_scalar(value):
    """Convert NumPy scalars wherever the JSON encoder encounters them."""
    import numpy as np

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


def configuration(output):
    cfg = json.loads((Path(output) / "run_config.json").read_text())
    profile = resolve_profile(cfg)
    return dict(cfg, scan=profile["scan"], profile=profile)


def stage_output(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ensure_environment()
    return args.output_dir.resolve()
