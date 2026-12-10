"""Verify cached PHerc0813 CT, native clearance, and Stage 4 sampling offline."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import ensure_environment

if __name__ == "__main__":
    ensure_environment()

import numpy as np
import tifffile

from pipeline.certify import certify_clearance, chart_metrics
from pipeline.common import atomic_json, configuration, environment, python_executable
from pipeline.ct import open_native_ct
from pipeline.geometry import triangles
from pipeline.profiles import ROOT, resolve_profile


def main():
    cfg = dict(scan="PHerc0813", offline=True)
    try:
        resolve_profile("PHercUnknown")
    except ValueError as error:
        assert "Unknown scan" in str(error)
    else:
        raise AssertionError("Unknown scan unexpectedly resolved")

    reader = open_native_ct(cfg)
    try:
        key = next(key for key, path in reader.manifest["chunks"].items()
                   if path and not reader.missing(tuple(map(int, key.split(",")))))
        origin = (np.array(key.split(","), dtype=int) * reader.chunks)[::-1]
        # Keep the complete ±32 sampling interval and its interpolation halo
        # inside one cached chunk.
        center = origin + 48
        ct = reader.read(center - [0, 0, 32], center + [8, 6, 33])
        assert ct.shape == (65, 6, 8)
        assert reader.downloaded == 0
        with reader.manifest_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    finally:
        reader.close()

    yy, xx = np.mgrid[:6, :8]
    xyz = (np.stack((xx, yy, np.zeros_like(xx)), axis=-1) + center).astype(np.float32)
    normals = np.zeros_like(xyz)
    normals[..., 2] = 1
    valid = np.ones(xx.shape, bool)
    with TemporaryDirectory(prefix="autotoast-offline-") as folder:
        run = Path(folder)
        # Exercise a pre-profile configuration through the direct stage CLI.
        cfg.update(xy_bounds=[*origin[:2], *(origin[:2] + 128)],
                   z_bounds=[origin[2], origin[2] + 128])
        atomic_json(run / "run_config.json", cfg)
        cfg = configuration(run)
        metrics = chart_metrics(xyz, valid)
        assert metrics["unit_spacing_pass"] and metrics["positive_local_jacobian"]
        sheets = []
        for owner, shift in enumerate((0, 2, 6), 1):
            surface = xyz + np.array([0, 0, shift], np.float32)
            sheets.append(dict(owner=owner, tri=triangles(surface, valid),
                               bbox=(surface.min(axis=(0, 1)), surface.max(axis=(0, 1)))))
        certify_clearance(sheets, cfg)
        assert [sheet["certified"] for sheet in sheets] == [True, False, True]
        assert sheets[0]["bound"] == sheets[2]["bound"] >= 4.5

        assembly = run / "stitched" / "assembly_0001"
        assembly.mkdir(parents=True)
        for name, data in (("xyz", xyz), ("normals", normals), ("valid", valid)):
            np.save(assembly / f"{name}.npy", data)
        subprocess.run(
            [python_executable(), str(ROOT / "pipeline/04_infer_and_render.py"),
             "--output-dir", str(run), "--assembly", str(assembly), "--sample-only", assembly.name],
            check=True, env=environment(),
        )
        report = json.loads((assembly / "sampling_report.json").read_text())
        assert report["normal_pitch_um"] == 9.362 and report["normal_pitch_voxels"] == 1
        assert report["uv_pitch_voxels"] == 1 and report["surface_depth"] == 65
        np.testing.assert_array_equal(np.load(assembly / "inference_valid.npy"), valid)
        for i, plane in enumerate(ct):
            np.testing.assert_array_equal(tifffile.imread(assembly / "surface_volume" / f"{i:02d}.tif"), plane)
        np.testing.assert_array_equal(tifffile.imread(assembly / "fibers7.tif"), ct[29:36])

    with reader.manifest_path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    print(f"PHerc0813 offline smoke passed using chunk {key}: clearance and all 65 sampled depths")


if __name__ == "__main__":
    main()
