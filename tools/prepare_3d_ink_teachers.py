"""Render missing approved probability maps used by the offline 3D dataset."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.ndimage import distance_transform_edt
import tifffile

from pipeline.common import atomic_json, configuration, ensure_environment
from pipeline.ct import open_native_ct
from pipeline.geometry import normals as chart_normals, sample_points
from pipeline.infer import infer_slide, load_s1, load_surface_volume, load_trace, surface_tiles, trace_view
from pipeline.profiles import ROOT, native_pitch_um
from tools.distill_3d_ink import S1_ROOTS, TRACE_SHA256, candidate_assemblies, teacher_inputs

S1_PITCH_UM = 7.91
COARSE_RUN = "pherc0306b_25mm"


def sample_fine_sheet(folder, scratch):
    xyz = np.load(folder / "xyz.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(folder / "valid.npy", allow_pickle=False).astype(bool)
    normal_path = folder / "normals.npy"
    if not normal_path.exists():
        np.save(normal_path, chart_normals(xyz).astype(np.float32))
    normals = np.load(normal_path, mmap_mode="r", allow_pickle=False)
    offsets = np.arange(-34, 34) * S1_PITCH_UM / native_pitch_um("PHerc1667")
    reader = open_native_ct({"scan": "PHerc1667", "offline": True})
    try:
        stack, coverage = sample_points(reader, xyz, normals, valid, offsets, partial=True)
    finally:
        reader.close()
    np.save(scratch / "stack.npy", stack)
    np.save(scratch / "valid.npy", valid & coverage)


def prepare_trace(folder, teacher, report, torch):
    layers, valid = load_surface_volume(folder)
    center = len(layers) // 2
    window = np.stack(layers[center - 8:center + 9])
    checkpoint, villa, model = load_trace()
    model.to("cuda")
    views = []
    for rotation in (0, 1):
        result = trace_view(np.rot90(window, rotation, axes=(1, 2)), model, villa, torch, 256, 128)
        views.append(np.rot90(result, -rotation).astype(np.float32))
    probability = (views[0] + views[1]) / 510
    valid &= window[8] > 0
    probability[~valid] = 0
    with TemporaryDirectory(dir=folder) as temporary:
        path = Path(temporary) / teacher.name
        tifffile.imwrite(path, probability)
        path.replace(teacher)
        atomic_json(report, dict(
            ct_only=True, checkpoint=str(checkpoint), sha256=TRACE_SHA256,
            probability=teacher.name, window_depth=17, normal_offset=0, tile_size=256,
            stride=128, tta="mirror4, two grid rotations", valid_pixels=int(valid.sum()),
            invalid_probability_zero=True,
        ))
    print(f"Wrote {teacher.relative_to(ROOT)}", flush=True)


def prepare_fine(folder, teacher, report, checkpoint, model, torch):
    # The repository's custom HIP sampler runs independently of PyTorch.
    with TemporaryDirectory(dir=folder) as temporary:
        scratch = Path(temporary)
        subprocess.run([sys.executable, __file__, "--sample", str(folder), str(scratch)], check=True)
        valid = np.load(scratch / "valid.npy", allow_pickle=False)
        if not valid.any():
            print(f"Skip {folder.relative_to(ROOT)}: empty cached CT sampling coverage", flush=True)
            return
        stack = np.load(scratch / "stack.npy", mmap_mode="r", allow_pickle=False)
        nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        tiles, blend = surface_tiles(valid)
        probability = infer_slide(stack, valid, nearest, tiles, blend, 0, False,
                                  model, torch, torch.nn.functional)
        path = scratch / teacher.name
        tifffile.imwrite(path, probability)
        path.replace(teacher)
        (scratch / "valid.npy").replace(folder / "distill_inference_valid.npy")
        atomic_json(report, dict(
            ct_only=True, checkpoint=str(checkpoint.relative_to(ROOT)),
            sheets=[dict(id=folder.name, probability=teacher.name, model_normal_pitch_um=S1_PITCH_UM,
                         depth_window=62, depth_order="stored normal", tiles=len(tiles),
                         valid_pixels=int(valid.sum()))],
        ))
    print(f"Wrote {teacher.relative_to(ROOT)}", flush=True)


def missing_teachers(scan, roots):
    for name in roots:
        root = ROOT / "outputs" / name
        if not (root / "run_config.json").is_file():
            continue
        cfg = configuration(root)
        if cfg["scan"] != scan or cfg.get("source_level", 0) != 0:
            raise ValueError(f"Unexpected CT identity for {root}")
        for folder, _ in candidate_assemblies(root):
            if scan == "PHerc1667" and folder.parent.name != "surfaces":
                continue
            pairs = teacher_inputs(folder)
            if not any(teacher.is_file() and report.is_file() for teacher, report in pairs):
                yield folder, *pairs[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    ensure_environment()
    if args.sample:
        sample_fine_sheet(*args.sample)
        return
    coarse = list(missing_teachers("PHerc0306B", (COARSE_RUN,)))
    fine = list(missing_teachers("PHerc1667", S1_ROOTS))
    if not (coarse or fine):
        return

    import torch

    torch.set_num_threads(2)
    for folder, teacher, report in coarse:
        prepare_trace(folder, teacher, report, torch)
    if fine:
        checkpoint, model = load_s1(torch)
        for folder, teacher, report in fine:
            prepare_fine(folder, teacher, report, checkpoint, model, torch)


if __name__ == "__main__":
    main()
