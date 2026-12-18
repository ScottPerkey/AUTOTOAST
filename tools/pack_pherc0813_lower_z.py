"""Audit, render and stream the certified PHerc0813 charts into a padded OBJ atlas."""
import argparse
from contextlib import closing
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.audit_pherc0813_z8600_tiled import measure, stats
from pipeline.common import atomic_json, configuration, ensure_environment
from pipeline.ct import open_native_ct
from pipeline.expand_pherc0813_bottom_left import gain_crop
from pipeline.fill_pherc0813_upper_row import aligned_image, cropped
from pipeline.geometry import unit
from pipeline.infer import infer_studio_softloss, load_studio_model, STUDIO_TILE_SIZE
from pipeline.stitch import shared_quads
from tools.expand_pherc0813_lateral import MAX_EDGE, MAX_SEAM, MIN_RETENTION
from tools.trace_pherc0813_lower_z import (
    ASSEMBLIES, BASE, NAMES, OUT, PITCH_MM, ROOT, candidates, load_json, polar,
)

ANCHOR = "3055e4f"
MESH = BASE / ASSEMBLIES / "surface.obj.zst"
RENDERS = ROOT / "renders/lower_z_peak"
SOURCE_COMMIT = "ecae02c0ab6dcd467f70f1d104566a0baf38652a"
PAD = 20
OFFSETS = (-1, 0, 1, 2)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arrays(folder):
    return [np.load(folder / f"{key}.npy", mmap_mode="r")
            for key in ("xyz", "normals", "valid")]


def residuals(folder):
    """Return the original weld audit's same-owner and owner-crossing edge pools."""
    xyz, normals, valid = arrays(folder)
    owner = np.load(folder / "source_owner.npy", mmap_mode="r")
    axes = ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]))
    boundary = np.zeros_like(valid)
    records = []
    max_edge = 0.0
    for a, b in axes:
        adjacent = valid[a] & valid[b]
        max_edge = max(max_edge, np.linalg.norm((xyz[b] - xyz[a])[adjacent], axis=1).max())
        anchored = adjacent & (owner[a] >= 0) & (owner[b] >= 0)
        seam = anchored & (owner[a] != owner[b])
        boundary[a] |= seam
        boundary[b] |= seam
        records.append((a, b, anchored, seam))
    band = ndi.binary_dilation(boundary, iterations=8)
    values = {}
    for key, (a, b, anchored, seam) in zip(("horizontal_du_dot_n", "vertical_dv_dot_n"), records):
        interior = anchored & ~band[a] & ~band[b] & (owner[a] == owner[b])
        values[key] = {}
        for label, mask in (("seam", seam), ("tile_interior", interior)):
            normal = unit(normals[a][mask] + normals[b][mask])
            values[key][label] = abs(np.einsum("ij,ij->i", xyz[b][mask] - xyz[a][mask], normal))
    return values, max_edge


def summarize(values):
    return {axis: {label: stats(pool) for label, pool in splits.items()}
            for axis, splits in values.items()}


def recover_anchor(folder, replay):
    """Read the protected geometry and map the replayed owner field onto it."""
    original = load_json(BASE / "renders/lateral_peak_verification.json")
    if sha256(MESH) != original["mesh_obj_archive_sha256"]:
        raise ValueError("Anchor archive SHA-256 changed")
    h, w = original["original_mesh_shape_yx"]
    count = original["mesh_structure"]["vertices"]
    parsed = {prefix: np.empty((count, width), np.float32)
              for prefix, width in ((b"v ", 3), (b"vn ", 3), (b"vt ", 2))}
    buffers = {prefix: bytearray() for prefix in parsed}
    positions = dict.fromkeys(parsed, 0)
    digest = hashlib.sha256()

    def flush(prefix):
        target = parsed[prefix]
        block = np.fromstring(bytes(buffers[prefix]), sep=" ", dtype=np.float32).reshape(-1, target.shape[1])
        start = positions[prefix]
        target[start:start + len(block)] = block
        positions[prefix] += len(block)
        buffers[prefix].clear()

    with subprocess.Popen(["zstd", "-dc", "--", str(MESH)], stdout=subprocess.PIPE) as reader:
        for line in reader.stdout:
            digest.update(line)
            if line[:1] == b"v":
                end = line.index(b" ") + 1
                prefix = line[:end]
                buffers[prefix].extend(line[end:])
                if len(buffers[prefix]) >= 1024 * 1024:
                    flush(prefix)
        if reader.wait() or digest.hexdigest() != original["mesh_obj_sha256"]:
            raise ValueError("Anchor OBJ stream verification failed")
    for prefix in buffers:
        flush(prefix)
    if any(size != count for size in positions.values()):
        raise ValueError("Anchor stream has mismatched vertex attributes")
    u, v = parsed[b"vt "].T
    x = np.floor(u * w).astype(np.int32)
    y = np.floor((1 - v) * h).astype(np.int32)
    valid = np.zeros((h, w), bool)
    valid[y, x] = True
    if valid.sum() != count:
        raise ValueError("Anchor UVs do not map to distinct native pixels")
    folder.mkdir(parents=True, exist_ok=True)
    for prefix, name in ((b"v ", "xyz"), (b"vn ", "normals")):
        values = np.zeros((h, w, 3), np.float32)
        values[y, x] = parsed[prefix]
        np.save(folder / f"{name}.npy", values)
    np.save(folder / "valid.npy", valid)
    xyz, _, _ = arrays(folder)
    replay_xyz, _, replay_valid = arrays(replay)
    owner = np.load(replay / "source_owner.npy")
    available = replay_valid & (owner >= 0)
    # Restrict replay labels to nearby geometry and fill the missing labels
    # using the closest replayed owner in XYZ, including across a changed rim.
    same = valid & available & (np.linalg.norm(xyz - replay_xyz, axis=-1) <= 1.85)
    labels = np.full((h, w), -1, np.int32)
    labels[same] = owner[same]
    remaining = valid & ~same
    nearest, index = cKDTree(replay_xyz[available]).query(xyz[remaining], workers=4)
    labels[remaining] = np.where(nearest <= 2.2, owner[available][index], -1)
    np.save(folder / "source_owner.npy", labels)
    return dict(obj_sha256=digest.hexdigest(), archive_sha256=original["mesh_obj_archive_sha256"],
                anchor_area_baseline_mm2=406.3, owner_labels_same_uv=int(same.sum()),
                owner_labels_nearest_xyz=int((nearest <= 2.2).sum()),
                owner_labels_missing=int((labels[valid] < 0).sum()),
                owner_labels_source="Replay of the committed source registration; original per-pixel owner array unavailable")


def chart_folders(out):
    return {name: out / sub / ASSEMBLIES for name, sub in
            zip((ANCHOR, *NAMES), ("anchor_exact", *NAMES))}


def rectangle_layout(folders):
    """Place charts below/right of the anchor in one anchor-relative pixel raster."""
    shapes = {name: arrays(folder)[2].shape for name, folder in folders.items()}
    h, w = shapes[ANCHOR]
    h0, w0 = shapes[NAMES[0]]
    h1, w1 = shapes[NAMES[1]]
    x = {ANCHOR: PAD, NAMES[0]: w + 2 * PAD, NAMES[1]: w + 2 * PAD}
    y = {ANCHOR: PAD, NAMES[0]: PAD, NAMES[1]: h0 + 2 * PAD}
    extent = (max(y[ANCHOR] + h, y[NAMES[1]] + h1) + PAD, x[NAMES[0]] + max(w0, w1) + PAD)
    boxes = {name: [x[name], y[name], x[name] + ww, y[name] + hh]
             for name, (hh, ww) in shapes.items()}
    for i, first in enumerate(boxes):
        a = boxes[first]
        for second in list(boxes)[i + 1:]:
            b = boxes[second]
            if max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3]) < PAD:
                raise ValueError(f"Atlas charts {first} and {second} lack padding")
    return extent, boxes, (h, w)


def audit(out, source_commit=SOURCE_COMMIT):
    folders = chart_folders(out)
    anchor_verification = recover_anchor(folders[ANCHOR], out / "anchor" / ASSEMBLIES)
    shape, boxes, anchor_shape = rectangle_layout(folders)
    report = dict(source_commit=source_commit,
                  atlas_shape_yx=shape, chart_boxes_xyxy=boxes, chart_padding_pixels=PAD,
                  atlas_border_pixels=PAD,
                  uv_reference_shape_yx=anchor_shape, native_pitch_mm=PITCH_MM,
                  uv_to_top_left_atlas_pixels=dict(
                      scale=[anchor_shape[1], -anchor_shape[0]], offset=[PAD, anchor_shape[0] + PAD]),
                  normalized_atlas_uv_from_obj_uv=dict(
                      scale=[anchor_shape[1] / shape[1], anchor_shape[0] / shape[0]],
                      offset=[PAD / shape[1], 1 - (anchor_shape[0] + PAD) / shape[0]]),
                  anchor_verification=anchor_verification, charts={})
    combined = {}
    scout = candidates()
    for name, folder in folders.items():
        chart_run = folder.parents[1]
        if name == ANCHOR:
            result = load_json(BASE / "weld_audit.json")
        else:
            details = load_json(folder / "stitch_report.json")
            assemblies = load_json(chart_run / "05_report.json")["assemblies"]
            if len(assemblies) != 1:
                raise ValueError(f"{name} has {len(assemblies)} independent components")
            with closing(open_native_ct(configuration(chart_run))) as reader:
                result = measure(folder, reader, write_sections=False)
            result.update(mask_retention=details["geometry"]["mask_retention"],
                          uv_fill_fraction=details["uv_fill_fraction"],
                          chart_width_mm=details["chart_width_mm"],
                          chart_height_mm=details["chart_height_mm"],
                          source_tiles=len(details["placements"]))
            repair_report = folder / "repair_report.json"
            if repair_report.is_file():
                result["repair"] = load_json(repair_report)
        values, edge = residuals(folder)
        result.update(max_adjacent_uv_spacing_voxels=edge,
                      chart_components=ndi.label(shared_quads(arrays(folder)[2]))[1])
        if (edge > MAX_EDGE or result["mask_retention"] < MIN_RETENTION
                or result["chart_components"] != 1
                or any(not v["edges"] or v["p95"] > MAX_SEAM
                       for axis in result["seam_residuals"].values() for v in axis.values())):
            raise ValueError(f"{name} weld failed a geometry gate: {result}")
        if name == ANCHOR:
            report["anchor_verification"]["replayed_owner_residuals"] = summarize(values)
        else:
            z0, z1 = scout[name]["z_range"]
            low, high = result["native_z_range"]
            if low < z0 or high > z1:
                raise ValueError(f"{name} lies beyond its scout Z range")
            xyz, _, valid = arrays(folder)
            seed = scout[name]["xyz_seed"]
            points = xyz[valid]
            distance = np.linalg.norm(points - seed, axis=1).min()
            if distance > 4:
                raise ValueError(f"{name} final chart misses its scout seed by {distance:.3f} voxels")
            angle = polar(points)[:, 1]
            result.update(scout_seed_xyz=seed, distance_from_scout_seed_voxels=distance,
                          retained_polar_angle_range_degrees=[angle.min(), angle.max()],
                          scout_angle_range_degrees=scout[name]["angle_range"],
                          scout_z_range=scout[name]["z_range"])
        for axis, splits in values.items():
            for label, pool in splits.items():
                combined.setdefault(axis, {}).setdefault(label, []).append(pool)
        report["charts"][name] = result
    chart_points = []
    for name in NAMES:
        xyz, _, valid = arrays(folders[name])
        chart_points.append(xyz[valid])
    near, _ = cKDTree(chart_points[0]).query(chart_points[1], workers=4)
    report["lower_chart_vertex_separation_voxels"] = float(near.min())
    if near.min() < 4.5:
        raise ValueError("The lower chart vertices approach within the baseline clearance")
    charts = list(report["charts"].values())
    report["combined"] = dict(
        support_pixels=sum(c["support_pixels"] for c in charts),
        welded_valid_pixels=sum(c["welded_valid_pixels"] for c in charts),
        uv_fill_fraction=sum(c["welded_valid_pixels"] for c in charts) / np.prod(shape),
        chart_width_mm=shape[1] * PITCH_MM, chart_height_mm=shape[0] * PITCH_MM,
        chart_width_height_definition="Atlas raster extent at native pitch, including padding",
        seam_owner_source="Lower chart owner maps and replayed anchor seam labels on the exact anchor geometry",
        seam_residuals=summarize({axis: {label: np.concatenate(pools) for label, pools in splits.items()}
                                  for axis, splits in combined.items()}))
    atomic_json(out / "atlas_audit.json", report)


def render(out, renders, name):
    if STUDIO_TILE_SIZE != 256:
        raise ValueError("Studio requires 256×256 tiles")
    import torch

    torch.set_num_threads(2)
    folder = chart_folders(out)[name]
    dest = renders / name
    dest.mkdir(parents=True, exist_ok=True)
    valid = arrays(folder)[2] & np.load(folder / "inference_valid.npy")
    crop = gain_crop(folder, valid, valid)
    _, model = load_studio_model(torch)
    results = []
    stretches = {}
    for offset in OFFSETS:
        suffix = f"_minus_n_d{offset:+d}"
        result = infer_studio_softloss(folder, model, torch, suffix=suffix,
                                       polarity=-1, depth_offset=offset)
        if result["tile_size"] != 256:
            raise ValueError("Unexpected Studio tile size")
        ct = "ct_d0.png" if offset == 0 else f"ct_d{offset:+d}.png"
        ink = f"ink_studio_softloss{suffix}.png"
        for filename, source, invert in (
            (ct, folder / "surface_volume" / f"{32 + offset:02d}.tif", False),
            (ink, Path(result["probability"]), True),
        ):
            image, stretches[filename] = aligned_image(tifffile.imread(source), valid, invert)
            image.save(dest / filename)
            detail = cropped(image, tuple(crop["crop_shape"][::-1]), crop["crop_to_weld_uv"],
                             Image.Resampling.BICUBIC)
            detail.save(dest / f"lower_z_peak_{filename}")
        results.append({key: value for key, value in result.items()
                        if key not in {"checkpoint", "probability", "image"}})
    atomic_json(dest / "render_report.json", dict(
        shape_yx=valid.shape, native_pitch_mm=PITCH_MM, valid_pixels=valid.sum(),
        offsets="Along the stored +n axis for both CT plane and −n Studio window center",
        crop=crop, display_percentiles=[1, 99], display_ranges=stretches, studio=results))


def append_chart(stream, xyz, normals, mask, box, anchor_box, anchor_shape, offset):
    h, w = anchor_shape
    x0, y0, _, _ = box
    x0, y0 = x0 - anchor_box[0], y0 - anchor_box[1]
    indices = np.zeros(mask.shape, np.int32)
    indices[mask] = np.arange(offset + 1, offset + int(mask.sum()) + 1, dtype=np.int32)
    for y in range(len(mask)):
        x = np.flatnonzero(mask[y])
        if len(x):
            np.savetxt(stream, xyz[y, x], fmt="v %.6f %.6f %.6f")
            uv = np.column_stack(((x0 + x + 0.5) / w, np.full(len(x), 1 - (y0 + y + 0.5) / h)))
            np.savetxt(stream, uv, fmt="vt %.9f %.9f")
            np.savetxt(stream, normals[y, x], fmt="vn %.6f %.6f %.6f")
    faces = 0
    for y, quad_row in enumerate(shared_quads(mask)):
        x = np.flatnonzero(quad_row)
        if len(x):
            a, b = indices[y, x], indices[y, x + 1]
            c, d = indices[y + 1, x + 1], indices[y + 1, x]
            triangles = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
            np.savetxt(stream, np.repeat(triangles, 3, axis=1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
            faces += len(triangles)
    return int(mask.sum()), faces


def pack_textures(audit_report, renders):
    boxes = audit_report["chart_boxes_xyxy"]
    atlas_h, atlas_w = audit_report["atlas_shape_yx"]
    textures = renders / "atlas_textures"
    textures.mkdir(parents=True, exist_ok=True)
    names = ["ct_d0.png" if offset == 0 else f"ct_d{offset:+d}.png" for offset in OFFSETS]
    names += [f"ink_studio_softloss_minus_n_d{offset:+d}.png" for offset in OFFSETS]
    for filename in names:
        atlas = Image.new("LA", (atlas_w, atlas_h))
        for name, (x0, y0, x1, y1) in boxes.items():
            source = BASE / "renders" if name == ANCHOR else renders / name
            with Image.open(source / filename) as chart:
                if chart.size != (x1 - x0, y1 - y0):
                    raise ValueError(f"Atlas texture size differs for {name}/{filename}")
                atlas.paste(chart.convert("LA"), (x0, y0))
        atlas.save(textures / filename)
    transform = audit_report["normalized_atlas_uv_from_obj_uv"]
    scale_u, scale_v = transform["scale"]
    offset_u, offset_v = transform["offset"]
    (renders / "atlas.mtl").write_text(
        "newmtl CT_atlas\nKd 1 1 1\n"
        f"map_Kd -s {scale_u:.12g} {scale_v:.12g} 1 -o {offset_u:.12g} {offset_v:.12g} 0 "
        "-clamp on atlas_textures/ct_d0.png\n")


def pack(out, renders):
    audit_report = load_json(out / "atlas_audit.json")
    archive = renders / "atlas.obj.zst"
    temporary = archive.with_suffix(".zst.partial")
    folders = chart_folders(out)
    structure = {ANCHOR: load_json(BASE / "renders/lateral_peak_verification.json")["mesh_structure"]}
    boxes = audit_report["chart_boxes_xyxy"]
    renders.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(["zstd", "-q", "-T3", "-9", "-f", "-o", str(temporary)],
                          stdin=subprocess.PIPE) as compressor:
        raw = compressor.stdin
        raw.write(b"# PHerc0813, native XYZ and anchor-relative atlas UV\n"
                  b"mtllib atlas.mtl\no 3055e4f\nusemtl CT_atlas\n")
        raw.flush()
        subprocess.run(["zstd", "-dc", "--", str(MESH)], stdout=raw, check=True)
        offset = structure[ANCHOR]["vertices"]
        for name in NAMES:
            raw.write(f"\no {name}\nusemtl CT_atlas\n".encode("ascii"))
            vertices, faces = append_chart(raw, *arrays(folders[name]), boxes[name], boxes[ANCHOR],
                                           audit_report["uv_reference_shape_yx"], offset)
            structure[name] = dict(vertices=vertices, uv_coordinates=vertices, normals=vertices, faces=faces)
            offset += vertices
        raw.close()
        if compressor.wait():
            raise RuntimeError("Atlas compression failed")
    subprocess.run(["zstd", "-qt", "--", str(temporary)], check=True)
    temporary.replace(archive)
    audit_report.update(archive=dict(path=str(archive.relative_to(ROOT)), size_bytes=archive.stat().st_size,
                                     sha256=sha256(archive), mesh_structure=structure))
    atomic_json(renders / "atlas_audit.json", audit_report)


def main():
    ensure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "render", "pack", "textures"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--renders", type=Path, default=RENDERS)
    parser.add_argument("--chart", choices=NAMES)
    parser.add_argument("--source-commit", default=SOURCE_COMMIT, help="Source commit to record in the audit")
    args = parser.parse_args()
    output, renders = args.output.resolve(), args.renders.resolve()
    if args.mode == "audit":
        audit(output, args.source_commit)
    elif args.mode == "render":
        if not args.chart:
            parser.error("--chart is required for render")
        render(output, renders, args.chart)
    elif args.mode == "pack":
        pack(output, renders)
    else:
        pack_textures(load_json(output / "atlas_audit.json"), renders)


if __name__ == "__main__":
    main()
