"""One bounded vertical weld test of the saved PHerc0813 Z=6400 seed."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import stitch
from pipeline.certify import Relaxer
from pipeline.common import atomic_json
from pipeline.ct import NativeCT
from pipeline.geometry import RidgeField, sample_points, triangles
from pipeline.grow import grow_ribbons
from pipeline.hip import ResidentCT, TileLoader, library
from tools.audit_pherc0813_wraps import OFFSETS, mark_edges, ridge_flags

BASE = ROOT / "outputs/pherc0813_v10_letters/z6400_fullres/expanded_4cm2"
OUT = ROOT / "outputs/pherc0813_z6400_vertical_weld"
Z_STOP = 10_500
Z_BOUNDS = (3_600, 9_601)
MAX_ROWS = 2_400
OVERLAP_ROWS = 160
MIN_AREA = 0.45
SHEET = "sheet_0002"


def load_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class BoundedCT(NativeCT):
    def __init__(self, cfg):
        profile = cfg["profile"]
        super().__init__(offline=cfg["offline"], cache=ROOT / profile["cache_dir"],
                         source=profile["source"], metadata=profile["metadata"],
                         native_z_stop=Z_STOP)
        self.max_read_z = -1
        self.max_chunk_z = -1

    def chunk_ranges(self, low, high):
        ranges = super().chunk_ranges(low, high)
        self.max_read_z = max(self.max_read_z, int(high[0]) - 1)
        self.max_chunk_z = max(self.max_chunk_z, ranges[0].stop * int(self.chunks[0]) - 1)
        return ranges

    def audit(self):
        return dict(max_requested_native_z=self.max_read_z, max_backing_chunk_native_z=self.max_chunk_z,
                    native_z_stop=Z_STOP, roi_bytes_read=self.roi_bytes_read,
                    downloaded_chunks=self.downloaded)


def z_span(xyz, *, halo=0):
    z = np.asarray(xyz)[..., 2]
    if not len(z) or not np.isfinite(z).all():
        raise ValueError("Expected finite native vertex coordinates")
    low, high = float(z.min()), float(z.max())
    if low - halo < 0 or np.floor(high + halo) + 1 >= Z_STOP:
        raise ValueError(f"Native Z span {low}..{high} with halo {halo} violates the guard")
    return [low, high]


class BoundedResident(ResidentCT):
    def query(self, xyz, reference, search):
        z_span(xyz, halo=search + 4.5)
        result = super().query(xyz, reference, search)
        z_span(result[0])
        return result


def vertical_path(folder, suffix):
    return folder / "vertical" / f"{SHEET}_{suffix}.npy"


def march(offline):
    cfg = load_json(BASE / "run_config.json")
    cfg.update(z_bounds=Z_BOUNDS, native_z_stop=Z_STOP, offline=offline)
    seeds = [seed for seed in load_json(BASE / "seeds.json") if seed["id"] == SHEET]
    if len(seeds) != 1 or cfg["seed_z"] != 6400:
        raise ValueError("Expected the saved sheet_0002 from the nominal Z=6400 search")
    seed_z_span = z_span(seeds[0]["xyz"], halo=20)
    (OUT / "vertical").mkdir(parents=True, exist_ok=True)
    if (OUT / "run_config.json").exists():
        raise FileExistsError("The bounded march has already been initialized")
    atomic_json(OUT / "run_config.json", cfg)
    atomic_json(OUT / "seeds.json", seeds)
    reader = BoundedCT(cfg)
    try:
        volume = reader.shape[::-1]
        x0, y0, x1, y1 = cfg["xy_bounds"]
        lo, hi = Z_BOUNDS
        lib = library("libhip_sheet_geometry.so")
        loader = TileLoader(RidgeField(reader))
        with BoundedResident(lib, loader, [x0, y0, lo - 32, x1, y1, hi + 32], volume) as field:
            sheets = grow_ribbons(field, seeds, cfg, OUT / "vertical")
        for sheet in sheets:
            xyz = np.load(vertical_path(OUT, "xyz"), mmap_mode="r")
            valid = np.load(vertical_path(OUT, "valid"), mmap_mode="r")
            sheet["native_z_span"] = z_span(xyz, halo=20)
            sheet["valid_native_z_span"] = z_span(xyz[valid], halo=20)
        report = dict(ct_only=True, sheets=sheets, requested_z_half_open=Z_BOUNDS,
                      seed_native_z_span=seed_z_span, single_chart_capacity_rows_columns=[2560, 5120],
                      seed_sha256=sha256(BASE / "seeds.json"),
                      hip_library_sha256=sha256(ROOT / "build/libhip_sheet_geometry.so"),
                      bounds=reader.audit())
        atomic_json(OUT / "02_report.json", report)
        print(json.dumps(report), flush=True)
    finally:
        reader.close()


def certify_bands():
    cfg = load_json(OUT / "run_config.json")
    record, = load_json(OUT / "02_report.json")["sheets"]
    rows = record["rows"]
    count = max(2, (rows - OVERLAP_ROWS + MAX_ROWS - OVERLAP_ROWS - 1)
                // (MAX_ROWS - OVERLAP_ROWS))
    seams = np.linspace(0, rows - OVERLAP_ROWS, count + 1, dtype=int)
    arrays = {key: np.load(vertical_path(OUT, key), mmap_mode="r")
              for key in ("xyz", "normals", "valid")}
    bands = []
    for index, (start, end) in enumerate(zip(seams[:-1], seams[1:])):
        start, stop = int(start), int(end + OVERLAP_ROWS)
        overlap = bands[-1]["rows_half_open"][1] - start if index else 0
        if index and overlap < OVERLAP_ROWS:
            raise ValueError(f"Band {index + 1} overlaps only {overlap} rows")
        if not OVERLAP_ROWS < stop - start <= MAX_ROWS:
            raise ValueError(f"Invalid row band {start}:{stop}")
        folder = OUT / "bands" / f"band_{index + 1:02d}"
        (folder / "vertical").mkdir(parents=True, exist_ok=False)
        span = z_span(arrays["xyz"][start:stop], halo=20)
        for key, array in arrays.items():
            np.save(vertical_path(folder, key), array[start:stop])
        band_cfg = dict(cfg, z_bounds=[max(Z_BOUNDS[0], int(np.floor(span[0])) - 16),
                                      min(Z_BOUNDS[1], int(np.ceil(span[1])) + 16)])
        atomic_json(folder / "run_config.json", band_cfg)
        atomic_json(folder / "02_report.json", dict(ct_only=True, sheets=[dict(
            record, rows=stop - start, valid_vertices=int(arrays["valid"][start:stop].sum()))]))
        bands.append(dict(path=str(folder.relative_to(OUT)), rows_half_open=[start, stop],
                          row_count=stop - start, native_z_span=span,
                          previous_overlap_rows=overlap))
    atomic_json(OUT / "band_plan.json", bands)
    for band in bands:
        folder = OUT / band["path"]
        print(f"Certifying {band['path']} rows {band['rows_half_open']}", flush=True)
        with (folder / "03_expand_and_certify.log").open("w") as log:
            result = subprocess.run([sys.executable, str(ROOT / "pipeline/03_expand_and_certify.py"),
                                     "--output-dir", str(folder)], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode not in (0, 2) or not (folder / "03_report.json").is_file():
            raise RuntimeError((folder / "03_expand_and_certify.log").read_text())
        certificate, = load_json(folder / "03_report.json")["sheets"]
        surface = folder / "surfaces" / SHEET
        xyz = np.load(surface / "xyz.npy", mmap_mode="r")
        band.update(certified_native_z_span=z_span(xyz, halo=20),
                    surface=str(surface.relative_to(OUT)), certificate=certificate)
        atomic_json(OUT / "bands_report.json", bands)
        print(f"{band['path']} certified={certificate['certified']}", flush=True)


def weld():
    cfg = load_json(OUT / "run_config.json")
    bands = load_json(OUT / "bands_report.json")
    report = dict(accepted=False, overlaps=[], gap_bridges_enabled=False)
    folders = [OUT / band["surface"] for band in bands]
    charts = list(stitch.load_charts(folders))
    if [source.path for source in charts] != folders:
        report["rejection"] = "At least one band failed the Stage 3 certificate"
        atomic_json(OUT / "weld_report.json", report)
        return
    distance = cfg["profile"]["geometry"]["max_surface_distance_voxels"]
    hip = stitch.StitchHIP(1.0, distance, max_gap=0.0)
    edges = []
    for index, (a, b) in enumerate(zip(charts, charts[1:])):
        first, second = a.load(), b.load()
        low = np.maximum(a.bounds[0], b.bounds[0]) - hip.search_radius
        high = np.minimum(a.bounds[1], b.bounds[1]) + hip.search_radius
        evidence = stitch.overlap_for_pair(first, second, hip, low, high)
        if evidence is None:
            evidence = stitch.overlap_for_pair(first, second, hip, low, high, stride=1)
        hip.release_surfaces()
        report["overlaps"].append(dict(bands=[index + 1, index + 2], evidence=evidence))
        if evidence is not None:
            edges.append((index, index + 1, evidence))
    if len(edges) != len(bands) - 1:
        report["rejection"] = "Consecutive bands did not all register on their overlap"
        atomic_json(OUT / "weld_report.json", report)
        return
    group = list(range(len(charts)))
    signs, accepted, conflicts = stitch.component_polarities(group, edges)
    if conflicts:
        raise ValueError("Consecutive overlap registrations have conflicting polarity")
    shifts, report["normal_depth_alignment"] = stitch.align_normal_depths(group, accepted, signs)
    for item, (a, b, edge) in zip(report["overlaps"], accepted):
        fit = edge["depth_fit"]
        offset = np.array([shifts[a] * signs[a], shifts[b] * signs[b]])
        remaining = fit["squared_error"] + offset @ fit["gram"] @ offset - 2 * offset @ fit["rhs"]
        item["rms_before_voxels"] = float(np.sqrt(fit["squared_error"] / edge["matches"]))
        item["rms_after_voxels"] = float(np.sqrt(max(0, remaining) / edge["matches"]))
    xyz, normals, owners, report["placements"] = stitch.merge_component(
        group, charts, signs, accepted, shifts, hip)
    z_span(xyz, halo=20)
    chart, normals, owner, origin, parameterization, _ = stitch.grid_surface(
        xyz, normals, owners, hip, cfg["profile"]["voxel_um"] / 1000)
    del xyz, owners
    z_span(chart.xyz[chart.valid], halo=20)
    report.update(projected_shape=list(chart.valid.shape), projected_pixels=int(chart.valid.sum()),
                  canvas_origin_uv=origin, parameterization=parameterization)
    reader = BoundedCT(cfg)
    try:
        relaxer = Relaxer(reader, cfg["fit_iterations"])
        with relaxer.ct_cache(cfg) as cache:
            report["pre_arap_ridge_vertices"] = stitch.snap_composite(chart, normals, cfg, cache, hip)
            z_span(chart.xyz[chart.valid], halo=20)
            report["pre_arap_source_boundary_steps"] = stitch.ownership_steps(chart, owner, normals)
            try:
                chart, report["geometry"] = stitch.relax_welded(
                    chart, normals, cfg, relaxer, hip, cache, min_retention=stitch.PHERC0813_MIN_RETENTION)
            except stitch.WeldedGeometryError as error:
                report.update(rejection=str(error), cleanup_attempts=error.cleanup,
                              saved_surface="diagnostic projected weld before ARAP cleanup")
            else:
                region = stitch.crop_region(chart.valid)
                chart = stitch.Chart(np.ascontiguousarray(chart.xyz[region]), chart.valid[region], chart.name)
                owner, normals = owner[region], np.ascontiguousarray(normals[region])
                chart, polished, report["post_arap_ridge_polish"] = stitch.polish_welded(
                    chart, hip.vertex_normals(chart), owner, cfg, cache, hip)
                report["geometry"].update(polished)
                report["wide_band_centerline_lock"] = stitch.wide_band_centerline_lock(
                    chart, normals, cfg, cache, hip, owner)
                ridge = stitch.direct_ridge_support(chart, normals, cache)
                report["final_ct_ridge_support"] = ridge
                report["accepted"] = ridge["fraction"] >= max(cfg["min_ridge_support"], 0.15)
                report["saved_surface"] = "cleaned welded chart"
                if not report["accepted"]:
                    report["rejection"] = "Cleaned weld failed the Stage 5 direct ridge-support floor"
            report["native_z_span"] = z_span(chart.xyz[chart.valid], halo=20)
        region = stitch.crop_region(chart.valid)
        final_chart = stitch.Chart(np.ascontiguousarray(chart.xyz[region]), chart.valid[region], chart.name)
        reference = normals[region]
        normals = hip.vertex_normals(final_chart)
        normals[final_chart.valid & ((normals * reference).sum(axis=-1) < 0)] *= -1
        owner = owner[region]
        report["final_source_boundary_steps"] = stitch.ownership_steps(final_chart, owner, normals)
        for name, array in dict(xyz=final_chart.xyz, normals=normals, valid=final_chart.valid, owner=owner).items():
            np.save(OUT / f"{name}.npy", array)
        report["bounds"] = reader.audit()
        atomic_json(OUT / "weld_report.json", report)
        print(report.get("rejection", "Accepted welded geometry"), flush=True)
    finally:
        reader.close()


def supported_component(reader, xyz, normals, valid, pitch):
    z_span(xyz[valid], halo=14)
    stack, covered = sample_points(reader, xyz, normals, valid, OFFSETS)
    passing = np.zeros(valid.shape, bool)
    switches = np.zeros_like(passing)
    for start in range(0, len(valid), 128):
        stop = min(start + 128, len(valid))
        lo, hi = max(0, start - 1), min(stop + 1, len(valid))
        band = slice(lo, hi)
        window = slice(start - lo, stop - lo)
        near, competing, switch = ridge_flags(stack[:, band], covered[band])
        bad, _ = mark_edges(xyz[band], normals[band], covered[band])
        passing[start:stop] = (covered[band] & near & ~competing & ~switch & ~bad)[window]
        switches[start:stop] = switch[window]
    labels, count = ndi.label(passing)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    support = labels == counts.argmax() if count else passing
    area = 0.0
    for start in range(0, len(valid) - 1, 128):
        faces = triangles(xyz[start:start + 129], support[start:start + 129])
        area += np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]),
                               axis=-1).sum(dtype=np.float64) / 2
    pixels = int(support.sum())
    factor = (pitch / 10000) ** 2
    summary = dict(support_pixels=pixels, supported_mesh_cm2=area * factor,
                   supported_uv_cm2=pixels * factor, sampled_vertices=int(covered.sum()),
                   ridge_switch_flagged_vertices=int(switches.sum()),
                   ridge_switch_vertex_rate=float(switches.sum() / covered.sum()) if covered.any() else None,
                   supported_native_z_span=z_span(xyz[support]) if pixels else None)
    return support, covered, switches, summary


def native_cut(reader, point, normal, traces):
    """Sample an oblique native-voxel CT section in the normal/Z plane."""
    horizontal = normal[:2] / np.linalg.norm(normal[:2])
    tangent = np.array([-horizontal[1], horizontal[0]])
    radial, axial = np.meshgrid(np.arange(-56, 57), np.arange(-56, 57))
    coords = np.broadcast_to(point, (*radial.shape, 3)).copy()
    coords[..., :2] += radial[..., None] * horizontal
    coords[..., 2] += axial
    z_span(coords, halo=2)
    low = np.floor(coords.min(axis=(0, 1))).astype(int)
    high = np.ceil(coords.max(axis=(0, 1))).astype(int) + 2
    ct = reader.read(low, high)
    section = ndi.map_coordinates(ct, (coords - low)[..., ::-1].transpose(2, 0, 1),
                                  order=1, prefilter=False)
    lo, hi = np.percentile(section, [2, 98])
    image = Image.fromarray(np.uint8(np.clip((section.astype(float) - lo) / max(1, hi - lo), 0, 1) * 255))
    image = image.convert("RGB").resize((226, 226), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    for x in (50, 62):
        draw.line((2 * x, 100, 2 * x, 126), fill="#ffe177")
    for points, color in traces:
        delta = points - point
        visible = (np.abs(delta[:, :2] @ tangent) <= 0.9) & (np.abs(delta[:, 2]) <= 56)
        plane = delta[visible]
        u = plane[:, :2] @ horizontal
        for x, z in zip(u, plane[:, 2]):
            if abs(x) <= 56:
                px, py = int(2 * (x + 56)), int(2 * (z + 56))
                draw.rectangle((px, py, px + 1, py + 1), fill=color)
    return image


def section_diagnostics(reader, bands, surfaces, welded=None):
    ribbon = np.load(vertical_path(OUT, "xyz"), mmap_mode="r")
    ribbon_normals = np.load(vertical_path(OUT, "normals"), mmap_mode="r")
    records = []
    for index, (a, b) in enumerate(zip(surfaces, surfaces[1:])):
        first, second = a[0][a[2]], b[0][b[2]]
        start = bands[index + 1]["rows_half_open"][0]
        stop = bands[index]["rows_half_open"][1]
        upstream, downstream = z_span(first), z_span(second)
        overlap = [max(upstream[0], downstream[0]), min(upstream[1], downstream[1])]
        gap = max(0.0, overlap[0] - overlap[1])
        montage = Image.new("RGB", (714, 276), "#25272b")
        draw = ImageDraw.Draw(montage)
        status = "failed seam windows" if welded is None else "welded seam windows"
        draw.text((5, 4), f"Bands {index + 1} / {index + 2}   {status}", fill="white")
        draw.text((5, 247), "Orange/blue: certified bands   Green: welded   Gray: vertical march   Yellow: +/-6 native voxels",
                  fill="white")
        raw_points = ribbon.reshape(-1, 3)
        traces = [(raw_points, "#a8a8a8"), (first, "#ff7849"), (second, "#59c9ff")]
        positions = []
        if welded is not None:
            combined, owner = welded
            edge = np.zeros_like(combined.valid)
            for axis in (0, 1):
                left, right = np.swapaxes(owner, 0, axis)[:-1], np.swapaxes(owner, 0, axis)[1:]
                good = np.swapaxes(combined.valid, 0, axis)
                join = good[:-1] & good[1:] & (np.minimum(left, right) == index) & (abs(left - right) == 1)
                np.swapaxes(edge, 0, axis)[:-1] |= join
            positions = sorted(np.flatnonzero(edge), key=lambda loc: combined.xyz[..., 2].flat[loc])
            traces.append((combined.xyz[combined.valid], "#7df778"))
        chart_locs = []
        if positions:
            for loc in np.array(positions)[np.linspace(0, len(positions) - 1, 3).astype(int)]:
                point = combined.xyz.reshape(-1, 3)[loc]
                row = int(np.argmin(abs(ribbon[:, 0, 2] - point[2])))
                col = int(cKDTree(ribbon[row]).query(point)[1])
                chart_locs.append(("Weld ownership boundary", point, ribbon_normals[row, col]))
        else:
            for label, points, limit in (("Upstream certified rim", first, upstream[1]),
                                         ("Planned overlap center", raw_points, ribbon[(start + stop) // 2, 0, 2]),
                                         ("Downstream certified rim", second, downstream[0])):
                row = int(np.argmin(abs(ribbon[:, 0, 2] - limit)))
                choices = points[abs(points[:, 2] - limit) < 2]
                _, point_id = cKDTree(choices).query(ribbon[row, len(ribbon[row]) // 2])
                point = choices[point_id]
                col = int(cKDTree(ribbon[row]).query(point)[1])
                chart_locs.append((label, point, ribbon_normals[row, col]))
        centers = []
        for panel, (label, point, normal) in enumerate(chart_locs):
            montage.paste(native_cut(reader, point, normal, traces), (5 + 238 * panel, 19))
            draw.text((6 + 238 * panel, 258), f"{label}, Z={point[2]:.1f}", fill="white")
            centers.append(dict(label=label, native_xyz=point.tolist()))
        name = f"seam_{index + 1:02d}_native_sections.png"
        montage.save(OUT / name)
        records.append(dict(bands=[index + 1, index + 2], input_overlap_rows=stop - start,
                            certified_z_spans=[upstream, downstream], certified_axial_gap_voxels=gap,
                            certified_shared_z_span=overlap if not gap else None,
                            cross_sections=name, sections=centers))
    return records


def audit():
    cfg = load_json(OUT / "run_config.json")
    bands = load_json(OUT / "bands_report.json")
    weld_report = load_json(OUT / "weld_report.json")
    baseline = load_json(BASE / "geometry.json")
    pitch = cfg["profile"]["voxel_um"]
    reader = BoundedCT(cfg)
    try:
        surfaces = [tuple(np.load(OUT / band["surface"] / f"{key}.npy", mmap_mode="r")
                          for key in ("xyz", "normals", "valid")) for band in bands]
        summaries, masks = [], []
        for band, (xyz, normal, valid) in zip(bands, surfaces):
            mask, _, _, summary = supported_component(reader, xyz, normal, valid, pitch)
            summaries.append(dict(band=band["path"], **summary))
            masks.append(mask)
            print(f"{band['path']} supported mesh area {summary['supported_mesh_cm2']:.5f} cm²", flush=True)
        result = dict(status="stop", reason=weld_report.get("rejection"),
                      support_pixels=0, supported_mesh_cm2=0.0, supported_uv_cm2=0.0,
                      ridge_switch_rate_across_seam=None, ridge_switch_rate_interior=None,
                      same_wrap_seam_verified=False, required_supported_mesh_cm2=MIN_AREA,
                      baseline={key: baseline[key] for key in ("support_pixels", "supported_mesh_cm2")},
                      pilot="PHerc0813 sheet_0002, nominal Z=6400", unwelded_bands=summaries,
                      render="skip")
        welded = None
        if weld_report["accepted"]:
            xyz, normals, valid, owner = (np.load(OUT / f"{key}.npy", mmap_mode="r")
                                          for key in ("xyz", "normals", "valid", "owner"))
            chart = stitch.Chart(xyz, valid, "welded chart")
            welded = chart, owner
            support, covered, switches, summary = supported_component(reader, xyz, normals, valid, pitch)
            seam = np.zeros_like(valid)
            steps = stitch.ownership_steps(chart, owner, normals, seam)
            seam_mask, interior = covered & seam, covered & ~ndi.binary_dilation(seam, iterations=4)
            result.update(summary, welded_source_boundary=steps,
                          ridge_switch_rate_across_seam=float(switches[seam_mask].mean()) if seam_mask.any() else None,
                          ridge_switch_rate_interior=float(switches[interior].mean()) if interior.any() else None,
                          reason="Area below the stop threshold" if summary["supported_mesh_cm2"] < MIN_AREA
                          else "Seam and same-wrap continuity require inspection of native sections",
                          status="stop" if summary["supported_mesh_cm2"] < MIN_AREA else "review_required")
            Image.fromarray(support.astype(np.uint8) * 255).save(OUT / "support.png")
        else:
            # An empty welded mask is intentional when no geometry joined.
            width = max(mask.shape[1] for mask in masks)
            Image.fromarray(np.zeros((load_json(OUT / "02_report.json")["sheets"][0]["rows"], width),
                                     np.uint8)).save(OUT / "support.png")
            montage = Image.new("L", (sum(mask.shape[1] for mask in masks) + 8 * (len(masks) - 1),
                                      max(mask.shape[0] for mask in masks)))
            x = 0
            for mask in masks:
                montage.paste(Image.fromarray(mask.astype(np.uint8) * 255), (x, 0))
                x += mask.shape[1] + 8
            montage.save(OUT / "unwelded_band_support.png")
            result["ridge_switch_rate_reason"] = "No registered seam or welded interior to measure"
        result["seams"] = section_diagnostics(reader, bands, surfaces, welded)
        result["bounds"] = reader.audit()
        atomic_json(OUT / "geometry.json", result)
        print(json.dumps(result), flush=True)
    finally:
        reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("march", "certify", "weld", "audit"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.stage == "march":
        march(args.offline)
    elif args.stage == "certify":
        certify_bands()
    elif args.stage == "weld":
        weld()
    else:
        audit()


if __name__ == "__main__":
    main()
