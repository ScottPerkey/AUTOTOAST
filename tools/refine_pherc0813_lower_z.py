"""Fit overlapping native CT tiles across the connected L02 scout footprint."""
import argparse
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.certify import Relaxer
from pipeline.common import atomic_json, configuration
from pipeline.ct import open_native_ct
from pipeline.geometry import unit
from pipeline.infer import sample_assembly
from pipeline.pherc0813_scout import CENTER
from pipeline.stitch import (
    Chart, StitchHIP, crop_region, direct_ridge_support, largest_surface, physical_spans,
    relax_welded, smooth_centerline_depth, wide_band_centerline_lock,
)
from tools.expand_pherc0813_lateral import MIN_RETENTION
from tools.trace_pherc0813_lower_z import ASSEMBLIES, OUT, PITCH_MM, candidates, polar

TILE = 384
HALO = 32


def hermite(a, b, da, db, t):
    return a + t * (da + t * (3 * (b - a) - 2 * da - db + t * (2 * (a - b) + da + db)))


def parameterize(archive, scout):
    """Interpolate the observed polar cells on one shared native-pitch chart."""
    with np.load(archive) as data:
        points, normals, zz = data["vertices"], data["normals"], data["z"]
        footprint = np.zeros((len(zz) - 1, 360), bool)
        footprint[:, 180:] = data["mask"][:, :180]
        footprint[:, :179] = data["mask"][:, 180:]
    z, a, r = polar(points).T
    at = ((z - zz[0]) / 24).round().astype(int), a.round().astype(int)
    radial = unit(points[:, :2] - CENTER)
    tangent = radial[:, ::-1] * [-1, 1]
    projection = (normals[:, :2] * radial).sum(axis=1)
    values = np.zeros((len(zz), 360, 3))
    values[at] = np.column_stack((
        r, -(normals[:, :2] * tangent).sum(axis=1) * r / projection * (np.pi / 180),
        -normals[:, 2] / projection * 24,
    ))
    a0, a1 = scout["angle_range"]
    z0, z1 = scout["z_range"]
    # Use the median observed arc pitch at each 1° band to make a single UV grid.
    cell_radius = (values[:-1, :-1, 0] + values[1:, :-1, 0]) / 2
    cell_step = np.hypot(np.diff(values[:-1, :, 0], axis=1), cell_radius * (np.pi / 180))
    step = np.array([np.median(cell_step[footprint[:, i], i]) for i in range(a0, a1)])
    arc = np.r_[0, step.cumsum()]
    samples_u = np.interp(np.arange(int(arc[-1]) + 1), arc, np.arange(a0, a1 + 1))
    samples_z = np.arange(z0, z1 + 1)
    j = np.minimum((samples_z - zz[0]) // 24, (z1 - zz[0]) // 24 - 1)
    i = samples_u.astype(int)
    q = (samples_z - zz[j])[:, None] / 24
    t = (samples_u - i)[None, :]
    idx = np.ix_(j, i)
    valid = largest_surface(footprint[idx])
    for a, b in ((j, i), (j, i + 1), (j + 1, i), (j + 1, i + 1)):
        if np.any(values[np.ix_(a, b)][..., 0][valid] <= 0):
            raise ValueError("Scout footprint includes an unmeasured corner")
    r00, ra00, rz00 = values[idx].transpose(2, 0, 1)
    r01, ra01, rz01 = values[np.ix_(j, i + 1)].transpose(2, 0, 1)
    r10, ra10, rz10 = values[np.ix_(j + 1, i)].transpose(2, 0, 1)
    r11, ra11, rz11 = values[np.ix_(j + 1, i + 1)].transpose(2, 0, 1)
    radius = hermite(hermite(r00, r01, ra00, ra01, t), hermite(r10, r11, ra10, ra11, t),
                     rz00 + (rz01 - rz00) * t, rz10 + (rz11 - rz10) * t, q)
    radial = np.stack((np.cos(np.deg2rad(samples_u)), np.sin(np.deg2rad(samples_u))), axis=1)
    xyz = np.empty((*valid.shape, 3), np.float32)
    xyz[..., :2] = CENTER + radius[..., None] * radial
    xyz[..., 2] = samples_z[:, None]
    # Nearby invalid positions carry the nearest local tangent for numerical derivatives.
    nearest = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    xyz[~valid] = xyz[tuple(nearest[:, ~valid])]
    return Chart(xyz, valid, "L02.01")


def align_tiles(chart, cache, hip):
    """Independently fit native ridges in overlapping windows and blend their shifts."""
    h, w = chart.valid.shape
    normals = np.ascontiguousarray(hip.vertex_normals(chart))
    reference = unit(np.cross(np.gradient(chart.xyz, axis=1), np.gradient(chart.xyz, axis=0)))
    fallback = np.linalg.norm(normals, axis=-1) < 0.5
    normals[fallback] = reference[fallback]
    weight = np.zeros((h, w), np.float32)
    strongest = np.zeros_like(weight)
    shift = np.zeros_like(weight)
    owner = np.full((h, w), -1, np.int32)
    reports = []
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            yl, yh = max(0, y - HALO), min(h, y + TILE + HALO)
            xl, xh = max(0, x - HALO), min(w, x + TILE + HALO)
            region = np.s_[yl:yh, xl:xh]
            mask = chart.valid[region]
            if not mask.any():
                continue
            points, refs = chart.xyz[region][mask], normals[region][mask]
            hit_count = 0
            measured_depth = np.full(mask.shape, np.nan, np.float32)
            vals = []
            for start in range(0, len(points), 32768):
                p = points[start:start + 32768]
                n = refs[start:start + 32768]
                found, measured, scores = cache.query(p, n, 4.25)
                depth = ((found - p) * n).sum(axis=1)
                hit = (scores > 0) & (abs((measured * n).sum(axis=1)) >= .90)
                hit_count += int(hit.sum())
                vals.append(np.where(hit, depth, np.nan))
            measured_depth[mask] = np.concatenate(vals)
            delta = smooth_centerline_depth(measured_depth, np.isfinite(measured_depth), mask, 4.25)
            def taper(coordinates, start):
                distance = np.minimum(coordinates - start, start + TILE - 1 - coordinates)
                return np.clip(1 + distance / (HALO + 1), 0, 1)

            influence = taper(np.arange(yl, yh), y)[:, None] * taper(np.arange(xl, xh), x)
            influence = (influence * mask).astype(np.float32)
            shift[region] += influence * delta
            weight[region] += influence
            claim = influence > strongest[region]
            strongest[region][claim] = influence[claim]
            owner[region][claim] = len(reports)
            reports.append(dict(tile_uv_xyxy=[xl, yl, xh, yh], points=len(points), ridge_hits=hit_count))
    chart.xyz[chart.valid] += (shift[chart.valid] / weight[chart.valid])[:, None] * normals[chart.valid]
    return normals, owner, reports


def refine(out):
    name = "L02.01"
    row = candidates()[name]
    root = out / name
    cfg = configuration(root)
    if not cfg["offline"]:
        raise ValueError("CT must be local")
    chart = parameterize(out / "L02_scout.npz", row)
    with closing(open_native_ct(cfg)) as reader:
        relaxer = Relaxer(reader, cfg["fit_iterations"])
        hip = StitchHIP(1.0, cfg["profile"]["geometry"]["max_surface_distance_voxels"])
        with relaxer.ct_cache(cfg) as cache:
            normals, owner, tiles = align_tiles(chart, cache, hip)
            print("Native tile fits:", len(tiles), "union pixels:", int(chart.valid.sum()), flush=True)
            chart, geometry = relax_welded(chart, normals, cfg, relaxer, hip, cache,
                                           min_retention=MIN_RETENTION)
            detail = wide_band_centerline_lock(chart, normals, cfg, cache, hip, owner)
            region = crop_region(chart.valid)
            chart = Chart(np.ascontiguousarray(chart.xyz[region]), np.ascontiguousarray(chart.valid[region]), name)
            normals, owner = np.ascontiguousarray(normals[region]), np.ascontiguousarray(owner[region])
            support = np.zeros_like(chart.valid)
            ridge = direct_ridge_support(chart, normals, cache, support_mask=support)
        spans = physical_spans(chart, PITCH_MM)
        print("Welded L02.01", spans, geometry, ridge, flush=True)
        folder = root / ASSEMBLIES
        folder.mkdir(parents=True, exist_ok=True)
        for key, data in (("xyz", chart.xyz), ("normals", normals), ("valid", chart.valid),
                          ("source_owner", owner), ("direct_ridge_support", support)):
            np.save(folder / f"{key}.npy", data)
        coverage = sample_assembly(folder, reader, chart.xyz, normals, chart.valid, 1.0)
        np.save(folder / "inference_valid.npy", coverage)
        atomic_json(folder / "sampling_report.json", dict(
            native_pitch_voxels=1, depth_planes=65, covered_pixels=coverage.sum(),
            downloaded_chunks=reader.downloaded))
        result = dict(id=folder.name, placements=tiles, geometry=geometry, centerline_lock=detail,
                      final_ct_ridge_support=ridge, uv_fill_fraction=chart.valid.mean(),
                      chart_width_mm=spans[0], chart_height_mm=spans[1],
                      uv_width=chart.valid.shape[1], uv_height=chart.valid.shape[0],
                      parameterization="Arc-length polar scout cells, native CT tile overlap blend "
                                       "and baseline post-ARAP weld cleanup")
        atomic_json(folder / "stitch_report.json", result)
        atomic_json(root / "05_report.json", dict(assemblies=[result]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    refine(parser.parse_args().output.resolve())
