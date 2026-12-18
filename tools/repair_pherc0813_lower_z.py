"""Repair the two lower-Z charts using the baseline weld and cached native CT."""
import argparse
from contextlib import closing
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy import ndimage as ndi
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.audit_pherc0813_z8600_tiled import stats
from pipeline.certify import Relaxer
from pipeline.common import atomic_json, configuration, ensure_environment
from pipeline.ct import open_native_ct
from pipeline.geometry import sample_points, unit
from pipeline.infer import sample_assembly
from pipeline.pherc0813_scout import CENTER
from pipeline.stitch import Chart, direct_ridge_support, largest_surface, physical_spans, shared_quads
from tools.expand_pherc0813_lateral import MAX_EDGE
from tools.pack_pherc0813_lower_z import arrays, residuals, summarize
from tools.trace_pherc0813_lower_z import ASSEMBLIES, NAMES, OUT, PITCH_MM, load_json, polar

REPAIRED = OUT.with_name("pherc0813_lower_z_repair")
MAX_DRIFT = 0.30
STEP = 0.25
SEARCH = 3.0
OFFSETS = np.arange(-SEARCH - 1.5, SEARCH + 1.5 + STEP, STEP)
EDGES = ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]))


def masked_blur(values, mask, sigma):
    weight = ndi.gaussian_filter(mask.astype(np.float32), sigma)
    return ndi.gaussian_filter(np.where(mask, values, 0).astype(np.float32), sigma) / np.maximum(weight, 1e-10)


def fiber_gradient(image, valid):
    """Local squared gradient energy after removing the two-voxel CT background."""
    image = image.astype(np.float32)
    high = image - masked_blur(image, valid, 2)
    du = ndi.sobel(high, axis=1) / 8
    dv = ndi.sobel(high, axis=0) / 8
    return du**2 + dv**2


def sharpness(image, mask):
    inside = ndi.binary_erosion(mask, iterations=8)
    return float(np.sqrt(fiber_gradient(image, mask)[inside].mean(dtype=np.float64)))


def select_depth(reader, xyz, normals, valid, ridge_weight, *, ridge_center=None):
    """Maximize local fiber contrast and normal-direction ridge prominence."""
    stack, covered = sample_points(reader, xyz, normals, valid, OFFSETS, partial=True)
    interior = ndi.binary_erosion(covered, iterations=3)
    if not interior.any():
        raise ValueError("No covered neighborhoods in the CT search stack")
    wing = int(1.5 / STEP)
    candidates = range(wing, len(OFFSETS) - wing)
    best = np.full(valid.shape, -np.inf, np.float32)
    depth = np.zeros(valid.shape, np.float32)
    for i in candidates:
        offset = OFFSETS[i]
        gradient = np.sqrt(masked_blur(fiber_gradient(stack[i], covered), interior, 2.5))
        ridge = stack[i].astype(np.float32) - (stack[i - wing].astype(np.float32) + stack[i + wing]) / 2
        prominence = masked_blur(ridge, covered, 2.5)
        score = gradient + ridge_weight * prominence - 0.15 * abs(offset)
        if ridge_center is not None:
            # Use the measured CT ridge to constrain the fiber-gradient peak
            # to the same papyrus layer, even where contrast rises in an air gap.
            score -= 6 * np.maximum(abs(offset - ridge_center) - 0.4, 0)**2
        better = covered & (score > best)
        best[better], depth[better] = score[better], offset
    depth = masked_blur(depth, covered, 3)
    if ridge_center is not None:
        depth = np.clip(depth, ridge_center - 0.65, ridge_center + 0.65)
    return np.clip(depth, -SEARCH, SEARCH)


def surface_normals(xyz, valid, reference):
    """Use central differences where possible and one-sided differences at the rim."""
    derivatives = []
    for axis in (1, 0):
        delta = np.diff(xyz, axis=axis)
        first, second = (np.s_[:, :-1], np.s_[:, 1:]) if axis == 1 else (np.s_[:-1], np.s_[1:])
        edges = valid[first] & valid[second]
        tangent = np.zeros_like(xyz)
        tangent[first][edges] = delta[edges]
        tangent[second][edges] += delta[edges]
        derivatives.append(tangent)
    normals = unit(np.cross(*derivatives))
    normals[np.einsum("ijk,ijk->ij", normals, reference) < 0] *= -1
    missing = np.linalg.norm(normals, axis=-1) < 0.5
    normals[missing] = reference[missing]
    return normals


def fill_chart(xyz, reference, valid):
    """Fill enclosed gaps in a polar parameterization, then round the exterior rim."""
    filled = ndi.binary_fill_holes(valid)
    # Smooth the signed distance to remove square notches at the cleaned rim.
    padded = np.pad(filled, 64, mode="edge")
    distance = ndi.distance_transform_edt(padded) - ndi.distance_transform_edt(~padded)
    smooth = ndi.gaussian_filter(distance, 20)[64:-64, 64:-64] > 0
    mask = largest_surface(ndi.binary_fill_holes(smooth | filled))
    y, x = np.nonzero(valid)
    z, angle, radius = polar(xyz[valid]).T
    # Fit a cylindrical trend so interpolation does not contract towards the axis.
    count = np.bincount(x, minlength=valid.shape[1])
    columns = np.flatnonzero(count)
    trend = np.empty((2, valid.shape[1]))
    for i, values in enumerate((angle, radius)):
        mean = np.bincount(x, weights=values, minlength=len(count))[columns] / count[columns]
        trend[i] = ndi.gaussian_filter1d(np.interp(np.arange(len(count)), columns, mean), 24)
    angle0, radius0 = trend
    z0 = float(np.median(z - y)) + np.arange(valid.shape[0])
    # Extend the residuals from the observed sheet on successively finer scales.
    offsets = np.zeros(valid.shape, np.float32)
    fields = []
    distance = ndi.distance_transform_edt(~valid)
    rim = ndi.distance_transform_edt(valid)
    blend = np.clip(rim / 16, 0, 1)
    blend = blend**2 * (3 - 2 * blend)
    for values, base in ((radius - radius0[x], radius0[None]),
                         ((angle - angle0[x]) * np.pi / 180 * radius0[x], np.zeros((1, 1))),
                         (z - z0[y], z0[:, None])):
        offsets[valid] = values
        field = masked_blur(offsets, valid, 48)
        for sigma in (24, 12, 6, 3):
            local = masked_blur(offsets, valid, sigma)
            weight = np.clip(2 - distance / sigma, 0, 1)
            weight = weight**2 * (3 - 2 * weight)
            field = field * (1 - weight) + local * weight
        fields.append(field * (1 - blend) + offsets * blend + base)
    r, arc, zz = fields
    phi = np.deg2rad(angle0)[None] + arc / radius0
    extended = np.stack((CENTER[0] + r * np.cos(phi), CENTER[1] + r * np.sin(phi), zz), axis=-1)
    extended = extended.astype(np.float32)
    extended[valid & (rim >= 16)] = xyz[valid & (rim >= 16)]
    extended[~mask] = 0
    nearest = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    normals = surface_normals(extended, mask, reference[tuple(nearest)])
    return extended, normals, mask


def bound_interpolated_edges(xyz, valid):
    """Relax local overlong edges where the interpolant meets the welded chart."""
    for _ in range(8):
        changed = False
        for first, second in EDGES:
            delta = xyz[second] - xyz[first]
            length = np.linalg.norm(delta, axis=-1)
            over = valid[first] & valid[second] & (length > MAX_EDGE - 0.01)
            if over.any():
                correction = 0.5 * (1 - (MAX_EDGE - 0.02) / length[over])
                xyz[first][over] += correction[:, None] * delta[over]
                xyz[second][over] -= correction[:, None] * delta[over]
                changed = True
        if not changed:
            break


def apply_depth(xyz, normals, valid, depth, z_bounds):
    """Keep the normal move within the native Z bounds and preserve UV edge order."""
    zlo, zhi = z_bounds
    z_delta = depth * normals[..., 2]
    z = xyz[..., 2]
    exceeds = valid & ((z + z_delta < zlo) | (z + z_delta > zhi))
    if exceeds.any():
        thickness = np.maximum(0, np.where(z_delta > 0, zhi - z, z - zlo))
        depth[exceeds] *= thickness[exceeds] / abs(z_delta[exceeds])
    adjusted = np.array(xyz)
    for step in range(30):
        adjusted[valid] = xyz[valid] + depth[valid, None] * normals[valid]
        adjusted[..., 2][valid] = np.clip(adjusted[..., 2][valid], zlo, zhi)
        limit = np.zeros_like(valid)
        for first, second in EDGES:
            old = xyz[second] - xyz[first]
            new = adjusted[second] - adjusted[first]
            folding = np.einsum("ijk,ijk->ij", old, new) < 0.25 * np.sum(old**2, axis=-1)
            stretched = np.sum(new**2, axis=-1) > MAX_EDGE**2
            bad = valid[first] & valid[second] & (folding | stretched)
            limit[first] |= bad
            limit[second] |= bad
        if not limit.any():
            return adjusted
        if step == 19:
            depth[ndi.binary_dilation(limit, iterations=12)] = 0
        elif step < 6:
            depth[limit] *= 0.6
        else:
            depth[ndi.binary_dilation(limit, iterations=4)] *= 0.5
    raise ValueError("Normal displacement could not satisfy the UV edge spacing limit")


def fill_residuals(xyz, normals, valid, old_valid):
    """Measure continuity across the interpolation joins and within the fill."""
    result = {}
    for axis, (first, second) in zip(("horizontal_du_dot_n", "vertical_dv_dot_n"), EDGES):
        added_a = valid[first] & ~old_valid[first]
        added_b = valid[second] & ~old_valid[second]
        adjacent = valid[first] & valid[second]
        values = {}
        for label, mask in (("join", adjacent & (added_a ^ added_b)),
                            ("interpolated_interior", added_a & added_b)):
            normal = unit(normals[first][mask] + normals[second][mask])
            delta = xyz[second][mask] - xyz[first][mask]
            values[label] = stats(abs(np.einsum("ij,ij->i", delta, normal)))
        result[axis] = values
    return result


def ridge_correction(cache, xyz, normals, selected):
    """Refine the contrast fit against oriented native CT ridge candidates."""
    points, directions = xyz[selected], normals[selected]
    measured = np.zeros(len(points), np.float32)
    supported = np.zeros(len(points), bool)
    for start in range(0, len(points), 131072):
        region = slice(start, start + 131072)
        p, n = points[region], directions[region]
        found, normal, strength = cache.query(p, n, 2.5)
        delta = found - p
        shift = np.einsum("ij,ij->i", delta, n)
        tangent = delta - shift[:, None] * n
        supported[region] = ((strength > 0) & (abs(np.einsum("ij,ij->i", n, normal)) >= 0.9)
                             & (np.linalg.norm(tangent, axis=1) <= 0.75) & (abs(shift) <= 2.5))
        measured[region] = shift
    hit = np.zeros_like(selected)
    hit[selected] = supported
    correction = np.zeros(selected.shape, np.float32)
    correction[selected] = measured
    weight = ndi.gaussian_filter(hit.astype(np.float32), 2.5)
    # Fade where the CT detector finds few aligned ridge candidates.
    return masked_blur(correction, hit, 2.5) * np.minimum(1, 4 * weight)


def repair(source, out, name):
    baseline = source / name / ASSEMBLIES
    folder = out / name / ASSEMBLIES
    run = out / name
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / name / "run_config.json", run / "run_config.json")
    cfg = configuration(run)
    if not cfg["offline"]:
        raise ValueError("Repair requires the local native CT cache")
    xyz, normals, old_valid = arrays(baseline)
    owner = np.load(baseline / "source_owner.npy")
    valid = old_valid
    filled = name == "L02.01"
    if filled:
        xyz, normals, valid = fill_chart(xyz, normals, old_valid)
        bound_interpolated_edges(xyz, valid)
        owner[valid & ~old_valid] = owner.max() + 1
    # Baseline weld normals around seams can vary sharply at adjacent pixels.
    # Estimate the search direction from the continuous native UV tangents.
    normals = surface_normals(xyz, valid, normals)
    normals = unit(np.stack([masked_blur(normals[..., i], valid, 2) for i in range(3)], axis=-1))
    old_coverage = np.load(baseline / "inference_valid.npy")
    before = tifffile.imread(baseline / "surface_volume/32.tif")
    with closing(open_native_ct(cfg)) as reader:
        print(name, "searching CT fiber planes for", int(valid.sum()), "vertices", flush=True)
        relaxer = Relaxer(reader, cfg["fit_iterations"])
        ridge_center = None
        if not filled:
            with relaxer.ct_cache(cfg) as cache:
                ridge_center = ridge_correction(cache, xyz, normals, valid)
        depth = select_depth(reader, xyz, normals, valid, 0.25 if filled else 0.025,
                             ridge_center=ridge_center)
        if filled:
            distance = ndi.distance_transform_edt(old_valid)
            blend = np.clip(1 - distance / 24, 0, 1)
            blend = blend**2 * (3 - 2 * blend)
            depth *= blend
            xyz[..., 2][valid] = np.clip(xyz[..., 2][valid], *cfg["mesh_z_bounds"])
            preview = apply_depth(xyz, normals, valid, depth, cfg["mesh_z_bounds"])
            with relaxer.ct_cache(cfg) as cache:
                correction = blend * ridge_correction(cache, preview, normals, valid & (blend > 0))
            depth += np.clip(correction, -0.75, 0.75)
        adjusted = apply_depth(xyz, normals, valid, depth, cfg["mesh_z_bounds"])
        new_normals = surface_normals(adjusted, valid, normals)
        new_normals[~valid] = 0
        chart = Chart(adjusted, valid, name)
        for key, data in (("xyz", adjusted), ("normals", new_normals), ("valid", valid),
                          ("source_owner", owner)):
            np.save(folder / f"{key}.npy", data)
        drift, max_edge = residuals(folder)
        residual_report = summarize(drift)
        if (max_edge > MAX_EDGE or ndi.label(shared_quads(valid))[1] != 1
                or any(s.get("p95", np.inf) > MAX_DRIFT
                       for axis in residual_report.values() for s in axis.values())):
            raise ValueError(f"{name} failed connectivity or normal drift: {residual_report}")
        joins = fill_residuals(adjusted, new_normals, valid, old_valid) if filled else {}
        if any(s.get("p95", np.inf) > MAX_DRIFT for axis in joins.values() for s in axis.values()):
            raise ValueError(f"{name} failed interpolation join or interior drift: {joins}")
        print(name, "sampling the 65-plane render stack, maximum edge", max_edge, flush=True)
        coverage = sample_assembly(folder, reader, adjusted, new_normals, valid, 1.0)
        np.save(folder / "inference_valid.npy", coverage)
        support = np.zeros_like(valid)
        with relaxer.ct_cache(cfg) as cache:
            ridge = direct_ridge_support(chart, new_normals, cache, support_mask=support)
        np.save(folder / "direct_ridge_support.npy", support)
        atomic_json(folder / "sampling_report.json", dict(
            native_pitch_voxels=1, depth_planes=65, covered_pixels=coverage.sum(),
            downloaded_chunks=reader.downloaded))
    after = tifffile.imread(folder / "surface_volume/32.tif")
    common = old_coverage & coverage
    spans = physical_spans(chart, PITCH_MM)
    details = load_json(baseline / "stitch_report.json")
    details.update(uv_fill_fraction=valid.mean(), chart_width_mm=spans[0], chart_height_mm=spans[1],
                   final_ct_ridge_support=ridge)
    atomic_json(folder / "stitch_report.json", details)
    atomic_json(run / "05_report.json", dict(assemblies=[details]))
    report = dict(fiber_gradient_rms_raw_ct_before=sharpness(before, old_coverage),
                  fiber_gradient_rms_raw_ct_after=sharpness(after, coverage),
                  common_coverage_pixels=common.sum(),
                  fiber_gradient_rms_common_before=sharpness(before, common),
                  fiber_gradient_rms_common_after=sharpness(after, common),
                  baseline_uv_holes=ndi.label(ndi.binary_fill_holes(old_valid) & ~old_valid)[1],
                  final_uv_holes=ndi.label(ndi.binary_fill_holes(valid) & ~valid)[1],
                  added_pixels=(valid & ~old_valid).sum(),
                  added_pixels_with_ridge=(coverage & support & ~old_valid).sum(),
                  uncovered_pixels=(valid & ~coverage).sum(),
                  search_radius_voxels=SEARCH, search_step_voxels=STEP,
                  max_abs_normal_shift_voxels=abs(depth[valid]).max(),
                  max_adjacent_uv_spacing_voxels=max_edge, seam_residuals=residual_report)
    if filled:
        report.update(interpolated_edge_residuals=joins,
                      retained_baseline_pixels=(valid & old_valid).sum())
        if report["final_uv_holes"] or report["uncovered_pixels"]:
            raise ValueError(f"{name} has gaps in its repaired CT surface: {report}")
    elif report["fiber_gradient_rms_common_after"] <= report["fiber_gradient_rms_common_before"]:
        raise ValueError(f"{name} CT fiber sharpness did not increase: {report}")
    print(name, report, flush=True)
    atomic_json(folder / "repair_report.json", report)


def main():
    ensure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", required=True, choices=NAMES)
    parser.add_argument("--source", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=REPAIRED)
    args = parser.parse_args()
    repair(args.source.resolve(), args.output.resolve(), args.chart)


if __name__ == "__main__":
    main()
