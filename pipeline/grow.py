"""Bidirectional CT ridge growth using a transported 3D tangent frame."""

import json

import numpy as np
from scipy import ndimage as ndi
from scipy.linalg import solve_banded

from pipeline.common import NO_PATCH_GEOMETRY, atomic_json, configuration, stage_output
from pipeline.ct import open_native_ct
from pipeline.geometry import RidgeField, in_bounds, tangent_part, unit
from pipeline.hip import ResidentCT, TileLoader, library
from pipeline.seed import MIN_WIDE_COLUMNS


def limit_normal_turn(previous, measured, minimum_cosine=0.94):
    """Transport normals without accepting abrupt changes onto a neighboring wrap."""
    measured = unit(measured)
    dot = np.sum(previous * measured, axis=-1, keepdims=True)
    measured = np.where(dot < 0, -measured, measured)
    dot = np.clip(np.sum(previous * measured, axis=-1, keepdims=True), -1, 1)
    angle = np.arccos(dot)
    scale = np.minimum(1.0, np.arccos(minimum_cosine) / np.maximum(angle, 1e-7))
    # Clamp the transported frame instead of dropping otherwise supported CT
    # samples; wrap jumps are prevented by limiting their geometric influence.
    return unit((1 - scale) * previous + scale * measured), np.ones(dot.shape[:-1], bool)


def reparameterize_row(points, target_spacing):
    """Smooth a row and restore uniform arc-length samples along its current path."""
    if len(points) < 3:
        return points
    smooth = ndi.gaussian_filter1d(points, 0.7, axis=0, mode="nearest")
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(smooth, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distance) > 1e-4]
    distance, smooth = distance[keep], smooth[keep]
    if len(distance) < 2:
        return points
    # Preserve the full front length. Clipping a nominal spacing ramp would
    # bunch every excess sample at the endpoint on tightly curved fronts.
    target = np.linspace(0.0, distance[-1], len(points))
    return np.stack([np.interp(target, distance, smooth[:, k]) for k in range(3)], axis=-1)


def ridge_front(field, base, normal, direction, length, search, front_spacing, target_z=None,
                reparameterize=True):
    """Advance in the tangent space, then apply a separate normal correction."""
    smooth = ndi.gaussian_filter1d(base, 1.5, axis=0, mode="nearest")
    front = unit(tangent_part(np.gradient(smooth, axis=0), normal))
    tangent = unit(np.cross(front, normal))
    tangent *= np.where((tangent * direction).sum(axis=1, keepdims=True) < 0, -1, 1)
    tangent = unit(0.55 * tangent + 0.45 * unit(tangent_part(direction, normal)))
    if target_z is not None:
        motion = np.sign(direction[:, 2]) * tangent[:, 2]
        advance = np.sign(direction[:, 2]) * (target_z - base[:, 2])
        length = np.clip(advance / np.maximum(motion, 0.45), 0.45, 2.25)
    predicted = base + np.asarray(length)[..., None] * tangent

    # Couple the predictor across the front. Solve for tangential shifts
    # against unit springs with a diagonal penalty on drift from the march.
    edges = np.diff(predicted, axis=0)
    along = unit(front[:-1] + front[1:])
    error = front_spacing - (edges * along).sum(axis=1)
    rhs = np.r_[-error[0], error[:-1] - error[1:], error[-1]]
    band = np.full((3, len(base)), -1.0)
    band[1] = 2.08
    band[1, [0, -1]] = 1.08
    shift = np.clip(solve_banded((1, 1), band, rhs), -0.2, 0.2)
    predicted += shift[:, None] * front
    delta = ndi.gaussian_filter1d(predicted, 0.85, axis=0, mode="nearest") - predicted
    delta[[0, -1]] = 0
    # Smooth across the front without sliding points along the front tangent.
    delta -= np.sum(delta * front, axis=-1, keepdims=True) * front
    predicted += tangent_part(delta, normal)

    if reparameterize:
        predicted = reparameterize_row(predicted, front_spacing)
    snapped, measured, strength = field.query(predicted, normal, search)
    hit = strength > 0
    if target_z is not None:
        hit &= np.abs(tangent[:, 2]) >= 0.30
    weight = ndi.gaussian_filter1d(hit.astype(float), 2, mode="nearest")
    correction = ((snapped - predicted) * measured).sum(axis=-1) * hit
    correction = ndi.gaussian_filter1d(correction, 2, mode="nearest")
    correction /= np.maximum(weight, 0.35)
    updated, turn_ok = limit_normal_turn(normal, measured)
    hit &= turn_ok
    updated = np.where(hit[:, None], updated, normal)
    updated = unit(ndi.gaussian_filter1d(updated, 1.4, axis=0, mode="nearest"))
    return predicted + np.clip(correction, -0.75, 0.75)[:, None] * normal, updated, hit


def stiff_ridge_front(field, base, normal, target_z):
    """Transport a seed cross-section in Z with a regularized normal velocity."""
    across = unit(np.gradient(ndi.gaussian_filter1d(base, 2.5, axis=0, mode="nearest"), axis=0))
    horizontal = unit(np.column_stack((normal[:, :2], np.zeros(len(normal)))))
    advance = target_z - base[:, 2]
    slope = -normal[:, 2] / np.maximum(np.linalg.norm(normal[:, :2], axis=1), 0.60)
    velocity = ndi.gaussian_filter1d((advance * slope)[:, None] * horizontal, 2.5,
                                    axis=0, mode="nearest")
    predicted = base + velocity
    predicted[:, 2] = target_z
    # Limit spring motion per row so redistribution along the front cannot
    # introduce shear against the preceding row.
    edges = np.linalg.norm(np.diff(predicted, axis=0), axis=1)
    error = edges - 4.0
    shift = np.clip(np.r_[error[0], error[1:] - error[:-1], -error[-1]] * 0.05, -0.06, 0.06)
    predicted[:, :2] += shift[:, None] * across[:, :2]
    curvature = ndi.gaussian_filter1d(predicted, 0.85, axis=0, mode="nearest") - predicted
    curvature[[0, -1]] = 0
    predicted += 0.12 * (curvature * horizontal).sum(axis=1, keepdims=True) * horizontal

    snapped, measured, strength = field.query(predicted, normal, 2.0)
    hit = (strength > 0) & (np.abs(measured[:, 2]) <= 0.85)
    weight = ndi.gaussian_filter1d(hit.astype(np.float32), 2.5, mode="nearest")
    correction = ((snapped - predicted) * horizontal).sum(axis=1) * hit
    correction = ndi.gaussian_filter1d(correction, 2.5, mode="nearest") / np.maximum(weight, 0.35)
    proposed = predicted + np.clip(0.4 * correction, -0.4, 0.4)[:, None] * horizontal
    measured, _ = limit_normal_turn(normal, measured)
    updated = normal + 0.25 * np.where(hit[:, None], measured - normal, 0)
    return proposed, unit(ndi.gaussian_filter1d(updated, 2.5, axis=0, mode="nearest")), hit


def grow(reader, seeds, cfg, folder):
    for seed in seeds:
        reader.check_xyz_z(seed["xyz"])
    volume = reader.shape[::-1]
    lib = library("libhip_sheet_geometry.so")
    loader = TileLoader(RidgeField(reader))
    with ResidentCT(lib, loader, [0, 0, 0, *volume], volume) as field:
        return grow_ribbons(field, seeds, cfg, folder, reader=reader)


def grow_ribbons(field, seeds, cfg, folder, *, reader=None):
    sheets = []
    for owner, seed in enumerate(seeds):
        field.trim()
        base = np.asarray(seed["xyz"], np.float32)
        normal = unit(np.asarray(seed["normals"], np.float32))
        wide = cfg.get("scan") == "PHerc0813" and len(base) >= MIN_WIDE_COLUMNS
        max_gap = 24 if wide else 18
        stop_horizon = 32 if wide else 24
        base_valid = in_bounds(base, cfg)
        halves = []
        start = seed.get("seed_z", int(round(float(np.median(base[:, 2])))))
        for sign, stop in ((-1, cfg["z_bounds"][0] - 1), (1, cfg["z_bounds"][1])):
            previous, n = base.copy(), normal.copy()
            up = unit(tangent_part(np.broadcast_to([0, 0, sign], n.shape), n))
            gaps = np.zeros(len(base), np.int32)
            front = []
            last_supported = 0
            for z in range(start + sign, stop, sign):
                target_z = (z - start) + base[:, 2]
                if wide:
                    proposed, new_n, hit = stiff_ridge_front(field, previous, n, target_z)
                else:
                    vertical = unit(tangent_part(np.broadcast_to([0, 0, sign], n.shape), n))
                    up = unit(tangent_part(0.8 * up + 0.2 * vertical, n))
                    proposed, new_n, hit = ridge_front(
                        field, previous, n, up, 1, 2.0, 4, target_z=target_z,
                    )
                    new_n, turn_ok = limit_normal_turn(n, new_n)
                    hit &= turn_ok
                if reader is not None:
                    reader.check_xyz_z(proposed)
                inside = in_bounds(proposed, cfg)
                hit &= inside
                gaps = np.where(hit, 0, gaps + 1)
                supported = hit.sum() >= max(4, len(base) // 4)
                if supported:
                    last_supported = len(front) + 1
                # Keep unsupported predictions out of the valid geometry mask
                # and stop before blind extrapolation can bridge across wraps.
                valid = inside & (gaps <= max_gap)
                front.append((proposed, new_n, valid))
                if len(front) - last_supported >= stop_horizon:
                    break
                previous, n = proposed, new_n
            halves.append(front[:last_supported])
        rows = halves[0][::-1] + [(base, normal, base_valid)] + halves[1]
        if len(rows) < 2:
            continue
        xyz, norms, valid = (np.stack(parts) for parts in zip(*rows))
        for suffix, array in (("xyz", xyz), ("normals", norms), ("valid", valid)):
            np.save(folder / f"{seed['id']}_{suffix}.npy", array)
        sheets.append(dict(
            id=seed["id"], owner=owner, rows=len(rows), columns=len(base),
            valid_vertices=int(valid.sum()), column_spacing=4,
        ))
        print(f"Grew {seed['id']}: {xyz.shape[:2]}", flush=True)
    return sheets


def main():
    out = stage_output(__doc__)
    cfg = configuration(out)
    seeds = json.loads((out / "seeds.json").read_text())
    reader = open_native_ct(cfg)
    folder = out / "vertical"
    folder.mkdir(exist_ok=True)
    sheets = grow(reader, seeds, cfg, folder)
    atomic_json(out / "02_report.json", dict(
        ct_only=True, sheets=sheets, tensor_normals=True,
        tangent_predictor=True, bidirectional=True,
        roi_bytes_read=reader.roi_bytes_read,
    ))
    if not sheets:
        print("No sheets survived tangent-plane vertical growth", flush=True)
        raise SystemExit(NO_PATCH_GEOMETRY)
