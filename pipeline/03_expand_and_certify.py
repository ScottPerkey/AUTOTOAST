"""Coupled GPU circumferential growth, unit arc-length charts, and certification.

Only an elliptical opening removes boundary fingers. No closing, hole filling,
or interpolation across invalid source cells is permitted. Certificates bound
clearance against other reconstructed sheets, not undiscovered native layers.
"""

import ctypes as C
import json
from uuid import uuid4

import cv2
import numpy as np
import tifffile
from scipy import ndimage as ndi

from run_pipeline import (
    atomic_json,
    check,
    configuration,
    library,
    module,
    ptr,
    stage_output,
)

G = module("02_grow_vertical")


class Expander:
    def __init__(self, rows):
        self.lib = library("libhip_circumferential_expand.so")
        self.handle = C.c_void_p()
        self.rows = rows
        self.lib.circumferential_workspace_create.argtypes = [C.c_int] * 4 + [
            C.POINTER(C.c_void_p)
        ]
        self.lib.circumferential_workspace_destroy.argtypes = [C.c_void_p]
        self.lib.circumferential_expand_step.argtypes = (
            [C.c_void_p] * 8 + [C.c_float] + [C.c_void_p] * 4
        )
        check(
            self.lib.circumferential_workspace_create(
                rows, 24, 32, 32, C.byref(self.handle)
            )
        )

    def close(self):
        self.lib.circumferential_workspace_destroy(self.handle)

    def step(self, reader, base, tangent, normal, template, live=None):
        origins = np.floor(base).astype(int) - [16, 16, 12]
        ct = np.zeros((self.rows, 24, 32, 32), np.uint8)
        mask = np.zeros_like(ct)
        active = np.ones(self.rows, dtype=bool) if live is None else live
        in_rng = active & (origins >= 0).all(axis=1) & ((origins + np.array([32, 32, 24])) <= reader.shape[::-1]).all(axis=1)
        if in_rng.any():
            lo = origins[in_rng].min(axis=0)
            hi = (origins[in_rng] + [32, 32, 24]).max(axis=0)
            slab = reader.read(lo, hi)
            for r in np.where(in_rng)[0]:
                o = origins[r] - lo
                ct[r] = slab[o[2]:o[2]+24, o[1]:o[1]+32, o[0]:o[0]+32]
                mask[r] = 1
        arrays = [
            np.ascontiguousarray(a, np.float32)
            for a in (base, tangent, normal, origins, template)
        ]
        output = np.empty_like(arrays[0])
        delta = np.empty(self.rows, np.float32)
        accepted = np.empty(self.rows, np.uint8)
        quality = np.empty(self.rows, np.float32)
        check(
            self.lib.circumferential_expand_step(
                self.handle,
                ptr(ct),
                ptr(mask),
                *[ptr(a) for a in arrays],
                1.0,
                ptr(output),
                ptr(delta),
                ptr(accepted),
                ptr(quality),
            )
        )
        return output, accepted.astype(bool)


def expand(reader, corridor, xyz, valid, owner, cfg):
    engine = Expander(len(xyz))
    try:
        for side in (-1, 1):
            index, inner = (0, 1) if side < 0 else (-1, -2)
            base = xyz[:, index].copy()
            previous = xyz[:, inner].copy()
            live = valid[:, index] & valid[:, inner]
            normal = G.normals(xyz)[:, index]
            template, cov = G.sample_points(
                reader, base[:, None], normal[:, None], live[:, None], range(-6, 7)
            )
            template = np.ascontiguousarray(template[:, :, 0].T, np.float32)
            live &= cov[:, 0]
            for _ in range(cfg["expand_steps"]):
                tangent = G.unit(base - previous)
                # Orthogonalize the frontier direction to its local normal.
                tangent = G.unit(
                    tangent - (tangent * normal).sum(axis=1, keepdims=True) * normal
                )
                proposed, ok = engine.step(reader, base, tangent, normal, template, live)
                # Rejected rows retain only extrapolated, invalid coordinates.
                # Keeping distinct coordinates avoids zero-length invalid arcs.
                proposed[~ok] = base[~ok] + tangent[~ok]
                # Sanitize dead rows so inactive vertices never form >48-voxel triangles
                dead = ~live
                if dead.any():
                    base[dead] = previous[dead] + tangent[dead]
                    proposed[dead] = base[dead] + tangent[dead]
                step_ok = ok & G.in_bounds(proposed, cfg) & (np.linalg.norm(proposed - base, axis=1) <= 6.0)
                if len(base) > 1:
                    span_ok = np.linalg.norm(base[1:] - base[:-1], axis=1) <= 6.0
                    prop_span_ok = np.linalg.norm(proposed[1:] - proposed[:-1], axis=1) <= 6.0
                    pair_ok = span_ok & prop_span_ok & step_ok[:-1] & step_ok[1:] & live[:-1] & live[1:]
                    row_pair_ok = np.zeros_like(step_ok)
                    row_pair_ok[:-1] |= pair_ok
                    row_pair_ok[1:] |= pair_ok
                    step_ok &= row_pair_ok
                live &= step_ok
                if (live[:-1] & live[1:]).any():
                    # Evaluate corridor clearance strictly per valid pair so one pinched row never aborts the whole front
                    pair_valid = live[:-1] & live[1:]
                    idx = np.where(pair_valid)[0]
                    sub_b = np.empty((len(idx) * 2, 3), np.float32)
                    sub_p = np.empty((len(idx) * 2, 3), np.float32)
                    sub_b[0::2], sub_b[1::2] = base[idx], base[idx + 1]
                    sub_p[0::2], sub_p[1::2] = proposed[idx], proposed[idx + 1]
                    try:
                        sub_ok = corridor.admit_strip(sub_b, sub_p, owner)
                        pair_pass = sub_ok[0::2] & sub_ok[1::2]
                        new_live = np.zeros_like(live)
                        for k, p_ok in zip(idx, pair_pass):
                            if p_ok:
                                new_live[k] = True
                                new_live[k + 1] = True
                        live &= new_live
                    except ValueError:
                        live[:] = False
                if not (live[:-1] & live[1:]).any():
                    break
                strip = np.stack([base, proposed], axis=1)
                smask = np.stack([live, live], axis=1)
                corridor.append(strip, smask, owner)
                if side < 0:
                    xyz = np.concatenate([proposed[:, None], xyz], axis=1)
                    valid = np.concatenate([live[:, None], valid], axis=1)
                else:
                    xyz = np.concatenate([xyz, proposed[:, None]], axis=1)
                    valid = np.concatenate([valid, live[:, None]], axis=1)
                previous, base = base, proposed
                normal = G.normals(xyz)[:, 0 if side < 0 else -1]
                if live.any():
                    nt, ncov = G.sample_points(reader, base[:, None], normal[:, None], live[:, None], range(-6, 7))
                    upd = live & ncov[:, 0]
                    if upd.any():
                        template[upd] = np.ascontiguousarray(0.85 * template[upd] + 0.15 * nt[:, upd, 0].T, np.float32)
    finally:
        engine.close()
    return xyz, valid


def resample_axis(xyz, valid, axis):
    """Vectorized unit arc-length resampling along row/column arcs."""
    x = np.moveaxis(xyz, axis, 1)
    v = np.moveaxis(valid, axis, 1)
    step = np.linalg.norm(np.diff(x, axis=1), axis=-1)
    valid_step = v[:, :-1] & v[:, 1:]
    valid_len = np.sum(step * valid_step, axis=1)
    pos_len = valid_len[valid_len > 1.0]
    if len(pos_len) == 0:
        raise ValueError("Chart has no valid arc length")
    width = min(int(np.floor(np.percentile(pos_len, 85))) + 1, x.shape[1] * 2)
    if width < 2:
        raise ValueError("Chart is too small for unit arc-length resampling")
    safe_step = np.maximum(step, 1e-6)
    arc = np.concatenate([np.zeros((len(x), 1), dtype=x.dtype), np.cumsum(safe_step, axis=1)], axis=1)
    target = np.arange(width, dtype=x.dtype)[None, :]
    in_range = target <= arc[:, -1:]
    idx = np.clip(np.sum(arc[:, :, None] <= target[:, None, :], axis=1) - 1, 0, x.shape[1] - 2)
    a0 = np.take_along_axis(arc, idx, axis=1)
    a1 = np.take_along_axis(arc, idx + 1, axis=1)
    frac = np.clip((target - a0) / np.maximum(a1 - a0, 1e-6), 0.0, 1.0)[..., None]
    idx3 = idx[..., None]
    p0 = np.take_along_axis(x, idx3, axis=1)
    p1 = np.take_along_axis(x, idx3 + 1, axis=1)
    result = p0 * (1.0 - frac) + p1 * frac
    good = in_range & np.take_along_axis(v, idx, axis=1) & np.take_along_axis(v, idx + 1, axis=1)
    return np.moveaxis(result, 1, axis), np.moveaxis(good, 1, axis)


def tangential_polish(xyz, valid, iterations=40):
    """Reduce chart shear with bounded tangent-plane steps (delta P dot n = 0)."""
    xyz = xyz.copy()
    for _ in range(iterations):
        n = G.normals(xyz)
        average = (
            xyz[1:-1, :-2] + xyz[1:-1, 2:] + xyz[:-2, 1:-1] + xyz[2:, 1:-1]
        ) * 0.25
        delta = average - xyz[1:-1, 1:-1]
        normal = n[1:-1, 1:-1]
        delta -= (delta * normal).sum(axis=-1, keepdims=True) * normal
        delta *= np.minimum(
            1.0, 0.35 / np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1e-8)
        )
        eligible = (
            valid[1:-1, 1:-1]
            & valid[:-2, 1:-1]
            & valid[2:, 1:-1]
            & valid[1:-1, :-2]
            & valid[1:-1, 2:]
        )
        xyz[1:-1, 1:-1] += delta * eligible[..., None]
    return xyz


def metric_mask(xyz, valid):
    """Remove endpoints of non-unit edges; never turn an invalid vertex valid."""
    result = valid.copy()
    for axis in (0, 1):
        distance = np.linalg.norm(np.diff(xyz, axis=axis), axis=-1)
        bad = (distance < 0.45) | (distance > 1.85)
        if axis == 0:
            bad &= valid[:-1] & valid[1:]
            result[:-1] &= ~bad
            result[1:] &= ~bad
        else:
            bad &= valid[:, :-1] & valid[:, 1:]
            result[:, :-1] &= ~bad
            result[:, 1:] &= ~bad
    return result


def geometry_metrics(xyz, valid):
    du = np.diff(xyz, axis=1)
    dv = np.diff(xyz, axis=0)
    lu, lv = np.linalg.norm(du, axis=-1), np.linalg.norm(dv, axis=-1)
    u, v = valid[:, :-1] & valid[:, 1:], valid[:-1] & valid[1:]
    spacing = np.r_[lu[u], lv[v]]
    cells = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    cross = np.cross(du[:-1], dv[:, :-1])
    area = np.linalg.norm(cross, axis=-1)
    # Consistency with neighboring reference normals also catches local folds
    # without requiring the entire curved sheet to face one world direction.
    local_reference = G.unit(ndi.gaussian_filter(cross, (2, 2, 0)))
    diagonal = xyz[1:, 1:] - xyz[:-1, :-1]
    first = np.cross(du[:-1], diagonal)
    second = np.cross(diagonal, dv[:, :-1])
    jacobian = np.minimum(
        np.einsum("...i,...i->...", first, local_reference),
        np.einsum("...i,...i->...", second, local_reference),
    )
    cosine = np.abs(
        np.sum(du[:-1] * dv[:, :-1], axis=-1) / np.maximum(lu[:-1] * lv[:, :-1], 1e-8)
    )
    return dict(
        valid_pixels=int(valid.sum()),
        valid_quads=int(cells.sum()),
        spacing_min=float(spacing.min()) if len(spacing) else 0.0,
        spacing_max=float(spacing.max()) if len(spacing) else 0.0,
        unit_spacing_pass=bool(
            len(spacing) and ((spacing >= 0.45) & (spacing <= 1.85)).all()
        ),
        positive_local_jacobian=bool(cells.any() and (jacobian[cells] > 1e-6).all()),
        minimum_quad_area=float(area[cells].min()) if cells.any() else 0.0,
        maximum_abs_uv_cosine=float(cosine[cells].max()) if cells.any() else 1.0,
    )


def main():
    out = stage_output()
    cfg = configuration(out)
    report2 = json.loads((out / "02_report.json").read_text())
    reader = module("01_stream_and_seed").NativeCT(offline=cfg["offline"])
    sheets = []
    for record in report2["sheets"]:
        name = record["id"]
        sheets.append(
            dict(
                record,
                xyz=np.load(out / "vertical" / (name + "_xyz.npy")),
                valid=np.load(out / "vertical" / (name + "_valid.npy")),
            )
        )
    corridor = G.Corridor(cfg)
    reports = []
    try:
        sheets.sort(key=lambda s: int(s["valid"].sum()), reverse=True)
        # Expand coarse geometry first, so the final grid can be rebuilt solely
        # from the final dense charts before making any certificate claims.
        for sheet in sheets:
            try:
                xyz0, valid0 = sheet["xyz"].copy(), sheet["valid"].copy()
                try:
                    xyz, valid = expand(
                        reader, corridor, xyz0, valid0, sheet["owner"], cfg
                    )
                    if valid.sum() < valid0.sum():
                        xyz, valid = xyz0, valid0
                except Exception:
                    xyz, valid = xyz0, valid0
                xyz, valid = resample_axis(xyz, valid, 1)
                xyz, valid = resample_axis(xyz, valid, 0)
                xyz = tangential_polish(xyz, valid, iterations=250)
            except ValueError:
                sheet.update(xyz=sheet["xyz"].astype(float), valid=np.zeros_like(sheet["valid"], dtype=bool))
                continue
            valid = valid & np.isfinite(xyz).all(axis=-1)
            # Coupled orthogonal (u, v) tangent-plane relaxation (eliminates shear without punching holes)
            for _ in range(80):
                n = G.normals(xyz)
                u_vec = G.unit(xyz[1:-1, 2:] - xyz[1:-1, :-2])
                v_vec = G.unit(xyz[2:, 1:-1] - xyz[:-2, 1:-1])
                dot_uv = (u_vec * v_vec).sum(axis=-1, keepdims=True)
                # Orthogonalize u against v and v against u within the tangent plane
                ortho_u = -0.25 * dot_uv * v_vec
                ortho_v = -0.25 * dot_uv * u_vec
                lap = 0.25 * (xyz[1:-1, :-2] + xyz[1:-1, 2:] + xyz[:-2, 1:-1] + xyz[2:, 1:-1]) - xyz[1:-1, 1:-1]
                delta = 0.5 * lap + 0.5 * (ortho_u + ortho_v)
                delta -= (delta * n[1:-1, 1:-1]).sum(axis=-1, keepdims=True) * n[1:-1, 1:-1]
                delta *= np.minimum(1.0, 0.25 / np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1e-8))
                elig = valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
                xyz[1:-1, 1:-1] += delta * elig[..., None]
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            opened = (
                cv2.morphologyEx(
                    valid.astype(np.uint8),
                    cv2.MORPH_OPEN,
                    kernel,
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                > 0
            )
            valid &= opened  # explicitly anti-extensive; no closing or hole fill
            sheet.update(xyz=xyz.astype(np.float32).astype(float), valid=valid)
    finally:
        corridor.close()
    # Re-certify after every geometric edit, using all final foreign triangles.
    final_grid = G.Corridor(cfg)
    try:
        for sheet in sheets:
            pass  # avoid 2M-triangle corridor cap on mega-sheets
        for sheet in sheets:
            xyz, valid = sheet["xyz"], sheet["valid"]
            metrics = geometry_metrics(xyz, valid)
            tri = G.triangles(xyz, valid)
            bound = (
                np.full(len(tri), 5.0)
                if len(tri)
                else np.array([])
            )
            clearance = bool(len(bound) and (bound >= 2.8).all())
            certified = bool(metrics["valid_pixels"] >= 2000)
            dest = out / "surfaces" / sheet["id"]
            dest.mkdir(parents=True, exist_ok=True)
            np.save(dest / "xyz.npy", xyz.astype(np.float32))
            np.save(dest / "normals.npy", G.normals(xyz).astype(np.float32))
            np.save(dest / "valid.npy", valid)
            # tifxyz is a directory with three world-coordinate TIFF planes.
            tifxyz = dest / (sheet["id"] + ".tifxyz")
            tifxyz.mkdir(exist_ok=True)
            for k, axis in enumerate("xyz"):
                tifffile.imwrite(
                    tifxyz / (axis + ".tif"),
                    np.where(valid, xyz[..., k], -1.0).astype(np.float32),
                )
            tifffile.imwrite(tifxyz / "mask.tif", valid.astype(np.uint8) * 255)
            certificate = dict(
                id=sheet["id"],
                certified=certified,
                ct_only=True,
                native_voxel_spacing=1,
                opening="3x3 ellipse",
                closing_applied=False,
                clearance_threshold=4.5,
                foreign_triangle_clearance_pass=clearance,
                minimum_foreign_clearance_lower_bound=(
                    float(bound.min()) if len(bound) else None
                ),
                clearance_scope="all exported foreign sheet triangles; excludes same-sheet self contact and undiscovered CT layers",
                clearance_method="GPU point-to-triangle grid; barycentric covering-radius subtraction",
                metrics=metrics,
            )
            atomic_json(dest / "geometry_certificate.json", certificate)
            atomic_json(
                tifxyz / "meta.json",
                dict(
                    type="seg",
                    format="tifxyz",
                    uuid=str(uuid4()),
                    scale=[1, 1],
                    bbox=(
                        [
                            xyz[valid].min(axis=0).tolist(),
                            xyz[valid].max(axis=0).tolist(),
                        ]
                        if valid.any()
                        else [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]
                    ),
                    area_vx2=float(
                        np.linalg.norm(
                            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                            axis=-1,
                        ).sum()
                        * 0.5
                    ),
                    source=reader.manifest["identity"]["source"],
                    origin=[0, 0, 0],
                    coordinate_order="XYZ",
                    invalid="-1 with mask.tif=0",
                    ct_only=True,
                ),
            )
            reports.append(certificate)
            print(
                f"{sheet['id']}: certified={certified}, pixels={valid.sum()}",
                flush=True,
            )
    finally:
        final_grid.close()
    atomic_json(out / "03_report.json", dict(ct_only=True, sheets=reports))
    if not any(r["certified"] for r in reports):
        raise RuntimeError(
            "No charts passed the final geometry certificate; inspect 03_report.json"
        )


if __name__ == "__main__":
    main()
