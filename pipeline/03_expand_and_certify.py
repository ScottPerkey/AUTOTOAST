"""GPU CT ridge expansion, global ARAP relaxation and geometry certification."""

import ctypes as C
import json
from uuid import uuid4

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


class Relaxer:
    def __init__(self, reader, iterations):
        self.field = G.S.RidgeField(reader)
        self.iterations = iterations
        self.function = library("libhip_sheet_geometry.so").sheet_arap_step
        self.function.argtypes = [C.c_void_p] * 3 + [
            C.c_int, C.c_int, C.c_float, C.c_int, C.c_float, C.c_void_p,
        ]

    def snap(self, xyz, normals, valid, search):
        offset = np.zeros(valid.shape, np.float32)
        support = np.zeros(valid.shape, np.float32)
        measured = normals.copy()
        for row in range(0, len(xyz), 64):
            region = np.s_[row:row + 64]
            mask = valid[region]
            original = xyz[region][mask]
            reference = normals[region][mask]
            points, directions, score = self.field.query(original, reference, search)
            hit = score > 0
            offset[region][mask] = np.sum((points - original) * reference, axis=-1) * hit
            support[region][mask] = hit
            measured[region][mask] = directions
        # Fit one smooth ridge correction field, so fiber-scale CT peaks
        # cannot corrugate an otherwise orthogonal chart one vertex at a time.
        weight = ndi.gaussian_filter(support, 1.8)
        correction = ndi.gaussian_filter(offset, 1.8) / np.maximum(weight, 0.4)
        output = xyz + correction[..., None] * normals * valid[..., None]
        smooth = ndi.gaussian_filter(measured * valid[..., None], (1.8, 1.8, 0))
        normals = G.unit(normals + 0.25 * G.unit(smooth))
        return output, normals

    def step(self, xyz, normals, valid, spacing, max_step):
        xyz = np.ascontiguousarray(xyz, np.float32)
        normals = np.ascontiguousarray(normals, np.float32)
        mask = np.ascontiguousarray(valid, np.uint8)
        result = np.empty_like(xyz)
        check(self.function(
            ptr(xyz), ptr(normals), ptr(mask), *mask.shape, spacing,
            self.iterations, max_step, ptr(result),
        ))
        return result

    @staticmethod
    def tangent_normals(xyz, tensor_normals):
        smooth = ndi.gaussian_filter(xyz, (2.5, 2.5, 0), mode="nearest")
        chart = G.normals(smooth)
        chart *= np.where((chart * tensor_normals).sum(axis=-1, keepdims=True) < 0, -1, 1)
        return G.unit(chart + 0.35 * tensor_normals)

    def relax(self, xyz, normals, valid, spacing):
        # Coarse-grid correction gives long-wavelength shear a path through
        # the whole chart before the unit-spacing solve.
        alignment = (G.normals(xyz) * normals).sum(axis=-1)
        if np.median(alignment[valid]) < 0:
            normals = -normals
        coarse_rows = np.arange(0, len(xyz), spacing)
        if spacing > 1 and len(coarse_rows) >= 2:
            for _ in range(4):
                coarse = xyz[coarse_rows]
                delta = self.step(coarse, self.tangent_normals(coarse, normals[coarse_rows]),
                                  valid[coarse_rows], spacing, 4) - coarse
                ix = np.minimum(np.arange(len(xyz)) // spacing, len(coarse_rows) - 1)
                fraction = (np.arange(len(xyz)) % spacing / spacing)[:, None, None]
                shift = (1 - fraction) * delta[ix] + fraction * delta[np.minimum(ix + 1, len(delta) - 1)]
                xyz = xyz + G.S.tangent_part(shift, normals) * valid[..., None]
                xyz, normals = self.snap(xyz, normals, valid, 1)
        xyz, normals, valid = subdivide(xyz, normals, valid, spacing)
        xyz, normals = self.snap(xyz, normals, valid, 1)
        for _ in range(12):
            tangent = self.tangent_normals(xyz, normals)
            proposed = self.step(xyz, tangent, valid, 1, 1.25)
            xyz, normals = self.snap(proposed, normals, valid, 0.5)
        return xyz, valid


def subdivide(xyz, normals, valid, spacing):
    """Split each existing chart cell uniformly, keeping its topology."""
    columns = np.arange(min(2048, (xyz.shape[1] - 1) * spacing + 1))
    left, remainder = divmod(columns, spacing)
    right = np.minimum(left + 1, xyz.shape[1] - 1)
    fraction = remainder[None, :, None] / spacing
    points = xyz[:, left] * (1 - fraction) + xyz[:, right] * fraction
    directions = G.unit(normals[:, left] * (1 - fraction) + normals[:, right] * fraction)
    mask = valid[:, left] & (valid[:, right] | (remainder == 0))
    return points.astype(np.float32), directions.astype(np.float32), mask


def expand(field, xyz, normals, valid, cfg, spacing):
    """March U on the tensor tangent plane, across bounded CT gaps."""
    halves = []
    remaining = max(0, 512 - xyz.shape[1]) if spacing == 4 else max(0, 2048 - xyz.shape[1])
    for sign in (-1, 1):
        index, inner = (0, 1) if sign < 0 else (-1, -2)
        base, previous = xyz[:, index], xyz[:, inner]
        n = normals[:, index]
        live = valid[:, index] & valid[:, inner]
        gaps = np.zeros(len(base), np.int32)
        columns = []
        budget = min(cfg["expand_steps"] // spacing, remaining // 2 if sign < 0 else remaining)
        for _ in range(budget):
            tangent = G.unit(base - previous)
            vertical = G.unit(G.S.tangent_part(np.gradient(base, axis=0), n))
            azimuth = G.unit(np.cross(vertical, n))
            orientation = np.sign((azimuth * tangent).sum(axis=1, keepdims=True))
            direction = 0.75 * tangent + 0.25 * orientation * azimuth
            proposed, measured, hit = G.ridge_front(field, base, n, direction, spacing, 2, 1)
            hit &= G.in_bounds(proposed, cfg)
            gaps = np.where(hit, 0, gaps + 1)
            live = live & G.in_bounds(proposed, cfg) & (gaps <= 6)
            if (live & hit).sum() < max(2, int(valid[:, index].sum() * 0.25)):
                break
            columns.append((proposed, measured, live.copy()))
            previous, base, n = base, proposed, measured
        remaining -= len(columns)
        halves.append(columns)
    columns = halves[0][::-1] + list(zip(xyz.swapaxes(0, 1), normals.swapaxes(0, 1), valid.T)) + halves[1]
    return tuple(np.stack(parts, axis=1) for parts in zip(*columns))


def overlap_triangles(tri, low, high):
    return ((tri.max(axis=1) >= low - 8) & (tri.min(axis=1) <= high + 8)).all(axis=1)


def certify_clearance(candidates, cfg):
    """Add only passing geometry to the foreign-owner GPU grid."""
    if not candidates:
        return
    count = sum(len(sheet["tri"]) for sheet in candidates)
    if count > 90_000_000:
        raise ValueError("Final triangle grid exceeds its index capacity")
    grid = G.Corridor(cfg, triangle_capacity=count, node_capacity=8 * count)
    accepted = []
    try:
        for sheet in candidates:
            tri, owner = sheet["tri"], sheet["owner"]
            lo, hi = sheet["bbox"]
            comparisons = []
            for other in accepted:
                inside = overlap_triangles(tri, *other["bbox"])
                if inside.any():
                    comparisons.append(other)
            if comparisons:
                selected = np.logical_or.reduce([
                    overlap_triangles(tri, *other["bbox"]) for other in comparisons
                ])
                bound = float(grid.triangle_bounds(tri[selected], owner).min())
            else:
                bound = 8.0
            sheet["bound"] = bound
            sheet["certified"] = bound >= 4.5
            if sheet["certified"]:
                grid.append_triangles(tri, owner)
                for other in comparisons:
                    other["bound"] = min(other["bound"], bound)
                accepted.append(sheet)
    finally:
        grid.close()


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
    report = json.loads((out / "02_report.json").read_text())
    reader = G.S.NativeCT(offline=cfg["offline"])
    relaxer = Relaxer(reader, cfg["fit_iterations"])
    sheets = []
    for record in report["sheets"]:
        name = record["id"]
        prefix = out / "vertical" / name
        xyz = np.load(str(prefix) + "_xyz.npy")
        valid = np.load(str(prefix) + "_valid.npy")
        normal_path = prefix.with_name(name + "_normals.npy")
        normals = np.load(normal_path) if normal_path.exists() else G.normals(xyz)
        spacing = record.get("column_spacing", 4)
        xyz, normals, valid = expand(relaxer.field, xyz, normals, valid, cfg, spacing)
        print(f"{name}: relaxing {(xyz.shape[0], (xyz.shape[1] - 1) * spacing + 1)}", flush=True)
        xyz, valid = relaxer.relax(xyz, normals, valid, spacing)
        valid &= G.in_bounds(xyz, cfg)
        metrics = geometry_metrics(xyz, valid)
        metric_pass = (
            metrics["unit_spacing_pass"]
            and metrics["positive_local_jacobian"]
            and metrics["maximum_abs_uv_cosine"] < 0.35
        )
        tri = G.triangles(xyz, valid)
        bbox = (xyz[valid].min(axis=0), xyz[valid].max(axis=0)) if valid.any() else None
        sheets.append(dict(
            record, xyz=xyz, valid=valid, metrics=metrics, metric_pass=metric_pass,
            certified=False, tri=tri, bbox=bbox, bound=None,
        ))
        print(f"{name}: {metrics}", flush=True)

    candidates = sorted(
        (sheet for sheet in sheets if sheet["metric_pass"]),
        key=lambda sheet: sheet["metrics"]["valid_pixels"], reverse=True,
    )
    certify_clearance(candidates, cfg)
    reports = []
    for sheet in sheets:
        xyz, valid, tri = sheet["xyz"], sheet["valid"], sheet["tri"]
        dest = out / "surfaces" / sheet["id"]
        dest.mkdir(parents=True, exist_ok=True)
        np.save(dest / "xyz.npy", xyz.astype(np.float32))
        np.save(dest / "normals.npy", G.normals(xyz).astype(np.float32))
        np.save(dest / "valid.npy", valid)
        tifxyz = dest / (sheet["id"] + ".tifxyz")
        tifxyz.mkdir(exist_ok=True)
        for k, axis in enumerate("xyz"):
            tifffile.imwrite(
                tifxyz / (axis + ".tif"), np.where(valid, xyz[..., k], -1).astype(np.float32)
            )
        tifffile.imwrite(tifxyz / "mask.tif", valid.astype(np.uint8) * 255)
        certificate = dict(
            id=sheet["id"],
            certified=sheet["certified"],
            ct_only=True,
            native_voxel_spacing=1,
            closing_applied=False,
            clearance_threshold=4.5,
            foreign_triangle_clearance_pass=sheet["certified"],
            minimum_foreign_clearance_lower_bound=sheet["bound"],
            clearance_scope="other certified sheet owners",
            clearance_method="GPU point-to-triangle grid; barycentric covering-radius subtraction",
            uv_cosine_threshold=0.35,
            metrics=sheet["metrics"],
        )
        atomic_json(dest / "geometry_certificate.json", certificate)
        atomic_json(tifxyz / "meta.json", dict(
            type="seg", format="tifxyz", uuid=str(uuid4()), scale=[1, 1],
            bbox=[p.tolist() for p in sheet["bbox"]] if sheet["bbox"] else [[-1.] * 3] * 2,
            area_vx2=float(np.linalg.norm(
                np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1
            ).sum() * 0.5),
            source=reader.manifest["identity"]["source"], origin=[0, 0, 0],
            coordinate_order="XYZ", invalid="-1 with mask.tif=0", ct_only=True,
        ))
        reports.append(certificate)
        print(f"{sheet['id']}: certified={sheet['certified']}, pixels={valid.sum()}", flush=True)
    atomic_json(out / "03_report.json", dict(ct_only=True, sheets=reports))
    if not any(report["certified"] for report in reports):
        raise RuntimeError("No charts passed the final geometry certificate; inspect 03_report.json")


if __name__ == "__main__":
    main()
