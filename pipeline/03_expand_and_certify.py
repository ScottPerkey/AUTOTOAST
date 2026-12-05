"""GPU CT ridge expansion, global ARAP relaxation and geometry certification."""

from contextlib import nullcontext
import ctypes as C
import json
from time import perf_counter
from uuid import uuid4

import numpy as np
import tifffile
from scipy import ndimage as ndi

from run_pipeline import (
    NO_PATCH_GEOMETRY,
    atomic_json,
    configuration,
    library,
    module,
    ptr,
    stage_output,
)

G = module("02_grow_vertical")


class SheetMetrics(C.Structure):
    _fields_ = [
        ("vertices", C.c_int), ("edges", C.c_int), ("quads", C.c_int),
        ("bad_spacing", C.c_int), ("bad_jacobian", C.c_int),
        ("min_spacing", C.c_float), ("max_spacing", C.c_float),
        ("min_area", C.c_float), ("max_cosine", C.c_float),
    ]


def chart_metrics(xyz, valid, spacing_bounds=(0.45, 1.85)):
    if min(valid.shape) < 2 or xyz.dtype != np.float32:
        return geometry_metrics(xyz, valid, mask_reference=True, spacing_bounds=spacing_bounds)
    xyz, valid = np.ascontiguousarray(xyz), np.ascontiguousarray(valid)
    audit = library("libhip_sheet_geometry.so").sheet_chart_metrics
    p, i, f = C.c_void_p, C.c_int, C.c_float
    audit.argtypes = [p, p, i, i, f, f, i, C.POINTER(SheetMetrics)]
    result = SheetMetrics()
    G.check(audit(ptr(xyz), ptr(valid), *valid.shape, *spacing_bounds, True, C.byref(result)))
    return dict(
        valid_pixels=result.vertices, valid_quads=result.quads, valid_edges=result.edges,
        spacing_min=result.min_spacing if result.edges else 0.0,
        spacing_max=result.max_spacing if result.edges else 0.0,
        unit_spacing_pass=bool(result.edges and not result.bad_spacing),
        positive_local_jacobian=bool(result.quads and not result.bad_jacobian),
        minimum_quad_area=result.min_area if result.quads else 0.0,
        maximum_abs_uv_cosine=result.max_cosine if result.quads else 1.0,
    )


class Relaxer:
    def __init__(self, reader, iterations):
        self.field = G.S.RidgeField(reader)
        self.iterations = iterations
        self.loader = G.S.TileLoader(self.field, partial=reader.offline)
        self.lib = library("libhip_sheet_geometry.so")
        self.resident = self.lib.sheet_resident_cached
        self.resident.argtypes = [C.c_void_p] * 4 + [C.c_int] * 6 + [
            C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_int),
        ]

    def ct_cache(self, cfg):
        x0, y0, x1, y1 = cfg["xy_bounds"]
        z0, z1 = cfg["z_bounds"]
        return G.S.ResidentCT(self.lib, self.loader, [x0, y0, z0, x1, y1, z1],
                              self.field.reader.shape[::-1])

    def relax_chart(self, xyz, normals, valid, cfg, *, spacing=1, steps=0, welded=False,
                    cache=None):
        """March and relax in one native call, servicing only CT cache faults."""
        xyz = np.ascontiguousarray(xyz, np.float32)
        normals = np.ascontiguousarray(normals, np.float32)
        valid = np.ascontiguousarray(valid, bool)
        h, w = valid.shape
        if welded:
            width = w
        else:
            capacity = max(0, (512 if spacing == 4 else 2048) - w)
            width = min(2048, (w + min(capacity, 2 * (steps // spacing)) - 1) * spacing + 1)
        # Native outputs are packed at the actual width after both fronts stop.
        points = np.empty((h * width, 3), np.float32)
        mask = np.empty(h * width, bool)
        bridged = None if welded else np.empty(h * width, bool)
        actual = C.c_int()
        with (self.ct_cache(cfg) if cache is None else nullcontext(cache)) as ct:
            self.loader.check(self.resident(
                ct.handle, ptr(xyz), ptr(normals), ptr(valid), h, w, spacing, steps,
                self.iterations, welded, ptr(points), ptr(mask),
                None if bridged is None else ptr(bridged), C.byref(actual),
            ))
        shape = h, actual.value
        size = h * actual.value
        result = points[:size].reshape(*shape, 3), mask[:size].reshape(shape)
        if welded:
            return result
        return (*result, bridged[:size].reshape(shape))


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
            comparisons = []
            if accepted:
                lo = np.minimum(np.minimum(tri[:, 0], tri[:, 1]), tri[:, 2])
                hi = np.maximum(np.maximum(tri[:, 0], tri[:, 1]), tri[:, 2])
                selected = np.zeros(len(tri), bool)
                for other in accepted:
                    low, high = other["bbox"]
                    inside = ((hi >= low - 8) & (lo <= high + 8)).all(axis=1)
                    if inside.any():
                        comparisons.append(other)
                        selected |= inside
            if comparisons:
                bound = grid.minimum_triangle_bound(tri[selected], owner)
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


def geometry_metrics(xyz, valid, *, mask_reference=False, quad_rows=None,
                     spacing_bounds=(0.45, 1.85)):
    # In slab audits the halo contributes to orientation references only.
    first, stop = quad_rows or (0, len(valid) - 1)
    core = slice(first, stop)
    vertex_rows = slice(first, stop + (stop == len(valid) - 1))
    du = np.diff(xyz, axis=1)
    dv = np.diff(xyz, axis=0)
    lu, lv = np.linalg.norm(du, axis=-1), np.linalg.norm(dv, axis=-1)
    u, v = valid[:, :-1] & valid[:, 1:], valid[:-1] & valid[1:]
    spacing = np.r_[lu[vertex_rows][u[vertex_rows]], lv[core][v[core]]]
    cells = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    cross = np.cross(du[:-1], dv[:, :-1])
    area = np.linalg.norm(cross, axis=-1)
    # Consistency with neighboring reference normals also catches local folds
    # without requiring the entire curved sheet to face one world direction.
    reference = np.where(cells[..., None], cross, 0) if mask_reference else cross
    local_reference = G.unit(ndi.gaussian_filter(reference, (2, 2, 0)))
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
    cells = cells[core]
    return dict(
        valid_pixels=int(valid[vertex_rows].sum()),
        valid_quads=int(cells.sum()),
        valid_edges=int(spacing.size),
        spacing_min=float(spacing.min()) if len(spacing) else 0.0,
        spacing_max=float(spacing.max()) if len(spacing) else 0.0,
        unit_spacing_pass=bool(
            len(spacing) and ((spacing >= spacing_bounds[0]) & (spacing <= spacing_bounds[1])).all()
        ),
        positive_local_jacobian=bool(cells.any() and (jacobian[core][cells] > 1e-6).all()),
        minimum_quad_area=float(area[core][cells].min()) if cells.any() else 0.0,
        maximum_abs_uv_cosine=float(cosine[core][cells].max()) if cells.any() else 1.0,
    )


def trim_boundary_shear(xyz, valid):
    """Open chart masks and peel pinched boundary quads before final audit."""
    yy, xx = np.ogrid[-7:8, -7:8]
    footprint = (xx * xx + yy * yy) <= 49
    valid = ndi.binary_opening(valid, structure=footprint) & valid
    def largest_component():
        labels, count = ndi.label(valid)
        if count:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            valid[:] = labels == sizes.argmax()

    largest_component()
    if min(valid.shape) < 2 or not valid.any():
        return valid
    xyz = np.ascontiguousarray(xyz, np.float32)
    lib = library("libhip_sheet_geometry.so")
    p = C.c_void_p
    lib.sheet_trim_create.argtypes = [p, C.c_int, C.c_int, C.POINTER(p)]
    lib.sheet_trim_pass.argtypes = [p, p, C.POINTER(C.c_int)]
    lib.sheet_trim_free.argtypes = [p]
    lib.sheet_trim_free.restype = None
    handle = p()
    G.check(lib.sheet_trim_create(ptr(xyz), *valid.shape, C.byref(handle)))
    try:
        for _ in range(24):
            changed = C.c_int()
            G.check(lib.sheet_trim_pass(handle, ptr(valid), C.byref(changed)))
            if not changed.value:
                break
            largest_component()
    finally:
        lib.sheet_trim_free(handle)
    return valid


def fill_interior_holes(xyz, valid, field, cfg, *, max_vertices=12, max_quads=12, excluded=None):
    """Fit small missing interiors with fixed Dirichlet boundary conditions."""
    labels, _ = ndi.label(~valid, structure=np.ones((3, 3), bool))
    sizes = np.bincount(labels.ravel())
    proposals = []
    for label, bounds in enumerate(ndi.find_objects(labels), start=1):
        if bounds is None or sizes[label] > max_vertices:
            continue
        if any(s.start == 0 or s.stop == n for s, n in zip(bounds, valid.shape)):
            continue
        region = tuple(slice(s.start - 1, s.stop + 1) for s in bounds)
        local_valid = valid[region]
        hole = labels[region] == label
        if excluded is not None and (excluded[region] & hole).any():
            continue
        new_quads = hole[:-1, :-1] | hole[:-1, 1:] | hole[1:, :-1] | hole[1:, 1:]
        if new_quads.sum() > max_quads or not (local_valid | hole).all():
            continue

        chart = xyz[region]
        boundary = ndi.binary_dilation(hole) & ~hole
        points = chart[boundary].astype(np.float64)
        origin = points.mean(axis=0)
        _, _, frame = np.linalg.svd(points - origin, full_matrices=False)
        normal = frame[2]
        coordinates = np.argwhere(hole)
        indices = {tuple(point): i for i, point in enumerate(coordinates)}
        system = 4 * np.eye(len(coordinates))
        values = np.zeros((len(coordinates), 3))
        for i, (y, x) in enumerate(coordinates):
            for neighbor in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if neighbor in indices:
                    system[i, indices[neighbor]] -= 1
                else:
                    values[i] += (chart[neighbor] - origin) @ frame.T
        # Solve in the local tangent frame, including a harmonic normal height.
        solution = origin + np.linalg.solve(system, values) @ frame
        proposals.append((region, hole, solution, normal, int(new_quads.sum())))

    filled = dict(holes=0, quads=0)
    if not proposals:
        return filled
    points = np.concatenate([p[2] for p in proposals])
    normals = np.concatenate([np.broadcast_to(p[3], p[2].shape) for p in proposals])
    snapped, measured, score = field.query(points, normals, 0.75)
    start = 0
    for region, hole, solution, normal, quads in proposals:
        end = start + len(solution)
        positions = snapped[start:end]
        supported = (score[start:end] > 0).all() and (
            np.abs(measured[start:end] @ normal) >= 0.9
        ).all()
        start = end
        if not supported or not G.in_bounds(positions, cfg).all():
            continue
        local = xyz[region].copy()
        local[hole] = positions
        audit = geometry_metrics(local, valid[region] | hole)
        if (audit["unit_spacing_pass"] and audit["positive_local_jacobian"]
                and audit["maximum_abs_uv_cosine"] <= 0.34):
            xyz[region][hole] = positions
            valid[region][hole] = True
            filled["holes"] += 1
            filled["quads"] += quads
    return filled


def main():
    start = perf_counter()
    resident_seconds = 0.0
    out = stage_output()
    cfg = configuration(out)
    report = json.loads((out / "02_report.json").read_text())
    reader = G.S.NativeCT(offline=cfg["offline"])
    relaxer = Relaxer(reader, cfg["fit_iterations"])
    sheets = []
    with relaxer.ct_cache(cfg) as cache:
        for record in report["sheets"]:
            name = record["id"]
            prefix = out / "vertical" / name
            xyz = np.load(str(prefix) + "_xyz.npy")
            valid = np.load(str(prefix) + "_valid.npy")
            normal_path = prefix.with_name(name + "_normals.npy")
            normals = np.load(normal_path) if normal_path.exists() else G.normals(xyz)
            spacing = record.get("column_spacing", 4)
            print(f"{name}: marching and relaxing on HIP", flush=True)
            before = perf_counter()
            xyz, valid, bridged = relaxer.relax_chart(
                xyz, normals, valid, cfg, spacing=spacing, steps=cfg["expand_steps"], cache=cache,
            )
            resident_seconds += perf_counter() - before
            valid = trim_boundary_shear(xyz, valid)
            valid &= G.in_bounds(xyz, cfg)
            filled_mask = valid.copy()
            filled = fill_interior_holes(xyz, filled_mask, cache, cfg, excluded=bridged)
            metrics = chart_metrics(xyz, filled_mask)
            if not metrics["positive_local_jacobian"] and filled["holes"]:
                metrics = chart_metrics(xyz, valid)
                filled = dict(holes=0, quads=0)
            else:
                valid = filled_mask
            metrics["bridged_unsupported_pixels"] = int(bridged.sum())
            metrics["interior_fill"] = filled
            metric_pass = (
                metrics["unit_spacing_pass"]
                and metrics["positive_local_jacobian"]
                and metrics["maximum_abs_uv_cosine"] < 0.35
            )
            tri = G.triangles(xyz, valid)
            points = xyz[valid]
            bbox = (points.min(axis=0), points.max(axis=0)) if len(points) else None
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
        np.save(dest / "xyz.npy", xyz.astype(np.float32, copy=False))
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
    atomic_json(out / "03_report.json", dict(
        ct_only=True, sheets=reports, timing=dict(
            backend="hip_resident", stage_seconds=perf_counter() - start,
            march_and_relax_seconds=resident_seconds,
        ),
    ))
    if not any(report["certified"] for report in reports):
        print("No charts passed the final geometry certificate; inspect 03_report.json", flush=True)
        raise SystemExit(NO_PATCH_GEOMETRY)


if __name__ == "__main__":
    main()
