"""GPU CT ridge expansion, global ARAP relaxation and geometry certification."""

import ctypes as C
import json
from itertools import product
from time import perf_counter
from uuid import uuid4

import numpy as np
import tifffile
from scipy import ndimage as ndi

from run_pipeline import (
    NO_PATCH_GEOMETRY,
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
    tile_loader = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_int), C.c_int, C.c_void_p, C.c_void_p)

    def __init__(self, reader, iterations):
        self.field = G.S.RidgeField(reader)
        self.iterations = iterations
        self.resident = library("libhip_sheet_geometry.so").sheet_resident
        self.resident.argtypes = [C.c_void_p] * 3 + [C.c_int] * 6 + [
            C.c_void_p, C.c_void_p, self.tile_loader, C.c_void_p, C.c_void_p,
            C.c_void_p, C.POINTER(C.c_int),
        ]

    def cached_tiles(self, keys):
        field = self.field
        try:
            return field.tile_batch(keys), np.full(len(keys), 255, np.uint8)
        except FileNotFoundError:
            if not field.reader.offline:
                raise
        # Read the available pieces of tiles that straddle the cache edge.
        # The device checks the availability bits before sampling any voxel.
        reader = field.reader
        shape = tuple((field.core + 2 * field.halo)[::-1])
        tiles = np.zeros((len(keys), *shape), np.uint8)
        availability = np.zeros(len(keys), np.uint8)
        bounds, regions = [], []
        for i, key in enumerate(keys):
            if tuple(key) in field.tiles:
                tiles[i] = field.tiles[tuple(key)]
                availability[i] = 255
                continue
            origin = key * field.core - field.halo
            low = np.maximum(origin, 0)
            high = np.minimum(origin + shape[::-1], reader.shape[::-1])
            first, last = low // 128, (high - 1) // 128
            for index in product(*(range(a, b + 1) for a, b in zip(first, last))):
                name = ",".join(map(str, index[::-1]))
                record = reader.manifest.get("records", {}).get(name)
                if not record or not (reader.cache / record["path"]).is_file():
                    continue
                xyz = np.asarray(index)
                left = np.maximum(low, xyz * 128)
                right = np.minimum(high, (xyz + 1) * 128)
                region = tuple(slice(a, b) for a, b in zip((left - origin)[::-1],
                                                          (right - origin)[::-1]))
                bounds.append((left, right))
                regions.append((i, region))
                availability[i] |= 1 << int((xyz - first) @ [1, 2, 4])
        for (i, region), values in zip(regions, reader.read_many(bounds)):
            tiles[i][region] = values
        return tiles, availability

    def relax_chart(self, xyz, normals, valid, cfg, *, spacing=1, steps=0, welded=False):
        """March and relax in one native call, servicing only CT cache faults."""
        xyz = np.ascontiguousarray(xyz, np.float32)
        normals = np.ascontiguousarray(normals, np.float32)
        valid = np.ascontiguousarray(valid, np.uint8)
        x0, y0, x1, y1 = cfg["xy_bounds"]
        z0, z1 = cfg["z_bounds"]
        bounds = np.array([x0, y0, z0, x1, y1, z1], np.int32)
        volume = np.array(self.field.reader.shape[::-1], np.int32)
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
        tile_error = None

        @self.tile_loader
        def load_tiles(keys, count, destination, availability):
            nonlocal tile_error
            try:
                keys = np.ctypeslib.as_array(keys, shape=(count * 3,)).reshape(count, 3)
                tiles, available = self.cached_tiles(keys)
                C.memmove(destination, tiles.ctypes.data, tiles.nbytes)
                C.memmove(availability, available.ctypes.data, available.nbytes)
                return 0
            except BaseException as error:
                tile_error = error
                return 1

        status = self.resident(
            ptr(xyz), ptr(normals), ptr(valid), h, w, spacing, steps, self.iterations,
            welded, ptr(bounds), ptr(volume), load_tiles, ptr(points), ptr(mask),
            None if bridged is None else ptr(bridged), C.byref(actual),
        )
        if tile_error is not None:
            raise tile_error
        check(status)
        shape = h, actual.value
        size = h * actual.value
        result = points[:size].reshape(*shape, 3), mask[:size].reshape(shape)
        if welded:
            return result
        return (*result, bridged[:size].reshape(shape))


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
    labels, count = ndi.label(valid)
    if count:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        valid = labels == sizes.argmax()
    for _ in range(24):
        du, dv = np.diff(xyz, axis=1), np.diff(xyz, axis=0)
        lu, lv = np.linalg.norm(du, axis=-1), np.linalg.norm(dv, axis=-1)
        cosine = np.abs(np.sum(du[:-1] * dv[:, :-1], axis=-1) /
                        np.maximum(lu[:-1] * lv[:, :-1], 1e-8))
        cells = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
        cross = np.cross(du[:-1], dv[:, :-1])
        local_reference = G.unit(ndi.gaussian_filter(
            np.where(cells[..., None], cross, 0), (2, 2, 0),
        ))
        diagonal = xyz[1:, 1:] - xyz[:-1, :-1]
        jacobian = np.minimum(
            np.sum(np.cross(du[:-1], diagonal) * local_reference, axis=-1),
            np.sum(np.cross(diagonal, dv[:, :-1]) * local_reference, axis=-1),
        )
        bad_cells = cells & ((cosine > 0.34) | (jacobian <= 1e-6))
        bad_u = (valid[:, :-1] & valid[:, 1:]) & ((lu < 0.45) | (lu > 1.85))
        bad_v = (valid[:-1] & valid[1:]) & ((lv < 0.45) | (lv > 1.85))
        if not bad_cells.any() and not bad_u.any() and not bad_v.any():
            break
        remove = np.zeros_like(valid)
        for dy, dx in ((0, 0), (1, 0), (0, 1), (1, 1)):
            remove[dy:dy + bad_cells.shape[0], dx:dx + bad_cells.shape[1]] |= bad_cells
        remove[:, :-1] |= bad_u
        remove[:, 1:] |= bad_u
        remove[:-1] |= bad_v
        remove[1:] |= bad_v
        valid &= ~remove
        labels, count = ndi.label(valid)
        if count:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            valid = labels == sizes.argmax()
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
            xyz, normals, valid, cfg, spacing=spacing, steps=cfg["expand_steps"],
        )
        resident_seconds += perf_counter() - before
        valid = trim_boundary_shear(xyz, valid)
        valid &= G.in_bounds(xyz, cfg)
        filled_mask = valid.copy()
        filled = fill_interior_holes(xyz, filled_mask, relaxer.field, cfg, excluded=bridged)
        metrics = geometry_metrics(xyz, filled_mask, mask_reference=True)
        if not metrics["positive_local_jacobian"] and filled["holes"]:
            metrics = geometry_metrics(xyz, valid, mask_reference=True)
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
