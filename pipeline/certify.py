"""GPU CT ridge expansion, global ARAP relaxation and geometry certification."""

from contextlib import nullcontext
import ctypes as C
import json
from time import perf_counter
from uuid import uuid4

import numpy as np
import tifffile
from scipy import ndimage as ndi

from pipeline.common import NO_PATCH_GEOMETRY, atomic_json, configuration, stage_output
from pipeline.ct import open_native_ct
from pipeline.geometry import RidgeField, in_bounds, normals as chart_normals, triangles as chart_triangles, unit
from pipeline.hip import Corridor, ResidentCT, TileLoader, check, library, ptr, vertex_normals
from pipeline.seed import MAX_WIDE_COLUMNS, MIN_WIDE_COLUMNS

MIN_SEED_PIXELS = 25_000
# Keep native triangle offsets (9 floats per triangle) and node IDs in range.
CLEARANCE_CHUNK_TRIANGLES = 140_000_000
CLEARANCE_QUERY_RESERVE = 1_048_576
SINGLE_CHART_MAX_WIDTH = 5_120
SINGLE_CHART_MAX_HEIGHT = 2_560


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
    check(audit(ptr(xyz), ptr(valid), *valid.shape, *spacing_bounds, True, C.byref(result)))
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
        self.field = RidgeField(reader)
        self.iterations = iterations
        self.loader = TileLoader(self.field, partial=reader.offline)
        self.lib = library("libhip_sheet_geometry.so")
        self.resident = self.lib.sheet_resident_cached
        self.resident.argtypes = [C.c_void_p] * 4 + [C.c_int] * 2 + [C.c_float] + [C.c_int] * 4 + [
            C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_int),
        ]

    def ct_cache(self, cfg):
        x0, y0, x1, y1 = cfg["xy_bounds"]
        z0, z1 = cfg["z_bounds"]
        return ResidentCT(self.lib, self.loader, [x0, y0, z0, x1, y1, z1],
                              self.field.reader.shape[::-1])

    def relax_chart(self, xyz, normals, valid, cfg, *, spacing=1, steps=0, welded=False,
                    cache=None):
        """March and relax in one native call, servicing only CT cache faults."""
        xyz = np.ascontiguousarray(xyz, np.float32)
        normals = np.ascontiguousarray(normals, np.float32)
        valid = np.ascontiguousarray(valid, bool)
        h, w = valid.shape
        if not welded and (h > SINGLE_CHART_MAX_HEIGHT or w > SINGLE_CHART_MAX_WIDTH):
            raise ValueError(
                f"Chart {h}x{w} exceeds single-chart capacity "
                f"{SINGLE_CHART_MAX_HEIGHT}x{SINGLE_CHART_MAX_WIDTH}"
            )
        if welded:
            width = w
        else:
            capacity = max(0, SINGLE_CHART_MAX_WIDTH - w)
            width = min(SINGLE_CHART_MAX_WIDTH,
                        (w + min(capacity, 2 * (steps // spacing)) - 1) * spacing + 1)
        # Native outputs are packed at the actual width after both fronts stop.
        points = np.empty((h * width, 3), np.float32)
        mask = np.empty(h * width, bool)
        bridged = None if welded else np.empty(h * width, bool)
        actual = C.c_int()
        stiff = float(cfg["profile"]["voxel_um"]) >= 6.0
        with (self.ct_cache(cfg) if cache is None else nullcontext(cache)) as ct:
            self.loader.check(self.resident(
                ct.handle, ptr(xyz), ptr(normals), ptr(valid), h, w, spacing, steps,
                self.iterations, welded, stiff, ptr(points), ptr(mask),
                None if bridged is None else ptr(bridged), C.byref(actual),
            ))
        shape = h, actual.value
        size = h * actual.value
        result = points[:size].reshape(*shape, 3), mask[:size].reshape(shape)
        if welded:
            return result
        return (*result, bridged[:size].reshape(shape))


def clearance_chunks(candidates):
    """Partition dense windows by sheet position without changing priority."""
    if sum(len(sheet["tri"]) for sheet in candidates) <= CLEARANCE_CHUNK_TRIANGLES:
        yield candidates
        return
    centers = np.array([(sheet["bbox"][0] + sheet["bbox"][1]) / 2 for sheet in candidates])
    axis = np.ptp(centers, axis=0).argmax()
    chunk = []
    count = 0
    for index in np.argsort(centers[:, axis], kind="stable"):
        sheet = candidates[index]
        size = len(sheet["tri"])
        if chunk and count + size > CLEARANCE_CHUNK_TRIANGLES:
            yield chunk
            chunk, count = [], 0
        chunk.append(sheet)
        count += size
    if chunk:
        yield chunk


def triangle_extents(tri):
    a, b, c = tri.transpose(1, 0, 2)
    return np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)


def corridor_node_capacity(chunk, cfg):
    xy, zb = cfg["xy_bounds"], cfg["z_bounds"]
    origin = np.array([xy[0] - 64, xy[1] - 64, zb[0] - 64], np.float32)
    nodes = 0
    for sheet in chunk:
        tri = sheet["tri"]
        for start in range(0, len(tri), 262144):
            lo, hi = triangle_extents(tri[start:start + 262144])
            cells = np.floor((hi - origin) / 8) - np.floor((lo - origin) / 8) + 1
            nodes += int(np.sum(cells.prod(axis=1), dtype=np.int64))
    return nodes


def certify_clearance(candidates, cfg):
    """Query every overlapping chunk of accepted foreign geometry."""
    if not candidates:
        return
    threshold = cfg["profile"]["geometry"]["clearance_voxels"]
    chunks = list(clearance_chunks(candidates))
    query_reserve = CLEARANCE_QUERY_RESERVE if len(chunks) > 1 else 0
    chunk_of = {sheet["owner"]: i for i, chunk in enumerate(chunks) for sheet in chunk}
    capacities = [(sum(len(sheet["tri"]) for sheet in chunk),
                   corridor_node_capacity(chunk, cfg)) for chunk in chunks]
    accepted = [[] for _ in chunks]
    current = None
    grid = None

    def activate(index):
        nonlocal current, grid
        if current == index:
            return grid
        if grid is not None:
            grid.close()
            grid = None
        triangles, nodes = capacities[index]
        grid = Corridor(cfg, triangle_capacity=triangles + query_reserve, node_capacity=nodes)
        current = index
        for other in accepted[index]:
            grid.append_triangles(other["tri"], other["owner"])
        return grid

    try:
        for sheet in candidates:
            tri, owner = sheet["tri"], sheet["owner"]
            sheet_low, sheet_high = sheet["bbox"]
            lo = hi = None
            selected = None
            comparisons = []
            overlapping_chunks = []
            for i, others in enumerate(accepted):
                previous = len(comparisons)
                for other in others:
                    low, high = other["bbox"]
                    if (sheet_high < low - 8).any() or (sheet_low > high + 8).any():
                        continue
                    if lo is None:
                        lo, hi = triangle_extents(tri)
                    inside = ((hi >= low - 8) & (lo <= high + 8)).all(axis=1)
                    if inside.any():
                        comparisons.append(other)
                        if selected is None:
                            selected = inside
                        else:
                            selected |= inside
                if len(comparisons) > previous:
                    overlapping_chunks.append(i)
            bound = 8.0
            if selected is not None:
                query = tri[selected]
                # Keep the same consecutive groups of 256 triangles for the
                # native covering-radius calculation in every corridor.
                batch_size = query_reserve or len(query)
                for i in overlapping_chunks:
                    corridor = activate(i)
                    for start in range(0, len(query), batch_size):
                        bound = min(bound, corridor.minimum_triangle_bound(
                            query[start:start + batch_size], owner,
                        ))
            sheet["bound"] = bound
            sheet["certified"] = bound >= threshold
            if sheet["certified"]:
                index = chunk_of[owner]
                if current == index:
                    grid.append_triangles(tri, owner)
                accepted[index].append(sheet)
                for other in comparisons:
                    other["bound"] = min(other["bound"], bound)
    finally:
        if grid is not None:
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
    local_reference = unit(ndi.gaussian_filter(reference, (2, 2, 0)))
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


def trim_boundary_shear(xyz, valid, *, opening_radius=7):
    """Open chart masks and peel pinched boundary quads before final audit."""
    yy, xx = np.ogrid[-opening_radius:opening_radius + 1, -opening_radius:opening_radius + 1]
    footprint = (xx * xx + yy * yy) <= opening_radius ** 2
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
    check(lib.sheet_trim_create(ptr(xyz), *valid.shape, C.byref(handle)))
    try:
        for _ in range(24):
            changed = C.c_int()
            check(lib.sheet_trim_pass(handle, ptr(valid), C.byref(changed)))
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
        if not supported or not in_bounds(positions, cfg).all():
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
    out = stage_output(__doc__)
    cfg = configuration(out)
    report = json.loads((out / "02_report.json").read_text())
    reader = open_native_ct(cfg)
    relaxer = Relaxer(reader, cfg["fit_iterations"])
    sheets = []
    skipped_fragments = []
    min_seed_pixels = max(350, int(round(MIN_SEED_PIXELS * (2.399 / float(cfg["profile"]["voxel_um"])) ** 2)))
    if float(cfg["profile"]["voxel_um"]) >= 6.0:
        min_seed_pixels = min(min_seed_pixels, 400)
    with relaxer.ct_cache(cfg) as cache:
        for record in report["sheets"]:
            name = record["id"]
            prefix = out / "vertical" / name
            valid = np.load(str(prefix) + "_valid.npy")
            seed_pixels = int(valid.sum())
            if seed_pixels < min_seed_pixels:
                skipped_fragments.append(dict(id=name, valid_vertices=seed_pixels))
                continue
            xyz = np.load(str(prefix) + "_xyz.npy")
            reader.check_xyz_z(xyz)
            normal_path = prefix.with_name(name + "_normals.npy")
            if normal_path.exists():
                normals = np.load(normal_path)
            elif cfg.get("hip_export_normals"):
                normals = vertex_normals(xyz, valid)
            else:
                normals = chart_normals(xyz)
            spacing = record.get("column_spacing", 4)
            steps = cfg["expand_steps"]
            wide = cfg["scan"] == "PHerc0813" and MIN_WIDE_COLUMNS <= valid.shape[1] <= MAX_WIDE_COLUMNS
            if wide:
                # Keep the seed and its two extensions inside the same
                # circumferential sampling budget.
                steps = min(steps, (MAX_WIDE_COLUMNS - valid.shape[1]) * spacing // 2)
            print(f"{name}: marching and relaxing on HIP", flush=True)
            before = perf_counter()
            xyz, valid, bridged = relaxer.relax_chart(
                xyz, normals, valid, cfg, spacing=spacing, steps=steps, cache=cache,
            )
            reader.check_xyz_z(xyz)
            resident_seconds += perf_counter() - before
            valid = trim_boundary_shear(xyz, valid, opening_radius=4 if wide else 7)
            valid &= in_bounds(xyz, cfg)
            filled_mask = valid.copy()
            filled = dict(holes=0, quads=0)
            if cfg.get("fill_interior_holes", True):
                filled = fill_interior_holes(xyz, filled_mask, cache, cfg, excluded=bridged)
            reader.check_xyz_z(xyz)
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
            tri = chart_triangles(xyz, valid)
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
    before = perf_counter()
    certify_clearance(candidates, cfg)
    clearance_seconds = perf_counter() - before
    before = perf_counter()
    reports = []
    for sheet in sheets:
        xyz, valid, tri = sheet["xyz"], sheet["valid"], sheet["tri"]
        dest = out / "surfaces" / sheet["id"]
        dest.mkdir(parents=True, exist_ok=True)
        np.save(dest / "xyz.npy", xyz.astype(np.float32, copy=False))
        normals = (vertex_normals(xyz, valid) if cfg.get("hip_export_normals")
                   else chart_normals(xyz).astype(np.float32))
        np.save(dest / "normals.npy", normals)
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
            clearance_threshold=cfg["profile"]["geometry"]["clearance_voxels"],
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
        ct_only=True, sheets=reports, skipped_seed_fragments=skipped_fragments,
        min_seed_pixels=MIN_SEED_PIXELS, roi_bytes_read=reader.roi_bytes_read,
        chart_grid_capacity=dict(max_columns=SINGLE_CHART_MAX_WIDTH,
                                 max_rows=SINGLE_CHART_MAX_HEIGHT,
                                 max_vertices=SINGLE_CHART_MAX_WIDTH * SINGLE_CHART_MAX_HEIGHT),
        timing=dict(
            backend="hip_resident", stage_seconds=perf_counter() - start,
            march_and_relax_seconds=resident_seconds, clearance_seconds=clearance_seconds,
            export_seconds=perf_counter() - before,
        ),
    ))
    if not any(report["certified"] for report in reports):
        print("No charts passed the final geometry certificate; inspect 03_report.json", flush=True)
        raise SystemExit(NO_PATCH_GEOMETRY)
