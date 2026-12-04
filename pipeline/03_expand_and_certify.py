"""GPU CT ridge expansion, global ARAP relaxation and geometry certification."""

import ctypes as C
import json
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
    def __init__(self, reader, iterations):
        self.field = G.S.RidgeField(reader)
        self.iterations = iterations
        lib = library("libhip_sheet_geometry.so")
        self.function = lib.sheet_arap_step
        self.function.argtypes = [C.c_void_p] * 3 + [
            C.c_int, C.c_int, C.c_float, C.c_int, C.c_float, C.c_void_p,
        ]
        self.prolong = lib.sheet_prolong_tangent
        self.prolong.argtypes = [C.c_void_p] * 3 + [
            C.c_int, C.c_int, C.c_void_p, C.c_int,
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
        alignment = (G.normals(xyz) * normals).sum(axis=-1)
        if np.median(alignment[valid]) < 0:
            normals = -normals
        xyz, normals, valid = subdivide(xyz, normals, valid, spacing)
        return self.relax_chart(xyz, normals, valid), valid

    def relax_chart(self, xyz, normals, valid, *, welded=False):
        """Relax a unit-sampled chart without imposing the patch width limit."""
        if welded:
            xyz = xyz.copy(order="C")
            mask = np.ascontiguousarray(valid, np.uint8)
        for factor in (8, 4, 2, 1):
            rows = np.arange(0, xyz.shape[0], factor)
            cols = np.arange(0, xyz.shape[1], factor)
            if rows[-1] != xyz.shape[0] - 1:
                rows = np.r_[rows, xyz.shape[0] - 1]
            if cols[-1] != xyz.shape[1] - 1:
                cols = np.r_[cols, xyz.shape[1] - 1]
            coarse_valid = valid[np.ix_(rows, cols)].copy()
            if factor > 1:
                # A decimated edge may not bridge across an invalid run.
                for ri in range(len(rows) - 1):
                    path = valid[rows[ri]:rows[ri + 1] + 1, :][:, cols]
                    connected = path.all(axis=0)
                    coarse_valid[ri] &= connected
                    coarse_valid[ri + 1] &= connected
                for ci in range(len(cols) - 1):
                    path = valid[:, cols[ci]:cols[ci + 1] + 1][rows, :]
                    connected = path.all(axis=1)
                    coarse_valid[:, ci] &= connected
                    coarse_valid[:, ci + 1] &= connected
            if factor > 1 and not welded:
                yy = np.interp(np.arange(xyz.shape[0]), rows, np.arange(len(rows)))
                xx = np.interp(np.arange(xyz.shape[1]), cols, np.arange(len(cols)))
                iy, ix = np.meshgrid(yy, xx, indexing="ij")
            for _ in range(3 if factor > 1 else 12):
                coarse = xyz[np.ix_(rows, cols)]
                reference = normals[np.ix_(rows, cols)]
                if welded:
                    # Welded masks can have internal gaps and arbitrary padding.
                    # Smooth directions rather than differentiating padded XYZ.
                    smooth = ndi.gaussian_filter(
                        reference * coarse_valid[..., None], (1.5, 1.5, 0),
                    )
                    coarse_n = G.unit(reference + G.unit(smooth))
                else:
                    coarse_n = self.tangent_normals(coarse, reference)
                proposed = self.step(coarse, coarse_n, coarse_valid, factor,
                                     0.35 if factor > 1 else 1.0)
                delta = proposed - coarse
                if welded:
                    check(self.prolong(ptr(xyz), ptr(normals), ptr(mask), *mask.shape,
                                       ptr(delta), factor))
                    continue
                prolonged = delta if factor == 1 else np.stack([
                    ndi.map_coordinates(delta[..., k], [iy, ix], order=1, mode="nearest")
                    for k in range(3)
                ], axis=-1)
                xyz += G.S.tangent_part(prolonged, normals) * valid[..., None]
            xyz, normals = self.snap(xyz, normals, valid, 1)
        return xyz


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
            transverse = G.unit(tangent - (tangent * vertical).sum(axis=1, keepdims=True) * vertical)
            direction = G.unit(0.2 * transverse + 0.8 * orientation * azimuth)
            # This front spans vertical rows, which remain one voxel apart;
            # `spacing` is only the circumferential advance along U.
            proposed, measured, hit = G.ridge_front(
                field, base, n, direction, spacing, 2, 1, reparameterize=False
            )
            measured, turn_ok = G.limit_normal_turn(n, measured)
            hit &= turn_ok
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


def geometry_metrics(xyz, valid, *, mask_reference=False):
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
        local_reference = G.unit(ndi.gaussian_filter(cross, (2, 2, 0)))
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


def fill_interior_holes(xyz, valid, field, cfg, *, max_vertices=12, max_quads=12):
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
        valid = trim_boundary_shear(xyz, valid)
        valid &= G.in_bounds(xyz, cfg)
        filled = fill_interior_holes(xyz, valid, relaxer.field, cfg)
        metrics = geometry_metrics(xyz, valid)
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
    atomic_json(out / "03_report.json", dict(ct_only=True, sheets=reports))
    if not any(report["certified"] for report in reports):
        print("No charts passed the final geometry certificate; inspect 03_report.json", flush=True)
        raise SystemExit(NO_PATCH_GEOMETRY)


if __name__ == "__main__":
    main()
