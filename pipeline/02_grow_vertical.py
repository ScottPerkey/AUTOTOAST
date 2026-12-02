"""Bidirectional solid-sheet growth with profile6 Adam and GPU clearance.

NumPy constructs objectives and chart topology. Profile evaluation, fitting,
normal-stack sampling and foreign-triangle distances execute on the GPU.
"""

import ctypes as C
import json

import numpy as np
from scipy import ndimage as ndi

from run_pipeline import (
    ROOT,
    atomic_json,
    check,
    configuration,
    library,
    module,
    ptr,
    stage_output,
)


class FusedConfig(C.Structure):
    _fields_ = [
        (n, C.c_int32)
        for n in (
            "batch_size",
            "rows",
            "cols",
            "field_height",
            "field_width",
            "iterations",
        )
    ] + [
        (n, C.c_double)
        for n in (
            "learning_rate",
            "trust_radius",
            "gradient_scale",
            "metric_weight",
            "bending_U_weight",
            "bending_Z_weight",
            "orientation_weight",
            "stretch_Z_weight",
            "proximity_weight",
            "grad_clip_norm",
        )
    ]


class Workspace(C.Structure):
    _fields_ = [
        ("device_buffers", C.c_void_p * 17),
        ("capacity_bytes", C.c_size_t * 17),
    ]


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


def normals(xyz):
    return unit(np.cross(np.gradient(xyz, axis=1), np.gradient(xyz, axis=0)))


def triangles(xyz, valid):
    cells = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    a, b, c, d = (
        xyz[:-1, :-1][cells],
        xyz[:-1, 1:][cells],
        xyz[1:, 1:][cells],
        xyz[1:, :-1][cells],
    )
    return np.ascontiguousarray(
        np.stack(
            [np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)], axis=1
        ).reshape(-1, 3, 3),
        np.float32,
    )


def sample_points(reader, xyz, normal, valid, offsets):
    """GPU trilinear normal stacks in small chart tiles; there is no CPU fallback."""
    lib = library("libhip_surface_sampler.so")
    function = lib.sample_surface_depth_stack_hip
    function.argtypes = [
        C.c_void_p,
        C.c_int32,
        C.c_int32,
        C.c_int32,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_int32,
        C.c_int32,
        C.c_void_p,
        C.c_int32,
        C.c_void_p,
        C.c_void_p,
    ]
    offsets = np.ascontiguousarray(offsets, np.float64)
    h, w = valid.shape
    stack = np.zeros((len(offsets), h, w), np.uint8)
    coverage = np.zeros((h, w), bool)
    for y in range(0, h, 32):
        for x in range(0, w, 32):
            sl = np.s_[y : y + 32, x : x + 32]
            mask = np.ascontiguousarray(valid[sl], np.uint8)
            if not mask.any():
                continue
            points = np.ascontiguousarray(xyz[sl], np.float64)
            norms = np.ascontiguousarray(normal[sl], np.float64)
            lo = (
                np.floor(
                    np.minimum(
                        points + offsets.min() * norms, points + offsets.max() * norms
                    )[mask > 0].min(axis=0)
                ).astype(int)
                - 1
            )
            hi = (
                np.ceil(
                    np.maximum(
                        points + offsets.min() * norms, points + offsets.max() * norms
                    )[mask > 0].max(axis=0)
                ).astype(int)
                + 2
            )
            lo = np.maximum(lo, 0)
            hi = np.minimum(hi, reader.shape[::-1])
            if np.any(hi <= lo):
                continue
            ct = reader.read(lo, hi)
            local = np.ascontiguousarray(points - lo, np.float64)
            result = np.empty((len(offsets), *mask.shape), np.uint8)
            good = np.empty_like(result)
            check(
                function(
                    ptr(ct),
                    *ct.shape,
                    ptr(local),
                    ptr(norms),
                    ptr(mask),
                    *mask.shape,
                    ptr(offsets),
                    len(offsets),
                    ptr(result),
                    ptr(good),
                )
            )
            stack[:, sl[0], sl[1]] = result
            coverage[sl] = good.all(axis=0)
    return stack, coverage


class Fitter:
    """Persistent profile6 buffers; each objective has two rows and <=64 columns."""

    def __init__(self, iterations):
        self.lib = library("libfused_branch_adam_profile6.so")
        self.ws = Workspace()
        self.lib.fused_branch_workspace_init.argtypes = [C.POINTER(Workspace)]
        self.lib.fused_branch_workspace_free.argtypes = [C.POINTER(Workspace)]
        self.lib.fused_branch_workspace_init(C.byref(self.ws))
        self.function = self.lib.launch_fused_branch_adam_two_phase_ws
        self.function.argtypes = (
            [C.POINTER(FusedConfig)]
            + [C.c_void_p] * 11
            + [C.POINTER(Workspace)]
            + [C.c_void_p] * 5
        )
        self.iterations = iterations

    def close(self):
        self.lib.fused_branch_workspace_free(C.byref(self.ws))

    def step(self, reader, base, target_z, template):
        n = len(base)
        lo = np.floor(base.min(axis=0)).astype(int) - 20
        hi = np.ceil(base.max(axis=0)).astype(int) + 21
        lo[2] = min(int(base[0, 2]), target_z)
        hi[2] = max(int(base[0, 2]), target_z) + 1
        if (lo[:2] < 0).any() or (hi > reader.shape[::-1]).any():
            raise ValueError("Fitter requires a 20-voxel source XY halo")
        ct = reader.read(lo, hi)
        planes = np.stack([ct[int(base[0, 2]) - lo[2]], ct[target_z - lo[2]]]).astype(
            np.float64
        )
        gy, gx = np.gradient(ndi.gaussian_filter(planes, (0, 1, 1)), axis=(1, 2))
        fields = np.ascontiguousarray(np.stack([planes, gx, gy], axis=1)[None])
        reference = np.ascontiguousarray(
            np.broadcast_to(base[:, :2] - lo[:2], (1, 2, n, 2))
        )
        tangent = unit(np.gradient(reference, axis=2))
        normal = np.stack([-tangent[..., 1], tangent[..., 0]], axis=-1)
        initial = np.stack(
            [reference, reference + 0.35 * normal, reference - 0.35 * normal], axis=1
        )
        initial[:, :, 0] = reference[:, 0]  # fixed anchor row
        initial = np.ascontiguousarray(initial)
        prof = np.ascontiguousarray(np.broadcast_to(template, (1, 2, n, 9)))
        ref_u = np.ascontiguousarray(unit(np.diff(reference, axis=2)))
        zs = np.array([[base[0, 2], target_z]], np.float64)
        polarity = np.zeros(
            1, np.float64
        )  # ridge-centered profile matching, no bright-flank bias
        free = np.zeros((1, 2, n), np.uint8)
        free[:, 1] = 1
        active = np.ones_like(free)
        ta = np.ascontiguousarray(
            np.broadcast_to(np.maximum(np.arange(n) - 1, 0), (1, 2, n)), np.int32
        )
        tb = np.ascontiguousarray(
            np.broadcast_to(np.minimum(np.arange(n) + 1, n - 1), (1, 2, n)), np.int32
        )
        primary = np.empty((1, 3, 2, n, 2), np.float64)
        loss = np.empty((1, 3), np.float64)
        winner = np.empty(1, np.int32)
        stability = np.empty((1, 2, 2, n, 2), np.float64)
        sloss = np.empty((1, 2), np.float64)
        cfg = FusedConfig(
            1,
            2,
            n,
            *planes.shape[1:],
            self.iterations,
            0.08,
            1.5,
            8.0,
            0.1,
            0.1,
            0.1,
            1.0,
            1.0,
            0.15,
            1.0,
        )
        inputs = [
            fields,
            reference,
            initial,
            prof,
            ref_u,
            zs,
            polarity,
            free,
            active,
            ta,
            tb,
        ]
        outputs = [primary, loss, winner, stability, sloss]
        check(
            self.function(
                C.byref(cfg),
                *[ptr(a) for a in inputs],
                C.byref(self.ws),
                *[ptr(a) for a in outputs],
            )
        )
        index = int(winner[0])
        if index not in (0, 1, 2) or not np.isfinite(loss).all():
            raise RuntimeError("Fused fitter returned an invalid solution")
        result = np.c_[primary[0, index, 1] + lo[:2], np.full(n, target_z)]
        # Smooth only within the local tangent plane: delta P dot n = 0.
        t = unit(np.gradient(result, axis=0))
        normal3 = unit(np.c_[-t[:, 1], t[:, 0], np.zeros(n)])
        delta = ndi.gaussian_filter1d(result, 0.6, axis=0) - result
        delta -= (delta * normal3).sum(axis=1, keepdims=True) * normal3
        result += delta
        result[:, 2] = target_z
        return result


class Corridor:
    """Persistent GPU triangle grid, with fail-closed capacity limits.

    Foreign means a different reconstructed sheet owner. Distances are lower
    bounds capped at one grid cell; they say nothing about undiscovered sheets.
    """

    def __init__(self, cfg):
        self.lib = library("libhip_corridor_grid.so")
        self.handle = C.c_void_p()
        self.lib.corridor_grid_create.argtypes = [C.c_int] * 3 + [
            C.c_void_p,
            C.c_void_p,
            C.c_float,
            C.POINTER(C.c_void_p),
        ]
        self.lib.corridor_grid_destroy.argtypes = [C.c_void_p]
        self.lib.corridor_grid_append.argtypes = [
            C.c_void_p,
            C.c_int,
            C.c_void_p,
            C.c_void_p,
        ]
        self.lib.corridor_grid_distance.argtypes = [
            C.c_void_p,
            C.c_int,
            C.c_void_p,
            C.c_int,
            C.c_void_p,
        ]
        xy, zb = cfg["xy_bounds"], cfg["z_bounds"]
        origin = np.array([xy[0] - 64, xy[1] - 64, zb[0] - 64], np.float32)
        extent = np.array([xy[2], xy[3], zb[1]]) + 64 - origin
        dims = np.ascontiguousarray(np.ceil(extent / 8), np.int32)
        check(
            self.lib.corridor_grid_create(
                2_000_000,
                16_000_000,
                4096,
                ptr(origin),
                ptr(dims),
                8.0,
                C.byref(self.handle),
            )
        )

    def close(self):
        self.lib.corridor_grid_destroy(self.handle)

    def append(self, xyz, valid, owner):
        tri = triangles(xyz, valid)
        if len(tri):
            owners = np.full(len(tri), owner, np.int32)
            check(
                self.lib.corridor_grid_append(
                    self.handle, len(tri), ptr(tri), ptr(owners)
                )
            )

    def distances(self, xyz, owner):
        points = np.ascontiguousarray(xyz, np.float32).reshape(-1, 3)
        result = np.empty(len(points), np.float32)
        for start in range(0, len(points), 4096):
            p = np.ascontiguousarray(points[start : start + 4096])
            d = np.empty(len(p), np.float32)
            check(
                self.lib.corridor_grid_distance(
                    self.handle, len(p), ptr(p), owner, ptr(d)
                )
            )
            result[start : start + len(p)] = d
        return result.reshape(xyz.shape[:-1])

    def triangle_bounds(self, tri, owner):
        """Conservative continuous-triangle clearance from a barycentric net.

        Every triangle point is within max_edge/subdivisions of a net point.
        Subtract that radius from the GPU distance lower bound, then test 4.5.
        """
        result = np.empty(len(tri), np.float32)
        for start in range(0, len(tri), 64):
            part = tri[start : start + 64]
            edges = np.linalg.norm(part - np.roll(part, 1, axis=1), axis=-1).max(axis=1)
            count = max(1, int(np.ceil(edges.max() / 0.75)))
            if count > 64:
                raise ValueError("Malformed chart: triangle edge exceeds 48 voxels")
            uv = np.array(
                [
                    (i / count, j / count)
                    for i in range(count + 1)
                    for j in range(count + 1 - i)
                ]
            )
            points = (
                part[:, None, 0]
                + uv[None, :, 0, None] * (part[:, None, 1] - part[:, None, 0])
                + uv[None, :, 1, None] * (part[:, None, 2] - part[:, None, 0])
            )
            result[start : start + len(part)] = (
                self.distances(points, owner).min(axis=1) - edges / count - 0.002
            )
        return result

    def admit_strip(self, base, proposed, owner):
        xyz = np.stack([base, proposed])
        tri = triangles(xyz, np.ones(xyz.shape[:2], bool))
        cells = self.triangle_bounds(tri, owner).reshape(-1, 2).min(axis=1) >= 2.802
        good = np.ones(len(base), bool)
        good[:-1] &= cells
        good[1:] &= cells
        return good


def in_bounds(xyz, cfg):
    x0, y0, x1, y1 = cfg["xy_bounds"]
    z0, z1 = cfg["z_bounds"]
    return (
        (xyz[..., 0] >= x0)
        & (xyz[..., 0] < x1)
        & (xyz[..., 1] >= y0)
        & (xyz[..., 1] < y1)
        & (xyz[..., 2] >= z0)
        & (xyz[..., 2] < z1)
        & np.isfinite(xyz).all(axis=-1)
    )


def main():
    out = stage_output()
    cfg = configuration(out)
    seeds = json.loads((out / "seeds.json").read_text())
    anchors_by_z = {}
    if (out / "anchors_3d.json").exists():
        for a in json.loads((out / "anchors_3d.json").read_text()):
            pts = np.asarray(a["xyz"], np.float64)
            anchors_by_z.setdefault(int(round(pts[0, 2])), []).append(pts)
    reader = module("01_stream_and_seed").NativeCT(offline=cfg["offline"])
    fit = Fitter(cfg["fit_iterations"])
    corridor = Corridor(cfg)
    sheets = []
    folder = out / "vertical"
    folder.mkdir(exist_ok=True)
    try:
        for owner, seed in enumerate(seeds):
            base = np.array(seed["xyz"], np.float64)
            normal = np.array(seed["normals"], np.float64)
            profile, covered = sample_points(
                reader,
                base[None],
                normal[None],
                np.ones((1, len(base)), bool),
                np.linspace(-6, 6, 9),
            )
            if not covered.all():
                continue
            template = profile[:, 0].T.astype(float)
            template -= template.mean(axis=1, keepdims=True)
            template = unit(template)
            rows = {int(base[0, 2]): base}
            masks = {int(base[0, 2]): in_bounds(base, cfg)}
            for direction in (-1, 1):
                previous = base.copy()
                live = masks[int(base[0, 2])].copy()
                for z in range(
                    int(base[0, 2]) + direction,
                    cfg["z_bounds"][0] - 1 if direction < 0 else cfg["z_bounds"][1],
                    direction,
                ):
                    try:
                        proposed = fit.step(reader, previous, z, template)
                    except ValueError:
                        break
                    if z in anchors_by_z:
                        apts = np.vstack(anchors_by_z[z])
                        dmat = np.linalg.norm(proposed[:, None, :2] - apts[None, :, :2], axis=-1)
                        nearest_idx = np.argmin(dmat, axis=1)
                        nearest_dist = dmat[np.arange(len(proposed)), nearest_idx]
                        snap = nearest_dist <= 3.5
                        if snap.any():
                            proposed[snap, :2] = 0.65 * proposed[snap, :2] + 0.35 * apts[nearest_idx[snap], :2]
                            # Re-parameterize columns to equal arc length so anchor snaps never bunch or shear the grid
                            seg = np.linalg.norm(np.diff(proposed[:, :2], axis=0), axis=1)
                            arc_row = np.r_[0.0, np.cumsum(seg)]
                            if arc_row[-1] > 1e-6:
                                u_tgt = np.linspace(0.0, arc_row[-1], len(proposed))
                                proposed[:, 0] = np.interp(u_tgt, arc_row, proposed[:, 0])
                                proposed[:, 1] = np.interp(u_tgt, arc_row, proposed[:, 1])
                    tangent = np.gradient(proposed, axis=0)
                    profile_normal = unit(
                        np.c_[-tangent[:, 1], tangent[:, 0], np.zeros(len(base))]
                    )
                    sampled, covered = sample_points(
                        reader,
                        proposed[None],
                        profile_normal[None],
                        live[None],
                        np.linspace(-6, 6, 9),
                    )
                    candidate_profile = sampled[:, 0].T.astype(float)
                    candidate_profile -= candidate_profile.mean(axis=1, keepdims=True)
                    correlation = (unit(candidate_profile) * template).sum(axis=1)
                    col_ok = (
                        covered[0]
                        & (correlation >= 0.12)
                        & in_bounds(proposed, cfg)
                        & corridor.admit_strip(previous, proposed, owner)
                    )
                    if col_ok.sum() < max(12, int(0.60 * len(base))):
                        break
                    # Bridge interior holes via interpolation, and extrapolate edges along local tangent (never collapse edges to a single point!)
                    if not col_ok.all():
                        idx_all = np.arange(len(base))
                        idx_ok = idx_all[col_ok]
                        i0, i1 = int(idx_ok[0]), int(idx_ok[-1])
                        interior = (~col_ok) & (idx_all > i0) & (idx_all < i1)
                        if interior.any():
                            proposed[interior, 0] = np.interp(idx_all[interior], idx_ok, proposed[col_ok, 0])
                            proposed[interior, 1] = np.interp(idx_all[interior], idx_ok, proposed[col_ok, 1])
                        if i0 > 0:
                            t_left = unit(proposed[i0 + 1] - proposed[i0]) if i0 + 1 <= i1 else unit(previous[i0 + 1] - previous[i0])
                            step_l = np.linalg.norm(previous[1:i0+1] - previous[:i0], axis=1)[::-1]
                            proposed[:i0, :2] = proposed[i0, :2] - np.cumsum(step_l)[:, None][::-1] * t_left[:2]
                        if i1 < len(base) - 1:
                            t_right = unit(proposed[i1] - proposed[i1 - 1]) if i1 - 1 >= i0 else unit(previous[i1] - previous[i1 - 1])
                            step_r = np.linalg.norm(previous[i1+1:] - previous[i1:-1], axis=1)
                            proposed[i1+1:, :2] = proposed[i1, :2] + np.cumsum(step_r)[:, None] * t_right[:2]
                    live = in_bounds(proposed, cfg)
                    rows[z] = proposed
                    masks[z] = live.copy()
                    corridor.append(
                        np.stack([previous, proposed]), np.stack([live, live]), owner
                    )
                    previous = proposed
            order = sorted(rows)
            if len(order) < 2:
                continue
            xyz = np.stack([rows[z] for z in order])
            valid = np.stack([masks[z] for z in order])
            np.save(folder / (seed["id"] + "_xyz.npy"), xyz)
            np.save(folder / (seed["id"] + "_valid.npy"), valid)
            sheets.append(
                dict(
                    id=seed["id"],
                    owner=owner,
                    rows=len(order),
                    columns=len(base),
                    valid_vertices=int(valid.sum()),
                )
            )
            print(f"Grew {seed['id']}: {xyz.shape[:2]}", flush=True)
    finally:
        fit.close()
        corridor.close()
    atomic_json(
        out / "02_report.json",
        dict(
            ct_only=True,
            clearance_voxels=4.5,
            sheets=sheets,
            tangential_polish=True,
            bidirectional=True,
        ),
    )
    if not sheets:
        raise RuntimeError("No solid sheets survived vertical growth")


if __name__ == "__main__":
    main()
