"""Read-only native polar sections for the PHerc0813 expansion scout."""

from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np


CENTER = np.array([3950, 4050])
STEP_Z = 24
LOWER_Z = np.arange(12, 7200, STEP_Z)
ANCHOR_Z = np.arange(7344, 10400, STEP_Z)
ANGLES = np.deg2rad(np.arange(360))
RADII = np.arange(800, 3700)
WRAPS = (-2, -1, 1, 2)


def section_plan(xy, shape):
    """Group native XY samples by on-disk chunk, preserving polar coordinates."""
    xy = np.rint(xy.reshape(-1, 2)).astype(int)
    valid = np.flatnonzero(((xy >= 0) & (xy < shape[:2])).all(axis=1))
    x, y = xy[valid].T
    key = (y // 128) * 128 + x // 128
    order = np.argsort(key, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(key[order])) + 1)
    return [(divmod(key[g[0]], 128), valid[g], (y[g] % 128) * 128 + x[g] % 128)
            for g in groups]


def read_sections(ct, z, xy):
    """Gather sparse native slices without writing chunks or expanding CT ROIs.

    The raw pass uses the manifest and validates each touched file's length.
    Candidate ridge checks go through NativeCT's SHA-256-verified reads.
    """
    if tuple(ct.chunks) != (128, 128, 128):
        raise ValueError("Expected 128³ native CT chunks")
    plan = section_plan(xy, ct.shape[::-1])
    out = np.zeros((len(z), *xy.shape[:-1]), np.uint8)
    groups = np.split(np.arange(len(z)), np.flatnonzero(np.diff(z // 128)) + 1)
    records = ct.manifest["records"]

    def slab(i):
        zi = z[i[0]] // 128
        ct.check_chunk_z(zi)
        target = out.reshape(len(z), -1)
        offsets = (z[i] % 128) * 16384
        for (y, x), dst, src in plan:
            record = records[f"{zi},{y},{x}"]
            fd = os.open(ct.cache / record["path"], os.O_RDONLY)
            try:
                if os.fstat(fd).st_size != ct.chunk_bytes:
                    raise ValueError(f"Wrong CT chunk size: {record['path']}")
                for row, offset in zip(i, offsets):
                    plane = os.pread(fd, 16384, int(offset))
                    if len(plane) != 16384:
                        raise ValueError(f"Short CT slice: {record['path']}")
                    target[row, dst] = np.frombuffer(plane, dtype=np.uint8)[src]
            finally:
                os.close(fd)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(slab, groups):
            pass
    return out


def polar_xy(angles, radii):
    return CENTER + np.stack((np.cos(angles), np.sin(angles)), axis=-1)[..., None, :] * radii[..., None]


def anchor_reference(archive):
    """Recover the anchor polar coordinate from the compressed OBJ vertex stream."""
    from subprocess import PIPE, Popen

    with Popen(["zstd", "-dc", "--", str(archive)], stdout=PIPE) as process:
        vertices = []
        lines = []
        for line in process.stdout:
            if line.startswith(b"v "):
                lines.append(line[2:])
                if len(lines) == 16384:
                    vertices.append(np.fromstring(b"".join(lines), sep=" ").reshape(-1, 3))
                    lines.clear()
        if process.wait() != 0:
            raise RuntimeError(f"Cannot decompress {archive}")
        vertices.append(np.fromstring(b"".join(lines), sep=" ").reshape(-1, 3))
    xyz = np.concatenate(vertices)
    if len(xyz) != 4215160:
        raise ValueError(f"Unexpected anchor vertex count: {len(xyz)}")
    xy = xyz[:, :2] - CENTER
    z = np.rint((xyz[:, 2] - ANCHOR_Z[0]) / STEP_Z).astype(int)
    angle = np.rad2deg(np.arctan2(xy[:, 1], xy[:, 0]))
    a = np.rint(angle).astype(int) % len(ANGLES)
    r = np.linalg.norm(xy, axis=1)
    near = ((z >= 0) & (z < len(ANCHOR_Z))
            & (abs(xyz[:, 2] - (ANCHOR_Z[0] + STEP_Z * z)) <= 4))
    key, r = (z[near] * len(ANGLES) + a[near], r[near])
    design = np.column_stack((
        np.ones(near.sum()), (angle - np.rint(angle))[near],
        (xyz[:, 2] - (ANCHOR_Z[0] + STEP_Z * z))[near] / 8,
    ))
    order = np.argsort(key, kind="stable")
    key, r, design = key[order], r[order], design[order]
    ids, first, count = np.unique(key, return_index=True, return_counts=True)
    median = np.full((len(ANCHOR_Z), len(ANGLES)), np.nan)
    for index, begin, length in zip(ids, first, count):
        if length < 16:
            continue
        region = slice(begin, begin + length)
        features = design[region]
        if np.ptp(features[:, 1]) < 0.55 or np.ptp(features[:, 2]) < 0.55:
            continue
        fit = np.linalg.lstsq(features, r[region], rcond=None)[0]
        if np.percentile(abs(features @ fit - r[region]), 90) <= 3:
            median.flat[index] = fit[0]
    return median, [float(xyz[:, 2].min()), float(xyz[:, 2].max())]


def ridge_profiles(sections):
    """Find distinct broad CT maxima and retain their raw radial contrast."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d

    signal = gaussian_filter1d(sections.astype(np.float32), 1.1, axis=-1)
    background = gaussian_filter1d(signal, 4, axis=-1)
    left = minimum_filter1d(signal, 7, axis=-1, origin=3)
    right = minimum_filter1d(signal, 7, axis=-1, origin=-3)
    contrast = signal - np.maximum(left, right)
    peak = ((signal == maximum_filter1d(signal, 5, axis=-1))
            & (signal >= 64) & (contrast >= 3.5) & (signal - background >= 1.4))
    peak[..., :8] = peak[..., -8:] = False
    return signal, contrast, peak


def lower_surfaces(sections):
    """Screen lower planes for isolated, consistently ordered radial ridges."""
    from scipy.ndimage import gaussian_filter, maximum_filter1d, uniform_filter1d

    shape = sections.shape[:2]
    # Outer laminae use local rank. Interior passes use fractional distance
    # inward from the observed envelope to find a distinct strong ridge.
    depths = (8, 16, 24, 32, 48, 64, 96, 128, 192)
    names = [f"L{i:02d}" for i in range(1, 9)] + [
        "L80", "L70", "L60", "L50", "LG1", "LG2", "LG3", "LB1", "LB2",
        *(f"LD{depth:03d}" for depth in depths),
    ]
    layers = np.full((len(names), *shape), np.nan, np.float32)
    strengths = np.zeros_like(layers)
    outer = np.full(shape, np.nan, np.float32)
    bulk_edge = np.zeros(shape, np.float32)
    for start in range(0, len(sections), 8):
        region = slice(start, start + 8)
        ct = sections[region]
        signal, contrast, peak = ridge_profiles(ct)
        material = uniform_filter1d((ct > 64).astype(np.float32), 17, axis=-1) > 0.70
        envelope = np.where(material, RADII, 0).max(axis=-1)
        # The polar origin and inner material fraction screen core turns.
        envelope[envelope < 1300] = 0
        outer[region] = np.where(envelope > 0, envelope, np.nan)
        nearby = peak & (abs(RADII - envelope[..., None]) <= 180)
        ordered = np.where(nearby, RADII, 0)
        for i in range(8):
            radius = ordered.max(axis=-1)
            cols = np.maximum(0, radius - RADII[0])
            strength = np.take_along_axis(contrast, cols[..., None], axis=-1)[..., 0]
            layers[i, region] = np.where(radius > 0, radius, np.nan)
            strengths[i, region] = np.where(radius > 0, strength, 0)
            ordered[RADII >= (radius - 5)[..., None]] = 0
        for i, fraction in enumerate((0.8, 0.7, 0.6, 0.5), 8):
            distance = abs(RADII - envelope[..., None] * fraction)
            height = np.where(peak & (distance <= 35), contrast - 0.32 * distance, -np.inf)
            cols = height.argmax(axis=-1)[..., None]
            found = np.isfinite(height.max(axis=-1)) & (envelope > 0)
            layers[i, region] = np.where(found, RADII[cols[..., 0]], np.nan)
            strengths[i, region] = np.where(found, np.take_along_axis(contrast, cols, axis=-1)[..., 0], 0)
        # Where a rind is separated by an air band, inspect the brighter
        # material immediately inside each sustained low-intensity interval.
        dark = uniform_filter1d((signal <= 61).astype(np.float32), 7, axis=-1) >= 0.85
        dark_end = dark & ~np.roll(dark, 1, axis=-1)
        # Require substantial material just outside the dark run to avoid
        # treating the exterior of the scan as a subsurface gap.
        exterior_material = maximum_filter1d(signal, 43, axis=-1, origin=-21) > 94
        gap_edge = dark_end & exterior_material
        z_rows, angle_cols, edges = np.nonzero(
            gap_edge & (RADII <= (envelope - 6)[..., None])
            & (RADII >= np.maximum(1000, envelope - 380)[..., None])
        )
        gap_ranks = np.zeros(ct.shape[:2], np.int8)
        recent = np.full(ct.shape[:2], len(RADII) + 100)
        for row, col, edge in zip(z_rows[::-1], angle_cols[::-1], edges[::-1]):
            rank = gap_ranks[row, col]
            if rank >= 3 or recent[row, col] - edge < 12:
                continue
            candidates = np.flatnonzero(peak[row, col, edge - 13:edge - 2])
            if not len(candidates):
                continue
            ridge = edge - 13 + candidates[-1]
            layers[12 + rank, start + row, col] = RADII[ridge]
            strengths[12 + rank, start + row, col] = contrast[row, col, ridge]
            recent[row, col] = edge
            gap_ranks[row, col] += 1
        # Find the outer face of sustained textured bulk, independently of
        # the thin exterior line and any air band between them.
        bulk = uniform_filter1d((signal >= 75).astype(np.float32), 53,
                               axis=-1, origin=25) >= 0.66
        edge = np.where(bulk, RADII, 0).max(axis=-1)
        bulk_edge[region] = edge
        viable = peak & (RADII <= edge[..., None] + 7) & (RADII >= edge[..., None] - 22)
        # A ridge within homogeneous exterior material is weak evidence.
        # Weight radial proximity to the bulk entry while requiring contrast.
        for i in (15, 16):
            priority = np.where(viable, contrast * 0.2 - abs(RADII - edge[..., None]), -np.inf)
            cols = priority.argmax(axis=-1)[..., None]
            found = np.isfinite(priority.max(axis=-1)) & (edge > 1300)
            layers[i, region] = np.where(found, RADII[cols[..., 0]], np.nan)
            strengths[i, region] = np.where(found, np.take_along_axis(contrast, cols, axis=-1)[..., 0], 0)
            viable &= RADII <= (RADII[cols] - 6)
    # A spatially stabilized bulk interface supplies search seeds for deeper
    # sheets. Keep only a measured peak within each narrow radial window.
    valid_bulk = bulk_edge > 1300
    smooth = lambda values: gaussian_filter(values, (1.0, 1.0), mode=("nearest", "wrap"))
    weight = smooth(valid_bulk.astype(np.float32))
    reference = smooth(np.where(valid_bulk, bulk_edge, 0)) / np.maximum(weight, 1e-6)
    rounds = np.arange(-5, 6)
    for start in range(0, len(sections), 8):
        region = slice(start, start + 8)
        _, contrast, peak = ridge_profiles(sections[region])
        for i, depth in enumerate(depths, len(names) - len(depths)):
            target = np.rint(reference[region] - depth).astype(int)
            cols = np.clip(target[..., None] + rounds - RADII[0], 0, len(RADII) - 1)
            eligible = np.take_along_axis(peak, cols, axis=-1)
            evidence = np.take_along_axis(contrast, cols, axis=-1)
            priority = np.where(eligible, 0.25 * evidence - abs(rounds), -np.inf)
            best = priority.argmax(axis=-1)[..., None]
            found = (weight[region] >= 0.9) & (target >= 1300) & eligible.any(axis=-1)
            found &= target >= 0.55 * outer[region]
            layers[i, region] = np.where(found, RADII[np.take_along_axis(cols, best, axis=-1)[..., 0]], np.nan)
            strengths[i, region] = np.where(found, np.take_along_axis(evidence, best, axis=-1)[..., 0], 0)
    return names, layers, strengths, outer


def adjacent_surfaces(sections, reference):
    """Count up to two isolated ridge centers along each side of the anchor."""
    shape = reference.shape
    layers = np.full((len(WRAPS), *shape), np.nan, np.float32)
    strengths = np.zeros_like(layers)
    for start in range(0, len(sections), 8):
        region = slice(start, start + 8)
        _, contrast, peak = ridge_profiles(sections[region])
        for row, col in zip(*np.nonzero(np.isfinite(reference[region]))):
            hot = np.flatnonzero(peak[row, col]) + RADII[0]
            anchor = reference[start + row, col]
            if not len(hot):
                continue
            closest = np.argmin(abs(hot - anchor))
            # The anchor need not be the local brightness maximum.
            if abs(hot[closest] - anchor) <= 3.0:
                anchor = hot[closest]
            for direction in (-1, 1):
                ordered = hot[direction * (hot - anchor) >= 5][::direction]
                previous = anchor
                for order, radius in enumerate(ordered, 1):
                    if abs(radius - previous) < 5 or abs(radius - anchor) > 90:
                        break
                    idx = WRAPS.index(direction * order)
                    layers[idx, start + row, col] = radius
                    strengths[idx, start + row, col] = contrast[row, col, radius - RADII[0]]
                    previous = radius
                    if order == 2:
                        break
    return layers, strengths


def chart_components(radius, strength, z, pitch, *, residual_limit=5.5):
    """Measure connected native cells after filtering ridge and normal drift."""
    from scipy import ndimage as ndi
    from pipeline.geometry import unit

    # Move the polar seam away from the anchor. Lower components that cross
    # the seam are conservatively split by this single chart cut.
    seam = 180
    radius, strength = (np.roll(v, -seam, axis=1) for v in (radius, strength))
    valid = np.isfinite(radius)
    angle = np.roll(ANGLES, -seam)
    smooth = ndi.gaussian_filter(np.where(valid, radius, 0), (1.15, 1.15), mode="nearest")
    weight = ndi.gaussian_filter(valid.astype(np.float32), (1.15, 1.15), mode="nearest")
    smooth /= np.maximum(weight, 1e-6)
    xy = polar_xy(angle, smooth.T).transpose(1, 0, 2)
    # polar_xy broadcasts its trailing radial dimension over Z.
    grid = np.concatenate((xy, np.broadcast_to(z[:, None, None], (*radius.shape, 1))), axis=-1)
    normal = unit(np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0)))
    radial = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    incidence = abs((normal[..., :2] * radial).sum(axis=-1))
    residual = abs(radius - smooth) * incidence
    clean = valid & (residual <= residual_limit) & (weight >= 0.8) & (incidence >= 0.55)
    clean &= abs(normal[..., 2]) <= 0.55
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    ah = np.linalg.norm(b - a, axis=-1) * pitch
    bh = np.linalg.norm(d - c, axis=-1) * pitch
    av = np.linalg.norm(c - a, axis=-1) * pitch
    bv = np.linalg.norm(d - b, axis=-1) * pitch
    surface = 0.5 * pitch**2 * (
        np.linalg.norm(np.cross(b - a, c - a), axis=-1)
        + np.linalg.norm(np.cross(c - d, b - d), axis=-1)
    )
    n = normal[:-1, :-1]
    dot = np.minimum.reduce([(n * other).sum(axis=-1) for other in
                             (normal[:-1, 1:], normal[1:, :-1], normal[1:, 1:])])
    cells = clean[:-1, :-1] & clean[:-1, 1:] & clean[1:, :-1] & clean[1:, 1:]
    cells &= dot >= np.cos(np.deg2rad(15))
    cells &= (ah < 0.90) & (bh < 0.90) & (av < 0.48) & (bv < 0.48)
    labels, num = ndi.label(cells)
    results = []
    if not num:
        return results
    areas = np.bincount(labels.ravel(), weights=surface.ravel())
    for label in np.argsort(areas[1:])[::-1][:12] + 1:
        if areas[label] < 1.0:
            break
        region = labels == label
        i, j = np.nonzero(region)
        node = np.zeros_like(valid)
        for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1)):
            node[i + di, j + dj] = True
        vertices = grid[node].copy()
        vertices[:, :2] = CENTER + radial[np.nonzero(node)[1]] * radius[node, None]
        normals = normal[node]
        drift = np.rad2deg(np.arccos(np.clip(dot[region], -1, 1)))
        residual_p90 = float(np.percentile(residual[node], 90))
        drift_p90 = float(np.percentile(drift, 90))
        width = float(np.max(np.sum(np.where(region, (ah + bh) / 2, 0), axis=1)))
        height = float(np.max(np.sum(np.where(region, (av + bv) / 2, 0), axis=0)))
        results.append(dict(
            area_mm2=float(areas[label]), width_mm=width, height_mm=height,
            z_range=[int(z[i.min()]), int(z[i.max() + 1])],
            angle_range=[int((seam + j.min()) % 360), int((seam + j.max() + 1) % 360)],
            cells=int(len(i)), median_radius_vox=float(np.median(radius[node])),
            median_radial_contrast=float(np.median(strength[node])),
            normal_drift_p90_deg=drift_p90, radial_fit_residual_p90_vox=residual_p90,
            flatness_score=100.0 * np.exp(-drift_p90 / 20 - residual_p90 / 8),
            vertices=vertices, normals=normals, z=z, mask=region,
        ))
    return results
