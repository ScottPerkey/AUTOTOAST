"""Rank PHerc1667 slabs by distributed native ridge and wrap evidence."""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter
import urllib.request

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import ndimage as ndi

from pipeline.common import AIR_GAP_RIDGE_MAX, atomic_json
from pipeline.ct import SOURCE, NativeCT
from pipeline.geometry import scout_profile
from pipeline.profiles import ROOT, resolve_profile

NATIVE_VOXEL_UM = resolve_profile()["voxel_um"]
CUBE = int(np.ceil(16_000 / NATIVE_VOXEL_UM))
COHERENCE = 0.80
MIN_VOLUMETRIC_RIDGE_DENSITY = 0.05
MIN_SEPARATION = 4.5
MIN_ALIGNMENT = 0.90
MIN_RADIAL_FRACTION = 0.48
MAX_RADIAL_FRACTION = 0.94
PYRAMID_SCALE = 32
TRACK_OFFSETS = [(0, 0), *[p for p in product((-12, 0, 12), repeat=2) if p != (0, 0)]]


def pyramid(cache, offline):
    remote = NativeCT(offline=offline)
    base = remote.url.rsplit("/", 1)[0]
    bundle = cache / "pyramid_metadata.json"
    if offline:
        metadata = json.loads(bundle.read_text())
    else:
        def read_json(url):
            with urllib.request.urlopen(url, timeout=20) as response:
                return json.load(response)

        attrs = read_json(base + "/.zattrs")["multiscales"][0]
        for entry in attrs["datasets"]:
            if entry["coordinateTransformations"] == [
                dict(scale=[PYRAMID_SCALE] * 3, type="scale")
            ]:
                level = entry["path"]
                break
        else:
            raise ValueError("No isotropic 32× scouting level in Zarr metadata")
        if [axis["name"] for axis in attrs["axes"]] != ["z", "y", "x"]:
            raise ValueError("Expected ZYX pyramid axes")
        if json.loads(remote.request(".zarray")) != remote.meta:
            raise ValueError("Live Zarr level 0 differs from the pinned source")
        metadata = dict(level=level, scale=PYRAMID_SCALE,
                        array=read_json(f"{base}/{level}/.zarray"))
        atomic_json(bundle, metadata)
    array = metadata["array"]
    if (metadata["scale"] != PYRAMID_SCALE or array["dtype"] != "|u1"
            or array["compressor"] is not None or array["filters"] is not None
            or array["order"] != "C" or array["zarr_format"] != 2):
        raise ValueError("Unsupported PHerc1667 scouting pyramid encoding")
    source = SOURCE.rsplit("/", 1)[0] + "/" + metadata["level"]
    return NativeCT(offline, cache / "pyramid", source=source, metadata=array)


def footprint(reader, z):
    """Estimate the scroll center and directional outside radius in a coarse slab."""
    width, height, depth = reader.shape[::-1]
    mid = min(int(z // PYRAMID_SCALE), depth - 1)
    slab = reader.read((0, 0, max(0, mid - 1)), (width, height, min(depth, mid + 2)))
    yy, xx = np.nonzero(np.any(slab > 0, axis=0))
    if len(xx) == 0:
        return None
    xy = np.column_stack((xx, yy)) * PYRAMID_SCALE
    center = np.median(xy, axis=0)
    delta = xy - center
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    radius = np.linalg.norm(delta, axis=1)
    return center, angles, radius


def annulus(xy, section):
    center, angles, radius = section
    radial = xy - center
    length = np.linalg.norm(radial)
    angle = np.arctan2(radial[1], radial[0])
    nearby = radius[np.cos(angles - angle) >= np.cos(np.pi / 12)]
    if length == 0 or not len(nearby):
        return None
    fraction = length / np.percentile(nearby, 98)
    return radial / length if MIN_RADIAL_FRACTION <= fraction <= MAX_RADIAL_FRACTION else None


def slab_plan(xyz, radial):
    normal = np.r_[radial, 0.0][::-1]
    tangent = np.r_[-radial[1], radial[0], 0.0][::-1]
    vertical = np.array([1, 0, 0])
    centers = np.array([xyz[::-1] + u * tangent + v * vertical for u, v in TRACK_OFFSETS])
    offsets = np.arange(-32, 32.5, 0.5)
    lines = centers[:, None, :] + offsets[None, :, None] * normal
    low = np.floor(lines.min(axis=(0, 1))).astype(int) - 6
    high = np.ceil(lines.max(axis=(0, 1))).astype(int) + 7
    return (low[::-1], high[::-1]), (centers - low, lines - low, normal)


def probe(ct, centers, lines, normal, *, bright_only=False, center_tolerance=24):
    """Match the center ridge's local tangent prediction on nearby profiles."""
    ct = ct.astype(np.float32)
    tracks = []
    for center, line in zip(centers, lines):
        points, normals, coherence = scout_profile(ct, line)
        distances = (points - center) @ normal
        aligned = np.abs(normals @ normal) >= MIN_ALIGNMENT
        # Collapse duplicate detections of the same subvoxel maximum before
        # measuring its nearest competing ridge on either side.
        keep = []
        for index in np.flatnonzero(aligned)[np.argsort(coherence[aligned])[::-1]]:
            if all(abs(distances[index] - distances[j]) >= 1.5 for j in keep):
                keep.append(index)
        keep = np.asarray(keep, dtype=int)
        positions = distances[keep]
        gaps = np.abs(positions[:, None] - positions)
        np.fill_diagonal(gaps, np.inf)
        separation = gaps.min(axis=1, initial=np.inf) * np.abs(normals[keep] @ normal)
        # An isolated maximum gives no evidence about inter-wrap separation.
        clean = ((separation >= MIN_SEPARATION) & np.isfinite(separation)
                 & (np.abs(positions) <= 24))
        if bright_only:
            bright = np.maximum.reduce([
                ndi.map_coordinates(ct, (points[keep] + offset * normals[keep]).T,
                                    order=1, prefilter=False)
                for offset in (-1, 0, 1)
            ]) > AIR_GAP_RIDGE_MAX
            clean &= bright
        tracks.append((positions[clean], coherence[keep][clean], separation[clean],
                       normals[keep][clean]))
    best = (0, 0.0, 0.0)
    center_positions, center_coherence, center_gaps, center_normals = tracks[0]
    for loc, coherence, gap, direction in zip(
        center_positions, center_coherence, center_gaps, center_normals
    ):
        if abs(loc) > center_tolerance:
            continue
        matches = [(coherence, gap)]
        for center, (positions, coherences, gaps, normals) in zip(centers[1:], tracks[1:]):
            if len(positions):
                predicted = loc - ((center - centers[0]) @ direction) / (normal @ direction)
                nearest = np.argmin(abs(positions - predicted))
                if (abs(positions[nearest] - predicted) <= 2
                        and abs(normals[nearest] @ direction) >= MIN_ALIGNMENT):
                    matches.append((coherences[nearest], gaps[nearest]))
        qualified = sum(hit >= COHERENCE for hit, _ in matches)
        best = max(best, (qualified, float(np.mean([m[0] for m in matches])),
                          float(np.median([m[1] for m in matches]))))
    return best


def rank(reader, coarse, *, z_bounds, step, size_xyz=(CUBE,) * 3, bright_only=False):
    """Share probes between overlapping slabs and score each depth plane."""
    width, height, _ = reader.shape[::-1]
    sx, sy, sz = size_xyz
    z0, z1 = z_bounds
    z_sites = range(z0 + step // 2, z1, step)
    plans = {}
    for z in z_sites:
        section = footprint(coarse, z)
        if section is None:
            continue
        keys, bounds, profiles = [], [], []
        for x, y in product(range(step // 2, width, step), range(step // 2, height, step)):
            if min(x, y, width - x, height - y) < 64:
                continue
            radial = annulus(np.array([x, y]), section)
            if radial is not None:
                slab, profile = slab_plan(np.array([x, y, z]), radial)
                keys.append((x, y))
                bounds.append(slab)
                profiles.append(profile)
        plans[z] = keys, bounds, profiles
    if not reader.offline:
        # Fetch sparse probe chunks together through the existing persistent
        # pool. This also avoids checkpointing the manifest once per plane.
        reader.prewarm([slab for _, bounds, _ in plans.values() for slab in bounds])

    sites = {}
    for z, (keys, bounds, profiles) in plans.items():
        points = {}
        for start in range(0, len(keys), 64):
            batch = slice(start, start + 64)
            for key, ct, profile in zip(keys[batch], reader.read_many(bounds[batch]), profiles[batch]):
                points[key] = probe(ct, *profile, bright_only=bright_only)
        sites[z] = points
        print(f"Scout Z={z}: {len(points)} native slabs", flush=True)
    results = []
    for z, points in sites.items():
        low_z = min(max(z - sz // 2, z0), z1 - sz)
        for x, y in points:
            low_x = min(max(x - sx // 2, 0), width - sx)
            low_y = min(max(y - sy // 2, 0), height - sy)
            layers = [
                [metric for (px, py), metric in plane.items()
                 if low_x <= px < low_x + sx and low_y <= py < low_y + sy]
                for pz, plane in sites.items() if low_z <= pz < low_z + sz
            ]
            if len(layers) < 3 or any(len(layer) < 3 for layer in layers):
                continue
            metrics = np.asarray([metric for layer in layers for metric in layer])
            fractions = [float(np.mean([m[0] / 9 for m in layer])) for layer in layers]
            observed = metrics[:, 1] > 0
            results.append(dict(
                low_xyz=[low_x, low_y, low_z],
                high_xyz=[low_x + sx, low_y + sy, low_z + sz],
                native_slabs=len(metrics), depth_planes=len(layers),
                coherence_qualified_continuity=float(metrics[:, 0].mean() / 9),
                weakest_plane_continuity=min(fractions),
                mean_ridge_coherence=float(metrics[observed, 1].mean()) if observed.any() else 0,
                median_separation_voxels=float(np.median(metrics[observed, 2])) if observed.any() else 0,
            ))
    unique = {tuple(item["low_xyz"]): item for item in results}
    return sorted(unique.values(), key=lambda item: (
        item["coherence_qualified_continuity"], item["weakest_plane_continuity"],
        item["mean_ridge_coherence"], item["median_separation_voxels"],
    ), reverse=True)


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--z-bounds", nargs=2, type=int)
    parser.add_argument("--probe-step", type=int, default=1536, help="Native voxel lattice spacing")
    parser.add_argument("--size-mm", nargs=3, type=float, default=(16, 16, 16),
                        metavar=("X", "Y", "Z"))
    parser.add_argument("--min-continuity", type=float, default=MIN_VOLUMETRIC_RIDGE_DENSITY,
                        help=("Minimum volumetric ridge-density estimate from sparse qualified tracks "
                              "(default: %(default)s)"))
    parser.add_argument("--bright-only", action="store_true",
                        help="Require matched ridges to pass the CT brightness threshold")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    reader = NativeCT(offline=args.offline)
    if not all(np.isfinite(mm) and mm > 0 for mm in args.size_mm):
        parser.error("--size-mm requires three positive finite extents")
    size_xyz = tuple(int(np.ceil(mm * 1000 / NATIVE_VOXEL_UM)) for mm in args.size_mm)
    sx, sy, sz = size_xyz
    bounds = args.z_bounds or [64, int(reader.shape[0]) - 64]
    if (sx > reader.shape[2] or sy > reader.shape[1]
            or not 64 <= bounds[0] <= bounds[1] - sz
            or bounds[1] > reader.shape[0] - 64):
        parser.error("The requested slab and its Z halo must fit within the source bounds")
    if not 64 <= args.probe_step <= sz // 3:
        parser.error("Probe step must leave at least three sample planes per slab")
    if not 0 <= args.min_continuity <= 1:
        parser.error("--min-continuity must be between 0 and 1")
    coarse = pyramid(ROOT / "ct_cache" / "scout", args.offline)
    try:
        candidates = rank(reader, coarse, z_bounds=bounds, step=args.probe_step,
                          size_xyz=size_xyz, bright_only=args.bright_only)
    finally:
        coarse.close()
        reader.close()
    best = candidates[0] if candidates else None
    selected = next((item for item in candidates
                     if item["mean_ridge_coherence"] >= COHERENCE
                     and item["weakest_plane_continuity"] > 0
                     and item["coherence_qualified_continuity"] >= args.min_continuity), None)
    elapsed = perf_counter() - start
    roi_bytes = reader.roi_bytes_read + coarse.roi_bytes_read
    atomic_json(args.output, dict(
        source=SOURCE, native_voxel_um=NATIVE_VOXEL_UM,
        **(dict(cube_voxels=sx, cube_mm=sx * NATIVE_VOXEL_UM / 1000)
           if sx == sy == sz else {}),
        slab_voxels_xyz=size_xyz,
        slab_mm_xyz=[n * NATIVE_VOXEL_UM / 1000 for n in size_xyz],
        min_continuity=args.min_continuity,
        bright_ridge_threshold=AIR_GAP_RIDGE_MAX if args.bright_only else None,
        wall_seconds=elapsed,
        roi_bytes_read=roi_bytes, megabytes_per_second=roi_bytes / 1e6 / elapsed,
        native_chunks_downloaded=reader.downloaded,
        z_bounds=bounds, probe_step=args.probe_step, pyramid_scale=PYRAMID_SCALE,
        radial_fraction_bounds=[MIN_RADIAL_FRACTION, MAX_RADIAL_FRACTION],
        min_ridge_coherence=COHERENCE,
        min_inter_wrap_separation_voxels=MIN_SEPARATION,
        selected=selected, candidates=candidates,
    ))
    print(json.dumps(selected or best, default=int), flush=True)
    if selected is None:
        raise SystemExit("No scouted slab passed the ridge-continuity and coherence gates")


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["pherc0813"]:
        from tools.scout_pherc0813 import main as scout_0813

        scout_0813(sys.argv[2:])
    else:
        main()
