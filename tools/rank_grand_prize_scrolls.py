"""Rank Grand Prize scrolls by native CT ridge evidence in two stages."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.parse import quote
from xml.etree import ElementTree

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy import ndimage as ndi
from urllib3.util.retry import Retry

from pipeline.common import atomic_json
from pipeline.profiles import ROOT

BUCKET = "vesuvius-challenge-open-data"
ENDPOINT = f"https://{BUCKET}.s3.amazonaws.com"
SCROLLS = tuple("PHerc" + n for n in (
    "0125", "0191", "0211", "0257", "0268", "0358", "0800",
    "0813", "0826", "1203", "1218", "1447", "1545",
))
HEIGHTS = (0.15, 0.32, 0.50, 0.68, 0.85)
RADII = (0.30, 0.51, 0.72, 0.92)
AZIMUTHS = 4
PROBE_SIZE = 128
COHERENCE = 0.72
ALIGNMENT = 0.90
SEPARATION = 4.5
MIN_RADIAL_ALIGNMENT = 0.35
HALO_Z = 5
DENSE_PITCH = 4.0
DOWNLOADERS = 64
PROBE_WORKERS = 8
UINT8 = np.dtype("uint8")


class Bucket:
    """Unsigned Zarr v2 reader for the raw, C-order CT pyramid."""

    def __enter__(self):
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(
            pool_connections=DOWNLOADERS, pool_maxsize=DOWNLOADERS, pool_block=True,
            max_retries=Retry(total=5, backoff_factor=0.5,
                              status_forcelist=(429, 500, 502, 503, 504)),
        ))
        self.workers = ThreadPoolExecutor(max_workers=DOWNLOADERS)
        return self

    def __exit__(self, *_):
        self.workers.shutdown()
        self.session.close()

    def get(self, key, **kwargs):
        url = f"{ENDPOINT}/{quote(key, safe='/')}"
        return self.session.get(url, timeout=(10, 60), **kwargs)

    def metadata(self, key):
        with self.get(key) as response:
            response.raise_for_status()
            return response.json()

    def prefixes(self, prefix):
        params = {"list-type": "2", "delimiter": "/", "prefix": prefix}
        while True:
            with self.get("", params=params) as response:
                response.raise_for_status()
                listing = ElementTree.fromstring(response.content)
            yield from (p.text for p in listing.findall("{*}CommonPrefixes/{*}Prefix"))
            token = listing.findtext("{*}NextContinuationToken")
            if token is None:
                return
            params["continuation-token"] = token

    def read(self, array, low, high):
        """Read a half-open ZYX box, requesting only intersecting Z planes."""
        low, high = np.asarray(low), np.asarray(high)
        if np.any(low < 0) or np.any(high > array.shape) or np.any(low >= high):
            raise ValueError(f"Invalid CT bounds for {array.path}: {low} .. {high}")
        chunks = np.asarray(array.chunks)
        result = np.full(high - low, array.fill, dtype=UINT8)
        ranges = [range(a // c, (b - 1) // c + 1) for a, b, c in zip(low, high, chunks)]
        plane_bytes = math.prod(array.chunks[1:])

        def copy(index):
            origin = np.asarray(index) * chunks
            left, right = np.maximum(low, origin), np.minimum(high, origin + chunks)
            start, stop = (left[0] - origin[0]) * plane_bytes, (right[0] - origin[0]) * plane_bytes
            key = array.path + "/" + array.separator.join(map(str, index))
            with self.get(key, headers={"Range": f"bytes={start}-{stop - 1}"}) as response:
                if response.status_code == 404:
                    return
                response.raise_for_status()
                if response.status_code == 206:
                    expected = f"bytes {start}-{stop - 1}/{math.prod(array.chunks)}"
                    if response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Unexpected Content-Range for {key}")
                    raw = response.content
                elif response.status_code == 200 and len(response.content) == math.prod(array.chunks):
                    raw = response.content[start:stop]
                else:
                    raise ValueError(f"Expected raw Zarr bytes for {key}")
            if len(raw) != stop - start:
                raise ValueError(f"Truncated Zarr chunk range for {key}")
            block = np.frombuffer(raw, UINT8).reshape(-1, *array.chunks[1:])
            dst = tuple(slice(a, b) for a, b in zip(left - low, right - low))
            src_yx = tuple(slice(a, b) for a, b in zip(left[1:] - origin[1:], right[1:] - origin[1:]))
            result[dst] = block[(slice(None), *src_yx)]

        # Every task writes a separate chunk intersection.
        list(self.workers.map(copy, product(*ranges)))
        return result


@dataclass(frozen=True)
class Array:
    path: str
    shape: tuple
    chunks: tuple
    fill: int
    separator: str

    @classmethod
    def open(cls, bucket, path):
        meta = bucket.metadata(f"{path}/.zarray")
        if (meta["zarr_format"] != 2 or np.dtype(meta["dtype"]) != UINT8
                or meta["order"] != "C" or meta["filters"] or meta["compressor"]
                or len(meta["shape"]) != 3 or len(meta["chunks"]) != 3):
            raise ValueError(f"Unsupported CT Zarr encoding at {path}")
        return cls(path, tuple(meta["shape"]), tuple(meta["chunks"]),
                   meta["fill_value"] or 0, meta.get("dimension_separator", "."))


@dataclass(frozen=True)
class Volume:
    path: str
    voxel_um: float
    spacing_source: str
    native: Array
    pyramid: Array
    scale: float
    offset: np.ndarray


def transform(*groups):
    """Compose per-dataset and common NGFF transforms in their listed order."""
    scale, offset = np.ones(3), np.zeros(3)
    for group in groups:
        for item in group.get("coordinateTransformations", ()):
            kind = item["type"]
            value = np.asarray(item[kind], dtype=float) if kind != "identity" else None
            if kind == "scale":
                scale *= value
                offset *= value
            elif kind == "translation":
                offset += value
            elif kind != "identity":
                raise ValueError(f"Unsupported NGFF transform {kind}")
    return scale, offset


def inspect_volume(bucket, path):
    group = bucket.metadata(f"{path}/.zattrs")["multiscales"][0]
    axes = group["axes"]
    if [a if isinstance(a, str) else a["name"] for a in axes] != ["z", "y", "x"]:
        raise ValueError(f"Expected ZYX axes in {path}")
    datasets = {str(d["path"]): d for d in group["datasets"]}
    native = Array.open(bucket, f"{path}/0")
    native_scale, native_offset = transform(datasets["0"], group)
    unit_um = {"micrometer": 1, "micrometre": 1, "um": 1, "µm": 1,
               "nanometer": 0.001, "nanometre": 0.001,
               "millimeter": 1000, "millimetre": 1000, "meter": 1e6, "metre": 1e6}
    units = [a.get("unit") if isinstance(a, dict) else None for a in axes]
    if all(unit in unit_um for unit in units):
        spacing = native_scale * [unit_um[unit] for unit in units]
        if not np.allclose(spacing, spacing[0]) or not spacing[0] > 0:
            raise ValueError(f"Expected positive isotropic voxel spacing in {path}")
        voxel_um, spacing_source = float(spacing[0]), ".zattrs NGFF scale and units"
    elif any(unit is not None for unit in units):
        raise ValueError(f"Unsupported NGFF axis units {units} in {path}")
    else:
        # These public stores encode relative NGFF scales and put the
        # acquisition's calibrated pitch in the volume name.
        pitch = re.search(r"-(\d+(?:\.\d+)?)um-", path.rsplit("/", 1)[-1])
        if pitch is None or not float(pitch[1]) > 0:
            raise ValueError(f"No calibrated voxel pitch in {path}")
        voxel_um, spacing_source = float(pitch[1]), "masked volume name (unitless .zattrs)"

    levels = []
    for level, dataset in datasets.items():
        scale, offset = transform(dataset, group)
        relative = scale / native_scale
        if level != "0" and relative[0] > 1 and np.allclose(relative, relative[0]):
            levels.append((level, float(relative[0]), (offset - native_offset) / native_scale))
    # Prefer the actual 32× transform. A renamed level 5 or the nearest
    # genuine downsampling remains usable in the same native coordinates.
    levels.sort(key=lambda item: (abs(math.log2(item[1] / 32)), item[0] != "5", -item[1]))
    for level, scale, offset in levels:
        try:
            pyramid = Array.open(bucket, f"{path}/{level}")
        except requests.HTTPError as error:
            if error.response.status_code != 404:
                raise
        else:
            return Volume(path, voxel_um, spacing_source, native, pyramid, scale, offset)
    raise ValueError(f"No usable scouting pyramid in {path}")


def resolve_volume(bucket, scan):
    paths = sorted(p.rstrip("/") for p in bucket.prefixes(f"{scan}/volumes/")
                   if p.endswith("-masked.zarr/"))
    if not paths:
        raise FileNotFoundError(f"No masked Zarr volume for {scan}")
    volumes = [inspect_volume(bucket, path) for path in paths]
    selected = max(volumes, key=lambda v: (v.native.shape[0] * v.voxel_um, -v.voxel_um, v.path))
    return selected, paths


@dataclass(frozen=True)
class Section:
    z: int
    center: np.ndarray
    radii: np.ndarray
    low: np.ndarray
    high: np.ndarray

    def radius_at(self, angle):
        indices = angle * len(self.radii) / (2 * np.pi)
        return np.interp(indices, np.arange(len(self.radii)), self.radii, period=len(self.radii))


def directions(angle):
    return np.stack((np.sin(angle), np.cos(angle)), axis=-1)


def footprint(bucket, volume, fraction):
    z = round(fraction * (volume.native.shape[0] - 1))
    depth, height, width = volume.pyramid.shape
    mid = int(np.clip(round((z - volume.offset[0]) / volume.scale), 0, depth - 1))
    ct = bucket.read(volume.pyramid, (max(0, mid - 1), 0, 0),
                     (min(depth, mid + 2), height, width))
    support = np.any(ct != volume.pyramid.fill, axis=0)
    labels, count = ndi.label(support, structure=np.ones((3, 3)))
    if not count:
        raise ValueError(f"No scroll footprint at Z={z} in {volume.path}")
    sizes = np.bincount(labels.ravel())
    largest = labels == (np.argmax(sizes[1:]) + 1)
    # The filled footprint keeps hollow cores from displacing the axis.
    filled = ndi.binary_fill_holes(largest)
    center = np.asarray(ndi.center_of_mass(filled))
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    xy = np.argwhere(support)
    radius = int(np.ceil(np.linalg.norm(xy - center, axis=1).max())) + 1
    steps = np.arange(0, radius + 0.25, 0.25)
    rays = center + directions(angles)[:, None, :] * steps[None, :, None]
    on_scroll = ndi.map_coordinates(filled, rays.transpose(2, 0, 1), order=0, prefilter=False)
    radii = np.where(on_scroll, steps, 0).max(axis=1)
    if np.any(radii == 0):
        raise ValueError(f"Cannot establish a radial envelope at Z={z} in {volume.path}")

    # Keep all masked material inside the dense crop, including detached
    # fragments. Pad beyond the neighboring coarse planes' support.
    margin = 2 * volume.scale
    low = np.floor(xy.min(axis=0) * volume.scale + volume.offset[1:] - margin)
    high = np.ceil(xy.max(axis=0) * volume.scale + volume.offset[1:] + margin) + 1
    return Section(z, center * volume.scale + volume.offset[1:], radii * volume.scale,
                   np.maximum(low, 0).astype(int),
                   np.minimum(high, volume.native.shape[1:]).astype(int))


def profile_ridges(image, origins, vectors, distances):
    """Detect and localize bright CT crests independently of the clean gates."""
    coords = origins[:, None, :] + vectors[:, None, :] * distances[None, :, None]
    samples = ndi.map_coordinates(image, coords.transpose(2, 0, 1), order=1,
                                  prefilter=False, output=np.float32)
    if not len(distances) >= 7:
        raise ValueError("A ridge profile requires at least seven samples")
    smooth = ndi.gaussian_filter1d(samples, 0.65, axis=1)
    left, middle, right = smooth[:, 2:-4], smooth[:, 3:-3], smooth[:, 4:-2]
    curvature = 2 * middle - left - right
    prominence = middle - np.maximum(
        np.minimum(smooth[:, :-6], smooth[:, 1:-5]),
        np.minimum(smooth[:, 5:-1], smooth[:, 6:]),
    )
    crest = ((middle >= left) & (middle > right) & (curvature > 0.35) & (prominence >= 2)
             & (samples[:, :-6] > 0) & (samples[:, 6:] > 0))
    ray, col = np.nonzero(crest)
    shift = (right[ray, col] - left[ray, col]) / (2 * curvature[ray, col])
    radius = distances[col + 3] + shift
    locations = origins[ray] + vectors[ray] * radius[:, None]
    return ray, radius, locations


def tensor_metrics(slab, points):
    """Measure 3D coherence and sign-invariant local normal consistency.

    Average gradient outer products with a 5-sample binomial kernel for
    the local normal and a wider Gaussian for the neighborhood direction.
    Evaluate the principal directions at the subvoxel ridge positions.
    """
    coherence = np.empty(len(points), np.float32)
    alignment = np.empty_like(coherence)
    normals = np.empty((len(points), 3), np.float32)
    if not len(points):
        return coherence, alignment, normals

    tile_size, halo = 256, 8
    grid_width = math.ceil(slab.shape[2] / tile_size)
    tiles = np.floor(points / tile_size).astype(int)
    keys = tiles[:, 0] * grid_width + tiles[:, 1]
    order = np.argsort(keys, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(keys[order])) + 1)
    short_z = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16
    long_z = np.exp(-0.5 * (np.arange(-4, 5) / 2) ** 2).astype(np.float32)
    long_z /= long_z.sum()

    for ix in groups:
        yx = tiles[ix[0]] * tile_size
        low = np.maximum(yx - halo, 0)
        high = yx + tile_size + halo
        ct = slab[:, low[0]:high[0], low[1]:high[1]].astype(np.float32)
        grad = [ct[2:] - ct[:-2],
                ndi.correlate1d(ct[1:-1], [-1, 0, 1], axis=1),
                ndi.correlate1d(ct[1:-1], [-1, 0, 1], axis=2)]
        local = np.empty((len(ix), 3, 3), np.float32)
        nearby = np.empty_like(local)
        coords = (points[ix] - low).T
        for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)):
            cross = grad[i] * grad[j]
            fine = np.einsum("z,zyx->yx", short_z, cross[2:7])
            fine = ndi.correlate1d(ndi.correlate1d(fine, short_z, axis=0), short_z, axis=1)
            broad = ndi.gaussian_filter(np.einsum("z,zyx->yx", long_z, cross), 2, radius=6)
            local[:, i, j] = local[:, j, i] = ndi.map_coordinates(
                fine, coords, order=1, prefilter=False)
            nearby[:, i, j] = nearby[:, j, i] = ndi.map_coordinates(
                broad, coords, order=1, prefilter=False)
        eigenvalues, eigenvectors = np.linalg.eigh(local)
        n = eigenvectors[:, :, -1]
        smooth = np.linalg.eigh(nearby)[1][:, :, -1]
        coherence[ix] = eigenvalues[:, -1] / np.maximum(eigenvalues.sum(axis=1), 1e-6)
        alignment[ix] = np.abs(np.einsum("ij,ij->i", n, smooth))
        normals[ix] = n
    return coherence, alignment, normals


def evaluate_profiles(slab, origins, vectors, distances, *, batch=128):
    profiles = []
    for start in range(0, len(origins), batch):
        block = slice(start, start + batch)
        ray, radius, points = profile_ridges(slab[HALO_Z], origins[block], vectors[block],
                                             distances)
        profiles.append((ray + start, radius, points))
    ray, radius, points = (np.concatenate(items) for items in zip(*profiles))
    coherence, alignment, normals = tensor_metrics(slab, points)
    normal_dot = np.einsum("ij,ij->i", normals[:, 1:], vectors[ray])
    radial_dot = np.abs(normal_dot)
    # All detected crests compete for the adjacent wrap gap, including
    # crests that fail coherence or have poorly aligned local normals.
    gap = np.full(len(ray), np.inf)
    adjacent = np.where(np.diff(ray) == 0, np.diff(radius), np.inf)
    gap[1:] = adjacent
    gap[:-1] = np.minimum(gap[:-1], adjacent)
    spacing = np.full(len(ray), np.nan)
    measurable = np.isfinite(gap) & (radial_dot >= MIN_RADIAL_ALIGNMENT)
    spacing[measurable] = gap[measurable] * radial_dot[measurable]
    clean = (coherence >= COHERENCE) & (alignment >= ALIGNMENT) & (spacing >= SEPARATION)
    return ray, radius, points, coherence, alignment, normals, normal_dot, spacing, clean


def summarize(coherence, alignment, spacing, clean, weights=None):
    weight = np.ones(len(clean)) if weights is None else weights
    total = float(weight.sum())
    measured = np.isfinite(spacing)
    return dict(
        ridge_samples=len(clean),
        clean_ridge_samples=int(clean.sum()),
        spacing_measured_samples=int(measured.sum()),
        clean_sheet_fraction=float(weight[clean].sum() / total) if total else None,
        mean_coherence=float(np.average(coherence, weights=weight)) if total else None,
        mean_normal_alignment=float(np.average(alignment, weights=weight)) if total else None,
        median_separation_voxels=float(np.median(spacing[measured])) if measured.any() else None,
    )


def score_probe(cube, direction):
    center = np.full(2, (PROBE_SIZE - 1) / 2)
    tangent = np.array([direction[1], -direction[0]])
    offsets = np.arange(-40, 41, 20)
    origins = center + offsets[:, None] * tangent
    vectors = np.broadcast_to(direction, origins.shape)
    scores = []
    for z in (24, 64, 104):
        slab = cube[z - HALO_Z:z + HALO_Z + 1]
        result = evaluate_profiles(slab, origins, vectors, np.arange(-51, 52))
        _, radius, _, coherence, alignment, _, _, spacing, clean = result
        # The outer profile samples supply context for neighboring gaps.
        core = np.abs(radius) <= 43
        scores.append((coherence[core], alignment[core], spacing[core], clean[core]))
    return summarize(*(np.concatenate(parts) for parts in zip(*scores)))


def coarse_triage(bucket, probe_workers, volume, sections):
    def sample(plan):
        center, angle, direction, radius = plan
        low = np.rint(center - (PROBE_SIZE - 1) / 2).astype(int)
        if np.any(low < 0) or np.any(low + PROBE_SIZE > volume.native.shape):
            raise ValueError(f"Radial probe outside level 0 at {center} in {volume.path}")
        cube = bucket.read(volume.native, low, low + PROBE_SIZE)
        return dict(center_zyx=center.tolist(), angle_degrees=float(np.degrees(angle) % 360),
                    outer_radius_voxels=radius, probe_low_zyx=low.tolist(),
                    **score_probe(cube, direction))

    heights = []
    all_probes = []
    for height_index, (fraction, section) in enumerate(zip(HEIGHTS, sections)):
        offsets = np.arange(AZIMUTHS) + height_index * 0.381966
        plans = []
        for radial_index, radial_fraction in enumerate(RADII):
            angles = 2 * np.pi * (offsets + radial_index / len(RADII)) / AZIMUTHS
            for angle, direction in zip(angles, directions(angles)):
                radius = section.radius_at(angle)
                center = np.r_[section.z, section.center + radial_fraction * radius * direction]
                plans.append((center, angle, direction, radius))
        samples = list(probe_workers.map(sample, plans))
        rows = []
        for radial_index, radial_fraction in enumerate(RADII):
            start = radial_index * AZIMUTHS
            probes = samples[start:start + AZIMUTHS]
            # Equal angular, radial and height weights keep wider or denser
            # portions from drowning out the finer strata. An empty probe
            # contributes zero usable sheet evidence and remains visible.
            rows.append(dict(radial_fraction=radial_fraction, probes=probes,
                             clean_sheet_fraction=float(np.mean([
                                 p["clean_sheet_fraction"] or 0 for p in probes]))))
            all_probes.extend(probes)
        heights.append(dict(z_fraction=fraction, z=section.z, center_yx=section.center.tolist(),
                            outer_radius_voxels=float(np.median(section.radii)),
                            outer_radius_range_voxels=[section.radii.min(), section.radii.max()],
                            strata=rows))
    valid = [p for p in all_probes if p["ridge_samples"]]
    if not valid:
        raise ValueError(f"No native ridge evidence in any radial probe in {volume.path}")
    return dict(
        heights=heights, valid_probes=len(valid), total_probes=len(all_probes),
        clean_sheet_fraction=float(np.mean([row["clean_sheet_fraction"]
                                            for h in heights for row in h["strata"]])),
        mean_coherence=float(np.mean([p["mean_coherence"] for p in valid])),
    )


def winding_segments(ray, radius, points, normals, radial_dot, angles, weights, clean):
    """Follow each crest through adjacent rays, with a cut at azimuth zero.

    The tangent of the measured sheet predicts the next radius. A mutual
    match prevents adjacent windings from merging at a split or a gap.
    """
    n = len(ray)
    if n == 0:
        return {}
    step = 2 * np.pi / len(angles)
    tangent = directions(angles[ray] + np.pi / 2)
    tangential_dot = np.einsum("ij,ij->i", normals[:, 1:], tangent)
    stable = np.abs(radial_dot) >= MIN_RADIAL_ALIGNMENT
    change = np.zeros(n)
    change[stable] = -radius[stable] * step * tangential_dot[stable] / radial_dot[stable]
    stride = 4 * (radius.max() + 10)
    keys = stride * ray + radius
    indices = np.arange(n)

    def match(direction):
        predicted = stride * (ray + direction) + radius + direction * change
        right = np.searchsorted(keys, predicted).clip(0, n - 1)
        left = np.maximum(right - 1, 0)
        nearest = np.where(abs(keys[left] - predicted) < abs(keys[right] - predicted), left, right)
        similar = np.abs(np.einsum("ij,ij->i", normals, normals[nearest])) >= 0.80
        error = np.linalg.norm(points[nearest] - points, axis=1)
        valid = (stable & stable[nearest] & similar & (ray[nearest] == ray + direction)
                 & (abs(keys[nearest] - predicted) <= 2)
                 & (error <= 3 * radius * step + 2))
        return np.where(valid, nearest, indices)

    forward, backward = match(1), match(-1)
    first = np.where(forward[backward] == indices, backward, indices)
    while np.any(first[first] != first):
        first = first[first]
    roots, groups, counts = np.unique(first, return_inverse=True, return_counts=True)
    lengths = np.bincount(groups, weights=weights)
    clean_lengths = np.bincount(groups, weights=weights * clean)
    # Report arcs of at least 5 degrees individually. Short fractured arcs
    # still contribute to the cross-section's numerator and denominator.
    retained = counts >= max(3, math.ceil(len(angles) * 5 / 360))
    last = np.zeros(len(roots), dtype=int)
    np.maximum.at(last, groups, indices)
    segments = []
    for i in np.flatnonzero(retained):
        start, end = roots[i], last[i]
        segments.append(dict(
            start_angle_degrees=float(np.degrees(angles[ray[start]])),
            end_angle_degrees=float(np.degrees(angles[ray[end]])),
            start_radius_voxels=radius[start],
            end_radius_voxels=radius[end],
            samples=counts[i], estimated_arc_length_voxels=lengths[i],
            clean_sheet_fraction=float(clean_lengths[i] / lengths[i]),
        ))
    return dict(
        winding_segments=segments,
        short_fragment_count=int((~retained).sum()),
        short_fragment_arc_length_voxels=float(lengths[~retained].sum()),
        short_fragment_clean_arc_length_voxels=float(clean_lengths[~retained].sum()),
    )


def verify_slab(bucket, volume, fraction, section):
    low = np.r_[section.z - HALO_Z, section.low]
    high = np.r_[section.z + HALO_Z + 1, section.high]
    slab = bucket.read(volume.native, low, high)
    center = section.center - section.low
    # Cover the entire native CT crop on each ray. The zero mask determines
    # the material support, so detached material beyond the main envelope is included.
    corners = np.array(list(product(*[(0, s - 1) for s in slab.shape[1:]])))
    last_radius = int(np.ceil(np.linalg.norm(corners - center, axis=1).max()))
    outer_radius = float(section.radii.max())
    angular_count = max(360, math.ceil(2 * np.pi * outer_radius / DENSE_PITCH))
    angles = np.linspace(0, 2 * np.pi, angular_count, endpoint=False)
    vectors = directions(angles)
    result = evaluate_profiles(slab, np.broadcast_to(center, vectors.shape), vectors,
                               np.arange(-3, last_radius + 4))
    ray, radius, points, coherence, alignment, normals, radial_dot, spacing, clean = result
    keep = radius >= 1
    ray, radius, points, coherence, alignment, normals, radial_dot, spacing, clean = (
        field[keep] for field in result
    )
    if not len(clean):
        raise ValueError(f"No dense ridge evidence at Z={section.z} in {volume.path}")

    # r dtheta is the circumferential projection. Correct to local sheet
    # arc length in the XY plane, capping the nearly tangential singularity.
    horizontal = np.linalg.norm(normals[:, 1:], axis=1)
    projection = np.abs(radial_dot) / np.maximum(horizontal, 1e-6)
    weights = radius * (2 * np.pi / angular_count) / np.maximum(projection, MIN_RADIAL_ALIGNMENT)
    stats = summarize(coherence, alignment, spacing, clean, weights)
    stats.update(
        z_fraction=fraction, z=section.z, low_zyx=low.tolist(), high_zyx=high.tolist(),
        radial_pitch_voxels=1, azimuth_count=angular_count,
        estimated_arc_length_voxels=float(weights.sum()),
        clean_arc_length_voxels=float(weights[clean].sum()),
        **winding_segments(ray, radius, points, normals, radial_dot, angles, weights, clean),
    )
    image = slab[HALO_Z]
    stride = max(1, math.ceil(max(image.shape) / 1250))
    backdrop = image[::stride, ::stride].copy()
    pixels = np.rint(points / stride).astype(int)
    pixels = np.minimum(pixels, np.asarray(backdrop.shape) - 1)
    total = np.zeros(backdrop.shape, dtype=np.int32)
    passing = np.zeros_like(total)
    np.add.at(total, tuple(pixels.T), 1)
    np.add.at(passing, tuple(pixels[clean].T), 1)
    overlay = np.divide(passing, total, out=np.full(total.shape, np.nan), where=total > 0)
    return stats, backdrop, overlay, stride


def save_diagnostic(path, scan, voxel_um, panels):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    path.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(18, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(panels))
    color = LinearSegmentedColormap.from_list("ridge_pass_fraction", ["#d44d31", "#4bddb8"])
    for ax, (stats, ct, overlay, stride) in zip(axes, panels):
        mm = stride * voxel_um / 1000
        ymax, xmax = np.asarray(ct.shape) * mm
        extent = (0, xmax, ymax, 0)
        vmax = np.percentile(ct[ct > 0], 99.5)
        ax.imshow(ct, cmap="gray", extent=extent, vmin=0, vmax=vmax, interpolation="none")
        ax.imshow(np.ma.masked_invalid(overlay), cmap=color, extent=extent,
                  vmin=0, vmax=1, alpha=0.65, interpolation="none")
        ax.set(title=f"Z {stats['z_fraction']:.0%}  |  {stats['clean_sheet_fraction']:.1%} clean",
               xlabel="X (mm)", ylabel="Y (mm)")
    figure.suptitle(f"{scan}   ·   Native CT winding cross-sections   ·   "
                    "Teal = passing ridge, red = failing ridge")
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            figure.savefig(stream, format="png", dpi=145)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def verify_scroll(bucket, scan, volume, sections):
    panels = []
    for fraction, section in zip(HEIGHTS, sections):
        print(f"  {scan} dense slab {fraction:.0%} at Z={section.z}", flush=True)
        panels.append(verify_slab(bucket, volume, fraction, section))
    stats = [panel[0] for panel in panels]
    total = sum(s["estimated_arc_length_voxels"] for s in stats)
    passing = sum(s["clean_arc_length_voxels"] for s in stats)
    path = ROOT / "outputs" / "cleanliness_scouts" / f"{scan}_five_slabs.png"
    save_diagnostic(path, scan, volume.voxel_um, panels)
    return dict(
        slabs=stats, diagnostic_png=str(path.relative_to(ROOT)),
        clean_sheet_fraction=passing / total,
        clean_sheet_percentage=100 * passing / total,
    )


def main():
    start = perf_counter()
    records = []
    scanned = {}
    with Bucket() as bucket, ThreadPoolExecutor(max_workers=PROBE_WORKERS) as probe_workers:
        for scan in SCROLLS:
            volume, alternatives = resolve_volume(bucket, scan)
            sections = [footprint(bucket, volume, fraction) for fraction in HEIGHTS]
            scanned[scan] = volume, sections
            shape = volume.native.shape
            print(f"{scan} level 0 {shape}, {volume.voxel_um:g} µm, "
                  f"scouting at {volume.scale:g}×", flush=True)
            stage1 = coarse_triage(bucket, probe_workers, volume, sections)
            records.append(dict(
                scan=scan, volume=volume.path.rsplit("/", 1)[-1],
                source=f"s3://{BUCKET}/{volume.path}", shape_zyx=shape,
                voxel_um=volume.voxel_um, voxel_spacing_zyx_um=[volume.voxel_um] * 3,
                voxel_spacing_source=volume.spacing_source,
                height_cm=shape[0] * volume.voxel_um / 10000,
                pyramid_level=volume.pyramid.path.rsplit("/", 1)[-1], pyramid_scale=volume.scale,
                masked_volume_candidates=alternatives,
                stage1=stage1, clean_sheet_fraction=stage1["clean_sheet_fraction"],
                stage2=None,
            ))
            print(f"  {stage1['clean_sheet_fraction']:.2%} clean, "
                  f"{stage1['valid_probes']}/{stage1['total_probes']} probes with ridges", flush=True)

        ranked = sorted(records, key=lambda r: (-r["clean_sheet_fraction"], r["scan"]))
        for rank, record in enumerate(ranked, 1):
            record["rank"] = rank
        for record in ranked[:3]:
            scan = record["scan"]
            record["stage2"] = verify_scroll(bucket, scan, *scanned[scan])
            print(f"  {scan} dense {record['stage2']['clean_sheet_fraction']:.2%} clean", flush=True)

    path = ROOT / "outputs" / "scroll_cleanliness_ranking.json"
    atomic_json(path, dict(
        stage="stage2_dense_verification", elapsed_seconds=round(perf_counter() - start, 1),
        volume_selection="Greatest calibrated axial coverage, then finer native spacing",
        rank_basis="Stage 1 mean clean-ridge fraction with equal height, radial and azimuth weights",
        stage2_basis="Clean fraction of CT-detected winding arc length in five slab center planes",
        z_fractions=HEIGHTS, radial_fractions=RADII, azimuths_per_stratum=AZIMUTHS,
        probe_shape_zyx=[PROBE_SIZE] * 3, dense_slab_depth_voxels=2 * HALO_Z + 1,
        min_ridge_coherence=COHERENCE, min_normal_alignment=ALIGNMENT,
        min_inter_wrap_separation_voxels=SEPARATION,
        ranked=ranked,
    ))
    print("\nRank  Scroll      Stage 1  Stage 2", flush=True)
    for record in ranked:
        dense = record["stage2"]
        dense_label = f"{dense['clean_sheet_fraction']:7.2%}" if dense else ""
        print(f"{record['rank']:4d}  {record['scan']}  {record['clean_sheet_fraction']:7.2%}  "
              f"{dense_label}", flush=True)
    print(path, flush=True)


if __name__ == "__main__":
    main()
