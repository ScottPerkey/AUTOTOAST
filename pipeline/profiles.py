"""Versioned CT source, geometry and ink calibration for supported scans."""

from functools import lru_cache
import json
from math import isfinite
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = Path(__file__).resolve().with_name("scan_profiles")
DEFAULT_SCAN = "PHerc1667"
GEOMETRY_KEYS = (
    "clearance_voxels", "max_surface_distance_voxels",
    "ridge_search_voxels", "centerline_radius_voxels",
)


def available_scans():
    return tuple(sorted(path.stem for path in PROFILE_DIR.glob("PHerc*.json")))


def positive_number(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def validate(profile, scan):
    if not isinstance(profile, dict) or profile.get("scan") != scan:
        raise ValueError(f"Profile scan must be {scan}")
    if type(profile.get("version")) is not int or profile["version"] != 1:
        raise ValueError(f"{scan}: unsupported profile version")
    for key in ("voxel_um", "energy_kev"):
        if not positive_number(profile.get(key)):
            raise ValueError(f"{scan}: invalid {key}")
    if not re.fullmatch(r"s3://[^/]+/" + re.escape(scan) + r"/.+\.zarr/0",
                        str(profile.get("source", ""))):
        raise ValueError(f"{scan}: expected a level-0 S3 Zarr source")
    cache = Path(profile.get("cache_dir", ""))
    if not cache.parts or cache.parts[0] != "ct_cache" or ".." in cache.parts:
        raise ValueError(f"{scan}: cache_dir must be under ct_cache")
    metadata = profile.get("metadata", {})
    required = dict(zarr_format=2, dtype="|u1", order="C", dimension_separator="/",
                    filters=None, compressor=None)
    if any(key not in metadata or metadata[key] != value for key, value in required.items()):
        raise ValueError(f"{scan}: expected raw C-order uint8 Zarr v2 metadata")
    for key in ("shape", "chunks"):
        dims = metadata.get(key)
        if (not isinstance(dims, list) or len(dims) != 3
                or any(type(n) is not int or n <= 0 for n in dims)):
            raise ValueError(f"{scan}: invalid Zarr {key}")
    fill = metadata.get("fill_value")
    if type(fill) is not int or not 0 <= fill <= 255:
        raise ValueError(f"{scan}: invalid Zarr fill_value")
    ink = profile.get("ink", {})
    pitch = ink.get("model_pitch_um")
    mode = ink.get("default_mode")
    if mode not in ("s1", "ahn") or not positive_number(pitch):
        raise ValueError(f"{scan}: invalid ink mode or model pitch")
    if mode == "ahn" and pitch != profile["voxel_um"]:
        raise ValueError(f"{scan}: A-hn requires native-pitch sampling")
    geometry = profile.get("geometry", {})
    if any(not positive_number(geometry.get(key)) for key in GEOMETRY_KEYS):
        raise ValueError(f"{scan}: invalid geometry calibration")
    if geometry["clearance_voxels"] > 8:
        raise ValueError(f"{scan}: clearance exceeds the corridor's 8-voxel bound")
    if geometry["centerline_radius_voxels"] > 12 or geometry["ridge_search_voxels"] > 12:
        raise ValueError(f"{scan}: ridge search exceeds the resident CT halo")
    return profile


@lru_cache(maxsize=None)
def profile_json(scan):
    if scan not in available_scans():
        raise ValueError(f"Unknown scan {scan!r}. Supported scans: {', '.join(available_scans())}")
    return (PROFILE_DIR / f"{scan}.json").read_text()


def resolve_profile(scan_or_config=DEFAULT_SCAN):
    """Resolve a scan or run config, preferring its validated saved snapshot."""
    cfg = {"scan": scan_or_config} if isinstance(scan_or_config, str) else scan_or_config
    scan = cfg.get("scan", DEFAULT_SCAN)
    source = profile_json(scan)
    profile = cfg["profile"] if "profile" in cfg else json.loads(source)
    try:
        return validate(profile, scan)
    except (TypeError, AttributeError) as error:
        raise ValueError(f"{scan}: malformed profile") from error


def is_pherc0306b(cfg):
    """Return whether the historical PHerc0306B tiling rules apply."""
    return resolve_profile(cfg)["scan"] == "PHerc0306B"


def native_pitch_um(cfg):
    return resolve_profile(cfg)["voxel_um"]


def is_coarse_scroll(cfg):
    return native_pitch_um(cfg) >= 6.0


def assembly_pitch_voxels(cfg):
    profile = resolve_profile(cfg)
    return profile["ink"]["model_pitch_um"] / profile["voxel_um"]
