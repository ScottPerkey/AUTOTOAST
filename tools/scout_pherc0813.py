"""Run the PHerc0813 lower-Z and anchor-adjacent native CT scout."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from pipeline.common import atomic_json
from pipeline.ct import open_native_ct
from pipeline.geometry import RidgeField
from pipeline.pherc0813_scout import (
    ANGLES, ANCHOR_Z, CENTER, LOWER_Z, RADII, STEP_Z, WRAPS, adjacent_surfaces,
    anchor_reference, chart_components, lower_surfaces, polar_xy, read_sections,
)
from pipeline.profiles import ROOT, resolve_profile
from tools.scout_clean_region import MIN_SEPARATION, probe, slab_plan

ANCHOR = ROOT / "outputs/pherc0813_lateral/band_10/stitched/assembly_0001/surface.obj.zst"
ANCHOR_AREA = 406.3
TARGET = 3600.0
INTERNAL = {"vertices", "normals", "z", "mask"}
AUDIT_POINTS = 48
PROBE_SITES = 6
HIP_HIT_THRESHOLD = 0.65
CT_Z_STOP = 10500


def find_candidates(sections, anchor, pitch):
    names, lower, strengths, outer = lower_surfaces(sections[:len(LOWER_Z)])
    adjacent, adjacent_strength = adjacent_surfaces(sections[len(LOWER_Z):], anchor)
    candidates = []
    family_summary = []
    for name, zz, radius, strength in [
        *((n, LOWER_Z, r, s) for n, r, s in zip(names, lower, strengths)),
        *((w, ANCHOR_Z, r, s) for w, r, s in zip(WRAPS, adjacent, adjacent_strength)),
    ]:
        offset = name if isinstance(name, int) else None
        components = chart_components(radius, strength, zz, pitch)
        family = f"A{offset:+d}" if offset else name
        family_summary.append(dict(
            family=family, measured_nodes=int(np.isfinite(radius).sum()),
            area_in_retained_components_mm2=sum(c["area_mm2"] for c in components),
            largest_component_mm2=components[0]["area_mm2"] if components else 0,
        ))
        for index, item in enumerate(components, 1):
            item["id"] = f"{family}.{index:02d}"
            item["family"] = family
            item["wrap_offset"] = offset
            candidates.append(item)
    return sorted(candidates, key=lambda c: -c["area_mm2"]), family_summary, outer, adjacent


def audit(ct, candidates, pitch):
    if not candidates:
        return
    field = RidgeField(ct)
    rng = np.random.default_rng(813)
    try:
        samples = [np.sort(rng.choice(len(c["vertices"]),
                                    min(AUDIT_POINTS, len(c["vertices"])), replace=False))
                   for c in candidates]
        xyz = np.concatenate([c["vertices"][i] for c, i in zip(candidates, samples)])
        normal = np.concatenate([c["normals"][i] for c, i in zip(candidates, samples)])
        points, measured, strength = field.query(xyz, reference=normal, search=2.2)
    finally:
        field.prefetch.shutdown()
    alignment = np.clip(abs(np.einsum("ij,ij->i", normal, measured)), 0, 1)
    direct = (strength > 0) & (alignment >= np.cos(np.deg2rad(22)))
    direct &= np.linalg.norm(points - xyz, axis=-1) <= 2.2
    start = 0
    for candidate, indices in zip(candidates, samples):
        end = start + len(indices)
        local = direct[start:end]
        fraction = float(local.mean())
        # CPU probes independently require native coherence and a detectable
        # competing ridge at least 4.5 voxels away, centered on the HIP hit.
        matched = start + np.flatnonzero(local)
        validation = matched[np.linspace(0, len(matched) - 1, min(PROBE_SITES, len(matched)), dtype=int)]
        probe_hits, gaps, best_track = [], [], 0
        seed = xyz[start + len(indices) // 2]
        for index in validation:
            position = points[index]
            frame = measured[index, :2] / max(np.linalg.norm(measured[index, :2]), 1e-6)
            bounds, args = slab_plan(position, frame)
            if (np.min(bounds[0]) < 0 or np.any(bounds[1] > ct.shape[::-1])):
                continue
            tracks, coherence, gap = probe(ct.read(*bounds), *args, bright_only=True,
                                           center_tolerance=2.2)
            probe_hits.append(tracks)
            if tracks:
                gaps.append(gap)
            if tracks > best_track:
                best_track = tracks
                seed = position
        candidate.update(
            hip_direct_hits=int(local.sum()), hip_sites=len(indices),
            hip_hit_fraction=fraction, probe_sites=len(probe_hits),
            probe_tracks_of_9=probe_hits,
            probe_median_gap_vox=float(np.median(gaps)) if gaps else None,
            estimated_support_pixels=round(candidate["area_mm2"] / pitch**2 * fraction),
            estimated_supported_area_mm2=candidate["area_mm2"] * fraction,
            xyz_seed=np.round(seed.astype(float), 3).tolist(),
        )
        if candidate["family"] == "L01":
            decision = "exterior origin unresolved"
        elif fraction < HIP_HIT_THRESHOLD or sum(tracks >= 4 for tracks in probe_hits) < 2:
            decision = "insufficient native ridge checks"
        else:
            decision = "adjacent chart"
        candidate["disposition"] = decision
        start = end


def overlap(a, b):
    if len(a["z"]) != len(b["z"]):
        return False
    # If two radial picks from the same sampled area approach within the minimum separation for
    # resolved ridges, retain only one to avoid counting aliases twice.
    if not (a["mask"] & b["mask"]).any():
        return False
    distances = cKDTree(a["vertices"]).query(b["vertices"])[0]
    return (distances < MIN_SEPARATION).sum() > 0.05 * min(len(a["vertices"]), len(b["vertices"]))


def shortlist(candidates):
    selected = []
    qualified = [c for c in candidates if c["disposition"] == "adjacent chart"]
    for candidate in sorted(qualified, key=lambda c: (-c["estimated_supported_area_mm2"], -c["flatness_score"])):
        duplicate = next((other["id"] for other in selected if overlap(other, candidate)), None)
        if duplicate is not None:
            candidate.update(disposition="overlapping ridge", overlapping_region=duplicate)
            continue
        selected.append(candidate)
    total = ANCHOR_AREA
    geometric_total = ANCHOR_AREA
    for index, c in enumerate(selected, 1):
        total += c["estimated_supported_area_mm2"]
        geometric_total += c["area_mm2"]
        c.update(rank=index, cumulative_area_mm2=total, cumulative_geometric_area_mm2=geometric_total)
    return selected


def save_plots(output, selected, candidates, outer, anchor, adjacent, sections):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(10, 8), layout="constrained")
    layout = fig.add_gridspec(2, 2)
    lower = fig.add_subplot(layout[0, :])
    anchor_map = fig.add_subplot(layout[1, 0])
    bins = fig.add_subplot(layout[1, 1])
    lower.imshow(np.roll(outer, 180, axis=1), origin="lower", aspect="auto",
                   extent=(-180, 180, LOWER_Z[0], LOWER_Z[-1]), cmap="gray", alpha=0.65)
    for c in selected[:10]:
        if c["wrap_offset"] is not None:
            continue
        ax = lower
        mask = c["mask"]
        rows, cols = np.nonzero(mask)
        ax.contour(np.arange(mask.shape[1]) - 180, c["z"][:-1], mask.astype(float),
                   levels=[0.5], colors=[f"C{(c['rank'] - 1) % 10}"], linewidths=1)
        ax.text(np.median(cols) - 180, np.median(c["z"][rows]), str(c["rank"]),
                fontsize=9, color="white", ha="center", va="center",
                bbox=dict(facecolor="#183346", edgecolor="none", pad=2))
    lower.set(title="Lower-Z candidates on the native polar footprint", ylabel="Native Z",
                xlabel="Angle from +X (degrees)")
    anchor_map.imshow(np.isfinite(np.roll(anchor, 180, axis=1)), origin="lower", aspect="auto",
                   extent=(-180, 180, ANCHOR_Z[0], ANCHOR_Z[-1]), cmap="Greys", alpha=0.35)
    for i, offset in enumerate(WRAPS):
        best = next((c for c in candidates if c["wrap_offset"] == offset), None)
        if best is None:
            continue
        mask = best["mask"]
        linestyle = "-" if best["disposition"] == "adjacent chart" else "--"
        anchor_map.contour(np.arange(mask.shape[1]) - 180, best["z"][:-1], mask.astype(float),
                           levels=[0.5], colors=[f"C{i}"], linestyles=linestyle, linewidths=1.4)
        anchor_map.plot([], [], color=f"C{i}", ls=linestyle, label=f"{offset:+d}")
    anchor_map.legend(ncol=4, loc="upper right", fontsize=8)
    anchor_map.set(xlim=(-42, 34), title="Anchor and largest patch by radial offset",
                   xlabel="Angle from +X (degrees)", ylabel="Native Z")
    for offset, layer in zip(WRAPS, adjacent):
        membership = np.isfinite(layer).sum(axis=1)
        bins.plot(membership, ANCHOR_Z, label=f"{offset:+d}")
    bins.set(title="Local radial ridge coverage", xlabel="Measured angular bins", ylabel="Native Z")
    bins.legend(title="Radial offset", ncol=2)
    fig.savefig(output / "native_coverage.png", dpi=120)
    plt.close(fig)

    example = next((c for c in selected if c["family"] == "LB1"), None)
    if example is not None:
        point = np.asarray(example["xyz_seed"])
        row = int(np.argmin(abs(LOWER_Z - point[2])))
        displacement = point[:2] - CENTER
        azimuth = int(np.rint(np.rad2deg(np.arctan2(displacement[1], displacement[0])))) % 360
        radius = np.linalg.norm(displacement)
        lo = int(np.searchsorted(RADII, radius - 85))
        hi = int(np.searchsorted(RADII, radius + 120))
        fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
        ax.plot(RADII[lo:hi], sections[row, azimuth, lo:hi], color="#163c4a", lw=1.2)
        ax.axvline(radius, color="#ab4b2b", ls="--", label=f"{example['id']} scout seed")
        ax.set(title=f"Native radial CT profile at Z {LOWER_Z[row]:,}, angle {azimuth}°",
               xlabel="Native radial distance (voxels, outward to the right)", ylabel="Native CT intensity")
        ax.legend()
        fig.savefig(output / "radial_profile.png", dpi=120)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    cumulative = [ANCHOR_AREA, *[c["cumulative_area_mm2"] for c in selected]]
    geometric = [ANCHOR_AREA, *[c["cumulative_geometric_area_mm2"] for c in selected]]
    ax.step(np.arange(len(geometric)), geometric, where="post", color="#787d7d", label="Geometric footprint")
    ax.step(np.arange(len(cumulative)), cumulative, where="post", color="#1f6265", label="Support-weighted estimate")
    ax.axhline(TARGET, color="#8a3e29", ls="--", label="3,600 mm² target")
    ax.set(xlabel="Ranked charts added to 3055e4f", ylabel="Cumulative estimated area (mm²)",
           ylim=(0, max(TARGET, max(geometric)) * 1.06))
    ax.legend(loc="lower right")
    fig.savefig(output / "cumulative_area.png", dpi=120)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for the scout outputs")
    parser.add_argument("--anchor", type=Path, default=ANCHOR)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True)
    start = perf_counter()
    ct = open_native_ct(dict(scan="PHerc0813", offline=True, native_z_stop=CT_Z_STOP))
    pitch = resolve_profile("PHerc0813")["voxel_um"] / 1000
    try:
        z = np.r_[LOWER_Z, ANCHOR_Z]
        print(f"Sampling {len(z)} native Z sections", flush=True)
        sections = read_sections(ct, z, polar_xy(ANGLES, RADII))
        anchor, anchor_z = anchor_reference(args.anchor)
        candidates, families, outer, adjacent = find_candidates(sections, anchor, pitch)
        audited = candidates
        print(f"Auditing {len(audited)} connected ridge candidates on HIP", flush=True)
        audit(ct, audited, pitch)
    finally:
        ct.close()
    selected = shortlist(audited)
    total = selected[-1]["cumulative_area_mm2"] if selected else ANCHOR_AREA
    exterior = [c for c in audited if c["family"] == "L01"]
    distinct_exterior = [c for c in exterior if not any(overlap(c, other) for other in selected)]
    save_plots(args.out, selected, audited, outer, anchor, adjacent, sections)
    atomic_json(args.out / "survey.json", dict(
        methods=dict(native_level=0, lower_z_range=LOWER_Z[[0, -1]].tolist(),
                     anchor_survey_z_range=ANCHOR_Z[[0, -1]].tolist(),
                     angular_pitch_deg=1, xy_center=CENTER.tolist(), axial_pitch_vox=STEP_Z,
                     radial_range_vox=RADII[[0, -1]].tolist(), chart_seam_deg=180,
                     fold_zone_avoided=[7200, 7331], native_z_stop=CT_Z_STOP,
                     hip_sites_per_region=AUDIT_POINTS, hip_hit_threshold=HIP_HIT_THRESHOLD,
                     clearance_sites_per_region=PROBE_SITES, clearance_vox=MIN_SEPARATION,
                     source=ct.manifest["identity"]["source"], native_voxel_mm=pitch),
        anchor=dict(area_baseline_mm2=ANCHOR_AREA, supplied_z_range=[7331.604, 10399.998],
                    obj_z_range=anchor_z, support_pixels=2106049, chart_size_mm=[14.304, 28.406],
                    assigned_bins=int(np.isfinite(anchor).sum())),
        target_mm2=TARGET, shortlisted_total_mm2=total,
        shortlisted_geometric_total_mm2=selected[-1]["cumulative_geometric_area_mm2"] if selected else ANCHOR_AREA,
        unresolved_exterior_area_mm2=sum(c["area_mm2"] for c in exterior),
        unresolved_distinct_exterior_area_mm2=sum(c["area_mm2"] for c in distinct_exterior),
        downloaded_chunks=ct.downloaded, audit_roi_bytes_read=ct.roi_bytes_read,
        families=families, selected=[c["id"] for c in selected],
        candidates=[{k: v for k, v in c.items() if k not in INTERNAL} for c in audited],
        wall_seconds=perf_counter() - start,
    ))
    print(f"{len(selected)} qualified non-overlapping candidates; "
          f"{total:.1f} mm² with the anchor", flush=True)


if __name__ == "__main__":
    main()
