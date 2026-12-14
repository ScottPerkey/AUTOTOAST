"""Benchmark wider CT context for the verified-blank pure 3D v10 model."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from pipeline.common import atomic_json
from pipeline.ct import NativeCT
from pipeline.profiles import ROOT
from tools.eval_3d_unfolded import V8_OVERLAP, blended_w044_predictions, reviewed_metrics, w044_comparison
from tools.prepare_3d_ink_v5 import CUBE, HALO, WINDOW
from tools.prepare_3d_ink_v7 import CORNERS, DATASET, REGISTRATION_MARGIN
from tools.train_3d_ink import WEIGHT_DECAY, atomic_checkpoint, normalize_ct
from tools.train_3d_ink_v5 import balanced_epoch_indices, balanced_tail
from tools.train_dinovol_3d_ink import DRAWS, PATCH, SEED, SHA256, normal_width, normalize, width_summary
from tools.train_dinovol_st_3d_ink import BACKBONE_LR, DECODER_LR, predict
from tools.train_v10_ablation import OUTPUT as ABLATION, WEIGHTS as BASE_WEIGHTS
from tools.train_v10_ablation import MANIFEST_SHA, cohorts, gpu_setup, matched_metrics, model, sample_surface
from tools.train_v10_ablation import unique_surface_points

OUTPUT = ROOT / "outputs/ink3d_v10_wide_context"
EPOCHS = 10
WEIGHTS = ROOT / "checkpoints/ink3d_v10_wide_context"


def readers():
    result = {}
    for path in (ROOT / "ct_cache").glob("*/cached_native_chunks.json"):
        identity = json.loads(path.read_text())["identity"]
        if "PHerc" in path.parent.name:
            result[identity["source"]] = NativeCT(offline=True, cache=path.parent, **identity)
    return result


def slices(low, high):
    return tuple(slice(a, b) for a, b in zip(low[::-1], high[::-1]))


def read_crop(reader, row, size, shift, exclusions=()):
    low = np.asarray(row["low_xyz"]) // row["factor"] - shift
    high = low + size
    center = slices(shift, shift + WINDOW)
    ranges = reader.chunk_ranges(low[::-1], high[::-1])
    keys = list(itertools.product(*ranges))
    missing = [key for key in keys if reader.missing(key)]
    with np.load(DATASET / row["file"], allow_pickle=False) as original:
        stored = original["ct"]
    if not missing:
        data = reader.read(low, high)
        if not np.array_equal(data[center], stored):
            raise ValueError(f"CT grid or contents changed for {row['file']}")
    else:
        # Each box intersects only one cached chunk. The center comes from the pinned original crop.
        data = np.zeros((size,) * 3, dtype=np.uint8)
        regions = []
        dest = []
        for key in keys:
            if key not in missing:
                start = (np.asarray(key) * reader.chunks)[::-1]
                left, right = np.maximum(start, low), np.minimum(start + reader.chunks[::-1], high)
                regions.append((left, right))
                dest.append(data[slices(left - low, right - low)])
        reader.read_many(regions, outputs=dest)
    for left, right in exclusions:
        data[slices(left, right)] = 0
    # Holdout exclusions can only affect halo. A training core is protected by the reciprocal mask.
    data[center] = stored
    return data


def predictor(backbone, decoder, ct, *, training=False):
    with torch.no_grad():
        profile = decoder.profile(normalize_ct(ct)).to(torch.bfloat16)
        ct = normalize(ct)
    with torch.autocast("cuda", torch.bfloat16):
        patches = backbone.forward_features(ct, masks=None, view_kind="global")["x_norm_patchtokens"]
        tokens = patches.transpose(1, 2).reshape(len(ct), -1, *(s // PATCH for s in ct.shape[-3:]))
        result = checkpoint(decoder, profile, tokens, use_reentrant=False) if training else decoder(profile, tokens)
    return result.float()


def training_model():
    backbone, decoder = model()
    backbone.blocks[-1].requires_grad_(True).train()
    backbone.norm.requires_grad_(True).train()
    backbone.set_grad_checkpointing(True)
    stage = {name: param for name, param in backbone.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW([dict(params=stage.values(), lr=BACKBONE_LR),
                                   dict(params=decoder.parameters(), lr=DECODER_LR)], weight_decay=WEIGHT_DECAY)
    return backbone, decoder, stage, optimizer


def optimize(backbone, decoder, optimizer, ct, indices, target):
    optimizer.zero_grad(set_to_none=True)
    exact = predictor(backbone, decoder, ct, training=True).flatten()[indices]
    pos = target.sum()
    weight = ((target.numel() - pos) / pos.clamp_min(1)).clamp(1, 3)
    bce = F.binary_cross_entropy_with_logits(exact, target, pos_weight=weight)
    probability = (exact - weight.log()).sigmoid()
    loss = bce + 1 - (2 * (probability * target).sum() + 1) / (probability.sum() + pos + 1)
    loss.backward()
    optimizer.step()
    return loss.detach()


def remap(indices, size, shift):
    z, y, x = np.unravel_index(indices, (WINDOW,) * 3)
    dx, dy, dz = shift
    return ((z + dz) * size + y + dy) * size + x + dx


def open_negatives(train):
    with np.load(ABLATION / "verified_negatives.npz", allow_pickle=False) as data:
        result = {name: data[name] for name in data.files}
    if result.keys() != {row["file"] for row in train} or sum(map(len, result.values())) != 395886:
        raise ValueError("The verified blank sidecar changed")
    return result


def targets(row, blanks, size, shift):
    with np.load(DATASET / row["file"], allow_pickle=False) as crop:
        ids = np.concatenate((crop["supervised_indices"], blanks))
        target = np.concatenate((crop["ink_target"], np.zeros(len(blanks), dtype=np.float32)))
    return remap(ids, size, shift), target


def probe(size):
    gpu = gpu_setup()
    train, _, _ = cohorts()
    negatives = open_negatives(train)
    cache = readers()
    shift = np.full(3, (size - WINDOW) // 2)
    for row in train:
        reader = cache[row["source"]]
        low = np.asarray(row["low_xyz"]) // row["factor"] - shift
        ranges = reader.chunk_ranges(low[::-1], (low + size)[::-1])
        if all(not reader.missing(key) for key in itertools.product(*ranges)):
            break
    else:
        raise RuntimeError(f"No cached {size}-cube probe")
    ct = torch.from_numpy(read_crop(reader, row, size, shift)).cuda()[None, None]
    indices, target = (torch.from_numpy(a).cuda() for a in targets(row, negatives[row["file"]], size, shift))
    backbone, decoder, stage, optimizer = training_model()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    free, total = torch.cuda.mem_get_info()
    initial_reserved = torch.cuda.memory_reserved()
    start = time.perf_counter()
    try:
        value = float(optimize(backbone, decoder, optimizer, ct, indices, target))
        torch.cuda.synchronize()
        if not math.isfinite(value) or any(p.grad is None for p in stage.values()):
            raise RuntimeError("Invalid objective or missing final-stage gradient")
        result = dict(status="pass", loss=value)
    except torch.OutOfMemoryError as error:
        result = dict(status="out_of_memory", error=str(error))
    result.update(crop_size=size, gpu=gpu, torch=str(torch.__version__), hip=torch.version.hip,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(), initial_reserved_bytes=initial_reserved,
                  initial_free_bytes=free, total_bytes=total, seconds=time.perf_counter() - start,
                  probe_crop=row["file"])
    atomic_json(OUTPUT / f"probe_{size}.json", result)
    print(json.dumps(result), flush=True)


def overlap_boxes(low, high, other_low, other_high):
    left, right = np.maximum(low, other_low), np.minimum(high, other_high)
    keep = (left < right).all(axis=1)
    return list(zip(left[keep] - low, right[keep] - low))


def transformed_boxes(low, high, linear, translation):
    corners = np.where(CORNERS[None], high[:, None], low[:, None])
    mapped = corners @ linear + translation
    return mapped.min(axis=1), mapped.max(axis=1)


def plan_contexts(train, development, test, size):
    """Partition the native w044 footprint and its registered coarse-grid neighborhood."""
    shift = np.full(3, (size - WINDOW) // 2)
    affine = np.asarray(json.loads((DATASET / "manifest.json").read_text())["audit"]["fine_to_native_xyz"])
    inverse = np.linalg.inv(affine[:3])
    held_low = np.asarray([r["low_xyz"] for r in test]) - shift
    held_high = held_low + size
    coarse_low, coarse_high = transformed_boxes(
        held_low - REGISTRATION_MARGIN, held_high + REGISTRATION_MARGIN,
        inverse, -affine[3] @ inverse,
    )
    # Include coarse voxel extent as well as center and registration uncertainty.
    coarse_low = np.floor(coarse_low / 4).astype(int) - 1
    coarse_high = np.ceil(coarse_high / 4).astype(int) + 1
    original_low, original_high = [], []
    for factor in (1, 4):
        rows = [r for r in train if r["scan"] == "PHerc0139" and r["factor"] == factor]
        low = np.asarray([r["low_xyz"] for r in rows])
        high = np.asarray([r["high_xyz"] for r in rows])
        if factor == 4:
            low, high = transformed_boxes(low - 4, high + 4, affine[:3], affine[3])
            low = np.floor(low - REGISTRATION_MARGIN).astype(int)
            high = np.ceil(high + REGISTRATION_MARGIN).astype(int)
        original_low.extend(low)
        original_high.extend(high)
    original_low, original_high = np.asarray(original_low), np.asarray(original_high)
    exclusions = {}
    for row in [*train, *development, *test]:
        low = np.asarray(row["low_xyz"]) // row["factor"] - shift
        blocked = []
        if row["split"] == "test":
            blocked = overlap_boxes(low, low + size, original_low, original_high)
        elif row["scan"] == "PHerc0139":
            bounds = (held_low, held_high) if row["factor"] == 1 else (coarse_low, coarse_high)
            blocked = overlap_boxes(low, low + size, *bounds)
        exclusions[row["file"]] = blocked
    return shift, exclusions


class WideCrops(Dataset):
    def __init__(self, rows, size, shift, exclusions, negatives=None):
        self.rows = rows
        self.size = size
        self.shift = shift
        self.exclusions = exclusions
        self.negatives = negatives
        self.cache = None

    def volume(self, row):
        if self.size == WINDOW:
            with np.load(DATASET / row["file"], allow_pickle=False) as crop:
                return crop["ct"]
        if self.cache is None:
            self.cache = readers()
        return read_crop(self.cache[row["source"]], row, self.size, self.shift, self.exclusions[row["file"]])

    def __getitem__(self, index):
        row = self.rows[index]
        indices, target = targets(row, self.negatives[row["file"]], self.size, self.shift)
        return self.volume(row), indices, target


def context_audit(dataset, cohorts_by_name):
    """Record cache coverage and the number of changed halo voxels per cohort."""
    cache = readers()
    result = {}
    for name, rows in cohorts_by_name.items():
        totals = Counter(crops=len(rows), halo_voxels_per_crop=dataset.size**3 - WINDOW**3)
        for row in rows:
            reader = cache[row["source"]]
            low = np.asarray(row["low_xyz"]) // row["factor"] - dataset.shift
            ranges = reader.chunk_ranges(low[::-1], (low + dataset.size)[::-1])
            missing = []
            for key in itertools.product(*ranges):
                if reader.missing(key):
                    start = (np.asarray(key) * reader.chunks)[::-1] - low
                    missing.append((np.maximum(start, 0), np.minimum(start + reader.chunks[::-1], dataset.size)))
            blocked = dataset.exclusions[row["file"]]
            if not missing and not blocked:
                continue
            totals["crops_with_missing_cache_halo"] += bool(missing)
            totals["crops_with_excluded_context"] += bool(blocked)
            mask = np.zeros((dataset.size,) * 3, dtype=bool)
            for left, right in [*missing, *blocked]:
                mask[slices(left, right)] = True
            mask[slices(dataset.shift, dataset.shift + WINDOW)] = False
            totals["masked_halo_voxels"] += int(mask.sum())
        result[name] = dict(totals)
    for reader in cache.values():
        reader.close()
    return result


def cuda_volume(ct):
    return torch.as_tensor(ct, device="cuda")[None, None]


@torch.inference_mode()
def calibrate(backbone, decoder, dataset, forward):
    rows = dataset.rows
    scores, counts, positive = defaultdict(list), Counter(), Counter()
    indices = balanced_epoch_indices(rows, SEED + 1, 1, DRAWS * 3)
    for i in indices:
        row = rows[i]
        volume = forward(backbone, decoder, cuda_volume(dataset.volume(row)))
        with np.load(DATASET / row["file"], allow_pickle=False) as data:
            centers = remap(data["center_indices"], dataset.size, dataset.shift)
        scores[row["scan"]].append(volume.flatten()[torch.from_numpy(centers).cuda()].cpu().numpy())
        counts[row["scan"]] += row["centers"]
        positive[row["scan"]] += row["center_positive"]
    levels, tails = balanced_tail(scores)
    target = float(np.mean([positive[scan] / counts[scan] for scan in counts]))
    best = int(np.argmin(np.abs(tails - target)))
    shift = float(levels[best]) if best == 0 else (float(levels[best - 1]) + float(levels[best])) / 2
    return dict(logit_shift=shift, balanced_prevalence=target, positive_fraction=float(tails[best]),
                annotated_centers=dict(counts), crops=len(indices))


def calibrated_probability(probability, shift):
    return torch.from_numpy(probability).logit(eps=1e-7).sub(shift).sigmoid().numpy()


def surface_part(volume, points, normals, labels, shift):
    labels, surface, spill = sample_surface(volume, points, normals, labels)
    ink = labels.astype(bool)
    xyz = torch.from_numpy(points[ink]).cuda()
    normal = torch.from_numpy(normals[ink]).cuda()
    width, censored = normal_width(volume.logit(eps=1e-7) - shift, xyz, normal)
    return labels, surface, spill, width, censored


def surface_report(parts, shift):
    labels, surface, spill, width, censored = map(np.concatenate, zip(*parts))
    metrics = matched_metrics(labels, surface, spill)
    metrics.update(predicted_positive_rate_at_05=float((calibrated_probability(surface, shift) >= .5).mean()),
                   spill_fraction_at_05=float((calibrated_probability(spill, shift) >= .5).mean()),
                   normal_width_at_05=width_summary(width, censored))
    return metrics, labels, calibrated_probability(surface, shift)


@torch.inference_mode()
def evaluate(backbone, decoder, dataset, development, test, forward, shift):
    margin = (WINDOW - CUBE - V8_OVERLAP) // 2
    origins = np.array([row["low_xyz"][::-1] for row in test])
    supports = []
    for row in test:
        logits = forward(backbone, decoder, cuda_volume(dataset.volume(row)))
        support = slices(dataset.shift + margin, dataset.shift + WINDOW - margin)
        supports.append(logits[0, 0][support].sigmoid().cpu().numpy())
    parts, uv = [], []
    for row, blended in zip(test, blended_w044_predictions(supports, origins + margin, CUBE, V8_OVERLAP)):
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            points = crop["points"]
            keep = ((points >= HALO + 1) & (points <= HALO + CUBE - 2)).all(axis=1)
            parts.append(surface_part(cuda_volume(blended), points[keep] - margin,
                                      crop["normals"][keep], crop["labels"][keep], shift))
            uv.append(crop["uv"][keep])
            shape = tuple(crop["uv_shape"])
    w044, labels, surface = surface_report(parts, shift)
    images = (shape, np.concatenate(uv), labels, None, surface)
    if (len(labels), int(labels.sum())) != (291658, 134309):
        raise ValueError("The w044 footprint changed")

    parts, reviewed_scores, reviewed_labels = [], [], []
    core = slices(dataset.shift, dataset.shift + WINDOW)
    for row, keep in zip(development, unique_surface_points(development)):
        logits = forward(backbone, decoder, cuda_volume(dataset.volume(row)))
        volume = logits[(slice(None), slice(None), *core)]
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            ids = torch.from_numpy(crop["supervised_indices"].astype(np.int64)).cuda()
            reviewed_scores.append((volume.flatten()[ids] - shift).sigmoid().cpu().numpy())
            reviewed_labels.append(crop["ink_target"])
            if keep.any():
                parts.append(surface_part(volume.sigmoid(), crop["points"][keep],
                                          crop["normals"][keep], crop["labels"][keep], shift))
    ph0814, labels, _ = surface_report(parts, shift)
    w044["crops"], ph0814["crops"] = len(test), len(development)
    reviewed = np.concatenate(reviewed_labels)
    if (len(labels), len(reviewed)) != (344841, 3534593):
        raise ValueError("The PHerc0814 footprint changed")
    ph0814["reviewed_voxels"] = reviewed_metrics(reviewed, np.concatenate(reviewed_scores))
    return {"w044": w044, "PHerc0814": ph0814}, images


def run(size, workers):
    gpu = gpu_setup()
    train, development, test = cohorts()
    negatives = open_negatives(train)
    shift, exclusions = plan_contexts(train, development, test, size)
    dataset = WideCrops(train, size, shift, exclusions, negatives)
    audit = context_audit(dataset, dict(train=train, PHerc0814=development, w044=test))
    probes = {n: json.loads((OUTPUT / f"probe_{n}.json").read_text()) for n in (192, 256)}
    if probes[size]["status"] != "pass":
        raise ValueError(f"The {size}³ GPU probe did not complete successfully")
    recipe = dict(crop_size=size, gpu=gpu, torch=str(torch.__version__), hip=torch.version.hip,
                  manifest_sha256=MANIFEST_SHA, backbone_sha256=SHA256, seed=SEED, epochs=EPOCHS,
                  draws_per_scroll=DRAWS, pos_weight="clamp(neg/pos,1,3)", lr_schedule="cosine",
                  weight_decay=WEIGHT_DECAY, backbone_lr=BACKBONE_LR, decoder_lr=DECODER_LR,
                  verified_negatives_sha256=hashlib.sha256((ABLATION / "verified_negatives.npz").read_bytes()).hexdigest(),
                  checkpointing=True, bf16_autocast=True, context_audit=audit)
    atomic_json(OUTPUT / "provenance.json", recipe)
    reference = json.loads((ABLATION / "verified/metrics.json").read_text())
    report = dict(status="training", selected_crop_size=size, probes=probes, recipe=recipe,
                  historical_128_reference=reference)
    atomic_json(OUTPUT / "metrics.json", report)
    print(json.dumps(recipe), flush=True)
    backbone, decoder, stage, optimizer = training_model()
    draws = 3 * DRAWS
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS * draws)
    path = WEIGHTS / f"last_{size}.pt"
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    history = []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe:
            raise ValueError("Cannot resume a different wider-context recipe")
        backbone.load_state_dict(state["backbone_stage"], strict=False)
        decoder.load_state_dict(state["decoder"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        history = state["history"]
        del state
    for epoch in range(len(history) + 1, EPOCHS + 1):
        start = time.monotonic()
        indices = balanced_epoch_indices(train, SEED, epoch, draws)
        loader = DataLoader(dataset, batch_size=None, sampler=indices, num_workers=workers,
                            multiprocessing_context="spawn" if workers else None, pin_memory=True)
        losses = []
        for step, (ct, ids, labels) in enumerate(loader, 1):
            value = float(optimize(backbone, decoder, optimizer, ct.cuda(non_blocking=True)[None, None],
                                   ids.cuda(non_blocking=True), labels.cuda(non_blocking=True)))
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
            schedule.step()
            losses.append(value)
            if step in (1, 8, 16) or step % 64 == 0:
                print(f"epoch {epoch} {step}/{draws} loss={np.mean(losses[-64:]):.4f} "
                      f"elapsed={time.monotonic() - start:.1f}s", flush=True)
        history.append(dict(epoch=epoch, draws=draws, mean_loss=float(np.mean(losses)),
                            seconds=time.monotonic() - start))
        atomic_checkpoint(path, dict(backbone_stage=stage, decoder=decoder.state_dict(), recipe=recipe,
                                     optimizer=optimizer.state_dict(), schedule=schedule.state_dict(), history=history))
        atomic_json(OUTPUT / "training_history.json", history)

    backbone.eval()
    backbone.set_grad_checkpointing(False)
    decoder.eval()
    arms = {}
    arms[size], images = measure_arm(backbone, decoder, dataset, development, test, predictor)
    atomic_json(OUTPUT / "metrics.json", dict(report, status="scoring_baseline", arms=arms))
    w044_comparison(OUTPUT / "w044_gt_vs_wide_pred_contrast.png", images, version=10, stretch=True,
                    prediction_title=f"v10 {size}³ unfolded ink prediction")
    atomic_checkpoint(WEIGHTS / f"calibrated_{size}.pt", dict(backbone_stage=stage, decoder=decoder.state_dict(),
                      recipe=recipe, calibration=arms[size]["calibration"]))
    baseline = torch.load(BASE_WEIGHTS / "verified/last.pt", map_location="cpu", weights_only=True)
    backbone.load_state_dict(baseline["backbone_stage"], strict=False)
    decoder.load_state_dict(baseline["decoder"])
    arms[WINDOW], _ = measure_arm(backbone, decoder, WideCrops(train, WINDOW, np.zeros(3, int), {}),
                                 development, test, predict)
    atomic_json(OUTPUT / "metrics.json", dict(report, status="complete", arms=arms))


def measure_arm(backbone, decoder, dataset, development, test, forward):
    calibration = calibrate(backbone, decoder, dataset, forward)
    results, images = evaluate(backbone, decoder, dataset, development, test, forward, calibration["logit_shift"])
    return dict(calibration=calibration, **results), images


def write_summary(size):
    metrics = json.loads((OUTPUT / "metrics.json").read_text())
    image = OUTPUT / "w044_gt_vs_wide_pred_contrast.png"
    if metrics["status"] != "complete" or metrics["selected_crop_size"] != size or not image.is_file():
        raise ValueError("The requested wider-context benchmark and image must be complete")
    report = ROOT / "docs/ink3d_v10_wide_context.md"
    heading = "\n## Frozen holdout results\n"
    lines = [
        "| Holdout | Input | Surface AUROC | AP | Positive rate at 0.5 | Median thickness (voxels) | Spill at 0.5 | Spill at 75% recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for holdout in ("w044", "PHerc0814"):
        for width in (WINDOW, size):
            m = metrics["arms"][str(width)][holdout]
            thickness = m["normal_width_at_05"]["median_voxel_samples"]
            thickness = "—" if thickness is None else f"{thickness:g}"
            lines.append(f"| {holdout} | {width}³ | {m['auroc']:.4f} | {m['ap']:.4f} | "
                         f"{m['predicted_positive_rate_at_05']:.2%} | {thickness} | "
                         f"{m['spill_fraction_at_05']:.2%} | {m['spill_fraction']:.2%} |")
    lines.extend(["", "| PHerc0814 input | Reviewed voxels | Voxel AUROC | Voxel AP | Voxel positive rate at 0.5 |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for width in (WINDOW, size):
        m = metrics["arms"][str(width)]["PHerc0814"]["reviewed_voxels"]
        lines.append(f"| {width}³ | {m['pixels']:,} | {m['auroc']:.4f} | {m['ap']:.4f} | "
                     f"{m['predicted_positive_fraction_at_05']:.2%} |")
    lines.extend(["", "The archived 128³ surface reference is 0.5805 AUROC / 0.5237 AP on w044 "
                  "and 0.6310 AUROC / 0.4954 AP on PHerc0814. The table uses the shared reevaluation "
                  "of the archived verified-blank checkpoint.", ""])
    intro = report.read_text().split(heading, 1)[0]
    report.write_text(intro.rstrip() + "\n" + heading + "\n" + "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "train", "report"))
    parser.add_argument("size", choices=(192, 256), type=int)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "probe":
        probe(args.size)
    elif args.mode == "train":
        run(args.size, args.workers)
    else:
        write_summary(args.size)


if __name__ == "__main__":
    main()
