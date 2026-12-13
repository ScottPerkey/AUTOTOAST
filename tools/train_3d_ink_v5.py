"""Training loop for the audited reviewed volumetric ink datasets."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from pipeline.profiles import ROOT
from tools.prepare_3d_ink_v5 import WINDOW, validate_rows
from tools.train_3d_ink import (
    InkUNet3D, WEIGHT_DECAY, atomic_checkpoint, balanced_sampler, calibrated_pos_weight,
    ct_features, masked_loss, mixed_precision, normal_slab_logits, normalize_ct,
)

CHECKPOINTS = ROOT / "checkpoints/ink3d_v5"
V6_CHECKPOINTS = ROOT / "checkpoints/ink3d_v6"
AUX_WEIGHT = 0.25
NORMAL_OFFSETS = (-1.5, -1, -0.5, 0, 0.5, 1, 1.5)


def read_manifest(directory, variant, *, version=5):
    path = directory / "manifest.json"
    data = path.read_bytes()
    manifest = json.loads(data)
    if version == 6:
        from tools.prepare_3d_ink_v6 import validate_v6

        validate_v6(manifest)
        if variant != "reviewed":
            raise ValueError("The strict v6 holdout accepts only reviewed training sources")
    else:
        validate_rows(manifest)
    if variant == "reviewed+studio":
        if manifest["audit"]["studio_holdout_rows"] or not manifest["audit"]["studio_eligible_for_w044"]:
            raise ValueError("Studio Soft-loss inherited w044 training rows. This arm fails the holdout exclusion audit.")
        subset = (directory / "studio_subset.json").read_bytes()
        distilled = json.loads(subset)
        if distilled["audit"] != manifest["audit"]:
            raise ValueError("The Studio subset and reviewed manifest have different exclusion audits")
        manifest["rows"].extend(distilled["rows"])
        validate_rows(manifest)
        data += subset
    return manifest["rows"], sha256(data).hexdigest()


def augment_geometry(ct, xyz):
    permutation = tuple(random.sample(range(3), 3))
    flips = tuple(a for a in range(3) if random.getrandbits(1))
    ct = np.flip(ct.transpose(permutation), flips)
    point_axes = [2 - a for a in permutation[::-1]]
    signs = np.array([-1 if a in flips else 1 for a in (2, 1, 0)], dtype=np.int32)
    shift = np.where(signs < 0, WINDOW - 1, 0)
    return ct, xyz[:, point_axes] * signs + shift, point_axes, signs, shift


class ReviewedCrops(Dataset):
    def __init__(self, directory, rows):
        self.directory = directory
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with np.load(self.directory / row["file"], allow_pickle=False) as crop:
            ct = crop["ct"]
            weight = crop["loss_weight"]
            zyx = np.nonzero(weight)
            weights = weight[zyx].astype(np.float32)
            targets = crop["ink_target"][zyx].astype(np.float32)
            xyz = np.stack(zyx[::-1], axis=1)
            support = crop["aux_keep"]
            points, normals, labels = (crop[key][support] for key in ("points", "normals", "labels"))
        ct, xyz, axes, signs, shift = augment_geometry(ct, xyz)
        xyz = xyz.astype(np.int64)
        indices = np.ravel_multi_index(xyz[:, ::-1].T, (WINDOW,) * 3)
        reviewed = weights == 1
        gap = weights == 0.5
        if (not np.all(reviewed | gap) or np.any(targets[gap])
                or int(gap.sum()) != row.get("gap_supervised", 0)
                or int(reviewed.sum()) != row["pos_supervised"] + row["neg_supervised"]
                or int(np.count_nonzero(targets[reviewed] >= 0.5)) != row["pos_supervised"]):
            raise ValueError(f"Wrong supervised voxel counts: {row['file']}")
        points = (points[:, axes] * signs + shift).astype(np.float32)
        normals = (normals[:, axes] * signs).astype(np.float32)
        return (torch.from_numpy(np.ascontiguousarray(ct)), torch.from_numpy(indices),
                torch.from_numpy(targets), torch.from_numpy(weights), torch.from_numpy(points),
                torch.from_numpy(normals), torch.from_numpy(labels), row["voxel_um"], row["scan"],
                row["pos_supervised"] + row["neg_supervised"])


def scanner_augmentation(ct):
    gamma = random.uniform(0.8, 1.25)
    ct = ct.sign() * ct.abs().pow(gamma)
    return (ct * random.uniform(0.75, 1.30) + random.uniform(-0.25, 0.25)
            + torch.randn_like(ct) * random.uniform(0, 0.035))


def loss_and_counts(outputs, indices, targets, weights, points, normals, labels, pos_weight, shift):
    logits = outputs["ink_logits"]
    exact = logits.flatten()[indices].float()
    shifted = exact - shift
    # The weighted BCE estimates shifted log odds. Apply the same correction
    # in Dice, epoch diagnostics and raw-CT inference.
    bce = F.binary_cross_entropy_with_logits(exact, targets, pos_weight=pos_weight, reduction="none")
    bce = (bce * weights).sum() / weights.sum()
    prob = shifted.sigmoid()
    dice = 1 - (2 * (prob * targets * weights).sum() + 1e-5) / (((prob + targets) * weights).sum() + 1e-5)
    pooled = normal_slab_logits(logits, points, normals, NORMAL_OFFSETS)
    surface = masked_loss(pooled - shift, labels, torch.ones_like(labels))
    return bce + dice + AUX_WEIGHT * surface, ((shifted.detach() >= 0) & (weights == 1)).sum()


def balanced_tail(by_scroll):
    distributions = [np.unique(np.concatenate(group), return_counts=True) for group in by_scroll.values()]
    thresholds, indices = np.unique(np.concatenate([v for v, _ in distributions]), return_inverse=True)
    weights = np.concatenate([counts / counts.sum() for _, counts in distributions]) / len(distributions)
    mass = np.bincount(indices, weights=weights)
    return thresholds, np.cumsum(mass[::-1])[::-1]


@torch.inference_mode()
def export_calibrated(dataset, output, variant, device, *, version=5, max_spill=None):
    """Fit the global 0.5 operating point using only supervised training voxels."""
    from tools.infer_3d_ink import load_checkpoint

    rows, digest = read_manifest(dataset, variant, version=version)
    model, state = load_checkpoint(output / "last.pt", device)
    if state["version"] != version or state["manifest_sha256"] != digest or state["recipe"]["smoke"]:
        raise ValueError("Calibration requires a matching full reviewed checkpoint")
    if state["epoch"] != state["recipe"]["planned_epochs"]:
        raise ValueError("Calibration requires the final epoch")
    by_scroll = defaultdict(list)
    spill_by_scroll = defaultdict(list)
    positives, annotated = Counter(), Counter()
    for row in rows:
        if row["split"] != "train":
            continue
        scan = row["scan"]
        with np.load(dataset / row["file"], allow_pickle=False) as crop:
            ct = ct_features(torch.from_numpy(crop["ct"]).to(device)[None, None], model.input_channels)
            mask = crop["loss_weight"] == 1
            if max_spill is not None:
                positive = (crop["labels"] == 1) & crop["aux_keep"]
                points, normals = (torch.from_numpy(crop[key][positive]).to(device)
                                   for key in ("points", "normals"))
        spacing = torch.tensor([row["voxel_um"]], device=device)
        with mixed_precision(device):
            logits = model(ct, spacing)["ink_logits"][0, 0]
        by_scroll[scan].append(logits.float().cpu().numpy()[mask])
        if max_spill is not None:
            peaks = normal_slab_logits(logits[None, None], points, normals, (-6, -4, 4, 6))
            spill_by_scroll[scan].append(peaks.cpu().numpy())
        positives[scan] += row["pos_supervised"]
        annotated[scan] += int(mask.sum())

    thresholds, fraction = balanced_tail(by_scroll)
    if len(thresholds) < 2 or not np.isfinite(thresholds).all():
        raise ValueError("A constant or nonfinite model cannot calibrate its operating point")
    prevalence = float(np.mean([positives[s] / annotated[s] for s in annotated]))
    operating = int(np.argmin(np.abs(fraction - prevalence)))
    shift = float(thresholds[operating])
    if operating:
        shift = (float(thresholds[operating - 1]) + shift) / 2
    calibration = dict(method="match_scroll_balanced_training_prevalence_at_0.5",
                       threshold=0.5, logit_shift=shift,
                       class_weight_only_logit_shift=state["ink_logit_shift"],
                       balanced_prevalence=prevalence, balanced_positive_fraction=float(fraction[operating]),
                       annotated_voxels=dict(annotated))
    filename = "calibrated.pt"
    if max_spill is not None:
        peaks, tail = balanced_tail(spill_by_scroll)
        if not np.isfinite(peaks).all():
            raise ValueError("Training spill scores are nonfinite")
        # Move the threshold only as far as the training spill constraint requires.
        boundary = int(np.count_nonzero(tail > max_spill))
        if boundary:
            upper = float(peaks[boundary]) if boundary < len(peaks) else float(peaks[-1]) + 1e-4
            shift = max(shift, (float(peaks[boundary - 1]) + upper) / 2)
        exact_index = int(np.searchsorted(thresholds, shift))
        spill_index = int(np.searchsorted(peaks, shift))
        calibration.update(method="match_training_prevalence_with_training_spill_cap",
                           logit_shift=shift, max_training_spill=max_spill,
                           balanced_positive_fraction=float(fraction[exact_index]) if exact_index < len(fraction) else 0.0,
                           balanced_spill_fraction=float(tail[spill_index]) if spill_index < len(tail) else 0.0)
        filename = "spill_calibrated.pt"
    state.update(ink_logit_shift=shift, calibration=calibration)
    del state["optimizer"], state["scheduler"]
    atomic_checkpoint(output / filename, state)
    print(json.dumps(calibration, allow_nan=False), flush=True)


def run(args):
    from tools.eval_3d_unfolded import evaluate_w044

    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("GPU training requires bfloat16 support")
    if args.batch_size != 1 or args.width < 4 or args.width % 4 or args.workers < 0 or args.epochs < 1:
        raise ValueError("Use batch size 1, positive epochs, width divisible by 4 and nonnegative workers")
    torch.set_num_threads(2)
    version = 6 if args.v6 else 5
    rows, digest = read_manifest(args.dataset, args.variant, version=version)
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    positives = sum(row["pos_supervised"] for row in train)
    negatives = sum(row["neg_supervised"] for row in train)
    weight = calibrated_pos_weight(positives, negatives)
    pos_weight = torch.tensor(weight, device=device)
    shift = float(np.log(weight))
    draws = len(train) if args.draws_per_epoch is None else args.draws_per_epoch
    if args.smoke:
        draws = min(4, draws)
    if draws < 1:
        raise ValueError("Draws per epoch must be positive")

    # Packing 2³ voxels into channels preserves their values and produces one
    # logit per native voxel while the U-Net processes a 64³ feature grid.
    config = dict(width=args.width, architecture="se_aspp", input_stride=2, predict_sheet=False)
    if version == 6:
        config["input_channels"] = 3
    recipe = dict(variant=args.variant, seed=args.seed, weight_decay=WEIGHT_DECAY,
                  draws_per_epoch=draws, normal_aux_weight=AUX_WEIGHT, planned_epochs=args.epochs,
                  ink_pos_weight=weight, pos_supervised=positives, neg_supervised=negatives,
                  scroll_sampling={scan: 1 / len({row["scan"] for row in train})
                                   for scan in sorted({row["scan"] for row in train})},
                  optimizer="AdamW", initial_lr=3e-4, schedule="cosine", smoke=args.smoke)
    torch.manual_seed(args.seed)
    model = InkUNet3D(**config).to(device=device, memory_format=torch.channels_last_3d)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["initial_lr"], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    path = args.output / "last.pt"
    metrics_path = args.output / "metrics.jsonl"
    start = 1
    if args.resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["version"] != version or state["manifest_sha256"] != digest
                or state["model_config"] != config or state["recipe"] != recipe):
            raise ValueError("Resume requires the same data, schedule and model settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["epoch"] + 1
        existing = metrics_path.read_text().splitlines() if metrics_path.exists() else []
        completed = [json.loads(line) for line in existing[:state["epoch"] - 1]]
        completed.append(state["metrics"])
        if [row["epoch"] for row in completed] != list(range(1, start)):
            raise ValueError("Metrics before the resume checkpoint are incomplete")
        temporary = metrics_path.with_suffix(".partial")
        temporary.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in completed))
        temporary.replace(metrics_path)
    elif path.exists() or metrics_path.exists():
        raise FileExistsError(f"Use --resume or a new training directory: {args.output}")
    arch = (torch.cuda.get_device_properties(device).gcnArchName
            if device.type == "cuda" and torch.version.hip else None)
    print(json.dumps(dict(backend=torch.version.hip, architecture=arch, model=config, recipe=recipe,
                          manifest_sha256=digest, train_cubes=len(train), holdout_cubes=len(test))), flush=True)

    for epoch in range(start, args.epochs + 1):
        seed = args.seed + epoch
        random.seed(seed)
        torch.manual_seed(seed)
        sampler = balanced_sampler(train, torch.Generator().manual_seed(seed), draws=draws)
        loader = DataLoader(ReviewedCrops(args.dataset, train), batch_size=None, sampler=sampler,
                            num_workers=args.workers, generator=torch.Generator().manual_seed(seed))
        model.train()
        totals = torch.zeros(2, device=device)
        count = 0
        sampled = Counter()
        lr = optimizer.param_groups[0]["lr"]
        for step, sample in enumerate(loader, 1):
            ct, indices, targets, weights, points, normals, labels, spacing, scan, reviewed = sample
            sampled[scan] += 1
            count += reviewed
            ct, indices, targets, weights, points, normals, labels = (
                a.to(device) for a in (ct, indices, targets, weights, points, normals, labels)
            )
            tensor = scanner_augmentation(normalize_ct(ct[None, None]))
            if version == 6:
                tensor = ct_features(tensor, model.input_channels)
            spacing = torch.tensor([spacing], device=device)
            optimizer.zero_grad(set_to_none=True)
            with mixed_precision(device):
                outputs = model(tensor, spacing)
            loss, predicted_positive = loss_and_counts(
                outputs, indices, targets, weights, points, normals, labels, pos_weight, shift,
            )
            loss.backward()
            optimizer.step()
            totals += torch.stack((loss.detach(), predicted_positive))
            if step == 1 or step % 32 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} loss={loss.item():.5f}", flush=True)
        scheduler.step()
        mean, predicted = totals.tolist()
        holdout, _ = evaluate_w044(model, args.dataset, test if not args.smoke else test[:4], device, shift)
        metrics = dict(epoch=epoch, lr=lr, train_loss=mean / draws, train_cubes_by_scroll=dict(sampled),
                       train_pred_positive_fraction_at_05=predicted / count, holdout=holdout)
        state = dict(version=version, epoch=epoch, model=model.state_dict(), model_config=config,
                     window_size=WINDOW, ct_normalization="zscore", ink_logit_shift=shift,
                     recipe=recipe, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     manifest_sha256=digest, metrics=metrics)
        atomic_checkpoint(path, state)
        with metrics_path.open("a") as stream:
            stream.write(json.dumps(metrics, allow_nan=False) + "\n")
        print(json.dumps(metrics, allow_nan=False), flush=True)


    if not args.smoke:
        export_calibrated(args.dataset, args.output, args.variant, device, version=version)
