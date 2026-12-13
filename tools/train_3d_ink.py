"""Train a voxel-spacing-conditioned 3D ink and sheet model on offline cubes."""

import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
from functools import lru_cache
import json
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.common import ensure_environment

if __name__ == "__main__":
    ensure_environment()

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from pipeline.profiles import ROOT
from tools.distill_3d_ink import CUBE, DATASET, TRAINING_ROOTS, load_manifest

CHECKPOINTS = ROOT / "checkpoints/ink3d_distilled_v3"
WEIGHT_DECAY = 1e-3
TARGETS = ("ink_target", "sheet_target")


def normalize_ct(ct, mode="zscore"):
    ct = ct.float()
    if mode == "unit":
        return ct / 255.0
    if mode != "zscore":
        raise ValueError(f"Unknown CT normalization: {mode}")
    std, mean = torch.std_mean(ct, dim=(-3, -2, -1), correction=0, keepdim=True)
    return (ct - mean) / std.clamp_min(1e-3)


@lru_cache(maxsize=8)
def gaussian_kernel(sigma, device):
    radius = int(4 * sigma)
    offsets = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (offsets / sigma).square())
    return kernel / kernel.sum()


def gaussian_blur(ct, sigma):
    kernel = gaussian_kernel(sigma, ct.device)
    radius = len(kernel) // 2
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[4 - axis] = len(kernel)
        pad = [0] * 6
        pad[2 * axis:2 * axis + 2] = [radius, radius]
        ct = F.conv3d(F.pad(ct, pad, mode="replicate"), kernel.reshape(shape))
    return ct


def ct_features(ct, input_channels, normalization="zscore"):
    ct = normalize_ct(ct, normalization)
    # The v8 model computes its learned U-Net input from this single CT channel.
    if input_channels in (1, 18):
        return ct
    padded = F.pad(ct, (1, 1, 1, 1, 1, 1), mode="replicate")
    dz = (padded[:, :, 2:, 1:-1, 1:-1] - padded[:, :, :-2, 1:-1, 1:-1]) * 0.5
    dy = (padded[:, :, 1:-1, 2:, 1:-1] - padded[:, :, 1:-1, :-2, 1:-1]) * 0.5
    dx = (padded[:, :, 1:-1, 1:-1, 2:] - padded[:, :, 1:-1, 1:-1, :-2]) * 0.5
    gradient = (dx.square() + dy.square() + dz.square()).sqrt()
    ridge = gaussian_blur(ct, 1.0) - gaussian_blur(ct, 2.5)
    return torch.cat((ct, normalize_ct(gradient), normalize_ct(ridge)), dim=1)


def calibrated_pos_weight(positive, negative, *, maximum=4.0):
    if positive <= 0 or negative <= 0:
        raise ValueError("Calibration needs both positive and negative supervised voxels")
    return float(np.clip(negative / positive, 1.0, maximum))


def legacy_class_counts(dataset, rows):
    positive = negative = 0
    for row in rows:
        with np.load(dataset / row["file"], allow_pickle=False) as cube:
            mask = cube["loss_weight"] > 0
            ink = cube["ink_target"][mask] >= 0.5
            count = int(np.count_nonzero(ink))
            positive += count
            negative += len(ink) - count
    return positive, negative


class SE3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels // 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Conv3d(channels, hidden, 1), nn.SiLU(),
            nn.Conv3d(hidden, channels, 1), nn.Sigmoid(),
        )

    def forward(self, features):
        return features * self.gate(features)


class ASPP3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv3d(channels, channels, 3, dilation=dilation, padding=dilation, bias=False),
                nn.GroupNorm(4, channels), nn.SiLU(),
            )
            for dilation in (1, 2, 4)
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(3 * channels, channels, 1, bias=False),
            nn.GroupNorm(4, channels), nn.SiLU(), nn.Dropout3d(0.1),
        )

    def forward(self, features):
        return features + self.fuse(torch.cat([branch(features) for branch in self.branches], dim=1))


class ResidualFiLM(nn.Module):
    def __init__(self, in_channels, channels, embedding, *, attention):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(4, channels)
        self.norm2 = nn.GroupNorm(4, channels)
        self.film = nn.Linear(embedding, 2 * channels)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.attention = SE3D(channels) if attention else nn.Identity()
        self.skip = (nn.Identity() if in_channels == channels
                     else nn.Conv3d(in_channels, channels, 1, bias=False))

    def forward(self, x, spacing):
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        scale, bias = self.film(spacing).to(h.dtype).chunk(2, dim=1)
        h = h * (1 + scale[..., None, None, None]) + bias[..., None, None, None]
        return F.silu(self.attention(h) + self.skip(x))


class BottleneckFiLM(nn.Module):
    """A 3D residual bottleneck with voxel-spacing conditioning."""

    def __init__(self, in_channels, channels, embedding):
        super().__init__()
        inner = channels // 2
        self.body = nn.Sequential(
            nn.Conv3d(in_channels, inner, 1, bias=False), nn.GroupNorm(4, inner), nn.SiLU(),
            nn.Conv3d(inner, inner, 3, padding=1, bias=False), nn.GroupNorm(4, inner), nn.SiLU(),
            nn.Conv3d(inner, channels, 1, bias=False), nn.GroupNorm(4, channels),
        )
        self.film = nn.Linear(embedding, 2 * channels)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.skip = (nn.Identity() if in_channels == channels
                     else nn.Conv3d(in_channels, channels, 1, bias=False))

    def forward(self, x, spacing):
        residual = self.body(x)
        scale, bias = self.film(spacing).to(residual.dtype).chunk(2, dim=1)
        residual = residual * (1 + scale[..., None, None, None]) + bias[..., None, None, None]
        return F.silu(self.skip(x) + residual)


class InkUNet3D(nn.Module):
    """Four-level residual U-Net with scale and bias modulation at each level."""

    def __init__(self, width=8, architecture="se_aspp", input_stride=1, predict_sheet=True,
                 input_channels=1):
        super().__init__()
        if architecture not in ("residual", "se_aspp", "deep_residual"):
            raise ValueError(f"Unknown architecture: {architecture}")
        attention = architecture == "se_aspp"
        deep = architecture == "deep_residual"
        embedding = 32
        self.spacing = nn.Sequential(nn.Linear(1, embedding), nn.SiLU(),
                                     nn.Linear(embedding, embedding), nn.SiLU())
        channels = [width * scale for scale in ((1, 2, 3, 4) if deep else (1, 2, 4, 8))]
        if input_stride not in ((1, 2, 4) if deep or input_channels == 18 else (1, 2)):
            raise ValueError("Unsupported input stride")
        if input_channels not in (1, 3, 18):
            raise ValueError("Expected 1, 3 or 18 input channels")
        self.input_stride = input_stride
        self.input_channels = input_channels
        stem_size = 1 if deep or input_channels == 18 else 3
        self.stem = nn.Conv3d(input_channels * input_stride**3, width, stem_size,
                              padding=stem_size // 2)
        if deep:
            self.encoder = nn.ModuleList(BottleneckFiLM(c, c, embedding) for c in channels)
            self.encoder_refine = nn.ModuleList(BottleneckFiLM(c, c, embedding) for c in channels)
        else:
            self.encoder = nn.ModuleList(ResidualFiLM(c, c, embedding, attention=attention) for c in channels)
            self.encoder_refine = None
        self.down = nn.ModuleList(nn.Conv3d(a, b, 2, stride=2)
                                  for a, b in zip(channels[:-1], channels[1:]))
        dec_channels = channels[::-1]
        self.up = nn.ModuleList(nn.Conv3d(a, b, 1)
                                for a, b in zip(dec_channels[:-1], dec_channels[1:]))
        if deep:
            self.decoder = nn.ModuleList(BottleneckFiLM(2 * c, c, embedding) for c in dec_channels[1:])
        else:
            self.decoder = nn.ModuleList(ResidualFiLM(2 * c, c, embedding, attention=attention)
                                         for c in dec_channels[1:])
        self.bottleneck = ASPP3D(channels[-1]) if attention else nn.Identity()
        self.ink = nn.Conv3d(width, input_stride**3, 1)
        self.sheet = nn.Conv3d(width, input_stride**3, 1) if predict_sheet else None

    def pack_voxels(self, ct):
        stride = self.input_stride
        batch, channels, z, y, x = ct.shape
        grid = ct.reshape(batch, channels, z // stride, stride, y // stride, stride, x // stride, stride)
        return grid.permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(
            batch, channels * stride**3, z // stride, y // stride, x // stride
        )

    def unpack_voxels(self, values):
        stride = self.input_stride
        batch, _, z, y, x = values.shape
        grid = values.reshape(batch, stride, stride, stride, z, y, x)
        return grid.permute(0, 4, 1, 5, 2, 6, 3).reshape(batch, 1, z * stride, y * stride, x * stride)

    def forward(self, ct, voxel_um):
        spacing = self.spacing(torch.log2(voxel_um.reshape(-1, 1) / 9.0))
        if self.input_stride > 1:
            ct = self.pack_voxels(ct).contiguous(memory_format=torch.channels_last_3d)
        current = self.stem(ct)
        skips = []
        for level, (down, block) in enumerate(zip(self.down, self.encoder[:-1])):
            current = block(current, spacing)
            if self.encoder_refine is not None:
                current = self.encoder_refine[level](current, spacing)
            skips.append(current)
            current = down(current)
        current = self.bottleneck(self.encoder[-1](current, spacing))
        if self.encoder_refine is not None:
            current = self.encoder_refine[-1](current, spacing)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            current = F.interpolate(up(current), size=skip.shape[2:], mode="nearest")
            current = block(torch.cat((current, skip), dim=1), spacing)
        output = {"ink_logits": self.ink(current)}
        if self.sheet is not None:
            output["sheet_logits"] = self.sheet(current)
        if self.input_stride > 1:
            output = {name: self.unpack_voxels(values) for name, values in output.items()}
        return output


class Cubes(Dataset):
    def __init__(self, dataset, rows, augment=False):
        self.dataset = dataset
        self.rows = rows
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with np.load(self.dataset / row["file"], allow_pickle=False) as data:
            arrays = [data[key] for key in ("ct_uint8", *TARGETS, "loss_weight")]
            spacing = np.float32(data["voxel_um"].item())
        if (any(array.shape != (CUBE,) * 3 for array in arrays)
                or not np.isclose(spacing, row["voxel_um"])):
            raise ValueError(f"Cube metadata differs from manifest: {row['file']}")
        if self.augment:
            axes = random.choice(((0, 1), (0, 2), (1, 2)))
            turns = random.randrange(4)
            flips = tuple(axis for axis in range(3) if random.getrandbits(1))
            arrays = [np.flip(np.rot90(a, turns, axes), flips) for a in arrays]
        ct = arrays[0].astype(np.float32) / 255
        if self.augment:
            ct = np.clip(ct ** random.uniform(0.75, 1.35) * random.uniform(0.85, 1.15)
                         + random.uniform(-0.08, 0.08), 0, 1)
        arrays[0] = ct
        return (*[torch.from_numpy(np.ascontiguousarray(a))[None] for a in arrays], spacing, row["scan"])


def masked_loss(logits, target, weight, pos_weight=None):
    logits, target, weight = logits.float(), target.float(), weight.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pos_weight)
    bce = (bce * weight).sum() / weight.sum().clamp_min(1)
    probability = logits.sigmoid()
    overlap = (probability * target * weight).sum()
    mass = ((probability + target) * weight).sum()
    return bce + 1 - (2 * overlap + 1e-5) / (mass + 1e-5)


def normal_slab_logits(logits, points, normals, offsets):
    """Sample one ZYX crop at native-grid XYZ surface points and pool along normals."""
    steps = logits.new_tensor(offsets, dtype=torch.float32)
    coords = points[None] + steps[:, None, None] * normals[None]
    extent = logits.new_tensor(logits.shape[-3:][::-1], dtype=torch.float32) - 1
    grid = (2 * coords / extent - 1)[None, :, None, :, :]
    sampled = F.grid_sample(logits.float(), grid, padding_mode="border", align_corners=True)
    return sampled[0, 0, :, 0, :].amax(dim=0)


def normal_tolerant_ink_loss(logits, exact_loss, points, normals, labels, pos_weight, *, margin=0):
    """Retain exact voxel supervision while adding a ±1.5-voxel surface loss."""
    extent = points.new_tensor(logits.shape[-3:][::-1]) - 1
    support = ((points >= margin + 1.5) & (points <= extent - margin - 1.5)).all(dim=1)
    if not support.any():
        return exact_loss
    pooled = normal_slab_logits(
        logits, points[support], normals[support], (-1.5, -1, -0.5, 0, 0.5, 1, 1.5)
    )
    surface = masked_loss(pooled, labels[support], torch.ones_like(labels[support]), pos_weight)
    return (exact_loss + surface) / 2


class Validation:
    """Accumulate global soft Dice and 4096-bin hard Dice and AUROC."""

    def __init__(self):
        self.hist = np.zeros((2, 2, 4096), dtype=np.int64)
        self.overlap = np.zeros(2)
        self.mass = np.zeros(2)

    def add(self, outputs, targets, weight):
        mask = weight.numpy().astype(bool)
        for i, (head, target) in enumerate(zip(("ink_logits", "sheet_logits"), targets)):
            prob = outputs[head].float().sigmoid().cpu().numpy()[mask]
            truth = target.numpy()[mask].astype(np.float32)
            self.overlap[i] += np.dot(prob, truth)
            self.mass[i] += prob.sum() + truth.sum()
            bins = np.minimum((prob * 4096).astype(np.int32), 4095)
            counts = np.bincount(bins + 4096 * (truth >= 0.5), minlength=8192)
            self.hist[i] += counts.reshape(2, 4096)

    def metrics(self):
        values = {}
        for i, name in enumerate(("ink", "sheet")):
            negative, positive = self.hist[i]
            tp = positive[2048:].sum()
            pos, neg = positive.sum(), negative.sum()
            denom = pos + tp + negative[2048:].sum()
            values[f"{name}_dice"] = float(2 * tp / denom) if denom else None
            values[f"{name}_soft_dice"] = float(2 * self.overlap[i] / self.mass[i])
            paired = np.dot(positive, np.cumsum(negative) - 0.5 * negative)
            values[f"{name}_auroc"] = float(paired / (float(pos) * neg)) if pos and neg else None
            values[f"{name}_positive_voxels"] = int(pos)
        return values


def mixed_precision(device):
    return (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda" else nullcontext())


def atomic_checkpoint(path, state):
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def smoke_rows(rows, seed):
    by_scan = {scan: [row for row in rows if row["scan"] == scan] for scan in TRAINING_ROOTS}
    sampler = random.Random(seed)
    return [row for group in by_scan.values() for row in sampler.sample(group, min(len(group), 4))]


def balanced_sampler(rows, generator, *, draws=None):
    counts = Counter(row["scan"] for row in rows)
    weights = [1 / counts[row["scan"]] for row in rows]
    return WeightedRandomSampler(weights, num_samples=len(rows) if draws is None else draws,
                                 replacement=True, generator=generator)


def run_legacy(args):
    if args.epochs < 1 or args.width < 4 or args.width % 4 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("Use positive epochs and batch size, nonnegative workers, and width divisible by 4")
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("GPU training requires a PyTorch accelerator with bfloat16 support")
    torch.set_num_threads(2)
    rows, digest = load_manifest(args.dataset)
    partitions = {split: [row for row in rows if row["split"] == split] for split in ("train", "val")}
    for split, group in partitions.items():
        if {row["scan"] for row in group} != set(TRAINING_ROOTS):
            raise ValueError(f"Both scrolls must contribute to the {split} split")
    if args.smoke:
        partitions = {split: smoke_rows(group, args.seed) for split, group in partitions.items()}
    model_config = {"width": args.width, "architecture": "se_aspp"}
    last = args.output / "last.pt"
    state = torch.load(last, map_location="cpu", weights_only=True) if args.resume else None
    weight = (state["recipe"]["ink_pos_weight"] if state is not None
              else calibrated_pos_weight(*legacy_class_counts(args.dataset, partitions["train"])))
    recipe = dict(seed=args.seed, batch_size=args.batch_size, workers=args.workers,
                  smoke=args.smoke, ink_pos_weight=weight,
                  weight_decay=WEIGHT_DECAY, scroll_sampling={scan: 0.5 for scan in TRAINING_ROOTS},
                  precision="bfloat16" if device.type == "cuda" else "float32")
    ink_pos_weight = torch.tensor(weight, device=device)
    torch.manual_seed(args.seed)
    model = InkUNet3D(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=WEIGHT_DECAY)
    first_epoch, best = 1, -1.0
    if state is not None:
        if (state["version"] != 2 or state["manifest_sha256"] != digest or state["model_config"] != model_config
                or state["recipe"] != recipe):
            raise ValueError("Checkpoint dataset, architecture or training settings differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch, best = state["epoch"] + 1, state["best_balanced_ink_score"]
    elif last.exists() or (args.output / "metrics.jsonl").exists():
        raise FileExistsError(f"Use --resume or choose a new output directory: {args.output}")

    print(json.dumps(dict(backend=torch.version.hip, device=str(device),
                          architecture=(torch.cuda.get_device_properties(device).gcnArchName
                                        if device.type == "cuda" and torch.version.hip else None),
                          manifest_sha256=digest, recipe=recipe, model=model_config,
                          first_epoch=first_epoch, planned_epochs=args.epochs,
                          counts={key: len(group) for key, group in partitions.items()})), flush=True)
    train = Cubes(args.dataset, partitions["train"], augment=True)
    val = {
        scan: DataLoader(Cubes(args.dataset, [r for r in partitions["val"] if r["scan"] == scan]),
                         batch_size=args.batch_size, num_workers=args.workers)
        for scan in TRAINING_ROOTS
    }
    for epoch in range(first_epoch, args.epochs + 1):
        random.seed(args.seed + epoch)
        generator = torch.Generator().manual_seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        sampler = balanced_sampler(train.rows, generator)
        batches = DataLoader(train, batch_size=args.batch_size, sampler=sampler,
                             generator=torch.Generator().manual_seed(args.seed + epoch),
                             num_workers=args.workers)
        model.train()
        train_loss = torch.zeros((), device=device)
        sampled = Counter()
        for step, (ct, ink, sheet, weight, spacing, scans) in enumerate(batches, 1):
            sampled.update(scans)
            ct, ink, sheet, weight, spacing = (a.to(device) for a in (ct, ink, sheet, weight, spacing))
            optimizer.zero_grad(set_to_none=True)
            with mixed_precision(device):
                outputs = model(ct, spacing)
            loss = (masked_loss(outputs["ink_logits"], ink, weight, ink_pos_weight)
                    + masked_loss(outputs["sheet_logits"], sheet, weight)) / 2
            loss.backward()
            optimizer.step()
            train_loss += loss.detach()
            if step == 1 or step % 50 == 0:
                print(f"epoch {epoch} step {step}/{len(batches)} loss={loss.item():.5f}", flush=True)
        model.eval()
        overall = Validation()
        metrics = dict(epoch=epoch, train_loss=train_loss.item() / len(batches),
                       train_cubes_by_scroll=dict(sampled))
        with torch.inference_mode():
            for scan, loader in val.items():
                validation = Validation()
                for ct, ink, sheet, weight, spacing, _ in loader:
                    with mixed_precision(device):
                        outputs = model(ct.to(device), spacing.to(device))
                    validation.add(outputs, (ink, sheet), weight)
                overall.hist += validation.hist
                overall.overlap += validation.overlap
                overall.mass += validation.mass
                values = validation.metrics()
                for key in ("ink_auroc", "ink_dice"):
                    if values[key] is None:
                        raise ValueError(f"Undefined {key} for validation scroll {scan}")
                    metrics[f"{scan.lower()}_{key}"] = values[key]
        metrics.update(overall.metrics())
        for metric in ("auroc", "dice"):
            metrics[f"balanced_ink_{metric}"] = (
                sum(metrics[f"{scan.lower()}_ink_{metric}"] for scan in val) / len(val)
            )
        score = (metrics["balanced_ink_auroc"] + metrics["balanced_ink_dice"]) / 2
        metrics["balanced_ink_score"] = score
        improved = score > best
        best = max(best, score)
        state = dict(version=2, epoch=epoch, model=model.state_dict(), model_config=model_config,
                     optimizer=optimizer.state_dict(), recipe=recipe, metrics=metrics,
                     manifest_sha256=digest, best_balanced_ink_score=best)
        if improved:
            atomic_checkpoint(args.output / "best.pt", state)
        atomic_checkpoint(last, state)
        with (args.output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(metrics, allow_nan=False) + "\n")
        print(json.dumps(metrics, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from tools.prepare_3d_ink_v5 import DATASET as REVIEWED_DATASET
    from tools.prepare_3d_ink_v6 import DATASET as V6_DATASET
    from tools.prepare_3d_ink_v7 import DATASET as V7_DATASET
    from tools.train_3d_ink_v5 import (
        CHECKPOINTS as V5_CHECKPOINTS, V6_CHECKPOINTS, V7_CHECKPOINTS, V8_CHECKPOINTS, export_calibrated, run,
    )

    parser.add_argument("--dataset", type=Path)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--v6", action="store_true", help="Train with structural CT channels and inter-wrap negatives")
    version.add_argument("--v7", action="store_true", help="Train a deeper ResUNet on dense reviewed sheet bands")
    version.add_argument("--v8", action="store_true", help="Train on v7 crops with structure-tensor normal profiles")
    parser.add_argument("--variant", choices=("reviewed", "reviewed+studio"), default="reviewed")
    parser.add_argument("--export-calibrated", action="store_true",
                        help="Export a completed reviewed checkpoint with the training-only operating point")
    parser.add_argument("--max-training-spill", type=float,
                        help="Export a v6 operating point that also caps the training spill proxy")
    parser.add_argument("--draws-per-epoch", type=int)
    parser.add_argument("--legacy-v3", action="store_true", help="Use the distilled v3 training format")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3403)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Use up to four cubes per scan and split")
    parser.add_argument("--resume", action="store_true", help="Continue from last.pt")
    args = parser.parse_args()
    if args.max_training_spill is not None and (
        not args.export_calibrated or not 0 < args.max_training_spill < 1
    ):
        parser.error("--max-training-spill requires --export-calibrated and a fraction between 0 and 1")
    if (args.v6 or args.v7 or args.v8) and args.legacy_v3:
        parser.error("Reviewed and legacy-v3 formats are mutually exclusive")
    default_dataset = V7_DATASET if args.v7 or args.v8 else V6_DATASET if args.v6 else REVIEWED_DATASET
    args.dataset = args.dataset or default_dataset
    args.legacy_v3 = args.legacy_v3 or args.dataset.resolve() == DATASET
    args.v6 = args.v6 or args.dataset.resolve() == V6_DATASET
    args.v7 = args.v7 or (not args.v8 and args.dataset.resolve() == V7_DATASET)
    if sum((args.v6, args.v7, args.v8, args.legacy_v3)) > 1:
        parser.error("Selected dataset and training format are incompatible")
    if args.max_training_spill is not None and not args.v6:
        parser.error("--max-training-spill requires a v6 dataset")
    if args.legacy_v3 and args.dataset == REVIEWED_DATASET:
        args.dataset = DATASET
    args.dataset = args.dataset.resolve()
    args.version = 8 if args.v8 else 7 if args.v7 else 6 if args.v6 else 5
    checkpoints = {5: V5_CHECKPOINTS, 6: V6_CHECKPOINTS, 7: V7_CHECKPOINTS, 8: V8_CHECKPOINTS}[args.version]
    if args.legacy_v3:
        checkpoints = CHECKPOINTS
    args.output = args.output or (checkpoints / "smoke" if args.smoke else checkpoints)
    if args.epochs is None:
        args.epochs = 1 if args.smoke else {5: 15, 6: 18, 7: 20, 8: 20}[args.version]
    if args.width is None:
        args.width = 48 if args.v7 else 16 if args.v8 else 8
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Training already holds the output directory: {args.output}")
        if args.export_calibrated:
            if args.legacy_v3:
                parser.error("Calibration export requires a reviewed dataset")
            export_calibrated(args.dataset, args.output, args.variant, torch.device(args.device),
                              version=args.version, max_spill=args.max_training_spill)
        else:
            (run_legacy if args.legacy_v3 else run)(args)


if __name__ == "__main__":
    main()
