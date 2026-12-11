"""Train a voxel-spacing-conditioned 3D ink and sheet model on offline cubes."""

import argparse
from contextlib import nullcontext
import fcntl
from hashlib import sha256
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
from torch.utils.data import DataLoader, Dataset

from pipeline.profiles import ROOT, native_pitch_um
from tools.distill_3d_ink import (
    BLOCK_CUBES, CUBE, DATASET, MANIFEST_VERSION, MAX_INK_FRACTION, MIN_INK_FRACTION,
    STRIDES, TRAINING_ROOTS, ct_factor, cube_partition, teacher_inputs,
)

CHECKPOINTS = ROOT / "checkpoints/ink3d_distilled_v2"
INK_POS_WEIGHT = 12.0
TARGETS = ("ink_target", "sheet_target")


class ResidualFiLM(nn.Module):
    def __init__(self, in_channels, channels, embedding):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(4, channels)
        self.norm2 = nn.GroupNorm(4, channels)
        self.film = nn.Linear(embedding, 2 * channels)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.skip = (nn.Identity() if in_channels == channels
                     else nn.Conv3d(in_channels, channels, 1, bias=False))

    def forward(self, x, spacing):
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        scale, bias = self.film(spacing).to(h.dtype).chunk(2, dim=1)
        h = h * (1 + scale[..., None, None, None]) + bias[..., None, None, None]
        return F.silu(h + self.skip(x))


class InkUNet3D(nn.Module):
    """Four-level residual U-Net with scale and bias modulation at each level."""

    def __init__(self, width=8):
        super().__init__()
        embedding = 32
        self.spacing = nn.Sequential(nn.Linear(1, embedding), nn.SiLU(),
                                     nn.Linear(embedding, embedding), nn.SiLU())
        channels = [width * 2**level for level in range(4)]
        self.stem = nn.Conv3d(1, width, 3, padding=1)
        self.encoder = nn.ModuleList(ResidualFiLM(c, c, embedding) for c in channels)
        self.down = nn.ModuleList(nn.Conv3d(a, b, 2, stride=2)
                                  for a, b in zip(channels[:-1], channels[1:]))
        dec_channels = channels[::-1]
        self.up = nn.ModuleList(nn.Conv3d(a, b, 1)
                                for a, b in zip(dec_channels[:-1], dec_channels[1:]))
        self.decoder = nn.ModuleList(ResidualFiLM(2 * c, c, embedding)
                                     for c in dec_channels[1:])
        self.ink = nn.Conv3d(width, 1, 1)
        self.sheet = nn.Conv3d(width, 1, 1)

    def forward(self, ct, voxel_um):
        spacing = self.spacing(torch.log2(voxel_um.reshape(-1, 1) / 9.0))
        current = self.stem(ct)
        skips = []
        for down, block in zip(self.down, self.encoder[:-1]):
            current = block(current, spacing)
            skips.append(current)
            current = down(current)
        current = self.encoder[-1](current, spacing)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            current = F.interpolate(up(current), size=skip.shape[2:], mode="nearest")
            current = block(torch.cat((current, skip), dim=1), spacing)
        return {"ink_logits": self.ink(current), "sheet_logits": self.sheet(current)}


def load_manifest(dataset):
    payload = (dataset / "manifest.json").read_bytes()
    manifest = json.loads(payload)
    if (manifest["version"], manifest["cube_size"], manifest["block_cubes"]) != (
        MANIFEST_VERSION, CUBE, BLOCK_CUBES,
    ):
        raise ValueError("Unsupported distilled dataset manifest")
    if manifest.get("strides") != STRIDES:
        raise ValueError("Unexpected distilled dataset strides")
    files = set()
    for row in manifest["cubes"]:
        scan = row["scan"]
        source = Path(row["source"])
        parent = source.parts[:2]
        file = Path(row["file"])
        if (scan not in TRAINING_ROOTS or len(source.parts) != 4
                or parent[0] != "outputs" or parent[1] not in TRAINING_ROOTS[scan]
                or source.parts[2] not in ("stitched", "surfaces") or ".." in source.parts
                or row["source"] not in manifest["sources"] or file in files
                or len(file.parts) != 2 or not file.parts[0].startswith("cubes-")
                or file.suffix != ".npz" or (dataset / file).resolve() != dataset / file):
            raise ValueError(f"Unexpected dataset source or file: {row}")
        pair = {teacher.as_posix(): report.as_posix() for teacher, report in teacher_inputs(source)}
        provenance = manifest["sources"][row["source"]]
        if (row["teacher"] not in pair or provenance[0]["path"] != row["teacher"]
                or provenance[1]["path"] != pair[row["teacher"]]):
            raise ValueError(f"Unexpected teacher provenance: {row}")
        files.add(file)
        pitch = native_pitch_um(scan)
        factor = ct_factor(pitch)
        size = CUBE * factor
        low, high = row["low_xyz"], row["high_xyz"]
        stride = STRIDES[scan] * factor
        if (row["factor"] != factor or len(low) != 3 or len(high) != 3
                or any(type(v) is not int or v < 0 or v % stride for v in low)
                or high != [v + size for v in low] or row["voxel_um"] != round(pitch * factor, 6)):
            raise ValueError(f"Unexpected dataset grid: {row}")
        block, split = cube_partition(tuple(v // factor for v in low))
        if list(block) != row["block_xyz"] or split is None or split != row["split"]:
            raise ValueError(f"Unexpected dataset split: {row}")
        ink, sheet = row["ink_voxels"], row["sheet_voxels"]
        if not (128 <= sheet <= CUBE**3 and MIN_INK_FRACTION <= ink / sheet <= MAX_INK_FRACTION):
            raise ValueError(f"Unexpected ink density: {row}")
    return manifest["cubes"], sha256(payload).hexdigest()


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
        return (*[torch.from_numpy(np.ascontiguousarray(a))[None] for a in arrays], spacing)


def masked_loss(logits, target, weight, pos_weight=None):
    logits, target, weight = logits.float(), target.float(), weight.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pos_weight)
    bce = (bce * weight).sum() / weight.sum().clamp_min(1)
    probability = logits.sigmoid()
    overlap = (probability * target * weight).sum()
    mass = ((probability + target) * weight).sum()
    return bce + 1 - (2 * overlap + 1e-5) / (mass + 1e-5)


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


def run(args):
    if args.epochs < 1 or args.width < 4 or args.width % 4 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("Use positive epochs and batch size, nonnegative workers, and width divisible by 4")
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("GPU training requires a PyTorch accelerator with bfloat16 support")
    torch.set_num_threads(2)
    rows, digest = load_manifest(args.dataset)
    partitions = {split: [row for row in rows if row["split"] == split] for split in ("train", "val")}
    if not all(partitions.values()):
        raise ValueError("Training and held-out validation splits are both required")
    if args.smoke:
        partitions = {split: smoke_rows(group, args.seed) for split, group in partitions.items()}
    model_config = {"width": args.width}
    recipe = dict(seed=args.seed, batch_size=args.batch_size, workers=args.workers,
                  smoke=args.smoke, ink_pos_weight=INK_POS_WEIGHT,
                  precision="bfloat16" if device.type == "cuda" else "float32")
    ink_pos_weight = torch.tensor(INK_POS_WEIGHT, device=device)
    torch.manual_seed(args.seed)
    model = InkUNet3D(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    first_epoch, best = 1, -1.0
    last = args.output / "last.pt"
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if (state["manifest_sha256"] != digest or state["model_config"] != model_config
                or state["recipe"] != recipe):
            raise ValueError("Checkpoint dataset, architecture or training settings differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch, best = state["epoch"] + 1, state["best_ink_soft_dice"]
    elif last.exists() or (args.output / "metrics.jsonl").exists():
        raise FileExistsError(f"Use --resume or choose a new output directory: {args.output}")

    print(json.dumps(dict(backend=torch.version.hip, device=str(device),
                          architecture=(torch.cuda.get_device_properties(device).gcnArchName
                                        if device.type == "cuda" and torch.version.hip else None),
                          manifest_sha256=digest, recipe=recipe, model=model_config,
                          first_epoch=first_epoch, planned_epochs=args.epochs,
                          counts={key: len(group) for key, group in partitions.items()})), flush=True)
    train = Cubes(args.dataset, partitions["train"], augment=True)
    val = DataLoader(Cubes(args.dataset, partitions["val"]), batch_size=args.batch_size,
                     num_workers=args.workers)
    for epoch in range(first_epoch, args.epochs + 1):
        random.seed(args.seed + epoch)
        generator = torch.Generator().manual_seed(args.seed + epoch)
        batches = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                             generator=generator, num_workers=args.workers)
        model.train()
        train_loss = torch.zeros((), device=device)
        for step, (ct, ink, sheet, weight, spacing) in enumerate(batches, 1):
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
        validation = Validation()
        with torch.inference_mode():
            for ct, ink, sheet, weight, spacing in val:
                with mixed_precision(device):
                    outputs = model(ct.to(device), spacing.to(device))
                validation.add(outputs, (ink, sheet), weight)
        metrics = dict(epoch=epoch, train_loss=train_loss.item() / len(batches), **validation.metrics())
        improved = metrics["ink_soft_dice"] > best
        best = max(best, metrics["ink_soft_dice"])
        state = dict(version=1, epoch=epoch, model=model.state_dict(), model_config=model_config,
                     optimizer=optimizer.state_dict(), recipe=recipe, metrics=metrics,
                     manifest_sha256=digest, best_ink_soft_dice=best)
        if improved:
            atomic_checkpoint(args.output / "best.pt", state)
        atomic_checkpoint(last, state)
        with (args.output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(metrics, allow_nan=False) + "\n")
        print(json.dumps(metrics, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3403)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Use up to four cubes per scan and split")
    parser.add_argument("--resume", action="store_true", help="Continue from last.pt")
    args = parser.parse_args()
    args.dataset = args.dataset.resolve()
    args.output = args.output or (CHECKPOINTS / "smoke" if args.smoke else CHECKPOINTS)
    args.epochs = args.epochs if args.epochs is not None else (1 if args.smoke else 20)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Training already holds the output directory: {args.output}")
        run(args)


if __name__ == "__main__":
    main()
