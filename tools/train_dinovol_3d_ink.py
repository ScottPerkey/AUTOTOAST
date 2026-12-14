"""Official frozen DINOVOL transfer with a native-voxel ink decoder."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from pipeline.common import atomic_json
from pipeline.profiles import ROOT
from tools.eval_3d_unfolded import (
    V8_OVERLAP, blended_w044_predictions, reviewed_metrics, w044_comparison,
)
from tools.prepare_3d_ink_v5 import CUBE, HALO, WINDOW
from tools.prepare_3d_ink_v7 import DATASET
from tools.train_3d_ink import atomic_checkpoint, normal_slab_logits
from tools.train_3d_ink_v5 import balanced_epoch_indices, balanced_tail, read_manifest

ORGANIZER = ROOT / "checkpoints/organizer"
CHECKPOINT = "dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt"
REVISION = "6a8cccbafef191a966da815e22ff5c6eae075aae"
SHA256 = "e041ca870dd2570f8a44d1dd26db1197b3f74121f62023bc774fbc9d40e51a59"
VILLA_REVISION = "4ea26d9cbfc1778c68e0875c21c1f670922deba1"
OUTPUT = ROOT / "outputs/ink3d_dinovol_w044_holdout"
WEIGHTS = ROOT / "checkpoints/ink3d_dinovol"
DEV = "PHerc0814"
POS_WEIGHT = 1.377
DRAWS = 256
PATCH = 8
SEED = 39044


def pack_voxels(x):
    batch, channels, z, y, w = x.shape
    return (x.reshape(batch, channels, z//PATCH, PATCH, y//PATCH, PATCH, w//PATCH, PATCH)
            .permute(0, 1, 3, 5, 7, 2, 4, 6)
            .reshape(batch, channels * PATCH**3, z//PATCH, y//PATCH, w//PATCH))


def unpack_logits(x):
    batch, _, z, y, w = x.shape
    return (x.reshape(batch, PATCH, PATCH, PATCH, z, y, w)
            .permute(0, 4, 1, 5, 2, 6, 3)
            .reshape(batch, 1, z*PATCH, y*PATCH, w*PATCH))


class VolumetricDecoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.tokens = nn.Conv3d(dim, 32, 1)
        self.voxels = nn.Conv3d(PATCH**3, 24, 1)
        self.context = nn.Sequential(nn.Conv3d(56, 48, 3, padding=1), nn.GroupNorm(8, 48),
                                     nn.GELU(), nn.Conv3d(48, 32, 3, padding=1), nn.GELU())
        self.output = nn.Conv3d(32, PATCH**3, 1)

    def forward(self, ct, tokens):
        paired = torch.cat((self.tokens(tokens), self.voxels(pack_voxels(ct))), dim=1)
        return unpack_logits(self.output(self.context(paired)))


def load_backbone(checkpoint, source):
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Official DINOVOL checkpoint digest mismatch: {checkpoint}")
    sys.path.insert(0, str(source))
    from dinovol_2.model import build_backbone

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    model = payload["config"]["model"]
    params = payload["teacher"]
    params = {key.removeprefix("backbone."): value for key, value in params.items()
              if key.startswith("backbone.")} or params
    backbone = build_backbone(dict(model, attention_backend=None, grad_checkpointing=False))
    backbone.load_state_dict(params, strict=True, assign=True)
    backbone.requires_grad_(False).eval().to("cuda")
    return backbone, int(model["embed_dim"]), payload["config"]["dataset"].get("normalization_scheme", "robust")


def normalize(ct):
    """Per-crop median and scaled MAD, with an evenly spaced statistics sample."""
    ct = ct.float()
    sample = ct[:, :, ::4, ::4, ::4].flatten(2)
    median = sample.median(dim=-1).values[..., None, None, None]
    mad = (sample - median.flatten(2)).abs().median(dim=-1).values[..., None, None, None]
    return (ct - median) / (1.4826 * mad).clamp_min(1)


@torch.no_grad()
def encode(backbone, x):
    with torch.autocast("cuda", torch.bfloat16):
        result = backbone.forward_features(x, masks=None, view_kind="global")["x_norm_patchtokens"]
    return result.transpose(1, 2).reshape(len(x), -1, *(s // PATCH for s in x.shape[-3:]))


def predict(backbone, decoder, ct):
    x = normalize(ct)
    tokens = encode(backbone, x)
    with torch.autocast("cuda", torch.bfloat16):
        return decoder(x, tokens).float()


class TrainingCrops(Dataset):
    def __init__(self, directory, rows):
        self.directory = directory
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with np.load(self.directory / row["file"], allow_pickle=False) as crop:
            return crop["ct"], crop["supervised_indices"].astype(np.int64), crop["ink_target"].astype(np.float32)


@torch.inference_mode()
def center_scores(backbone, decoder, dataset, rows, *, development=False, predict_crop=predict):
    by_scroll, labels = defaultdict(list), []
    positive, counts = Counter(), Counter()
    for i, row in enumerate(rows):
        with np.load(dataset / row["file"], allow_pickle=False) as crop:
            logits = predict_crop(backbone, decoder, torch.from_numpy(crop["ct"]).cuda()[None, None])
            if development:
                indices = crop["supervised_indices"]
                labels.append(crop["ink_target"])
            else:
                indices = crop["center_indices"]
            scores = logits.flatten()[torch.from_numpy(indices.astype(np.int64)).cuda()].cpu().numpy()
        by_scroll[row["scan"]].append(scores)
        positive[row["scan"]] += row["center_positive"]
        counts[row["scan"]] += row["centers"]
        if (i + 1) % 256 == 0:
            print(f"Center scoring {i+1}/{len(rows)}", flush=True)
    if development:
        return np.concatenate(labels), np.concatenate(by_scroll[DEV])
    levels, tails = balanced_tail(by_scroll)
    target = float(np.mean([positive[scan] / counts[scan] for scan in counts]))
    best = int(np.argmin(np.abs(tails - target)))
    shift = float(levels[best]) if best == 0 else (float(levels[best - 1]) + float(levels[best])) / 2
    return dict(logit_shift=shift, balanced_prevalence=target, positive_fraction=float(tails[best]),
                annotated_centers=dict(counts), crops=len(rows))


@torch.inference_mode()
def evaluate(backbone, decoder, dataset, rows, shift, *, predict_crop=predict, measure_width=False):
    margin = (WINDOW - CUBE - V8_OVERLAP) // 2
    support = (slice(margin, WINDOW - margin),) * 3
    volumes = []
    for row in rows:
        with np.load(dataset / row["file"], allow_pickle=False) as crop:
            logits = predict_crop(backbone, decoder, torch.from_numpy(crop["ct"]).cuda()[None, None])
            volumes.append((logits[0, 0][support] - shift).sigmoid().cpu().numpy())
    return score_w044_volumes(dataset, rows, volumes, measure_width=measure_width)


@torch.inference_mode()
def score_w044_volumes(dataset, rows, volumes, *, measure_width=False, support_volumes=None):
    """Score probabilities cropped to the frozen core plus Hann overlap."""
    margin = (WINDOW - CUBE - V8_OVERLAP) // 2
    origins = np.asarray([row["low_xyz"][::-1] for row in rows])
    if len(rows) != 48 or np.any((origins - origins[0]) % CUBE) or any(row["factor"] != 1 for row in rows):
        raise ValueError("Expected the frozen 48 native w044 crops on the 96-voxel lattice")
    if len(volumes) != len(rows) or any(volume.shape != (WINDOW - 2 * margin,) * 3 for volume in volumes):
        raise ValueError("Expected one overlap-supported probability volume per w044 crop")
    support = None
    if support_volumes is not None:
        if (len(support_volumes) != len(rows)
                or any(mask.shape != volume.shape for mask, volume in zip(support_volumes, volumes))):
            raise ValueError("Expected aligned splat support for every w044 crop")
        support = blended_w044_predictions(support_volumes, origins + margin, CUBE, V8_OVERLAP)
    samples = defaultdict(list)
    for row, blended in zip(rows, blended_w044_predictions(volumes, origins + margin, CUBE, V8_OVERLAP)):
        with np.load(dataset / row["file"], allow_pickle=False) as crop:
            points = crop["points"]
            keep = ((points >= HALO + 1) & (points <= HALO + CUBE - 2)).all(axis=1)
            points = torch.from_numpy(points[keep] - margin).cuda()
            normals = torch.from_numpy(crop["normals"][keep]).cuda()
            labels = crop["labels"][keep]
            samples["uv"].append(crop["uv"][keep])
            samples["labels"].append(labels)
            shape = tuple(crop["uv_shape"])
        logits = torch.from_numpy(blended).cuda()[None, None].logit(eps=1e-7)
        x, y, z = (points + 0.5).floor().long().T
        samples["exact"].append(logits[0, 0, z, y, x].sigmoid().cpu().numpy())
        samples["slab"].append(normal_slab_logits(logits, points, normals, (-1, 0, 1)).sigmoid().cpu().numpy())
        if support is not None:
            mask = torch.from_numpy(next(support)).cuda()[None, None]
            present = normal_slab_logits(mask, points, normals, (-1, 0, 1)) > 0
            samples["splat_support"].append(present.cpu().numpy())
        ink = torch.from_numpy(labels > 0.5).cuda()
        offsets = (-6, -5, -4, 4, 5, 6)
        for key, depth in (("spill", (-6, -4, 4, 6)), ("spill_all", offsets)):
            peaks = normal_slab_logits(logits, points[ink], normals[ink], depth)
            samples[key].append(peaks.sigmoid().cpu().numpy())
        if measure_width:
            width, censored = normal_width(logits, points[ink], normals[ink])
            samples["width"].append(width)
            samples["width_censored"].append(censored)
    data = {key: np.concatenate(values) for key, values in samples.items()}
    labels = data["labels"]
    if (len(labels), int(labels.sum())) != (291658, 134309):
        raise ValueError("w044 comparison footprint changed")
    metrics = dict(crops=len(rows), hann_overlap_voxels=V8_OVERLAP,
                   exact_voxel=reviewed_metrics(labels, data["exact"]),
                   surface_slab=reviewed_metrics(labels, data["slab"]))
    for key, depth in (("spill", [-6, -4, 4, 6]), ("spill_all", list(offsets))):
        scores = data[key]
        metrics[key] = dict(offsets_voxels=depth, mean_peak_probability=float(scores.mean()),
                            positive_fraction_at_05=float((scores >= .5).mean()), ink_surface_pixels=len(scores))
    if support is not None:
        covered = data["splat_support"]
        metrics["surface_splat_coverage"] = dict(pixels=len(covered), covered_pixels=int(covered.sum()),
                                                fraction=float(covered.mean()))
    if measure_width:
        metrics["normal_width_at_05"] = width_summary(data["width"], data["width_censored"])
    return metrics, (shape, data["uv"], labels, data["exact"], data["slab"])


def normal_width(logits, xyz, normal):
    """Count contiguous normal calls around the peak of the central slab."""
    extent = xyz.new_tensor(logits.shape[-3:][::-1]) - 1
    fits = ((xyz - 8 * normal.abs() >= 0) & (xyz + 8 * normal.abs() <= extent)).all(dim=1)
    profile = torch.stack([
        normal_slab_logits(logits, xyz[fits], normal[fits], (offset,)).sigmoid()
        for offset in range(-8, 9)
    ], dim=1)
    # Count contiguous calls around the strongest sample in the central slab.
    peak = profile[:, 7:10].argmax(dim=1) + 7
    column = torch.arange(17, device=profile.device)[None]
    below = profile < 0.5
    low = torch.where(below & (column <= peak[:, None]), column, -1).amax(dim=1)
    high = torch.where(below & (column >= peak[:, None]), column, 17).amin(dim=1)
    width = (high - low - 1).clamp_min(0)
    return width.cpu().numpy(), ((low == -1) | (high == 17)).cpu().numpy()


def width_summary(width, censored):
    called = width > 0
    return dict(
        probes=len(width), predicted_ink_fraction=float(called.mean()) if len(width) else None,
        median_voxel_samples=float(np.median(width[called])) if called.any() else None,
        fraction_reaching_probe_boundary=float(censored[called].mean()) if called.any() else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--organizer", type=Path, default=ORGANIZER)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0:
        parser.error("Expected at least one epoch and a nonnegative worker count")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.cuda.get_device_properties(0)
    if not torch.version.hip or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires ROCm and bfloat16")
    backbone, dim, scheme = load_backbone(args.organizer / CHECKPOINT,
                                          args.organizer / "villa-dinovol/dinovol")
    if scheme != "robust":
        raise ValueError(f"Unexpected DINOVOL normalization scheme: {scheme}")
    decoder = VolumetricDecoder(dim).cuda()
    rows, manifest = read_manifest(args.dataset, "reviewed", version=7)
    train = [r for r in rows if r["split"] == "train" and r["scan"] != DEV]
    development = [r for r in rows if r["split"] == "train" and r["scan"] == DEV]
    test = [r for r in rows if r["split"] == "test"]
    with np.load(args.dataset / train[0]["file"], allow_pickle=False) as crop:
        ct = torch.from_numpy(crop["ct"]).cuda()[None, None]
    start = time.monotonic()
    with torch.no_grad():
        prediction = predict(backbone, decoder, ct)
    if prediction.shape != ct.shape or not torch.isfinite(prediction).all():
        raise RuntimeError("Invalid ROCm bfloat16 forward pass")
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = dict(source=f"scrollprize/dinovol_v2_ps8_with_paris4_352500@{REVISION}",
                      sha256=SHA256, villa_revision=VILLA_REVISION, manifest_sha256=manifest,
                      gpu=device.gcnArchName, torch=torch.__version__, hip=torch.version.hip,
                      bf16_autocast=True, frozen_backbone_parameters=sum(p.numel() for p in backbone.parameters()),
                      decoder_parameters=sum(p.numel() for p in decoder.parameters()),
                      training=dict(Counter(r["scan"] for r in train)), development=DEV,
                      dev_crops=len(development), w044_crops=len(test), pos_weight=POS_WEIGHT,
                      draws_per_scroll=DRAWS, seed=SEED, probe_seconds=time.monotonic() - start)
    atomic_json(args.output / "provenance.json", provenance)
    print(json.dumps(provenance), flush=True)
    if args.probe:
        return
    args.weights.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(decoder.parameters(), lr=1e-3)
    state_path = args.weights / "last.pt"
    epoch_start = 1
    history = []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if (state["manifest_sha256"], state["backbone_sha256"]) != (manifest, SHA256):
            raise ValueError("Cannot resume a run with different training inputs")
        decoder.load_state_dict(state["decoder"])
        opt.load_state_dict(state["optimizer"])
        if state["epoch"] > args.epochs:
            raise ValueError("The latest decoder has already passed the requested epoch")
        epoch_start = state["epoch"] + 1
        history = state["history"]

    scans = len({r["scan"] for r in train})
    dataset = TrainingCrops(args.dataset, train)
    pos_weight = torch.tensor(POS_WEIGHT, device="cuda")
    for epoch in range(epoch_start, args.epochs + 1):
        decoder.train()
        started = time.monotonic()
        indices = balanced_epoch_indices(train, SEED, epoch, DRAWS * scans)
        loader = DataLoader(dataset, batch_size=None, sampler=indices, num_workers=args.workers,
                            multiprocessing_context="spawn" if args.workers else None, pin_memory=True)
        rolling = []
        for step, (ct, index, target) in enumerate(loader, 1):
            opt.zero_grad(set_to_none=True)
            logits = predict(backbone, decoder, ct.cuda(non_blocking=True)[None, None])
            exact = logits.flatten()[index.cuda(non_blocking=True)]
            target = target.cuda(non_blocking=True)
            bce = F.binary_cross_entropy_with_logits(exact, target, pos_weight=pos_weight)
            probability = (exact - math.log(POS_WEIGHT)).sigmoid()
            dice = 1 - (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
            loss = bce + dice
            loss.backward()
            opt.step()
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Nonfinite decoder loss at epoch {epoch} step {step}")
            rolling.append(loss_value)
            if step % 64 == 0:
                print(f"epoch {epoch} {step}/{len(indices)} loss={np.mean(rolling[-64:]):.4f}"
                      f" elapsed={time.monotonic()-started:.1f}s", flush=True)
        history.append(dict(epoch=epoch, mean_loss=float(np.mean(rolling)), draws=len(indices),
                            seconds=time.monotonic() - started))
        atomic_checkpoint(state_path, dict(decoder=decoder.state_dict(), optimizer=opt.state_dict(),
                                           epoch=epoch, history=history, manifest_sha256=manifest,
                                           backbone_sha256=SHA256))
        atomic_json(args.output / "training_history.json", history)
    decoder.eval()
    calibration_rows = [train[i] for i in balanced_epoch_indices(train, SEED + 1, 1, DRAWS * scans)]
    calibration = center_scores(backbone, decoder, args.dataset, calibration_rows)
    print(f"Training calibration {calibration}", flush=True)
    shift = calibration["logit_shift"]
    dev_labels, dev_scores = center_scores(backbone, decoder, args.dataset, development, development=True)
    dev_metrics = reviewed_metrics(dev_labels, torch.from_numpy(dev_scores - shift).sigmoid().numpy())
    atomic_checkpoint(args.weights / "calibrated.pt", dict(decoder=decoder.state_dict(), epoch=args.epochs,
                      manifest_sha256=manifest, backbone_sha256=SHA256, calibration=calibration))
    metrics, images = evaluate(backbone, decoder, args.dataset, test, shift)
    metrics.update(epoch=args.epochs, calibration=calibration, development=dev_metrics, provenance=provenance)
    atomic_json(args.output / "w044_metrics.json", metrics)
    w044_comparison(args.output / "w044_gt_vs_dinovol_pred_contrast.png", images, version="DINOVOL",
                    stretch=True, prediction_title="DINOVOL unfolded ink prediction")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
