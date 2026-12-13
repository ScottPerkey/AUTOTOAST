"""Train and benchmark a voxel-resolution 3D ink model on sharp degraded CT."""
import argparse
from collections import defaultdict
from functools import partial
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
from torch.utils.data import DataLoader

from pipeline.common import atomic_json
from pipeline.profiles import ROOT
from tools.eval_3d_unfolded import reviewed_metrics, w044_comparison
from tools.prepare_v12_sharp_2um import DATASET, SCANS, SEED, SIZE, source_rows
from tools.train_3d_ink import WEIGHT_DECAY, atomic_checkpoint, normalize_ct
from tools.train_3d_ink_v5 import StructureTensorNormalProfile3D, balanced_tail
from tools.train_dinovol_3d_ink import center_scores, evaluate
from tools.train_dinovol_st_3d_ink import VIEWS
from tools.train_v10_ablation import DATASET as HOLDOUT_DATASET, MANIFEST_SHA, cohorts, gpu_setup
from tools.train_v11_sharp_3d_ink import edge_losses

OUTPUT = ROOT / "outputs/ink3d_v12_sharp_holdout"
WEIGHTS = ROOT / "checkpoints/ink3d_v12"
EPOCHS = 20
LR = 3e-4
BASELINES = {
    "1_view": {"w044": {"v9": [0.5874, 0.5467], "v11": [0.5856, 0.5294]},
               "PHerc0814": {"v9": [0.6215, 0.5329], "v11": [0.6343, 0.5542]}},
    "4_view": {"w044": {"v9": [0.5798, 0.5488], "v11": [0.5702, 0.5288]},
               "PHerc0814": {"v9": [0.6349, 0.5415], "v11": [0.6439, 0.5482]}},
}


class Residual(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, channels), nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(4, channels),
        )
        self.se = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Conv3d(channels, channels // 4, 1),
                                nn.SiLU(), nn.Conv3d(channels // 4, channels, 1), nn.Sigmoid())

    def forward(self, x, film):
        scale, bias = film[:, :, None, None, None].chunk(2, dim=1)
        update = self.spatial(x)
        update = update * (1 + scale) + bias
        return F.silu(x + update * self.se(update))


class SharpInk3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.profile = StructureTensorNormalProfile3D()
        self.stem = nn.Conv3d(20, 8, 3, padding=1)
        self.full = Residual(8, 1)
        self.down = nn.Conv3d(8, 16, 3, stride=2, padding=1)
        self.context = Residual(16, 2)
        self.up = nn.Conv3d(16, 8, 1)
        self.refine = Residual(8, 1)
        self.out = nn.Conv3d(8, 1, 1)
        self.film = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 64))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    @torch.no_grad()
    def features(self, ct):
        ct = normalize_ct(ct)
        ridge = self.profile.smooth(ct, 0.65) - self.profile.smooth(ct, 1.6)
        return torch.cat((self.profile(ct), ct, ridge), dim=1)

    def forward(self, features, voxel_um):
        film = self.film((voxel_um.reshape(-1, 1) - 9.0) / 0.6)
        full, context, refine = film.split((16, 32, 16), dim=1)
        fine = self.full(self.stem(features.contiguous(memory_format=torch.channels_last_3d)), full)
        coarse = self.context(self.down(fine), context)
        up = F.interpolate(self.up(coarse), size=fine.shape[-3:], mode="trilinear", align_corners=False)
        return self.out(self.refine(fine + up, refine))


def box_reduce(volume, ratio, start):
    """Integrate the fine-grid piecewise-constant CT over each fractional target voxel."""
    edges = start + torch.arange(SIZE + 1, device=volume.device) * ratio
    left = edges.floor().long()
    fraction = edges - left
    for axis in range(3):
        lines = volume.movedim(axis, -1)
        integral = F.pad(lines.cumsum(-1), (1, 0))
        values = integral.index_select(-1, left) + fraction * lines.index_select(-1, left)
        volume = (values.diff(dim=-1) / ratio).movedim(-1, axis)
    return volume


def degrade(ct, ratio, start, rng, *, augment):
    pooled = box_reduce(ct.float() / 255.0, ratio, start)[None, None]
    sigma = rng.uniform(0.3, 1.1) if augment else 0.7
    pooled = StructureTensorNormalProfile3D.smooth(pooled, sigma)
    if augment:
        gamma, contrast = rng.uniform(0.75, 1.3), rng.uniform(0.75, 1.25)
        pooled = ((pooled.clamp(0, 1).pow(gamma) - 0.5) * contrast + 0.5).clamp(0, 1)
        photons = rng.uniform(800, 6000)
        generator = torch.Generator(device=pooled.device).manual_seed(int(rng.integers(2**31)))
        pooled = torch.poisson(pooled * photons, generator=generator) / photons
        noise = torch.randn(pooled.shape, device=pooled.device, generator=generator)
        pooled = (pooled + rng.uniform(0.002, 0.016) * noise).clamp(0, 1)
    return pooled


def project(points, normals, labels, ratio, start):
    """Assign unit weights to the reviewed surface bands and omit conflicting voxels."""
    points = (points + 0.5 - start) / ratio - 0.5
    indices, targets, center_indices, center_targets = [], [], [], []
    for offset in np.arange(-4, 4.1, 0.5):
        voxels = np.floor(points + offset * normals + 0.5).astype(int)
        dist = np.abs(np.einsum("ij,ij->i", voxels - points, normals))
        inside = ((voxels >= 0) & (voxels < SIZE)).all(axis=1)
        central = dist <= 1.0
        flank = (dist >= 1.5) & (dist <= 4.0)
        keep = inside & (central | flank)
        indices.append(np.ravel_multi_index(voxels[keep, ::-1].T, (SIZE,) * 3))
        targets.append(labels[keep] & central[keep])
        if offset == 0:
            center_indices.append(np.ravel_multi_index(voxels[inside, ::-1].T, (SIZE,) * 3))
            center_targets.append(labels[inside])
    return unanimous(indices, targets), unanimous(center_indices, center_targets)


def unanimous(indices, targets):
    ids, inverse = np.unique(np.concatenate(indices), return_inverse=True)
    count = np.bincount(inverse)
    ink = np.bincount(inverse, weights=np.concatenate(targets))
    keep = (ink == count) | (ink == 0)
    return ids[keep], (ink[keep] > 0).astype(np.float32)


class SharpCrops(torch.utils.data.Dataset):
    def __init__(self, rows, epoch, *, augment):
        self.rows = rows
        self.epoch = epoch
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        rng = np.random.default_rng([SEED, self.epoch, i])
        pitch = row["source"]["voxel_um"]
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            ct, points, normals, labels = (crop[key] for key in ("ct", "points", "normals", "labels"))
        max_um = min(4 * pitch, (ct.shape[0] - 1) * pitch / SIZE, 9.6)
        voxel_um = rng.uniform(max(8.6, 3.5 * pitch), max_um) if self.augment else 9.0
        ratio = voxel_um / pitch
        start = (ct.shape[0] - SIZE * ratio) / 2
        (ids, targets), (center_ids, center_labels) = project(points, normals, labels, ratio, start)
        if not targets.any() or targets.all() or not len(center_labels):
            raise ValueError(f"No mixed sharp targets in {row['file']}")
        return dict(ct=ct, ids=ids, targets=targets, center_ids=center_ids, center_labels=center_labels,
                    ratio=ratio, start=start, voxel_um=voxel_um, seed=int(rng.integers(2**31)),
                    scan=row["source"]["scan"])


def sample_ct(sample, augment):
    device = "cuda"
    rng = np.random.default_rng(sample["seed"])
    ct = degrade(sample["ct"].to(device), sample["ratio"], sample["start"], rng, augment=augment)
    return ct, ct.new_tensor([sample["voxel_um"]])


def logits(model, features, pitch):
    with torch.autocast("cuda", torch.bfloat16):
        return model(features, pitch).float()


@torch.inference_mode()
def predict(_unused, model, ct, *, pitch, views, shift):
    features = model.features(ct)
    voxel_um = ct.new_tensor([pitch], dtype=torch.float32)
    probabilities = []
    for turns, flips in VIEWS[:views]:
        view = features.rot90(turns, (-2, -1))
        prediction = logits(model, view.flip(flips) if flips else view, voxel_um)
        if views == 1:
            return prediction
        if flips:
            prediction = prediction.flip(flips)
        probabilities.append((prediction.rot90(-turns, (-2, -1)) - shift).sigmoid())
    return torch.stack(probabilities).mean(0).logit(eps=1e-7) + shift


@torch.inference_mode()
def calibrate(model, loader):
    scores, labels = defaultdict(list), defaultdict(list)
    for sample in loader:
        ct, pitch = sample_ct(sample, False)
        scan = sample["scan"]
        exact = logits(model, model.features(ct), pitch).flatten()[sample["center_ids"].cuda()]
        scores[scan].append(exact.cpu().numpy())
        labels[scan].append(sample["center_labels"].numpy())
    levels, tails = balanced_tail(scores)
    prevalence = float(np.mean([np.concatenate(labels[scan]).mean() for scan in sorted(labels)]))
    ix = np.abs(tails - prevalence).argmin()
    shift = float(levels[ix]) if ix == 0 else (float(levels[ix - 1]) + float(levels[ix])) / 2
    return dict(logit_shift=shift, balanced_prevalence=prevalence, positive_fraction=float(tails[ix]),
                centers={scan: sum(map(len, values)) for scan, values in labels.items()})


def benchmark(model, calibration, development, test):
    shift = calibration["logit_shift"]
    results = {"calibration": calibration, "baselines_auroc_ap": BASELINES}
    for views in (1, 4):
        print(f"Benchmarking {views} view(s)", flush=True)
        dev_pitches = {row["voxel_um"] for row in development}
        test_pitches = {row["voxel_um"] for row in test}
        if len(dev_pitches) != 1 or len(test_pitches) != 1:
            raise ValueError("Mixed pitch within a frozen holdout")
        labels, scores = center_scores(
            None, model, HOLDOUT_DATASET, development, development=True,
            predict_crop=partial(predict, pitch=dev_pitches.pop(), views=views, shift=shift))
        metrics, images = evaluate(None, model, HOLDOUT_DATASET, test, shift, measure_width=True,
                                   predict_crop=partial(predict, pitch=test_pitches.pop(), views=views, shift=shift))
        key = f"{views}_view"
        results[key] = dict(w044=metrics, PHerc0814=dict(crops=len(development), reviewed_voxels=
                            reviewed_metrics(labels, torch.from_numpy(scores - shift).sigmoid().numpy())))
        print(json.dumps(results[key]), flush=True)
    w044_comparison(OUTPUT / "w044_gt_vs_v12_pred_contrast.png", images, version=12, stretch=True,
                    prediction_title="v12 unfolded ink prediction (4 views)")
    return results


def train(args):
    gpu = gpu_setup()
    _, development, test = cohorts()
    payload = (DATASET / "manifest.json").read_bytes()
    rows = json.loads(payload)["rows"]
    expected = source_rows()
    if {row["source"]["scan"] for row in rows} != set(SCANS) or any(
            row["source"] not in expected for row in rows):
        raise ValueError("Ineligible native training source")
    if len(rows) != len({row["file"] for row in rows}):
        raise ValueError("Repeated native crops")
    for row in rows:
        path = DATASET / row["file"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Training crop changed: {path}")
    recipe = dict(epochs=EPOCHS, seed=SEED, lr=LR, crop_size=SIZE, crops=len(rows), weights=WEIGHT_DECAY,
                  train_manifest_sha256=hashlib.sha256(payload).hexdigest(), holdout_manifest_sha256=MANIFEST_SHA,
                  torch=str(torch.__version__), hip=torch.version.hip, gpu=gpu)
    model = SharpInk3D().to(device="cuda", memory_format=torch.channels_last_3d)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    path = WEIGHTS / "last.pt"
    history = []
    if not args.smoke:
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["recipe"] != recipe:
                raise ValueError("Existing checkpoint uses another v12 recipe")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            history = state["history"]
        atomic_json(OUTPUT / "provenance.json", recipe)
        atomic_json(OUTPUT / "training_manifest.json", json.loads(payload))

    def loader(epoch, augment, sampler=None):
        return DataLoader(SharpCrops(rows, epoch, augment=augment), batch_size=None, sampler=sampler,
                          num_workers=args.workers, multiprocessing_context="spawn" if args.workers else None)

    for epoch in range(len(history) + 1, EPOCHS + 1):
        start = time.monotonic()
        order = np.random.default_rng([SEED, epoch]).permutation(len(rows)).tolist()
        losses = []
        for step, sample in enumerate(loader(epoch, True, order[:2] if args.smoke else order), 1):
            ct, pitch = sample_ct(sample, True)
            ids, target = sample["ids"].cuda(), sample["targets"].cuda()
            optimizer.zero_grad(set_to_none=True)
            prediction = logits(model, model.features(ct), pitch)
            exact = prediction.flatten()[ids]
            probability = prediction.sigmoid()
            ink = probability.flatten()[ids]
            bce = F.binary_cross_entropy_with_logits(exact, target)
            dice = 1 - (2 * torch.dot(ink, target) + 1) / (ink.sum() + target.sum() + 1)
            gradient, laplacian = edge_losses(probability, ids, target, ids)
            loss = bce + dice + gradient + 0.5 * laplacian
            losses.append(float(loss.detach()))
            if not math.isfinite(losses[-1]):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            if args.smoke or step % 64 == 0:
                print(f"epoch {epoch} step {step}/{len(order)} loss={np.mean(losses[-64:]):.4f} "
                      f"time={time.monotonic() - start:.1f}s", flush=True)
        if args.smoke:
            return
        result = dict(epoch=epoch, crops=len(losses), loss=float(np.mean(losses)), seconds=time.monotonic() - start)
        print(json.dumps(result), flush=True)
        history.append(result)
        atomic_checkpoint(path, dict(recipe=recipe, model=model.state_dict(),
                                     optimizer=optimizer.state_dict(), history=history))
        atomic_json(OUTPUT / "training_history.json", history)

    model.eval()
    calibration = calibrate(model, loader(0, False))
    results = benchmark(model, calibration, development, test)
    atomic_checkpoint(WEIGHTS / "calibrated.pt", dict(recipe=recipe, model=model.state_dict(),
                                                    calibration=calibration))
    atomic_json(OUTPUT / "holdout_metrics.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
