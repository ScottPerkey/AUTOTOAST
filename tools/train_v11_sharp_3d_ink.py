"""Train a native-voxel ink refinement head on the frozen v10 ablation split."""
import argparse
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
from tools.eval_3d_unfolded import reviewed_metrics, w044_comparison
from tools.train_3d_ink import WEIGHT_DECAY, atomic_checkpoint, normalize_ct
from tools.train_3d_ink_v5 import balanced_epoch_indices
from tools.train_dinovol_3d_ink import DRAWS, POS_WEIGHT, SEED, SHA256, center_scores, evaluate, normalize
from tools.train_dinovol_st_3d_ink import DECODER_LR, TRAIN_COUNTS, VIEWS, predict as predict_base, predict_view
from tools.train_v10_ablation import (
    DATASET, MANIFEST_SHA, OUTPUT as ABLATION, ROOT, WEIGHTS as ABLATION_WEIGHTS,
    cohorts, gpu_setup, model,
)

OUTPUT = ROOT / "outputs/ink3d_v11_sharp_w044"
WEIGHTS = ROOT / "checkpoints/ink3d_v11"
SOURCE = ABLATION_WEIGHTS / "verified/last.pt"
NEGATIVES = ABLATION / "verified_negatives.npz"
BAND = 1.5
GRADIENT_WEIGHT = 1.0
LAPLACIAN_WEIGHT = 0.5


class SharpDecoder(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        # Mix the sampled 1D normal profile independently at every native voxel.
        self.profile_projection = nn.Conv3d(18, 8, 1)
        self.spatial_residual = nn.Conv3d(8, 8, 3, padding=1)
        self.readout = nn.Conv3d(8, 1, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def refine(self, profile, base_logits):
        with torch.autocast("cuda", torch.bfloat16):
            projected = self.profile_projection(profile.contiguous(memory_format=torch.channels_last_3d))
            features = F.gelu(projected)
            delta = self.readout(features + F.gelu(self.spatial_residual(features)))
        # Channel 1 is (lambda_1 - lambda_2) / (lambda_1 + epsilon).
        return base_logits + profile[:, 1:2] * delta.float()


def predict(backbone, decoder, ct, *, views=1, shift=0.0):
    with torch.no_grad():
        profile = decoder.base.profile(normalize_ct(ct))
        ct = normalize(ct)
    probabilities = []
    for turns, flips in VIEWS[:views]:
        view, features = ct.rot90(turns, (-2, -1)), profile.rot90(turns, (-2, -1))
        if flips:
            view, features = view.flip(flips), features.flip(flips)
        with torch.no_grad():
            base_logits = predict_view(backbone, decoder.base, view, features)
        logits = decoder.refine(features, base_logits)
        if views == 1:
            return logits
        if flips:
            logits = logits.flip(flips)
        probabilities.append((logits.rot90(-turns, (-2, -1)) - shift).sigmoid())
    return torch.stack(probabilities).mean(0).logit(eps=1e-7) + shift


class SharpCrops(torch.utils.data.Dataset):
    def __init__(self, rows, negatives):
        self.rows = rows
        self.negatives = negatives

    def __getitem__(self, item):
        name = self.rows[item]["file"]
        with np.load(DATASET / name, allow_pickle=False) as crop:
            ct = crop["ct"]
            indices, target = crop["supervised_indices"], crop["ink_target"]
            points, normals = crop["points"], crop["normals"]
        edge_candidates = []
        # Replay the v7 rasterization with a tighter signed-distance bound.
        for offset in (-2, -1, 0, 1, 2):
            voxels = np.floor(points + offset * normals + 0.5).astype(np.int64)
            distance = np.einsum("ij,ij->i", voxels - points, normals)
            keep = np.abs(distance) <= BAND
            edge_candidates.append(np.ravel_multi_index(voxels[keep, ::-1].T, ct.shape))
        eligible = indices[np.isin(indices, np.concatenate(edge_candidates))]
        blanks = self.negatives[name]
        return (
            ct, np.concatenate((indices, blanks)).astype(np.int64),
            np.concatenate((target, np.zeros(len(blanks), target.dtype))).astype(np.float32),
            eligible.astype(np.int64),
        )


def edge_losses(probability, indices, targets, eligible):
    """Compare finite differences only where all stencil targets are reviewed."""
    depth, height, width = probability.shape[-3:]
    flat = probability.flatten()
    label = torch.full_like(flat, -1)
    label[indices] = targets
    center = eligible
    z, rows = divmod_indices(center, height * width)
    y, x = divmod_indices(rows, width)
    interior = ((z > 0) & (z < depth - 1) & (y > 0) & (y < height - 1)
                & (x > 0) & (x < width - 1))
    center = center[interior]
    reviewed = torch.zeros_like(flat, dtype=torch.bool)
    reviewed[eligible] = True
    strides = center.new_tensor((1, width, height * width))
    offsets = torch.cat((-strides, strides))
    neighbors = center[:, None] + offsets
    valid = reviewed[neighbors]
    error = flat[neighbors] - flat[center, None] - (label[neighbors] - label[center, None])
    gradient = (error.abs() * valid).sum() / valid.sum().clamp_min(1)
    complete = valid.all(dim=1)
    laplacian = (error.sum(dim=1).abs() * complete).sum() / complete.sum().clamp_min(1)
    return gradient, laplacian


def divmod_indices(index, stride):
    return index // stride, index % stride


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def benchmark(backbone, decoder, train, development, test):
    draws = DRAWS * len(TRAIN_COUNTS)
    calibration_rows = [train[i] for i in balanced_epoch_indices(train, SEED + 1, 1, draws)]
    calibration = center_scores(backbone, decoder, DATASET, calibration_rows, predict_crop=predict)
    shift = calibration["logit_shift"]
    results = {"calibration": calibration}
    for views in (1, 4):
        predictor = partial(predict, views=views, shift=shift)
        labels, scores = center_scores(backbone, decoder, DATASET, development,
                                       development=True, predict_crop=predictor)
        metrics, images = evaluate(backbone, decoder, DATASET, test, shift,
                                   predict_crop=predictor, measure_width=True)
        results[f"{views}_view"] = dict(
            tta_views=views, w044=metrics,
            PHerc0814=dict(crops=len(development),
                           reviewed_voxels=reviewed_metrics(labels, torch.from_numpy(scores - shift).sigmoid().numpy())),
        )
        print(json.dumps(results[f"{views}_view"]), flush=True)
    w044_comparison(OUTPUT / "w044_gt_vs_v11_pred_contrast.png", images, version=11, stretch=True,
                    prediction_title="v11 unfolded ink prediction (4 views)")
    base_calibration = center_scores(backbone, decoder.base, DATASET, calibration_rows, predict_crop=predict_base)
    base_shift = base_calibration["logit_shift"]
    base_metrics, _ = evaluate(backbone, decoder.base, DATASET, test, base_shift, measure_width=True,
                               predict_crop=partial(predict_base, views=4, shift=base_shift))
    results["verified_v10_baseline"] = dict(calibration=base_calibration, w044=base_metrics)
    return results


def run(args):
    gpu = gpu_setup()
    train, development, test = cohorts()
    negatives_sha = digest(NEGATIVES)
    with np.load(NEGATIVES, allow_pickle=False) as archive:
        negatives = dict(archive)
    if set(negatives) != {row["file"] for row in train} or sum(map(len, negatives.values())) != 395886:
        raise ValueError("The verified blank-wrap cohort changed")

    backbone, base = model()
    source = torch.load(SOURCE, map_location="cpu", weights_only=True)
    provenance = source["recipe"]
    if (provenance["arm"], provenance["manifest_sha256"], provenance["verified_negatives_sha256"]) != (
            "verified", MANIFEST_SHA, negatives_sha):
        raise ValueError("Expected the verified v10 ablation checkpoint with both holdouts excluded")
    missing, unexpected = backbone.load_state_dict(source["backbone_stage"], strict=False)
    stage = {name for name, _ in backbone.named_parameters()
             if name.startswith((f"blocks.{len(backbone.blocks) - 1}.", "norm."))}
    if unexpected or set(source["backbone_stage"]) != stage or stage.intersection(missing):
        raise ValueError("Incomplete v10 backbone stage")
    base.load_state_dict(source["decoder"])
    del source

    decoder = SharpDecoder(base).to(device="cuda", memory_format=torch.channels_last_3d)
    head = {name: module for name, module in decoder.named_children() if name != "base"}
    optimizer = torch.optim.AdamW((p for module in head.values() for p in module.parameters()),
                                  lr=DECODER_LR, weight_decay=WEIGHT_DECAY)
    recipe = dict(epochs=args.epochs, draws_per_scroll=DRAWS, seed=SEED, train_crops=TRAIN_COUNTS,
                  w044_crops=len(test), development_crops=len(development), manifest_sha256=MANIFEST_SHA,
                  organizer_sha256=SHA256, source=str(SOURCE.relative_to(ROOT)), source_sha256=digest(SOURCE),
                  verified_negatives_sha256=negatives_sha, pos_weight=POS_WEIGHT, lr=DECODER_LR,
                  weight_decay=WEIGHT_DECAY, edge_band=BAND, gradient_weight=GRADIENT_WEIGHT,
                  laplacian_weight=LAPLACIAN_WEIGHT, gpu=gpu, torch=str(torch.__version__), hip=torch.version.hip)
    history = []
    path = WEIGHTS / "last.pt"
    if not args.smoke:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["recipe"] != recipe:
                raise ValueError("Cannot resume a different v11 recipe")
            for name, module in head.items():
                module.load_state_dict(state["head"][name])
            optimizer.load_state_dict(state["optimizer"])
            history = state["history"]
        atomic_json(OUTPUT / "provenance.json", recipe)

    dataset = SharpCrops(train, negatives)
    weight = torch.tensor(POS_WEIGHT, device="cuda")
    draws = DRAWS * len(TRAIN_COUNTS)
    for epoch in range(len(history) + 1, args.epochs + 1):
        started = time.monotonic()
        sample = balanced_epoch_indices(train, SEED, epoch, draws)
        loader = DataLoader(dataset, batch_size=None, sampler=sample[:2] if args.smoke else sample,
                            num_workers=args.workers, pin_memory=True,
                            multiprocessing_context="spawn" if args.workers else None)
        losses = []
        for step, batch in enumerate(loader, 1):
            ct, indices, target, eligible = (item.cuda(non_blocking=True) for item in batch)
            optimizer.zero_grad(set_to_none=True)
            logits = predict(backbone, decoder, ct[None, None])
            exact = logits.flatten()[indices]
            probability = (logits - math.log(POS_WEIGHT)).sigmoid()
            ink = probability.flatten()[indices]
            bce = F.binary_cross_entropy_with_logits(exact, target, pos_weight=weight)
            dice = 1 - (2 * torch.dot(ink, target) + 1) / (ink.sum() + target.sum() + 1)
            gradient, laplacian = edge_losses(probability, indices, target, eligible)
            loss = bce + dice + GRADIENT_WEIGHT * gradient + LAPLACIAN_WEIGHT * laplacian
            losses.append(float(loss.detach()))
            if not math.isfinite(losses[-1]):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
            loss.backward()
            if args.smoke:
                torch.nn.utils.clip_grad_norm_(
                    (p for module in head.values() for p in module.parameters()), math.inf, error_if_nonfinite=True)
                print(f"smoke step {step} loss={losses[-1]:.4f} gradient={float(gradient.detach()):.4f} "
                      f"laplacian={float(laplacian.detach()):.4f} "
                      f"peak={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            optimizer.step()
            if step % 64 == 0:
                print(f"epoch {epoch} {step}/{draws} loss={np.mean(losses[-64:]):.4f} "
                      f"elapsed={time.monotonic() - started:.1f}s", flush=True)
        if args.smoke:
            return
        history.append(dict(epoch=epoch, draws=draws, mean_loss=float(np.mean(losses)),
                            seconds=time.monotonic() - started))
        atomic_checkpoint(path, dict(head={name: module.state_dict() for name, module in head.items()},
                                     optimizer=optimizer.state_dict(), history=history, recipe=recipe))
        atomic_json(OUTPUT / "training_history.json", history)

    decoder.eval()
    results = benchmark(backbone, decoder, train, development, test)
    atomic_checkpoint(WEIGHTS / "calibrated.pt", dict(
        head={name: module.state_dict() for name, module in head.items()}, recipe=recipe,
        calibration=results["calibration"]))
    atomic_json(OUTPUT / "w044_metrics.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0:
        parser.error("Expected positive epochs and nonnegative workers")
    run(args)


if __name__ == "__main__":
    main()
