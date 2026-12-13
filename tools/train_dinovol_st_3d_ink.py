"""Fine-tune official DINOVOL with native-resolution structure-tensor fusion."""
import argparse
from collections import Counter
from functools import partial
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
from tools.prepare_3d_ink_v7 import DATASET
from tools.train_3d_ink import WEIGHT_DECAY, atomic_checkpoint, normalize_ct
from tools.train_3d_ink_v5 import StructureTensorNormalProfile3D, balanced_epoch_indices, read_manifest
from tools.train_dinovol_3d_ink import (
    CHECKPOINT, DEV, DRAWS, ORGANIZER, PATCH, POS_WEIGHT, REVISION, SEED, SHA256,
    VILLA_REVISION, TrainingCrops, center_scores, evaluate, load_backbone, normalize,
)

OUTPUT = ROOT / "outputs/ink3d_v9_dinovol_st_w044"
WEIGHTS = ROOT / "checkpoints/ink3d_v9_dinovol_st"
TRAIN_COUNTS = {"PHerc0139": 2413, "PHerc1667": 1790, "PHercParis4": 2560}
BACKBONE_LR = 1e-5
DECODER_LR = 3e-4
VIEWS = ((0, ()), (1, ()), (0, (-1,)), (0, (-2,)))


class FusionDecoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.profile = StructureTensorNormalProfile3D()
        self.context = nn.Sequential(nn.Conv3d(dim, 32, 1), nn.GELU(),
                                     nn.Conv3d(32, 8, 3, padding=1))
        self.voxels = nn.Sequential(nn.Conv3d(26, 8, 1), nn.GELU(),
                                    nn.Conv3d(8, 1, 3, padding=1))

    def forward(self, profile, tokens):
        context = F.interpolate(self.context(tokens), size=profile.shape[-3:],
                                mode="trilinear", align_corners=False)
        fused = torch.cat((context, profile.to(context.dtype)), dim=1)
        return self.voxels(fused.contiguous(memory_format=torch.channels_last_3d))


def predict_view(backbone, decoder, ct, profile):
    with torch.autocast("cuda", torch.bfloat16):
        patches = backbone.forward_features(ct, masks=None, view_kind="global")["x_norm_patchtokens"]
        tokens = patches.transpose(1, 2).reshape(len(ct), -1, *(s // PATCH for s in ct.shape[-3:]))
        return decoder(profile, tokens).float()


def predict(backbone, decoder, ct, *, views=1, shift=0.0):
    profile = decoder.profile(normalize_ct(ct))
    ct = normalize(ct)
    identity = predict_view(backbone, decoder, ct, profile)
    if views == 1:
        return identity
    probability = (identity - shift).sigmoid()
    # The profile channels are scalars under XY rotations and reflections.
    for turns, flips in VIEWS[1:views]:
        ct_view, profile_view = ct.rot90(turns, (-2, -1)), profile.rot90(turns, (-2, -1))
        if flips:
            ct_view, profile_view = ct_view.flip(flips), profile_view.flip(flips)
        logits = predict_view(backbone, decoder, ct_view, profile_view)
        if flips:
            logits = logits.flip(flips)
        logits = logits.rot90(-turns, (-2, -1))
        probability += (logits - shift).sigmoid()
    # The shared scorers subtract the calibration shift before taking the sigmoid.
    return (probability / views).logit(eps=1e-7) + shift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--organizer", type=Path, default=ORGANIZER)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Check one optimizer step without writing artifacts")
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0:
        parser.error("Expected positive epochs and a nonnegative worker count")

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if not torch.version.hip or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected a ROCm GPU with bfloat16 support")
    gpu = torch.cuda.get_device_properties(0).gcnArchName
    if gpu.split(":")[0] != "gfx1201":
        raise RuntimeError(f"Expected gfx1201, found {gpu}")

    rows, manifest = read_manifest(args.dataset, "reviewed", version=7)
    train = [row for row in rows if row["split"] == "train" and row["scan"] in TRAIN_COUNTS]
    development = [row for row in rows if row["split"] == "train" and row["scan"] == DEV]
    test = [row for row in rows if row["split"] == "test"]
    if Counter(row["scan"] for row in train) != TRAIN_COUNTS or len(development) != 121 or len(test) != 48:
        raise ValueError("The audited v9 training and holdout cohort sizes changed")

    backbone, dim, scheme = load_backbone(args.organizer / CHECKPOINT,
                                          args.organizer / "villa-dinovol/dinovol")
    if scheme != "robust":
        raise ValueError(f"Unexpected DINOVOL normalization scheme: {scheme}")
    # Keep frozen modules in evaluation mode, while training the final block and patch-token norm.
    backbone.blocks[-1].requires_grad_(True).train()
    backbone.norm.requires_grad_(True).train()
    stage = {name: param for name, param in backbone.named_parameters() if param.requires_grad}
    decoder = FusionDecoder(dim).to(device="cuda", memory_format=torch.channels_last_3d)
    optimizer = torch.optim.AdamW([dict(params=stage.values(), lr=BACKBONE_LR),
                                   dict(params=decoder.parameters(), lr=DECODER_LR)],
                                  weight_decay=WEIGHT_DECAY)
    recipe = dict(manifest_sha256=manifest, backbone_sha256=SHA256, villa_revision=VILLA_REVISION,
                  source=f"scrollprize/dinovol_v2_ps8_with_paris4_352500@{REVISION}", seed=SEED,
                  train_crops=TRAIN_COUNTS, development_crops=len(development), w044_crops=len(test),
                  draws_per_scroll=DRAWS, pos_weight=POS_WEIGHT, backbone_lr=BACKBONE_LR,
                  decoder_lr=DECODER_LR, weight_decay=WEIGHT_DECAY, epochs=args.epochs,
                  bf16_autocast=True, trainable_backbone_parameters=sum(p.numel() for p in stage.values()))
    provenance = dict(recipe, gpu=gpu, torch=torch.__version__, hip=torch.version.hip)
    print(json.dumps(provenance), flush=True)

    path = args.weights / "last.pt"
    start_epoch = 1
    history = []
    if not args.smoke:
        args.output.mkdir(parents=True, exist_ok=True)
        args.weights.mkdir(parents=True, exist_ok=True)
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["recipe"] != recipe:
                raise ValueError("Cannot resume with a different v9 recipe")
            with torch.no_grad():
                for name, parameter in stage.items():
                    parameter.copy_(state["backbone_stage"][name])
            decoder.load_state_dict(state["decoder"])
            optimizer.load_state_dict(state["optimizer"])
            start_epoch = state["epoch"] + 1
            history = state["history"]
            del state
        atomic_json(args.output / "provenance.json", provenance)

    draws = DRAWS * len(TRAIN_COUNTS)
    dataset = TrainingCrops(args.dataset, train)
    weight = torch.tensor(POS_WEIGHT, device="cuda")
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.monotonic()
        indices = balanced_epoch_indices(train, SEED, epoch, draws)
        if args.smoke:
            indices = indices[:1]
        loader = DataLoader(dataset, batch_size=None, sampler=indices, num_workers=args.workers,
                            multiprocessing_context="spawn" if args.workers else None, pin_memory=True)
        losses = []
        for step, (ct, index, target) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            ct = ct.cuda(non_blocking=True)[None, None]
            logits = predict(backbone, decoder, ct)
            exact = logits.flatten()[index.cuda(non_blocking=True)]
            target = target.cuda(non_blocking=True)
            bce = F.binary_cross_entropy_with_logits(exact, target, pos_weight=weight)
            probability = (exact - math.log(POS_WEIGHT)).sigmoid()
            dice = 1 - (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
            loss = bce + dice
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite v9 loss at epoch {epoch}, step {step}")
            loss.backward()
            if args.smoke:
                for params in (stage.values(), decoder.parameters()):
                    torch.nn.utils.clip_grad_norm_(params, math.inf, error_if_nonfinite=True)
                if logits.shape != ct.shape or not torch.isfinite(logits).all() or any(
                        p.grad is None for p in stage.values()):
                    raise RuntimeError("Invalid native-resolution prediction or missing final-stage gradients")
            optimizer.step()
            if args.smoke:
                torch.cuda.synchronize()
                print(f"PASS one v9 optimizer step on {gpu}, loss={value:.4f}, "
                      f"peak allocated={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
                return
            losses.append(value)
            if step % 64 == 0:
                print(f"epoch {epoch} {step}/{draws} loss={np.mean(losses[-64:]):.4f} "
                      f"elapsed={time.monotonic() - started:.1f}s", flush=True)
        history.append(dict(epoch=epoch, mean_loss=float(np.mean(losses)), draws=draws,
                            seconds=time.monotonic() - started))
        atomic_checkpoint(path, dict(backbone_stage=stage, decoder=decoder.state_dict(),
                                     optimizer=optimizer.state_dict(), epoch=epoch,
                                     history=history, recipe=recipe))
        atomic_json(args.output / "training_history.json", history)

    backbone.eval()
    decoder.eval()
    calibration_rows = [train[i] for i in balanced_epoch_indices(train, SEED + 1, 1, draws)]
    calibration = center_scores(backbone, decoder, args.dataset, calibration_rows, predict_crop=predict)
    print(f"Training calibration {calibration}", flush=True)
    shift = calibration["logit_shift"]
    atomic_checkpoint(args.weights / "calibrated.pt", dict(backbone_stage=stage, decoder=decoder.state_dict(),
                      epoch=args.epochs, recipe=recipe, calibration=calibration))
    results = {}
    for views in (1, 4):
        predictor = partial(predict, views=views, shift=shift)
        labels, scores = center_scores(backbone, decoder, args.dataset, development,
                                       development=True, predict_crop=predictor)
        metrics, images = evaluate(backbone, decoder, args.dataset, test, shift, predict_crop=predictor)
        results[f"{views}_view"] = dict(tta_views=views, w044=metrics, PHerc0814=dict(
            crops=len(development), reviewed_voxels=reviewed_metrics(labels, torch.from_numpy(scores - shift)
                                                                     .sigmoid().numpy())))
        print(json.dumps(results[f"{views}_view"]), flush=True)
    w044_comparison(args.output / "w044_gt_vs_v9_pred_contrast.png", images, version=9, stretch=True,
                    prediction_title="v9 unfolded ink prediction (4 views)")
    atomic_json(args.output / "w044_metrics.json", dict(epoch=args.epochs, calibration=calibration,
                provenance=provenance, **results))


if __name__ == "__main__":
    main()
