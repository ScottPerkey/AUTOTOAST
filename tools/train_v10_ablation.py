"""Compare v9 and verified-blank supervision on fixed held-out surfaces."""
import argparse
from collections import Counter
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
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from pipeline.common import atomic_json
from pipeline.profiles import ROOT
from tools.eval_3d_unfolded import V8_OVERLAP, blended_w044_predictions, reviewed_metrics
from tools.prepare_3d_ink_v7 import DATASET, validate_v7
from tools.prepare_3d_ink_v5 import CUBE, HALO, WINDOW
from tools.train_3d_ink import WEIGHT_DECAY, atomic_checkpoint, normal_slab_logits
from tools.train_3d_ink_v5 import balanced_epoch_indices
from tools.train_dinovol_3d_ink import CHECKPOINT, DEV, DRAWS, ORGANIZER, POS_WEIGHT, SEED, SHA256, load_backbone
from tools.train_dinovol_st_3d_ink import BACKBONE_LR, DECODER_LR, FusionDecoder, TRAIN_COUNTS, predict

OUTPUT = ROOT / "outputs/ink3d_v10_ablation"
WEIGHTS = ROOT / "checkpoints/ink3d_v10_ablation"
MANIFEST_SHA = "4c30d6eec44dbfbaddaa1c7c56e744fcf590921e89e4d1035cedd4d6da499057"
OFFSETS = (-6, -5, -4, 4, 5, 6)
RECALL = 0.75


def cohorts():
    payload = (DATASET / "manifest.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA:
        raise ValueError("The frozen v7 manifest changed")
    manifest = json.loads(payload)
    validate_v7(manifest)
    train, development, test = [], [], []
    for row in manifest["rows"]:
        group = test if row["split"] == "test" else development if row["scan"] == DEV else train
        group.append(row)
    if Counter(r["scan"] for r in train) != TRAIN_COUNTS or (len(development), len(test)) != (121, 48):
        raise ValueError("The ablation cohort changed")
    return train, development, test


class Crops(Dataset):
    def __init__(self, rows, negatives=None):
        self.rows = rows
        self.negatives = negatives

    def __getitem__(self, index):
        row = self.rows[index]
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            ct, ids, targets = (crop[k] for k in ("ct", "supervised_indices", "ink_target"))
        if self.negatives is not None:
            blank = self.negatives[row["file"]]
            ids = np.concatenate((ids, blank))
            targets = np.concatenate((targets, np.zeros(len(blank), targets.dtype)))
        return ct, ids.astype(np.int64), targets.astype(np.float32)


def gpu_setup():
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    gpu = torch.cuda.get_device_properties(0).gcnArchName
    if not torch.version.hip or not torch.cuda.is_bf16_supported() or gpu.split(":")[0] != "gfx1201":
        raise RuntimeError(f"Expected bfloat16 on ROCm gfx1201, found {gpu}")
    return gpu


def model():
    backbone, dim, scheme = load_backbone(ORGANIZER / CHECKPOINT, ORGANIZER / "villa-dinovol/dinovol")
    if scheme != "robust":
        raise ValueError(f"Unexpected normalization scheme {scheme}")
    decoder = FusionDecoder(dim).to(device="cuda", memory_format=torch.channels_last_3d)
    return backbone, decoder


def train_model(dataset, rows, output, weights, recipe, *, workers, validate=None):
    gpu = gpu_setup()
    backbone, decoder = model()
    backbone.blocks[-1].requires_grad_(True).train()
    backbone.norm.requires_grad_(True).train()
    stage = {name: param for name, param in backbone.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW([dict(params=stage.values(), lr=BACKBONE_LR),
                                   dict(params=decoder.parameters(), lr=DECODER_LR)], weight_decay=WEIGHT_DECAY)
    recipe = dict(recipe, manifest_sha256=MANIFEST_SHA, backbone_sha256=SHA256, seed=SEED,
                  pos_weight=POS_WEIGHT, backbone_lr=BACKBONE_LR, decoder_lr=DECODER_LR,
                  weight_decay=WEIGHT_DECAY, gpu=gpu, torch=str(torch.__version__), hip=torch.version.hip)
    output.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    path = weights / "last.pt"
    history = []
    best_key = (-math.inf, -math.inf)
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe:
            raise ValueError("Cannot resume a different training recipe")
        backbone.load_state_dict(state["backbone_stage"], strict=False)
        decoder.load_state_dict(state["decoder"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_key = tuple(state["best_key"])
        del state
    atomic_json(output / "provenance.json", recipe)
    atomic_json(output / "training_history.json", history)
    weight = torch.tensor(POS_WEIGHT, device="cuda")
    draws = recipe["draws_per_scroll"] * len({row["scan"] for row in rows})
    for epoch in range(len(history) + 1, recipe["epochs"] + 1):
        started = time.monotonic()
        indices = balanced_epoch_indices(rows, SEED, epoch, draws)
        loader = DataLoader(dataset, batch_size=None, sampler=indices, num_workers=workers,
                            multiprocessing_context="spawn" if workers else None, pin_memory=True)
        losses = []
        for step, (ct, idx, target) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            exact = predict(backbone, decoder, ct.cuda(non_blocking=True)[None, None]).flatten()[
                idx.cuda(non_blocking=True)]
            target = target.cuda(non_blocking=True)
            # A sparse entry has unit loss weight, including each verified blank addition.
            bce = F.binary_cross_entropy_with_logits(exact, target, pos_weight=weight)
            prob = (exact - math.log(POS_WEIGHT)).sigmoid()
            loss = bce + 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
            loss.backward()
            optimizer.step()
            losses.append(value)
            if step % 64 == 0:
                print(f"epoch {epoch} {step}/{draws} loss={np.mean(losses[-64:]):.4f} "
                      f"elapsed={time.monotonic() - started:.1f}s", flush=True)
        record = dict(epoch=epoch, draws=draws, mean_loss=float(np.mean(losses)))
        snapshot = dict(backbone_stage=stage, decoder=decoder.state_dict(), epoch=epoch, recipe=recipe)
        if validate is not None:
            backbone.eval()
            decoder.eval()
            metrics, calibration = validate(backbone, decoder)
            record["validation"] = metrics
            key = (metrics["auroc"], metrics["ap"])
            if key > best_key:
                best_key = key
                atomic_checkpoint(weights / "best.pt", dict(snapshot, calibration=calibration))
            backbone.blocks[-1].train()
            backbone.norm.train()
            decoder.train()
        record["seconds"] = time.monotonic() - started
        history.append(record)
        atomic_checkpoint(path, dict(snapshot, optimizer=optimizer.state_dict(), history=history, best_key=best_key))
        atomic_json(output / "training_history.json", history)
    backbone.eval()
    decoder.eval()
    return backbone, decoder


def matched_metrics(labels, surface, spill):
    """Match recto TPR by randomizing calls at the boundary score in expectation."""
    labels = labels.astype(bool)
    positive = surface[labels]
    if not np.isfinite(surface).all() or not np.isfinite(spill).all() or len(spill) != len(positive):
        raise ValueError("Invalid paired surface and spill scores")
    desired = RECALL * len(positive)
    boundary = np.partition(positive, len(positive) - math.ceil(desired))[len(positive) - math.ceil(desired)]
    strict = int((positive > boundary).sum())
    tie_weight = (desired - strict) / int((positive == boundary).sum())
    ranks = reviewed_metrics(labels, surface)
    spill_rate = ((spill > boundary).sum() + tie_weight * (spill == boundary).sum()) / len(spill)
    return dict(surface_pixels=len(labels), ink_pixels=len(positive), auroc=ranks["auroc"], ap=ranks["ap"],
                threshold=float(boundary), boundary_call_probability=float(tie_weight), recto_recall=RECALL,
                spill_offsets_voxels=list(OFFSETS), spill_fraction=float(spill_rate))


@torch.inference_mode()
def sample_surface(volume, points, normals, labels):
    x = torch.from_numpy(points).cuda()
    n = torch.from_numpy(normals).cuda()
    surface = normal_slab_logits(volume, x, n, (-1, 0, 1)).cpu().numpy()
    ink = np.asarray(labels, dtype=bool)
    spill = normal_slab_logits(volume, x[ink], n[ink], OFFSETS).cpu().numpy() if ink.any() else np.empty(0)
    return labels, surface, spill


@torch.inference_mode()
def score_w044(backbone, decoder, rows):
    margin = (WINDOW - CUBE - V8_OVERLAP) // 2
    support = (slice(margin, WINDOW - margin),) * 3
    origins = np.array([row["low_xyz"][::-1] for row in rows])
    volumes = []
    for row in rows:
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            ct = torch.from_numpy(crop["ct"]).cuda()[None, None]
            volumes.append(predict(backbone, decoder, ct)[0, 0][support].sigmoid().cpu().numpy())
    parts = []
    for row, blended in zip(rows, blended_w044_predictions(volumes, origins + margin, CUBE, V8_OVERLAP)):
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            points = crop["points"]
            keep = ((points >= HALO + 1) & (points <= HALO + CUBE - 2)).all(axis=1)
            volume = torch.from_numpy(blended).cuda()[None, None]
            parts.append(sample_surface(volume, points[keep] - margin, crop["normals"][keep], crop["labels"][keep]))
    labels, score, spill = map(np.concatenate, zip(*parts))
    if (len(labels), int(labels.sum())) != (291658, 134309):
        raise ValueError("The w044 footprint changed")
    return matched_metrics(labels, score, spill)


def unique_surface_points(rows):
    """Deduplicate rounded surface centers in overlapping fields of view."""
    points, labels, margins, counts = [], [], [], []
    for row in rows:
        with np.load(DATASET / row["file"], allow_pickle=False) as crop:
            xyz = crop["points"]
            labels.append(crop["labels"])
        points.append(np.floor(xyz + .5).astype(np.int32) + np.array(row["low_xyz"]) // row["factor"])
        margins.append(np.minimum(xyz, WINDOW - 1 - xyz).min(axis=1))
        counts.append(len(xyz))
    xyz, label, margin = map(np.concatenate, (points, labels, margins))
    order = np.lexsort((-margin, *xyz.T))
    ordered = xyz[order]
    first = np.r_[True, (ordered[1:] != ordered[:-1]).any(axis=1)]
    starts = np.flatnonzero(first)
    unambiguous = np.minimum.reduceat(label[order], starts) == np.maximum.reduceat(label[order], starts)
    chosen = order[starts[unambiguous]]
    keep = np.zeros(len(label), dtype=bool)
    keep[chosen] = margin[chosen] >= max(OFFSETS)
    return np.split(keep, np.cumsum(counts[:-1]))


@torch.inference_mode()
def score_development(backbone, decoder, rows):
    parts = []
    for row, keep in zip(rows, unique_surface_points(rows)):
        if keep.any():
            with np.load(DATASET / row["file"], allow_pickle=False) as crop:
                ct = torch.from_numpy(crop["ct"]).cuda()[None, None]
                volume = predict(backbone, decoder, ct).sigmoid()
                parts.append(sample_surface(volume, crop["points"][keep], crop["normals"][keep], crop["labels"][keep]))
    return matched_metrics(*map(np.concatenate, zip(*parts)))


def compare(control, verified):
    delta = {scan: {key: verified[scan][key] - control[scan][key] for key in ("auroc", "ap", "spill_fraction")}
             for scan in control}
    # Require both holdouts to preserve AUROC and reduce spill, or preserve spill and improve AUROC.
    gate = (all(d["auroc"] >= 0 and d["spill_fraction"] <= 0 for d in delta.values())
            and any(d["auroc"] > 0 or d["spill_fraction"] < 0 for d in delta.values()))
    result = dict(control=control, verified=verified, delta=delta, advance_to_v10=gate)
    atomic_json(OUTPUT / "comparison.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("control", "verified", "compare"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.arm == "compare":
        recipes = []
        for arm in ("control", "verified"):
            folder = OUTPUT / arm
            history = json.loads((folder / "training_history.json").read_text())
            provenance = json.loads((folder / "provenance.json").read_text())
            if provenance.pop("arm") != arm or [record["epoch"] for record in history] != list(range(1, 11)):
                raise ValueError(f"Expected ten epochs from the {arm} arm")
            provenance.pop("verified_negatives_sha256", None)
            recipes.append(provenance)
        if recipes[0] != recipes[1]:
            raise ValueError("The two training arms used different training settings")
        compare(*(json.loads((OUTPUT / arm / "metrics.json").read_text()) for arm in ("control", "verified")))
        return
    train, development, test = cohorts()
    recipe = dict(arm=args.arm, epochs=10, draws_per_scroll=DRAWS, train_crops=TRAIN_COUNTS)
    negative = None
    if args.arm == "verified":
        with np.load(OUTPUT / "verified_negatives.npz", allow_pickle=False) as archive:
            negative = {name: archive[name] for name in archive.files}
        if set(negative) != {row["file"] for row in train} or not any(map(len, negative.values())):
            raise ValueError("Expected complete nonempty verified blank-wrap mining output")
        recipe["verified_negatives_sha256"] = hashlib.sha256((OUTPUT / "verified_negatives.npz").read_bytes()).hexdigest()
    output, weights = OUTPUT / args.arm, WEIGHTS / args.arm
    backbone, decoder = train_model(Crops(train, negative), train, output, weights, recipe, workers=args.workers)
    atomic_json(output / "metrics.json", {"w044": score_w044(backbone, decoder, test),
                                         "PHerc0814": score_development(backbone, decoder, development)})


if __name__ == "__main__":
    main()
