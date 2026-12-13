"""Freeze the five-scroll corpus and run the gated v10 prize training."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import requests
import torch

from pipeline.common import atomic_json
from pipeline.ct import open_native_ct
from pipeline.profiles import ROOT, resolve_profile
from tools.distill_3d_ink import (
    DATASET as DISTILLED, TRACE_SHA256, describe, load_manifest, studio_probability, verify_studio_checkpoint,
)
from tools.mine_v10_blank_wraps import mine, reviewed_targets
from tools.prepare_3d_ink_v5 import EXCLUDED, PRIZES, WINDOW
from tools.train_3d_ink import atomic_checkpoint
from tools.train_3d_ink_v5 import balanced_tail
from tools.train_v10_ablation import (
    DATASET, OUTPUT as ABLATION, SEED, Crops, cohorts, sample_surface, train_model, unique_surface_points,
)
from tools.train_dinovol_st_3d_ink import predict
from tools.eval_3d_unfolded import reviewed_metrics

OUTPUT = ROOT / "outputs/ink3d_v10"
WEIGHTS = ROOT / "checkpoints/ink3d_v10"
SCANS = {"PHerc0139", "PHercParis4", "PHerc0814", "PHerc1667", "PHerc0306B"}
VALIDATION = {"PHercParis4", "PHerc1667"}
BLOCK = 256
STUDIO = "https://raw.githubusercontent.com/priyankaranke/vesuvius-studio-multiscroll-cpt/bf66f753176792a966bca17822629fb8821f20c8"
TRACE = "https://raw.githubusercontent.com/Jashann/vesuvius-scrolling/4f4997adcccaa9124ab5af02605233f7e3388c69"
INK9 = "https://huggingface.co/scrollprize/ink_9um"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_teachers(rows):
    sources = {}

    def fetch(url):
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        sources[url] = hashlib.sha256(response.content).hexdigest()
        return response.text

    rules = fetch(PRIZES)
    section = re.split(r'id="2027-grand-prize"', rules)[-1].split("Submission criteria and requirements")[0]
    excluded = set(re.findall(r'/data_browser/(PHerc\w+)', section))
    if excluded != EXCLUDED or SCANS & excluded:
        raise ValueError(f"Unexpected Prize training exclusions: {sorted(excluded)}")

    studio_doc = fetch(STUDIO + "/README.md")
    softloss_doc = fetch(STUDIO + "/studio-softloss-20261023/README.md")
    expanded = json.loads(fetch(STUDIO + "/studio-multiscroll-cpt-20261023/reference/orientation-expanded9.json"))
    studio_data = {row["scroll"] for row in expanded if row["id"] != "fragment4-exposed"}
    studio_data |= {"PHerc0814", "PHerc0841", "PHerc0009B", "PHerc0139", "PHerc0500P2", "PHerc0343P", "PHerc0172"}
    if not all(phrase in studio_doc for phrase in ("Initial scratch training", "47 further segments",
                                                    "PHerc0211 is excluded from training")) or (
            "Same data, replay, mixture" not in softloss_doc):
        raise ValueError("Studio lineage does not match the reviewed three-stage release")

    trace_doc = fetch(TRACE + "/docs/TRACE.md")
    trace_manifest = json.loads(fetch(TRACE + "/runs/trace_manifest_v3.json"))
    trace_data = {row["scroll"] for row in trace_manifest["train"]}
    if len(trace_manifest["train"]) != 128 or "released `ink_9um` model" not in trace_doc:
        raise ValueError("TRACE lineage differs from the reviewed release")
    for row in trace_manifest["train"]:
        paths = [row[field] for field in ("sv", "ink24")]
        if any(not value.startswith(row["scroll"] + "/") for value in paths):
            raise ValueError(f"Unexpected source volume in TRACE v3B: {row}")
    base_doc = fetch(INK9 + "/raw/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/README.md")
    if "plus 5 native" not in base_doc:
        raise ValueError("Unexpected organizer ink_9um model card")
    trace_data |= {"PHerc0139", "PHerc1667", "PHercParis4", "PHerc0814"}
    overlap = dict(studio=sorted(studio_data & excluded), trace=sorted(trace_data & excluded))
    if any(overlap.values()):
        raise ValueError(f"Teacher corpus overlaps the Grand Prize list: {overlap}")

    verify_studio_checkpoint()
    if sha(ROOT / "checkpoints/trace_v3b.pth") != TRACE_SHA256:
        raise ValueError("Local TRACE v3B checkpoint digest changed")
    manifest = json.loads((DISTILLED / "manifest.json").read_text())
    maps = {}
    allowed_ct = resolve_profile("PHerc0306B")["source"]
    for source in sorted({row["source"] for row in rows}):
        folder = ROOT / source
        production = json.loads((folder.parents[1] / "run_config.json").read_text())
        if (production["scan"] != "PHerc0306B" or production.get("source_level", 0) != 0
                or resolve_profile(production)["source"] != allowed_ct):
            raise ValueError(f"Unexpected teacher inference CT for {folder}")
        expected = manifest["sources"][source][:4]
        if [describe(ROOT / item["path"]) for item in expected] != expected:
            raise ValueError(f"Teacher map or render report changed: {folder}")
        studio_probability(folder)
        meta = json.loads((ROOT / expected[3]["path"]).read_text())
        trace = meta.get("trace", meta)
        if trace.get("sha256") != TRACE_SHA256 or Path(trace.get("checkpoint", "")).name != "trace_v3b.pth":
            raise ValueError(f"Unexpected TRACE render provenance for {folder}")
        maps[source] = expected
    documented_evaluation = dict(studio=["PHerc0211", "PHerc0841"],
                                 trace=sorted({row["scroll"] for row in trace_manifest["test"]}))
    audit = dict(excluded=sorted(excluded), studio_training_scrolls=sorted(studio_data),
                 trace_training_scrolls=sorted(trace_data), documented_evaluation=documented_evaluation,
                 training_overlap=overlap, teacher_inference_source=allowed_ct, maps=maps, references=sources)
    atomic_json(OUTPUT / "teacher_audit.json", audit)
    return audit


def touched_blocks(low, high, factor):
    cells = zip(np.array(low) // (BLOCK * factor), (np.array(high) - 1) // (BLOCK * factor))
    return set(product(*(range(a, b + 1) for a, b in cells)))


def split_reviewed(rows):
    validation, train, excluded = [], [], []
    plan = {}
    for scan in sorted(VALIDATION):
        group = [r for r in rows if r["scan"] == scan]
        if len({(r["source"], r["factor"]) for r in group}) != 1:
            raise ValueError(f"Multiple coordinate grids for {scan}")
        cells = [touched_blocks(r["low_xyz"], r["high_xyz"], r["factor"]) for r in group]
        occupied = set().union(*cells)
        candidates = sorted(occupied)
        coordinates = np.asarray(candidates)
        count = max(1, round(len(occupied) * .10))
        anchor_index = np.random.default_rng(SEED).choice(len(occupied), size=1, replace=False)[0]
        anchor = coordinates[anchor_index]
        distance = ((coordinates - anchor) ** 2).sum(axis=1)
        order = np.argsort(distance, kind="stable")
        held = {candidates[i] for i in order[:count]}
        plan[scan] = dict(occupied_blocks=len(occupied), validation_blocks=sorted(held),
                          source=group[0]["source"], native_block_size=BLOCK * group[0]["factor"], anchor=anchor.tolist())
        for row, touched in zip(group, cells):
            if touched <= held:
                validation.append(row)
            elif touched & held:
                excluded.append(row)
            else:
                train.append(row)
    train.extend(r for r in rows if r["scan"] not in VALIDATION)
    return train, validation, excluded, plan


def pseudo_rows(rows):
    reader = open_native_ct(dict(scan="PHerc0306B", offline=True))
    by_origin = {}
    for row in rows:
        low, high = np.array(row["low_xyz"]) - 16, np.array(row["high_xyz"]) + 16
        if np.any(low < 0) or np.any(high > reader.shape[::-1]):
            continue
        ranges = reader.chunk_ranges(low[::-1], high[::-1])
        if any(reader.missing(index) for index in product(*ranges)):
            continue
        key = tuple(low)
        if key not in by_origin or row["sheet_voxels"] > by_origin[key]["sheet_voxels"]:
            by_origin[key] = dict(row, kind="teacher")
    reader.close()
    return list(by_origin.values())


def prepare():
    path = OUTPUT / "spatial_split.json"
    if path.exists():
        split = json.loads(path.read_text())
        if (split["distilled_manifest_sha256"] != sha(DISTILLED / "manifest.json")
                or split["teacher_audit_sha256"] != sha(OUTPUT / "teacher_audit.json")):
            raise ValueError("Frozen inputs differ from the teacher and crop audits")
        return
    train, dev, w044 = cohorts()
    reviewed, validation, boundary, blocks = split_reviewed(train + dev + w044)
    rows, distilled_sha = load_manifest(DISTILLED)
    coarse = [r for r in rows if r["scan"] == "PHerc0306B"]
    teacher_audit = audit_teachers(coarse)
    pseudo = pseudo_rows(coarse)
    training = reviewed + pseudo
    if {row["scan"] for row in training} != SCANS or not all(r.get("trace_teacher") for r in pseudo):
        raise ValueError("The five-scroll training plan is incomplete")
    frozen = dict(seed=SEED, target_fraction=.10, block_voxels=BLOCK, blocks=blocks, train=training,
                  validation=validation, discarded_boundary_files=[r["file"] for r in boundary],
                  distilled_manifest_sha256=distilled_sha, teacher_audit_sha256=sha(OUTPUT / "teacher_audit.json"))
    summary = dict(training=Counter(r["scan"] for r in training), validation=Counter(r["scan"] for r in validation),
                   discarded=Counter(r["scan"] for r in boundary), blocks=blocks,
                   phase2_teacher_training_overlap=teacher_audit["training_overlap"],
                   pseudo_crops_without_128_context_or_duplicate=len(coarse) - len(pseudo))
    atomic_json(OUTPUT / "split_summary.json", summary)
    atomic_json(path, frozen)
    print(json.dumps({key: summary[key] for key in ("training", "validation", "discarded")}), flush=True)


class PrizeCrops(Crops):
    def __init__(self, rows, negatives):
        super().__init__(rows, negatives)
        self.reader = None

    def __getitem__(self, index):
        row = self.rows[index]
        if row["kind"] != "teacher" and row["split"] != "test":
            return super().__getitem__(index)
        if row["split"] == "test" and row["kind"] != "teacher":
            with np.load(DATASET / row["file"], allow_pickle=False) as crop:
                ct = crop["ct"]
                ids, target = reviewed_targets(crop)
                blank = self.negatives[row["file"]]
                ids = np.concatenate((ids, blank)).astype(np.int64)
                target = np.concatenate((target, np.zeros(len(blank), dtype=target.dtype))).astype(np.float32)
        else:
            if self.reader is None:
                self.reader = open_native_ct(dict(scan="PHerc0306B", offline=True))
            ct = self.reader.read(np.array(row["low_xyz"]) - 16, np.array(row["high_xyz"]) + 16)
            with np.load(DISTILLED / row["file"], allow_pickle=False) as crop:
                if not np.array_equal(ct[16:-16, 16:-16, 16:-16], crop["ct_uint8"]):
                    raise ValueError(f"Native CT halo does not align with {row['file']}")
                zyx = np.nonzero(crop["sheet_target"])
                target = crop["ink_target"][zyx].astype(np.float32)
            ids = np.ravel_multi_index(tuple(axis + 16 for axis in zyx), (WINDOW,) * 3)
        return ct, ids, target


def validation_callback(rows):
    groups = {scan: [r for r in rows if r["scan"] == scan] for scan in sorted(VALIDATION)}
    masks = {scan: unique_surface_points(group) for scan, group in groups.items()}

    @torch.inference_mode()
    def evaluate(backbone, decoder):
        scores, prevalence, metrics = defaultdict(list), [], {}
        for scan, group in groups.items():
            labels = []
            for row, keep in zip(group, masks[scan]):
                if not keep.any():
                    continue
                with np.load(DATASET / row["file"], allow_pickle=False) as crop:
                    ct = torch.from_numpy(crop["ct"]).cuda()[None, None]
                    volume = predict(backbone, decoder, ct)
                    label, score, _ = sample_surface(volume, crop["points"][keep], crop["normals"][keep],
                                                     crop["labels"][keep])
                labels.append(label)
                scores[scan].append(score)
            label = np.concatenate(labels)
            raw = np.concatenate(scores[scan])
            metric = reviewed_metrics(label, raw)
            metrics[scan] = {k: metric[k] for k in ("pixels", "positive_pixels", "auroc", "ap")}
            prevalence.append(float(label.mean()))
        ranked = {k: float(np.mean([v[k] for v in metrics.values()])) for k in ("auroc", "ap")}
        levels, tails = balanced_tail(scores)
        positive = float(np.mean(prevalence))
        best = int(np.argmin(abs(tails - positive)))
        shift = float(levels[best]) if best == 0 else (float(levels[best - 1]) + float(levels[best])) / 2
        calibration = dict(logit_shift=shift, balanced_prevalence=positive, positive_fraction=float(tails[best]),
                           calibration_source="frozen reviewed replacement validation")
        print(json.dumps(dict(**ranked, by_scroll=metrics, calibration=calibration)), flush=True)
        return dict(**ranked, by_scroll=metrics), calibration

    return evaluate


def run(workers):
    gate = json.loads((ABLATION / "comparison.json").read_text())
    if gate["advance_to_v10"] is not True:
        raise ValueError("Stage 1 did not pass the predeclared improvement gate")
    prepare()
    split_path = OUTPUT / "spatial_split.json"
    split = json.loads(split_path.read_text())
    rows = split["train"]
    with np.load(ABLATION / "verified_negatives.npz", allow_pickle=False) as archive:
        negatives = {k: archive[k] for k in archive.files}
    released = [r for r in rows if r["scan"] == "PHerc0814" or r["split"] == "test"]
    peers = [r for r in rows if r["scan"] == "PHerc0139" and r["split"] == "train"]
    additional, _ = mine(released, supplemental_charts=peers)
    negatives.update(additional)
    atomic_json(OUTPUT / "released_holdout_blank_counts.json", {
        r["file"]: len(additional[r["file"]]) for r in released
    })
    draws = max(256, math.ceil(max(Counter(r["scan"] for r in rows).values()) / 25))
    recipe = dict(epochs=25, draws_per_scroll=draws, spatial_split_sha256=sha(split_path),
                  verified_negatives_sha256=sha(ABLATION / "verified_negatives.npz"),
                  ablation_comparison_sha256=sha(ABLATION / "comparison.json"),
                  train_crops=dict(Counter(r["scan"] for r in rows)))
    train_model(PrizeCrops(rows, negatives), rows, OUTPUT, WEIGHTS, recipe,
                workers=workers, validate=validation_callback(split["validation"]))
    best = torch.load(WEIGHTS / "best.pt", map_location="cpu", weights_only=True)
    atomic_checkpoint(WEIGHTS / "calibrated.pt", best)
    history = json.loads((OUTPUT / "training_history.json").read_text())
    atomic_json(OUTPUT / "final_report.json", dict(epoch=best["epoch"], finished_epochs=len(history),
                validation=history[best["epoch"] - 1]["validation"], calibration=best["calibration"],
                best_sha256=sha(WEIGHTS / "best.pt"), calibrated_sha256=sha(WEIGHTS / "calibrated.pt")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare()
    else:
        run(args.workers)


if __name__ == "__main__":
    main()
