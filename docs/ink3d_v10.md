# v10 blank-wrap ablation and five-scroll training

## Controlled comparison

Both arms start from the pinned organizer DINOVOL checkpoint and use the v9 structure-tensor normal-profile decoder, seed 39044, and bfloat16 on ROCm gfx1201. The 10-epoch schedule draws 256 crops per scroll per epoch. The deterministic per-scroll cycles cover all 6,763 training crops. The supervised pool contains 2,413 PHerc0139, 2,560 PHercParis4, and 1,790 PHerc1667 crops. The 48 native w044 test crops and all 121 PHerc0814 crops are held out of both arms. The w044 footprint contains 291,658 reviewed pixels, including 134,309 ink pixels. Organizer DINOVOL pretraining is shared by both arms. [v9 provenance](ink3d_dinovol.md)

Arm A uses the original v9 sparse targets. Arm B also uses blank centers from other human-reviewed chart representations on the same CT acquisition and voxel grid. The raw registration cache contains only pixels with explicit supervision. A secondary point must have a compatible sheet normal, lie 4–12 voxels away from the local primary sheet with at most 1.5 voxels of tangential displacement, and carry the reviewed blank label. An existing v9 target or a reviewed ink point within 2.75 voxels vetoes the addition. The new target is zero with unit weight. This conservative screen requires cross-chart evidence for a separate local surface. Unreviewed wraps remain outside the loss.

Mining added 395,886 verified blank voxel targets across 204 of the 6,763 training crops. Counts are per crop. Overlapping cubes can contain the same physical voxel.

| Scroll | Crops with additions | Added target voxels |
| --- | ---: | ---: |
| PHerc0139 | 56 | 143,716 |
| PHercParis4 | 86 | 206,429 |
| PHerc1667 | 62 | 45,741 |

The final epoch of each arm is evaluated once. Surface AUROC and Average Precision use the maximum score at normal offsets −1, 0, and +1. w044 uses 24-voxel Hann overlap on the frozen footprint. PHerc0814 contributes each unambiguous rounded reviewed center once, from the crop that gives it the largest border margin. All normal probes must fit in that crop. For each arm and holdout, the threshold is the score boundary at 75% recall on reviewed ink. Calls at tied boundary scores are weighted by the fraction needed to reach exactly 75% recall. Adjacent-wrap spill is the fraction of annotated ink positions with a call at any of −6, −5, −4, +4, +5, and +6 voxels along the normal. This is a normal-offset proxy for spill. AUROC and AP use the full ranking.

The five-scroll run advances if Arm B preserves or improves AUROC and preserves or reduces spill on both holdouts, with at least one strict improvement. AP is reported alongside the gate.

## Ablation results

| Holdout | Arm | Surface AUROC | Average precision | Spill at 75% recto recall |
| --- | --- | ---: | ---: | ---: |
| w044 | Control | 0.5776 | 0.5168 | 80.61% |
| w044 | Verified blanks | 0.5805 | 0.5237 | 79.10% |
| PHerc0814 | Control | 0.6269 | 0.4911 | 81.44% |
| PHerc0814 | Verified blanks | 0.6310 | 0.4954 | 81.35% |

Both measured AUROC and spill moved in the required directions on both holdouts, so the verified-blank arm advanced to prize training. This was a single matched-seed comparison.

## Prize training inputs

The teacher audit checked the 13 organizer-listed Grand Prize scrolls and their physical parent identities against the documented Studio scratch, continued-pretraining and soft-loss corpora, TRACE v3B training inputs and soft-target source volumes, and its organizer ink_9um initialization. The documented training intersections are empty for both teachers. Studio used PHerc0211 for evaluation. Local checkpoint digests and the PHerc0306B CT source and render-map digests are recorded in the audit. [Grand Prize volumes](https://scrollprize.org/prizes#2027-grand-prize), [Studio training lineage](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/blob/bf66f753176792a966bca17822629fb8821f20c8/README.md), [TRACE training lineage](https://github.com/Jashann/vesuvius-scrolling/blob/4f4997adcccaa9124ab5af02605233f7e3388c69/docs/TRACE.md), [Organizer ink_9um](https://huggingface.co/scrollprize/ink_9um)

The replacement validation set uses 256³ model-grid blocks, equivalent to 1024³ native voxels in both aligned acquisitions. For each validation scroll, a seeded anchor defines a compact neighborhood containing the nearest 10% of occupied blocks, rounded to the nearest block. Crops fully inside the neighborhood enter validation. The complete CT cube of each training crop is disjoint from those blocks. Boundary-straddling crops are omitted. The split is spatially disjoint for v10 inputs and supervision. The organizer backbone was pretrained on these scrolls. TRACE starts from the organizer ink_9um model, which was trained on the same public PHercParis4 and PHerc1667 annotation release that supplied v7. The replacement blocks therefore measure spatial generalization of the v10 training run, with potential upstream exposure through distillation. [Organizer annotation release](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/README.md)

| Scroll | Training crops | Validation crops | Boundary omissions | Validation blocks |
| --- | ---: | ---: | ---: | ---: |
| PHerc0139, including 48 w044 crops | 2,461 | 0 | 0 | |
| PHercParis4 | 2,200 | 235 | 125 | 161 / 1,613 |
| PHerc0814 | 121 | 0 | 0 | |
| PHerc1667 | 1,598 | 148 | 44 | 75 / 747 |
| PHerc0306B | 8,444 | 0 | 0 | |

The eligible PHerc0306B pseudo-targets come from the existing Studio soft-loss and TRACE surface-map distillation. The loader uses only the projected sheet target support and provides real native CT context around each stored 96³ cube to form a 128³ model input. It verifies that the cached middle 96³ agrees exactly. The 25-epoch schedule reserves 338 draws per scroll per epoch, or 20% each, covering the full corpus. Replacement validation selects the checkpoint by mean per-scroll surface AUROC, breaking ties by mean AP. The calibrated checkpoint shifts the selected model's logits to match the mean reviewed ink prevalence across the two validation scrolls.

## Local artifacts

- `outputs/ink3d_v10_ablation/` holds the sparse mining sidecar, arm provenance and metrics, and the gate result.
- `outputs/ink3d_v10/` holds the frozen crop partition, teacher audit, training history, and validation report when training runs.
- `checkpoints/ink3d_v10/` holds prize checkpoints when the gate passes.
- `autotoast-v10-ablation.service` waits for the control and mining services, runs the verified arm, and evaluates the gate. A passing gate launches `autotoast-ink3d-v10.service`.

## Completed five-scroll run

Training completed 25 epochs. The frozen replacement validation selected
epoch 12, with a mean surface AUROC of 0.7082 and mean AP of 0.6375.

| Validation scroll | Reviewed pixels | Surface AUROC | Average precision |
| --- | ---: | ---: | ---: |
| PHercParis4 | 1,766,205 | 0.8154 | 0.7362 |
| PHerc1667 | 772,112 | 0.6010 | 0.5389 |

The selected checkpoint subtracts 0.7029006481 from the raw logits before
taking the sigmoid. The calibrated SHA-256 is
`0ab0494efb55fb482a0abca78b1ed347dba5a6a546c242dc7cc9b49ffae2e308`.
The local source report is `outputs/ink3d_v10/final_report.json`.
