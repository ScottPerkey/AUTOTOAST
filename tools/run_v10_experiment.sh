#!/usr/bin/env bash
# Continue after the control and mining units finish, then enforce the Stage 2 gate.
set -euo pipefail
python_bin=${1:-python}
ablation=outputs/ink3d_v10_ablation

while systemctl --user is-active --quiet autotoast-v10-control.service ||
      systemctl --user is-active --quiet autotoast-v10-mine.service; do
    sleep 15
done

test -s "$ablation/control/metrics.json"
test -s "$ablation/mining.json"
"$python_bin" -u tools/train_v10_ablation.py verified
"$python_bin" -u tools/train_v10_ablation.py compare
if "$python_bin" -c '
import json
import sys
from pathlib import Path

comparison = json.loads(Path("outputs/ink3d_v10_ablation/comparison.json").read_text())
sys.exit(0 if comparison["advance_to_v10"] is True else 1)
'; then
    systemd-run --user --wait --unit=autotoast-ink3d-v10 --working-directory="$PWD" \
        "$python_bin" -u tools/train_v10_prize.py train
else
    printf '%s\n' 'Stage 1 did not pass the improvement gate.'
fi
