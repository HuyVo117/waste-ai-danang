#!/usr/bin/env bash
# D15 measurements for one v7 run: locked sets, demo photos, bin outcome (demo / street / close-up), CPU latency.
# usage: scripts/eval_v7_candidate.sh <run name> <short label used in diag_bins_lockset MODELS>
set -euo pipefail
RUN=$1; LABEL=$2; PY=backend/.venv-linux/bin/python; W=runs/waste_pilot/$RUN/weights/best.pt
OUT=eval/candidates/$RUN; mkdir -p "$OUT"
$PY eval/run_eval.py run --model "$W" --imgsz 960 --device 0 --out "eval/scorecards/scorecard_$RUN.json" \
  --lock eval/locks/smoke_v3_val.lock eval/locks/plitter_test_v1.lock eval/locks/closeup_test_v1.lock 2>&1 | grep -E "img,|scorecard" > "$OUT/locked_sets.txt"
$PY scripts/demo_closeup_check.py --run "$RUN" --imgsz 960 > "$OUT/demo_photos.txt" 2>&1
$PY scripts/diag_bins_demo_offline.py "$LABEL=$W:960" 2>&1 | grep -v Warning > "$OUT/demo_bins.txt"
MODELS=$LABEL $PY scripts/diag_bins_lockset.py eval/locks/plitter_test_v1.lock eval/locks/closeup_test_v1.lock 2>&1 | grep -v Warning > "$OUT/lockset_bins.txt"
$PY - "$W" > "$OUT/cpu_latency.txt" <<'PY'
import glob, statistics, sys
from ultralytics import YOLO
m = YOLO(sys.argv[1]); ps = sorted(glob.glob('data/demo_extra_buoichieu/*.jpg'))
for p in ps[:3]: m.predict(p, imgsz=960, conf=.25, device='cpu', verbose=False)
t = [sum(m.predict(ps[i % len(ps)], imgsz=960, conf=.25, device='cpu', verbose=False)[0].speed.values()) for i in range(30)]
print(f'cpu median ms {statistics.median(t):.1f}')
PY
echo "EVAL_DONE $RUN"
