#!/usr/bin/env bash
# E04: label rule B + region-based position head. Held-out zero-shot run first, then 5 / 20 / all.
# As executed: held-out, 5 and 20 ran here on the CPU (2026-11-22); scope was then reduced to the
# full-data run, which ran on a Kaggle GPU via kaggle/E04_multitask_all (see the E04 README).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=results/E04_ruleB_region_heads
TARGETS=data/component_targets_ruleB_regions.npz
COMMON="--components nested positioned --position-head regions --targets $TARGETS"
mkdir -p $OUT

enough_disk() {
  local free_kb; free_kb=$(df --output=avail -k . | tail -1)
  if [ "$free_kb" -lt 3000000 ]; then echo "STOP: less than 3 GB free disk"; return 1; fi
}
train() { echo "=== $(date '+%F %T') start $1"; $PY scripts/train.py --results-dir $OUT --name "$@" 2>&1 | grep -v Warning; echo "=== $(date '+%F %T') end $1"; }
predict() { enough_disk || exit 1; $PY scripts/predict_test.py --results-dir $OUT --zero-below 1e-4 --name "$@" 2>&1 | grep -v Warning; }

{
train heldout_multitask --epochs 8 $COMMON --exclude-characters data/heldout_characters.txt
predict heldout_multitask
$PY scripts/zero_shot.py --results-dir $OUT --name heldout_multitask --targets $TARGETS
train multitask_5   --samples-per-class 5  --epochs 30 $COMMON
train multitask_20  --samples-per-class 20 --epochs 20 $COMMON
train multitask_all --epochs 8 $COMMON
for run in multitask_5 multitask_20 multitask_all; do predict $run; predict $run --split validation; done
$PY scripts/rerank.py --source-dir $OUT --output-dir $OUT/rerank --targets $TARGETS
echo "QUEUE DONE $(date '+%F %T')"
} >> $OUT/queue.log 2>&1
