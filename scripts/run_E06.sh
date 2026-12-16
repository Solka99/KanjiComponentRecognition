#!/usr/bin/env bash
# E06: shape-only component labels (a variant shape is not also labelled with its kvg:original).
# Same model and settings as E04; only the label file differs. Held-out zero-shot run, then full data.
# As executed: both runs on a Kaggle GPU via kaggle/E06_shape_labels (see the E06 README).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=results/E06_shape_labels
TARGETS=data/component_targets_ruleB_shape.npz
COMMON="--components nested positioned --position-head regions --targets $TARGETS"
mkdir -p $OUT

train() { echo "=== $(date '+%F %T') start $1"; $PY scripts/train.py --results-dir $OUT --name "$@" 2>&1 | grep -v Warning; echo "=== $(date '+%F %T') end $1"; }
predict() { $PY scripts/predict_test.py --results-dir $OUT --zero-below 1e-4 --name "$@" 2>&1 | grep -v Warning; }

{
train heldout_multitask --epochs 8 $COMMON --exclude-characters data/heldout_characters.txt
predict heldout_multitask
$PY scripts/zero_shot.py --results-dir $OUT --name heldout_multitask --targets $TARGETS
train multitask_all --epochs 8 $COMMON
predict multitask_all; predict multitask_all --split validation
$PY scripts/rerank.py --source-dir $OUT --output-dir $OUT/rerank --targets $TARGETS --samples-per-class 200
echo "QUEUE DONE $(date '+%F %T')"
} >> $OUT/queue.log 2>&1
