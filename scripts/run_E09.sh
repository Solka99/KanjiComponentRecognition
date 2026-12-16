#!/usr/bin/env bash
# E09: computed positions for nested parts, added to the shape-only + self-label labels of E07.
# Main runs: up to two halves at threshold 0.8; prefix single60_: one half at threshold 0.6.
# As executed: all four runs on a Kaggle GPU via kaggle/E09_nested_positions (see the E09 README).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=results/E09_nested_positions
COMMON="--components nested positioned --position-head regions"
mkdir -p $OUT

train() { echo "=== $(date '+%F %T') start $1"; $PY scripts/train.py --results-dir $OUT --name "$@" 2>&1 | grep -v Warning; echo "=== $(date '+%F %T') end $1"; }
predict() { $PY scripts/predict_test.py --results-dir $OUT --zero-below 1e-4 --name "$@" 2>&1 | grep -v Warning; }

{
for variant in ":data/component_targets_ruleB_shape_self_nested80.npz" "single60_:data/component_targets_ruleB_shape_self_nested60single.npz"; do
  prefix=${variant%%:*}; targets=${variant#*:}
  train ${prefix}heldout_multitask --epochs 8 $COMMON --targets $targets --exclude-characters data/heldout_characters.txt
  predict ${prefix}heldout_multitask
  $PY scripts/zero_shot.py --results-dir $OUT --name ${prefix}heldout_multitask --targets $targets
  train ${prefix}multitask_all --epochs 8 $COMMON --targets $targets
  predict ${prefix}multitask_all
done
predict multitask_all --split validation
$PY scripts/rerank.py --source-dir $OUT --output-dir $OUT/rerank --targets data/component_targets_ruleB_shape_self_nested80.npz --samples-per-class 200
echo "QUEUE DONE $(date '+%F %T')"
} >> $OUT/queue.log 2>&1
