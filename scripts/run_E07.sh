#!/usr/bin/env bash
# E07: self-labels (a character that is also a component is labelled with itself), on the linked
# labels of E04 and, with the run-name prefix shape_, on the shape-only labels of E06.
# As executed: all four runs on a Kaggle GPU via kaggle/E07_self_labels (see the E07 README).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=results/E07_self_labels
COMMON="--components nested positioned --position-head regions"
mkdir -p $OUT

train() { echo "=== $(date '+%F %T') start $1"; $PY scripts/train.py --results-dir $OUT --name "$@" 2>&1 | grep -v Warning; echo "=== $(date '+%F %T') end $1"; }
predict() { $PY scripts/predict_test.py --results-dir $OUT --zero-below 1e-4 --name "$@" 2>&1 | grep -v Warning; }

{
for variant in ":data/component_targets_ruleB_self.npz" "shape_:data/component_targets_ruleB_shape_self.npz"; do
  prefix=${variant%%:*}; targets=${variant#*:}
  train ${prefix}heldout_multitask --epochs 8 $COMMON --targets $targets --exclude-characters data/heldout_characters.txt
  predict ${prefix}heldout_multitask
  $PY scripts/zero_shot.py --results-dir $OUT --name ${prefix}heldout_multitask --targets $targets
  train ${prefix}multitask_all --epochs 8 $COMMON --targets $targets
  predict ${prefix}multitask_all
done
predict multitask_all --split validation
$PY scripts/rerank.py --source-dir $OUT --output-dir $OUT/rerank --targets data/component_targets_ruleB_self.npz --samples-per-class 200
echo "QUEUE DONE $(date '+%F %T')"
} >> $OUT/queue.log 2>&1
