"""E06: compare shape-only labels with E04's linked labels (variant shape + kvg:original).

Reads the test predictions of both full-data runs and the E01 baseline, writes
<e06-dir>/comparison.json and <e06-dir>/variant_pairs.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

parser = argparse.ArgumentParser()
parser.add_argument("--e06-dir", default="results/E06_shape_labels")
parser.add_argument("--e04-dir", default="results/E04_ruleB_region_heads")
parser.add_argument("--baseline-dir", default="results/E01_baseline_vs_components/baseline_all")
parser.add_argument("--e06-targets", default="data/component_targets_ruleB_shape.npz")
parser.add_argument("--e04-targets", default="data/component_targets_ruleB_regions.npz")
arguments = parser.parse_args()

THRESHOLDS = np.arange(0.5, 1.0, 0.05)


def load(run_dir, targets_path):
    predictions = np.load(Path(run_dir) / "test_predictions.npz")
    order = np.argsort(predictions["indices"])
    run = {"labels": predictions["labels"][order], "top1": predictions["top5"][order, 0]}
    if targets_path:
        archive = np.load(targets_path)
        run["vocabulary"] = list(archive["nested_vocabulary"])
        run["probabilities"] = predictions["nested_probabilities"][order].astype(np.float32)
        run["targets"] = archive["nested_targets"][run["labels"]] > 0.5
        run["archive"] = archive
    return run


def paired(reference, candidate):
    reference_correct = reference["top1"] == reference["labels"]
    candidate_correct = candidate["top1"] == candidate["labels"]
    fixed = int((~reference_correct & candidate_correct).sum())
    broken = int((reference_correct & ~candidate_correct).sum())
    return {"fixed": fixed, "broken": broken,
            "mcnemar_p_value": float(binomtest(fixed, fixed + broken, 0.5).pvalue)}


def f1_scores(run, label):
    column = run["vocabulary"].index(label)
    truth = run["targets"][:, column]
    probabilities = run["probabilities"][:, column]
    scores = []
    for threshold in THRESHOLDS:
        predicted = probabilities > threshold
        true_positive = (predicted & truth).sum()
        scores.append(2 * true_positive / max(1, predicted.sum() + truth.sum()))
    return float(scores[0]), float(max(scores))


def firing_rate(run, label, character_indices):
    rows = np.isin(run["labels"], character_indices)
    return float((run["probabilities"][rows, run["vocabulary"].index(label)] > 0.5).mean())


baseline = load(arguments.baseline_dir, None)
e04 = load(Path(arguments.e04_dir) / "multitask_all", arguments.e04_targets)
e06 = load(Path(arguments.e06_dir) / "multitask_all", arguments.e06_targets)
assert (baseline["labels"] == e04["labels"]).all() and (e04["labels"] == e06["labels"]).all()

links = list(zip(e06["archive"]["variant_shapes"], e06["archive"]["variant_originals"]))
shapes = {shape for shape, _ in links}
originals = {original for _, original in links}
common = [label for label in e06["vocabulary"] if label in set(e04["vocabulary"])]
groups = {"original_with_variant_shape": [label for label in common if label in originals],
          "variant_shape": [label for label in common if label in shapes and label not in originals],
          "other": [label for label in common if label not in shapes and label not in originals]}

comparison = {
    "images": int(len(e06["labels"])),
    "errors": {name: int((run["top1"] != run["labels"]).sum())
               for name, run in [("baseline", baseline), ("E04", e04), ("E06", e06)]},
    "E06_vs_baseline": paired(baseline, e06),
    "E06_vs_E04": paired(e04, e06),
    "nested_f1_by_group": {},
}
for group, labels in groups.items():
    scores = {name: np.array([f1_scores(run, label) for label in labels])
              for name, run in [("E04", e04), ("E06", e06)]}
    comparison["nested_f1_by_group"][group] = {
        "labels": len(labels),
        **{f"{name}_mean_f1_at_0.5": float(values[:, 0].mean()) for name, values in scores.items()},
        **{f"{name}_mean_f1_best_threshold": float(values[:, 1].mean()) for name, values in scores.items()},
    }

e04_targets = e04["archive"]["nested_targets"] > 0.5
e06_targets = e06["archive"]["nested_targets"] > 0.5
rows = []
for shape, original in links:
    if original not in e06["vocabulary"] or shape not in e04["vocabulary"]:
        continue
    plain = np.flatnonzero(e06_targets[:, e06["vocabulary"].index(original)])
    variant_only = np.flatnonzero(e06_targets[:, e06["vocabulary"].index(shape)]
                                  & ~e06_targets[:, e06["vocabulary"].index(original)])
    row = {"shape": shape, "original": original, "kanji_with_plain_original": len(plain),
           "kanji_with_shape_only": len(variant_only)}
    for name, run in [("E04", e04), ("E06", e06)]:
        row[f"{name}_shape_f1"] = f1_scores(run, shape)[1]
        row[f"{name}_original_f1"] = f1_scores(run, original)[1]
        row[f"{name}_original_fires_on_shape_only_kanji"] = firing_rate(run, original, variant_only)
    rows.append(row)
pairs = pd.DataFrame(rows).sort_values("kanji_with_shape_only", ascending=False)
pairs.to_csv(Path(arguments.e06_dir) / "variant_pairs.csv", index=False, float_format="%.3f")
mixed = pairs[(pairs.kanji_with_plain_original >= 5) & (pairs.kanji_with_shape_only >= 5)]
comparison["mixed_pairs"] = {"pairs": int(len(mixed)),
                             **{column: float(mixed[column].mean()) for column in pairs.columns if "_f1" in column}}
(Path(arguments.e06_dir) / "comparison.json").write_text(json.dumps(comparison, indent=1))
print(json.dumps(comparison, indent=1))
print(mixed.to_string(index=False, float_format="%.2f"))
