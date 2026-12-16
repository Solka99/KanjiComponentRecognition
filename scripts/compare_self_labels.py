"""E07: compare self-labelled runs with their references (E04 linked labels, E06 shape-only labels).

Writes <e07-dir>/comparison.json and <e07-dir>/self_label_detection.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

parser = argparse.ArgumentParser()
parser.add_argument("--e07-dir", default="results/E07_self_labels")
parser.add_argument("--baseline-dir", default="results/E01_baseline_vs_components/baseline_all")
arguments = parser.parse_args()
e07_dir = Path(arguments.e07_dir)

VARIANTS = {
    "linked": {"reference": ("results/E04_ruleB_region_heads", "", "data/component_targets_ruleB_regions.npz"),
               "self": (arguments.e07_dir, "", "data/component_targets_ruleB_self.npz")},
    "shape": {"reference": ("results/E06_shape_labels", "", "data/component_targets_ruleB_shape.npz"),
              "self": (arguments.e07_dir, "shape_", "data/component_targets_ruleB_shape_self.npz")},
}
THRESHOLDS = np.arange(0.5, 1.0, 0.05)


def load(run_dir, targets_path=None):
    predictions = np.load(Path(run_dir) / "test_predictions.npz")
    order = np.argsort(predictions["indices"])
    run = {"labels": predictions["labels"][order], "top1": predictions["top5"][order, 0]}
    if targets_path:
        archive = np.load(targets_path)
        run["characters"] = list(archive["characters"])
        run["vocabulary"] = list(archive["nested_vocabulary"])
        run["probabilities"] = predictions["nested_probabilities"][order].astype(np.float32)
        run["class_targets"] = archive["nested_targets"] > 0.5
    return run


def paired(reference, candidate):
    reference_correct = reference["top1"] == reference["labels"]
    candidate_correct = candidate["top1"] == candidate["labels"]
    fixed = int((~reference_correct & candidate_correct).sum())
    broken = int((reference_correct & ~candidate_correct).sum())
    return {"errors": int((~candidate_correct).sum()), "fixed": fixed, "broken": broken,
            "mcnemar_p_value": float(binomtest(fixed, fixed + broken, 0.5).pvalue)}


def best_f1(run, column, class_targets):
    truth = class_targets[run["labels"], column]
    probabilities = run["probabilities"][:, column]
    return float(max(2 * ((probabilities > threshold) & truth).sum()
                     / max(1, (probabilities > threshold).sum() + truth.sum()) for threshold in THRESHOLDS))


baseline = load(arguments.baseline_dir)
comparison, detection_rows = {}, []
for variant, runs in VARIANTS.items():
    reference_dir, reference_prefix, reference_targets = runs["reference"]
    self_dir, self_prefix, self_targets = runs["self"]
    reference = load(Path(reference_dir) / f"{reference_prefix}multitask_all", reference_targets)
    candidate = load(Path(self_dir) / f"{self_prefix}multitask_all", self_targets)
    assert reference["vocabulary"] == candidate["vocabulary"]
    assert (reference["labels"] == candidate["labels"]).all()
    added = candidate["class_targets"] & ~reference["class_targets"]
    self_classes = np.flatnonzero(added.any(axis=1))
    fires = {"reference": [], "self": []}
    for class_index in self_classes:
        character = candidate["characters"][class_index]
        column = candidate["vocabulary"].index(character)
        rows = candidate["labels"] == class_index
        row = {"variant": variant, "character": character,
               "kanji_containing_it": int(reference["class_targets"][:, column].sum())}
        for name, run in [("reference", reference), ("self", candidate)]:
            row[f"{name}_fires_on_character"] = float((run["probabilities"][rows, column] > 0.5).mean())
            row[f"{name}_f1_new_definition"] = best_f1(run, column, candidate["class_targets"])
            fires[name].append(row[f"{name}_fires_on_character"])
        detection_rows.append(row)
    zero_shot = {name: json.loads((Path(directory) / f"{prefix}heldout_multitask/zero_shot.json").read_text())
                 for name, (directory, prefix, _) in runs.items()}
    comparison[variant] = {
        "reference_errors": int((reference["top1"] != reference["labels"]).sum()),
        "self_vs_baseline": paired(baseline, candidate),
        "self_vs_reference": paired(reference, candidate),
        "self_labelled_characters": int(len(self_classes)),
        "characters_without_nested_label": {
            "reference": int((~reference["class_targets"].any(axis=1)).sum()),
            "self": int((~candidate["class_targets"].any(axis=1)).sum())},
        "detector_fires_on_own_character_mean": {name: float(np.mean(values)) for name, values in fires.items()},
        "zero_shot": {name: {key: result[key] for key in ["components_within_heldout", "components_within_all",
                                                           "components_within_all_on_seen"]}
                      for name, result in zero_shot.items()},
    }
detection = pd.DataFrame(detection_rows)
detection.to_csv(e07_dir / "self_label_detection.csv", index=False, float_format="%.3f")
for variant in VARIANTS:
    rows = detection[detection.variant == variant]
    comparison[variant]["self_label_f1_new_definition_mean"] = {
        name: float(rows[f"{name}_f1_new_definition"].mean()) for name in ["reference", "self"]}
(e07_dir / "comparison.json").write_text(json.dumps(comparison, indent=1))
print(json.dumps(comparison, indent=1))
examples = detection[detection.character.isin(list("水手人心火一口日木"))]
print(examples.to_string(index=False, float_format="%.2f"))
