"""E09: compare runs trained with computed positions for nested parts with E07 (shape-only +
self-labels, positions for top-level parts only).

Writes <e09-dir>/comparison.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

parser = argparse.ArgumentParser()
parser.add_argument("--e09-dir", default="results/E09_nested_positions")
parser.add_argument("--reference-dir", default="results/E07_self_labels")
parser.add_argument("--reference-prefix", default="shape_")
parser.add_argument("--reference-targets", default="data/component_targets_ruleB_shape_self.npz")
parser.add_argument("--baseline-dir", default="results/E01_baseline_vs_components/baseline_all")
parser.add_argument("--heldout", default="data/heldout_characters.txt")
arguments = parser.parse_args()
e09_dir, reference_dir = Path(arguments.e09_dir), Path(arguments.reference_dir)

VARIANTS = {"two halves, threshold 0.8": ("", "data/component_targets_ruleB_shape_self_nested80.npz"),
            "one half, threshold 0.6": ("single60_", "data/component_targets_ruleB_shape_self_nested60single.npz")}


def load(run_dir, with_positions=True):
    predictions = np.load(Path(run_dir) / "test_predictions.npz")
    order = np.argsort(predictions["indices"])
    run = {"labels": predictions["labels"][order].astype(int), "top1": predictions["top5"][order, 0]}
    if with_positions:
        run["claims"] = predictions["positioned_probabilities"][order] >= 0.5
    return run


def paired(reference_correct, candidate_correct):
    fixed = int((~reference_correct & candidate_correct).sum())
    broken = int((reference_correct & ~candidate_correct).sum())
    return {"fixed": fixed, "broken": broken,
            "mcnemar_p_value": float(binomtest(fixed, fixed + broken, 0.5).pvalue)}


def detection(run, class_targets, rows):
    """Share of true (image, label) cases the run claims, for the label set given per class."""
    truth = class_targets[run["labels"][rows]]
    return float(run["claims"][rows][truth].mean())


def claim_precision(run, class_targets, rows):
    claims = run["claims"][rows]
    return float(class_targets[run["labels"][rows]][claims].mean())


def zero_shot_table(run_dir):
    table = pd.read_csv(Path(run_dir) / "zero_shot_predictions.csv").sort_values("test_index")
    return table.reset_index(drop=True)


reference_targets = np.load(arguments.reference_targets)["positioned_targets"] > 0.5
characters = list(np.load(arguments.reference_targets)["characters"])
heldout_classes = np.isin(characters, list(Path(arguments.heldout).read_text().strip()))
baseline = load(arguments.baseline_dir, with_positions=False)
reference_all = load(reference_dir / f"{arguments.reference_prefix}multitask_all")
reference_heldout = load(reference_dir / f"{arguments.reference_prefix}heldout_multitask")
reference_zero_shot = zero_shot_table(reference_dir / f"{arguments.reference_prefix}heldout_multitask")
reference_summary = json.loads((reference_dir / f"{arguments.reference_prefix}heldout_multitask/zero_shot.json")
                               .read_text())

comparison = {"reference": {
    "errors": int((reference_all["top1"] != reference_all["labels"]).sum()),
    "zero_shot": {key: reference_summary[key] for key in ["components_within_heldout", "components_within_all",
                                                           "components_within_all_on_seen"]}}}
for variant, (prefix, targets_path) in VARIANTS.items():
    new_targets = np.load(targets_path)["positioned_targets"] > 0.5
    nested_targets = new_targets & ~reference_targets
    run_all = load(e09_dir / f"{prefix}multitask_all")
    run_heldout = load(e09_dir / f"{prefix}heldout_multitask")
    assert (run_all["labels"] == reference_all["labels"]).all()
    everything = np.ones(len(run_all["labels"]), dtype=bool)
    heldout_rows = heldout_classes[run_heldout["labels"]]
    zero_shot = zero_shot_table(e09_dir / f"{prefix}heldout_multitask")
    assert (zero_shot.test_index == reference_zero_shot.test_index).all()
    summary = json.loads((e09_dir / f"{prefix}heldout_multitask/zero_shot.json").read_text())
    comparison[variant] = {
        "position_labels_added_for_nested_parts": int(nested_targets.sum()),
        "errors": int((run_all["top1"] != run_all["labels"]).sum()),
        "vs_baseline": paired(baseline["top1"] == baseline["labels"], run_all["top1"] == run_all["labels"]),
        "vs_reference": paired(reference_all["top1"] == reference_all["labels"],
                               run_all["top1"] == run_all["labels"]),
        "full_data_run_test_images": {
            "nested_positions_claimed": {"reference": detection(reference_all, nested_targets, everything),
                                         "E09": detection(run_all, nested_targets, everything)},
            "top_level_positions_claimed": {"reference": detection(reference_all, reference_targets, everything),
                                            "E09": detection(run_all, reference_targets, everything)},
            "claims_that_are_true_under_new_labels": {
                "reference": claim_precision(reference_all, new_targets, everything),
                "E09": claim_precision(run_all, new_targets, everything)}},
        "heldout_run_heldout_images": {
            "nested_positions_claimed": {"reference": detection(reference_heldout, nested_targets, heldout_rows),
                                         "E09": detection(run_heldout, nested_targets, heldout_rows)},
            "top_level_positions_claimed": {
                "reference": detection(reference_heldout, reference_targets, heldout_rows),
                "E09": detection(run_heldout, reference_targets, heldout_rows)}},
        "zero_shot": {key: summary[key] for key in ["components_within_heldout", "components_within_all",
                                                    "components_within_all_on_seen"]},
        "zero_shot_paired_vs_reference": {
            column: paired((reference_zero_shot[column] == 1).to_numpy(), (zero_shot[column] == 1).to_numpy())
            for column in ["rank_within_heldout", "rank_within_all"]},
        "unseen_pair_detection": summary.get("unseen_pair_detection"),
    }
(e09_dir / "comparison.json").write_text(json.dumps(comparison, indent=1))
print(json.dumps(comparison, indent=1))
