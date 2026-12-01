"""Recognise held-out characters from predicted components alone.

Each candidate character is scored by the Bernoulli log-likelihood of its KanjiVG component
target vector under the component probabilities the model predicted for the image; the best
scoring candidate is the prediction. Needs <results-dir>/<name>/test_predictions.npz.

Writes zero_shot.json, zero_shot_predictions.csv and provenance.json into <results-dir>/<name>.
"""
import argparse
import json
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from kanji_components.provenance import write_provenance

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="heldout_multitask")
parser.add_argument("--heldout", default="data/heldout_characters.txt")
parser.add_argument("--results-dir", default="results/E02_zero_shot")
parser.add_argument("--targets", default="data/component_targets_df5.npz")
arguments = parser.parse_args()
run_dir = Path(arguments.results_dir) / arguments.name

predictions = np.load(run_dir / "test_predictions.npz")
archive = np.load(arguments.targets, allow_pickle=False)
characters = list(archive["characters"])
heldout_characters = Path(arguments.heldout).read_text().strip()
heldout_labels = np.array(sorted(characters.index(character) for character in heldout_characters))
is_heldout_class = np.zeros(len(characters), dtype=bool)
is_heldout_class[heldout_labels] = True

PROBABILITY_FLOOR = 1e-4


is_region_head = "positioned_regions" in archive.files


def trained_label_mask(name):
    """Labels with at least one positive training (non-held-out) class; the rest were only ever
    seen as negatives, so they are left out of the matching. For the region head a
    component@region pair counts as trained when its component is positive at any region."""
    training_targets = archive[f"{name}_targets"][~is_heldout_class] > 0.5
    if name == "positioned" and is_region_head:
        region_count = len(archive["positioned_regions"])
        component_trained = training_targets.reshape(len(training_targets), -1, region_count).any(axis=(0, 2))
        return np.repeat(component_trained, region_count)
    return training_targets.any(axis=0)


label_masks = {name: trained_label_mask(name) for name in ("nested", "positioned")}


def log_likelihood(name):
    mask = label_masks[name]
    probabilities = predictions[f"{name}_probabilities"][:, mask].astype(np.float32)
    probabilities = probabilities.clip(PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    targets = archive[f"{name}_targets"][:, mask].astype(np.float32)
    return np.log(probabilities) @ targets.T + np.log1p(-probabilities) @ (1 - targets).T


scores = sum(log_likelihood(name) for name in ("nested", "positioned"))
labels = predictions["labels"].astype(np.int64)
heldout_rows = is_heldout_class[labels]


def unseen_pair_detection():
    """Region head only: detection of the held-out characters' component@region pairs, split by
    whether that exact pair occurs in any training character."""
    targets = archive["positioned_targets"] > 0.5
    pair_in_training = targets[~is_heldout_class].any(axis=0)
    rows = np.flatnonzero(heldout_rows)
    probabilities = predictions["positioned_probabilities"][rows].astype(np.float32)
    true_pairs = targets[labels[rows]] & label_masks["positioned"][None, :]
    result = {}
    for group, pair_mask in [("pair_seen_in_training", pair_in_training),
                             ("pair_never_in_training", ~pair_in_training)]:
        selected = true_pairs & pair_mask[None, :]
        values = probabilities[selected]
        result[group] = {"positive_image_pairs": int(selected.sum()),
                         "distinct_pairs": int(selected.any(axis=0).sum()),
                         "recall_at_0.5": float((values >= 0.5).mean()) if len(values) else None,
                         "median_probability": float(np.median(values)) if len(values) else None}
    return result


def ranks(score_matrix, candidate_mask):
    masked = np.where(candidate_mask[None, :], score_matrix, -np.inf)
    true_scores = masked[np.arange(len(labels)), labels]
    return (masked > true_scores[:, None]).sum(1) + 1


def accuracy(rank_array, rows):
    return {"top1": float((rank_array[rows] == 1).mean()), "top5": float((rank_array[rows] <= 5).mean()),
            "images": int(rows.sum())}


rank_within_heldout = ranks(scores, is_heldout_class)
rank_within_all = ranks(scores, np.ones(len(characters), dtype=bool))
character_head_rank_all = (predictions["top5"] == labels[:, None]).argmax(1) + 1
character_head_rank_all[~(predictions["top5"] == labels[:, None]).any(1)] = 99

results = {
    "heldout_characters": len(heldout_labels),
    "components_within_heldout": accuracy(rank_within_heldout, heldout_rows),
    "components_within_all": accuracy(rank_within_all, heldout_rows),
    "character_head_on_heldout": accuracy(character_head_rank_all, heldout_rows),
    "components_within_all_on_seen": accuracy(rank_within_all, ~heldout_rows),
    "character_head_on_seen": accuracy(character_head_rank_all, ~heldout_rows),
    "chance_within_heldout_top1": 1 / len(heldout_labels),
    "labels_used_in_matching": {name: int(mask.sum()) for name, mask in label_masks.items()},
    "labels_total": {name: int(len(mask)) for name, mask in label_masks.items()},
}
if is_region_head:
    results["unseen_pair_detection"] = unseen_pair_detection()
(run_dir / "zero_shot.json").write_text(json.dumps(results, indent=1))
write_provenance(run_dir, [arguments.targets, arguments.heldout])

heldout_candidates = np.where(is_heldout_class[None, :], scores, -np.inf)
table = pd.DataFrame({
    "test_index": predictions["indices"][heldout_rows],
    "true": [characters[label] for label in labels[heldout_rows]],
    "predicted_within_heldout": [characters[label] for label in heldout_candidates[heldout_rows].argmax(1)],
    "rank_within_heldout": rank_within_heldout[heldout_rows],
    "predicted_within_all": [characters[label] for label in scores[heldout_rows].argmax(1)],
    "rank_within_all": rank_within_all[heldout_rows],
})
table.to_csv(run_dir / "zero_shot_predictions.csv", index=False)
print(json.dumps(results, indent=1))
