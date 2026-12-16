"""E08: compute the position of every component from the KanjiVG stroke coordinates and compare
with KanjiVG's own kvg:position.

Writes into --results-dir: parts.csv (one row per part), summary.json, disagreements.csv and
figure_disagreements.png.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from kanji_components.geometry import HALVES, character_parts, computed_regions, dominant_half
from kanji_components.provenance import write_provenance

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default="results/E08_computed_positions")
parser.add_argument("--targets", default="data/component_targets_ruleB_shape_self.npz",
                    help="label file that defines the characters and the component vocabulary")
parser.add_argument("--thresholds", type=float, nargs="+", default=[0.6, 0.7, 0.8, 0.9])
parser.add_argument("--threshold", type=float, default=0.8, help="threshold used in parts.csv")
parser.add_argument("--font", default=None, help="font file with CJK glyphs for the figure titles")
parser.add_argument("--heldout", default="data/heldout_characters.txt")
arguments = parser.parse_args()
results_dir = Path(arguments.results_dir)
results_dir.mkdir(parents=True, exist_ok=True)

archive = np.load(arguments.targets)
characters = list(archive["characters"])
vocabulary = set(archive["nested_vocabulary"])

rows = []
for character in characters:
    for part_index, part in enumerate(character_parts(character)):
        position = part.kanjivg_position
        kind = "none" if position is None else ("half" if position in HALVES else "enclosing or other")
        rows.append({"character": character, "part_index": part_index, "element": part.element,
                     "in_vocabulary": part.element in vocabulary,
                     "level": "top-level" if part.top_level else "nested",
                     "kanjivg_position": position or "none", "kanjivg_kind": kind,
                     "relative_to_subgroup": part.relative,
                     **{f"share_{half}": round(part.half_shares[half], 3) for half in HALVES},
                     "width": round(part.extent[0], 3), "height": round(part.extent[1], 3),
                     "dominant_half": dominant_half(part),
                     "dominant_share": round(max(part.half_shares.values()), 3),
                     "computed_regions": "+".join(computed_regions(part, arguments.threshold)) or "none"})
parts = pd.DataFrame(rows)
parts["kanjivg_half_share"] = [row[f"share_{row['kanjivg_position']}"] if row["kanjivg_kind"] == "half"
                               else np.nan for row in rows]
parts.to_csv(results_dir / "parts.csv", index=False)


def agreement(frame, threshold):
    """KanjiVG names one half. same: that half holds >= threshold of the strokes; different:
    it does not, but another half does; unclear: no half reaches the threshold."""
    kanjivg_share = frame.kanjivg_half_share.to_numpy()
    any_clear = frame.dominant_share.to_numpy() >= threshold
    same = kanjivg_share >= threshold
    return {"parts": int(len(frame)), "same": float(same.mean()),
            "different": float((~same & any_clear).mean()), "unclear": float((~any_clear).mean())}


def coverage(frame, threshold):
    clear = frame.dominant_share >= threshold
    return {"parts": int(len(frame)), "computed_region_found": float(clear.mean()),
            "dominant_half_counts": frame[clear].dominant_half.value_counts().to_dict()}


with_half = parts[parts.kanjivg_kind == "half"]
groups = {
    "top-level, position refers to the whole character": with_half[(with_half.level == "top-level")
                                                                  & ~with_half.relative_to_subgroup],
    "top-level, position relative to a sub-group": with_half[(with_half.level == "top-level")
                                                             & with_half.relative_to_subgroup],
    "nested": with_half[with_half.level == "nested"],
}
summary = {"characters": len(characters), "parts": int(len(parts)),
           "parts_by_level_and_kanjivg_position": parts.groupby(["level", "kanjivg_kind"]).size()
           .rename("parts").reset_index().to_dict("records"),
           "agreement_where_kanjivg_names_a_half": {
               name: {str(threshold): agreement(frame, threshold) for threshold in arguments.thresholds}
               for name, frame in groups.items()},
           "coverage_where_kanjivg_has_no_position": {
               level: {str(threshold): coverage(parts[(parts.level == level) & (parts.kanjivg_kind == "none")],
                                                threshold) for threshold in arguments.thresholds}
               for level in ["top-level", "nested"]},
           "enclosing_positions": parts[parts.kanjivg_kind == "enclosing or other"]
           .groupby("kanjivg_position").agg(parts=("element", "size"), mean_width=("width", "mean"),
                                            mean_height=("height", "mean"),
                                            mean_dominant_share=("dominant_share", "mean"))
           .round(2).reset_index().to_dict("records")}
reference = groups["top-level, position refers to the whole character"]
summary["confusion_top_level_absolute_dominant_half"] = pd.crosstab(
    reference.kanjivg_position, reference.dominant_half).to_dict()
(results_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

disagreements = with_half[with_half.kanjivg_half_share < 0.5]
disagreements.to_csv(results_dir / "disagreements.csv", index=False)
heldout = set(Path(arguments.heldout).read_text().strip())
heldout_top_level = parts[parts.character.isin(heldout) & (parts.level == "top-level")]
summary["heldout_characters"] = {
    "with_a_relative_top_level_position": int(heldout_top_level[heldout_top_level.relative_to_subgroup
                                                                 & (heldout_top_level.kanjivg_kind == "half")]
                                              .character.nunique()),
    "of_them_where_kanjivg_half_holds_under_half_of_the_strokes": int(
        heldout_top_level[heldout_top_level.relative_to_subgroup
                          & (heldout_top_level.kanjivg_half_share < 0.5)].character.nunique()),
    "with_a_top_level_part_without_position": int(
        heldout_top_level[heldout_top_level.kanjivg_kind == "none"].character.nunique()),
    "of_them_all_missing_positions_computable": int(
        (heldout_top_level[heldout_top_level.kanjivg_kind == "none"]
         .groupby("character").dominant_share.min() >= arguments.threshold).sum()),
}
(results_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
write_provenance(results_dir, [arguments.targets, arguments.heldout])


def draw_examples(examples, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname=arguments.font) if arguments.font else None
    figure, axes = plt.subplots(3, 6, figsize=(15, 9.6))
    for axis, example in zip(axes.flat, examples.itertuples()):
        part = character_parts(example.character)[example.part_index]
        from kanji_components.geometry import group_segments
        from kanji_components.kanjivg import root_group
        starts, ends = group_segments(root_group(example.character))
        axis.add_collection(LineCollection(np.stack([starts, ends], axis=1), colors="#b0b0b0", linewidths=3))
        axis.add_collection(LineCollection(np.stack(part.segments, axis=1), colors="#d9662b", linewidths=3))
        low, high = np.minimum(starts, ends).min(0), np.maximum(starts, ends).max(0)
        centre = (low + high) / 2
        axis.axvline(centre[0], color="#4a7fd1", linewidth=0.8, linestyle="--")
        axis.axhline(centre[1], color="#4a7fd1", linewidth=0.8, linestyle="--")
        axis.set_xlim(0, 109)
        axis.set_ylim(109, 0)
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(f"{example.element} in {example.character} ({example.level})\n"
                       f"KanjiVG: {example.kanjivg_position}   computed: {example.dominant_half}",
                       fontproperties=font, fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=110)


order = disagreements.sort_values("kanjivg_half_share")
picked = pd.concat([order[order.level == "top-level"].head(6),
                    order[(order.level == "nested") & ~order.relative_to_subgroup]
                    .drop_duplicates("element").head(12)])
draw_examples(picked, results_dir / "figure_disagreements.png")

print(json.dumps(summary, indent=1, ensure_ascii=False))
print("disagreements (KanjiVG half holds under 50% of the strokes):", len(disagreements))
print(disagreements.groupby(["level", "relative_to_subgroup"]).size())
