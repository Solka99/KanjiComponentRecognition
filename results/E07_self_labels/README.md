# E07 — A character is a component of itself (self-labels)

**Date:** 2026-12-15 · **Status:** done · **Builds on:** E04 and E06 (same model, settings and held-out set; only the labels differ), E01 (baseline reused)

## Question
KanjiVG lists the parts inside a character, never the character itself. So 氷 is labelled
"contains 水", while the character 水 has no labels at all: training says "水 is absent" on
pictures of 水. 140 of the 3036 characters have no component label. Does labelling such a
character with itself make the component outputs consistent, and does it change recognition and
zero-shot results?

## What changed
1. **Labels** (`build_labels.py --self-label`): a character that is itself in the component
   vocabulary also gets its own label (水 → 水, 人 → 人, 一 → 一).
   ⚠️ The vocabulary is fixed before the self-labels are added (components in ≥2 other characters),
   so the outputs are the same 726 / 700 as in the reference; counting the self-label would let
   components of a single kanji in as well.
2. The fix is applied to both labelling schemes, because E06 did not settle which one to keep:

   | runs | label file | reference | self-labelled characters | characters without any component label |
   |---|---|---|---|---|
   | `multitask_all`, `heldout_multitask` | `data/component_targets_ruleB_self.npz` (shape + original, as E04) | E04 | 478 | 140 → 70 |
   | `shape_multitask_all`, `shape_heldout_multitask` | `data/component_targets_ruleB_shape_self.npz` (shape only, as E06) | E06 | 471 | 140 → 72 |

3. Position labels, architecture, split, seed, epochs (8) and the held-out list are unchanged.
   The default options still rebuild the E04 and E06 label files exactly (checked array by array).

⚠️ Side effects on the zero-shot test:
- 62 of the 300 held-out kanji get a self-label. That output is trained only on other kanji that
  contain the character; for 22 of them on just 2 kanji (the held-out set was chosen with "every
  label in ≥3 training kanji" under the E02 labels).
- The held-out 升 now has the same labels as 飛 (丿十廾升): 飛 contains 升 and nothing else that
  is labelled. With the linked labels 曾 and 曽 are distinguishable again; with shape-only labels
  they still are not.

## Hardware
All four runs on a Kaggle T4 GPU (`kaggle/E07_self_labels/run.ipynb`, 2026-12-15, ≈41 s per epoch),
code snapshot in `kaggle_code_version.txt`.
⚠️ E04's held-out run was trained on the laptop CPU; every other run compared here on a T4.
One seed each.

## How to rerun
```
.venv/bin/python scripts/build_labels.py --rule regions --min-document-frequency 2 --self-label \
    --output data/component_targets_ruleB_self.npz
.venv/bin/python scripts/build_labels.py --rule regions --min-document-frequency 2 --self-label \
    --variant-labels shape --output data/component_targets_ruleB_shape_self.npz
bash scripts/run_E07.sh                      # or the Kaggle recipe in kaggle/E07_self_labels
.venv/bin/python scripts/compare_self_labels.py       # comparison.json, self_label_detection.csv
```

## Results

### Does the detector now fire on its own character? (full-data runs, test set)
Share of a character's test images on which its own component output is above 0.5, averaged
over the self-labelled characters.

| labels | without self-label | with self-label |
|---|---|---|
| shape + original (E04 → E07) | 33% (median 17%) | 94% (median 100%) |
| shape only (E06 → E07) | 32% (median 17%) | 95% (median 100%) |

Still below 50% for 8 of 478 characters (つ三中八士小手氷) and 4 of 471 (一三八士).
Detection quality of these labels, scored with the self-label counted as correct (mean F1 at
each label's best threshold): 0.79 → 0.86 in both schemes.

### Recognition of trained characters (all samples, test set, 60,723 images)
| model | errors | vs E01 baseline: fixed / broken, McNemar p | vs its reference: fixed / broken, p |
|---|---|---|---|
| E01 baseline | 465 | – | – |
| E04 (shape + original) | 408 | 239 / 182, p = 0.006 | – |
| E07 (shape + original + self) | 436 | 255 / 226, p = 0.20 | 171 / 199, p = 0.16 |
| E06 (shape only) | 437 | 240 / 212, p = 0.20 | – |
| E07 (shape only + self) | 411 | 241 / 187, p = 0.010 | 185 / 159, p = 0.18 |

Re-ranking the top-5 with components (linked labels, weight 0.05): 0.99282 → 0.99305,
fixed 36 / broken 22, p = 0.09.

### Zero-shot: 300 held-out characters (5,988 test images), top-1
| candidates | E04 | E07 linked + self | E06 | E07 shape + self |
|---|---|---|---|---|
| 300 held-out | 0.637 | 0.691 | 0.636 | 0.694 |
| all 3036 | 0.473 | 0.478 | 0.468 | 0.495 |

Paired on the same images: among the 300, fixed 682 / broken 361 (linked) and 592 / 249 (shape),
both p < 0.001; among all 3036, 592 / 566, p = 0.46 (linked) and 561 / 395, p < 0.001 (shape).
⚠️ These p-values treat images as independent; images of one kanji are not, and each model is one
training run, so they overstate the certainty.

The gain among the 300 is not limited to the 62 held-out kanji that received a self-label:
with self-label 0.711 → 0.749 (linked), 0.669 → 0.710 (shape); the other 238 kanji
0.616 → 0.674 and 0.627 → 0.689.

Trained characters recognised from components alone, among all 3036 (54,735 images):
0.811 → 0.850 (linked), 0.823 → 0.863 (shape).

### Check of the E06 hypothesis (originals got worse because of the missing self-label)
Shape-only labels, F1 at best threshold with the self-label counted as correct, E06 → E07:
水 0.69 → 0.74, 手 0.61 → 0.63, 火 0.68 → 0.69; the 水 output fires on images of 水 in
70% → 96%, 手 0% → 92%. Small improvements in the expected direction, not back to the E04
level of the shared labels (水 0.85). The hypothesis explains only part of the drop.

## Conclusion
- The fix does what it was meant to: a component output now fires on its own character
  (33% → 94% of images), and 70 instead of 140 characters have an empty description.
- Recognition with all data does not change measurably. The four component-aware models make
  408–437 errors and no pair differs significantly; which of them beats the baseline
  "significantly" flips between runs (E04 and E07 shape + self do, E06 and E07 linked + self do
  not). Hypothesis: differences of about 30 errors are within training-run noise; several seeds
  per variant would be needed to say more.
- Matching by components improves: among the 300 held-out kanji 64% → 69% in both schemes, and
  trained kanji are identified from components alone 4 points more often. Among all 3036
  candidates the held-out result improves only with shape-only labels (46.8% → 49.5%).
- Best zero-shot model so far among all 3036 candidates: shape-only + self-labels, 49.5%
  (E04: 47.3%, E02: 28.0%).
- Self-labels are worth keeping: they remove a contradiction in the labels, cost nothing in
  recognition and help the component description.

## Files
- `heldout_multitask/`, `multitask_all/`, `rerank/`: linked labels + self-labels.
- `shape_heldout_multitask/`, `shape_multitask_all/`: shape-only labels + self-labels.
- `comparison.json`, `self_label_detection.csv` (one row per self-labelled character):
  `scripts/compare_self_labels.py`; the `zero_shot_paired` block of `comparison.json` was computed
  from the `zero_shot_predictions.csv` files of the four held-out runs.
- `kaggle_code_version.txt`, `kaggle_run.log`: code snapshot and log of the Kaggle run.
- `*_predictions.npz` are regenerable and not in git.
