# E09 — Position labels for nested parts, computed from stroke coordinates

**Date:** 2026-12-16 · **Status:** done · **Builds on:** E07 (shape-only + self-labels: same component labels, model, settings, held-out set), E08 (the position computation)

## Question
Until now only top-level parts have a position label. A nested part such as 巾 in 常 is trained
as "at no position", although it is plainly at the bottom; the E07 model has learned to stay
silent about such parts (it claims their position in 4% of cases). Does giving nested parts a
computed position make the model find them, and does it improve recognition and zero-shot?

## What changed compared with E07 (shape-only + self-labels)
1. **Labels** (`build_labels.py --nested-position-threshold`): every nested part whose component
   has position outputs gets the halves (left / right / top / bottom) of the whole character that
   hold enough of its stroke length (E08 method). Two variants:

   | runs | label file | rule | labels added | position labels per kanji (E07: 1.64) |
   |---|---|---|---|---|
   | `multitask_all`, `heldout_multitask` | `component_targets_ruleB_shape_self_nested80.npz` | up to two halves holding ≥ 80% | 10,218 | 5.00 |
   | `single60_…` | `component_targets_ruleB_shape_self_nested60single.npz` | the strongest half, if it holds ≥ 60% | 8,037 | 4.28 |

   Example 採: 木@bottom + 木@right (two halves) or 木@bottom (one half); 常 gains 巾@bottom.
2. Unchanged: component labels, top-level position labels (as KanjiVG gives them), the 689 × 10
   position outputs, architecture, split, seed, epochs (8), held-out list. The default options
   still rebuild the E04 and E07 label files exactly (checked array by array).

⚠️ Components that are never top-level in any character have no position outputs, so their
nested positions cannot be labelled. ⚠️ Nested parts without a clear half (13% at 0.8) stay
"at no position". ⚠️ Enclosing positions are not computed (see E08).
With the new labels all 300 held-out kanji have a unique description (E07: 299).

## Hardware
All four runs on a Kaggle T4 GPU (`kaggle/E09_nested_positions/run.ipynb`, 2026-12-16, ≈39 s per
epoch), code snapshot in `kaggle_code_version.txt`. E07's reference runs are also T4. One seed each.

## How to rerun
```
.venv/bin/python scripts/build_labels.py --rule regions --min-document-frequency 2 --variant-labels shape \
    --self-label --nested-position-threshold 0.8 --output data/component_targets_ruleB_shape_self_nested80.npz
.venv/bin/python scripts/build_labels.py --rule regions --min-document-frequency 2 --variant-labels shape \
    --self-label --nested-position-threshold 0.6 --nested-position-max-halves 1 \
    --output data/component_targets_ruleB_shape_self_nested60single.npz
bash scripts/run_E09.sh                      # or the Kaggle recipe in kaggle/E09_nested_positions
.venv/bin/python scripts/compare_nested_positions.py     # comparison.json
```

## Results

### Does the model now find nested parts? (share of true cases claimed at p ≥ 0.5)
| | E07 | E09 two halves 0.8 | E07 | E09 one half 0.6 |
|---|---|---|---|---|
| nested positions, trained kanji (full-data run) | 3.8% | 75.3% | 4.7% | 70.0% |
| nested positions, held-out kanji | 3.3% | 69.1% | 3.8% | 64.2% |
| top-level positions, trained kanji | 87.5% | 86.3% | 87.5% | 86.4% |
| top-level positions, held-out kanji | 65.1% | 73.4% | 65.1% | 74.4% |
| position claims that are true (new labels) | 41.9% | 28.5% | 41.8% | 26.8% |

(E07 columns are scored against each variant's labels, hence two columns.)

### Recognition of trained characters (all samples, test set, 60,723 images)
| model | errors | vs E01 baseline (465): fixed / broken, McNemar p | vs E07: fixed / broken, p |
|---|---|---|---|
| E07 shape-only + self | 411 | 241 / 187, p = 0.010 | – |
| E09 two halves 0.8 | 416 | 248 / 199, p = 0.023 | 155 / 160, p = 0.82 |
| E09 one half 0.6 | 440 | 242 / 217, p = 0.26 | 152 / 181, p = 0.12 |

Re-ranking the top-5 with components (two halves, weight 0.02): 0.99315 → 0.99322, fixed 16 /
broken 12, p = 0.57.

### Zero-shot: 300 held-out characters (5,988 test images)
| | E07 | E09 two halves 0.8 | E09 one half 0.6 |
|---|---|---|---|
| among the 300, top-1 | 0.694 | 0.689 | 0.704 |
| among the 300, top-5 | 0.846 | 0.861 | 0.873 |
| among all 3036, top-1 | 0.495 | 0.469 | 0.475 |
| among all 3036, top-5 | 0.675 | 0.683 | 0.696 |
| trained kanji from components alone, among all 3036 | 0.863 | 0.802 | 0.804 |

Paired with E07 on the same images, top-1: among the 300, 448 fixed / 473 broken (p = 0.43) and
451 / 386 (p = 0.027); among all 3036, 479 / 636 and 445 / 566 (both p < 0.001, worse).
⚠️ These p-values treat images of one kanji as independent and each model is one training run.

Which outputs carry the zero-shot result (top-1 among the 300 / among all 3036):
| outputs used for matching | E07 | E09 two halves 0.8 | E09 one half 0.6 |
|---|---|---|---|
| component labels only | 0.635 / 0.406 | 0.632 / 0.393 | 0.647 / 0.398 |
| position labels only | 0.493 / 0.378 | 0.549 / 0.399 | 0.569 / 0.430 |
| both (the reported result) | 0.694 / 0.495 | 0.689 / 0.469 | 0.704 / 0.475 |

Never-seen component@position pairs (5 pairs, 97 image-pairs): detected 0% (E07: 9% of 7 pairs).

## Conclusion
- The labels work as labels: the model now claims a nested part at its place in 70–75% of cases
  (E07: 4%), on held-out kanji in 64–69%, and top-level positions on held-out kanji are found
  more often (65% → 73–74%).
- The position outputs alone describe a kanji better than before (zero-shot from positions only:
  49% → 55–57% among the 300, 38% → 40–43% among all 3036).
- But the reported result, components and positions together, does not improve: among the 300
  it is unchanged (69% → 69–70%), among all 3036 it gets worse (49.5% → 47%), and trained kanji
  are identified from components alone less often (86% → 80%).
- Recognition with all data is unchanged within run-to-run noise (411 → 416 / 440 errors).
- Hypothesis for the missing gain: the new position labels mostly repeat what the component
  labels already say (the same parts, now with a place), so the two scores are no longer
  independent pieces of evidence, while the position head makes more false claims than before
  (true share of its claims 42% → 27–29%). Adding the two log-likelihoods then counts the same
  mistakes twice. Not tested here: weighting the two scores, or calibrating the position outputs.
- Between the variants, "one half at 0.6" is slightly better for zero-shot and "two halves at
  0.8" for recognition; neither difference is established with one seed.

## Files
- `heldout_multitask/`, `multitask_all/`, `rerank/`: two halves at threshold 0.8.
- `single60_heldout_multitask/`, `single60_multitask_all/`: one half at threshold 0.6.
- `comparison.json` (`scripts/compare_nested_positions.py`). The "which outputs" table was
  computed with a one-off script from the `test_predictions.npz` files of the held-out runs.
- `kaggle_code_version.txt`, `kaggle_run.log`. `*_predictions.npz` are regenerable and not in git.
