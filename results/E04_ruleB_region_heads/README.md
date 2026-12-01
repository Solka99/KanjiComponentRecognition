# E04 — Rule B labels with a region-based position head

**Date:** 2026-11-22 · **Status:** done (2026-12-01) · **Builds on:** E01 (baselines reused), E02 (same held-out set), E03 (same re-ranking)

## Question
Can the model learn what a position means independently of the component, so that it detects a
component@position pair even when that pair is rare or never seen in training? And do the fuller
labels change recognition, zero-shot and re-ranking results compared with E01–E03?

## What changed compared with E01–E03
1. **Labels (rule B)**, `data/component_targets_ruleB_regions.npz`:
   - nested: components in at least 2 characters (726, was 382 at ≥5);
   - positioned: every top-level component of the nested vocabulary (693) × 10 regions, a pair is
     positive however rare it is. 1364 of the 6930 pairs are positive for at least one class.
   - top-level parts without a KanjiVG position ("none") get no positioned label; they stay in nested.
   - rare odd positions (⿵A, ⿶1 → kamae; ⿵B, ⿶2, middle → kamaec) are folded, 9 occurrences.
2. **Position head** (`--position-head regions`): instead of one independent output per pair, one
   component classifier is shared by all regions. Each region averages a fixed set of cells of the
   final 4×4 feature map (left/right/top/bottom halves, frame ring and its inside for kamae, L-shapes
   for tare and nyo and their insides); score = classifier(region features) + region bias.
   Nested head unchanged (linear on the pooled embedding). 0.72 M parameters.
3. **Zero-shot matching** ignores labels that have no positive training class; for the region head
   a pair counts as trained when its component is positive at any region. (No effect on E02, checked.)
4. Prediction files store component probabilities below 1e-4 as 0 (`--zero-below 1e-4`); scoring
   clips at 1e-4, so results are unaffected.

Everything else as E01/E02: same split, seed, augmentation, optimiser, epochs (30/20/8, held-out 8).
Baselines are not retrained: they do not use labels, so E01's baselines are the comparison.

## Scope and hardware
- **Held-out run** (`heldout_multitask`): trained on the laptop CPU, 2026-11-22.
- **Full-data run** (`multitask_all`): the CPU run was interrupted at epoch 4 of 8 when the laptop
  session ended. On 2026-11-30 it was rerun on a Kaggle GPU with `kaggle/E04_multitask_all/run.ipynb`
  (code snapshot: private Kaggle dataset `alasol/kanji-code`, version recorded in
  `CODE_VERSION.txt` and `provenance.code_version`). On a GPU the images stay on the device and the
  random shift is drawn by torch, so this run is not bit-identical to what the CPU path would give.
- **5 and 20 samples per class**: on 2026-11-30 the scope was reduced to the full-data run only.
  `multitask_5` and `multitask_20` had already been trained on the CPU (test top-1 0.9011 and 0.9812);
  their models and summaries are kept for the record but not analysed further (no predictions,
  no re-ranking).

## How to rerun
```
.venv/bin/python scripts/build_labels.py --rule regions --min-document-frequency 2 \
    --output data/component_targets_ruleB_regions.npz
bash scripts/run_E04.sh          # log in results/E04_ruleB_region_heads/queue.log
```

## Results

### Recognition of trained characters (all samples, test set, 60,723 images)
| model | test top-1 | errors | vs E01 baseline: fixed / broken, McNemar p |
|---|---|---|---|
| E01 baseline | 0.9923 | 465 | – |
| E01 component-aware (independent pair outputs, ≥5 rule) | 0.9929 | 434 | 240 / 209, p = 0.16 |
| E04 component-aware (rule B, region head) | 0.9933 | 408 | 239 / 182, p = 0.006 |

E04 vs E01 component-aware directly: fixed 215, broken 189, p = 0.21.
⚠️ The E04 full-data run is on a Kaggle T4 GPU, the E01 runs on the laptop CPU; one seed each.

Re-ranking the top-5 with components (weight 0.05 chosen on validation): 0.99328 → 0.99340,
fixed 26 / broken 19, p = 0.37. As in E03, no significant effect with all data.

Component detection (test, micro / macro F1): nested 0.54 / 0.77 (E01: 0.57 / 0.70);
positioned 0.53 / 0.66 (E01: 0.74 / 0.78). The positioned numbers are not directly comparable:
E04 scores a 693 × 10 component-region grid including tare/nyo/kamae shapes, E01 251 pairs.

### Zero-shot: 300 held-out characters (5,988 test images), same set as E02
| candidates | E02 top-1 | E04 top-1 | E02 top-5 | E04 top-5 |
|---|---|---|---|---|
| 300 held-out | 0.674 | 0.637 | 0.884 | 0.788 |
| all 3036 | 0.280 | 0.473 | 0.445 | 0.662 |

### Are never-seen component@position pairs detected? (held-out test images)
| pair | distinct pairs | image-pairs | detected at p ≥ 0.5 | median probability |
|---|---|---|---|---|
| occurs in a training character | 190 | 9,928 | 64% | 0.77 |
| never in training (component trained elsewhere) | 7 | 148 | 9% | 0.00 |

### Not analysed (scope reduced 2026-11-30)
`multitask_5` and `multitask_20` test top-1: 0.9011 and 0.9812 (E01: 0.9114 and 0.9825).

## Conclusion
- With all data, the rule B + region-head model is the only component-aware model that beats the
  baseline significantly (−12% errors, p = 0.006), but its edge over E01's component-aware model is
  within chance.
- Fuller labels make open-world zero-shot much better: 47% top-1 among all 3036 characters vs 28%
  in E02. Among the 300 held-out candidates alone it is slightly worse (64% vs 67%).
- The hypothesis that a shared classifier transfers components to positions never seen for them is
  not supported: never-seen pairs are detected in 9% of cases vs 64% for seen pairs. Only 7 such
  pairs exist, so the evidence is weak. Hypothesis: on a 4×4 feature map whose cells each see most
  of the image, the fixed regions overlap too much for "where" to separate from "what".
- GPU timing: 40 s per full-data epoch on a T4 (≈12,200 img/s) vs ≈300 s on the laptop CPU.

## Files
- `heldout_multitask/`: zero-shot run (CPU), `zero_shot.json`, `zero_shot_predictions.csv`.
- `multitask_all/`: Kaggle GPU run; `kaggle_code_version.txt` (code snapshot), `kaggle_run.log`.
- `rerank/`: `rerank.json`, `rerank_changes.csv`, `provenance.json`.
- `multitask_5/`, `multitask_20/`: trained before the scope change, kept for the record.
- `*_predictions.npz` are regenerable and not in git.
