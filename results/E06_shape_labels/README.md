# E06 — Shape-only component labels

**Date:** 2026-12-15 · **Status:** done · **Builds on:** E04 (same model, settings and held-out set; only the labels differ), E01 (baseline reused)

## Question
Some components are drawn differently depending on where they stand: 水 becomes 氵 on the left,
火 becomes 灬 at the bottom. KanjiVG links the drawn shape to its original (`kvg:original`).
Until now a kanji such as 海 got both labels, 氵 and 水, so the output "水" had to fire on two
different drawings. Does the model work better when every component is labelled only with the
shape that is actually drawn?

## What changed compared with E04
1. **Labels**, `data/component_targets_ruleB_shape.npz` (`build_labels.py --variant-labels shape`):
   - a component is labelled with its drawn shape only; the original is no longer added
     (海: 丿水氵毋母毎 → 丿氵毋毎; 熱 loses 火 and 八, 忙 loses 心 and 匚);
   - exception: a variant shape in fewer than 2 kanji cannot have a label of its own and keeps the
     original's label (5 shapes, e.g. ⺷ → 羊);
   - the 65 dropped links (氵→水, 灬→火, …) are stored in the label file as a lookup table
     (`variant_shapes`, `variant_originals`) for use after prediction.
   - Nested labels 726 → 700 (26 originals no longer reach 2 kanji: 攴, 襾, 网, 邑, 阜, 肉, …);
     mean labels per kanji 5.09 → 4.50. Positioned components 693 → 689 (戔, 母, 肉, 阜 drop out),
     positive component@region pairs 1364 → 1360. Position labels already used the shape only.
2. Nothing else: same architecture (`--position-head regions`), split, seed, epochs (8), held-out list.
   The default `--variant-labels both` rebuilds E04's label file exactly (checked array by array).

⚠️ Side effects of the label change on the zero-shot test: the held-out kanji 曾 now has the same
labels as 曽 (both 日八田), so it can no longer be told apart by components (1 of 300). As in E04,
9 held-out kanji have a label no training kanji has.

## Hardware
Both runs on a Kaggle T4 GPU (`kaggle/E06_shape_labels/run.ipynb`, 2026-12-15, ≈43 s per epoch),
code snapshot in `kaggle_code_version.txt`.
⚠️ E04's held-out run was trained on the laptop CPU, E06's on the GPU (different random shifts);
the full-data runs of E04 and E06 are both on a T4. One seed each.

## How to rerun
```
.venv/bin/python scripts/build_labels.py --rule regions --min-document-frequency 2 \
    --variant-labels shape --output data/component_targets_ruleB_shape.npz
bash scripts/run_E06.sh                      # or the Kaggle recipe in kaggle/E06_shape_labels
.venv/bin/python scripts/compare_variant_labels.py    # comparison.json, variant_pairs.csv
```

## Results

### Recognition of trained characters (all samples, test set, 60,723 images)
| model | test top-1 | errors | vs E01 baseline: fixed / broken, McNemar p |
|---|---|---|---|
| E01 baseline | 0.9923 | 465 | – |
| E04 (shape + original labels) | 0.9933 | 408 | 239 / 182, p = 0.006 |
| E06 (shape-only labels) | 0.9928 | 437 | 240 / 212, p = 0.20 |

E06 vs E04 directly: fixed 172, broken 201, p = 0.15 (not significant).
Re-ranking the top-5 with components (weight 0.1 chosen on validation): 0.99280 → 0.99285,
fixed 43 / broken 40, p = 0.83.

### Zero-shot: 300 held-out characters (5,988 test images)
| candidates | E04 top-1 | E06 top-1 | E04 top-5 | E06 top-5 |
|---|---|---|---|---|
| 300 held-out | 0.637 | 0.636 | 0.788 | 0.785 |
| all 3036 | 0.473 | 0.468 | 0.662 | 0.662 |

Trained characters recognised from components alone (among all 3036): 0.811 → 0.823.
Never-seen component@position pairs detected: 5% (E04: 9%), seen pairs 65% (E04: 64%).

### Component detection (full-data run, test set)
The labels now mean what was intended: the original's output no longer fires on the variant shape.

| original | fires on kanji that only contain the variant shape: E04 | E06 |
|---|---|---|
| 水 (on 氵 kanji) | 98% | 1% |
| 手 (on 扌) | 97% | 0% |
| 火 (on 灬) | 97% | 1% |
| 心 (on 忄) | 96% | 5% |
| 人 (on 亻) | 92% | 16% |

Detection quality (F1 at each label's best threshold, mean over labels present in both experiments):

| label group | labels | E04 | E06 |
|---|---|---|---|
| originals that have a variant shape (水, 火, 心, …) | 30 | 0.66 | 0.70 |
| variant shapes (氵, 灬, 忄, …) | 54 | 0.80 | 0.78 |
| all other labels | 616 | 0.88 | 0.87 |

The originals' numbers are not like for like: in E04 "水" covers 203 kanji, in E06 only the 13
with the plain shape. Per pair the picture is mixed (`variant_pairs.csv`): 水 0.85 → 0.67,
手 0.86 → 0.65, 火 0.78 → 0.67, but 心 0.73 → 0.76, 犬 0.70 → 0.91, 衣 0.68 → 0.76. The variant
shapes themselves are detected as before (氵 0.93 → 0.93, 忄 0.90 → 0.90, 灬 0.89 → 0.86).

## Conclusion
- The hypothesis is not supported. Labelling only the drawn shape does not improve recognition
  (437 vs 408 errors, p = 0.15) and leaves zero-shot unchanged (46.8% vs 47.3% among all 3036).
  All differences from E04 are within chance for one seed.
- With shape-only labels the model is no longer significantly better than the baseline
  (p = 0.20; E04: p = 0.006). This is weak evidence that the link to the original is useful extra
  information during training, not noise.
- The lower detection quality of shared labels measured before this experiment was therefore not
  caused by sharing. Hypothesis: these labels are hard because their plain shapes are simple,
  common-looking strokes (人, 二, 土) or rare (plain 水 in 13 kanji).
- Once separated, originals with few plain occurrences get worse (水, 手, 火). Hypothesis: the
  missing self-label hurts more here, because the character 水 itself is still labelled
  "no 水" (see `todo_character_as_own_component.md`); with only 13 positive kanji that
  contradiction weighs more.
- Practical answer for the thesis: both labelling schemes give the same accuracy. Keeping both
  labels (E04) is the safer default; shape-only labels are the cleaner description (each output
  means one drawing) and the lookup table recovers the meaning for display.

## Files
- `heldout_multitask/`: zero-shot run, `zero_shot.json`, `zero_shot_predictions.csv`.
- `multitask_all/`: full-data run. `rerank/`: `rerank.json`, `rerank_changes.csv`.
- `comparison.json`, `variant_pairs.csv`: E04 vs E06 (`scripts/compare_variant_labels.py`).
- `kaggle_code_version.txt`, `kaggle_run.log`: code snapshot and log of the Kaggle run.
- `*_predictions.npz` are regenerable and not in git.
