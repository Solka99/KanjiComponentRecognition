# Experiment log

Every experiment variant has its own folder `results/E##_<short_name>/` with a README (question,
what changed, how to rerun, results, conclusion). Earlier folders are never overwritten. New runs
record the git commit, input file checksums and hardware in `summary.json` / `provenance.json`.

| id | date | question | headline result |
|---|---|---|---|
| [E01](results/E01_baseline_vs_components/README.md) | 2026-11-17 | Do component outputs during training improve recognition, depending on data size? | Errors −20% at 5 samples/class, −17% at 20 (significant); tie with all data |
| [E02](results/E02_zero_shot/README.md) | 2026-11-18 | Can the model recognise characters never seen in training from components? | 67% top-1 among 300 unseen kanji (chance 0.3%); baseline 0% |
| [E03](results/E03_rerank/README.md) | 2026-11-22 | Does using components at test time (re-ranking top-5) help further? | A further −5.9% errors at 5 samples/class; no significant effect with more data |
| [E04](results/E04_ruleB_region_heads/README.md) | 2026-11-22 | Rule B labels + one component classifier shared across position regions: are rare/unseen pairs detected, do results change? | All data: errors −12% vs baseline (p = 0.006), tie with E01; zero-shot among all 3036 kanji 47% (E02: 28%); never-seen pairs detected in only 9% |
| [E05](results/E05_component_maps/README.md) | 2026-12-01 | Where do the component outputs look: occlusion and Grad-CAM heatmaps, pointing and deletion tests for E01/E04 | Detected components are found in the half KanjiVG names 97–99% of the time (chance 50%), also on unseen kanji |
| [E06](results/E06_shape_labels/README.md) | 2026-12-15 | Shape-only labels: does labelling 氵 without also labelling its original 水 help? | No: 437 errors vs E04 408 (p = 0.15), zero-shot among all 3036 unchanged (46.8% vs 47.3%); the 水 output stops firing on 氵 (98% → 1%) |
| [E07](results/E07_self_labels/README.md) | 2026-12-15 | Self-labels: does labelling a character that is also a component with itself (水 → 水) help, on E04 and E06 labels? | Detector fires on its own character 33% → 94%; zero-shot among 300 64% → 69% in both schemes, among all 3036 up to 49.5% (shape-only); recognition unchanged within noise (408–437 errors) |
| [E08](results/E08_computed_positions/README.md) | 2026-12-16 | Can the position of every part (top-level and nested) be computed from stroke coordinates, and does it agree with KanjiVG? (analysis, no training) | Agrees with KanjiVG on 98.2% of whole-character positions; gives a position to 98.5% of the 4,997 nested parts that have none; 16–19% of KanjiVG's nested positions name a half the part is not in |
| [E09](results/E09_nested_positions/README.md) | 2026-12-16 | Position labels for nested parts, computed from stroke coordinates (two variants): does the model find them, do results improve? | Nested parts found at their place 4% → 70–75%; zero-shot among 300 unchanged (69–70%), among all 3036 worse (49.5% → 47%); recognition unchanged (411 → 416 / 440 errors) |


## Shared inputs
| file | what | used by |
|---|---|---|
| `data/etl9b/etl9b_cache.npz` | ETL9B images, labels, writer split (`scripts/build_cache.py`; not in git, licence) | all |
| `data/component_targets_df5.npz` | labels, cutoff: component / component@position in ≥5 characters | E01–E03 |
| `data/component_targets_ruleB_regions.npz` | labels, rule B: components in ≥2 characters, component × 10 regions | E04 |
| `data/component_targets_ruleB_shape.npz` | labels, rule B with shape-only variant labels (no `kvg:original`), plus shape → original lookup table | E06 |
| `data/component_targets_ruleB_self.npz` | labels, rule B (as E04) plus self-labels | E07 |
| `data/component_targets_ruleB_shape_self.npz` | labels, rule B shape-only (as E06) plus self-labels | E07 |
| `data/component_targets_ruleB_shape_self_nested80.npz` | as E07 shape-only + self, plus computed positions for nested parts (up to two halves ≥ 80%) | E09 |
| `data/component_targets_ruleB_shape_self_nested60single.npz` | same, one half ≥ 60% | E09 |
| `data/heldout_characters.txt` | 300 kanji hidden from training | E02, E04 |

## Adding an experiment
1. Pick the next id and create `results/E##_<short_name>/`.
2. New labels go into a new file (`scripts/build_labels.py --output data/component_targets_<rule>.npz`);
   new model or loss variants become options of `scripts/train.py` whose defaults keep earlier runs reproducible.
3. Train with `--results-dir results/E##_<short_name>` (and `--targets` if labels changed).
4. Write the folder README from the template of E01 and add a row above.
