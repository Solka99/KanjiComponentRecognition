# E05 — Where do the component outputs look?

**Date:** 2026-12-01 · **Status:** done (2026-12-01) · **Builds on:** E01 and E04 models (no training)

## Question
When a model says "日 on the left", is it looking at the 日 strokes on the left of the image, or
at something else? Does the region head of E04 look in the right places more often than E01?
Does this also hold for characters never seen in training?

## Models and images
| name | model | labels | test images |
|---|---|---|---|
| `e01_all` | E01 `multitask_all` (independent pair outputs) | `component_targets_df5.npz` | 3,000 random, non-held-out characters |
| `e04_all` | E04 `multitask_all` (region head) | `component_targets_ruleB_regions.npz` | same 3,000 |
| `e04_heldout` | E04 `heldout_multitask` | `component_targets_ruleB_regions.npz` | 3,000 random, held-out characters only |

Explained: every true component@position label with a half position (left, right, top, bottom)
that the model detects with probability ≥ 0.5.

## Methods (`scripts/explain_components.py`)
- **Occlusion:** a 16×16 blank patch slides over the image in steps of 8 px; the map is the drop
  in the label's probability, averaged per pixel. Measures what the model depends on.
- **Grad-CAM** on the last 8×8 convolution stage: gradient-weighted feature maps, ReLU-ed.
- **Pointing test:** is the map's peak in the half KanjiVG names, and what share of the positive
  heat lies there? Chance: 50%.
- **Deletion test:** probability drop when the named half is erased vs when the opposite half is.
  A model that uses the component's own strokes loses more when its half is erased.
- **Gallery** (`gallery/`): per image, occlusion (top row) and Grad-CAM (bottom row) for each
  detected component@position label in its own colour, marked "in KanjiVG" or "false alarm", next
  to the KanjiVG drawing coloured by component. 40 images per model.

⚠️ Halves are a coarse location: ETL9B has no stroke-level annotation, so the test checks the side,
not the exact strokes. ⚠️ Patch 16 px / stride 8 px and Grad-CAM at the 8×8 stage are choices;
finer patches give sharper but noisier maps.

## Figures for slides
- `figure_heatmap_examples.png`: 岐 and 鬼 from the held-out gallery (true parts and false alarms).
- `figure_heatmap_three_components.png`: 堅 and 腎, the only held-out kanji with three positioned
  components that the zero-shot model detects completely and names correctly (test images 149580,
  362817); occlusion map per KanjiVG component. Made by a one-off script reusing the functions in
  `scripts/explain_components.py`.

## How to rerun
On Kaggle: `kaggle kernels push -p kaggle/E05_component_maps` (data: private dataset
`alasol/kanji-data` incl. the three model files, KanjiVG drawings and font; code: `alasol/kanji-code`).
Locally:
```
.venv/bin/python scripts/explain_components.py --results-dir results/E05_component_maps \
  --images 3000 --gallery 40 --font /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc \
  --model e01_all results/E01_baseline_vs_components/multitask_all/model.pt data/component_targets_df5.npz trained \
  --model e04_all results/E04_ruleB_region_heads/multitask_all/model.pt data/component_targets_ruleB_regions.npz trained \
  --model e04_heldout results/E04_ruleB_region_heads/heldout_multitask/model.pt data/component_targets_ruleB_regions.npz heldout
```

## Results
Run on a Kaggle T4 GPU (`kaggle_code_version.txt`, `kaggle_run.log`).

| | E01 all data | E04 all data | E04 held-out kanji |
|---|---|---|---|
| true half-position labels on 3,000 images | 2,591 | 4,463 | 4,859 |
| detected (p ≥ 0.5) and explained | 98% | 90% | 65% |
| occlusion peak in the named half | 97% | 98% | 99% |
| Grad-CAM peak in the named half | 97% | 94% | 98% |
| share of occlusion heat in the named half | 91% | 87% | 89% |
| erasing the named half hurts more than the opposite half | 97% | 90% | 96% |
| mean probability drop: named half / opposite half | 0.97 / 0.38 | 0.88 / 0.47 | 0.85 / 0.36 |

Chance for the pointing test is 50%. By position (occlusion peak in half, E04 all data): left 99%,
right 98%, top 97%, bottom 95%. Bottom is the weakest position for all three models.
Per-pair numbers: `pairs.csv`; per-position tables: `summary.json` (`by_position`).

## Conclusion
- When a model detects a component, it looks at the right part of the image: the occlusion peak
  is in the half KanjiVG names for 97–99% of detections, and erasing that half removes the
  detection in 90–97% of cases. The component outputs respond to the component's own strokes.
- This holds for kanji the model never saw (E04 held-out): 99% of detected components are found in
  the right half, so zero-shot recognition rests on real part detection, not on memorised wholes.
- The gallery shows the E04 weakness directly: false alarms such as 鬼@left / 鬼@right / 鬼@bottom
  look at the same strokes as the true label. The model knows *what* is there more reliably than
  *where*, matching the E04 finding that never-seen pairs are rarely detected.
- ⚠️ Only detected labels are explained, so the test says nothing about components the model
  misses (2%, 10% and 35% of true labels).
