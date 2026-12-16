# E08 — Positions computed from stroke coordinates vs KanjiVG positions

**Date:** 2026-12-16 · **Status:** done (analysis only, no training) · **Builds on:** label vocabulary of E07 (`component_targets_ruleB_shape_self.npz`)

## Question
KanjiVG's `kvg:position` is missing for many parts, exists only rarely for nested parts, and inside
a sub-group it refers to that sub-group. Can the position of every part, top-level and nested, be
computed from the stroke coordinates instead, and how well does the computed position agree with
KanjiVG where KanjiVG gives one?

## Method (`src/kanji_components/geometry.py`, `scripts/compare_positions.py`)
- Every stroke path is cut into short straight segments. For each labelled part (split parts
  merged), the share of its stroke length in the left / right / top / bottom half of the whole
  character's bounding box is computed.
- A part is **in a half** when that half holds at least a threshold share of its strokes. A part
  can be in two halves (a quarter of the image), one, or none (it spans the character).
- Compared with KanjiVG wherever KanjiVG names a half: **same** = the named half reaches the
  threshold; **different** = it does not, but another half does; **unclear** = no half does.

⚠️ The threshold is a choice: a low one assigns more parts but accepts parts that straddle the
middle. Results are given for 0.6–0.9; `parts.csv` uses 0.8.
⚠️ Halves are split at the middle of the character's bounding box in the KanjiVG drawing; a
handwritten character need not be centred the same way.
⚠️ Enclosing positions (kamae, tare, nyo and their contents) are not computed: a part that wraps
around spans the whole character (mean width 0.84–0.93, height 0.90–0.92), which the half shares
cannot tell apart from a part that simply fills it.

## How to rerun
```
.venv/bin/python scripts/compare_positions.py --font <CJK font file>
```

## Results (3,036 ETL9B characters, 14,533 parts)

### What KanjiVG provides
| KanjiVG position | top-level parts | nested parts |
|---|---|---|
| a half (left, right, top, bottom) | 4,803 | 3,236 |
| enclosing (kamae, tare, nyo, …) | 465 | 161 |
| none | 871 | 4,997 |

### Agreement where KanjiVG names a half
| parts | n | threshold 0.6: same / different / unclear | threshold 0.8: same / different / unclear |
|---|---|---|---|
| top-level, position refers to the whole character | 4,519 | 98.2% / 0.4% / 1.4% | 80.4% / 0.0% / 19.6% |
| top-level, position relative to a sub-group | 284 | 90.8% / 6.7% / 2.5% | 78.9% / 9.9% / 11.3% |
| nested | 3,236 | 82.9% / 15.9% / 1.1% | 71.1% / 19.0% / 9.9% |

Dominant computed half against KanjiVG for the 4,519 reference parts: 4,473 on the diagonal (99.0%).

### Where KanjiVG has no position
| parts | n | region computed at 0.6 | at 0.8 |
|---|---|---|---|
| top-level | 871 | 91.7% | 69.6% |
| nested | 4,997 | 98.5% | 86.8% |

### The 300 held-out characters
- 113 have a top-level part without a KanjiVG position; for 63 of them every missing position is
  computable at threshold 0.8.
- 35 have a top-level position relative to a sub-group; in only 1 of them does the half KanjiVG
  names hold less than half of the part's strokes.

### Disagreements
`disagreements.csv`: 425 parts where the half KanjiVG names holds under 50% of the strokes
(378 nested, 22 nested inside a sub-group, 14 + 11 top-level). `figure_disagreements.png` shows 18.
- Nested: the position is relative to the parent part. 木 in 黍 is "bottom" of 禾 but lies in the
  top half of the character; 口 in 嘉 is "bottom" of 壴 but in the top half.
- Top-level: mostly parts that straddle the middle (十 in 千, 衣 in 哀 with a part above and
  below) — here KanjiVG and the geometry are both defensible.

## Conclusion
- The computation is trustworthy: where KanjiVG's position refers to the whole character, the
  computed half is the same in 98.2% of parts and different in 0.4% (threshold 0.6).
- It adds most for nested parts: 4,997 have no KanjiVG position and 98.5% (0.6) or 86.8% (0.8)
  get a computed one; of the 3,236 nested parts that have one, 16–19% name a half the part is
  not in, because the position is relative to the parent.
- Correction to an earlier working assumption: top-level positions relative to a sub-group are
  rarely *wrong* (6.7–9.9%). They are usually *incomplete*: 口 in 侃 is labelled "top", which is
  true, but it is also in the right half. The low zero-shot accuracy of those held-out kanji
  (29%) is therefore not explained by wrong regions. Hypothesis: these kanji have three or more
  parts and each part occupies only a quarter of the image, which the half-sized regions of the
  position head describe poorly.
- Missing top-level positions are only partly recoverable as halves (69.6% at 0.8): the rest
  span the character (e.g. 亻@none + 土@none in 在 are computable, 木 in 未 is not).
- Threshold trade-off: 0.6 reproduces KanjiVG best and assigns the most parts; 0.8 is stricter
  and leaves a fifth of KanjiVG's own half positions "unclear".

## Files
- `parts.csv`: one row per part (KanjiVG position, half shares, extent, computed regions at 0.8).
- `summary.json`: all tables above. `disagreements.csv`, `figure_disagreements.png`.
- `provenance.json`.
