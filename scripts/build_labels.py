"""Build component targets for the ETL9B classes from KanjiVG.

Each labelling rule gets its own file so earlier experiments stay reproducible.
Examples:
  python scripts/build_labels.py --rule pairs --min-document-frequency 5 --output data/component_targets_df5.npz
  python scripts/build_labels.py --rule regions --min-document-frequency 2 --output data/component_targets_ruleB_regions.npz
  python scripts/build_labels.py --rule regions --min-document-frequency 2 --variant-labels shape \
      --output data/component_targets_ruleB_shape.npz
  python scripts/build_labels.py --rule regions --min-document-frequency 2 --self-label \
      --output data/component_targets_ruleB_self.npz
  python scripts/build_labels.py --rule regions --min-document-frequency 2 --variant-labels shape --self-label \
      --nested-position-threshold 0.8 --output data/component_targets_ruleB_shape_self_nested80.npz
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, "src")
from kanji_components.kanjivg import VARIANT_LABEL_RULES, ComponentTargets, RegionComponentTargets

parser = argparse.ArgumentParser()
parser.add_argument("--rule", choices=["pairs", "regions"], default="pairs",
                    help="pairs: component@position labels with the frequency floor (E01-E03); "
                         "regions: rule B, component x region grid for the region head (E04)")
parser.add_argument("--min-document-frequency", type=int, default=5)
parser.add_argument("--variant-labels", choices=VARIANT_LABEL_RULES, default="both",
                    help="both: a variant shape and its kvg:original are both labels (E01-E05); "
                         "shape: only the drawn shape is a label (E06, rule regions only)")
parser.add_argument("--self-label", action="store_true",
                    help="a character that is also a component is labelled with itself (E07, rule regions only)")
parser.add_argument("--nested-position-threshold", type=float, default=None,
                    help="add computed positions for nested parts: halves holding at least this share of "
                         "the part's strokes (E09, rule regions only); default: top-level positions only")
parser.add_argument("--nested-position-max-halves", type=int, default=2, choices=[1, 2])
parser.add_argument("--output", required=True)
arguments = parser.parse_args()
regions_only = (arguments.variant_labels != "both" or arguments.self_label
                or arguments.nested_position_threshold is not None)
if regions_only and arguments.rule != "regions":
    parser.error("--variant-labels shape, --self-label and --nested-position-threshold need --rule regions")

characters = list(np.load("data/etl9b/etl9b_cache.npz", allow_pickle=False)["characters"])
if arguments.rule == "regions":
    targets = RegionComponentTargets(characters, min_document_frequency=arguments.min_document_frequency,
                                     variant_labels=arguments.variant_labels, self_label=arguments.self_label,
                                     nested_position_threshold=arguments.nested_position_threshold,
                                     nested_position_max_halves=arguments.nested_position_max_halves)
else:
    targets = ComponentTargets(characters, min_document_frequency=arguments.min_document_frequency)
targets.save(arguments.output)
print("saved", arguments.output)
print("classes:", len(characters))
print("nested vocabulary:", len(targets.nested_vocabulary), "first 20:", "".join(targets.nested_vocabulary[:20]))
print("positioned vocabulary:", len(targets.positioned_vocabulary), "first 10:", targets.positioned_vocabulary[:10])
if arguments.rule == "regions":
    print("positioned components:", len(targets.positioned_components), " regions:", targets.regions)
    print("component x region pairs positive in at least one class:", int((targets.positioned_targets.sum(0) > 0).sum()))
print("classes with no nested target:", int((targets.nested_targets.sum(1) == 0).sum()),
      " no positioned target:", int((targets.positioned_targets.sum(1) == 0).sum()))
print("mean positives per class: nested", targets.nested_targets.sum(1).mean().round(2),
      " positioned", targets.positioned_targets.sum(1).mean().round(2))
if arguments.variant_labels == "shape":
    print("shape -> original links kept as lookup table:", len(targets.variant_links),
          " first 10:", [f"{shape}->{original}" for shape, original in targets.variant_links[:10]])
if arguments.self_label:
    print("characters labelled with themselves:", len(targets.self_labelled_characters),
          " first 30:", "".join(targets.self_labelled_characters[:30]))
if arguments.nested_position_threshold is not None:
    print("position labels added for nested parts:", targets.nested_position_labels)
