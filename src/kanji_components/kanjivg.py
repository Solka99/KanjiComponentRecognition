"""Component targets derived from KanjiVG decomposition trees."""
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

KANJIVG_DIR = Path("data/kanji")
KVG = "{http://kanjivg.tagaini.net}"
SVG_GROUP_TAG = "{http://www.w3.org/2000/svg}g"
SVG_PATH_TAG = "{http://www.w3.org/2000/svg}path"


def root_group(character, kanjivg_dir=KANJIVG_DIR):
    root = ET.parse(kanjivg_dir / f"{ord(character):05x}.svg").getroot()
    stroke_paths = next(g for g in root.iter(SVG_GROUP_TAG) if g.get("id", "").startswith("kvg:StrokePaths"))
    return next(g for g in stroke_paths if g.tag == SVG_GROUP_TAG)


def main_components(group):
    """Direct labelled children; unlabelled groups are transparent. Returns (element, position) pairs."""
    pairs = []
    pending = [child for child in group if child.tag == SVG_GROUP_TAG]
    while pending:
        candidate = pending.pop(0)
        element = candidate.get(KVG + "element")
        if element is not None:
            pairs.append((element, candidate.get(KVG + "position") or "none"))
        else:
            pending = [child for child in candidate if child.tag == SVG_GROUP_TAG] + pending
    return pairs


def nested_components(group):
    """Every labelled group below the root at any depth, split parts counted once, variants also
    mapped to their kvg:original form."""
    elements = set()
    for descendant in group.iter(SVG_GROUP_TAG):
        if descendant is group or descendant.get(KVG + "element") is None:
            continue
        if descendant.get(KVG + "part") not in (None, "1"):
            continue
        elements.add(descendant.get(KVG + "element"))
        original = descendant.get(KVG + "original")
        if original:
            elements.add(original)
    return elements


def stroke_count(group):
    return sum(1 for _ in group.iter(SVG_PATH_TAG))


class ComponentTargets:
    """Multi-hot component targets for a list of characters.

    nested_vocabulary: components (any depth) with document frequency >= min_document_frequency.
    positioned_vocabulary: (main component, position) pairs with the same frequency floor.
    """

    def __init__(self, characters, min_document_frequency=5, kanjivg_dir=KANJIVG_DIR):
        self.characters = list(characters)
        self.nested_sets, self.positioned_sets, self.stroke_counts = [], [], []
        for character in self.characters:
            group = root_group(character, kanjivg_dir)
            self.nested_sets.append(nested_components(group))
            self.positioned_sets.append({f"{element}@{position}" for element, position in main_components(group)})
            self.stroke_counts.append(stroke_count(group))
        self.nested_vocabulary = self._vocabulary(self.nested_sets, min_document_frequency)
        self.positioned_vocabulary = self._vocabulary(self.positioned_sets, min_document_frequency)
        self.nested_targets = self._multi_hot(self.nested_sets, self.nested_vocabulary)
        self.positioned_targets = self._multi_hot(self.positioned_sets, self.positioned_vocabulary)

    @staticmethod
    def _vocabulary(label_sets, min_document_frequency):
        document_frequency = Counter(label for labels in label_sets for label in labels)
        kept = [label for label, count in document_frequency.items() if count >= min_document_frequency]
        return sorted(kept, key=lambda label: (-document_frequency[label], label))

    @staticmethod
    def _multi_hot(label_sets, vocabulary):
        index = {label: position for position, label in enumerate(vocabulary)}
        targets = np.zeros((len(label_sets), len(vocabulary)), dtype=np.float32)
        for row, labels in enumerate(label_sets):
            for label in labels:
                if label in index:
                    targets[row, index[label]] = 1.0
        return targets

    def save(self, path):
        np.savez_compressed(
            path,
            characters=np.array(self.characters),
            nested_vocabulary=np.array(self.nested_vocabulary),
            positioned_vocabulary=np.array(self.positioned_vocabulary),
            nested_targets=self.nested_targets,
            positioned_targets=self.positioned_targets,
            stroke_counts=np.array(self.stroke_counts),
        )


REGIONS = ["left", "right", "top", "bottom", "kamae", "kamaec", "tare", "tarec", "nyo", "nyoc"]
POSITION_TO_REGION = {
    **{region: region for region in REGIONS},
    "⿵A": "kamae", "⿶1": "kamae",                     # outer frames open at the bottom / top
    "⿵B": "kamaec", "⿶2": "kamaec", "middle": "kamaec",  # their contents; 9 occurrences in ETL9B
}


class RegionComponentTargets:
    """Label rule B for a region-based position head.

    nested_vocabulary: components (any depth) in >= min_document_frequency characters.
    positioned: every top-level component that is in the nested vocabulary, times every region in
    REGIONS. A pair is positive when KanjiVG places the component at a position mapped to that
    region, however rare the pair is. Top-level components without a position ("none") get no
    positioned label; their presence is covered by the nested targets.
    positioned targets are stored flattened, component-major: column = component * len(REGIONS) + region.
    """

    def __init__(self, characters, min_document_frequency=2, kanjivg_dir=KANJIVG_DIR):
        self.characters = list(characters)
        self.nested_sets, self.main_pairs, self.stroke_counts = [], [], []
        for character in self.characters:
            group = root_group(character, kanjivg_dir)
            self.nested_sets.append(nested_components(group))
            self.main_pairs.append(main_components(group))
            self.stroke_counts.append(stroke_count(group))
        self.nested_vocabulary = ComponentTargets._vocabulary(self.nested_sets, min_document_frequency)
        self.nested_targets = ComponentTargets._multi_hot(self.nested_sets, self.nested_vocabulary)
        nested = set(self.nested_vocabulary)
        top_level_frequency = Counter(element for pairs in self.main_pairs for element in {e for e, _ in pairs})
        self.positioned_components = sorted((element for element in top_level_frequency if element in nested),
                                            key=lambda element: (-top_level_frequency[element], element))
        self.regions = list(REGIONS)
        self.positioned_vocabulary = [f"{component}@{region}" for component in self.positioned_components
                                      for region in self.regions]
        component_index = {component: index for index, component in enumerate(self.positioned_components)}
        region_index = {region: index for index, region in enumerate(self.regions)}
        self.positioned_targets = np.zeros((len(self.characters), len(self.positioned_vocabulary)), dtype=np.float32)
        for row, pairs in enumerate(self.main_pairs):
            for element, position in pairs:
                if element in component_index and position in POSITION_TO_REGION:
                    column = component_index[element] * len(self.regions) + region_index[POSITION_TO_REGION[position]]
                    self.positioned_targets[row, column] = 1.0

    def save(self, path):
        np.savez_compressed(
            path,
            characters=np.array(self.characters),
            nested_vocabulary=np.array(self.nested_vocabulary),
            positioned_vocabulary=np.array(self.positioned_vocabulary),
            positioned_components=np.array(self.positioned_components),
            positioned_regions=np.array(self.regions),
            nested_targets=self.nested_targets,
            positioned_targets=self.positioned_targets,
            stroke_counts=np.array(self.stroke_counts),
        )
