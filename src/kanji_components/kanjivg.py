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


def nested_occurrences(group):
    """(element, kvg:original or None) for every labelled group below the root, split parts once."""
    occurrences = []
    for descendant in group.iter(SVG_GROUP_TAG):
        if descendant is group or descendant.get(KVG + "element") is None:
            continue
        if descendant.get(KVG + "part") not in (None, "1"):
            continue
        occurrences.append((descendant.get(KVG + "element"), descendant.get(KVG + "original")))
    return occurrences


def shape_label_sets(occurrences_per_character, min_document_frequency):
    """Shape-only nested labels (E06): a component is labelled with the shape that is drawn (氵),
    not also with its kvg:original (水). A variant shape in fewer than min_document_frequency
    characters could not get a label of its own, so it keeps the original's label instead.
    Returns the label sets and the sorted (shape, original) links that were dropped from the labels."""
    shape_frequency = Counter(shape for occurrences in occurrences_per_character
                              for shape in {shape for shape, _ in occurrences})
    label_sets, links = [], set()
    for occurrences in occurrences_per_character:
        labels = set()
        for shape, original in occurrences:
            rare = shape_frequency[shape] < min_document_frequency
            labels.add(original if original and rare else shape)
            if original and not rare and original != shape:
                links.add((shape, original))
        label_sets.append(labels)
    return label_sets, sorted(links)


VARIANT_LABEL_RULES = ["both", "shape"]


def nested_label_sets(groups, variant_labels, min_document_frequency):
    if variant_labels == "both":
        return [nested_components(group) for group in groups], []
    return shape_label_sets([nested_occurrences(group) for group in groups], min_document_frequency)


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
            **self._variant_link_arrays(),
        )

    def _variant_link_arrays(self):
        """Lookup table shape -> original (氵 -> 水), stored only by the shape-only rule."""
        if self.variant_labels == "both":
            return {}
        return {"variant_shapes": np.array([shape for shape, _ in self.variant_links]),
                "variant_originals": np.array([original for _, original in self.variant_links])}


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
    variant_labels: "both" labels a variant shape and its kvg:original (氵 and 水, E04); "shape"
    labels only the drawn shape and stores the shape -> original links as a lookup table (E06).
    self_label: a character that is itself in the nested vocabulary is also labelled with itself
    (水 -> 水), so it no longer contradicts the kanji that contain it (E07). The vocabulary is
    fixed before the self-labels are added, so it is the same as without them.
    nested_position_threshold: None keeps positions for top-level parts only (E04-E07); a number
    adds positions computed from stroke coordinates for nested parts (E09).
    """

    def __init__(self, characters, min_document_frequency=2, kanjivg_dir=KANJIVG_DIR, variant_labels="both",
                 self_label=False, nested_position_threshold=None, nested_position_max_halves=2):
        self.characters = list(characters)
        self.variant_labels = variant_labels
        self.self_label = self_label
        groups = [root_group(character, kanjivg_dir) for character in self.characters]
        self.nested_sets, self.variant_links = nested_label_sets(groups, variant_labels, min_document_frequency)
        self.main_pairs = [main_components(group) for group in groups]
        self.stroke_counts = [stroke_count(group) for group in groups]
        self.nested_vocabulary = ComponentTargets._vocabulary(self.nested_sets, min_document_frequency)
        nested = set(self.nested_vocabulary)
        self.self_labelled_characters = [character for character in self.characters
                                         if self_label and character in nested]
        if self_label:
            self.nested_sets = [labels | {character} if character in nested else labels
                                for character, labels in zip(self.characters, self.nested_sets)]
        self.nested_targets = ComponentTargets._multi_hot(self.nested_sets, self.nested_vocabulary)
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
        self.nested_position_threshold = nested_position_threshold
        self.nested_position_labels = 0
        if nested_position_threshold is not None:
            self._add_computed_nested_positions(component_index, region_index, nested_position_threshold,
                                                nested_position_max_halves)

    def _add_computed_nested_positions(self, component_index, region_index, threshold, max_halves):
        """E09: nested parts get the halves that hold at least `threshold` of their stroke length
        (the strongest `max_halves` of them). Top-level labels stay as KanjiVG gives them."""
        from .geometry import HALVES, character_parts
        for row, character in enumerate(self.characters):
            for part in character_parts(character):
                if part.top_level or part.element not in component_index:
                    continue
                halves = sorted((half for half in HALVES if part.half_shares[half] >= threshold),
                                key=lambda half: -part.half_shares[half])[:max_halves]
                for half in halves:
                    column = component_index[part.element] * len(self.regions) + region_index[half]
                    self.nested_position_labels += int(self.positioned_targets[row, column] == 0.0)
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
            **self._variant_link_arrays(),
        )

    def _variant_link_arrays(self):
        """Lookup table shape -> original (氵 -> 水), stored only by the shape-only rule."""
        if self.variant_labels == "both":
            return {}
        return {"variant_shapes": np.array([shape for shape, _ in self.variant_links]),
                "variant_originals": np.array([original for _, original in self.variant_links])}
