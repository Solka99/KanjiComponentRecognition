"""Positions of kanji components computed from the KanjiVG stroke coordinates.

KanjiVG's kvg:position is missing for many parts and, inside a sub-group, relative to that group.
Here every labelled part gets the share of its stroke length lying in each half of the whole
character's bounding box, from which absolute regions (left / right / top / bottom) follow.
"""
import re
from dataclasses import dataclass

import numpy as np

from .kanjivg import KVG, SVG_GROUP_TAG, SVG_PATH_TAG, root_group

HALVES = ["left", "right", "top", "bottom"]
PATH_TOKEN = re.compile(r"([MmCcSsLl])|(-?\d*\.?\d+(?:e-?\d+)?)")
CURVE_STEPS = 10


def path_segments(path_data):
    """Short straight segments (start points, end points) approximating one SVG stroke path."""
    tokens = PATH_TOKEN.findall(path_data)
    index, command, current, last_control, points = 0, None, np.zeros(2), None, []

    def pair():
        nonlocal index
        values = np.array([float(tokens[index][1]), float(tokens[index + 1][1])])
        index += 2
        return values

    while index < len(tokens):
        if tokens[index][0]:
            command = tokens[index][0]
            index += 1
            continue
        relative = command.islower()
        origin = current if relative else 0
        if command in "Mm":
            current = pair() + origin
            points.append([current.copy()])
            last_control = None
            command = "l" if relative else "L"
        elif command in "Ll":
            current = pair() + origin
            points[-1].append(current.copy())
            last_control = None
        else:
            if command in "Cc":
                first_control = pair() + origin
            else:
                first_control = 2 * current - last_control if last_control is not None else current
            second_control, end = pair() + origin, pair() + origin
            for t in np.linspace(1 / CURVE_STEPS, 1, CURVE_STEPS):
                points[-1].append((1 - t) ** 3 * current + 3 * (1 - t) ** 2 * t * first_control
                                  + 3 * (1 - t) * t ** 2 * second_control + t ** 3 * end)
            last_control, current = second_control, end
    starts = np.concatenate([np.array(run[:-1]) for run in points if len(run) > 1])
    ends = np.concatenate([np.array(run[1:]) for run in points if len(run) > 1])
    return starts, ends


def group_segments(group):
    parts = [path_segments(path.get("d")) for path in group.iter(SVG_PATH_TAG)]
    return np.concatenate([starts for starts, _ in parts]), np.concatenate([ends for _, ends in parts])


@dataclass
class Part:
    element: str
    top_level: bool          # as in kanjivg.main_components: unlabelled groups are transparent
    relative: bool           # reached through an unlabelled group, so kvg:position refers to that group
    kanjivg_position: str    # kvg:position or None
    half_shares: dict        # share of stroke length in each half of the whole character
    extent: tuple            # (width, height) of the part's bounding box / the character's
    segments: tuple = None   # (starts, ends) of the part's stroke segments, for drawing


def character_parts(character):
    """Every labelled part below the root, split parts (kvg:part) merged into one."""
    root = root_group(character)
    all_starts, all_ends = group_segments(root)
    low = np.minimum(all_starts, all_ends).min(0)
    high = np.maximum(all_starts, all_ends).max(0)
    centre, size = (low + high) / 2, high - low
    collected, order = {}, []

    def visit(node, depth, under_unlabelled):
        for child in node:
            if child.tag != SVG_GROUP_TAG:
                continue
            element = child.get(KVG + "element")
            if element is None:
                visit(child, depth, True)
                continue
            split = child.get(KVG + "part") is not None
            key = (element, child.get(KVG + "number")) if split else id(child)
            if key not in collected:
                collected[key] = {"element": element, "depth": depth, "relative": under_unlabelled,
                                  "position": child.get(KVG + "position"), "segments": []}
                order.append(key)
            entry = collected[key]
            entry["depth"] = min(entry["depth"], depth)
            entry["position"] = entry["position"] or child.get(KVG + "position")
            entry["segments"].append(group_segments(child))
            visit(child, depth + 1, False)

    visit(root, 1, False)
    parts = []
    for key in order:
        entry = collected[key]
        starts = np.concatenate([segment[0] for segment in entry["segments"]])
        ends = np.concatenate([segment[1] for segment in entry["segments"]])
        lengths = np.linalg.norm(ends - starts, axis=1) + 1e-9
        middles = (starts + ends) / 2
        left = float(lengths[middles[:, 0] < centre[0]].sum() / lengths.sum())
        top = float(lengths[middles[:, 1] < centre[1]].sum() / lengths.sum())
        box = np.maximum(starts, ends).max(0) - np.minimum(starts, ends).min(0)
        parts.append(Part(entry["element"], entry["depth"] == 1, entry["relative"], entry["position"],
                          {"left": left, "right": 1 - left, "top": top, "bottom": 1 - top},
                          (float(box[0] / size[0]), float(box[1] / size[1])), (starts, ends)))
    return parts


def dominant_half(part):
    return max(HALVES, key=lambda half: part.half_shares[half])


def computed_regions(part, threshold):
    """Every half holding at least `threshold` of the part's stroke length (0, 1 or 2 halves)."""
    return [half for half in HALVES if part.half_shares[half] >= threshold]
