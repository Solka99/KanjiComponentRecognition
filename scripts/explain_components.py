"""E05: where in the image do the component outputs look?

For each model, test images are sampled and every true component@position label with a half
position (left / right / top / bottom) that the model detects (probability >= 0.5) is explained:
  - Grad-CAM on the 8x8 feature stage: which areas push the label's score up;
  - occlusion: how much the label's probability drops when a 16x16 patch is blanked;
  - pointing test: does the heatmap peak fall in the half KanjiVG names, and what share of the
    heat lies there (chance: 50%);
  - deletion test: probability drop when the named half is erased vs when the opposite half is.
A gallery shows, per image, the occlusion and Grad-CAM heatmaps of every detected positioned
component in its own colour next to the KanjiVG drawing coloured by component.

Example:
  python scripts/explain_components.py --results-dir results/E05_component_maps \\
      --model e01_all results/E01_baseline_vs_components/multitask_all/model.pt data/component_targets_df5.npz trained \\
      --model e04_heldout results/E04_ruleB_region_heads/heldout_multitask/model.pt \\
          data/component_targets_ruleB_regions.npz heldout
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "src")
from kanji_components.etl9b import Etl9bCache
from kanji_components.kanjivg import KVG, SVG_GROUP_TAG, SVG_PATH_TAG, root_group
from kanji_components.model import KanjiNet
from kanji_components.provenance import write_provenance

parser = argparse.ArgumentParser()
parser.add_argument("--model", nargs=4, action="append", required=True,
                    metavar=("NAME", "CHECKPOINT", "TARGETS", "IMAGES"),
                    help="IMAGES: 'trained' samples test images of non-held-out characters, 'heldout' of held-out ones")
parser.add_argument("--results-dir", required=True)
parser.add_argument("--heldout", default="data/heldout_characters.txt")
parser.add_argument("--images", type=int, default=3000, help="test images sampled per image set")
parser.add_argument("--gallery", type=int, default=40, help="images drawn per model")
parser.add_argument("--patch", type=int, default=16)
parser.add_argument("--stride", type=int, default=8)
parser.add_argument("--font", default=None, help="font file with CJK glyphs for figure titles")
parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
parser.add_argument("--seed", type=int, default=0)
arguments = parser.parse_args()

device = torch.device("cuda" if arguments.device == "cuda" or (arguments.device == "auto" and torch.cuda.is_available())
                      else "cpu")
output_dir = Path(arguments.results_dir)
(output_dir / "gallery").mkdir(parents=True, exist_ok=True)
HALVES = ("left", "right", "top", "bottom")
OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
GRADCAM_LAYER = 7          # model.features[7]: last conv block of the 8x8 stage
PROBABILITY_THRESHOLD = 0.5
CHUNK = 2048


def half_mask(position, size=64):
    mask = np.zeros((size, size), dtype=bool)
    middle = size // 2
    if position == "left":
        mask[:, :middle] = True
    elif position == "right":
        mask[:, middle:] = True
    elif position == "top":
        mask[:middle, :] = True
    else:
        mask[middle:, :] = True
    return mask


HALF_MASKS = {position: half_mask(position) for position in HALVES}


def load_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
    model = KanjiNet(checkpoint["head_sizes"], width=checkpoint["width"], region_heads=checkpoint.get("region_heads"))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["characters"]


@torch.no_grad()
def label_probabilities(model, images, label_indices):
    """Probability of positioned label label_indices[i] on images[i]; images uint8 (N, 64, 64) numpy."""
    result = []
    for start in range(0, len(images), CHUNK):
        batch = torch.from_numpy(images[start:start + CHUNK]).float().unsqueeze(1).to(device)
        logits = model(batch)["positioned"]
        rows = torch.arange(len(batch), device=device)
        indices = torch.from_numpy(label_indices[start:start + CHUNK]).to(device)
        result.append(torch.sigmoid(logits[rows, indices]).cpu().numpy())
    return np.concatenate(result) if result else np.zeros(0, dtype=np.float32)


@torch.no_grad()
def all_positioned_probabilities(model, images):
    result = []
    for start in range(0, len(images), CHUNK):
        batch = torch.from_numpy(images[start:start + CHUNK]).float().unsqueeze(1).to(device)
        result.append(torch.sigmoid(model(batch)["positioned"]).cpu().numpy())
    return np.concatenate(result)


def gradcam(model, images, label_indices):
    """Grad-CAM maps (N, 64, 64), ReLU-ed, upsampled from the 8x8 stage by repetition."""
    captured = {}
    hook = model.features[GRADCAM_LAYER].register_forward_hook(lambda module, inputs, output: captured.update(a=output))
    maps = []
    try:
        for start in range(0, len(images), 256):
            batch = torch.from_numpy(images[start:start + 256]).float().unsqueeze(1).to(device)
            logits = model(batch)["positioned"]
            rows = torch.arange(len(batch), device=device)
            selected = logits[rows, torch.from_numpy(label_indices[start:start + 256]).to(device)]
            activation = captured["a"]
            gradient, = torch.autograd.grad(selected.sum(), activation)
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * activation).sum(dim=1))
            maps.append(cam.detach().repeat_interleave(8, 1).repeat_interleave(8, 2).cpu().numpy())
    finally:
        hook.remove()
    return np.concatenate(maps)


def occlusion(model, images, label_indices):
    """Drop of the label probability when a patch is blanked, averaged per pixel, (N, 64, 64)."""
    starts = range(0, 64 - arguments.patch + 1, arguments.stride)
    patches = [(row, column) for row in starts for column in starts]
    base = label_probabilities(model, images, label_indices)
    maps = np.zeros((len(images), 64, 64), dtype=np.float32)
    coverage = np.zeros((64, 64), dtype=np.float32)
    for row, column in patches:
        occluded = images.copy()
        occluded[:, row:row + arguments.patch, column:column + arguments.patch] = 0
        drop = base - label_probabilities(model, occluded, label_indices)
        maps[:, row:row + arguments.patch, column:column + arguments.patch] += drop[:, None, None]
        coverage[row:row + arguments.patch, column:column + arguments.patch] += 1
    return maps / coverage


def pointing(maps, positions):
    """Peak inside the named half, and share of positive heat inside it."""
    hits, shares = [], []
    for heat, position in zip(maps, positions):
        mask = HALF_MASKS[position]
        peak = np.unravel_index(np.argmax(heat), heat.shape)
        hits.append(bool(mask[peak]))
        positive = np.clip(heat, 0, None)
        total = positive.sum()
        shares.append(float(positive[mask].sum() / total) if total > 0 else np.nan)
    return np.array(hits), np.array(shares)


def erase(images, positions):
    erased = images.copy()
    for image, position in zip(erased, positions):
        image[HALF_MASKS[position]] = 0
    return erased


# ---------- KanjiVG drawing ----------
PATH_TOKEN = re.compile(r"[MmCcSsLlZz]|-?(?:\d+\.?\d*|\.\d+)(?:[eE]-?\d+)?")


def path_points(d, samples=12):
    tokens = PATH_TOKEN.findall(d)
    points, position, command, last_control, index = [], np.zeros(2), "M", None, 0
    curve = np.linspace(0, 1, samples)[:, None]

    def numbers(count):
        nonlocal index
        values = np.array([float(token) for token in tokens[index:index + count]])
        index += count
        return values

    while index < len(tokens):
        if tokens[index].isalpha():
            command = tokens[index]
            index += 1
            if command in "Zz":
                continue
        relative = command.islower()
        offset = position if relative else np.zeros(2)
        if command in "Mm":
            position = numbers(2) + offset
            points.append(position.copy())
            command = "l" if relative else "L"
        elif command in "Ll":
            position = numbers(2) + offset
            points.append(position.copy())
        elif command in "CcSs":
            if command in "Cc":
                values = numbers(6)
                first, second, end = values[:2] + offset, values[2:4] + offset, values[4:] + offset
            else:
                values = numbers(4)
                first = 2 * position - last_control if last_control is not None else position.copy()
                second, end = values[:2] + offset, values[2:] + offset
            bezier = ((1 - curve) ** 3 * position + 3 * (1 - curve) ** 2 * curve * first
                      + 3 * (1 - curve) * curve ** 2 * second + curve ** 3 * end)
            points.extend(bezier[1:])
            last_control, position = second, end
            continue
        last_control = None
    return np.array(points)


def main_component_strokes(character):
    """[(element or None, [stroke point arrays])] for the top-level components, unlabelled groups transparent."""
    group = root_group(character)
    result = []

    def strokes(node):
        return [path_points(path.get("d")) for path in node.iter(SVG_PATH_TAG)]

    pending = list(group)
    while pending:
        node = pending.pop(0)
        if node.tag == SVG_PATH_TAG:
            result.append((None, [path_points(node.get("d"))]))
        elif node.tag == SVG_GROUP_TAG:
            if node.get(KVG + "element") is not None:
                result.append((node.get(KVG + "element"), strokes(node)))
            else:
                pending = list(node) + pending
    return result


# ---------- gallery ----------
COLORS = ["#2a78d6", "#e07b39", "#2f9e6e", "#8a5cc8"]
GRAY = "#9a9893"


MAX_LABELS = 4


def heat_panel(axis, image, heat, color):
    from matplotlib.colors import to_rgb
    axis.imshow(image, cmap="gray_r", vmin=0, vmax=3)
    positive = np.clip(heat, 0, None)
    if positive.max() > 0:
        layer = np.zeros((64, 64, 4))
        layer[..., :3] = to_rgb(color)
        layer[..., 3] = 0.8 * positive / positive.max()
        axis.imshow(layer)
    axis.set_xticks([])
    axis.set_yticks([])


def blank(axis):
    axis.axis("off")


def draw_kanjivg(axis, character, component_colors):
    for element, strokes in main_component_strokes(character):
        color = component_colors.get(element, GRAY)
        for stroke in strokes:
            if len(stroke):
                axis.plot(stroke[:, 0], stroke[:, 1], color=color, linewidth=3, solid_capstyle="round")
    axis.set_xlim(0, 109)
    axis.set_ylim(109, 0)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])


def draw_gallery(name, model, images, labels, characters, vocabulary, targets, page_size=4):
    """Per image two rows: occlusion (top) and Grad-CAM (bottom), one panel per detected
    component@position label in its own colour; first column: input image and KanjiVG drawing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    probabilities = all_positioned_probabilities(model, images)
    columns = 1 + MAX_LABELS
    for page_start in range(0, len(images), page_size):
        rows = list(range(page_start, min(page_start + page_size, len(images))))
        figure, axes = plt.subplots(2 * len(rows), columns, figsize=(2.3 * columns, 2.5 * 2 * len(rows)),
                                    squeeze=False)
        for slot, row in enumerate(rows):
            top, bottom = axes[2 * slot], axes[2 * slot + 1]
            character = characters[labels[row]]
            detected = [index for index in np.argsort(-probabilities[row])
                        if probabilities[row, index] >= PROBABILITY_THRESHOLD][:MAX_LABELS]
            colors = COLORS[:len(detected)]
            component_colors = {}
            for index, color in zip(detected, colors):
                if targets[labels[row], index]:
                    component_colors.setdefault(vocabulary[index].rsplit("@", 1)[0], color)
            top[0].imshow(images[row], cmap="gray_r", vmin=0, vmax=1)
            top[0].set_xticks([])
            top[0].set_yticks([])
            top[0].set_title(f"{character}  input", loc="left", fontsize=11)
            draw_kanjivg(bottom[0], character, component_colors)
            bottom[0].set_title("KanjiVG", loc="left", fontsize=11)
            if detected:
                repeated = np.repeat(images[row:row + 1], len(detected), axis=0)
                label_indices = np.array(detected, dtype=np.int64)
                occlusion_maps = occlusion(model, repeated, label_indices)
                gradcam_maps = gradcam(model, repeated, label_indices)
            for column in range(1, columns):
                if column > len(detected):
                    blank(top[column])
                    blank(bottom[column])
                    continue
                index, color = detected[column - 1], colors[column - 1]
                heat_panel(top[column], images[row], occlusion_maps[column - 1], color)
                heat_panel(bottom[column], images[row], gradcam_maps[column - 1], color)
                verdict = "in KanjiVG" if targets[labels[row], index] else "false alarm"
                top[column].set_title(f"{vocabulary[index]} {probabilities[row, index]:.2f}\n{verdict}",
                                      loc="left", fontsize=10, color=color)
                bottom[column].set_title("Grad-CAM", loc="left", fontsize=9, color="#52514e")
            if not detected:
                top[1].set_title("no component@position detected", loc="left", fontsize=10, color="#52514e")
        figure.suptitle(f"{name}: where each detected component@position is found "
                        "(top: occlusion, bottom: Grad-CAM)", fontsize=12)
        figure.tight_layout(rect=(0, 0, 1, 0.97))
        figure.savefig(output_dir / "gallery" / f"{name}_{page_start // page_size + 1:02d}.png", dpi=90)
        plt.close(figure)


# ---------- main ----------
if arguments.font:
    from matplotlib import font_manager, rcParams
    font_manager.fontManager.addfont(arguments.font)
    rcParams["font.family"] = [font_manager.FontProperties(fname=arguments.font).get_name(), "DejaVu Sans"]

cache = Etl9bCache()
heldout_characters = set(Path(arguments.heldout).read_text().strip())
is_heldout = np.array([character in heldout_characters for character in cache.characters])
test_indices = cache.indices("test")
generator = np.random.default_rng(arguments.seed)
samples = {}
for image_set, wanted in [("trained", False), ("heldout", True)]:
    pool = test_indices[is_heldout[cache.labels[test_indices]] == wanted]
    samples[image_set] = np.sort(generator.choice(pool, min(arguments.images, len(pool)), replace=False))
print({image_set: len(indices) for image_set, indices in samples.items()})

pair_tables, summary = [], {}
for name, checkpoint_path, targets_path, image_set in arguments.model:
    model, characters = load_model(checkpoint_path)
    assert characters == cache.characters
    archive = np.load(targets_path, allow_pickle=False)
    vocabulary = list(archive["positioned_vocabulary"])
    positions = np.array([label.rsplit("@", 1)[1] for label in vocabulary])
    targets = archive["positioned_targets"] > 0.5
    indices = samples[image_set]
    images = cache.images[indices]
    labels = cache.labels[indices].astype(np.int64)
    probabilities = all_positioned_probabilities(model, images)

    true_half = targets[labels] & np.isin(positions, HALVES)[None, :]
    image_rows, label_columns = np.nonzero(true_half)
    detected = probabilities[image_rows, label_columns] >= PROBABILITY_THRESHOLD
    print(f"{name}: {len(image_rows)} true half-position labels on {len(indices)} images, "
          f"{detected.mean():.1%} detected")
    image_rows, label_columns = image_rows[detected], label_columns[detected]
    pair_images = images[image_rows]
    pair_positions = positions[label_columns]
    label_columns = label_columns.astype(np.int64)

    gradcam_maps = gradcam(model, pair_images, label_columns)
    gradcam_hit, gradcam_share = pointing(gradcam_maps, pair_positions)
    del gradcam_maps
    occlusion_maps = occlusion(model, pair_images, label_columns)
    occlusion_hit, occlusion_share = pointing(occlusion_maps, pair_positions)
    del occlusion_maps
    base = label_probabilities(model, pair_images, label_columns)
    drop_named = base - label_probabilities(model, erase(pair_images, pair_positions), label_columns)
    opposite = np.array([OPPOSITE[position] for position in pair_positions])
    drop_opposite = base - label_probabilities(model, erase(pair_images, opposite), label_columns)

    table = pd.DataFrame({
        "model": name, "image_set": image_set, "test_index": indices[image_rows],
        "character": [cache.characters[label] for label in labels[image_rows]],
        "label": [vocabulary[column] for column in label_columns], "position": pair_positions,
        "probability": base, "gradcam_peak_in_half": gradcam_hit, "gradcam_share_in_half": gradcam_share,
        "occlusion_peak_in_half": occlusion_hit, "occlusion_share_in_half": occlusion_share,
        "drop_erasing_named_half": drop_named, "drop_erasing_opposite_half": drop_opposite,
    })
    pair_tables.append(table)
    by_position = table.groupby("position").agg(
        pairs=("label", "size"),
        gradcam_peak_in_half=("gradcam_peak_in_half", "mean"),
        occlusion_peak_in_half=("occlusion_peak_in_half", "mean"),
        occlusion_share_in_half=("occlusion_share_in_half", "mean"),
        named_half_drop_larger=("drop_erasing_named_half",
                                lambda drop: float((drop > table.loc[drop.index, "drop_erasing_opposite_half"]).mean())),
    )
    summary[name] = {
        "image_set": image_set, "images": int(len(indices)),
        "true_half_labels": int(len(detected)), "detected_share": float(detected.mean()),
        "pairs_explained": int(len(table)),
        "gradcam_peak_in_half": float(table["gradcam_peak_in_half"].mean()),
        "gradcam_share_in_half": float(table["gradcam_share_in_half"].mean()),
        "occlusion_peak_in_half": float(table["occlusion_peak_in_half"].mean()),
        "occlusion_share_in_half": float(table["occlusion_share_in_half"].mean()),
        "mean_drop_erasing_named_half": float(table["drop_erasing_named_half"].mean()),
        "mean_drop_erasing_opposite_half": float(table["drop_erasing_opposite_half"].mean()),
        "named_half_drop_larger": float((table["drop_erasing_named_half"] > table["drop_erasing_opposite_half"]).mean()),
        "by_position": by_position.round(4).to_dict(orient="index"),
    }
    print(json.dumps({key: value for key, value in summary[name].items() if key != "by_position"}))

    gallery_rows = np.arange(min(arguments.gallery, len(indices)))
    draw_gallery(name, model, images[gallery_rows], labels[gallery_rows], cache.characters, vocabulary, targets)

pd.concat(pair_tables).to_csv(output_dir / "pairs.csv", index=False)
(output_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
write_provenance(output_dir, [path for _, checkpoint, targets, _ in arguments.model for path in (checkpoint, targets)])
print("saved", output_dir)
