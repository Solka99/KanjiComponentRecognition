import numpy as np
import torch
from torch import nn

FEATURE_MAP_SIZE = 4


def _grid(rows, columns):
    mask = np.zeros((FEATURE_MAP_SIZE, FEATURE_MAP_SIZE), dtype=np.float32)
    mask[np.ix_(rows, columns)] = 1
    return mask


# Cells of the final 4x4 feature map that each KanjiVG position region pools over.
REGION_MASKS = {
    "left": _grid(range(4), [0, 1]),
    "right": _grid(range(4), [2, 3]),
    "top": _grid([0, 1], range(4)),
    "bottom": _grid([2, 3], range(4)),
    "kamae": 1 - _grid([1, 2], [1, 2]),                          # enclosing frame: outer ring
    "kamaec": _grid([1, 2], [1, 2]),                             # inside the frame
    "tare": np.maximum(_grid([0], range(4)), _grid(range(4), [0])),   # top + left edge (广, 厂)
    "tarec": _grid([1, 2, 3], [1, 2, 3]),
    "nyo": np.maximum(_grid(range(4), [0]), _grid([3], range(4))),    # left + bottom edge (辶, 走)
    "nyoc": _grid([0, 1, 2], [1, 2, 3]),
}


def conv_block(in_channels, out_channels, kernel_size=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class RegionHead(nn.Module):
    """One component classifier shared by all position regions.

    logits[component, region] = W_component . mean of the feature map over the region's cells
    + bias_component + bias_region. "What" lives in W, "where" in the pooling, so a component
    learned at one position can be scored at any other. Output is flattened component-major.
    """

    def __init__(self, in_channels, components, regions, dropout):
        super().__init__()
        masks = torch.from_numpy(np.stack([REGION_MASKS[region] for region in regions]))
        self.register_buffer("masks", masks / masks.sum(dim=(1, 2), keepdim=True))
        self.classifier = nn.Linear(in_channels, components)
        self.region_bias = nn.Parameter(torch.zeros(len(regions)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, feature_map):
        pooled = torch.einsum("bchw,rhw->brc", feature_map, self.masks)
        logits = self.classifier(self.dropout(pooled)) + self.region_bias[None, :, None]
        return logits.transpose(1, 2).reshape(len(feature_map), -1)


class KanjiNet(nn.Module):
    """A 5x5 stride-2 stem takes 64 px to 32 px at once, then stages at 32, 16, 8 and 4 px,
    global average pool, dropout, and one linear head per task.

    head_sizes: {"character": 3036, "nested": 382, "positioned": 251}; only "character" is required.
    region_heads: optional {"positioned": {"components": C, "regions": [...]}}; that head then uses
    RegionHead on the 4x4 feature map instead of a linear layer on the pooled embedding (E04).
    """

    def __init__(self, head_sizes, width=16, dropout=0.2, region_heads=None):
        super().__init__()
        channels = [width, width * 2, width * 4, width * 8]
        self.features = nn.Sequential(
            conv_block(1, channels[0], kernel_size=5, stride=2),
            conv_block(channels[0], channels[0]),
            nn.MaxPool2d(2),
            conv_block(channels[0], channels[1]),
            conv_block(channels[1], channels[1]),
            nn.MaxPool2d(2),
            conv_block(channels[1], channels[2]),
            conv_block(channels[2], channels[2]),
            nn.MaxPool2d(2),
            conv_block(channels[2], channels[3]),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
        )
        self.embedding_size = channels[3]
        region_heads = region_heads or {}
        self.heads = nn.ModuleDict({name: nn.Linear(channels[3], size) for name, size in head_sizes.items()
                                    if name not in region_heads})
        self.region_heads = nn.ModuleDict({
            name: RegionHead(channels[3], spec["components"], spec["regions"], dropout)
            for name, spec in region_heads.items()})
        for name, spec in region_heads.items():
            assert head_sizes[name] == spec["components"] * len(spec["regions"]), name

    def forward(self, images):
        feature_map = self.features[:-3](images)
        embedding = self.features[-3:](feature_map)
        outputs = {name: head(embedding) for name, head in self.heads.items()}
        outputs.update({name: head(feature_map) for name, head in self.region_heads.items()})
        return outputs


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())
