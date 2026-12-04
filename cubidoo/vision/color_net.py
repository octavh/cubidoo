"""Small neural network that reads all 9 sticker colors of a cube face at once.

It looks at the whole face (rectified to a straight-on square), not one sticker at a
time, so it can judge each sticker relative to the other stickers and the black
plastic. That makes it robust to shadows, dim light and color casts - e.g. a white
sticker in shade vs. a yellow one. Train it with `python -m cubidoo.training.train`.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cubidoo.paths import COLOR_MODEL_PATH
from cubidoo.vision.color_detector import COLOR_NAMES
from cubidoo.vision.face_detector import FACE_CROP, rectify_face



def conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class ColorNet(nn.Module):
    def __init__(self, n_colors=len(COLOR_NAMES)):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 32), nn.MaxPool2d(2),
            conv_block(32, 64), conv_block(64, 64), nn.MaxPool2d(2),
            conv_block(64, 128), conv_block(128, 128),
        )
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.1), nn.Linear(128, n_colors))

    def forward(self, x):
        """x: (B, 3, S, S) BGR in 0..1  ->  logits (B, 9, n_colors), stickers row-major."""
        f = self.features(x)
        local = F.adaptive_avg_pool2d(f, 3).flatten(2).transpose(1, 2)  # one feature per sticker cell
        whole = f.mean(dim=(2, 3)).unsqueeze(1).expand(-1, 9, -1)       # context: the whole face
        return self.head(torch.cat([local, whole], dim=2))


def to_tensor(crops):
    """uint8 BGR images (N, S, S, 3) -> float tensor (N, 3, S, S) in 0..1."""
    return torch.as_tensor(np.ascontiguousarray(crops)).permute(0, 3, 1, 2).float() / 255


class ColorClassifier:
    def __init__(self, path=COLOR_MODEL_PATH):
        checkpoint = torch.load(path, map_location="cpu")
        self.size = checkpoint.get("size", FACE_CROP)
        self.model = ColorNet()
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, frame, points):
        """How likely each color is for the 9 stickers: (9, len(COLOR_NAMES)) array, row-major,
        colors in COLOR_NAMES order. None if the face can't be cut out of the frame."""
        crop = rectify_face(frame, points, self.size)
        if crop is None:
            return None
        return self.model(to_tensor(crop[None])).softmax(-1)[0].numpy()
