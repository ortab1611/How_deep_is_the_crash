"""Read a photo and prepare it for DINOv2."""

import numpy as np
from PIL import Image, ImageOps

SIZE = 448
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def open_photo(file):
    """An RGB picture. Phone photos can be stored sideways, so they are turned first."""
    return ImageOps.exif_transpose(Image.open(file)).convert("RGB")


def to_square(picture, size=SIZE):
    """Make the longer side `size` and add black to get a square. Nothing is cropped."""
    scale = size / max(picture.size)
    width, height = (max(1, round(side * scale)) for side in picture.size)
    picture = picture.resize((width, height), Image.BICUBIC)
    square = Image.new("RGB", (size, size))
    square.paste(picture, ((size - width) // 2, (size - height) // 2))
    return square


def to_input(picture):
    """A float array of shape (3, 448, 448), normalised like the pictures DINOv2 was trained on."""
    values = np.asarray(to_square(picture), dtype=np.float32) / 255
    return ((values - MEAN) / STD).transpose(2, 0, 1)
