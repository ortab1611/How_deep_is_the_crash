"""Shape of an intermediate crush level: the front stays at the wall, the car gets shorter.

This is the geometric "skeleton" of the GenAI intermediates (see
early_stage/notebooks/05_genai_intermediates_pilot.ipynb). For every image row, pixels
between the front tip and that row's hinge are squeezed toward the wall, and
everything right of the hinge slides left by `shift` pixels. No hole opens next
to the car, as in the real AFTER photos, where the front is still at the wall.
The only new pixels are a strip at the image's right edge (lab background),
filled by mirroring; crop it away before training.

Full shift at t=1 (pixels), from the training label only:
    shift = X20_mm * (rear_bumper_x - front_tip_x) / car_length_mm
The car faces left. The hinge is far back (A-pillar base) above the wheel and
just in front of the wheel at wheel height, so the wheel keeps its shape.

Usage (writes t = 0.25, 0.5, 0.75, 1.0):
    python warp_to_wall.py config.json out_dir
The config is a JSON list with, per car: id, before_path (relative to the
config), x20_mm, car_length_mm, front_tip_x, rear_bumper_x, band_top_y,
band_bottom_y, hinge_upper_x, hinge_lower_x, wheel_top_y, wheel_band_y.
It holds X20 labels, so keep it private: never commit it.
Training pairs only. Never run this on the locked test set.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np



def hinge_per_row(car, h):
    """Hinge column for every row: upper value above the wheel, lower value at wheel height."""
    y = np.arange(h, dtype=np.float32)
    w = np.clip((y - car["wheel_top_y"]) / max(car["wheel_band_y"] - car["wheel_top_y"], 1), 0, 1)
    return (1 - w) * car["hinge_upper_x"] + w * car["hinge_lower_x"]


def warp_to_wall(img, car, shift):
    """Return the BEFORE image with the front squeezed and the rest slid by `shift` px."""
    h, w = img.shape[:2]
    xf = float(car["front_tip_x"])
    hx = hinge_per_row(car, h)[:, None].repeat(w, 1)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = xs.copy()
    squeeze = (xs >= xf) & (xs < hx - shift)
    # dst [xf, hinge-shift) <- src [xf, hinge)
    map_x[squeeze] = (xf + (xs - xf) * (hx - xf) / (hx - shift - xf))[squeeze]
    slide = xs >= hx - shift
    map_x[slide] = (xs + shift)[slide]
    return cv2.remap(img, map_x, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    cfg = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2]); out.mkdir(exist_ok=True)
    for car in cfg:
        img = cv2.imread(str(Path(sys.argv[1]).parent / car["before_path"]))
        full = car["x20_mm"] * (car["rear_bumper_x"] - car["front_tip_x"]) / car["car_length_mm"]
        for t in (0.25, 0.5, 0.75, 1.0):
            cv2.imwrite(str(out / f"{car['id']}_t{int(t*100):03d}_wall.jpg"), warp_to_wall(img, car, t * full), [cv2.IMWRITE_JPEG_QUALITY, 95])
