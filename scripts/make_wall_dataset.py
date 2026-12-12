"""Build the private Kaggle input for the GenAI pilot.

For each car in the config (same format as warp_to_wall.py) it writes the
BEFORE and AFTER photos, the wall-warped images for t = 0.25, 0.5, 0.75, 1.0,
a mask of the front zone that the diffusion model may redraw, and
genai_config.json (shifts in pixels, no X20 values).

Usage:
    python make_wall_dataset.py config.json photos_dir out_dir
photos_dir holds <id>_before.jpg and <id>_after.jpg. Upload out_dir as a
PRIVATE Kaggle dataset; never commit it (it has photos, and the shifts are
derived from X20 labels). Training pairs only.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from warp_to_wall import warp_to_wall, hinge_per_row

T_VALUES = (0.25, 0.5, 0.75, 1.0)

def front_zone_mask(shape, car, shift, pad=14):
    """The part of the car that was squeezed (in warped coordinates), padded."""
    h, w = shape[:2]
    hinge = hinge_per_row(car, h) - shift
    m = np.zeros((h, w), np.uint8)
    for y in range(max(0, car["band_top_y"] - pad), min(h, car["band_bottom_y"] + pad)):
        x0 = max(0, int(car["front_tip_x"]) - pad)
        x1 = min(w, int(hinge[y]) + pad)
        m[y, x0:x1] = 255
    return m

if len(sys.argv) != 4:
    sys.exit(__doc__)
cfg_path, src_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
cars = json.loads(cfg_path.read_text())
items = []
for car in cars:
    before = cv2.imread(str(src_dir / f"{car['id']}_before.jpg"))
    shutil.copy(src_dir / f"{car['id']}_before.jpg", out_dir)
    shutil.copy(src_dir / f"{car['id']}_after.jpg", out_dir)
    full = car["x20_mm"] * (car["rear_bumper_x"] - car["front_tip_x"]) / car["car_length_mm"]
    shifts = {}
    for t in T_VALUES:
        s = t * full
        stem = f"{car['id']}_t{int(t * 100):03d}"
        cv2.imwrite(str(out_dir / f"{stem}_wall.jpg"), warp_to_wall(before, car, s), [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out_dir / f"{stem}_zone.png"), front_zone_mask(before.shape, car, s))
        shifts[str(t)] = round(s, 1)
    items.append({"id": car["id"], "front_tip_x": car["front_tip_x"],
                  "band_top_y": car["band_top_y"], "band_bottom_y": car["band_bottom_y"],
                  "shifts": shifts})
(out_dir / "genai_config.json").write_text(json.dumps(items, indent=2))
print(json.dumps(items))
