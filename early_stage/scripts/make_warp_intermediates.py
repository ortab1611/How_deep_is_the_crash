"""Make intermediate crush images by compressing the front of the BEFORE photo.

Step 1 of "warp-then-refine". Geometry is set here by a known horizontal
compression, so the order of the outputs is guaranteed: t=0.25 is less crushed
than t=0.5, which is less crushed than t=0.75. The images get no mm label;
they are used only for crush ORDER (decision in the project notes).

How much to compress at t=1 (in pixels), from the training label only:
    D = X20_mm * (car length in px) / (car length in mm)
Car length in px = rear_bumper_x - front_tip_x in the BEFORE photo.

The car faces left (front at small x). For each row inside the front band,
pixels between the front tip and a hinge column are squeezed toward the hinge.
The hinge is far back (A-pillar base) above the wheel and close to the wheel
arch at wheel height, so the wheel keeps its shape. The strip that opens in
front of the car is marked in a mask. It is filled here with a quick OpenCV
inpaint for preview only; step 2 (diffusion refine) repaints it properly.

Usage:
    python make_warp_intermediates.py config.json out_dir
Config: a JSON list, one object per car (see warp_config_pilot.json). Image
paths may be relative to the config file. The config holds X20 labels, so keep
it private: never commit it to the public repository.
Inputs are training pairs only. Never run this on the locked test set.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

T_VALUES = (0.25, 0.5, 0.75)


def hinge_per_row(car: dict, height: int) -> np.ndarray:
    """Hinge column for every image row (smooth blend from upper to lower)."""
    y = np.arange(height, dtype=np.float32)
    y1, y2 = car["wheel_top_y"], car["wheel_band_y"]
    w = np.clip((y - y1) / max(y2 - y1, 1), 0.0, 1.0)
    return (1 - w) * car["hinge_upper_x"] + w * car["hinge_lower_x"]


def warp(image: np.ndarray, car: dict, shift: float):
    """Squeeze the front zone by `shift` pixels. Returns (image, gap_mask)."""
    h, w = image.shape[:2]
    xf = float(car["front_tip_x"])
    hinge = hinge_per_row(car, h)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = xs.copy()
    gap = np.zeros((h, w), np.uint8)

    band = (ys >= car["band_top_y"]) & (ys <= car["band_bottom_y"])
    hx = hinge[:, None].repeat(w, axis=1)
    new_front = xf + shift
    zone = band & (xs >= new_front) & (xs <= hx)
    # Destination column x in [new_front, hinge] reads source in [xf, hinge].
    scale = (hx - xf) / np.maximum(hx - new_front, 1.0)
    map_x[zone] = (hx - (hx - xs) * scale)[zone]
    opened = band & (xs >= xf) & (xs < new_front)
    gap[opened] = 255

    out = cv2.remap(image, map_x, ys, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return out, gap


def main(config_path: str, out_dir: str) -> None:
    cars = json.loads(Path(config_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for car in cars:
        before_path = Path(car["before_path"])
        if not before_path.is_absolute():
            before_path = Path(config_path).parent / before_path
        image = cv2.imread(str(before_path))
        if image is None:
            sys.exit(f"Cannot read {before_path}")
        length_px = car["rear_bumper_x"] - car["front_tip_x"]
        full_shift = car["x20_mm"] * length_px / car["car_length_mm"]
        for t in T_VALUES:
            shift = t * full_shift
            warped, gap = warp(image, car, shift)
            preview = cv2.inpaint(warped, gap, 5, cv2.INPAINT_TELEA)
            stem = f"{car['id']}_t{int(t * 100):03d}"
            cv2.imwrite(str(out / f"{stem}_warp.jpg"), preview, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / f"{stem}_mask.png"), gap)
            rows.append((car["id"], t, round(shift, 1), car["front_tip_x"] + round(shift, 1)))
    print("id,t,shift_px,new_front_x")
    for r in rows:
        print(",".join(map(str, r)))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
