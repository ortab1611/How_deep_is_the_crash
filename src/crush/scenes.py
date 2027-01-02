"""Put a cut-out car into a new scene. The same steps make B (a real road) and C (a painted scene).

The car's own pixels always come from the original photo. Only its light changes, by one
number for each colour, and a shadow is drawn on the ground. Taken from notebook 13.
"""

import cv2
import numpy as np

WIDTH, HEIGHT = 1024, 768
HORIZON = 0.38 * HEIGHT
CAR_WIDTH = {"left side": 0.68, "right side": 0.68, "left corner": 0.58, "right corner": 0.58}      # share of the picture
ROOF_ABOVE_HORIZON = 0.10                                                                             # share of the car's height
LIGHT = {"day": (1, 1, 1), "parking": (0.88, 0.88, 0.90), "night": (0.62, 0.56, 0.50)}                # red, green, blue


def prepare_road(road, horizon):
    """The largest 4:3 crop of a road photo, with its horizon at 38% of the height."""
    h, w = road.shape[:2]
    crop_h = min(h, w * HEIGHT / WIDTH, horizon * h / 0.38, (1 - horizon) * h / 0.62)
    crop_w = round(crop_h * WIDTH / HEIGHT)
    top = int(np.clip(round(horizon * h - 0.38 * crop_h), 0, h - int(crop_h)))
    left = max(0, (w - crop_w) // 2)
    return cv2.resize(road[top:top + int(crop_h), left:left + crop_w], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def place_car(photo, outline, view, scene="day"):
    """The car alone on an empty picture. Returns its pixels, a soft outline and a hard outline."""
    ys, xs = np.where(outline)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    scale = CAR_WIDTH[view] * WIDTH / (x1 - x0)
    while True:
        w, h = round((x1 - x0) * scale), round((y1 - y0) * scale)
        left, top = round(0.5 * WIDTH - w / 2), round(HORIZON - ROOF_ABOVE_HORIZON * h)
        if top + h <= 0.95 * HEIGHT and top >= 0:
            break
        scale *= 0.97      # tall cars: a little smaller
    car, soft = np.zeros((HEIGHT, WIDTH, 3), np.uint8), np.zeros((HEIGHT, WIDTH), np.float32)
    car[top:top + h, left:left + w] = cv2.resize(photo[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_AREA)
    soft[top:top + h, left:left + w] = cv2.resize(outline[y0:y1, x0:x1].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    hard = cv2.erode((soft > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8))      # the outer pixel holds laboratory light
    car = (car * np.array(LIGHT[scene], np.float32)).clip(0, 255).astype(np.uint8)
    return car, cv2.GaussianBlur(hard.astype(np.float32), (3, 3), 0), hard.astype(bool)


def add_shadow(ground, hard, strong=0.72, soft=0.40, low_part=0.80):
    """Darken the ground under the car."""
    ys, _ = np.where(hard)
    h = ys.max() - ys.min()
    line = ys.min() + low_part * h
    low = np.argwhere(hard & (np.arange(HEIGHT)[:, None] > line))[:, ::-1].astype(np.int32)
    base = cv2.fillConvexPoly(np.zeros((HEIGHT, WIDTH), np.uint8), cv2.convexHull(low), 1)
    base[:int(line)] = 0

    def size(share):
        return int(share * h) // 2 * 2 + 1

    near = cv2.GaussianBlur(np.roll(base, int(0.012 * h), 0).astype(np.float32), (size(0.05),) * 2, 0)
    wide = cv2.GaussianBlur(cv2.dilate(base, np.ones((size(0.06), size(0.14)), np.uint8)).astype(np.float32), (size(0.30),) * 2, 0)
    return (ground * ((1 - strong * near) * (1 - soft * wide))[..., None]).astype(np.uint8)


def put_in_scene(background, car, soft, hard):
    """The finished picture: background, shadow, and the car's own pixels on top."""
    a = soft[..., None]
    return (car * a + add_shadow(background, hard) * (1 - a) + 0.5).clip(0, 255).astype(np.uint8)
