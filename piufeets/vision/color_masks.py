from __future__ import annotations

import cv2
import numpy as np

# PIU 5-panel color cycle per pad:
# 0: DL (↙) blue, 1: UL (↖) red, 2: C (●) yellow, 3: UR (↗) red, 4: DR (↘) blue
LANE_COLOR_NAMES: tuple[str, ...] = ("blue", "red", "yellow", "red", "blue")


def lane_color_name(lane: int) -> str:
    return LANE_COLOR_NAMES[lane % 5]


def compute_hsv_color_maps(bgr: np.ndarray) -> dict[str, np.ndarray]:
    """
    Compute soft [0, 1] probability maps for PIU arrow colors (blue, red, yellow)
    from a BGR image using OpenCV HSV space (H in [0, 179], S, V in [0, 255]).
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    v = hsv[:, :, 2].astype(np.float32) / 255.0

    # Gate out unsaturated grays/whites and dark background pixels
    sv_gate = np.clip((s - 0.28) / 0.45, 0.0, 1.0) * np.clip((v - 0.22) / 0.45, 0.0, 1.0)

    # Blue / Cyan-Blue (↙ ↘): H centered ~106, range ~[86, 132]
    blue_dist = np.abs(h - 107.0)
    blue_hue = np.clip(1.0 - np.maximum(0.0, blue_dist - 10.0) / 16.0, 0.0, 1.0)
    blue = blue_hue * sv_gate

    # Red / Pink-Red (↖ ↗): H near 0 or 179, range [0..14] U [163..179]
    red_dist = np.minimum(h, 180.0 - h)
    red_hue = np.clip(1.0 - np.maximum(0.0, red_dist - 7.0) / 11.0, 0.0, 1.0)
    red = red_hue * sv_gate

    # Yellow / Gold (●): H centered ~26, range ~[16, 40]
    yellow_dist = np.abs(h - 26.0)
    yellow_hue = np.clip(1.0 - np.maximum(0.0, yellow_dist - 6.0) / 11.0, 0.0, 1.0)
    yellow = yellow_hue * sv_gate

    return {"blue": blue, "red": red, "yellow": yellow}


def score_lane_color(bgr_strip: np.ndarray, lane: int) -> np.ndarray:
    """Return 2D float32 [0, 1] color score for a single PIU lane's canonical color."""
    maps = compute_hsv_color_maps(bgr_strip)
    return maps[lane_color_name(lane)]
