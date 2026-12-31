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
    sv_gate = np.clip((s - 0.25) / 0.42, 0.0, 1.0) * np.clip((v - 0.20) / 0.45, 0.0, 1.0)

    # Blue / Cyan-Teal (↙ ↘): PIU XX/Phoenix down arrows have teal-cyan tips (H~84) & blue bodies (H~112)
    blue_dist = np.abs(h - 103.0)
    blue_hue = np.clip(1.0 - np.maximum(0.0, blue_dist - 18.0) / 10.0, 0.0, 1.0)
    blue = blue_hue * sv_gate

    # Red / Magenta-Crimson (↖ ↗): PIU XX/Phoenix up arrows span crimson (H 0..8) and magenta-red (H 154..179)
    red_dist_low = h
    red_dist_high = 180.0 - h
    red_hue_low = np.clip(1.0 - np.maximum(0.0, red_dist_low - 6.0) / 5.0, 0.0, 1.0)
    red_hue_high = np.clip(1.0 - np.maximum(0.0, red_dist_high - 20.0) / 10.0, 0.0, 1.0)
    red = np.maximum(red_hue_low, red_hue_high) * sv_gate

    # Yellow / Orange-Gold (●): PIU center notes have bright orange footprints (H~13..20) & yellow glow (H~22..36)
    yellow_dist = np.abs(h - 23.0)
    yellow_hue = np.clip(1.0 - np.maximum(0.0, yellow_dist - 10.0) / 8.0, 0.0, 1.0)
    yellow = yellow_hue * sv_gate

    return {"blue": blue, "red": red, "yellow": yellow}


def score_lane_color(bgr_strip: np.ndarray, lane: int) -> np.ndarray:
    """Return 2D float32 [0, 1] color score for a single PIU lane's canonical color."""
    maps = compute_hsv_color_maps(bgr_strip)
    return maps[lane_color_name(lane)]
