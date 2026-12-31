"""Synthetic official-PIU-style 60fps MP4 generator for Vision pipeline regression tests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# BGR colors matching PIU Phoenix/XX canonical arrow palette:
# 0: DL blue, 1: UL red, 2: Center yellow, 3: UR red, 4: DR blue
LANE_BGR: tuple[tuple[int, int, int], ...] = (
    (240, 175, 25),   # Blue / Cyan-Blue (↙)
    (45, 55, 240),    # Red (↖)
    (35, 215, 245),   # Yellow / Gold (●)
    (45, 55, 240),    # Red (↗)
    (240, 175, 25),   # Blue / Cyan-Blue (↘)
)


@dataclass
class SynthNote:
    lane: int
    time_sec: float
    end_sec: float | None = None  # None = tap, float = hold


def _draw_arrow(img: np.ndarray, cx: int, cy: int, size: int, lane: int, is_receptor: bool = False) -> None:
    color = (165, 165, 175) if is_receptor else LANE_BGR[lane % 5]
    r = max(6, size // 2)
    thickness = 2 if is_receptor else -1
    k = lane % 5

    if k == 2:
        # Center square/diamond with circle core
        pts = np.array(
            [[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]],
            dtype=np.int32,
        )
        cv2.polylines(img, [pts], True, color, 2) if is_receptor else cv2.fillPoly(img, [pts], color)
        if not is_receptor:
            cv2.circle(img, (cx, cy), max(3, r // 2), (210, 245, 255), -1)
    else:
        # Directional arrow polygon rotated to corner
        angle_map = {0: 135, 1: -135, 3: -45, 4: 45}  # degrees in image coords (+x right, +y down)
        ang = math.radians(angle_map[k])
        ca, sa = math.cos(ang), math.sin(ang)
        base = np.array(
            [
                (r, 0),
                (-0.15 * r, -0.85 * r),
                (-0.15 * r, -0.35 * r),
                (-0.9 * r, -0.35 * r),
                (-0.9 * r, 0.35 * r),
                (-0.15 * r, 0.35 * r),
                (-0.15 * r, 0.85 * r),
            ],
            dtype=np.float32,
        )
        rot = np.stack(
            [cx + base[:, 0] * ca - base[:, 1] * sa, cy + base[:, 0] * sa + base[:, 1] * ca],
            axis=1,
        ).astype(np.int32)
        if is_receptor:
            cv2.polylines(img, [rot], True, color, 2)
        else:
            cv2.fillPoly(img, [rot], color)
            cv2.polylines(img, [rot], True, (240, 240, 240), 1)


def generate_synthetic_piu_video(
    out_path: Path,
    layout_type: str,  # "single_solo" | "dual_single" | "double"
    playfield_notes: dict[str, list[SynthNote]],
    duration_sec: float = 6.0,
    fps: float = 60.0,
    width: int = 1280,
    height: int = 720,
    scroll_px_per_sec: float = 520.0,
    with_bga: bool = True,
    with_judgment_text: bool = True,
) -> Path:
    """Render an official-PIU-like 60fps MP4 with BGA, judgment text, receptor flashes, taps & holds."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    rec_y = int(round(height * 0.14))
    lane_w = int(round(width * 0.056))  # ~72px in 1280p
    arrow_sz = int(round(lane_w * 0.78))

    if layout_type == "single_solo":
        cx = width // 2
        pf_lanes = {"p1": [cx + (k - 2) * lane_w for k in range(5)]}
    elif layout_type == "dual_single":
        c1 = int(round(width * 0.25))
        c2 = int(round(width * 0.75))
        pf_lanes = {
            "p1": [c1 + (k - 2) * lane_w for k in range(5)],
            "p2": [c2 + (k - 2) * lane_w for k in range(5)],
        }
    elif layout_type == "double":
        # Continuous 10 lanes centered across screen
        x0 = width // 2 - int(round(4.5 * lane_w))
        pf_lanes = {"double": [x0 + k * lane_w for k in range(10)]}
    else:
        raise ValueError(layout_type)

    total_frames = int(round(duration_sec * fps))
    try:
        for f in range(total_frames):
            t = f / fps
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:] = (16, 16, 22)

            # Moving colorful BGA background
            if with_bga:
                bx = int((0.5 + 0.35 * math.sin(t * 2.1)) * width)
                by = int((0.5 + 0.30 * math.cos(t * 1.6)) * height)
                cv2.circle(frame, (bx, by), 150, (85, 45, 70), -1)
                cv2.circle(frame, (width - bx, height - by), 110, (55, 85, 40), -1)
                # Subtle dimmed playfield lane backdrop (like PIU Phoenix BGA dim)
                for xs in pf_lanes.values():
                    cv2.rectangle(
                        frame,
                        (xs[0] - lane_w // 2, 0),
                        (xs[-1] + lane_w // 2, height),
                        (24, 24, 30),
                        -1,
                    )

            # Draw static receptors
            for xs in pf_lanes.values():
                for k, x in enumerate(xs):
                    _draw_arrow(frame, x, rec_y, arrow_sz, k, is_receptor=True)

            # Draw notes (holds first, then arrow heads)
            hit_combo = 0
            for pf_id, xs in pf_lanes.items():
                notes = playfield_notes.get(pf_id, [])
                for n in notes:
                    if t >= n.time_sec:
                        hit_combo += 1
                    x = xs[n.lane]
                    y_head = rec_y + (n.time_sec - t) * scroll_px_per_sec

                    # Draw hold body + tail
                    if n.end_sec is not None:
                        y_tail = rec_y + (n.end_sec - t) * scroll_px_per_sec
                        y_start = max(float(rec_y), y_head)
                        if y_tail > rec_y and y_start < height:
                            bw = max(8, arrow_sz // 3)
                            col = LANE_BGR[n.lane % 5]
                            body_col = (int(col[0] * 0.85), int(col[1] * 0.85), int(col[2] * 0.85))
                            cv2.rectangle(
                                frame,
                                (x - bw, int(round(max(0, y_start)))),
                                (x + bw, int(round(min(height - 1, y_tail)))),
                                body_col,
                                -1,
                            )

                    # Draw arrow head
                    if rec_y - 12 <= y_head <= height + arrow_sz:
                        _draw_arrow(frame, x, int(round(y_head)), arrow_sz, n.lane, is_receptor=False)

                    # Draw bright receptor hit explosion flash right at t ~= n.time_sec
                    if abs(t - n.time_sec) < 0.045:
                        cv2.circle(frame, (x, rec_y), int(arrow_sz * 0.85), (255, 255, 255), -1)

                # Draw PERFECT + combo text right across center of playfield!
                if with_judgment_text and hit_combo > 0:
                    mid_x = (xs[0] + xs[-1]) // 2
                    cv2.putText(
                        frame,
                        "PERFECT",
                        (mid_x - 85, int(height * 0.43)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.1,
                        (255, 240, 120),
                        3,
                    )
                    cv2.putText(
                        frame,
                        f"{hit_combo:03d}",
                        (mid_x - 42, int(height * 0.49)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (245, 245, 245),
                        3,
                    )

            writer.write(frame)
    finally:
        writer.release()

    return out_path
