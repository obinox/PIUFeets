from __future__ import annotations

import math
from typing import Iterable

from piufeets.models import FootSide, ModeType

# Physical Pump It Up pad coordinates in grid units (+x = right, +y = forward toward screen).
# Single mode uses P1 panels 0..4; Double uses P1 (0..4) + P2 (5..9).
PANEL_COORDS: dict[int, tuple[float, float]] = {
    # P1 (Single / Double Left)
    0: (0.0, 0.0),  # P1 DL (↙)
    1: (0.0, 2.0),  # P1 UL (↖)
    2: (1.0, 1.0),  # P1 C  (●)
    3: (2.0, 2.0),  # P1 UR (↗)
    4: (2.0, 0.0),  # P1 DR (↘)
    # P2 (Double Right)
    5: (3.0, 0.0),  # P2 DL (↙)
    6: (3.0, 2.0),  # P2 UL (↖)
    7: (4.0, 1.0),  # P2 C  (●)
    8: (5.0, 2.0),  # P2 UR (↗)
    9: (5.0, 0.0),  # P2 DR (↘)
}

PANEL_LABELS: dict[int, str] = {
    0: "↙",
    1: "↖",
    2: "●",
    3: "↗",
    4: "↘",
    5: "↙",
    6: "↖",
    7: "●",
    8: "↗",
    9: "↘",
}

# 24-way discrete torso facing angles in 15° steps (clockwise from forward +y).
FACINGS: tuple[int, ...] = (
    0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165,
    180, -165, -150, -135, -120, -105, -90, -75, -60, -45, -30, -15,
)

# Max Euclidean grid distance for 1 foot to bracket 2 panels:
# - corner-to-center = sqrt(2) ~= 1.414
# - Double center bridge (P1↗-P2↖, P1↘-P2↙) = 1.0
MAX_BRACKET_DIST: float = 1.45

# Max comfortable Euclidean grid span between Left and Right foot centroids (covers full Double pad diagonal ~5.385).
MAX_FOOT_SPAN: float = 5.45


def lane_count_for_mode(mode: ModeType) -> int:
    return 5 if mode == "single" else 10


def panel_distance(p1: int, p2: int) -> float:
    x1, y1 = PANEL_COORDS[p1]
    x2, y2 = PANEL_COORDS[p2]
    return math.hypot(x2 - x1, y2 - y1)


def is_valid_bracket(p1: int, p2: int) -> bool:
    """Return True if a single foot can physically press panels p1 and p2 simultaneously."""
    if p1 == p2 or p1 not in PANEL_COORDS or p2 not in PANEL_COORDS:
        return False
    return panel_distance(p1, p2) <= MAX_BRACKET_DIST


def valid_brackets_for_mode(mode: ModeType) -> list[tuple[int, int]]:
    n = lane_count_for_mode(mode)
    pairs: list[tuple[int, int]] = []
    for a in range(n):
        for b in range(a + 1, n):
            if is_valid_bracket(a, b):
                pairs.append((a, b))
    return pairs


def foot_centroid(panels: Iterable[int]) -> tuple[float, float]:
    pts = [PANEL_COORDS[p] for p in panels]
    if not pts:
        return (0.0, 0.0)
    return (
        sum(x for x, _ in pts) / len(pts),
        sum(y for _, y in pts) / len(pts),
    )


def facing_basis(facing_deg: int) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return (forward_unit, right_unit) vectors for a clockwise-from-+y facing angle."""
    rad = math.radians(facing_deg)
    fwd = (math.sin(rad), math.cos(rad))
    right = (math.cos(rad), -math.sin(rad))
    return fwd, right


def project_to_torso(
    left_pos: tuple[float, float],
    right_pos: tuple[float, float],
    facing_deg: int,
) -> tuple[float, float]:
    """
    Project vector (R - L) into the player's torso frame.

    Returns (lateral, front_back):
      - lateral > 0: Right foot is to the player's right (uncrossed natural stance).
      - lateral < 0: Legs crossed relative to facing direction.
      - front_back > 0: Right foot is ahead of Left foot; < 0: Left foot is ahead.
    """
    fwd, right = facing_basis(facing_deg)
    vx = right_pos[0] - left_pos[0]
    vy = right_pos[1] - left_pos[1]
    lateral = vx * right[0] + vy * right[1]
    front_back = vx * fwd[0] + vy * fwd[1]
    return lateral, front_back


def shortest_angle_diff(from_deg: int | float, to_deg: int | float) -> float:
    """Signed minimal rotation in (-180, 180] from from_deg to to_deg (clockwise positive)."""
    diff = (to_deg - from_deg) % 360.0
    if diff > 180.0:
        diff -= 360.0
    return diff


def classify_bracket_toe_heel(
    p1: int,
    p2: int,
    facing_deg: int,
    foot: FootSide = "L",
) -> tuple[int, int, float]:
    """
    Determine which panel in a 2-panel bracket is pressed with TOE vs HEEL,
    and how well the foot's heel->toe axis aligns with the torso's forward direction.

    Returns (toe_lane, heel_lane, alignment_cos in [0, 1]).
    """
    fwd, right = facing_basis(facing_deg)
    x1, y1 = PANEL_COORDS[p1]
    x2, y2 = PANEL_COORDS[p2]

    proj1 = x1 * fwd[0] + y1 * fwd[1]
    proj2 = x2 * fwd[0] + y2 * fwd[1]

    if abs(proj1 - proj2) > 1e-6:
        if proj1 > proj2:
            toe, heel = p1, p2
        else:
            toe, heel = p2, p1
    else:
        # Purely lateral pair relative to facing (e.g. Double center bridge P1↗+P2↖ at 0°).
        # Slight inward toeing is natural: Left toe leans toward +right, Right toe toward -right.
        lat1 = x1 * right[0] + y1 * right[1]
        lat2 = x2 * right[0] + y2 * right[1]
        if foot == "L":
            toe, heel = (p1, p2) if lat1 > lat2 else (p2, p1)
        else:
            toe, heel = (p1, p2) if lat1 < lat2 else (p2, p1)

    tx, ty = PANEL_COORDS[toe]
    hx, hy = PANEL_COORDS[heel]
    dx, dy = tx - hx, ty - hy
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return toe, heel, 1.0
    align_cos = abs((dx * fwd[0] + dy * fwd[1]) / length)
    return toe, heel, max(0.0, min(1.0, align_cos))
