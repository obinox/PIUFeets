import math

import pytest

from piufeets.footing.geometry import (
    FACINGS,
    PANEL_COORDS,
    classify_bracket_toe_heel,
    is_valid_bracket,
    project_to_torso,
    shortest_angle_diff,
    valid_brackets_for_mode,
)


def test_single_and_double_valid_brackets() -> None:
    single_pairs = set(valid_brackets_for_mode("single"))
    assert single_pairs == {(0, 2), (1, 2), (2, 3), (2, 4)}

    double_pairs = set(valid_brackets_for_mode("double"))
    # P1 corner-center + P2 corner-center + center bridge (P1↗-P2↖ and P1↘-P2↙)
    assert (3, 6) in double_pairs
    assert (4, 5) in double_pairs
    assert len(double_pairs) == 10
    assert not is_valid_bracket(0, 1)  # vertical gap too wide
    assert not is_valid_bracket(0, 4)  # same-pad horizontal gap too wide
    assert not is_valid_bracket(3, 5)  # diagonal across pads too wide


def test_torso_projection_across_facings() -> None:
    # L at ↙(0,0), R at ↘(2,0)
    lat0, fb0 = project_to_torso(PANEL_COORDS[0], PANEL_COORDS[4], 0)
    assert math.isclose(lat0, 2.0, abs_tol=1e-6)
    assert math.isclose(fb0, 0.0, abs_tol=1e-6)

    # Facing 180° (back to screen): L at ↘(2,0), R at ↙(0,0) is natural uncrossed!
    lat180, fb180 = project_to_torso(PANEL_COORDS[4], PANEL_COORDS[0], 180)
    assert math.isclose(lat180, 2.0, abs_tol=1e-6)
    assert math.isclose(fb180, 0.0, abs_tol=1e-6)

    # Facing +90° (right): L at ↗(2,2), R at ↘(2,0) is natural uncrossed!
    lat90, fb90 = project_to_torso(PANEL_COORDS[3], PANEL_COORDS[4], 90)
    assert math.isclose(lat90, 2.0, abs_tol=1e-6)
    assert math.isclose(fb90, 0.0, abs_tol=1e-6)

    # Front/back check: facing 0°, L at ↙(0,0), R at ↗(2,2) => R is ahead (+2)
    lat_diag, fb_diag = project_to_torso(PANEL_COORDS[0], PANEL_COORDS[3], 0)
    assert lat_diag > 0
    assert math.isclose(fb_diag, 2.0, abs_tol=1e-6)


def test_bracket_toe_heel_classification() -> None:
    # Facing 0°: (↙, ●) => toe=●(2), heel=↙(0)
    toe, heel, align = classify_bracket_toe_heel(0, 2, facing_deg=0, foot="L")
    assert (toe, heel) == (2, 0)
    assert math.isclose(align, math.sqrt(0.5), abs_tol=1e-5)

    # Facing 0°: (↖, ●) => toe=↖(1), heel=●(2)
    toe2, heel2, _ = classify_bracket_toe_heel(1, 2, facing_deg=0, foot="L")
    assert (toe2, heel2) == (1, 2)

    # Facing 180° (back-facing): (↙, ●) flips so toe=↙(0), heel=●(2)!
    toe_back, heel_back, _ = classify_bracket_toe_heel(0, 2, facing_deg=180, foot="L")
    assert (toe_back, heel_back) == (0, 2)

    # Double center bridge (P1↗=3, P2↖=6) while facing +90° (right): P2↖ is ahead!
    toe_br, heel_br, align_br = classify_bracket_toe_heel(3, 6, facing_deg=90, foot="R")
    assert (toe_br, heel_br) == (6, 3)
    assert math.isclose(align_br, 1.0, abs_tol=1e-5)


def test_shortest_angle_diff_wraps_for_spins() -> None:
    assert shortest_angle_diff(135, -135) == 90.0
    assert shortest_angle_diff(-135, 135) == -90.0
    assert shortest_angle_diff(90, 180) == 90.0
    assert shortest_angle_diff(180, -90) == 90.0
    assert shortest_angle_diff(-90, 0) == 90.0
    assert shortest_angle_diff(165, -165) == 30.0
    assert shortest_angle_diff(-15, 15) == 30.0


def test_facings_15_degree_grid() -> None:
    assert len(FACINGS) == 24
    assert len(set(FACINGS)) == 24
    for f in FACINGS:
        assert -180 < f <= 180
        assert f % 15 == 0
    for expected in (0, 15, -15, 90, -90, 180):
        assert expected in FACINGS
