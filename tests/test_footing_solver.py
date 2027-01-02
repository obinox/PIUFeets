from piufeets.footing.solver import resolve_coop_spacing, solve_footing
from piufeets.models import ChartData, ChartNote, StyleConfig


def _make_chart(
    lanes_and_times: list[tuple[int, float] | tuple[int, float, float]],
    mode: str = "single",
) -> ChartData:
    notes: list[ChartNote] = []
    for i, item in enumerate(lanes_and_times):
        if len(item) == 2:
            lane, t = item
            notes.append(ChartNote(id=f"n_{i:04d}", lane=lane, time_sec=t, kind="tap"))
        else:
            lane, t, end_t = item
            notes.append(
                ChartNote(id=f"n_{i:04d}", lane=lane, time_sec=t, end_sec=end_t, kind="hold")
            )
    return ChartData(
        video_id="test",
        playfield_id="p1" if mode == "single" else "double",
        label="S18" if mode == "single" else "D20",
        mode=mode,  # type: ignore[arg-type]
        notes=notes,
    )


def test_basic_single_alternation() -> None:
    # ↙ ● ↘ ● ↖ ● ↗ ● at 8th-note pace
    seq = [(0, 1.0), (2, 1.2), (4, 1.4), (2, 1.6), (1, 1.8), (2, 2.0), (3, 2.2), (2, 2.4)]
    chart = _make_chart(seq, "single")
    plan = solve_footing(chart, StyleConfig(preset="standard"))

    assert len(plan.steps) == 8
    assert plan.summary.double_step_count == 0
    feet = [next(iter(s.assignments.values())).foot for s in plan.steps]
    # Strictly alternating L, R, L, R...
    for a, b in zip(feet, feet[1:]):
        assert a != b


def test_single_90_degree_twist() -> None:
    # Classic PIU twist: ↙(0) → ●(2) → ↗(3) → ↘(4) → ●(2) → ↖(1)
    seq = [(0, 1.0), (2, 1.18), (3, 1.36), (4, 1.54), (2, 1.72), (1, 1.90)]
    chart = _make_chart(seq, "single")
    plan = solve_footing(chart, StyleConfig(preset="standard"))

    assert plan.summary.double_step_count == 0
    assert plan.summary.twist_count >= 1
    assert any(abs(s.facing_deg) >= 90 for s in plan.steps)


def test_continuous_360_degree_spin() -> None:
    # Neutral setup (↘ R, ↙ L) followed by fast 360° spin around outer corners: ↖ → ↗ → ↘ → ↙
    seq = [(4, 0.85), (0, 1.0), (1, 1.15), (3, 1.30), (4, 1.45), (0, 1.60)]
    chart = _make_chart(seq, "single")
    plan_std = solve_footing(chart, StyleConfig(preset="standard"))

    assert plan_std.summary.double_step_count == 0
    assert plan_std.summary.spin_count >= 1
    assert any("SPIN_360" in s.tags for s in plan_std.steps)
    assert any("BACK_180" in s.tags for s in plan_std.steps)
    assert abs(plan_std.steps[-1].cumulative_yaw_deg) >= 315.0

    # In low_twist mode, the solver should refuse the 360° spin / back-facing stance
    plan_low = solve_footing(chart, StyleConfig(preset="low_twist"))
    assert plan_low.summary.spin_count == 0
    assert plan_low.summary.back_180_count == 0


def test_three_note_and_four_note_brackets_with_toe_heel() -> None:
    # 3-note chord: ↙(0) + ●(2) + ↗(3) -> one foot brackets (↙, ●) or (●, ↗)
    chart3 = _make_chart([(0, 1.0), (2, 1.0), (3, 1.0)], "single")
    plan3 = solve_footing(chart3, StyleConfig(preset="standard"))
    assert len(plan3.steps) == 1
    step = plan3.steps[0]
    assert "BRACKET" in step.tags
    assert len(step.left_panels) + len(step.right_panels) == 3
    if len(step.left_panels) == 2:
        assert step.left_toe_lane is not None and step.left_heel_lane is not None
        assert {step.left_toe_lane, step.left_heel_lane} == set(step.left_panels)
    else:
        assert step.right_toe_lane is not None and step.right_heel_lane is not None
        assert {step.right_toe_lane, step.right_heel_lane} == set(step.right_panels)

    # 4-note chord: ↙(0) + ●(2) + ↗(3) + ↘(4)? Wait: (0,2) and (3,4) isn't valid because (3,4) dist=2.
    # Valid Double 4-note quad: P1↙(0)+P1●(2) + P1↗(3)+P2↖(6)
    chart4 = _make_chart([(0, 1.0), (2, 1.0), (3, 1.0), (6, 1.0)], "double")
    plan4 = solve_footing(chart4, StyleConfig(preset="standard"))
    s4 = plan4.steps[0]
    assert "BRACKET" in s4.tags
    assert len(s4.left_panels) == 2 and len(s4.right_panels) == 2
    assert set(s4.left_panels) | set(s4.right_panels) == {0, 2, 3, 6}


def test_hold_pinning_forces_other_foot_to_step() -> None:
    # Hold ↙(0) from t=1.0 to t=2.5 while tapping ●(2), ↗(3), ↘(4)
    seq = [
        (0, 1.0, 2.5),
        (2, 1.3),
        (3, 1.6),
        (4, 1.9),
    ]
    chart = _make_chart(seq, "single")
    plan = solve_footing(chart, StyleConfig(preset="standard"))

    hold_foot = plan.steps[0].assignments["n_0000"].foot
    for step in plan.steps[1:]:
        # Hold remains pinned on the same foot
        assert step.assignments["n_0000"].foot == hold_foot
        assert step.assignments["n_0000"].is_hold_continuation is True
        # Taps on 3 and 4 must be hit by the opposite foot (not hold_foot)
        for nid, asn in step.assignments.items():
            if nid != "n_0000" and asn.lane in (3, 4):
                assert asn.foot != hold_foot


def test_double_10_panel_traversal_and_center_bridge_bracket() -> None:
    # Walk from P1 left across center to P2 right, ending with Double center 3-note bracket (P1●, P1↗, P2↖)
    seq = [
        (0, 1.0),
        (2, 1.2),
        (4, 1.4),
        (5, 1.6),
        (7, 1.8),
        (8, 2.0),
        # Center 3-note bracket: P1●(2) + P1↗(3) + P2↖(6)
        (2, 2.4),
        (3, 2.4),
        (6, 2.4),
    ]
    chart = _make_chart(seq, "double")
    plan = solve_footing(chart, StyleConfig(preset="standard"))

    assert plan.summary.unresolved_count == 0
    assert plan.summary.double_step_count == 0
    last = plan.steps[-1]
    assert "BRACKET" in last.tags
    assert set(last.left_panels) | set(last.right_panels) == {2, 3, 6}


def test_bracket_preset_vs_standard_on_fast_jumps() -> None:
    # Fast repeated adjacent 2-panel jumps: (↙, ●) then (↗, ●) -> bracket preset should bracket cleanly
    seq = [
        (0, 1.0), (2, 1.0),
        (3, 1.18), (4, 1.18),
        (0, 1.36), (2, 1.36),
    ]
    # Wait: (3,4) isn't bracketable, use (0,2) then (2,3) then (0,2)
    seq2 = [
        (0, 1.0), (2, 1.0),
        (3, 1.16), (2, 1.16),
        (0, 1.32), (2, 1.32),
    ]
    chart = _make_chart(seq2, "single")
    plan_bracket = solve_footing(chart, StyleConfig(preset="bracket"))
    plan_std = solve_footing(chart, StyleConfig(preset="standard"))

    assert plan_bracket.summary.bracket_count >= plan_std.summary.bracket_count


def test_manual_override_pins_foot() -> None:
    seq = [(0, 1.0), (2, 1.2), (4, 1.4)]
    chart = _make_chart(seq, "single")
    plan_default = solve_footing(chart)
    assert plan_default.steps[0].assignments["n_0000"].foot == "L"

    # Force n_0000 to Right foot
    plan_overridden = solve_footing(chart, overrides={"n_0000": "R"})
    assert plan_overridden.steps[0].assignments["n_0000"].foot == "R"


def test_impossible_5_note_chord_marks_unresolved_without_crashing() -> None:
    seq = [
        (0, 1.0),
        (0, 1.5), (1, 1.5), (2, 1.5), (3, 1.5), (4, 1.5),  # 5 notes at once!
        (4, 2.0),
    ]
    chart = _make_chart(seq, "single")
    plan = solve_footing(chart)

    assert len(plan.steps) == 3
    assert plan.summary.unresolved_count == 1
    assert "UNRESOLVED" in plan.steps[1].tags
    assert len(plan.steps[0].assignments) == 1
    assert len(plan.steps[2].assignments) == 1


def test_wide_double_splits_and_five_panel_hold_drop() -> None:
    # Wide Double jump P1 UL(1) + P2 UR(8) (span=5.0) and wide 4-panel bracket (1,2)+(7,8) (span=4.0)
    wide_chart = _make_chart(
        [(1, 1.0), (8, 1.0), (1, 1.5), (2, 1.5), (7, 1.5), (8, 1.5)],
        "double",
    )
    wide_plan = solve_footing(wide_chart, StyleConfig(preset="standard"))
    assert wide_plan.summary.unresolved_count == 0
    assert set(wide_plan.steps[0].left_panels) | set(wide_plan.steps[0].right_panels) == {1, 8}
    assert set(wide_plan.steps[1].left_panels) | set(wide_plan.steps[1].right_panels) == {1, 2, 7, 8}

    # 5-panel active hold+tap chord (holds 4,5,7 + taps 1,2): drops 1 hold instead of UNRESOLVED
    hd_chart = _make_chart(
        [(5, 1.0, 3.0), (7, 1.2, 3.0), (4, 1.4, 3.0), (1, 2.0), (2, 2.0)],
        "double",
    )
    hd_plan = solve_footing(hd_chart, StyleConfig(preset="standard"))
    assert hd_plan.summary.unresolved_count == 0
    step_5 = hd_plan.steps[-1]
    assert "HOLD_SWITCH" in step_5.tags
    assert {1, 2}.issubset(set(step_5.left_panels) | set(step_5.right_panels))


def test_fast_zure_chord_bottom_arrow_lag_merges_and_slides() -> None:
    # Re:End S21 zure: 7 -> 5 -> (1,9) with 30ms T->B lag, then 9 -> 5 -> (7,3) with 29ms T->B lag
    zure_chart = _make_chart(
        [
            (1, 1.000), (2, 1.086), (3, 1.151), (0, 1.181),
            (3, 1.569), (2, 1.654), (1, 1.715), (4, 1.744),
        ],
        "single",
    )
    zure_plan = solve_footing(zure_chart, StyleConfig(preset="standard"))
    assert len(zure_plan.steps) == 6
    assert zure_plan.summary.twist_count == 0
    assert zure_plan.summary.double_step_count == 0
    assert all(s.facing_deg == 0 for s in zure_plan.steps)
    assert zure_plan.steps[2].left_panels == [0]
    assert zure_plan.steps[2].right_panels == [3]
    assert zure_plan.steps[5].left_panels == [1]
    assert zure_plan.steps[5].right_panels == [4]

    # Genuine staggered B->T->T hold roll (Uh-Heung S22 style) must NOT merge
    roll_chart = _make_chart(
        [(0, 1.000, 1.4), (4, 1.000, 1.4), (1, 1.028, 1.4), (3, 1.058, 1.4)],
        "single",
    )
    roll_plan = solve_footing(roll_chart, StyleConfig(preset="standard"))
    assert len(roll_plan.steps) == 3


def test_fast_single_to_chord_brackets_with_free_foot() -> None:
    # Re:End S21 02:14.5: 3 -> 7 -> 9 -> 1(L) -> 7+5 chord (dt=50ms) -> right foot brackets 7+5
    fast_chart = _make_chart(
        [(4, 1.000), (1, 1.050), (3, 1.130), (0, 1.225), (1, 1.275), (2, 1.275)],
        "single",
    )
    fast_plan = solve_footing(fast_chart, StyleConfig(preset="standard"))
    assert fast_plan.summary.double_step_count == 0
    last = fast_plan.steps[-1]
    assert last.left_panels == [0]
    assert last.right_panels == [1, 2]
    assert "BRACKET" in last.tags

    # Relaxed 8th-note jump (dt=200ms) keeps a normal 2-foot jump without forced bracket
    relaxed_chart = _make_chart([(0, 1.000), (1, 1.200), (2, 1.200)], "single")
    relaxed_plan = solve_footing(relaxed_chart, StyleConfig(preset="standard"))
    rl = relaxed_plan.steps[-1]
    assert rl.left_panels == [1]
    assert rl.right_panels == [2]
    assert "BRACKET" not in rl.tags

    # Re:End S21 39.4..40.3s bracket trill: BOTH -> single fast relocation keeps clean L / R separation
    trill_chart = _make_chart(
        [
            (1, 1.000),
            (2, 1.146), (3, 1.146),
            (0, 1.232),
            (2, 1.354), (3, 1.354),
            (1, 1.418),
            (2, 1.564), (3, 1.564),
            (0, 1.650),
            (2, 1.772), (3, 1.772),
            (1, 1.839),
        ],
        "single",
    )
    trill_plan = solve_footing(trill_chart, StyleConfig(preset="standard"))
    assert trill_plan.summary.double_step_count == 0
    for idx in (1, 3, 5, 7):
        st = trill_plan.steps[idx]
        assert st.right_panels == [2, 3], f"step {idx}: {st}"
        assert "BRACKET" in st.tags


def test_hold_tail_chord_keeps_holding_foot_planted_and_brackets_with_free_foot() -> None:
    # Re:End D25 8.9..9.4s: p1↗(3) -> p2↙(5) hold ending right when p1●(2)+p1↘(4) chord hits
    chart = _make_chart(
        [(3, 1.000), (5, 1.142, 1.425), (2, 1.425), (4, 1.425)],
        "double",
    )
    plan = solve_footing(chart, StyleConfig(preset="standard"))
    last = plan.steps[-1]
    assert last.right_panels == [5], f"last={last}"
    assert last.left_panels == [2, 4], f"last={last}"
    assert "BRACKET" in last.tags


def test_15_degree_torso_facing_grid_uses_intermediate_angles() -> None:
    chart = _make_chart(
        [(4, 0.85), (0, 1.0), (1, 1.15), (3, 1.30), (4, 1.45), (0, 1.60)],
        "single",
    )
    plan = solve_footing(chart, StyleConfig(preset="standard"))
    assert plan.summary.unresolved_count == 0
    assert all(abs(s.facing_deg) % 15 == 0 for s in plan.steps)
    assert any(abs(s.facing_deg) % 45 != 0 for s in plan.steps), (
        f"facings={[s.facing_deg for s in plan.steps]}"
    )


def test_coop_idle_foot_evasion_and_breathing_room_spacing() -> None:
    import math

    # 1. Idle-foot evasion: p1 taps panel 0 (↙), p2 taps panel 9 (↘) and then 7 (●)
    # Without CO-OP awareness, p2's idle left foot could linger near/on p1's side.
    c1 = _make_chart([(0, 1.0), (1, 1.3), (0, 1.6)], "double")
    c1 = c1.model_copy(update={"playfield_id": "p1"})
    c2 = _make_chart([(9, 1.0), (7, 1.3), (9, 1.6)], "double")
    c2 = c2.model_copy(update={"playfield_id": "p2"})
    p1 = solve_footing(c1, StyleConfig(preset="standard"), other_charts=[c2])
    p2 = solve_footing(c2, StyleConfig(preset="standard"), other_charts=[c1])
    for s in p2.steps:
        assert 0 not in s.left_panels and 0 not in s.right_panels, f"p2 idle foot blocked p1 lane 0: {s}"
        assert 1 not in s.left_panels and 1 not in s.right_panels, f"p2 idle foot blocked p1 lane 1: {s}"
    assert p1.summary.unresolved_count == 0 and p2.summary.unresolved_count == 0

    # 2. Breathing-room spacing: p1 plays (2,4) right up against p2 playing (5,7)
    s1 = _make_chart([(2, 1.0), (4, 1.0), (2, 1.3), (4, 1.3)], "double")
    s1 = s1.model_copy(update={"playfield_id": "p1"})
    s2 = _make_chart([(5, 1.0), (7, 1.0), (5, 1.3), (7, 1.3)], "double")
    s2 = s2.model_copy(update={"playfield_id": "p2"})

    indep_1 = solve_footing(s1, StyleConfig(preset="standard", heel_toe=True))
    indep_2 = solve_footing(s2, StyleConfig(preset="standard", heel_toe=True))
    coop_plans = {
        "p1": solve_footing(s1, StyleConfig(preset="standard", heel_toe=True), other_charts=[s2]),
        "p2": solve_footing(s2, StyleConfig(preset="standard", heel_toe=True), other_charts=[s1]),
    }
    resolve_coop_spacing(coop_plans, heel_toe=True)

    def _min_cross_foot_and_com(a, b):
        st_a, st_b = a.steps[0], b.steps[0]
        fa = [st_a.left_pos, st_a.right_pos]
        fb = [st_b.left_pos, st_b.right_pos]
        min_f = min(math.hypot(pa[0] - pb[0], pa[1] - pb[1]) for pa in fa for pb in fb)
        ca = ((fa[0][0] + fa[1][0]) * 0.5, (fa[0][1] + fa[1][1]) * 0.5)
        cb = ((fb[0][0] + fb[1][0]) * 0.5, (fb[0][1] + fb[1][1]) * 0.5)
        return min_f, math.hypot(ca[0] - cb[0], ca[1] - cb[1])

    ind_f, ind_c = _min_cross_foot_and_com(indep_1, indep_2)
    sp_f, sp_c = _min_cross_foot_and_com(coop_plans["p1"], coop_plans["p2"])
    assert sp_f > ind_f, f"expected foot separation to increase: {sp_f:.3f} vs {ind_f:.3f}"
    assert sp_c > ind_c, f"expected CoM separation to increase: {sp_c:.3f} vs {ind_c:.3f}"
    assert coop_plans["p1"].steps[0].right_pos[0] < indep_1.steps[0].right_pos[0]
    assert coop_plans["p2"].steps[0].left_pos[0] > indep_2.steps[0].left_pos[0]
