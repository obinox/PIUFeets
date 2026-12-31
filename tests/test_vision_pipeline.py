from pathlib import Path

from piufeets.vision.pipeline import analyze_video
from tests.synthetic_video import SynthNote, generate_synthetic_piu_video


def _match_notes(
    expected: list[SynthNote],
    detected: list,
    tol_sec: float = 0.035,
) -> tuple[int, int, int, list[float]]:
    """Greedy 1-to-1 matching by lane and timestamp."""
    used: set[int] = set()
    matched = 0
    time_errors: list[float] = []
    for exp in expected:
        best_i = None
        best_err = tol_sec + 1.0
        for i, det in enumerate(detected):
            if i in used or det.lane != exp.lane:
                continue
            err = abs(det.time_sec - exp.time_sec)
            if err <= tol_sec and err < best_err:
                best_err = err
                best_i = i
        if best_i is not None:
            used.add(best_i)
            matched += 1
            time_errors.append(best_err)
    false_pos = len(detected) - matched
    false_neg = len(expected) - matched
    return matched, false_pos, false_neg, time_errors


def test_vision_single_solo_with_holds_and_chords(tmp_path: Path) -> None:
    expected = [
        SynthNote(0, 1.50),
        SynthNote(2, 1.80),
        SynthNote(4, 2.10),
        SynthNote(1, 2.40),
        SynthNote(3, 2.70),
        # 2-panel jump chord
        SynthNote(0, 3.10),
        SynthNote(4, 3.10),
        # Hold note on center (2) + tap on ↖(1) during hold
        SynthNote(2, 3.50, end_sec=4.30),
        SynthNote(1, 3.90),
        SynthNote(3, 4.60),
    ]
    mp4 = generate_synthetic_piu_video(
        tmp_path / "single.mp4",
        layout_type="single_solo",
        playfield_notes={"p1": expected},
        duration_sec=5.6,
    )

    layout, charts = analyze_video(mp4, "syn_single", difficulty_hints=["S16"])
    assert layout.layout_type == "single_solo"
    assert len(layout.playfields) == 1
    assert layout.playfields[0].label == "S16"
    assert abs(layout.playfields[0].receptor_y - 0.14) < 0.035

    chart = charts["p1"]
    matched, fp, fn, errs = _match_notes(expected, chart.notes, tol_sec=0.04)
    assert matched == len(expected), f"matched={matched}, fp={fp}, fn={fn}, det={chart.notes}"
    assert fp == 0
    assert max(errs) < 0.030

    # Verify hold note was classified as hold with accurate end_sec
    holds = [n for n in chart.notes if n.kind == "hold"]
    assert len(holds) == 1
    assert holds[0].lane == 2
    assert holds[0].end_sec is not None
    assert abs(holds[0].end_sec - 4.30) < 0.08


def test_vision_dual_single_p1_and_p2(tmp_path: Path) -> None:
    p1_notes = [
        SynthNote(0, 1.50),
        SynthNote(1, 1.85),
        SynthNote(2, 2.20),
        SynthNote(3, 2.55),
        SynthNote(4, 2.90),
        SynthNote(2, 3.40),
    ]
    p2_notes = [
        SynthNote(4, 1.60),
        SynthNote(3, 1.95),
        SynthNote(2, 2.30),
        SynthNote(1, 2.65),
        SynthNote(0, 3.00),
        SynthNote(0, 3.50),
        SynthNote(4, 3.50),
    ]
    mp4 = generate_synthetic_piu_video(
        tmp_path / "dual_single.mp4",
        layout_type="dual_single",
        playfield_notes={"p1": p1_notes, "p2": p2_notes},
        duration_sec=4.8,
    )

    layout, charts = analyze_video(mp4, "syn_dual", difficulty_hints=["S16", "S19"])
    assert layout.layout_type == "dual_single"
    assert [pf.id for pf in layout.playfields] == ["p1", "p2"]
    assert [pf.label for pf in layout.playfields] == ["S16", "S19"]

    m1, fp1, fn1, _ = _match_notes(p1_notes, charts["p1"].notes, tol_sec=0.04)
    m2, fp2, fn2, _ = _match_notes(p2_notes, charts["p2"].notes, tol_sec=0.04)
    assert m1 == len(p1_notes) and fp1 == 0 and fn1 == 0
    assert m2 == len(p2_notes) and fp2 == 0 and fn2 == 0


def test_vision_double_10_lanes(tmp_path: Path) -> None:
    double_notes = [
        SynthNote(0, 1.50),
        SynthNote(1, 1.75),
        SynthNote(2, 2.00),
        SynthNote(3, 2.25),
        SynthNote(4, 2.50),
        SynthNote(5, 2.75),
        SynthNote(6, 3.00),
        SynthNote(7, 3.25),
        SynthNote(8, 3.50),
        SynthNote(9, 3.75),
        # Center bridge jump P1↗(3) + P2↖(6)
        SynthNote(3, 4.15),
        SynthNote(6, 4.15),
    ]
    mp4 = generate_synthetic_piu_video(
        tmp_path / "double.mp4",
        layout_type="double",
        playfield_notes={"double": double_notes},
        duration_sec=5.2,
    )

    layout, charts = analyze_video(mp4, "syn_double", difficulty_hints=["D22"])
    assert layout.layout_type == "double"
    assert len(layout.playfields) == 1
    assert layout.playfields[0].mode == "double"
    assert layout.playfields[0].label == "D22"
    assert len(layout.playfields[0].lane_x) == 10

    m, fp, fn, errs = _match_notes(double_notes, charts["double"].notes, tol_sec=0.04)
    assert m == len(double_notes), f"matched={m}, fp={fp}, fn={fn}, det={charts['double'].notes}"
    assert fp == 0
    assert max(errs) < 0.030
