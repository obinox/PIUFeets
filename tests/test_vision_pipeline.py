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


def test_receptor_flash_calibration_aligns_interlane_offsets_and_ignores_beat_pulse() -> None:
    import numpy as np
    from piufeets.models import ChartNote
    from piufeets.vision.note_extractor import _calibrate_with_receptor_flash

    fps = 60.0
    n_frames = 1200
    rec = np.zeros((n_frames, 5), dtype=np.float32)

    # Strong common-mode beat-sync pulse every 0.5s across all 5 lanes (amplitude 0.55)
    for f in range(n_frames):
        t = f / fps
        phase = t % 0.5
        if phase < 0.09:
            rec[f, :] = 0.55 * (1.0 - phase / 0.09)

    def _add_flash(lane: int, t_true: float) -> None:
        f0 = int(round(t_true * fps))
        for df in range(9):
            idx = f0 + df
            if 0 <= idx < n_frames:
                amp = 0.85 * (1.0 - df / 9.0)
                rec[idx, lane] = min(1.0, max(rec[idx, lane], 0.0) + amp)

    # Systematic scroll offsets: blue +20ms late, red -15ms early, yellow 0ms
    offsets = {0: 0.020, 4: 0.020, 1: -0.015, 3: -0.015, 2: 0.0}
    notes: list[ChartNote] = []
    truth: dict[str, float] = {}
    nid = 0

    def _push(lane: int, t_true: float) -> None:
        nonlocal nid
        _add_flash(lane, t_true)
        cid = f"n_{nid:04d}"
        nid += 1
        truth[cid] = t_true
        notes.append(
            ChartNote(
                id=cid,
                lane=lane,
                time_sec=round(t_true + offsets[lane], 4),
                end_sec=None,
                kind="tap",
                confidence=0.95,
                source="auto",
            )
        )

    # Isolated notes for each color group (well spaced to pass same-lane & adjacent-lane isolation)
    for i in range(5):
        base = 1.15 + i * 2.5
        _push(0, base)
        _push(4, base + 0.45)
        _push(1, base + 0.90)
        _push(3, base + 1.35)
        _push(2, base + 1.80)

    # Add a simultaneous red+blue chord (35ms apart before calibration)
    chord_t = 15.15
    _push(1, chord_t)
    _push(4, chord_t)
    chord_ids = [n.id for n in notes[-2:]]

    cal = _calibrate_with_receptor_flash(notes, rec, fps)
    by_id = {n.id: n for n in cal}
    for cid, t_true in truth.items():
        assert abs(by_id[cid].time_sec - t_true) < 0.008, (
            f"{cid}: got {by_id[cid].time_sec}, expected {t_true}"
        )

    chord_spread = abs(by_id[chord_ids[0]].time_sec - by_id[chord_ids[1]].time_sec)
    assert chord_spread < 0.008, f"chord spread stayed {chord_spread*1000:.1f}ms"

    # Graceful no-op fallback when no receptor flashes exist
    uncal = _calibrate_with_receptor_flash(notes, np.zeros_like(rec), fps)
    assert [(n.id, n.time_sec) for n in uncal] == [(n.id, n.time_sec) for n in notes]


def test_short_hold_not_split_into_two_taps() -> None:
    import numpy as np
    from piufeets.models import PlayfieldLayout
    from piufeets.vision.note_extractor import _extract_lane_notes

    fps = 60.0
    n_frames = 360
    strip_h = 180
    v = 5.0  # strip-rows per frame
    # lane_width=0.064, scan span=0.78 -> arrow_h_rows ~= 0.064*(16/9)*0.72/0.78*180 ~= 19
    pf = PlayfieldLayout(
        id="p1",
        label="S19",
        mode="single",
        receptor_y=0.14,
        lane_x=[0.37, 0.435, 0.50, 0.565, 0.63],
        lane_width=0.064,
        scan_y_top=0.18,
        scan_y_bottom=0.92,
        confidence=1.0,
    )
    raw = np.zeros((n_frames, strip_h), dtype=np.float32)
    v_arr = np.full(n_frames, v, dtype=np.float32)

    def _draw_band(y_center: float, half_h: float, val: float, f: int) -> None:
        r0 = max(0, int(round(y_center - half_h)))
        r1 = min(strip_h, int(round(y_center + half_h)) + 1)
        if r1 > r0:
            raw[f, r0:r1] = np.maximum(raw[f, r0:r1], val)

    # Short holds with bright head + translucent body + bright tail cap (sustained ~1.25-1.35 * arrow_h_rows)
    short_holds = [(1.50, 0.095), (2.50, 0.105)]
    taps = [3.60, 3.74]  # real 2-tap jack (dt=140ms) with empty 0.0 gap

    for f in range(n_frames):
        t = f / fps
        for t0, dur in short_holds:
            y_h = (t0 - t) * fps * v
            y_t = (t0 + dur - t) * fps * v
            if y_t >= 0 and y_h < strip_h:
                r0 = max(0, int(round(y_h)))
                r1 = min(strip_h, int(round(y_t)) + 1)
                if r1 > r0:
                    raw[f, r0:r1] = np.maximum(raw[f, r0:r1], 0.42)
                _draw_band(y_h, 4.0, 0.95, f)
                _draw_band(y_t, 3.5, 0.88, f)
        for tt in taps:
            y_h = (tt - t) * fps * v
            if -6 <= y_h < strip_h + 6:
                _draw_band(y_h, 4.0, 0.95, f)

    notes = _extract_lane_notes(raw, v_arr, fps, pf, lane=1)
    assert len(notes) == 4, f"notes={notes}"
    assert [n.kind for n in notes] == ["hold", "hold", "tap", "tap"], f"notes={notes}"
    assert abs(notes[0].time_sec - 1.50) < 0.05
    assert abs(notes[1].time_sec - 2.50) < 0.05
    assert abs(notes[2].time_sec - 3.60) < 0.05
    assert abs(notes[3].time_sec - 3.74) < 0.05
