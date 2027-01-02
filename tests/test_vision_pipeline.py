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


def _generate_synthetic_coop_video(
    out_path: Path,
    player_notes: dict[str, list[SynthNote]],
    duration_sec: float = 5.0,
    fps: float = 60.0,
    width: int = 640,
    height: int = 360,
    vy_norm: float = 1.05,
) -> Path:
    import cv2
    import numpy as np

    # BGR colors matching PIU CO-OP: red=1P, blue=2P, yellow=3P
    ch_bgr = {
        "red": (65, 50, 240),
        "blue": (245, 190, 30),
        "yellow": (35, 210, 250),
    }
    rec_y = int(round(height * 0.14))
    lw = int(round(width * 0.062))
    arrow_r = max(5, int(round(lw * 0.36)))
    lane_x = [int(round(width * 0.5 + (k - 4.5) * lw)) for k in range(10)]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    n_frames = int(round(duration_sec * fps))
    try:
        for f in range(n_frames):
            t = f / fps
            frame = np.full((height, width, 3), 18, dtype=np.uint8)
            for cx in lane_x:
                cv2.rectangle(frame, (cx - arrow_r, rec_y - arrow_r), (cx + arrow_r, rec_y + arrow_r), (180, 180, 190), 2)
            for cname, notes in player_notes.items():
                bgr = ch_bgr[cname]
                for n in notes:
                    cx = lane_x[n.lane]
                    y_h = int(round(rec_y + (n.time_sec - t) * vy_norm * height))
                    if n.end_sec is not None:
                        y_t = int(round(rec_y + (n.end_sec - t) * vy_norm * height))
                        y0 = max(rec_y, y_h)
                        y1 = min(height - 1, y_t)
                        if y1 > y0:
                            hw = max(3, arrow_r // 2)
                            cv2.rectangle(frame, (cx - hw, y0), (cx + hw, y1), bgr, -1)
                    if rec_y - 4 <= y_h <= height + arrow_r:
                        cv2.rectangle(frame, (cx - arrow_r, y_h - arrow_r), (cx + arrow_r, y_h + arrow_r), bgr, -1)
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def test_vision_coop_2p_and_3p_detection_and_separation(tmp_path: Path) -> None:
    # CO-OP x2: only red (1P) and blue (2P) on deliberately non-canonical lanes
    p1_2 = [SynthNote(0, 1.50), SynthNote(2, 1.85), SynthNote(4, 2.20), SynthNote(6, 2.55), SynthNote(8, 2.90)]
    p2_2 = [SynthNote(1, 1.65), SynthNote(3, 2.00), SynthNote(5, 2.35), SynthNote(7, 2.70), SynthNote(9, 3.05)]
    mp4_2 = _generate_synthetic_coop_video(tmp_path / "coop2.mp4", {"red": p1_2, "blue": p2_2}, duration_sec=4.2)

    layout2, charts2 = analyze_video(mp4_2, "syn_coop2", difficulty_hints=[])
    assert layout2.layout_type == "coop_2"
    assert [(pf.id, pf.color_channel, pf.mode) for pf in layout2.playfields] == [
        ("p1", "red", "double"),
        ("p2", "blue", "double"),
    ]
    m1, fp1, fn1, _ = _match_notes(p1_2, charts2["p1"].notes, tol_sec=0.045)
    m2, fp2, fn2, _ = _match_notes(p2_2, charts2["p2"].notes, tol_sec=0.045)
    assert (m1, fp1, fn1) == (len(p1_2), 0, 0), f"p1={charts2['p1'].notes}"
    assert (m2, fp2, fn2) == (len(p2_2), 0, 0), f"p2={charts2['p2'].notes}"

    # CO-OP x3: red (1P), blue (2P), yellow (3P) including non-canonical yellow on outer lanes and a hold
    p1_3 = [SynthNote(1, 1.45), SynthNote(4, 1.80), SynthNote(5, 2.15), SynthNote(8, 2.50)]
    p2_3 = [SynthNote(2, 1.60), SynthNote(6, 1.95), SynthNote(7, 2.30), SynthNote(9, 2.65)]
    p3_3 = [SynthNote(0, 1.70), SynthNote(3, 2.05), SynthNote(8, 2.40, end_sec=3.05)]
    mp4_3 = _generate_synthetic_coop_video(
        tmp_path / "coop3.mp4", {"red": p1_3, "blue": p2_3, "yellow": p3_3}, duration_sec=4.2
    )

    layout3, charts3 = analyze_video(mp4_3, "syn_coop3", difficulty_hints=[])
    assert layout3.layout_type == "coop_3"
    assert [(pf.id, pf.color_channel, pf.mode) for pf in layout3.playfields] == [
        ("p1", "red", "double"),
        ("p2", "blue", "double"),
        ("p3", "yellow", "double"),
    ]
    for pid, exp in (("p1", p1_3), ("p2", p2_3), ("p3", p3_3)):
        m, fp, fn, _ = _match_notes(exp, charts3[pid].notes, tol_sec=0.045)
        assert (m, fp, fn) == (len(exp), 0, 0), f"{pid}={charts3[pid].notes}"
    holds3 = [n for n in charts3["p3"].notes if n.kind == "hold"]
    assert len(holds3) == 1 and holds3[0].lane == 8


def test_ghost_notes_from_receptor_halo_and_judgment_flash_are_rejected() -> None:
    import numpy as np
    from piufeets.models import PlayfieldLayout
    from piufeets.vision.note_extractor import _extract_lane_notes

    fps = 60.0
    n_frames = 360
    strip_h = 180
    v = 3.0  # strip-rows per frame (~1.0 norm_y/s)
    pf = PlayfieldLayout(
        id="p2",
        label="2P",
        mode="double",
        receptor_y=0.16,
        lane_x=[0.24 + k * 0.057 for k in range(10)],
        lane_width=0.057,
        scan_y_top=0.19,
        scan_y_bottom=0.92,
        confidence=1.0,
        color_channel="blue",
    )
    span_y = pf.scan_y_bottom - pf.receptor_y
    raw = np.zeros((n_frames, strip_h), dtype=np.float32)
    v_arr = np.full(n_frames, v, dtype=np.float32)

    # 4 real scrolling notes
    real_times = [1.20, 1.90, 3.60, 4.40]
    for f in range(n_frames):
        t = f / fps
        for tt in real_times:
            y_h = (tt - t) * fps * v
            r0 = max(0, int(round(y_h - 4)))
            r1 = min(strip_h, int(round(y_h + 5)))
            if r1 > r0:
                raw[f, r0:r1] = np.maximum(raw[f, r0:r1], 0.95)

    # Inject mild colored BGA background in mid-screen + localized receptor halo (y in [0.18, 0.29])
    # and mid-screen PERFECT flash (y in [0.36, 0.50]) targeting ghost hit time t ~ 2.80s
    r_halo_lo = int(round((0.18 - pf.receptor_y) / span_y * strip_h))
    r_halo_hi = int(round((0.29 - pf.receptor_y) / span_y * strip_h))
    r_mid_lo = int(round((0.36 - pf.receptor_y) / span_y * strip_h))
    r_mid_hi = int(round((0.50 - pf.receptor_y) / span_y * strip_h))
    r_low_lo = int(round((0.58 - pf.receptor_y) / span_y * strip_h))
    for f in range(n_frames):
        t = f / fps
        if 2.45 <= t <= 2.75:
            raw[f, r_halo_lo:r_halo_hi] = np.maximum(raw[f, r_halo_lo:r_halo_hi], 0.85)
        if 2.25 <= t <= 2.55:
            raw[f, r_mid_lo:r_mid_hi] = np.maximum(raw[f, r_mid_lo:r_mid_hi], 0.80)
        # Mild diffuse BGA tint below y=0.58 (0.14 < 0.18) should not legitimize the ghost flash
        if 1.95 <= t <= 2.35:
            raw[f, r_low_lo:strip_h] = np.maximum(raw[f, r_low_lo:strip_h], 0.14)

    notes = _extract_lane_notes(raw, v_arr, fps, pf, lane=4)
    assert len(notes) == len(real_times), f"unexpected notes={notes}"
    for n, tt in zip(notes, real_times):
        assert abs(n.time_sec - tt) < 0.06, f"note={n}, expected={tt}"
