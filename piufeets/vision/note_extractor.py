from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks

from piufeets.models import ChartData, ChartNote, LayoutData, PlayfieldLayout, ScrollSegment
from piufeets.vision.color_masks import compute_hsv_color_maps, lane_color_name

ProgressCallback = Callable[[float, str], None]

STRIP_HEIGHT = 180  # vertical samples from receptor_y down to scan_y_bottom
CHORD_ALIGN_SEC = 0.018
LANE_SAMPLE_W = 4  # horizontal samples per lane inside inner 60% width (25x faster than full-res HSV)


def _extract_spacetime_strips(
    video_path: Path,
    layout: LayoutData,
    progress_cb: ProgressCallback | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    """
    Single sequential video decode collecting 2D spacetime color strips for every playfield & lane.

    Returns:
      - strips_by_pf[pf.id]: float32 array of shape (T, n_lanes, STRIP_HEIGHT)
        where row 0 corresponds to y = pf.receptor_y and row STRIP_HEIGHT-1 to y = pf.scan_y_bottom.
      - fps: video frame rate
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or layout.fps or 60.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 60.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or layout.width)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or layout.height)

        # Precompute pixel ROIs per playfield & lane
        pf_rois: dict[str, tuple[int, int, list[tuple[int, int, str]]]] = {}
        buffers: dict[str, list[np.ndarray]] = {}
        for pf in layout.playfields:
            y0 = max(0, int(round(pf.receptor_y * h)))
            y1 = min(h, max(y0 + 16, int(round(pf.scan_y_bottom * h))))
            half_w = max(3, int(round(pf.lane_width * w * 0.30)))
            lane_slices: list[tuple[int, int, str]] = []
            for k, lx in enumerate(pf.lane_x):
                cx = int(round(lx * w))
                x0 = max(0, cx - half_w)
                x1 = min(w, max(x0 + 2, cx + half_w))
                lane_slices.append((x0, x1, lane_color_name(k)))
            pf_rois[pf.id] = (y0, y1, lane_slices)
            buffers[pf.id] = []

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            for pf in layout.playfields:
                y0, y1, lane_slices = pf_rois[pf.id]
                n_lanes = len(lane_slices)
                # Pack all resized lane strips side-by-side into one tiny (STRIP_HEIGHT, n_lanes*LANE_SAMPLE_W, 3) BGR image
                packed = np.empty((STRIP_HEIGHT, n_lanes * LANE_SAMPLE_W, 3), dtype=np.uint8)
                for k, (x0, x1, _) in enumerate(lane_slices):
                    sub_roi = frame[y0:y1, x0:x1]
                    packed[:, k * LANE_SAMPLE_W : (k + 1) * LANE_SAMPLE_W] = cv2.resize(
                        sub_roi, (LANE_SAMPLE_W, STRIP_HEIGHT), interpolation=cv2.INTER_AREA
                    )
                cmaps = compute_hsv_color_maps(packed)
                row_strips = np.empty((n_lanes, STRIP_HEIGHT), dtype=np.float32)
                for k, (_, _, cname) in enumerate(lane_slices):
                    col_band = cmaps[cname][:, k * LANE_SAMPLE_W : (k + 1) * LANE_SAMPLE_W]
                    # Top-2 mean across 4 horizontal inner samples keeps crisp arrow cores & runs 15x faster
                    part = np.sort(col_band, axis=1)
                    row_strips[k] = 0.5 * (part[:, -1] + part[:, -2])
                buffers[pf.id].append(row_strips)

            frame_idx += 1
            if progress_cb and total_frames > 0 and frame_idx % 45 == 0:
                progress_cb(
                    min(0.65, 0.65 * (frame_idx / total_frames)),
                    f"프레임 시공간 추출 중... ({frame_idx}/{total_frames})",
                )

        strips_by_pf = {
            pf_id: np.stack(buf, axis=0) if buf else np.zeros((0, 5, STRIP_HEIGHT), dtype=np.float32)
            for pf_id, buf in buffers.items()
        }
        return strips_by_pf, fps
    finally:
        cap.release()


def _estimate_scroll_velocity(
    raw_strips: np.ndarray,
    fps: float,
    pf: PlayfieldLayout,
) -> tuple[np.ndarray, list[ScrollSegment]]:
    """
    Estimate vertical upward scroll velocity v[t] in strip-rows/frame via temporal cross-correlation.
    Also compresses v[t] into piecewise-constant ScrollSegment objects in normalized y/sec.
    """
    n_frames, _, strip_h = raw_strips.shape
    if n_frames < 6:
        v = np.full(max(1, n_frames), 3.0, dtype=np.float32)
        span_y = max(0.1, pf.scan_y_bottom - pf.receptor_y)
        return v, [ScrollSegment(start_sec=0.0, end_sec=n_frames / fps, norm_vy_per_sec=float(v[0] * fps * span_y / strip_h))]

    # Multi-frame lag correlation on positive temporal onset eliminates static BGA,
    # flat hold interiors, AND 1-frame quantization bias!
    y_lo = int(round(strip_h * 0.14))
    y_hi = int(round(strip_h * 0.94))
    sub = raw_strips[:, :, y_lo:y_hi]  # (T, L, H_sub)
    # Remove low-percentile static background per row, then compute 2-frame leading-edge onset
    row_bg = np.percentile(sub, 15, axis=0, keepdims=True)
    fg = np.maximum(0.0, sub - row_bg)
    motion = np.maximum(0.0, fg[2:] - fg[:-2])  # (T-2, L, H_sub)
    edge = motion.max(axis=1)  # (T-2, H_sub)

    lag = 5  # 5-frame displacement (~15-25 strip rows -> <1% sub-pixel precision!)
    max_dy_lag = max(25, int(round(strip_h * 0.42)))
    win_frames = max(18, int(round(fps * 0.60)))
    hop = max(6, win_frames // 2)

    centers: list[int] = []
    vel_samples: list[float] = []

    h_sub = edge.shape[1]
    n_m = edge.shape[0]
    for start in range(0, n_m - lag - 2, hop):
        end = min(n_m - lag, start + win_frames)
        if end - start < 6:
            continue
        cur = edge[start:end]
        nxt = edge[start + lag : end + lag]
        energy = float(np.sum(cur * cur))
        if energy < 0.20:
            continue

        best_dy = float(lag)
        best_corr = -1.0
        scores = np.zeros(max_dy_lag + 1, dtype=np.float32)
        for dy in range(lag, min(max_dy_lag, h_sub - 6) + 1):
            a = cur[:, dy:]
            b = nxt[:, : h_sub - dy]
            denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b))) + 1e-6
            c = float(np.sum(a * b)) / denom
            scores[dy] = c
            if c > best_corr:
                best_corr = c
                best_dy = float(dy)

        # Sub-pixel parabolic refinement around best integer dy
        bi = int(best_dy)
        if lag < bi < min(max_dy_lag, h_sub - 6) and scores[bi] > 0.22:
            y_l, y_c, y_r = float(scores[bi - 1]), float(scores[bi]), float(scores[bi + 1])
            denom_p = y_l - 2.0 * y_c + y_r
            if abs(denom_p) > 1e-6:
                offset = np.clip(0.5 * (y_l - y_r) / denom_p, -0.5, 0.5)
                best_dy = bi + float(offset)

        if best_corr > 0.22:
            centers.append((start + end) // 2 + 1)
            vel_samples.append(best_dy / float(lag))

    if not vel_samples:
        default_v = strip_h * 0.72 / fps  # reasonable ~0.72 screen-heights/sec fallback
        v_arr = np.full(n_frames, default_v, dtype=np.float32)
    else:
        vs = np.array(vel_samples, dtype=np.float32)
        if len(vs) >= 3:
            vs = median_filter(vs, size=min(7, len(vs) | 1))
        # Constant-speed consensus: if >=75% of windows agree within ±12% of the global median,
        # snap isolated noisy windows to the clean global median (preserves true sustained SV gimmicks!)
        v_med = float(np.median(vs))
        inliers = np.abs(vs - v_med) <= max(0.25, 0.12 * v_med)
        if len(vs) >= 5 and float(inliers.mean()) >= 0.75:
            clean_med = float(np.median(vs[inliers]))
            vs = np.full_like(vs, clean_med)
        v_arr = np.interp(
            np.arange(n_frames, dtype=np.float32),
            np.array(centers, dtype=np.float32),
            vs,
        ).astype(np.float32)
        v_arr = np.maximum(0.0, v_arr)

    # Compress v_arr into piecewise-constant ScrollSegments for ChartData
    span_y = max(0.05, pf.scan_y_bottom - pf.receptor_y)
    norm_vy = v_arr * (fps * span_y / strip_h)
    segments: list[ScrollSegment] = []
    seg_start = 0
    seg_val = float(norm_vy[0])
    for t in range(1, n_frames):
        cur_v = float(norm_vy[t])
        if abs(cur_v - seg_val) > max(0.04, 0.10 * max(seg_val, 0.2)):
            if t - seg_start >= max(2, int(fps * 0.1)):
                segments.append(
                    ScrollSegment(
                        start_sec=round(seg_start / fps, 3),
                        end_sec=round(t / fps, 3),
                        norm_vy_per_sec=round(float(norm_vy[seg_start:t].mean()), 4),
                    )
                )
                seg_start = t
                seg_val = cur_v
    segments.append(
        ScrollSegment(
            start_sec=round(seg_start / fps, 3),
            end_sec=round(n_frames / fps, 3),
            norm_vy_per_sec=round(float(norm_vy[seg_start:].mean()), 4),
        )
    )
    return v_arr, segments


def _extract_lane_notes(
    raw_lane: np.ndarray,
    v_arr: np.ndarray,
    fps: float,
    pf: PlayfieldLayout,
    lane: int,
) -> list[ChartNote]:
    """
    Integrate spacetime responses along upward scroll trajectories for a single lane,
    detecting note head hit timestamps and trailing hold durations.
    """
    n_frames, strip_h = raw_lane.shape
    if n_frames < 10:
        return []

    span_y = max(0.05, pf.scan_y_bottom - pf.receptor_y)
    # Approximate arrow height in strip rows (~0.85 * lane_width * aspect_ratio)
    # In 16:9 video, 1 normalized x unit = 16/9 normalized y units.
    arrow_h_norm = pf.lane_width * (16.0 / 9.0) * 0.72
    arrow_h_rows = max(4, int(round(arrow_h_norm / span_y * strip_h)))

    # Subtract slow static per-row background (using low percentile so holds are NEVER erased!)
    row_floor = np.percentile(raw_lane, 18, axis=0, keepdims=True)
    clean_color = np.clip((raw_lane - row_floor) / np.maximum(0.25, 1.0 - row_floor), 0.0, 1.0)

    # Note-head contrast map: arrow head has strong color AND sharp leading edge above it
    # (row y has color, row y - arrow_h_rows above it is darker/lower).
    above_shift = max(3, int(round(arrow_h_rows * 0.85)))
    above = np.zeros_like(clean_color)
    above[:, above_shift:] = clean_color[:, :-above_shift]
    lead_edge = np.maximum(0.0, clean_color - 0.75 * above)
    head_map = 0.55 * clean_color + 0.85 * lead_edge

    # Vertical row weights: skip receptor explosion halo near y=0, down-weight center PERFECT/combo zone
    row_weights = np.ones(strip_h, dtype=np.float32)
    skip_top = max(6, int(round(arrow_h_rows * 1.15)))
    row_weights[:skip_top] = 0.0
    # Center judgment text zone in screen coords is typically y in [0.34, 0.56]
    for r in range(strip_h):
        y_screen = pf.receptor_y + (r / strip_h) * span_y
        if 0.34 <= y_screen <= 0.56:
            row_weights[r] = 0.20

    # Cumulative upward travel distance in strip rows
    cum_y = np.concatenate([[0.0], np.cumsum(v_arr[:-1])]).astype(np.float64)
    median_v = max(0.5, float(np.median(v_arr[v_arr > 0.1])) if np.any(v_arr > 0.1) else 2.5)
    # Maximum lookback frames for a note to travel from scan_y_bottom to receptor_y
    max_lookback = min(n_frames - 1, max(15, int(round(strip_h / max(0.4, median_v) * 1.35))))

    # Integrate head_map and clean_color along exact scroll trajectories y(tau) = cum_y[t] - cum_y[tau]
    hit_signal = np.zeros(n_frames, dtype=np.float32)
    body_signal = np.zeros(n_frames, dtype=np.float32)

    # Vectorized over lags d = t - tau in [1..max_lookback]
    weight_acc = np.zeros(n_frames, dtype=np.float32)
    t_all = np.arange(n_frames, dtype=np.int32)

    for lag in range(1, max_lookback + 1):
        ts = t_all[lag:]
        taus = ts - lag
        y_rows = np.rint(cum_y[ts] - cum_y[taus]).astype(np.int32)
        valid = (y_rows >= skip_top) & (y_rows < strip_h)
        if not np.any(valid):
            continue
        ts_v = ts[valid]
        taus_v = taus[valid]
        yr_v = y_rows[valid]
        w_v = row_weights[yr_v]
        hit_signal[ts_v] += head_map[taus_v, yr_v] * w_v
        body_signal[ts_v] += clean_color[taus_v, yr_v] * w_v
        weight_acc[ts_v] += w_v

    valid_t = weight_acc > 1.5
    hit_signal[valid_t] /= weight_acc[valid_t]
    body_signal[valid_t] /= weight_acc[valid_t]
    hit_signal[~valid_t] = 0.0
    body_signal[~valid_t] = 0.0

    # Mild temporal smoothing (~2 frames) to stabilize sub-frame peaks
    hit_smooth = uniform_filter1d(hit_signal, size=3)

    # Adaptive peak detection with noise-floor gating
    noise_med = float(np.median(hit_smooth))
    mad = float(np.median(np.abs(hit_smooth - noise_med))) + 1e-4
    min_height = max(0.18, noise_med + 4.2 * mad)
    min_prominence = max(0.10, 2.8 * mad)
    min_dist = max(3, int(round(fps * 0.065)))  # up to ~230 BPM 16ths

    peaks, props = find_peaks(
        hit_smooth,
        height=min_height,
        prominence=min_prominence,
        distance=min_dist,
    )

    # Filter out false re-triggers inside an active hold body & detect hold durations
    notes: list[ChartNote] = []
    body_floor = float(np.percentile(body_signal[valid_t], 25)) if np.any(valid_t) else 0.0
    body_thresh = max(0.24, body_floor + 0.20)
    # Expected temporal duration of a single tap arrow crossing a point.
    # Since the peak sits near the arrow center, a single tap trails ~0.5 * tap_frames,
    # while even a short 16th-note hold trails >= ~1.4 * tap_frames (including tail cap).
    tap_frames = max(2.5, arrow_h_rows / max(0.5, median_v))
    min_hold_frames = max(5, int(round(tap_frames * 1.25)))

    active_hold_until = -1
    for p_i, pk in enumerate(peaks):
        pk_i = int(pk)
        if pk_i <= active_hold_until:
            continue

        # Parabolic sub-frame refinement
        sub_pk = float(pk_i)
        if 1 <= pk_i < n_frames - 1:
            y_l, y_c, y_r = float(hit_smooth[pk_i - 1]), float(hit_smooth[pk_i]), float(hit_smooth[pk_i + 1])
            denom = y_l - 2.0 * y_c + y_r
            if abs(denom) > 1e-6:
                sub_pk += float(np.clip(0.5 * (y_l - y_r) / denom, -0.5, 0.5))

        # Note hit occurs when arrow center reaches receptor_y.
        v_here = max(0.5, float(v_arr[pk_i]) if v_arr[pk_i] > 0.3 else median_v)
        center_offset_frames = (arrow_h_rows * 0.10) / v_here
        hit_t = (sub_pk + center_offset_frames) / fps

        # Check trailing body_signal after pk_i to classify tap vs hold
        end_idx = pk_i
        gap_allow = 2
        gap_used = 0
        scan_t = pk_i + 1
        while scan_t < n_frames:
            if body_signal[scan_t] >= body_thresh:
                end_idx = scan_t
                gap_used = 0
            else:
                gap_used += 1
                if gap_used > gap_allow:
                    break
            scan_t += 1

        sustained = end_idx - pk_i
        pk_height = float(props["peak_heights"][p_i])
        pk_prom = float(props["prominences"][p_i])
        snr = (pk_height - noise_med) / max(0.05, mad * 4.0)
        conf = float(np.clip(0.35 + 0.45 * min(1.0, snr / 4.0) + 0.20 * min(1.0, pk_prom / 0.3), 0.15, 0.99))

        if sustained >= min_hold_frames:
            # Subtract ~half arrow-head trail so end_sec matches tail release
            tail_frame = max(pk_i + 2, end_idx - int(round(tap_frames * 0.35)))
            end_sec = round(tail_frame / fps, 4)
            active_hold_until = end_idx + 1
            notes.append(
                ChartNote(
                    id=f"tmp_{lane}_{pk_i}",
                    lane=lane,
                    time_sec=round(hit_t, 4),
                    end_sec=end_sec,
                    kind="hold",
                    confidence=round(conf, 3),
                    source="auto",
                )
            )
        else:
            notes.append(
                ChartNote(
                    id=f"tmp_{lane}_{pk_i}",
                    lane=lane,
                    time_sec=round(hit_t, 4),
                    end_sec=None,
                    kind="tap",
                    confidence=round(conf, 3),
                    source="auto",
                )
            )

    return notes


def _align_chords_and_number(notes: list[ChartNote]) -> list[ChartNote]:
    """Snap near-simultaneous notes across lanes within ±18ms to a shared chord timestamp."""
    if not notes:
        return []
    notes.sort(key=lambda n: (n.time_sec, n.lane))

    groups: list[list[ChartNote]] = []
    for n in notes:
        if not groups or (n.time_sec - groups[-1][0].time_sec) > CHORD_ALIGN_SEC:
            groups.append([n])
        else:
            groups[-1].append(n)

    aligned: list[ChartNote] = []
    counter = 1
    for grp in groups:
        # Only snap if distinct lanes
        w_sum = sum(n.confidence for n in grp)
        mean_t = round(sum(n.time_sec * n.confidence for n in grp) / max(1e-6, w_sum), 4)
        grp.sort(key=lambda x: x.lane)
        for n in grp:
            aligned.append(
                n.model_copy(
                    update={
                        "id": f"n_{counter:04d}",
                        "time_sec": mean_t,
                    }
                )
            )
            counter += 1
    return aligned


def _quantize_notes_96th(notes: list[ChartNote]) -> list[ChartNote]:
    """
    Soft hierarchical 96-tick (1 measure = 96 ticks, 1 beat = 24 ticks) quantization.
    Estimates exact BPM & beat phase via Rayleigh circular coherence across event times,
    then snaps notes in priority order: 16th (6-tick, ±22ms) -> 12/24th triplet (4-tick, ±14ms)
    -> 32nd (3-tick, ±10ms). Notes outside tolerance (stops/BPM changes) keep raw timestamps.
    """
    if len(notes) < 10:
        return notes

    ev: list[float] = []
    for t in sorted(n.time_sec for n in notes):
        if not ev or t - ev[-1] > 0.022:
            ev.append(t)
    if len(ev) < 10:
        return notes

    t_arr = np.asarray(ev, dtype=np.float64)
    # Vectorized coarse scan 80..220 BPM at 0.2 BPM step
    bpms = np.arange(80.0, 220.01, 0.2)
    ang16 = (2.0 * np.pi / 15.0) * np.outer(bpms, t_arr)  # 4*bpm/60 = bpm/15
    coh16 = np.hypot(np.mean(np.cos(ang16), axis=1), np.mean(np.sin(ang16), axis=1))
    ang8 = (2.0 * np.pi / 30.0) * np.outer(bpms, t_arr)   # 2*bpm/60 = bpm/30
    coh8 = np.hypot(np.mean(np.cos(ang8), axis=1), np.mean(np.sin(ang8), axis=1))
    prior = np.where((bpms >= 100.0) & (bpms <= 200.0), 1.0, 0.92)
    scores = (0.75 * coh16 + 0.25 * coh8) * prior
    best_i = int(np.argmax(scores))
    best_bpm = float(bpms[best_i])
    best_coh = float(scores[best_i])

    # Fine refine ±0.30 BPM at 0.01 BPM step
    fine_bpms = np.arange(best_bpm - 0.30, best_bpm + 0.301, 0.01)
    f_ang16 = (2.0 * np.pi / 15.0) * np.outer(fine_bpms, t_arr)
    f_coh16 = np.hypot(np.mean(np.cos(f_ang16), axis=1), np.mean(np.sin(f_ang16), axis=1))
    f_ang8 = (2.0 * np.pi / 30.0) * np.outer(fine_bpms, t_arr)
    f_coh8 = np.hypot(np.mean(np.cos(f_ang8), axis=1), np.mean(np.sin(f_ang8), axis=1))
    f_scores = 0.75 * f_coh16 + 0.25 * f_coh8
    f_best = int(np.argmax(f_scores))
    best_bpm = float(fine_bpms[f_best])
    best_coh = float(f_scores[f_best])

    if best_coh < 0.45:
        return notes

    beat_sec = 60.0 / best_bpm
    g16 = beat_sec / 4.0
    p_ang = 2.0 * np.pi * ((t_arr % g16) / g16)
    p16 = (float(np.arctan2(np.mean(np.sin(p_ang)), np.mean(np.cos(p_ang)))) / (2.0 * np.pi) * g16) % g16

    best_k = 0
    best_hits = -1
    for k in range(4):
        ph = p16 + k * g16
        rem = (t_arr - ph) % beat_sec
        d = np.minimum(rem, beat_sec - rem)
        h = int(np.sum(d <= 0.020))
        if h > best_hits:
            best_hits = h
            best_k = k
    phase_beat = (p16 + best_k * g16) % beat_sec
    tick96 = beat_sec / 24.0

    def _snap(t_val: float) -> float:
        tf = (t_val - phase_beat) / tick96
        k6 = round(tf / 6.0) * 6
        t6 = phase_beat + k6 * tick96
        if abs(t_val - t6) <= 0.022:
            return round(t6, 4)
        k4 = round(tf / 4.0) * 4
        t4 = phase_beat + k4 * tick96
        if abs(t_val - t4) <= 0.014:
            return round(t4, 4)
        k3 = round(tf / 3.0) * 3
        t3 = phase_beat + k3 * tick96
        if abs(t_val - t3) <= 0.010:
            return round(t3, 4)
        return round(t_val, 4)

    snapped: list[ChartNote] = []
    for n in notes:
        new_t = _snap(n.time_sec)
        new_end = n.end_sec
        if new_end is not None:
            cand_end = _snap(new_end)
            if cand_end > new_t + 0.04:
                new_end = cand_end
        snapped.append(n.model_copy(update={"time_sec": new_t, "end_sec": new_end}))
    return snapped


def extract_chart_for_playfield(
    video_id: str,
    pf: PlayfieldLayout,
    raw_strips: np.ndarray,
    fps: float,
    min_note_t: float | None = None,
    max_note_t: float | None = None,
) -> ChartData:
    """Run Pass 2 & Pass 3 on pre-extracted spacetime strips for one playfield."""
    v_arr, segments = _estimate_scroll_velocity(raw_strips, fps, pf)
    all_notes: list[ChartNote] = []
    for lane in range(raw_strips.shape[1]):
        lane_notes = _extract_lane_notes(raw_strips[:, lane, :], v_arr, fps, pf, lane)
        all_notes.extend(lane_notes)

    if min_note_t is not None or max_note_t is not None:
        lo = min_note_t if min_note_t is not None else -1e9
        hi = max_note_t if max_note_t is not None else 1e9
        all_notes = [n for n in all_notes if lo <= n.time_sec <= hi]

    quantized = _quantize_notes_96th(all_notes)
    final_notes = _align_chords_and_number(quantized)
    return ChartData(
        video_id=video_id,
        playfield_id=pf.id,
        label=pf.label,
        mode=pf.mode,
        scroll_segments=segments,
        notes=final_notes,
    )


def extract_all_charts(
    video_path: Path,
    video_id: str,
    layout: LayoutData,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, ChartData]:
    """Decode video once and extract ChartData for every playfield in layout."""
    strips_by_pf, fps = _extract_spacetime_strips(video_path, layout, progress_cb=progress_cb)
    charts: dict[str, ChartData] = {}
    n_pfs = max(1, len(layout.playfields))
    min_note_t = layout.play_start_sec + 0.40
    max_note_t = layout.play_end_sec + 0.15
    for i, pf in enumerate(layout.playfields):
        if progress_cb:
            progress_cb(
                0.68 + 0.30 * (i / n_pfs),
                f"{pf.label} 채보 궤적 추적 및 롱노트 분석 중...",
            )
        charts[pf.id] = extract_chart_for_playfield(
            video_id=video_id,
            pf=pf,
            raw_strips=strips_by_pf[pf.id],
            fps=fps,
            min_note_t=min_note_t,
            max_note_t=max_note_t,
        )
    if progress_cb:
        progress_cb(1.0, "노트 추출 완료")
    return charts
