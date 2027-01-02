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
CHORD_ALIGN_SEC = 0.022
CHORD_ALIGN_MIX_SEC = 0.032
CHORD_ALIGN_BOTTOM_SEC = 0.038
LANE_SAMPLE_W = 4  # horizontal samples per lane inside inner 60% width (25x faster than full-res HSV)
LANE_SAMPLE_W_COOP = 12  # wider sampling for CO-OP preserves colored outer rims around white L/R badges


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
      - receptor_by_pf[pf.id]: float32 array of shape (T, n_lanes) with pure-white receptor flash score.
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
        pf_rois: dict[str, tuple[int, int, list[tuple[int, int, str]], int, tuple]] = {}
        rec_rois: dict[str, tuple[int, int, list[tuple[int, int]], tuple]] = {}
        buffers: dict[str, list[np.ndarray]] = {}
        rec_buffers: dict[str, list[np.ndarray]] = {}
        for pf in layout.playfields:
            y0 = max(0, int(round(pf.receptor_y * h)))
            y1 = min(h, max(y0 + 16, int(round(pf.scan_y_bottom * h))))
            is_coop_pf = pf.color_channel is not None
            half_w = max(3, int(round(pf.lane_width * w * (0.40 if is_coop_pf else 0.30))))
            sample_w = LANE_SAMPLE_W_COOP if is_coop_pf else LANE_SAMPLE_W
            lane_slices: list[tuple[int, int, str]] = []
            for k, lx in enumerate(pf.lane_x):
                cx = int(round(lx * w))
                x0 = max(0, cx - half_w)
                x1 = min(w, max(x0 + 2, cx + half_w))
                cname = pf.color_channel if pf.color_channel else lane_color_name(k)
                lane_slices.append((x0, x1, cname))
            geom_key = (y0, y1, sample_w, tuple((x0, x1) for x0, x1, _ in lane_slices))
            pf_rois[pf.id] = (y0, y1, lane_slices, sample_w, geom_key)
            buffers[pf.id] = []

            ry = int(round(pf.receptor_y * h))
            rh = max(3, int(round(pf.lane_width * w * 0.35)))
            rw = max(3, int(round(pf.lane_width * w * 0.28)))
            ry0 = max(0, ry - rh)
            ry1 = min(h, max(ry0 + 2, ry + rh))
            rec_lanes: list[tuple[int, int]] = []
            for lx in pf.lane_x:
                cx = int(round(lx * w))
                rx0 = max(0, cx - rw)
                rx1 = min(w, max(rx0 + 2, cx + rw))
                rec_lanes.append((rx0, rx1))
            rec_key = (ry0, ry1, tuple(rec_lanes))
            rec_rois[pf.id] = (ry0, ry1, rec_lanes, rec_key)
            rec_buffers[pf.id] = []

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            # Deduplicate HSV & receptor-flash computation across CO-OP playfields sharing identical geometry
            cmaps_cache: dict[tuple, dict[str, np.ndarray]] = {}
            rec_cache: dict[tuple, np.ndarray] = {}

            for pf in layout.playfields:
                y0, y1, lane_slices, sample_w, geom_key = pf_rois[pf.id]
                n_lanes = len(lane_slices)
                cmaps = cmaps_cache.get(geom_key)
                if cmaps is None:
                    # Pack all resized lane strips side-by-side into one tiny (STRIP_HEIGHT, n_lanes*sample_w, 3) BGR image
                    packed = np.empty((STRIP_HEIGHT, n_lanes * sample_w, 3), dtype=np.uint8)
                    for k, (x0, x1, _) in enumerate(lane_slices):
                        sub_roi = frame[y0:y1, x0:x1]
                        packed[:, k * sample_w : (k + 1) * sample_w] = cv2.resize(
                            sub_roi, (sample_w, STRIP_HEIGHT), interpolation=cv2.INTER_AREA
                        )
                    cmaps = compute_hsv_color_maps(packed)
                    cmaps_cache[geom_key] = cmaps

                is_coop_pf = pf.color_channel is not None
                row_strips = np.empty((n_lanes, STRIP_HEIGHT), dtype=np.float32)
                for k, (_, _, cname) in enumerate(lane_slices):
                    sl_x0 = k * sample_w
                    sl_x1 = (k + 1) * sample_w
                    col_band = cmaps[cname][:, sl_x0:sl_x1]
                    if is_coop_pf:
                        others = [cmaps[oc][:, sl_x0:sl_x1] for oc in ("blue", "red", "yellow") if oc != cname]
                        other_max = np.maximum(others[0], others[1])
                        col_band = np.maximum(0.0, col_band - 0.65 * other_max)
                    # Top-2 mean across inner horizontal samples keeps crisp arrow cores & runs fast
                    part = np.sort(col_band, axis=1)
                    row_strips[k] = 0.5 * (part[:, -1] + part[:, -2])
                buffers[pf.id].append(row_strips)

                ry0, ry1, rec_lanes, rec_key = rec_rois[pf.id]
                rec_row = rec_cache.get(rec_key)
                if rec_row is None:
                    rpack = np.empty((6, n_lanes * 6, 3), dtype=np.uint8)
                    for k, (rx0, rx1) in enumerate(rec_lanes):
                        rpack[:, k * 6 : (k + 1) * 6] = cv2.resize(
                            frame[ry0:ry1, rx0:rx1], (6, 6), interpolation=cv2.INTER_AREA
                        )
                    min_rgb = rpack.min(axis=2).astype(np.float32) / 255.0
                    white = np.clip((min_rgb - 0.78) / 0.20, 0.0, 1.0)
                    rec_row = np.empty(n_lanes, dtype=np.float32)
                    for k in range(n_lanes):
                        rec_row[k] = float(white[:, k * 6 : (k + 1) * 6].mean())
                    rec_cache[rec_key] = rec_row
                rec_buffers[pf.id].append(rec_row)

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
        receptor_by_pf = {
            pf_id: np.stack(buf, axis=0) if buf else np.zeros((0, len(rec_rois[pf_id][2])), dtype=np.float32)
            for pf_id, buf in rec_buffers.items()
        }
        return strips_by_pf, receptor_by_pf, fps
    finally:
        cap.release()


def _compress_velocity_segments(
    v_arr: np.ndarray,
    fps: float,
    span_y: float,
    strip_h: int,
) -> list[ScrollSegment]:
    n_frames = v_arr.shape[0]
    if n_frames == 0:
        return [ScrollSegment(start_sec=0.0, end_sec=1.0, norm_vy_per_sec=0.72)]
    norm_vy = v_arr * (fps * span_y / max(1, strip_h))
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
    return segments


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

    # Dual-lag spatial-edge correlation:
    # 1) Spatial leading+trailing edge suppresses stationary vertical hold-body flicker.
    # 2) Dual-lag (0.05s + 0.10s) overlap-weighted correlation eliminates 2x/3x stream aliasing.
    span_y = max(0.05, pf.scan_y_bottom - pf.receptor_y)
    arrow_h_norm = pf.lane_width * (16.0 / 9.0) * 0.72
    arrow_h_rows = max(4, int(round(arrow_h_norm / span_y * strip_h)))
    above_shift = max(3, int(round(arrow_h_rows * 0.85)))

    y_lo = int(round(strip_h * 0.14))
    y_hi = int(round(strip_h * 0.94))
    sub = raw_strips[:, :, y_lo:y_hi]  # (T, L, H_sub)
    row_bg = np.percentile(sub, 15, axis=0, keepdims=True)
    fg = np.maximum(0.0, sub - row_bg)
    fg_ab = np.zeros_like(fg)
    fg_ab[:, :, above_shift:] = fg[:, :, :-above_shift]
    fg_bl = np.zeros_like(fg)
    fg_bl[:, :, :-above_shift] = fg[:, :, above_shift:]
    sp_edge = np.maximum(
        np.maximum(0.0, fg - 0.75 * fg_ab),
        np.maximum(0.0, fg - 0.75 * fg_bl),
    )
    motion = np.maximum(0.0, sp_edge[2:] - sp_edge[:-2])  # (T-2, L, H_sub)
    edge = motion.max(axis=1)  # (T-2, H_sub)

    h_sub = edge.shape[1]
    n_m = edge.shape[0]
    lag1 = max(2, int(round(fps * 0.05)))
    lag2 = max(4, int(round(fps * 0.10)))
    win_frames = max(14, int(round(fps * 0.45)))
    hop = max(6, int(round(fps * 0.22)))

    min_v_rpf = (0.22 / span_y) * strip_h / fps
    max_v_rpf = (2.80 / span_y) * strip_h / fps
    min_dy2 = max(3, int(round(min_v_rpf * lag2)))
    max_dy2 = min(h_sub - 6, max(min_dy2 + 4, int(round(max_v_rpf * lag2))))

    centers: list[int] = []
    vel_samples: list[float] = []

    for start in range(0, n_m - lag2 - 2, hop):
        end = min(n_m - lag2, start + win_frames)
        if end - start < 6:
            continue
        cur = edge[start:end]
        energy = float(np.sum(cur * cur))
        if energy < 0.12:
            continue
        nxt1 = edge[start + lag1 : end + lag1]
        nxt2 = edge[start + lag2 : end + lag2]

        best_dy = float(min_dy2)
        best_corr = -1.0
        scores = np.zeros(max_dy2 + 1, dtype=np.float32)
        for dy2 in range(min_dy2, max_dy2 + 1):
            a2 = cur[:, dy2:]
            b2 = nxt2[:, : h_sub - dy2]
            c2 = float(np.sum(a2 * b2)) / (float(np.sqrt(np.sum(a2 * a2) * np.sum(b2 * b2))) + 1e-6)
            dy1 = max(1, int(round(dy2 * (lag1 / lag2))))
            a1 = cur[:, dy1:]
            b1 = nxt1[:, : h_sub - dy1]
            c1 = float(np.sum(a1 * b1)) / (float(np.sqrt(np.sum(a1 * a1) * np.sum(b1 * b1))) + 1e-6)
            ov = float(np.sqrt((h_sub - dy2) / float(h_sub)))
            c = (0.65 * c2 + 0.35 * c1) * ov
            scores[dy2] = c
            if c > best_corr:
                best_corr = c
                best_dy = float(dy2)

        # Sub-pixel parabolic refinement around best integer dy2
        bi = int(best_dy)
        if min_dy2 < bi < max_dy2 and scores[bi] > 0.22:
            y_l, y_c, y_r = float(scores[bi - 1]), float(scores[bi]), float(scores[bi + 1])
            denom_p = y_l - 2.0 * y_c + y_r
            if abs(denom_p) > 1e-6:
                offset = np.clip(0.5 * (y_l - y_r) / denom_p, -0.5, 0.5)
                best_dy = bi + float(offset)

        if best_corr > 0.24:
            centers.append((start + end) // 2 + 1)
            vel_samples.append(best_dy / float(lag2))

    if not vel_samples:
        default_v = strip_h * 0.72 / fps  # reasonable ~0.72 screen-heights/sec fallback
        v_arr = np.full(n_frames, default_v, dtype=np.float32)
    else:
        vs = np.array(vel_samples, dtype=np.float32)
        if len(vs) >= 3:
            vs = median_filter(vs, size=3)
        # Preserve sustained SV gimmicks (>= 3 contiguous outlier windows deviating >12% from median);
        # only flatten the whole track when outliers are isolated noise.
        v_med = float(np.median(vs))
        tol = max(0.20, 0.12 * v_med)
        is_out = np.abs(vs - v_med) > tol
        max_run = 0
        cur_run = 0
        for flag in is_out:
            cur_run = cur_run + 1 if flag else 0
            if cur_run > max_run:
                max_run = cur_run
        clean_med = float(np.median(vs[~is_out])) if np.any(~is_out) else v_med
        if max_run < 3 and len(vs) >= 5:
            vs = np.full_like(vs, clean_med)
        else:
            small_jitter = np.abs(vs - clean_med) <= max(0.12, 0.06 * clean_med)
            vs[small_jitter] = clean_med
        v_arr = np.interp(
            np.arange(n_frames, dtype=np.float32),
            np.array(centers, dtype=np.float32),
            vs,
        ).astype(np.float32)
        v_arr = np.maximum(0.0, v_arr)

    return v_arr, _compress_velocity_segments(v_arr, fps, span_y, strip_h)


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
    head_map = 0.35 * clean_color + 1.0 * lead_edge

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
    pos_v = v_arr[v_arr > 0.1]
    median_v = max(0.5, float(np.median(pos_v)) if len(pos_v) else 2.5)
    min_v = max(0.25 * median_v, float(np.percentile(pos_v, 2)) if len(pos_v) else 0.5)
    # Maximum lookback frames for a note to travel from scan_y_bottom to receptor_y (extended for slowdowns)
    max_lookback = min(
        n_frames - 1,
        int(round(fps * 4.5)),
        max(15, int(round(strip_h / max(0.25, min_v) * 1.35))),
    )

    # Integrate head_map and clean_color along exact scroll trajectories y(tau) = cum_y[t] - cum_y[tau]
    hit_signal = np.zeros(n_frames, dtype=np.float32)
    body_signal = np.zeros(n_frames, dtype=np.float32)
    lower_r = max(skip_top + 6, min(strip_h - 10, int(round((0.58 - pf.receptor_y) / span_y * strip_h))))
    lower_sig = np.zeros(n_frames, dtype=np.float32)
    lower_w_acc = np.zeros(n_frames, dtype=np.float32)
    lower_hit = np.zeros(n_frames, dtype=np.float32)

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
        lv = yr_v >= lower_r
        if np.any(lv):
            ts_l = ts_v[lv]
            cc_l = clean_color[taus_v[lv], yr_v[lv]]
            lower_sig[ts_l] += cc_l
            lower_w_acc[ts_l] += 1.0
            lower_hit[ts_l] += (cc_l >= 0.18).astype(np.float32)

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

    raw_peaks, raw_props = find_peaks(
        hit_smooth,
        height=min_height,
        prominence=min_prominence,
        distance=min_dist,
    )

    # Reject ghost peaks caused by localized receptor explosion halos or mid-screen PERFECT/COMBO flashes
    # that lack real upward scroll support in the lower playfield (y_screen >= 0.58).
    valid_lower_means: list[float] = []
    peak_heights_arr = raw_props["peak_heights"]
    peak_proms_arr = raw_props["prominences"]
    for pk in raw_peaks:
        pk_i = int(pk)
        if lower_w_acc[pk_i] >= 4.0:
            valid_lower_means.append(float(lower_sig[pk_i] / lower_w_acc[pk_i]))

    has_ref = len(valid_lower_means) >= 4
    lane_peak_ref = float(np.percentile(peak_heights_arr, 75)) if has_ref else 0.0
    lane_lower_ref = float(np.percentile(valid_lower_means, 75)) if has_ref else 0.0

    keep_indices: list[int] = []
    for i, pk in enumerate(raw_peaks):
        pk_i = int(pk)
        lw_val = float(lower_w_acc[pk_i])
        if lw_val >= 4.0:
            l_mean = float(lower_sig[pk_i] / lw_val)
            l_frac = float(lower_hit[pk_i] / lw_val)
            # Law 1: localized flash with no lower trajectory
            if l_mean < 0.05 or l_frac < 0.08:
                continue
            # Law 2: weak halo/BGA ghost relative to real arrows on this lane
            if (
                has_ref
                and float(peak_heights_arr[i]) < 0.34 * lane_peak_ref
                and l_mean < 0.32 * lane_lower_ref
            ):
                continue
        keep_indices.append(i)

    peaks = raw_peaks[keep_indices] if keep_indices else np.array([], dtype=raw_peaks.dtype)
    props = {
        "peak_heights": peak_heights_arr[keep_indices] if keep_indices else np.array([], dtype=peak_heights_arr.dtype),
        "prominences": peak_proms_arr[keep_indices] if keep_indices else np.array([], dtype=peak_proms_arr.dtype),
    }

    # Filter out false re-triggers inside an active hold body & detect hold durations
    notes: list[ChartNote] = []
    body_floor = float(np.percentile(body_signal[valid_t], 25)) if np.any(valid_t) else 0.0
    body_thresh = max(0.24, body_floor + 0.20)
    hard_break_thresh = body_floor + 0.08
    # Expected temporal duration of a single tap arrow crossing a point.
    # Since the peak sits near the arrow center, a single tap trails ~0.5 * tap_frames,
    # while even a short 16th-note hold trails >= ~1.4 * tap_frames (including tail cap).
    tap_frames = max(2.5, arrow_h_rows / max(0.5, median_v))
    min_hold_frames = max(3, int(round(fps * 0.075)))
    min_bridged_frames = max(3, int(round(fps * 0.055)))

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
        v_here = max(0.25, float(v_arr[pk_i]) if v_arr[pk_i] > 0.15 else median_v)
        center_offset_frames = min(fps * 0.035, (arrow_h_rows * 0.10) / v_here)
        hit_t = (sub_pk + center_offset_frames) / fps

        # Check trailing body_signal after pk_i to classify tap vs hold
        end_idx = pk_i
        gap_allow = 2
        gap_used = 0
        scan_t = pk_i + 1
        while scan_t < n_frames:
            val = body_signal[scan_t]
            if val >= body_thresh:
                end_idx = scan_t
                gap_used = 0
            elif val < hard_break_thresh:
                break
            else:
                gap_used += 1
                if gap_used > gap_allow:
                    break
            scan_t += 1

        sustained = end_idx - pk_i
        sustained_rows = float(cum_y[end_idx] - cum_y[pk_i])
        pk_height = float(props["peak_heights"][p_i])
        pk_prom = float(props["prominences"][p_i])
        snr = (pk_height - noise_med) / max(0.05, mad * 4.0)
        conf = float(np.clip(0.35 + 0.45 * min(1.0, snr / 4.0) + 0.20 * min(1.0, pk_prom / 0.3), 0.15, 0.99))

        has_bridged_tail = False
        if p_i + 1 < len(peaks):
            npk = int(peaks[p_i + 1])
            if pk_i < npk <= end_idx and float(cum_y[npk] - cum_y[pk_i]) >= arrow_h_rows * 0.85:
                valley_min = float(np.min(body_signal[pk_i : npk + 1]))
                if valley_min >= max(0.16, body_floor + 0.12):
                    has_bridged_tail = True

        is_hold = (
            (sustained_rows >= arrow_h_rows * 1.50 and sustained >= min_hold_frames)
            or (has_bridged_tail and sustained_rows >= arrow_h_rows * 1.05 and sustained >= min_bridged_frames)
        )

        # Speed-invariant physical scroll distance check avoids fake holds during slowdowns
        if is_hold:
            v_end = max(0.25, float(v_arr[end_idx]) if v_arr[end_idx] > 0.15 else median_v)
            local_tap_end = max(2.5, arrow_h_rows / v_end)
            tail_frame = max(pk_i + 2, end_idx - int(round(local_tap_end * 0.35)))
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
    """Snap near-simultaneous notes across distinct lanes to a shared chord timestamp."""
    if not notes:
        return []
    notes.sort(key=lambda n: (n.time_sec, n.lane))

    groups: list[list[ChartNote]] = []
    for n in notes:
        if not groups:
            groups.append([n])
            continue
        grp = groups[-1]
        dt = n.time_sec - grp[0].time_sec
        same_lane = any(g.lane == n.lane for g in grp)
        has_mix = any(g.kind != n.kind for g in grp)
        is_bottom_lag = (n.lane % 5 in (0, 4)) and any(g.lane % 5 in (1, 2, 3) for g in grp)
        tol = CHORD_ALIGN_BOTTOM_SEC if is_bottom_lag else (CHORD_ALIGN_MIX_SEC if has_mix else CHORD_ALIGN_SEC)
        if same_lane or dt > tol:
            groups.append([n])
        else:
            grp.append(n)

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


def _quantize_notes_96th(
    notes: list[ChartNote],
    v_arr: np.ndarray | None = None,
    fps: float = 60.0,
) -> list[ChartNote]:
    """
    Soft hierarchical 96-tick (1 measure = 96 ticks, 1 beat = 24 ticks) quantization.
    Estimates exact BPM & beat phase via Rayleigh circular coherence across event times,
    then snaps notes in priority order: 16th (6-tick, ±22ms) -> 12/24th triplet (4-tick, ±14ms)
    -> 32nd (3-tick, ±10ms). Notes inside/near scroll-speed changes (SV) keep raw timestamps.
    """
    if len(notes) < 10:
        return notes

    sv_mask: np.ndarray | None = None
    if v_arr is not None and len(v_arr) > 0:
        pos_v = v_arr[v_arr > 0.1]
        if len(pos_v) > 0:
            v_main = float(np.median(pos_v))
            raw_sv = np.abs(v_arr - v_main) > 0.08 * v_main
            if np.any(raw_sv):
                pad = max(1, int(round(fps * 0.50)))
                kernel = np.ones(2 * pad + 1, dtype=np.int32)
                sv_mask = np.convolve(raw_sv.astype(np.int32), kernel, mode="same") > 0

    def _in_sv(t_val: float) -> bool:
        if sv_mask is None:
            return False
        idx = int(round(t_val * fps))
        if idx < 0:
            idx = 0
        elif idx >= len(sv_mask):
            idx = len(sv_mask) - 1
        return bool(sv_mask[idx])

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
        new_t = round(n.time_sec, 4) if _in_sv(n.time_sec) else _snap(n.time_sec)
        new_end = n.end_sec
        if new_end is not None:
            cand_end = round(new_end, 4) if _in_sv(new_end) else _snap(new_end)
            if cand_end > new_t + 0.04:
                new_end = cand_end
        snapped.append(n.model_copy(update={"time_sec": new_t, "end_sec": new_end}))
    return snapped


def _calibrate_with_receptor_flash(
    notes: list[ChartNote],
    receptor_flash: np.ndarray | None,
    fps: float,
    color_channel: str | None = None,
) -> list[ChartNote]:
    """
    Auto-calibrate per-color-group timing offsets (blue: 1/3, red: 7/9, yellow: 5)
    using pure-white receptor explosion onsets on clean isolated notes.
    When `color_channel` is set (CO-OP), all lanes share that single color group.
    """
    if (
        not notes
        or receptor_flash is None
        or receptor_flash.ndim != 2
        or receptor_flash.shape[0] < 15
        or receptor_flash.shape[1] == 0
    ):
        return notes

    n_frames, n_lanes = receptor_flash.shape
    sorted_rec = np.sort(receptor_flash, axis=1)
    bg_col = min(1, n_lanes - 1)
    net = np.maximum(0.0, receptor_flash - sorted_rec[:, bg_col : bg_col + 1])
    ds = np.diff(net, axis=0, prepend=net[:1])

    by_lane_t: dict[int, list[float]] = {k: [] for k in range(n_lanes)}
    for n in notes:
        if 0 <= n.lane < n_lanes:
            by_lane_t[n.lane].append(n.time_sec)

    def _group_name(lane: int) -> str:
        if color_channel in ("blue", "red", "yellow"):
            return color_channel
        m = lane % 5
        if m in (0, 4):
            return "blue"
        if m == 2:
            return "yellow"
        return "red"

    deltas: dict[str, list[float]] = {"blue": [], "red": [], "yellow": []}
    pre_win = int(round(fps * 0.04))
    post_win = int(round(fps * 0.09))

    for n in notes:
        if n.confidence < 0.65:
            continue
        k = n.lane
        if k < 0 or k >= n_lanes:
            continue
        if any(0.001 < (n.time_sec - t2) < 0.24 for t2 in by_lane_t[k]):
            continue
        if any(
            any(-0.16 < (t2 - n.time_sec) < 0.08 for t2 in by_lane_t[ak])
            for ak in (k - 1, k + 1)
            if 0 <= ak < n_lanes
        ):
            continue

        c_f = int(round(n.time_sec * fps))
        lo = max(1, c_f - pre_win)
        hi = min(n_frames - 2, c_f + post_win)
        if hi <= lo + 2:
            continue
        if float(np.median(net[max(0, lo - 3) : lo + 1, k])) > 0.20:
            continue

        seg = ds[lo:hi, k]
        rel_pk = int(np.argmax(seg))
        pk_val = float(seg[rel_pk])
        if pk_val < 0.10:
            continue
        idx = lo + rel_pk
        if float(net[min(n_frames - 1, idx + 1), k]) < 0.25:
            continue

        sub = float(idx)
        if 1 <= idx < n_frames - 1:
            yl, yc, yr = float(ds[idx - 1, k]), float(ds[idx, k]), float(ds[idx + 1, k])
            den = yl - 2.0 * yc + yr
            if abs(den) > 1e-6:
                sub += float(np.clip(0.5 * (yl - yr) / den, -0.5, 0.5))
        deltas[_group_name(k)].append((sub / fps) - n.time_sec)

    group_stats: dict[str, tuple[float, float, int, bool]] = {}
    reliable_meds: list[float] = []
    for gname in ("blue", "red", "yellow"):
        arr = deltas[gname]
        if len(arr) >= 5:
            med = float(np.median(arr))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            reliable = iqr <= 0.036
            group_stats[gname] = (med, iqr, len(arr), reliable)
            if reliable:
                reliable_meds.append(med)
        else:
            group_stats[gname] = (0.0, float("inf"), len(arr), False)

    if not reliable_meds:
        return notes

    global_med = float(np.clip(np.median(reliable_meds), -0.045, 0.075))
    shifts: dict[str, float] = {}
    for gname in ("blue", "red", "yellow"):
        med, _, _, reliable = group_stats[gname]
        shifts[gname] = (
            float(np.clip(np.clip(med, global_med - 0.040, global_med + 0.040), -0.045, 0.075))
            if reliable
            else global_med
        )

    out: list[ChartNote] = []
    for n in notes:
        shift = shifts[_group_name(n.lane)]
        new_t = round(max(0.0, n.time_sec + shift), 4)
        new_end = round(max(new_t + 0.04, n.end_sec + shift), 4) if n.end_sec is not None else None
        out.append(n.model_copy(update={"time_sec": new_t, "end_sec": new_end}))
    return out


def extract_chart_for_playfield(
    video_id: str,
    pf: PlayfieldLayout,
    raw_strips: np.ndarray,
    fps: float,
    min_note_t: float | None = None,
    max_note_t: float | None = None,
    receptor_flash: np.ndarray | None = None,
    shared_velocity: tuple[np.ndarray, list[ScrollSegment]] | None = None,
) -> ChartData:
    """Run Pass 2 & Pass 3 on pre-extracted spacetime strips for one playfield."""
    if shared_velocity is not None:
        v_arr, segments = shared_velocity
    else:
        v_arr, segments = _estimate_scroll_velocity(raw_strips, fps, pf)
    all_notes: list[ChartNote] = []
    for lane in range(raw_strips.shape[1]):
        lane_notes = _extract_lane_notes(raw_strips[:, lane, :], v_arr, fps, pf, lane)
        all_notes.extend(lane_notes)

    if min_note_t is not None or max_note_t is not None:
        lo = min_note_t if min_note_t is not None else -1e9
        hi = max_note_t if max_note_t is not None else 1e9
        all_notes = [n for n in all_notes if lo <= n.time_sec <= hi]

    calibrated = _calibrate_with_receptor_flash(
        all_notes, receptor_flash, fps, color_channel=pf.color_channel
    )
    quantized = _quantize_notes_96th(calibrated, v_arr=v_arr, fps=fps)
    final_notes = _align_chords_and_number(quantized)
    return ChartData(
        video_id=video_id,
        playfield_id=pf.id,
        label=pf.label,
        mode=pf.mode,
        scroll_segments=segments,
        notes=final_notes,
    )


def extract_strips_and_velocities(
    video_path: Path,
    layout: LayoutData,
    progress_cb: ProgressCallback | None = None,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    float,
    tuple[np.ndarray, list[ScrollSegment]] | None,
]:
    """Decode video once, returning spacetime strips, receptor flashes, and per-playfield velocities."""
    strips_by_pf, receptor_by_pf, fps = _extract_spacetime_strips(
        video_path, layout, progress_cb=progress_cb
    )
    shared_velocity: tuple[np.ndarray, list[ScrollSegment]] | None = None
    is_coop = layout.layout_type in ("coop_2", "coop_3") or (
        len(layout.playfields) >= 2 and all(pf.color_channel is not None for pf in layout.playfields)
    )
    vel_by_pf: dict[str, np.ndarray] = {}
    if is_coop and layout.playfields:
        valid_strips = [strips_by_pf[pf.id] for pf in layout.playfields if strips_by_pf[pf.id].shape[0] > 0]
        if valid_strips:
            combined = np.maximum.reduce(valid_strips)
            if progress_cb:
                progress_cb(0.67, "CO-OP 공용 스크롤 속도 추정 중...")
            shared_velocity = _estimate_scroll_velocity(combined, fps, layout.playfields[0])
            for pf in layout.playfields:
                vel_by_pf[pf.id] = shared_velocity[0]
    else:
        for pf in layout.playfields:
            v_arr, _ = _estimate_scroll_velocity(strips_by_pf[pf.id], fps, pf)
            vel_by_pf[pf.id] = v_arr
    return strips_by_pf, receptor_by_pf, vel_by_pf, fps, shared_velocity


def extract_charts_from_strips(
    strips_by_pf: dict[str, np.ndarray],
    receptor_by_pf: dict[str, np.ndarray],
    fps: float,
    video_id: str,
    layout: LayoutData,
    shared_velocity: tuple[np.ndarray, list[ScrollSegment]] | None = None,
    vel_by_pf: dict[str, np.ndarray] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, ChartData]:
    """Run Pass 2 & Pass 3 note extraction on already-decoded spacetime strips."""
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
        pf_vel: tuple[np.ndarray, list[ScrollSegment]] | None = shared_velocity
        if pf_vel is None and vel_by_pf is not None and pf.id in vel_by_pf:
            v_arr = vel_by_pf[pf.id]
            span_y = max(0.05, pf.scan_y_bottom - pf.receptor_y)
            segs = _compress_velocity_segments(v_arr, fps, span_y, strips_by_pf[pf.id].shape[2])
            pf_vel = (v_arr, segs)
        charts[pf.id] = extract_chart_for_playfield(
            video_id=video_id,
            pf=pf,
            raw_strips=strips_by_pf[pf.id],
            fps=fps,
            min_note_t=min_note_t,
            max_note_t=max_note_t,
            receptor_flash=receptor_by_pf[pf.id],
            shared_velocity=pf_vel,
        )
    if progress_cb:
        progress_cb(1.0, "노트 추출 완료")
    return charts


def extract_all_charts(
    video_path: Path,
    video_id: str,
    layout: LayoutData,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, ChartData]:
    """Decode video once and extract ChartData for every playfield in layout."""
    strips_by_pf, receptor_by_pf, vel_by_pf, fps, shared_velocity = extract_strips_and_velocities(
        video_path, layout, progress_cb=progress_cb
    )
    return extract_charts_from_strips(
        strips_by_pf=strips_by_pf,
        receptor_by_pf=receptor_by_pf,
        fps=fps,
        video_id=video_id,
        layout=layout,
        shared_velocity=shared_velocity,
        vel_by_pf=vel_by_pf,
        progress_cb=progress_cb,
    )
