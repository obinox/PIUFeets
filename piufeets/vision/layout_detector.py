from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from piufeets.models import ColorChannel, LayoutData, LayoutType, PlayfieldLayout
from piufeets.vision.color_masks import compute_hsv_color_maps, lane_color_name

ProgressCallback = Callable[[float, str], None]

NORM_W = 640
NORM_H = 360


def _sample_gameplay_frames(
    video_path: Path,
    max_samples: int = 80,
    progress_cb: ProgressCallback | None = None,
) -> tuple[list[np.ndarray], list[float], int, int, float, float]:
    """Read evenly spaced resized frames across the video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")
    try:
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 60.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / fps if total_frames > 0 else 0.0

        if total_frames <= 0:
            raise RuntimeError("영상 프레임 수를 읽을 수 없습니다.")

        n_samples = min(max_samples, max(12, total_frames // max(1, int(fps * 0.25))))
        indices = np.linspace(0, total_frames - 1, n_samples, dtype=int)

        frames: list[np.ndarray] = []
        times: list[float] = []
        for idx_i, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            small = cv2.resize(frame, (NORM_W, NORM_H), interpolation=cv2.INTER_AREA)
            frames.append(small)
            times.append(float(frame_idx) / fps)
            if progress_cb and idx_i % 10 == 0:
                progress_cb(0.4 * (idx_i / max(1, len(indices))), "영상 레이아웃 샘플링 중...")

        if len(frames) < 4:
            raise RuntimeError("분석 가능한 영상 프레임이 부족합니다.")
        return frames, times, orig_w, orig_h, fps, duration
    finally:
        cap.release()


def _detect_play_window(frames: list[np.ndarray], times: list[float]) -> tuple[int, int]:
    """Exclude solid black/static intro & outro screens."""
    energies: list[float] = []
    for i in range(len(frames)):
        gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
        mean_lum = float(gray.mean())
        diff = 0.0
        if i > 0:
            prev_g = cv2.cvtColor(frames[i - 1], cv2.COLOR_BGR2GRAY).astype(np.float32)
            diff = float(np.abs(gray - prev_g).mean())
        energies.append(mean_lum * 0.25 + diff)

    arr = np.array(energies, dtype=np.float32)
    thresh = max(3.0, float(np.percentile(arr, 75)) * 0.22)
    active = np.where(arr >= thresh)[0]
    if len(active) < 3:
        return 0, len(frames) - 1
    return int(active[0]), int(active[-1])


def _match_5panel_comb(
    blue_col: np.ndarray,
    red_col: np.ndarray,
    yellow_col: np.ndarray,
) -> list[tuple[float, float, float]]:
    """
    Search for 5-panel PIU lane groups [Blue, Red, Yellow, Red, Blue] across column profiles.
    Returns list of candidate (score, x_center_px, stride_px) sorted best-first with NMS.
    """
    w = len(blue_col)
    # Typical PIU single lane stride in normalized width is 0.045..0.088
    min_dx = int(round(w * 0.042))
    max_dx = int(round(w * 0.092))

    # Smooth profiles slightly along x with a box kernel proportional to lane half-width
    kernel_w = max(5, int(round(w * 0.025)))
    if kernel_w % 2 == 0:
        kernel_w += 1
    kernel = np.ones(kernel_w, dtype=np.float32) / kernel_w
    b_s = np.convolve(blue_col, kernel, mode="same")
    r_s = np.convolve(red_col, kernel, mode="same")
    y_s = np.convolve(yellow_col, kernel, mode="same")

    # Contrast against wrong colors at each lane so white/rainbow BGA noise cancels out
    b_net = np.maximum(0.0, b_s - 0.35 * (r_s + y_s))
    r_net = np.maximum(0.0, r_s - 0.35 * (b_s + y_s))
    y_net = np.maximum(0.0, y_s - 0.35 * (b_s + r_s))

    best_score_by_x = np.zeros(w, dtype=np.float32)
    best_dx_by_x = np.full(w, int(round(w * 0.06)), dtype=np.float32)

    for dx in range(min_dx, max_dx + 1, 2):
        half_span = 2 * dx
        xs = np.arange(half_span + 4, w - half_span - 4)
        if len(xs) == 0:
            continue
        c0 = b_net[xs - 2 * dx]
        c1 = r_net[xs - dx]
        c2 = y_net[xs]
        c3 = r_net[xs + dx]
        c4 = b_net[xs + 2 * dx]
        # Combine sum + geometric balance so all 5 lanes contribute (not just 1 bright BGA blob)
        lane_stack = np.stack([c0, c1, c2, c3, c4], axis=0)
        mean_val = lane_stack.mean(axis=0)
        # Active-lane bonus: reward having at least 3 distinct lanes active
        sorted_lanes = np.sort(lane_stack, axis=0)
        support = sorted_lanes[1] * 0.5 + sorted_lanes[2] * 0.5
        score = mean_val * 0.65 + support * 0.75

        better = score > best_score_by_x[xs]
        best_score_by_x[xs[better]] = score[better]
        best_dx_by_x[xs[better]] = float(dx)

    # Non-maximum suppression across x centers (5-panel groups cannot overlap by < 3.6*dx)
    candidates: list[tuple[float, float, float]] = []
    work = best_score_by_x.copy()
    for _ in range(4):
        idx = int(np.argmax(work))
        sc = float(work[idx])
        if sc <= 1e-4:
            break
        dx_val = float(best_dx_by_x[idx])
        candidates.append((sc, float(idx), dx_val))
        suppress_r = int(round(dx_val * 3.8))
        lo = max(0, idx - suppress_r)
        hi = min(w, idx + suppress_r + 1)
        work[lo:hi] = 0.0

    return candidates


def _refine_5lane_x(
    x_center: float,
    dx: float,
    blue_col: np.ndarray,
    red_col: np.ndarray,
    yellow_col: np.ndarray,
) -> tuple[list[float], float]:
    """Refine individual 5-lane x positions and stride around a candidate center."""
    w = len(blue_col)
    profiles = (blue_col, red_col, yellow_col, red_col, blue_col)
    search_r = max(4, int(round(dx * 0.35)))
    refined: list[float] = []
    for k, prof in enumerate(profiles):
        approx = x_center + (k - 2) * dx
        lo = max(0, int(round(approx - search_r)))
        hi = min(w, int(round(approx + search_r + 1)))
        seg = prof[lo:hi]
        if len(seg) > 0 and float(seg.max()) > 1e-4:
            # Weighted centroid around local peak
            pk = int(np.argmax(seg))
            sub_lo = max(0, pk - 3)
            sub_hi = min(len(seg), pk + 4)
            sub = seg[sub_lo:sub_hi]
            coords = np.arange(lo + sub_lo, lo + sub_hi, dtype=np.float32)
            refined.append(float(np.sum(coords * sub) / max(1e-6, float(np.sum(sub)))))
        else:
            refined.append(approx)

    # Fit straight line x_k = a + k * refined_dx to enforce uniform PIU receptor spacing
    ks = np.arange(5, dtype=np.float32)
    slope, intercept = np.polyfit(ks, np.array(refined, dtype=np.float32), 1)
    if slope < w * 0.035 or slope > w * 0.095:
        slope = dx
        intercept = x_center - 2 * dx
    fitted = [float(intercept + k * slope) / w for k in range(5)]
    return fitted, float(slope) / w


def _match_10panel_coop_comb(total_col: np.ndarray) -> tuple[float, float, float] | None:
    """
    Search for a color-agnostic 10-panel PIU CO-OP comb across the total color activity profile.
    Returns (score, x_center_px, stride_px) or None if no valid candidate fits.
    """
    w = len(total_col)
    min_dx = max(6, int(round(w * 0.042)))
    max_dx = int(round(w * 0.092))

    kernel_w = max(5, int(round(w * 0.022)))
    if kernel_w % 2 == 0:
        kernel_w += 1
    kernel = np.ones(kernel_w, dtype=np.float32) / kernel_w
    s = np.convolve(total_col, kernel, mode="same")

    best_score = 0.0
    best_cand: tuple[float, float, float] | None = None

    for dx in range(min_dx, max_dx + 1, 1):
        half_span = int(np.ceil(4.5 * dx))
        xs = np.arange(half_span + 3, w - half_span - 3)
        if len(xs) == 0:
            continue
        lane_offsets = np.rint((np.arange(10, dtype=np.float32) - 4.5) * dx).astype(np.int32)
        val_offsets = np.rint((np.arange(9, dtype=np.float32) - 4.0) * dx).astype(np.int32)
        lanes = np.stack([s[xs + off] for off in lane_offsets], axis=0)  # (10, N)
        valleys = np.stack([s[xs + off] for off in val_offsets], axis=0)  # (9, N)
        peak_mean = lanes.mean(axis=0)
        valley_mean = valleys.mean(axis=0)
        sorted_lanes = np.sort(lanes, axis=0)
        support = 0.5 * sorted_lanes[2] + 0.5 * sorted_lanes[4]
        # Prefer centered 10-panel layouts gently to avoid latching onto edge HUD chrome
        center_bias = 1.0 - 0.18 * np.abs((xs - 0.5 * w) / (0.5 * w))
        score = (0.55 * peak_mean + 0.45 * support - 0.30 * valley_mean) * center_bias
        idx = int(np.argmax(score))
        sc = float(score[idx])
        if sc > best_score:
            best_score = sc
            best_cand = (sc, float(xs[idx]), float(dx))

    if best_cand is None or best_score <= 1e-4:
        return None
    return best_cand


def _refine_10lane_coop_x(
    x_center: float,
    dx: float,
    total_col: np.ndarray,
) -> tuple[list[float], float]:
    """Refine 10 evenly spaced lane centers from total color activity (color-agnostic)."""
    w = len(total_col)
    search_r = max(3, int(round(dx * 0.24)))
    points: list[tuple[int, float, float]] = []
    for k in range(10):
        approx = x_center + (k - 4.5) * dx
        lo = max(0, int(round(approx - search_r)))
        hi = min(w, int(round(approx + search_r + 1)))
        seg = total_col[lo:hi]
        if len(seg) > 0 and float(seg.max()) > 1e-4:
            pk = int(np.argmax(seg))
            pk_val = float(seg[pk])
            sub_lo = max(0, pk - 3)
            sub_hi = min(len(seg), pk + 4)
            sub = seg[sub_lo:sub_hi]
            coords = np.arange(lo + sub_lo, lo + sub_hi, dtype=np.float32)
            rx = float(np.sum(coords * sub) / max(1e-6, float(np.sum(sub))))
            points.append((k, rx, pk_val))
        else:
            points.append((k, approx, 0.0))

    max_pk = max((p[2] for p in points), default=0.0)
    strong = [p for p in points if max_pk > 0.0 and p[2] >= 0.20 * max_pk]
    fit_pts = strong if len(strong) >= 4 else points

    ks = np.array([p[0] for p in fit_pts], dtype=np.float32)
    xs = np.array([p[1] for p in fit_pts], dtype=np.float32)
    slope, intercept = np.polyfit(ks, xs, 1)
    if slope < dx * 0.965 or slope > dx * 1.035:
        slope = dx
        if strong:
            intercept = float(np.mean([p[1] - p[0] * dx for p in strong]))
        else:
            intercept = x_center - 4.5 * dx
    fitted = [float(intercept + k * slope) / w for k in range(10)]
    return fitted, float(slope) / w


def _measure_coop_color_stats(
    lane_x_norm: list[float],
    lane_w_norm: float,
    blue_col: np.ndarray,
    red_col: np.ndarray,
    yellow_col: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Return (non_canonical_to_canonical_ratio, per_color_totals) across 10 lanes."""
    w = len(blue_col)
    half_w = max(2, int(round(lane_w_norm * w * 0.30)))
    cols = {"blue": blue_col, "red": red_col, "yellow": yellow_col}
    canon_sum = 0.0
    off_sum = 0.0
    totals = {"blue": 0.0, "red": 0.0, "yellow": 0.0}
    for k, lx in enumerate(lane_x_norm):
        cx = int(round(lx * w))
        lo = max(0, cx - half_w)
        hi = min(w, cx + half_w + 1)
        if hi <= lo:
            continue
        canon = lane_color_name(k)
        for cname, prof in cols.items():
            val = float(prof[lo:hi].mean())
            totals[cname] += val
            if cname == canon:
                canon_sum += val
            else:
                off_sum += val
    ratio = off_sum / max(1e-6, canon_sum)
    return ratio, totals


def _build_coop_playfields(
    layout_type: LayoutType,
    all_lanes: list[float],
    avg_lw: float,
    rec_y: float,
    conf: float,
) -> list[PlayfieldLayout]:
    specs: list[tuple[str, str, ColorChannel]] = [
        ("p1", "1P", "red"),
        ("p2", "2P", "blue"),
    ]
    if layout_type == "coop_3":
        specs.append(("p3", "3P", "yellow"))
    return [
        PlayfieldLayout(
            id=pid,
            label=label,
            mode="double",
            receptor_y=round(rec_y, 4),
            lane_x=[round(x, 4) for x in all_lanes],
            lane_width=round(avg_lw, 4),
            scan_y_top=round(min(0.90, rec_y + avg_lw * 0.65), 4),
            scan_y_bottom=0.92,
            confidence=conf,
            color_channel=channel,
        )
        for pid, label, channel in specs
    ]


def _detect_receptor_y(
    median_bgr: np.ndarray,
    activity_map: np.ndarray,
    lane_x_norm: list[float],
    lane_w_norm: float,
) -> float:
    """
    Locate the vertical CENTER of the static receptor icons inside [0.07, 0.24].
    Convolving static edge + brightness with an arrow-height box kernel centers on the
    receptor icon body rather than snapping to its top or bottom border.
    """
    h, w = median_bgr.shape[:2]
    mask = np.zeros(w, dtype=bool)
    half_w = max(2, int(round(lane_w_norm * w * 0.42)))
    for lx in lane_x_norm:
        cx = int(round(lx * w))
        mask[max(0, cx - half_w) : min(w, cx + half_w + 1)] = True

    if not mask.any():
        return 0.135

    gray = cv2.cvtColor(median_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.hypot(gx, gy)

    edge_prof = edge_mag[:, mask].mean(axis=1)
    bright_prof = np.clip((gray[:, mask].mean(axis=1) - 40.0) / 180.0, 0.0, 1.0)

    # Expected receptor icon height in pixels (16:9 aspect -> arrow_h_norm ~= lane_w * 1.35)
    arrow_h_px = max(7, int(round(lane_w_norm * w * 0.85)) | 1)
    box_k = np.ones(arrow_h_px, dtype=np.float32) / arrow_h_px

    e_norm = edge_prof / max(1e-5, float(edge_prof[int(h * 0.06) : int(h * 0.26)].max()))
    receptor_mass = np.convolve(0.65 * e_norm + 0.35 * bright_prof, box_k, mode="same")

    # Also check activity onset right below the receptor icon (shifted up by 0.5 * arrow_h_px)
    act_prof = activity_map[:, mask].mean(axis=1)
    act_s = np.convolve(act_prof, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    act_center = np.zeros_like(act_s)
    half_h = arrow_h_px // 2
    for y in range(int(h * 0.07), int(h * 0.25)):
        y_bot = min(h - 1, y + half_h)
        y_top = max(0, y - half_h)
        below = float(act_s[y_bot : min(h, y_bot + arrow_h_px)].mean())
        above = float(act_s[max(0, y_top - arrow_h_px) : y_top].mean()) if y_top > 2 else 0.0
        act_center[y] = max(0.0, below - above)

    y_lo = int(round(h * 0.08))
    y_hi = int(round(h * 0.23))
    r_band = receptor_mass[y_lo:y_hi]
    a_band = act_center[y_lo:y_hi]
    r_n = r_band / max(1e-5, float(r_band.max()))
    a_n = a_band / max(1e-5, float(a_band.max()))

    combined = 0.72 * r_n + 0.28 * a_n
    best_y = y_lo + int(np.argmax(combined))
    return float(best_y) / h


def _refine_play_window_by_receptors(
    frames: list[np.ndarray],
    times: list[float],
    median_bgr: np.ndarray,
    playfields: list[PlayfieldLayout],
) -> tuple[float, float]:
    """
    Find exact [play_start_sec, play_end_sec] where the static PIU receptors are actually visible,
    excluding song-jacket intro cards and post-song result screens.
    """
    if not frames or not playfields:
        return (times[0] if times else 0.0), (times[-1] if times else 0.0)

    h, w = median_bgr.shape[:2]
    med_gray = cv2.cvtColor(median_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Build receptor-band bounding box across all detected playfields
    rec_y = float(np.mean([pf.receptor_y for pf in playfields]))
    min_x = min(pf.lane_x[0] - pf.lane_width * 0.5 for pf in playfields)
    max_x = max(pf.lane_x[-1] + pf.lane_width * 0.5 for pf in playfields)

    y0 = max(0, int(round((rec_y - 0.045) * h)))
    y1 = min(h, max(y0 + 6, int(round((rec_y + 0.045) * h))))
    x0 = max(0, int(round(min_x * w)))
    x1 = min(w, max(x0 + 10, int(round(max_x * w))))

    tmpl = med_gray[y0:y1, x0:x1]
    tmpl_c = tmpl - float(tmpl.mean())
    tmpl_norm = float(np.linalg.norm(tmpl_c))
    if tmpl_norm < 1e-3:
        return times[0], times[-1]

    corrs: list[float] = []
    for fr in frames:
        g = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        gc = g - float(g.mean())
        denom = float(np.linalg.norm(gc)) * tmpl_norm + 1e-6
        corrs.append(float(np.sum(gc * tmpl_c)) / denom)

    # First & last frames where receptor band clearly matches gameplay median (corr >= 0.42)
    start_idx = 0
    for i in range(len(corrs)):
        if corrs[i] >= 0.42 and (i + 1 >= len(corrs) or corrs[i + 1] >= 0.42):
            start_idx = i
            break
    end_idx = len(corrs) - 1
    for i in range(len(corrs) - 1, -1, -1):
        if corrs[i] >= 0.42:
            end_idx = i
            break

    if end_idx <= start_idx:
        return times[0], times[-1]
    return float(times[start_idx]), float(times[end_idx])


def detect_layout(
    video_path: Path,
    difficulty_hints: list[str] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> LayoutData:
    """
    Pass 1: Detect play window, static receptors, lane X coordinates, and layout type
    (`single_solo`, `dual_single`, `double`, `coop_2`, or `coop_3`).
    """
    hints = difficulty_hints or []
    frames, times, orig_w, orig_h, fps, duration = _sample_gameplay_frames(
        video_path, max_samples=80, progress_cb=progress_cb
    )
    start_i, end_i = _detect_play_window(frames, times)
    play_frames = frames[start_i : end_i + 1]
    play_start_sec = times[start_i]
    play_end_sec = times[end_i]

    if progress_cb:
        progress_cb(0.55, "시간 중앙값 합성 및 레인 탐지 중...")

    stack = np.stack(play_frames, axis=0)  # (N, H, W, 3)
    median_bgr = np.median(stack, axis=0).astype(np.uint8)

    # Accumulate background-subtracted PIU arrow color activity across playfield rows
    y_band_lo = int(round(NORM_H * 0.20))
    y_band_hi = int(round(NORM_H * 0.88))

    blue_acc = np.zeros((NORM_H, NORM_W), dtype=np.float32)
    red_acc = np.zeros((NORM_H, NORM_W), dtype=np.float32)
    yellow_acc = np.zeros((NORM_H, NORM_W), dtype=np.float32)
    med_f = median_bgr.astype(np.float32)

    for fr in play_frames:
        # Mask pixels that actually changed relative to static median background
        diff = np.abs(fr.astype(np.float32) - med_f).mean(axis=2)
        fg_mask = np.clip((diff - 10.0) / 22.0, 0.0, 1.0)
        cmaps = compute_hsv_color_maps(fr)
        blue_acc += cmaps["blue"] * fg_mask
        red_acc += cmaps["red"] * fg_mask
        yellow_acc += cmaps["yellow"] * fg_mask

    n_pf = float(len(play_frames))
    blue_acc /= n_pf
    red_acc /= n_pf
    yellow_acc /= n_pf
    activity_map = blue_acc + red_acc + yellow_acc

    blue_col = blue_acc[y_band_lo:y_band_hi, :].mean(axis=0)
    red_col = red_acc[y_band_lo:y_band_hi, :].mean(axis=0)
    yellow_col = yellow_acc[y_band_lo:y_band_hi, :].mean(axis=0)
    total_col = blue_col + red_col + yellow_col

    candidates = _match_5panel_comb(blue_col, red_col, yellow_col)
    coop_cand = _match_10panel_coop_comb(total_col)

    if progress_cb:
        progress_cb(0.85, "싱글 / 듀얼 싱글 / 더블 / CO-OP 모드 판별 중...")

    single_hints = [h for h in hints if h.startswith("S")]
    double_hints = [h for h in hints if h.startswith("D")]
    coop2_hint = "COOP2" in hints
    coop3_hint = "COOP3" in hints

    # Contrast-based confidence: works equally well for sparse S7 and dense S19/D21 charts
    col_bg = float(np.median(total_col)) + 1e-4

    def _peak_conf(score: float) -> float:
        ratio = score / max(1e-4, col_bg)
        return round(float(np.clip(ratio / (ratio + 1.2), 0.25, 0.99)), 3)

    # Check CO-OP first when title hints CO-OP or when 10-panel total color strongly violates canonical colors
    force_coop: LayoutType | None = "coop_3" if coop3_hint else ("coop_2" if coop2_hint else None)
    if force_coop is not None and coop_cand is not None:
        all_lanes, avg_lw = _refine_10lane_coop_x(coop_cand[1], coop_cand[2], total_col)
        rec_y = _detect_receptor_y(median_bgr, activity_map, all_lanes, avg_lw)
        conf = _peak_conf(coop_cand[0])
        playfields = _build_coop_playfields(force_coop, all_lanes, avg_lw, rec_y, conf)
        play_start_sec, play_end_sec = _refine_play_window_by_receptors(
            frames, times, median_bgr, playfields
        )
        if progress_cb:
            progress_cb(1.0, f"레이아웃 탐지 완료 ({force_coop})")
        return LayoutData(
            layout_type=force_coop,
            width=orig_w,
            height=orig_h,
            fps=round(fps, 3),
            duration_sec=round(duration, 3),
            play_start_sec=round(play_start_sec, 3),
            play_end_sec=round(play_end_sec, 3),
            playfields=playfields,
        )

    # Decide between single_solo, dual_single, double, and hintless coop_2/coop_3
    if not candidates:
        if coop_cand is not None:
            all_lanes, avg_lw = _refine_10lane_coop_x(coop_cand[1], coop_cand[2], total_col)
            cross_ratio, totals = _measure_coop_color_stats(
                all_lanes, avg_lw, blue_col, red_col, yellow_col
            )
            if cross_ratio >= 0.30:
                coop_type: LayoutType = (
                    "coop_3"
                    if totals["yellow"] >= 0.15 * max(totals["red"], totals["blue"], 1e-6)
                    else "coop_2"
                )
                rec_y = _detect_receptor_y(median_bgr, activity_map, all_lanes, avg_lw)
                playfields = _build_coop_playfields(
                    coop_type, all_lanes, avg_lw, rec_y, _peak_conf(coop_cand[0])
                )
                play_start_sec, play_end_sec = _refine_play_window_by_receptors(
                    frames, times, median_bgr, playfields
                )
                return LayoutData(
                    layout_type=coop_type,
                    width=orig_w,
                    height=orig_h,
                    fps=round(fps, 3),
                    duration_sec=round(duration, 3),
                    play_start_sec=round(play_start_sec, 3),
                    play_end_sec=round(play_end_sec, 3),
                    playfields=playfields,
                )
        # Fallback default centered single layout with low confidence
        fallback_pf = PlayfieldLayout(
            id="p1",
            label=single_hints[0] if single_hints else "P1",
            mode="single",
            receptor_y=0.14,
            lane_x=[0.38, 0.44, 0.50, 0.56, 0.62],
            lane_width=0.06,
            scan_y_top=0.18,
            scan_y_bottom=0.90,
            confidence=0.25,
        )
        return LayoutData(
            layout_type="single_solo",
            width=orig_w,
            height=orig_h,
            fps=round(fps, 3),
            duration_sec=round(duration, 3),
            play_start_sec=round(play_start_sec, 3),
            play_end_sec=round(play_end_sec, 3),
            playfields=[fallback_pf],
        )

    top1 = candidates[0]
    has_second = len(candidates) >= 2 and candidates[1][0] >= top1[0] * 0.35

    layout_type: LayoutType
    playfields: list[PlayfieldLayout] = []

    if has_second:
        # Sort the two 5-panel groups left-to-right (P1 left, P2 right)
        g_left, g_right = sorted(candidates[:2], key=lambda c: c[1])
        lx_left, lw_left = _refine_5lane_x(g_left[1], g_left[2], blue_col, red_col, yellow_col)
        lx_right, lw_right = _refine_5lane_x(g_right[1], g_right[2], blue_col, red_col, yellow_col)
        avg_lw = 0.5 * (lw_left + lw_right)
        center_gap = lx_right[0] - lx_left[-1]  # distance between P1 lane 4 and P2 lane 0

        # Distinguish dual_single (wide center gap >= 1.30 * lane_width) vs double (~1.0 * lane_width)
        is_double = center_gap < avg_lw * 1.30
        # Title tiebreaker near boundary (1.15..1.75)
        if avg_lw * 1.15 <= center_gap <= avg_lw * 1.75:
            if double_hints and not single_hints:
                is_double = True
            elif len(single_hints) >= 2 and not double_hints:
                is_double = False

        if is_double:
            # Fit a unified 10-lane uniform spacing across P1+P2 so center lanes (4, 5)
            # cannot drift inward due to bright receptor hit explosions in the center.
            raw_10 = np.array(lx_left + lx_right, dtype=np.float32)
            ks10 = np.arange(10, dtype=np.float32)
            slope10, intercept10 = np.polyfit(ks10, raw_10, 1)
            all_lanes = [float(intercept10 + k * slope10) for k in range(10)]
            avg_lw = float(slope10)
            cross_ratio, totals = _measure_coop_color_stats(
                all_lanes, avg_lw, blue_col, red_col, yellow_col
            )
            conf = _peak_conf(0.5 * (g_left[0] + g_right[0]))
            if cross_ratio >= 0.30 and not double_hints:
                layout_type = (
                    "coop_3"
                    if totals["yellow"] >= 0.15 * max(totals["red"], totals["blue"], 1e-6)
                    else "coop_2"
                )
                if coop_cand is not None:
                    all_lanes, avg_lw = _refine_10lane_coop_x(
                        coop_cand[1], coop_cand[2], total_col
                    )
                    conf = _peak_conf(coop_cand[0])
                rec_y = _detect_receptor_y(median_bgr, activity_map, all_lanes, avg_lw)
                playfields = _build_coop_playfields(layout_type, all_lanes, avg_lw, rec_y, conf)
            else:
                layout_type = "double"
                rec_y = _detect_receptor_y(median_bgr, activity_map, all_lanes, avg_lw)
                playfields.append(
                    PlayfieldLayout(
                        id="double",
                        label=double_hints[0] if double_hints else "DOUBLE",
                        mode="double",
                        receptor_y=round(rec_y, 4),
                        lane_x=[round(x, 4) for x in all_lanes],
                        lane_width=round(avg_lw, 4),
                        scan_y_top=round(min(0.90, rec_y + avg_lw * 0.65), 4),
                        scan_y_bottom=0.92,
                        confidence=conf,
                    )
                )
        else:
            # Guard against mismatched bogus 5-panel groups on hintless CO-OPx2 (zero yellow)
            used_coop_fallback = False
            if (
                not single_hints
                and not double_hints
                and coop_cand is not None
                and max(lw_left, lw_right) > 1.22 * max(1e-6, min(lw_left, lw_right))
            ):
                all_lanes_c, avg_lw_c = _refine_10lane_coop_x(
                    coop_cand[1], coop_cand[2], total_col
                )
                cross_ratio, totals = _measure_coop_color_stats(
                    all_lanes_c, avg_lw_c, blue_col, red_col, yellow_col
                )
                if cross_ratio >= 0.35:
                    layout_type = (
                        "coop_3"
                        if totals["yellow"] >= 0.15 * max(totals["red"], totals["blue"], 1e-6)
                        else "coop_2"
                    )
                    rec_y = _detect_receptor_y(median_bgr, activity_map, all_lanes_c, avg_lw_c)
                    playfields = _build_coop_playfields(
                        layout_type, all_lanes_c, avg_lw_c, rec_y, _peak_conf(coop_cand[0])
                    )
                    used_coop_fallback = True

            if not used_coop_fallback:
                layout_type = "dual_single"
                rec_y_l = _detect_receptor_y(median_bgr, activity_map, lx_left, lw_left)
                rec_y_r = _detect_receptor_y(median_bgr, activity_map, lx_right, lw_right)
                rec_y = 0.5 * (rec_y_l + rec_y_r) if abs(rec_y_l - rec_y_r) < 0.04 else rec_y_l
                lbl_p1 = single_hints[0] if len(single_hints) >= 1 else "P1"
                lbl_p2 = single_hints[1] if len(single_hints) >= 2 else "P2"
                playfields.append(
                    PlayfieldLayout(
                        id="p1",
                        label=lbl_p1,
                        mode="single",
                        receptor_y=round(rec_y_l if abs(rec_y_l - rec_y_r) >= 0.04 else rec_y, 4),
                        lane_x=[round(x, 4) for x in lx_left],
                        lane_width=round(lw_left, 4),
                        scan_y_top=round(min(0.90, rec_y + lw_left * 0.65), 4),
                        scan_y_bottom=0.92,
                        confidence=_peak_conf(g_left[0]),
                    )
                )
                playfields.append(
                    PlayfieldLayout(
                        id="p2",
                        label=lbl_p2,
                        mode="single",
                        receptor_y=round(rec_y_r if abs(rec_y_l - rec_y_r) >= 0.04 else rec_y, 4),
                        lane_x=[round(x, 4) for x in lx_right],
                        lane_width=round(lw_right, 4),
                        scan_y_top=round(min(0.90, rec_y + lw_right * 0.65), 4),
                        scan_y_bottom=0.92,
                        confidence=_peak_conf(g_right[0]),
                    )
                )
    else:
        # Hintless CO-OPx2/x3 may only match 1 weak canonical 5-panel group (e.g. zero yellow in CO-OPx2)
        if coop_cand is not None and not single_hints and not double_hints:
            all_lanes_c, avg_lw_c = _refine_10lane_coop_x(coop_cand[1], coop_cand[2], total_col)
            cross_ratio, totals = _measure_coop_color_stats(
                all_lanes_c, avg_lw_c, blue_col, red_col, yellow_col
            )
            if cross_ratio >= 0.30 and coop_cand[0] >= top1[0] * 0.60:
                layout_type = (
                    "coop_3"
                    if totals["yellow"] >= 0.15 * max(totals["red"], totals["blue"], 1e-6)
                    else "coop_2"
                )
                rec_y = _detect_receptor_y(median_bgr, activity_map, all_lanes_c, avg_lw_c)
                playfields = _build_coop_playfields(
                    layout_type, all_lanes_c, avg_lw_c, rec_y, _peak_conf(coop_cand[0])
                )
            else:
                layout_type = "single_solo"
                lx, lw = _refine_5lane_x(top1[1], top1[2], blue_col, red_col, yellow_col)
                rec_y = _detect_receptor_y(median_bgr, activity_map, lx, lw)
                playfields.append(
                    PlayfieldLayout(
                        id="p1",
                        label=single_hints[0] if single_hints else "P1",
                        mode="single",
                        receptor_y=round(rec_y, 4),
                        lane_x=[round(x, 4) for x in lx],
                        lane_width=round(lw, 4),
                        scan_y_top=round(min(0.90, rec_y + lw * 0.65), 4),
                        scan_y_bottom=0.92,
                        confidence=_peak_conf(top1[0]),
                    )
                )
        else:
            layout_type = "single_solo"
            lx, lw = _refine_5lane_x(top1[1], top1[2], blue_col, red_col, yellow_col)
            rec_y = _detect_receptor_y(median_bgr, activity_map, lx, lw)
            playfields.append(
                PlayfieldLayout(
                    id="p1",
                    label=single_hints[0] if single_hints else "P1",
                    mode="single",
                    receptor_y=round(rec_y, 4),
                    lane_x=[round(x, 4) for x in lx],
                    lane_width=round(lw, 4),
                    scan_y_top=round(min(0.90, rec_y + lw * 0.65), 4),
                    scan_y_bottom=0.92,
                    confidence=_peak_conf(top1[0]),
                )
            )

    # Refine play_start_sec / play_end_sec using actual receptor visibility (filters jacket intros!)
    play_start_sec, play_end_sec = _refine_play_window_by_receptors(
        frames, times, median_bgr, playfields
    )

    if progress_cb:
        progress_cb(1.0, f"레이아웃 탐지 완료 ({layout_type})")

    return LayoutData(
        layout_type=layout_type,
        width=orig_w,
        height=orig_h,
        fps=round(fps, 3),
        duration_sec=round(duration, 3),
        play_start_sec=round(play_start_sec, 3),
        play_end_sec=round(play_end_sec, 3),
        playfields=playfields,
    )
