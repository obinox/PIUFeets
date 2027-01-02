from __future__ import annotations

import base64
import math

import numpy as np

from piufeets.models import (
    ChartData,
    ChartNote,
    LayoutData,
    ScrollSegment,
    SimfileChartRef,
    SyncTrace,
    SyncTracePlayfield,
)
from piufeets.simfiles.parser import ParsedSscChart

SYNC_SAMPLE_HZ = 100.0
MIN_Z_SCORE = 4.0
MIN_PEAK_RATIO = 1.25


def _encode_onsets(arr: np.ndarray) -> str:
    """Encode (n_lanes, n_samples) float32 array in [0, 1] as base64 uint8."""
    clipped = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    return base64.b64encode(clipped.tobytes(order="C")).decode("ascii")


def _decode_onsets(pf_trace: SyncTracePlayfield) -> np.ndarray:
    raw = base64.b64decode(pf_trace.onsets_b64)
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 255.0
    expected = pf_trace.n_lanes * pf_trace.n_samples
    if arr.size < expected:
        arr = np.pad(arr, (0, expected - arr.size))
    return arr[:expected].reshape((pf_trace.n_lanes, pf_trace.n_samples))


def _gaussian_kernel(sigma_bins: float) -> np.ndarray:
    half = max(1, int(round(sigma_bins * 3.0)))
    xs = np.arange(-half, half + 1, dtype=np.float32)
    k = np.exp(-0.5 * (xs / max(0.5, sigma_bins)) ** 2)
    return k / max(1e-6, float(k.sum()))


def _resample_1d_linear(src: np.ndarray, src_fps: float, n_out: int, out_hz: float) -> np.ndarray:
    if src.shape[0] == 0 or n_out <= 0:
        return np.zeros((n_out,), dtype=np.float32)
    t_out = np.arange(n_out, dtype=np.float64) / out_hz
    t_src = t_out * src_fps
    idx0 = np.clip(np.floor(t_src).astype(np.int64), 0, src.shape[0] - 1)
    idx1 = np.clip(idx0 + 1, 0, src.shape[0] - 1)
    frac = (t_src - idx0).astype(np.float32)
    return src[idx0] * (1.0 - frac) + src[idx1] * frac


def _sample_velocity_curve(
    v_arr: np.ndarray,
    fps: float,
    span_y: float,
    strip_h: int,
    step_sec: float = 0.25,
) -> tuple[list[float], list[float], float]:
    n_frames = v_arr.shape[0]
    if n_frames == 0:
        return [], [], 0.72
    scale = fps * span_y / max(1, strip_h)
    hop = max(1, int(round(fps * step_sec)))
    times: list[float] = []
    vals: list[float] = []
    for f in range(0, n_frames, hop):
        times.append(round(f / fps, 3))
        vals.append(round(float(v_arr[f]) * scale, 4))
    med = float(np.median(vals)) if vals else 0.72
    return times, vals, round(max(0.25, min(2.60, med)), 4)


def build_sync_trace_from_strips(
    video_id: str,
    strips_by_pf: dict[str, np.ndarray],
    receptor_by_pf: dict[str, np.ndarray],
    vel_by_pf: dict[str, np.ndarray],
    fps: float,
    layout: LayoutData,
) -> SyncTrace:
    """Build lightweight 100Hz per-lane onset traces from already-decoded spacetime strips."""
    out_pfs: dict[str, SyncTracePlayfield] = {}
    max_dur = float(layout.duration_sec or 0.0)
    for pf in layout.playfields:
        strips = strips_by_pf.get(pf.id)
        if strips is None or strips.shape[0] < 4:
            continue
        n_frames, n_lanes, strip_h = strips.shape
        dur = max(max_dur, n_frames / fps)
        max_dur = max(max_dur, dur)
        n_out = max(10, int(math.ceil(dur * SYNC_SAMPLE_HZ)))

        # Near-receptor color arrival onset (rows 0..18 right under receptor center)
        top_band = strips[:, :, : min(strip_h, 18)].max(axis=2)  # (T, L)
        rec = receptor_by_pf.get(pf.id)
        if rec is None or rec.shape[0] != n_frames:
            rec = np.zeros((n_frames, n_lanes), dtype=np.float32)

        onsets = np.zeros((n_lanes, n_out), dtype=np.float32)
        for lane in range(n_lanes):
            sig_c = top_band[:, lane]
            bg_c = float(np.percentile(sig_c, 20))
            fg_c = np.maximum(0.0, sig_c - bg_c)
            dc = np.zeros_like(fg_c)
            dc[1:] = np.maximum(0.0, fg_c[1:] - fg_c[:-1])

            sig_r = rec[:, lane]
            bg_r = float(np.percentile(sig_r, 20))
            fg_r = np.maximum(0.0, sig_r - bg_r)
            dr = np.zeros_like(fg_r)
            dr[1:] = np.maximum(0.0, fg_r[1:] - fg_r[:-1])

            # Normalize each component per lane so receptor flashes and arrow arrivals contribute evenly
            p_c = float(np.percentile(dc, 99.5)) if dc.size else 0.0
            p_r = float(np.percentile(dr, 99.5)) if dr.size else 0.0
            c_n = np.clip(dc / p_c, 0.0, 1.5) if p_c > 1e-4 else np.zeros_like(dc)
            r_n = np.clip(dr / p_r, 0.0, 1.5) if p_r > 1e-4 else np.zeros_like(dr)
            combined = np.clip(0.65 * c_n + 0.35 * r_n, 0.0, 1.0)
            onsets[lane] = _resample_1d_linear(combined, fps, n_out, SYNC_SAMPLE_HZ)

        v_arr = vel_by_pf.get(pf.id, np.empty(0, dtype=np.float32))
        span_y = max(0.05, pf.scan_y_bottom - pf.receptor_y)
        vel_t, vel_v, med_vy = _sample_velocity_curve(v_arr, fps, span_y, strip_h)

        out_pfs[pf.id] = SyncTracePlayfield(
            playfield_id=pf.id,
            n_lanes=n_lanes,
            n_samples=n_out,
            sample_hz=SYNC_SAMPLE_HZ,
            t_start_sec=0.0,
            onsets_b64=_encode_onsets(onsets),
            vel_times=vel_t,
            vel_norm_vy=vel_v,
            median_vy=med_vy,
        )

    return SyncTrace(
        video_id=video_id,
        duration_sec=round(max_dur, 4),
        sample_hz=SYNC_SAMPLE_HZ,
        playfields=out_pfs,
    )


def build_sync_trace_from_charts(
    video_id: str,
    charts: dict[str, ChartData],
    layout: LayoutData,
) -> SyncTrace:
    """
    Fallback SyncTrace builder from already-cached vision charts (allows applying .ssc
    to previously cached YouTube videos that no longer keep video.mp4 on disk).
    """
    dur = float(layout.duration_sec or 0.0)
    for ch in charts.values():
        if ch.notes:
            dur = max(dur, max((n.end_sec or n.time_sec) for n in ch.notes) + 2.0)
    n_out = max(100, int(math.ceil(dur * SYNC_SAMPLE_HZ)))
    kern = _gaussian_kernel(1.6)
    out_pfs: dict[str, SyncTracePlayfield] = {}

    for pf in layout.playfields:
        ch = charts.get(pf.id)
        if ch is None:
            continue
        n_lanes = len(pf.lane_x)
        onsets = np.zeros((n_lanes, n_out), dtype=np.float32)
        for n in ch.notes:
            idx = int(round(n.time_sec * SYNC_SAMPLE_HZ))
            if 0 <= idx < n_out and 0 <= n.lane < n_lanes:
                onsets[n.lane, idx] = 1.0
        for lane in range(n_lanes):
            if onsets[lane].any():
                onsets[lane] = np.clip(np.convolve(onsets[lane], kern, mode="same") * 3.0, 0.0, 1.0)

        vel_t: list[float] = []
        vel_v: list[float] = []
        for seg in ch.scroll_segments:
            t_mid = 0.5 * (seg.start_sec + seg.end_sec)
            vel_t.append(round(t_mid, 3))
            vel_v.append(round(seg.norm_vy_per_sec, 4))
        med_vy = float(np.median(vel_v)) if vel_v else 0.72
        out_pfs[pf.id] = SyncTracePlayfield(
            playfield_id=pf.id,
            n_lanes=n_lanes,
            n_samples=n_out,
            sample_hz=SYNC_SAMPLE_HZ,
            t_start_sec=0.0,
            onsets_b64=_encode_onsets(onsets),
            vel_times=vel_t,
            vel_norm_vy=vel_v,
            median_vy=round(max(0.25, min(2.60, med_vy)), 4),
        )

    return SyncTrace(
        video_id=video_id,
        duration_sec=round(dur, 4),
        sample_hz=SYNC_SAMPLE_HZ,
        playfields=out_pfs,
    )


def _norm_rate_at(rel_segments: list[tuple[float, float, float]], t_ssc: float) -> float:
    for s0, s1, rate in rel_segments:
        if s0 <= t_ssc < s1:
            return rate
    return rel_segments[-1][2] if rel_segments else 1.0


def _compute_alignment(
    notes: list[ChartNote],
    trace_onsets: np.ndarray,
    sample_hz: float,
) -> tuple[float, float, float]:
    """
    2-stage FFT linear cross-correlation returning (delta_t_sec, z_score, peak_ratio).
    delta_t = t_video - t_ssc.
    """
    n_lanes, n_vid = trace_onsets.shape
    if not notes or n_vid < 20:
        return 0.0, 0.0, 0.0

    max_note_t = max(n.time_sec for n in notes)
    n_ssc = max(10, int(math.ceil((max_note_t + 0.5) * sample_hz)))
    ssc_imp = np.zeros((n_lanes, n_ssc), dtype=np.float32)
    for n in notes:
        if 0 <= n.lane < n_lanes:
            idx = int(round(n.time_sec * sample_hz))
            if 0 <= idx < n_ssc:
                ssc_imp[n.lane, idx] += 1.0

    kern = _gaussian_kernel(2.0)  # 20ms sigma
    for lane in range(n_lanes):
        if ssc_imp[lane].any():
            ssc_imp[lane] = np.convolve(ssc_imp[lane], kern, mode="same")

    # Zero-pad for full linear cross-correlation: corr[k] = sum_t video[t] * ssc[t - lag]
    fft_len = 1 << int(math.ceil(math.log2(n_vid + n_ssc)))
    corr_sum = np.zeros(fft_len, dtype=np.float64)
    for lane in range(n_lanes):
        v = trace_onsets[lane]
        s = ssc_imp[lane]
        if float(s.max()) <= 1e-6 or float(v.max()) <= 1e-6:
            continue
        fv = np.fft.rfft(v - float(v.mean()), n=fft_len)
        fs = np.fft.rfft(s, n=fft_len)
        corr_sum += np.fft.irfft(fv * np.conj(fs), n=fft_len)

    # Restrict lag search to plausible video offsets: [-10s, n_vid - 1s]
    min_lag = -int(round(10.0 * sample_hz))
    max_lag = max(1, n_vid - int(round(1.0 * sample_hz)))
    lags = np.arange(min_lag, max_lag + 1, dtype=np.int64)
    idx = np.mod(lags, fft_len)
    vals = corr_sum[idx]

    best_i = int(np.argmax(vals))
    best_val = float(vals[best_i])
    mean_v = float(vals.mean())
    std_v = float(vals.std()) + 1e-9
    z_score = (best_val - mean_v) / std_v

    # Second-best peak outside ±0.5s window
    excl = int(round(0.5 * sample_hz))
    masked = vals.copy()
    masked[max(0, best_i - excl) : min(vals.size, best_i + excl + 1)] = -1e18
    second_val = float(masked.max()) if masked.size > 2 * excl else mean_v
    denom = max(1e-6, second_val - mean_v)
    peak_ratio = (best_val - mean_v) / denom if denom > 0 else (99.0 if best_val > mean_v else 0.0)

    # 3-point parabolic refinement for sub-bin (<5ms) accuracy
    best_lag = float(lags[best_i])
    if 0 < best_i < vals.size - 1:
        yl, yc, yr = float(vals[best_i - 1]), float(vals[best_i]), float(vals[best_i + 1])
        dp = yl - 2.0 * yc + yr
        if abs(dp) > 1e-9:
            best_lag += float(np.clip(0.5 * (yl - yr) / dp, -0.5, 0.5))

    return best_lag / sample_hz, round(z_score, 2), round(peak_ratio, 2)


def _estimate_base_vy(
    rel_segments: list[tuple[float, float, float]],
    delta_t: float,
    trace_pf: SyncTracePlayfield,
) -> float:
    ratios: list[float] = []
    for vt, vv in zip(trace_pf.vel_times, trace_pf.vel_norm_vy):
        if vv <= 0.15 or vv >= 3.0:
            continue
        t_ssc = vt - delta_t
        if t_ssc < 0.0:
            continue
        nr = _norm_rate_at(rel_segments, t_ssc)
        if nr >= 0.25:
            ratios.append(vv / nr)
    if len(ratios) >= 4:
        med = float(np.median(ratios))
        return round(max(0.25, min(2.60, med)), 4)
    return round(max(0.25, min(2.60, trace_pf.median_vy)), 4)


def _synthesize_scroll_segments(
    rel_segments: list[tuple[float, float, float]],
    delta_t: float,
    base_vy: float,
    speed_scale: float,
    duration_sec: float,
) -> list[ScrollSegment]:
    scale = max(0.10, base_vy * speed_scale)
    end_lim = max(duration_sec + 2.0, 10.0)
    out: list[ScrollSegment] = []
    for s0, s1, nr in rel_segments:
        v0 = s0 + delta_t
        v1 = s1 + delta_t
        if v1 <= 0.0:
            continue
        v0 = max(0.0, v0)
        v1 = min(end_lim, v1)
        if v1 <= v0 + 1e-4:
            continue
        out.append(
            ScrollSegment(
                start_sec=round(v0, 4),
                end_sec=round(v1, 4),
                norm_vy_per_sec=round(max(0.0, nr * scale), 4),
            )
        )
    if not out:
        return [ScrollSegment(start_sec=0.0, end_sec=end_lim, norm_vy_per_sec=round(scale, 4))]
    if out[0].start_sec > 0.0:
        out.insert(0, ScrollSegment(start_sec=0.0, end_sec=out[0].start_sec, norm_vy_per_sec=out[0].norm_vy_per_sec))
    return out


def align_ssc_to_trace(
    parsed_chart: ParsedSscChart,
    trace_pf: SyncTracePlayfield,
    duration_sec: float,
    video_id: str,
    song_meta: dict,
    chart_index: int,
    pf_specs: list[tuple[str, str, str]],  # list of (pf_id, label, mode)
    player_keys: list[str],  # matching parsed_chart.notes_by_player keys
    speed_scale: float = 1.0,
    strict: bool = True,
    extra_trace_pfs: list[SyncTracePlayfield] | None = None,
    forced_delta_t: float | None = None,
) -> tuple[dict[str, ChartData] | None, dict]:
    """Align parsed .ssc chart notes to 100Hz onset trace and synthesize exact ScrollSegments."""
    # Pool onset traces across CO-OP color channels when provided
    base_onsets = _decode_onsets(trace_pf)
    if extra_trace_pfs:
        acc = base_onsets.copy()
        cnt = 1
        for epf in extra_trace_pfs:
            if epf.n_lanes == trace_pf.n_lanes and epf.n_samples == trace_pf.n_samples:
                acc = np.maximum(acc, _decode_onsets(epf))
                cnt += 1
        trace_onsets = acc
    else:
        trace_onsets = base_onsets

    all_notes = [n for pk in player_keys for n in parsed_chart.notes_by_player.get(pk, [])]
    if not all_notes:
        return None, {"ok": False, "z_score": 0.0, "peak_ratio": 0.0, "reason": "empty_notes"}

    if forced_delta_t is not None:
        delta_t, z_score, peak_ratio = forced_delta_t, 9.9, 9.9
    else:
        delta_t, z_score, peak_ratio = _compute_alignment(all_notes, trace_onsets, trace_pf.sample_hz)

    confident = (z_score >= MIN_Z_SCORE and peak_ratio >= MIN_PEAK_RATIO)
    if strict and not confident:
        return None, {
            "ok": False,
            "delta_t": round(delta_t, 4),
            "z_score": z_score,
            "peak_ratio": peak_ratio,
            "reason": "low_confidence",
        }

    base_vy = _estimate_base_vy(parsed_chart.rel_scroll_segments, delta_t, trace_pf)
    scroll_segs = _synthesize_scroll_segments(
        parsed_chart.rel_scroll_segments,
        delta_t=delta_t,
        base_vy=base_vy,
        speed_scale=speed_scale,
        duration_sec=duration_sec,
    )

    ref = SimfileChartRef(
        song_id=str(song_meta.get("id", "")),
        path=str(song_meta.get("path", "")),
        title=str(song_meta.get("title", parsed_chart.title)),
        chart_index=chart_index,
        chart_desc=parsed_chart.desc,
        sync_offset_sec=round(delta_t, 4),
        base_vy=base_vy,
        speed_scale=round(speed_scale, 3),
        sync_confidence=z_score,
    )

    charts_out: dict[str, ChartData] = {}
    for (pf_id, label, mode), pk in zip(pf_specs, player_keys):
        shifted: list[ChartNote] = []
        for n in parsed_chart.notes_by_player.get(pk, []):
            nt = n.time_sec + delta_t
            if nt < -0.05:
                continue
            nt = max(0.0, nt)
            ne = round(max(nt + 0.04, n.end_sec + delta_t), 4) if n.end_sec is not None else None
            shifted.append(
                ChartNote(
                    id=f"{pf_id}_{n.id}",
                    lane=n.lane,
                    time_sec=round(nt, 4),
                    end_sec=ne,
                    kind=n.kind,
                    confidence=1.0,
                    source="simfile",
                )
            )
        charts_out[pf_id] = ChartData(
            video_id=video_id,
            playfield_id=pf_id,
            label=label,
            mode=mode,  # type: ignore[arg-type]
            scroll_segments=scroll_segs,
            notes=shifted,
            chart_source="simfile",
            simfile_ref=ref,
        )

    return charts_out, {
        "ok": True,
        "confident": confident,
        "delta_t": round(delta_t, 4),
        "z_score": z_score,
        "peak_ratio": peak_ratio,
        "base_vy": base_vy,
    }


def sync_simfile_for_layout(
    ssc_text: str,
    song_meta: dict,
    chart_assignments: dict[str, int],
    layout: LayoutData,
    trace: SyncTrace,
    video_id: str,
    speed_scale: float = 1.0,
    strict: bool = True,
) -> tuple[dict[str, ChartData] | None, dict]:
    """Align one or more .ssc charts onto all playfields in layout using SyncTrace."""
    from piufeets.simfiles.parser import parse_ssc_chart

    is_coop = layout.layout_type in ("coop_2", "coop_3")
    if is_coop:
        ch_idx = chart_assignments.get("coop")
        if ch_idx is None:
            ch_idx = next(iter(chart_assignments.values()), None)
        if ch_idx is None:
            return None, {"ok": False, "reason": "missing_chart_index"}
        parsed = parse_ssc_chart(ssc_text, ch_idx)
        pf_traces = [trace.playfields[pf.id] for pf in layout.playfields if pf.id in trace.playfields]
        if not pf_traces:
            return None, {"ok": False, "reason": "missing_trace"}
        pf_specs = [(pf.id, pf.label, pf.mode) for pf in layout.playfields]
        p_keys = sorted(parsed.notes_by_player.keys())
        if len(p_keys) < len(pf_specs):
            # Pad gracefully if a 2P/3P chart had fewer distinct color tokens
            while len(p_keys) < len(pf_specs):
                p_keys.append(p_keys[-1] if p_keys else "p1")
        return align_ssc_to_trace(
            parsed_chart=parsed,
            trace_pf=pf_traces[0],
            duration_sec=layout.duration_sec or trace.duration_sec,
            video_id=video_id,
            song_meta=song_meta,
            chart_index=ch_idx,
            pf_specs=pf_specs,
            player_keys=p_keys[: len(pf_specs)],
            speed_scale=speed_scale,
            strict=strict,
            extra_trace_pfs=pf_traces[1:],
        )

    # Single / dual_single / double
    charts_out: dict[str, ChartData] = {}
    infos: dict[str, dict] = {}
    fallback_delta: float | None = None
    for pf in layout.playfields:
        ch_idx = chart_assignments.get(pf.id)
        if ch_idx is None and len(layout.playfields) == 1:
            ch_idx = next(iter(chart_assignments.values()), None)
        if ch_idx is None:
            return None, {"ok": False, "reason": f"missing_chart_for_{pf.id}"}
        trace_pf = trace.playfields.get(pf.id)
        if trace_pf is None:
            return None, {"ok": False, "reason": f"missing_trace_for_{pf.id}"}
        parsed = parse_ssc_chart(ssc_text, ch_idx)
        pk = next(iter(parsed.notes_by_player.keys()), "main")
        res, info = align_ssc_to_trace(
            parsed_chart=parsed,
            trace_pf=trace_pf,
            duration_sec=layout.duration_sec or trace.duration_sec,
            video_id=video_id,
            song_meta=song_meta,
            chart_index=ch_idx,
            pf_specs=[(pf.id, pf.label, pf.mode)],
            player_keys=[pk],
            speed_scale=speed_scale,
            strict=strict,
        )
        # Dual-single safety: if one side has weak correlation but the other side succeeded, reuse shared delta_t
        if res is None and fallback_delta is not None and not strict:
            res, info = align_ssc_to_trace(
                parsed_chart=parsed,
                trace_pf=trace_pf,
                duration_sec=layout.duration_sec or trace.duration_sec,
                video_id=video_id,
                song_meta=song_meta,
                chart_index=ch_idx,
                pf_specs=[(pf.id, pf.label, pf.mode)],
                player_keys=[pk],
                speed_scale=speed_scale,
                strict=False,
                forced_delta_t=fallback_delta,
            )
        if res is None:
            return None, {"ok": False, "failed_pf": pf.id, **info}
        if info.get("confident") and fallback_delta is None:
            fallback_delta = float(info["delta_t"])
        charts_out.update(res)
        infos[pf.id] = info

    # Cross-check dual_single deltas: if one side is far off with lower confidence, align both to the stronger peak
    if len(infos) == 2:
        k0, k1 = list(infos.keys())
        if abs(infos[k0]["delta_t"] - infos[k1]["delta_t"]) > 0.25:
            strong, weak = (k0, k1) if infos[k0]["z_score"] >= infos[k1]["z_score"] else (k1, k0)
            if infos[strong]["z_score"] >= MIN_Z_SCORE:
                pf_w = next(p for p in layout.playfields if p.id == weak)
                ch_idx_w = chart_assignments[weak]
                parsed_w = parse_ssc_chart(ssc_text, ch_idx_w)
                pk_w = next(iter(parsed_w.notes_by_player.keys()), "main")
                res_w, info_w = align_ssc_to_trace(
                    parsed_chart=parsed_w,
                    trace_pf=trace.playfields[weak],
                    duration_sec=layout.duration_sec or trace.duration_sec,
                    video_id=video_id,
                    song_meta=song_meta,
                    chart_index=ch_idx_w,
                    pf_specs=[(pf_w.id, pf_w.label, pf_w.mode)],
                    player_keys=[pk_w],
                    speed_scale=speed_scale,
                    strict=False,
                    forced_delta_t=float(infos[strong]["delta_t"]),
                )
                if res_w is not None:
                    charts_out.update(res_w)
                    infos[weak] = info_w

    return charts_out, {"ok": True, "playfields": infos}
