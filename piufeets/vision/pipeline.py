from __future__ import annotations

from pathlib import Path
from typing import Callable

from piufeets.models import ChartData, LayoutData, SyncTrace
from piufeets.vision.layout_detector import detect_layout
from piufeets.vision.note_extractor import (
    extract_all_charts,
    extract_charts_from_strips,
    extract_strips_and_velocities,
)

StageProgressCallback = Callable[[str, float, str], None]


def analyze_video(
    video_path: Path,
    video_id: str,
    difficulty_hints: list[str] | None = None,
    override_layout: LayoutData | None = None,
    progress_cb: StageProgressCallback | None = None,
) -> tuple[LayoutData, dict[str, ChartData]]:
    """Run full offline Vision pipeline (Pass 1 layout detection + Pass 2-3 note extraction)."""
    if override_layout is not None:
        layout = override_layout
    else:
        layout = detect_layout(
            video_path=video_path,
            difficulty_hints=difficulty_hints,
            progress_cb=(
                (lambda p, msg: progress_cb("layout", p, msg)) if progress_cb else None
            ),
        )

    charts = extract_all_charts(
        video_path=video_path,
        video_id=video_id,
        layout=layout,
        progress_cb=(
            (lambda p, msg: progress_cb("extract", p, msg)) if progress_cb else None
        ),
    )
    return layout, charts


def analyze_video_hybrid(
    video_path: Path,
    video_id: str,
    title: str = "",
    difficulty_hints: list[str] | None = None,
    override_layout: LayoutData | None = None,
    source_mode: str = "auto",
    progress_cb: StageProgressCallback | None = None,
) -> tuple[LayoutData, dict[str, ChartData], SyncTrace]:
    """
    Hybrid pipeline:
      1) Detect layout (or use override_layout)
      2) Single video decode collecting spacetime strips, receptor flashes, and velocities
      3) Build lightweight 100Hz SyncTrace
      4) If source_mode == "auto", attempt PIU-Simfiles auto-match + FFT cross-correlation sync
      5) On match miss / low confidence / source_mode == "vision", run vision extraction on the
         already-decoded strips (zero extra video decode).
    """
    from piufeets.simfiles.catalog import get_simfiles_dir, load_local_index, match_video_to_simfile
    from piufeets.simfiles.sync import build_sync_trace_from_strips, sync_simfile_for_layout

    if override_layout is not None:
        layout = override_layout
    else:
        layout = detect_layout(
            video_path=video_path,
            difficulty_hints=difficulty_hints,
            progress_cb=(
                (lambda p, msg: progress_cb("layout", p, msg)) if progress_cb else None
            ),
        )

    extract_cb = (lambda p, msg: progress_cb("extract", p, msg)) if progress_cb else None
    strips_by_pf, receptor_by_pf, vel_by_pf, fps, shared_velocity = extract_strips_and_velocities(
        video_path, layout, progress_cb=extract_cb
    )
    sync_trace = build_sync_trace_from_strips(
        video_id=video_id,
        strips_by_pf=strips_by_pf,
        receptor_by_pf=receptor_by_pf,
        vel_by_pf=vel_by_pf,
        fps=fps,
        layout=layout,
    )

    if source_mode == "auto" and title:
        index = load_local_index()
        match = match_video_to_simfile(index, title, difficulty_hints=difficulty_hints, layout=layout)
        if match is not None:
            ssc_path = get_simfiles_dir() / match.song["path"]
            if ssc_path.exists():
                if progress_cb:
                    progress_cb("extract", 0.72, f"SSC 채보 매칭됨 ({match.song['title']}) — 싱크 정렬 중...")
                ssc_text = ssc_path.read_text(encoding="utf-8", errors="replace")
                synced_charts, sync_info = sync_simfile_for_layout(
                    ssc_text=ssc_text,
                    song_meta=match.song,
                    chart_assignments=match.chart_assignments,
                    layout=layout,
                    trace=sync_trace,
                    video_id=video_id,
                    speed_scale=1.0,
                    strict=True,
                )
                if synced_charts is not None:
                    if progress_cb:
                        progress_cb("extract", 1.0, f"SSC 채보 자동 싱크 완료 ({match.song['title']})")
                    return layout, synced_charts, sync_trace
                if progress_cb:
                    progress_cb("extract", 0.74, f"SSC 싱크 신뢰도 낮음({sync_info.get('z_score', 0):.1f}) — 비전 추출로 전환...")

    charts = extract_charts_from_strips(
        strips_by_pf=strips_by_pf,
        receptor_by_pf=receptor_by_pf,
        fps=fps,
        video_id=video_id,
        layout=layout,
        shared_velocity=shared_velocity,
        vel_by_pf=vel_by_pf,
        progress_cb=extract_cb,
    )
    return layout, charts, sync_trace
