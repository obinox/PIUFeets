from __future__ import annotations

from pathlib import Path
from typing import Callable

from piufeets.models import ChartData, LayoutData
from piufeets.vision.layout_detector import detect_layout
from piufeets.vision.note_extractor import extract_all_charts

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
