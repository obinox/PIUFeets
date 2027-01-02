from __future__ import annotations

import json
import re
from pathlib import Path

from piufeets.models import ChartData, FootSide, LayoutData, SyncTrace, VideoMeta

_PREFIX_TAG_RE = re.compile(r"^\s*\[[^\]]+\]\s*")
_DIFF_TAG_RE = re.compile(r"\b([SD])(\d{1,2})\b", re.IGNORECASE)


def _video_sort_key(meta: VideoMeta) -> tuple[str, int, int, list[tuple[int, int | str]]]:
    title = meta.title or meta.video_id
    stripped = _PREFIX_TAG_RE.sub("", title).strip()
    m = _DIFF_TAG_RE.search(stripped)
    if m:
        song_base = stripped[: m.start()].strip().lower()
        mode_rank = 0 if m.group(1).upper() == "S" else 1
        level_num = int(m.group(2))
    else:
        song_base = stripped.lower()
        mode_rank = 2
        level_num = 999
    nat = [(0, int(p)) if p.isdigit() else (1, p) for p in re.split(r"(\d+)", title.lower()) if p]
    return (song_base, mode_rank, level_num, nat)


class CacheStorage:
    """File-backed local cache under data/cache/{video_id}/."""

    def __init__(self, base_dir: Path | str = Path("data/cache")) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def video_dir(self, video_id: str) -> Path:
        path = self.base_dir / video_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def video_path(self, video_id: str) -> Path:
        return self.video_dir(video_id) / "video.mp4"

    def has_video(self, video_id: str) -> bool:
        p = self.base_dir / video_id / "video.mp4"
        return p.exists() and p.stat().st_size > 0

    def has_charts(self, video_id: str) -> bool:
        d = self.base_dir / video_id
        if not (d / "layout.json").exists():
            return False
        return any(d.glob("chart_*.json"))

    def delete_video_file(self, video_id: str) -> bool:
        p = self.base_dir / video_id / "video.mp4"
        if p.exists():
            p.unlink(missing_ok=True)
            return True
        return False

    def save_meta(self, meta: VideoMeta) -> None:
        p = self.video_dir(meta.video_id) / "meta.json"
        p.write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    def load_meta(self, video_id: str) -> VideoMeta | None:
        p = self.base_dir / video_id / "meta.json"
        if not p.exists():
            return None
        return VideoMeta.model_validate_json(p.read_text(encoding="utf-8"))

    def save_layout(self, video_id: str, layout: LayoutData) -> None:
        p = self.video_dir(video_id) / "layout.json"
        p.write_text(layout.model_dump_json(indent=2), encoding="utf-8")

    def load_layout(self, video_id: str) -> LayoutData | None:
        p = self.base_dir / video_id / "layout.json"
        if not p.exists():
            return None
        return LayoutData.model_validate_json(p.read_text(encoding="utf-8"))

    def save_chart(self, chart: ChartData) -> None:
        p = self.video_dir(chart.video_id) / f"chart_{chart.playfield_id}.json"
        p.write_text(chart.model_dump_json(indent=2), encoding="utf-8")

    def load_chart(self, video_id: str, playfield_id: str) -> ChartData | None:
        p = self.base_dir / video_id / f"chart_{playfield_id}.json"
        if not p.exists():
            return None
        return ChartData.model_validate_json(p.read_text(encoding="utf-8"))

    def load_all_charts(self, video_id: str) -> dict[str, ChartData]:
        d = self.base_dir / video_id
        if not d.exists():
            return {}
        charts: dict[str, ChartData] = {}
        for p in sorted(d.glob("chart_*.json")):
            chart = ChartData.model_validate_json(p.read_text(encoding="utf-8"))
            charts[chart.playfield_id] = chart
        return charts

    def clear_charts(self, video_id: str) -> None:
        d = self.base_dir / video_id
        if not d.exists():
            return
        for p in d.glob("chart_*.json"):
            p.unlink(missing_ok=True)

    def save_overrides(
        self, video_id: str, overrides: dict[str, dict[str, FootSide]]
    ) -> None:
        p = self.video_dir(video_id) / "footing_overrides.json"
        p.write_text(json.dumps(overrides, indent=2, ensure_ascii=False), encoding="utf-8")

    def load_overrides(self, video_id: str) -> dict[str, dict[str, FootSide]]:
        p = self.base_dir / video_id / "footing_overrides.json"
        if not p.exists():
            return {}
        raw = json.loads(p.read_text(encoding="utf-8"))
        return {
            pf: {nid: ("L" if foot == "L" else "R") for nid, foot in mapping.items()}
            for pf, mapping in raw.items()
        }

    def save_sync_trace(self, video_id: str, trace: SyncTrace) -> None:
        p = self.video_dir(video_id) / "sync_trace.json"
        p.write_text(trace.model_dump_json(), encoding="utf-8")

    def load_sync_trace(self, video_id: str) -> SyncTrace | None:
        p = self.base_dir / video_id / "sync_trace.json"
        if not p.exists():
            return None
        return SyncTrace.model_validate_json(p.read_text(encoding="utf-8"))

    def list_videos(self) -> list[VideoMeta]:
        items: list[VideoMeta] = []
        if not self.base_dir.exists():
            return items
        for child in self.base_dir.iterdir():
            if not child.is_dir():
                continue
            meta = self.load_meta(child.name)
            if meta is not None and (self.has_video(child.name) or self.has_charts(child.name)):
                items.append(meta)
        items.sort(key=_video_sort_key)
        return items
