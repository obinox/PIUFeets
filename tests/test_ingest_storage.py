from pathlib import Path

import pytest

from piufeets.ingest.downloader import extract_youtube_id, parse_difficulty_hints
from piufeets.models import ChartData, ChartNote, LayoutData, PlayfieldLayout, VideoMeta
from piufeets.storage import CacheStorage


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=12", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/abc123DEF_-", "abc123DEF_-"),
        ("https://m.youtube.com/watch?v=1234567890a&list=PL123", "1234567890a"),
        ("dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_extract_youtube_id(url: str, expected: str) -> None:
    assert extract_youtube_id(url) == expected


def test_extract_youtube_id_invalid() -> None:
    with pytest.raises(ValueError):
        extract_youtube_id("https://example.com/video")


@pytest.mark.parametrize(
    "title,expected",
    [
        ("[PIU PHOENIX] Gargoyle Full Song S16 / S19", ["S16", "S19"]),
        ("[PIU XX] 1949 D28 Official Step Chart", ["D28"]),
        ("Beethoven Virus S7 S16", ["S7", "S16"]),
        ("[PUMP IT UP XX] Beethoven Virus(베토벤 바이러스) CO-OPx2", ["COOP2"]),
        ("[PUMP IT UP PHOENIX] Tropicanic (트로피카닉) CO-OPx3", ["COOP3"]),
        ("Song Name co-op ×3 D20", ["COOP3", "D20"]),
        ("No difficulty tag here", []),
    ],
)
def test_parse_difficulty_hints(title: str, expected: list[str]) -> None:
    assert parse_difficulty_hints(title) == expected


def test_storage_roundtrip(tmp_path: Path) -> None:
    storage = CacheStorage(tmp_path)
    vid = "abc123DEF_-"
    storage.video_path(vid).write_bytes(b"fake-mp4")

    meta = VideoMeta(
        video_id=vid,
        title="Test Song S16 / S19",
        difficulty_hints=["S16", "S19"],
        created_at="2027-01-01T00:00:00Z",
    )
    storage.save_meta(meta)
    assert storage.load_meta(vid) == meta
    assert len(storage.list_videos()) == 1

    layout = LayoutData(
        layout_type="dual_single",
        width=1280,
        height=720,
        fps=60.0,
        duration_sec=120.0,
        play_start_sec=2.0,
        play_end_sec=118.0,
        playfields=[
            PlayfieldLayout(
                id="p1",
                label="S16",
                mode="single",
                receptor_y=0.14,
                lane_x=[0.12, 0.17, 0.22, 0.27, 0.32],
                lane_width=0.05,
                scan_y_top=0.18,
                scan_y_bottom=0.88,
            ),
            PlayfieldLayout(
                id="p2",
                label="S19",
                mode="single",
                receptor_y=0.14,
                lane_x=[0.68, 0.73, 0.78, 0.83, 0.88],
                lane_width=0.05,
                scan_y_top=0.18,
                scan_y_bottom=0.88,
            ),
        ],
    )
    storage.save_layout(vid, layout)
    assert storage.load_layout(vid) == layout

    chart = ChartData(
        video_id=vid,
        playfield_id="p1",
        label="S16",
        mode="single",
        notes=[ChartNote(id="n_0001", lane=0, time_sec=3.5)],
    )
    storage.save_chart(chart)
    loaded = storage.load_all_charts(vid)
    assert "p1" in loaded
    assert loaded["p1"].notes[0].lane == 0

    storage.save_overrides(vid, {"p1": {"n_0001": "R"}})
    assert storage.load_overrides(vid) == {"p1": {"n_0001": "R"}}


def test_storage_coop_layout_roundtrip(tmp_path: Path) -> None:
    storage = CacheStorage(tmp_path)
    vid = "coopTest123"
    lanes = [round(0.2 + i * 0.065, 4) for i in range(10)]
    layout = LayoutData(
        layout_type="coop_3",
        width=1920,
        height=1080,
        fps=60.0,
        duration_sec=115.0,
        play_start_sec=2.0,
        play_end_sec=113.0,
        playfields=[
            PlayfieldLayout(
                id="p1",
                label="1P",
                mode="double",
                receptor_y=0.14,
                lane_x=lanes,
                lane_width=0.065,
                scan_y_top=0.18,
                scan_y_bottom=0.92,
                color_channel="red",
            ),
            PlayfieldLayout(
                id="p2",
                label="2P",
                mode="double",
                receptor_y=0.14,
                lane_x=lanes,
                lane_width=0.065,
                scan_y_top=0.18,
                scan_y_bottom=0.92,
                color_channel="blue",
            ),
            PlayfieldLayout(
                id="p3",
                label="3P",
                mode="double",
                receptor_y=0.14,
                lane_x=lanes,
                lane_width=0.065,
                scan_y_top=0.18,
                scan_y_bottom=0.92,
                color_channel="yellow",
            ),
        ],
    )
    storage.save_layout(vid, layout)
    assert storage.load_layout(vid) == layout
