from __future__ import annotations

import math

import numpy as np
from fastapi.testclient import TestClient

from piufeets.models import ChartData, LayoutData, PlayfieldLayout, ScrollSegment
from piufeets.server.app import create_app
from piufeets.simfiles.catalog import match_video_to_simfile, normalize_title, search_songs
from piufeets.simfiles.parser import parse_ssc_chart, parse_ssc_header, unescape_ssc
from piufeets.simfiles.sync import (
    SYNC_SAMPLE_HZ,
    _encode_onsets,
    align_ssc_to_trace,
    build_sync_trace_from_charts,
)
from piufeets.models import SyncTracePlayfield
from piufeets.storage import CacheStorage

SAMPLE_SSC = """#TITLE:Re \\: End of a Dream;
#ARTIST:uma vs. Morimori Atsushi;
#OFFSET:-0.100;
#BPMS:0.000=120.000;
#SCROLLS:0.000=1.000;
#SPEEDS:0.000=1.000=0.000=0;
#NOTEDATA:;
#STEPSTYPE:pump-single;
#METER:19;
#DESCRIPTION:S19;
#OFFSET:0.000;
#BPMS:0.000=120.000,4.000=240.000;
#STOPS:2.000=0.500;
#DELAYS:3.000=0.250;
#WARPS:6.000=1.000;
#SCROLLS:0.000=1.000,4.000=0.500;
#SPEEDS:0.000=1.000=0.000=0,4.000=0.500=0.000=0;
#NOTES:
10000
01000
00200
{1|f}0001
,
00300
00001
00010
00000
;
#NOTEDATA:;
#STEPSTYPE:pump-double;
#METER:99;
#DESCRIPTION:DP99 COOP 3P;
#OFFSET:0.000;
#BPMS:0.000=120.000;
#NOTES:
X000000000
0Y00000000
00Z0000000
00x0000y0z
,
0030000303
0000000000
0000000000
0000000000
;
#NOTEDATA:;
#STEPSTYPE:pump-halfdouble;
#METER:16;
#DESCRIPTION:HD16;
#OFFSET:0.000;
#BPMS:0.000=120.000;
#NOTES:
100000
000001
000000
000000
;
"""


def test_ssc_unescape_and_header_classification():
    assert unescape_ssc(r"Re \: End of a Dream") == "Re : End of a Dream"
    hdr = parse_ssc_header(SAMPLE_SSC)
    assert hdr.title == "Re : End of a Dream"
    assert len(hdr.charts) == 3
    assert hdr.charts[0].chart_type == "s" and hdr.charts[0].meter == 19 and hdr.charts[0].is_official
    assert hdr.charts[1].chart_type == "c3" and hdr.charts[1].coop_players == 3 and hdr.charts[1].is_official
    assert hdr.charts[2].chart_type == "hd" and hdr.charts[2].meter == 16


def test_ssc_split_timing_stop_delay_warp_fake():
    parsed = parse_ssc_chart(SAMPLE_SSC, 0)
    notes = parsed.notes_by_player["main"]
    # {1|f} fake note on lane 0 at beat 3 must be dropped!
    times_by_lane = [(n.lane, n.kind, n.time_sec, n.end_sec) for n in notes]
    assert times_by_lane[0] == (0, "tap", 0.0, None)
    assert times_by_lane[1] == (1, "tap", 0.5, None)
    # beat 2 stop=0.5 arrives at 1.0s, note happens BEFORE stop at 1.0s
    assert times_by_lane[2][0] == 2 and times_by_lane[2][1] == "hold" and abs(times_by_lane[2][2] - 1.0) < 1e-3
    # beat 3 arrives at 1.0 + 0.5(stop) + 0.5(beat) = 2.0, delay=0.25 -> note happens AFTER delay at 2.25s
    assert times_by_lane[3] == (4, "tap", 2.25, None)
    # hold tail at beat 4 arrives at 2.25 + 0.5 = 2.75s
    assert abs(times_by_lane[2][3] - 2.75) < 1e-3
    # note at beat 5 (240 BPM) = 2.75 + 0.25 = 3.0s
    assert abs(notes[4].time_sec - 3.0) < 1e-3
    # note at beat 6 (start of warp) = 3.25s
    assert abs(notes[5].time_sec - 3.25) < 1e-3
    # SV slowdown should be reflected in rel_scroll_segments
    assert any(r < 0.7 for _, _, r in parsed.rel_scroll_segments)


def test_ssc_coop_3p_and_halfdouble():
    coop = parse_ssc_chart(SAMPLE_SSC, 1)
    assert coop.coop_players == 3
    assert set(coop.notes_by_player.keys()) == {"p1", "p2", "p3"}
    # Each player has 1 tap + 1 hold closed by '3' at beat 4 (2.0s)
    for pk, lane in (("p1", 2), ("p2", 7), ("p3", 9)):
        holds = [n for n in coop.notes_by_player[pk] if n.kind == "hold"]
        assert len(holds) == 1 and holds[0].lane == lane
        assert abs(holds[0].end_sec - 2.0) < 1e-3

    hd = parse_ssc_chart(SAMPLE_SSC, 2)
    assert hd.mode == "double" and hd.n_lanes == 10
    lanes = [n.lane for n in hd.notes_by_player["main"]]
    assert lanes == [2, 7]


def test_title_matching_and_variants():
    index = {
        "songs": [
            {
                "id": "16/Euphorianic",
                "title": "Euphorianic",
                "title_translit": "",
                "artist": "SHK",
                "series": "16 - PHOENIX",
                "variant": "arcade",
                "path": "16/Euphorianic.ssc",
                "charts": [
                    {"i": 4, "t": "s", "m": 16, "l": "S16", "d": "S16", "o": 1},
                    {"i": 5, "t": "s", "m": 19, "l": "S19", "d": "S19", "o": 1},
                ],
            },
            {
                "id": "16/EuphorianicShort",
                "title": "[Short Cut] Euphorianic",
                "title_translit": "",
                "artist": "SHK",
                "series": "16 - PHOENIX",
                "variant": "short_cut",
                "path": "16/ShortEuphorianic.ssc",
                "charts": [{"i": 0, "t": "s", "m": 19, "l": "S19", "d": "S19", "o": 1}],
            },
            {
                "id": "14/ReEnd",
                "title": "Re : End of a Dream",
                "title_translit": "",
                "artist": "uma",
                "series": "14 - XX",
                "variant": "arcade",
                "path": "14/ReEnd.ssc",
                "charts": [
                    {"i": 0, "t": "s", "m": 19, "l": "S19", "d": "S19", "o": 1},
                    {"i": 1, "t": "s", "m": 21, "l": "S21", "d": "S21", "o": 1},
                    {"i": 2, "t": "s", "m": 23, "l": "S23", "d": "S23", "o": 1},
                ],
            },
            {
                "id": "14/KingOfSales",
                "title": "King of Sales",
                "title_translit": "",
                "artist": "NM",
                "series": "14 - XX",
                "variant": "arcade",
                "path": "14/KingOfSales.ssc",
                "charts": [{"i": 0, "t": "d", "m": 23, "l": "D23", "d": "D23", "o": 1}],
            },
            {
                "id": "14/Tropicanic",
                "title": "Tropicanic",
                "title_translit": "",
                "artist": "SHK",
                "series": "14 - XX",
                "variant": "arcade",
                "path": "14/Tropicanic.ssc",
                "charts": [{"i": 0, "t": "c3", "m": 99, "l": "CO-OPx3", "d": "DP99 COOP 3P", "o": 1}],
            },
            {
                "id": "02/Beethoven",
                "title": "Beethoven Virus",
                "title_translit": "",
                "artist": "BanYa",
                "series": "02 - EXTRA",
                "variant": "arcade",
                "path": "02/Beethoven.ssc",
                "charts": [{"i": 0, "t": "c2", "m": 99, "l": "CO-OPx2", "d": "DP COOP 2P", "o": 1}],
            },
        ]
    }
    dual_layout = LayoutData(
        layout_type="dual_single",
        width=1280,
        height=720,
        fps=60.0,
        duration_sec=120.0,
        play_start_sec=0.0,
        play_end_sec=120.0,
        playfields=[
            PlayfieldLayout(id="p1", label="S16", mode="single", receptor_y=0.14, lane_x=[0.1, 0.2, 0.3, 0.4, 0.5], lane_width=0.05, scan_y_top=0.1, scan_y_bottom=0.9),
            PlayfieldLayout(id="p2", label="S19", mode="single", receptor_y=0.14, lane_x=[0.5, 0.6, 0.7, 0.8, 0.9], lane_width=0.05, scan_y_top=0.1, scan_y_bottom=0.9),
        ],
    )
    m1 = match_video_to_simfile(index, "[PUMP IT UP PHOENIX] Euphorianic (유포리아닉) S16, S19", ["S16", "S19"], dual_layout)
    assert m1 is not None and m1.song["id"] == "16/Euphorianic" and m1.chart_assignments == {"p1": 4, "p2": 5}

    # Full-width colon + Korean alias
    m2 = match_video_to_simfile(index, "[PUMP IT UP XX] Re：End of a Dream (Re：엔드 오브 어 드림) S19, S21", ["S19", "S21"], dual_layout)
    assert m2 is not None and m2.song["id"] == "14/ReEnd"

    # Mirrored single chart displayed on both 1P and 2P sides (1 hint on dual_single layout)
    m2_mirror = match_video_to_simfile(index, "[PUMP IT UP XX] Re：End of a Dream (Re：엔드 오브 어 드림) S23", ["S23"], dual_layout)
    assert m2_mirror is not None and m2_mirror.song["id"] == "14/ReEnd"
    assert m2_mirror.chart_assignments == {"p1": 2, "p2": 2}

    # Korean outside, English inside parens
    m3 = match_video_to_simfile(index, "[PUMP IT UP XX] 판매왕 (King of Sales) D23", ["D23"])
    assert m3 is not None and m3.song["id"] == "14/KingOfSales"

    # CO-OPx3
    m4 = match_video_to_simfile(index, "[PUMP IT UP PHOENIX] Tropicanic (트로피카닉) CO-OPx3", ["COOP3"])
    assert m4 is not None and m4.song["id"] == "14/Tropicanic"

    # Custom/UCS video title MUST NOT false-match official song
    m_ucs = match_video_to_simfile(index, "Beethoven Virus (EZ2ON SHD15) S24 [FEFEMZ*]", ["S24"])
    assert m_ucs is None

    # Search works
    found = search_songs(index, "euphor")
    assert found and found[0]["id"] == "16/Euphorianic"
    cands, var = normalize_title("[Short Cut] Euphorianic S19")
    assert var == "short_cut" and "euphorianic" in cands


def test_fft_cross_correlation_sync_and_mismatch_rejection():
    # Build a synthetic 5-lane SSC chart with 40 distinct notes & slowdown SV
    rows = []
    rng = np.random.default_rng(42)
    for _ in range(10):
        for _ in range(4):
            lane = int(rng.integers(0, 5))
            row = ["0"] * 5
            row[lane] = "1"
            rows.append("".join(row))
    measures = [",\n".join(["\n".join(rows[i : i + 4]) for i in range(0, len(rows), 4)])]
    ssc = (
        "#TITLE:SyncTest;\n#OFFSET:0.0;\n#BPMS:0.0=120.0;\n"
        "#SPEEDS:0.0=1.0=0.0=0,8.0=0.5=0.0=0,16.0=1.0=0.0=0;\n"
        "#NOTEDATA:;\n#STEPSTYPE:pump-single;\n#METER:15;\n#DESCRIPTION:S15;\n#NOTES:\n"
        + measures[0]
        + "\n;\n"
    )
    parsed = parse_ssc_chart(ssc, 0)
    true_delta = 4.37
    dur = 30.0
    n_samples = int(math.ceil(dur * SYNC_SAMPLE_HZ))
    onsets = np.zeros((5, n_samples), dtype=np.float32)
    for n in parsed.notes_by_player["main"]:
        idx = int(round((n.time_sec + true_delta) * SYNC_SAMPLE_HZ))
        if 0 <= idx < n_samples:
            onsets[n.lane, idx] = 1.0
    # Add light background noise
    onsets = np.clip(onsets + rng.uniform(0.0, 0.08, size=onsets.shape).astype(np.float32), 0.0, 1.0)
    vel_t = [t for t in np.arange(0.0, dur, 0.5)]
    vel_v = [0.45 if 8.37 <= t < 12.37 else 0.90 for t in vel_t]
    trace_pf = SyncTracePlayfield(
        playfield_id="p1",
        n_lanes=5,
        n_samples=n_samples,
        sample_hz=SYNC_SAMPLE_HZ,
        onsets_b64=_encode_onsets(onsets),
        vel_times=vel_t,
        vel_norm_vy=vel_v,
        median_vy=0.90,
    )
    charts, info = align_ssc_to_trace(
        parsed_chart=parsed,
        trace_pf=trace_pf,
        duration_sec=dur,
        video_id="syn",
        song_meta={"id": "syn", "path": "syn.ssc", "title": "SyncTest"},
        chart_index=0,
        pf_specs=[("p1", "S15", "single")],
        player_keys=["main"],
        strict=True,
    )
    assert charts is not None and info["ok"]
    assert abs(info["delta_t"] - true_delta) <= 0.015
    assert abs(info["base_vy"] - 0.90) <= 0.08
    assert charts["p1"].chart_source == "simfile"
    assert charts["p1"].simfile_ref is not None

    # Mismatched random trace must be rejected when strict=True
    rand_onsets = rng.uniform(0.0, 0.4, size=(5, n_samples)).astype(np.float32)
    bad_trace = trace_pf.model_copy(update={"onsets_b64": _encode_onsets(rand_onsets)})
    bad_charts, bad_info = align_ssc_to_trace(
        parsed_chart=parsed,
        trace_pf=bad_trace,
        duration_sec=dur,
        video_id="syn",
        song_meta={"id": "syn", "path": "syn.ssc", "title": "SyncTest"},
        chart_index=0,
        pf_specs=[("p1", "S15", "single")],
        player_keys=["main"],
        strict=True,
    )
    assert bad_charts is None and bad_info["reason"] == "low_confidence"


def test_server_simfile_search_and_apply_endpoint(tmp_path):
    cache = CacheStorage(tmp_path / "cache")
    layout = LayoutData(
        layout_type="single_solo",
        width=1280,
        height=720,
        fps=60.0,
        duration_sec=20.0,
        play_start_sec=0.0,
        play_end_sec=20.0,
        playfields=[
            PlayfieldLayout(id="p1", label="S15", mode="single", receptor_y=0.14, lane_x=[0.3, 0.4, 0.5, 0.6, 0.7], lane_width=0.05, scan_y_top=0.1, scan_y_bottom=0.9)
        ],
    )
    cache.save_layout("vtest", layout)
    parsed = parse_ssc_chart(SAMPLE_SSC, 0)
    shifted_notes = [n.model_copy(update={"time_sec": n.time_sec + 1.5, "end_sec": (n.end_sec + 1.5) if n.end_sec else None}) for n in parsed.notes_by_player["main"]]
    vision_chart = ChartData(
        video_id="vtest",
        playfield_id="p1",
        label="S19",
        mode="single",
        scroll_segments=[ScrollSegment(start_sec=0.0, end_sec=20.0, norm_vy_per_sec=0.8)],
        notes=shifted_notes,
    )
    cache.save_chart(vision_chart)

    app = create_app(storage=cache, web_dir=tmp_path)
    client = TestClient(app)

    r_search = client.get("/api/simfiles/search?q=Euphorianic")
    assert r_search.status_code == 200
    assert "available" in r_search.json()

    r_apply = client.post(
        "/api/videos/vtest/apply-simfile",
        json={"ssc_text": SAMPLE_SSC, "chart_assignments": {"p1": 0}, "speed_scale": 1.02},
    )
    assert r_apply.status_code == 200
    data = r_apply.json()
    assert data["charts"]["p1"]["chart_source"] == "simfile"
    assert abs(data["charts"]["p1"]["simfile_ref"]["sync_offset_sec"] - 1.5) <= 0.05
    assert data["charts"]["p1"]["simfile_ref"]["speed_scale"] == 1.02


def test_ssc_deduplicates_zero_second_combo_gimmick_holds():
    # Mirrors King of Sales D23: real tap followed immediately by 100,000,000 BPM 0-sec combo-tick hold
    gimmick_ssc = """#TITLE:GimmickTest;
#OFFSET:0.000;
#BPMS:0.000=120.000,1.000=100000000.000,3.000=120.000;
#SCROLLS:0.000=1.000,1.000=0.000,3.000=1.000;
#NOTEDATA:;
#STEPSTYPE:pump-single;
#METER:23;
#DESCRIPTION:S23;
#NOTES:
10000
00100
00200
00300
;
"""
    parsed = parse_ssc_chart(gimmick_ssc, 0)
    notes = parsed.notes_by_player["main"]
    assert len(notes) == 2
    assert notes[0].lane == 0 and notes[0].kind == "tap"
    assert notes[1].lane == 2 and notes[1].kind == "tap" and notes[1].end_sec is None


def test_server_simfile_batch_preview_and_apply(tmp_path, monkeypatch):
    # Create a tiny temporary simfile repo so the test does not depend on local data/ clone
    sim_dir = tmp_path / "simfiles"
    song_dir = sim_dir / "14 - XX" / "TestSong"
    song_dir.mkdir(parents=True)
    ssc_path = song_dir / "TestSong.ssc"
    ssc_path.write_text(SAMPLE_SSC, encoding="utf-8")
    monkeypatch.setenv("PIU_SIMFILES_DIR", str(sim_dir))

    # Reset catalog in-memory cache for clean isolation
    from piufeets.simfiles import catalog as cat_mod
    cat_mod._INDEX_CACHE.update({"mtime": -1.0, "dir": "", "index": None})

    cache = CacheStorage(tmp_path / "cache")
    parsed = parse_ssc_chart(SAMPLE_SSC, 0)
    from piufeets.models import VideoMeta
    for vid, shift in (("v_a", 1.2), ("v_b", 2.4)):
        cache.save_meta(
            VideoMeta(
                video_id=vid,
                title="[PUMP IT UP XX] Re：End of a Dream S19",
                source_type="youtube",
                duration_sec=20.0,
                difficulty_hints=["S19"],
            )
        )
        layout = LayoutData(
            layout_type="single_solo",
            width=1280,
            height=720,
            fps=60.0,
            duration_sec=20.0,
            play_start_sec=0.0,
            play_end_sec=20.0,
            playfields=[
                PlayfieldLayout(id="p1", label="S19", mode="single", receptor_y=0.14, lane_x=[0.3, 0.4, 0.5, 0.6, 0.7], lane_width=0.05, scan_y_top=0.1, scan_y_bottom=0.9)
            ],
        )
        cache.save_layout(vid, layout)
        shifted = [
            n.model_copy(update={"time_sec": n.time_sec + shift, "end_sec": (n.end_sec + shift) if n.end_sec else None})
            for n in parsed.notes_by_player["main"]
        ]
        cache.save_chart(
            ChartData(
                video_id=vid,
                playfield_id="p1",
                label="S19",
                mode="single",
                scroll_segments=[ScrollSegment(start_sec=0.0, end_sec=20.0, norm_vy_per_sec=0.8)],
                notes=shifted,
            )
        )

    app = create_app(storage=cache, web_dir=tmp_path)
    client = TestClient(app)

    r_prev = client.get("/api/simfiles/batch-preview")
    assert r_prev.status_code == 200
    prev = r_prev.json()
    assert prev["available"] is True
    assert len(prev["items"]) == 2
    for it in prev["items"]:
        assert it["current_source"] == "vision"
        assert it["auto_match"] is not None
        assert it["auto_match"]["title"] == "Re : End of a Dream"
        assert it["auto_match"]["chart_labels"] == "S19"

    apply_items = [
        {
            "video_id": it["video_id"],
            "song_path": it["auto_match"]["path"],
            "chart_assignments": it["auto_match"]["chart_assignments"],
            "speed_scale": 1.0,
        }
        for it in prev["items"]
    ]
    r_apply = client.post("/api/simfiles/batch-apply", json={"items": apply_items, "strict": False})
    assert r_apply.status_code == 200
    res = r_apply.json()
    assert len(res["applied"]) == 2
    assert not res["errors"]
    assert cache.load_chart("v_a", "p1").chart_source == "simfile"
    assert cache.load_chart("v_b", "p1").chart_source == "simfile"


def test_put_layout_only_preserves_simfile_chart(tmp_path):
    from piufeets.models import VideoMeta

    cache = CacheStorage(tmp_path / "cache")
    cache.save_meta(VideoMeta(video_id="vssc", title="Test", source_type="youtube"))
    layout = LayoutData(
        layout_type="single_solo",
        width=1280,
        height=720,
        fps=60.0,
        duration_sec=20.0,
        play_start_sec=0.0,
        play_end_sec=20.0,
        playfields=[
            PlayfieldLayout(id="p1", label="S19", mode="single", receptor_y=0.14, lane_x=[0.3, 0.4, 0.5, 0.6, 0.7], lane_width=0.05, scan_y_top=0.1, scan_y_bottom=0.9)
        ],
    )
    cache.save_layout("vssc", layout)
    parsed = parse_ssc_chart(SAMPLE_SSC, 0)
    cache.save_chart(
        ChartData(
            video_id="vssc",
            playfield_id="p1",
            label="S19",
            mode="single",
            notes=parsed.notes_by_player["main"],
            chart_source="simfile",
        )
    )
    app = create_app(storage=cache, web_dir=tmp_path)
    client = TestClient(app)

    updated_layout = layout.model_dump()
    updated_layout["playfields"][0]["receptor_y"] = 0.165
    res = client.put("/api/videos/vssc/layout", json=updated_layout)
    assert res.status_code == 200
    assert abs(cache.load_layout("vssc").playfields[0].receptor_y - 0.165) < 1e-6
    kept = cache.load_chart("vssc", "p1")
    assert kept.chart_source == "simfile"
    assert len(kept.notes) == len(parsed.notes_by_player["main"])


def test_ssc_skips_fakes_ranges_and_blink_speeds():
    # Mirrors Conflict CO-OP 2P: #FAKES beat ranges and 1e10 blink #SPEEDS spikes
    ssc = """#TITLE:FakeSpeedTest;
#OFFSET:0.000;
#BPMS:0.000=120.000;
#FAKES:4.000=4.000;
#SCROLLS:0.000=1.000,2.000=200.000,2.500=1.000;
#SPEEDS:0.000=1.000=0.000=0,1.000=10000000000.000=0.000=0,1.500=1.000=0.000=0;
#NOTEDATA:;
#STEPSTYPE:pump-double;
#METER:20;
#DESCRIPTION:D20;
#NOTES:
1000000000
0000000000
0100000000
0000000000
,
1111111111
1111111111
1111111111
1111111111
,
0000000001
0000000000
0000000000
0000000000
;
"""
    parsed = parse_ssc_chart(ssc, 0)
    notes = parsed.notes_by_player["main"]
    assert [(n.lane, n.time_sec) for n in notes] == [(0, 0.0), (1, 1.0), (9, 4.0)]
    assert all(r <= 1.2 for _, _, r in parsed.rel_scroll_segments)
