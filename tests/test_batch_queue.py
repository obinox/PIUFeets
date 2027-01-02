from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from piufeets.models import ChartData, ChartNote, LayoutData, PlayfieldLayout, VideoMeta
from piufeets.server import app as server_app_mod
from piufeets.server import jobs as jobs_mod
from piufeets.server.app import create_app
from piufeets.server.jobs import JobManager
from piufeets.storage import CacheStorage
from tests.synthetic_video import SynthNote, generate_synthetic_piu_video


def _seed_cached_video(storage: CacheStorage, video_id: str, title: str) -> None:
    storage.save_meta(
        VideoMeta(
            video_id=video_id,
            title=title,
            source_url=f"https://www.youtube.com/watch?v={video_id}",
            source_type="youtube",
            duration_sec=100.0,
            fps=60.0,
            width=1280,
            height=720,
            difficulty_hints=["S16"],
        )
    )
    storage.save_layout(
        video_id,
        LayoutData(
            layout_type="single_solo",
            width=1280,
            height=720,
            fps=60.0,
            duration_sec=100.0,
            play_start_sec=1.0,
            play_end_sec=99.0,
            playfields=[
                PlayfieldLayout(
                    id="p1",
                    label="S16",
                    mode="single",
                    receptor_y=0.14,
                    lane_x=[0.38, 0.44, 0.50, 0.56, 0.62],
                    lane_width=0.06,
                    scan_y_top=0.18,
                    scan_y_bottom=0.92,
                )
            ],
        ),
    )
    storage.save_chart(
        ChartData(
            video_id=video_id,
            playfield_id="p1",
            label="S16",
            mode="single",
            notes=[ChartNote(id="n_0001", lane=2, time_sec=1.5)],
        )
    )


def _wait_until(pred, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for condition")


def test_job_manager_concurrency_and_live_resize(tmp_path: Path) -> None:
    storage = CacheStorage(tmp_path / "cache")
    jm = JobManager(storage, max_workers=1)
    lock = threading.Lock()
    active = 0
    peak = 0
    gate = threading.Event()
    started = threading.Event()

    def _make_task(idx: int):
        def _run(_jid: str, ev: threading.Event) -> None:
            nonlocal active, peak
            with lock:
                active += 1
                if active > peak:
                    peak = active
                if idx == 0:
                    started.set()
            gate.wait(timeout=3.0)
            with lock:
                active -= 1
            if ev.is_set():
                return
            jm._update(_jid, status="completed", stage="done", progress=1.0, message="done")

        return _run

    jm._enqueue_job(fn=_make_task(0), video_id="v1", title="V1")
    jm._enqueue_job(fn=_make_task(1), video_id="v2", title="V2")
    jm._enqueue_job(fn=_make_task(2), video_id="v3", title="V3")

    assert started.wait(timeout=2.0)
    time.sleep(0.1)
    assert peak == 1, f"Expected max 1 active job while max_workers=1, got {peak}"

    # Live bump to max_workers=2 allows second job to start immediately
    jm.update_config(max_workers=2)
    _wait_until(lambda: peak == 2, timeout=2.0)

    gate.set()
    _wait_until(lambda: all(j.status == "completed" for j in jm.get_queue_state().jobs), timeout=3.0)


def test_job_manager_pause_cancel_retry_and_clear(tmp_path: Path) -> None:
    storage = CacheStorage(tmp_path / "cache")
    jm = JobManager(storage, max_workers=1)
    jm.update_config(paused=True)

    run_started = threading.Event()
    fail_once = {"flag": True}

    def _cancellable_task(jid: str, ev: threading.Event) -> None:
        run_started.set()
        for _ in range(50):
            if ev.is_set():
                raise jobs_mod.JobCancelledError("cancelled")
            time.sleep(0.02)
        jm._update(jid, status="completed", stage="done", progress=1.0, message="done")

    def _flaky_task(jid: str, _ev: threading.Event) -> None:
        if fail_once["flag"]:
            fail_once["flag"] = False
            raise RuntimeError("transient error")
        jm._update(jid, status="completed", stage="done", progress=1.0, message="recovered")

    j_cancel_queued = jm._enqueue_job(fn=_cancellable_task, video_id="q1", title="QueuedCancel")
    j_run_cancel = jm._enqueue_job(fn=_cancellable_task, video_id="r1", title="RunningCancel")
    j_flaky = jm._enqueue_job(fn=_flaky_task, video_id="f1", title="Flaky")

    time.sleep(0.08)
    assert jm.get(j_cancel_queued.job_id).status == "queued"

    # Cancel queued job immediately while paused
    c1 = jm.cancel_job(j_cancel_queued.job_id)
    assert c1 is not None and c1.status == "cancelled"

    # Resume -> running job starts; cancel it cooperatively
    jm.update_config(paused=False)
    assert run_started.wait(timeout=2.0)
    jm.cancel_job(j_run_cancel.job_id)
    _wait_until(lambda: jm.get(j_run_cancel.job_id).status == "cancelled", timeout=3.0)

    # Flaky job runs next and fails
    _wait_until(lambda: jm.get(j_flaky.job_id).status == "failed", timeout=3.0)

    # Retry flaky job -> succeeds
    retried = jm.retry_job(j_flaky.job_id)
    assert retried is not None and retried.status == "queued"
    _wait_until(lambda: jm.get(j_flaky.job_id).status == "completed", timeout=3.0)

    # Retry all failed/cancelled re-queues cancelled ones; clear_finished removes terminal jobs
    cleared = jm.clear_finished()
    assert cleared == 3
    assert len(jm.get_queue_state().jobs) == 0


def test_youtube_batch_dedup_cache_skip_and_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    storage = CacheStorage(tmp_path / "cache")
    _seed_cached_video(storage, "aaaaaaaaaaa", "Cached Song S16")

    def _fake_download(url: str, st: CacheStorage, progress_cb=None, cancel_event=None):
        vid = url[-11:]
        meta = VideoMeta(video_id=vid, title=f"DL {vid}", source_url=url, source_type="youtube")
        st.save_meta(meta)
        return meta

    def _fake_analyze(video_path, video_id, difficulty_hints=None, override_layout=None, progress_cb=None):
        layout = LayoutData(
            layout_type="single_solo",
            width=1280,
            height=720,
            fps=60.0,
            duration_sec=10.0,
            play_start_sec=0.0,
            play_end_sec=10.0,
            playfields=[
                PlayfieldLayout(
                    id="p1",
                    label="S16",
                    mode="single",
                    receptor_y=0.14,
                    lane_x=[0.38, 0.44, 0.50, 0.56, 0.62],
                    lane_width=0.06,
                    scan_y_top=0.18,
                    scan_y_bottom=0.92,
                )
            ],
        )
        chart = ChartData(video_id=video_id, playfield_id="p1", label="S16", mode="single", notes=[])
        return layout, {"p1": chart}

    monkeypatch.setattr(jobs_mod, "download_youtube_video", _fake_download)
    monkeypatch.setattr(jobs_mod, "analyze_video", _fake_analyze)

    jm = JobManager(storage, max_workers=2)
    jm.update_config(paused=True)

    res = jm.start_youtube_batch(
        [
            "https://www.youtube.com/watch?v=aaaaaaaaaaa",  # already cached -> skipped
            "https://www.youtube.com/watch?v=bbbbbbbbbbb",  # enqueued
            "https://youtu.be/bbbbbbbbbbb",                 # duplicate in batch -> skipped
            "https://example.com/not-youtube",              # invalid -> error
        ],
        overwrite=False,
    )
    assert len(res["enqueued"]) == 1
    assert res["enqueued"][0]["video_id"] == "bbbbbbbbbbb"
    assert {s["reason"] for s in res["skipped"]} == {"already_cached", "duplicate_in_batch"}
    assert len(res["errors"]) == 1

    # Already queued video skipped even with overwrite=True; cached video allowed with overwrite=True
    res2 = jm.start_youtube_batch(
        [
            "https://www.youtube.com/watch?v=aaaaaaaaaaa",
            "https://www.youtube.com/watch?v=bbbbbbbbbbb",
        ],
        overwrite=True,
    )
    assert [j["video_id"] for j in res2["enqueued"]] == ["aaaaaaaaaaa"]
    assert res2["skipped"][0]["reason"] == "already_queued"

    jm.update_config(paused=False)
    _wait_until(lambda: all(j.status == "completed" for j in jm.get_queue_state().jobs), timeout=4.0)


def test_batch_api_endpoints_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    storage = CacheStorage(tmp_path / "cache")
    _seed_cached_video(storage, "ccccccccccc", "Cached Track S16")

    def _fake_expand(url: str):
        return "My Playlist", [
            {"video_id": "ccccccccccc", "url": "https://www.youtube.com/watch?v=ccccccccccc", "title": "Cached Track S16", "duration_sec": 100.0},
            {"video_id": "ddddddddddd", "url": "https://www.youtube.com/watch?v=ddddddddddd", "title": "New Track S19", "duration_sec": 110.0},
        ]

    monkeypatch.setattr(server_app_mod, "expand_youtube_playlist", _fake_expand)

    app = create_app(storage=storage)
    client = TestClient(app)

    # Queue state + config patch
    q0 = client.get("/api/jobs")
    assert q0.status_code == 200
    assert q0.json()["max_workers"] == 2
    assert q0.json()["paused"] is False

    cfg = client.patch("/api/queue/config", json={"max_workers": 3, "paused": True})
    assert cfg.status_code == 200
    assert cfg.json()["max_workers"] == 3
    assert cfg.json()["paused"] is True

    # Playlist expand annotates already_cached
    pl = client.post("/api/playlist/expand", json={"url": "https://www.youtube.com/playlist?list=PL123"})
    assert pl.status_code == 200
    pl_data = pl.json()
    assert pl_data["playlist_title"] == "My Playlist"
    assert [it["already_cached"] for it in pl_data["items"]] == [True, False]

    # Batch analyze skips cached, queues new
    ba = client.post(
        "/api/analyze/batch",
        json={"urls": [it["url"] for it in pl_data["items"]], "overwrite": False},
    )
    assert ba.status_code == 200
    assert len(ba.json()["enqueued"]) == 1
    assert len(ba.json()["skipped"]) == 1

    # Cancel queued job -> 200 cancelled; retry -> 200 queued; retry running/queued -> 409
    jid = ba.json()["enqueued"][0]["job_id"]
    assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "cancelled"
    assert client.post(f"/api/jobs/{jid}/retry").json()["status"] == "queued"
    assert client.post(f"/api/jobs/{jid}/retry").status_code == 409
    assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "cancelled"

    # Reanalyze batch validates unknown ids and queues valid cached id
    ra = client.post("/api/videos/reanalyze/batch", json={"video_ids": ["ccccccccccc", "missing_id"]})
    assert ra.status_code == 200
    assert len(ra.json()["enqueued"]) == 1
    assert len(ra.json()["errors"]) == 1
    ra_jid = ra.json()["enqueued"][0]["job_id"]
    assert client.post(f"/api/jobs/{ra_jid}/cancel").json()["status"] == "cancelled"

    # Clear finished clears both cancelled jobs
    cf = client.post("/api/jobs/clear-finished")
    assert cf.status_code == 200
    assert cf.json()["cleared"] == 2

    # Batch local MP4 upload with real synthetic videos
    mp4_a = generate_synthetic_piu_video(
        tmp_path / "batch_a_S10.mp4",
        layout_type="single_solo",
        playfield_notes={"p1": [SynthNote(0, 1.3), SynthNote(2, 1.6), SynthNote(4, 1.9)]},
        duration_sec=3.0,
    )
    mp4_b = generate_synthetic_piu_video(
        tmp_path / "batch_b_S11.mp4",
        layout_type="single_solo",
        playfield_notes={"p1": [SynthNote(1, 1.3), SynthNote(3, 1.6), SynthNote(2, 1.9)]},
        duration_sec=3.0,
    )
    with mp4_a.open("rb") as fa, mp4_b.open("rb") as fb:
        up = client.post(
            "/api/upload/batch",
            files=[
                ("files", ("batch_a_S10.mp4", fa, "video/mp4")),
                ("files", ("batch_b_S11.mp4", fb, "video/mp4")),
            ],
        )
    assert up.status_code == 200
    assert len(up.json()["enqueued"]) == 2
    assert len(up.json()["errors"]) == 0

    client.patch("/api/queue/config", json={"paused": False})
    _wait_until(
        lambda: all(j["status"] == "completed" for j in client.get("/api/jobs").json()["jobs"]),
        timeout=25.0,
    )
