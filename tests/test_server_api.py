import time
from pathlib import Path

from fastapi.testclient import TestClient

from piufeets.server.app import create_app
from piufeets.storage import CacheStorage
from tests.synthetic_video import SynthNote, generate_synthetic_piu_video


def _wait_job(client: TestClient, job_id: str, timeout: float = 25.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.1)
    raise AssertionError("Job timed out")


def test_upload_analyze_stream_and_recompute_footing(tmp_path: Path) -> None:
    storage = CacheStorage(tmp_path / "cache")
    app = create_app(storage=storage, web_dir=tmp_path / "empty_web")
    client = TestClient(app)

    mp4 = generate_synthetic_piu_video(
        tmp_path / "sample_S16_S19.mp4",
        layout_type="dual_single",
        playfield_notes={
            "p1": [SynthNote(0, 1.4), SynthNote(2, 1.7), SynthNote(4, 2.0), SynthNote(1, 2.3), SynthNote(3, 2.6)],
            "p2": [SynthNote(4, 1.5), SynthNote(2, 1.8), SynthNote(0, 2.1), SynthNote(3, 2.4), SynthNote(1, 2.7)],
        },
        duration_sec=3.8,
    )

    # 1. Upload local MP4
    with mp4.open("rb") as fh:
        res = client.post("/api/upload", files={"file": ("sample_S16_S19.mp4", fh, "video/mp4")})
    assert res.status_code == 200
    job = _wait_job(client, res.json()["job_id"])
    assert job["status"] == "completed", job
    video_id = job["video_id"]
    assert video_id is not None

    # 2. List videos & fetch video bundle
    vlist = client.get("/api/videos").json()
    assert any(v["video_id"] == video_id for v in vlist)

    bundle = client.get(f"/api/videos/{video_id}").json()
    assert bundle["layout"]["layout_type"] == "dual_single"
    assert set(bundle["charts"].keys()) == {"p1", "p2"}
    assert set(bundle["footings"].keys()) == {"p1", "p2"}
    assert len(bundle["charts"]["p1"]["notes"]) == 5
    assert len(bundle["charts"]["p2"]["notes"]) == 5

    # 3. HTTP Range video media streaming
    media_res = client.get(
        f"/api/videos/{video_id}/media",
        headers={"Range": "bytes=0-1023"},
    )
    assert media_res.status_code == 206
    assert media_res.headers["accept-ranges"] == "bytes"
    assert len(media_res.content) == 1024

    # 4. Recompute footing with preset + manual override
    first_note_id = bundle["charts"]["p1"]["notes"][0]["id"]
    recomp = client.post(
        f"/api/videos/{video_id}/footing",
        json={
            "playfield_id": "p1",
            "style": {"preset": "low_twist"},
            "overrides": {first_note_id: "R"},
        },
    )
    assert recomp.status_code == 200
    rc_data = recomp.json()
    assert rc_data["footing"]["style"]["preset"] == "low_twist"
    assert rc_data["footing"]["steps"][0]["assignments"][first_note_id]["foot"] == "R"
    assert rc_data["overrides"][first_note_id] == "R"

    # 5. Save updated layout & re-extract
    layout_payload = bundle["layout"]
    re_res = client.post(f"/api/videos/{video_id}/layout", json=layout_payload)
    assert re_res.status_code == 200
    re_job = _wait_job(client, re_res.json()["job_id"])
    assert re_job["status"] == "completed", re_job

    # 6. Full re-analyze endpoint (404 on unknown id, completes on cached local video)
    assert client.post("/api/videos/nonexistent/reanalyze").status_code == 404
    ra_res = client.post(f"/api/videos/{video_id}/reanalyze")
    assert ra_res.status_code == 200
    ra_job = _wait_job(client, ra_res.json()["job_id"])
    assert ra_job["status"] == "completed", ra_job


def test_static_vanilla_web_assets_served(tmp_path: Path) -> None:
    app = create_app(storage=CacheStorage(tmp_path / "cache"))
    client = TestClient(app)
    for path in (
        "/",
        "/batch.html",
        "/styles.css",
        "/js/app.js",
        "/js/batch.js",
        "/js/api.js",
        "/js/overlay.js",
        "/js/minimap.js",
        "/js/timeline.js",
    ):
        res = client.get(path)
        assert res.status_code == 200, f"Failed to serve {path}: {res.status_code}"

