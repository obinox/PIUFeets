from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from piufeets.footing.presets import PRESET_WEIGHTS
from piufeets.footing.solver import resolve_coop_spacing, solve_footing
from piufeets.ingest.downloader import expand_youtube_playlist
from piufeets.models import ChartData, ChartNote, FootSide, FootingPlan, LayoutData, StyleConfig
from piufeets.server.jobs import JobManager
from piufeets.simfiles.catalog import (
    get_simfiles_dir,
    load_local_index,
    match_video_to_simfile,
    search_songs,
)
from piufeets.simfiles.sync import build_sync_trace_from_charts, sync_simfile_for_layout
from piufeets.storage import CacheStorage

DEFAULT_WEB_DIR = Path(__file__).resolve().parent.parent.parent / "web"


class AnalyzeRequest(BaseModel):
    url: str


class BatchAnalyzeRequest(BaseModel):
    urls: list[str]
    overwrite: bool = False
    titles: dict[str, str] = Field(default_factory=dict)


class PlaylistExpandRequest(BaseModel):
    url: str


class BatchReanalyzeRequest(BaseModel):
    video_ids: list[str]


class QueueConfigRequest(BaseModel):
    max_workers: int | None = None
    paused: bool | None = None


class FootingRequest(BaseModel):
    playfield_id: str
    style: StyleConfig = Field(default_factory=lambda: StyleConfig(preset="standard"))
    overrides: dict[str, FootSide] | None = None
    notes: list[ChartNote] | None = None


class ReanalyzeRequest(BaseModel):
    source: str = "auto"  # "auto" | "vision"


class ApplySimfileRequest(BaseModel):
    song_path: str | None = None
    ssc_text: str | None = None
    chart_assignments: dict[str, int]
    speed_scale: float = 1.0


class BatchSimfileItem(BaseModel):
    video_id: str
    song_path: str
    chart_assignments: dict[str, int]
    speed_scale: float = 1.0


class BatchSimfileApplyRequest(BaseModel):
    items: list[BatchSimfileItem]
    strict: bool = False


def _summarize_chart_labels(song: dict, chart_assignments: dict[str, int]) -> str:
    by_idx = {c["i"]: c.get("l") or c.get("d") or f"#{c['i']}" for c in song.get("charts", [])}
    labels: list[str] = []
    for k in sorted(chart_assignments.keys()):
        lbl = by_idx.get(chart_assignments[k])
        if lbl:
            labels.append(str(lbl))
    return ", ".join(labels)


def _file_chunk_iterator(path: Path, start: int, end: int, chunk_size: int = 1024 * 256) -> Iterator[bytes]:
    with path.open("rb") as fh:
        fh.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = fh.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def _solve_all_footings(
    layout: LayoutData | None,
    charts: dict[str, ChartData],
    overrides: dict[str, dict[str, FootSide]],
    style: StyleConfig,
) -> dict[str, FootingPlan]:
    is_coop = (
        layout is not None
        and layout.layout_type in ("coop_2", "coop_3")
        and len(charts) >= 2
    )
    plans: dict[str, FootingPlan] = {}
    for pf_id, ch in charts.items():
        others = [c for k, c in charts.items() if k != pf_id] if is_coop else None
        plans[pf_id] = solve_footing(
            ch,
            style=style,
            overrides=overrides.get(pf_id, {}),
            other_charts=others,
        )
    if is_coop:
        resolve_coop_spacing(plans, heel_toe=style.heel_toe)
    return plans


def create_app(
    storage: CacheStorage | None = None,
    web_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="PIUFeets", version="0.1.0")
    cache = storage or CacheStorage()
    jobs = JobManager(cache)
    static_root = Path(web_dir) if web_dir is not None else DEFAULT_WEB_DIR

    @app.middleware("http")
    async def disable_static_cache(request: Request, call_next):
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/api/presets")
    def get_presets() -> dict:
        return {name: w.model_dump() for name, w in PRESET_WEIGHTS.items()}

    @app.get("/api/simfiles/search")
    def api_search_simfiles(q: str = "", mode: str | None = None, limit: int = 25) -> dict:
        index = load_local_index()
        if index is None:
            return {"available": False, "total_songs": 0, "songs": []}
        songs = search_songs(index, query=q, mode=mode, limit=max(1, min(60, limit)))
        return {
            "available": True,
            "total_songs": len(index.get("songs", [])),
            "songs": songs,
        }

    @app.get("/api/simfiles/batch-preview")
    def api_simfiles_batch_preview() -> dict:
        index = load_local_index()
        if index is None:
            return {"available": False, "total_songs": 0, "items": []}
        items: list[dict] = []
        for meta in cache.list_videos():
            layout = cache.load_layout(meta.video_id)
            if layout is None:
                continue
            charts = cache.load_all_charts(meta.video_id)
            if not charts:
                continue
            current_source = "vision"
            current_ref: dict | None = None
            for ch in charts.values():
                if ch.chart_source == "simfile":
                    current_source = "simfile"
                    if ch.simfile_ref is not None and current_ref is None:
                        current_ref = ch.simfile_ref.model_dump()
            match = match_video_to_simfile(
                index,
                meta.title,
                difficulty_hints=meta.difficulty_hints,
                layout=layout,
            )
            auto_match: dict | None = None
            if match is not None:
                song = match.song
                auto_match = {
                    "song_id": song["id"],
                    "path": song["path"],
                    "title": song["title"],
                    "artist": song.get("artist", ""),
                    "series": song.get("series", ""),
                    "chart_assignments": match.chart_assignments,
                    "chart_labels": _summarize_chart_labels(song, match.chart_assignments),
                }
            items.append(
                {
                    "video_id": meta.video_id,
                    "title": meta.title,
                    "source_type": meta.source_type,
                    "layout_type": layout.layout_type,
                    "playfields": [
                        {"id": pf.id, "label": pf.label or pf.id.upper(), "mode": pf.mode}
                        for pf in layout.playfields
                    ],
                    "current_source": current_source,
                    "current_ref": current_ref,
                    "auto_match": auto_match,
                }
            )
        return {
            "available": True,
            "total_songs": len(index.get("songs", [])),
            "items": items,
        }

    @app.post("/api/simfiles/batch-apply")
    async def api_simfiles_batch_apply(req: BatchSimfileApplyRequest) -> dict:
        def _run_batch() -> dict:
            sim_root = get_simfiles_dir().resolve()
            index = load_local_index()
            songs_by_path = {s.get("path"): s for s in (index.get("songs", []) if index else [])}
            applied: list[dict] = []
            skipped: list[dict] = []
            errors: list[dict] = []

            for item in req.items:
                vid = (item.video_id or "").strip()
                if not vid:
                    errors.append({"video_id": vid, "error": "video_id가 비어 있습니다."})
                    continue
                layout = cache.load_layout(vid)
                if layout is None:
                    errors.append({"video_id": vid, "error": "레이아웃 데이터를 찾을 수 없습니다."})
                    continue
                if not item.song_path:
                    errors.append({"video_id": vid, "error": "song_path가 비어 있습니다."})
                    continue
                ssc_file = (sim_root / item.song_path).resolve()
                if sim_root not in ssc_file.parents and ssc_file != sim_root:
                    errors.append({"video_id": vid, "error": "잘못된 채보 경로입니다."})
                    continue
                if not ssc_file.exists():
                    errors.append({"video_id": vid, "error": f".ssc 파일을 찾을 수 없습니다: {item.song_path}"})
                    continue

                sync_trace = cache.load_sync_trace(vid)
                if sync_trace is None:
                    existing_charts = cache.load_all_charts(vid)
                    if not existing_charts:
                        errors.append({"video_id": vid, "error": "싱크 기준 채보 또는 트레이스를 찾을 수 없습니다."})
                        continue
                    sync_trace = build_sync_trace_from_charts(vid, existing_charts, layout)

                song_meta = songs_by_path.get(item.song_path) or {
                    "id": item.song_path,
                    "path": item.song_path,
                    "title": ssc_file.stem,
                }
                ssc_text = ssc_file.read_text(encoding="utf-8", errors="replace")
                speed_scale = max(0.85, min(1.15, float(item.speed_scale or 1.0)))

                try:
                    charts, sync_info = sync_simfile_for_layout(
                        ssc_text=ssc_text,
                        song_meta=song_meta,
                        chart_assignments=item.chart_assignments,
                        layout=layout,
                        trace=sync_trace,
                        video_id=vid,
                        speed_scale=speed_scale,
                        strict=req.strict,
                    )
                except Exception as exc:
                    errors.append({"video_id": vid, "error": str(exc)})
                    continue

                if charts is None:
                    if sync_info.get("reason") == "low_confidence":
                        skipped.append(
                            {
                                "video_id": vid,
                                "reason": "low_confidence",
                                "z_score": sync_info.get("z_score"),
                            }
                        )
                    else:
                        errors.append({"video_id": vid, "error": f"싱크 정렬 실패: {sync_info.get('reason', sync_info)}"})
                    continue

                cache.clear_charts(vid)
                for ch in charts.values():
                    cache.save_chart(ch)
                cache.save_overrides(vid, {})

                first_ch = next(iter(charts.values()))
                ref = first_ch.simfile_ref
                total_notes = sum(len(c.notes) for c in charts.values())
                applied.append(
                    {
                        "video_id": vid,
                        "song_title": song_meta.get("title", ""),
                        "chart_labels": _summarize_chart_labels(song_meta, item.chart_assignments),
                        "note_count": total_notes,
                        "delta_t": ref.sync_offset_sec if ref else 0.0,
                        "z_score": ref.sync_confidence if ref else 0.0,
                    }
                )

            return {"applied": applied, "skipped": skipped, "errors": errors}

        return await asyncio.to_thread(_run_batch)

    @app.get("/api/videos")
    def list_videos() -> list[dict]:
        return [m.model_dump() for m in cache.list_videos()]

    @app.post("/api/analyze")
    def start_analyze(req: AnalyzeRequest) -> dict:
        if not req.url.strip():
            raise HTTPException(status_code=400, detail="유튜브 URL을 입력해 주세요.")
        job = jobs.start_youtube_job(req.url.strip())
        return job.model_dump()

    @app.post("/api/analyze/batch")
    def start_analyze_batch(req: BatchAnalyzeRequest) -> dict:
        return jobs.start_youtube_batch(
            req.urls,
            overwrite=req.overwrite,
            titles=req.titles,
        )

    @app.post("/api/playlist/expand")
    async def expand_playlist(req: PlaylistExpandRequest) -> dict:
        if not req.url.strip():
            raise HTTPException(status_code=400, detail="유튜브 URL 또는 재생목록 URL을 입력해 주세요.")
        try:
            playlist_title, items = await asyncio.to_thread(expand_youtube_playlist, req.url.strip())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        annotated = [
            {**item, "already_cached": cache.has_charts(item["video_id"])}
            for item in items
        ]
        return {"playlist_title": playlist_title, "items": annotated}

    @app.post("/api/upload")
    async def upload_video(file: UploadFile = File(...)) -> dict:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="업로드된 파일이 비어 있습니다.")
        job = jobs.start_local_upload_job(data, file.filename or "upload.mp4")
        return job.model_dump()

    @app.post("/api/upload/batch")
    async def upload_video_batch(files: list[UploadFile] = File(...)) -> dict:
        enqueued: list[dict] = []
        skipped: list[dict] = []
        errors: list[dict] = []
        for uf in files:
            name = uf.filename or "upload.mp4"
            try:
                data = await uf.read()
                if not data:
                    errors.append({"input": name, "error": "업로드된 파일이 비어 있습니다."})
                    continue
                job = jobs.start_local_upload_job(data, name)
                enqueued.append(job.model_dump())
            except Exception as exc:
                errors.append({"input": name, "error": str(exc)})
        return {"enqueued": enqueued, "skipped": skipped, "errors": errors}

    @app.get("/api/jobs")
    def get_queue() -> dict:
        return jobs.get_queue_state().model_dump()

    @app.get("/api/jobs/events")
    async def stream_queue_events() -> StreamingResponse:
        async def _gen():
            last_ver = -1
            idle_ticks = 0
            while True:
                state, ver = jobs.get_queue_state_with_version()
                if ver != last_ver:
                    last_ver = ver
                    idle_ticks = 0
                    yield f"data: {json.dumps(state.model_dump(), ensure_ascii=False)}\n\n"
                else:
                    idle_ticks += 1
                    if idle_ticks >= 100:  # ~15s keepalive comment
                        idle_ticks = 0
                        yield ": ping\n\n"
                await asyncio.sleep(0.15)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    @app.patch("/api/queue/config")
    def patch_queue_config(req: QueueConfigRequest) -> dict:
        return jobs.update_config(max_workers=req.max_workers, paused=req.paused).model_dump()

    @app.post("/api/jobs/retry-failed")
    def retry_failed_jobs() -> dict:
        retried = jobs.retry_all_failed()
        return {"retried": [j.model_dump() for j in retried]}

    @app.post("/api/jobs/clear-finished")
    def clear_finished_jobs() -> dict:
        return {"cleared": jobs.clear_finished()}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="분석 작업을 찾을 수 없습니다.")
        return job.model_dump()

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        job = jobs.cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="분석 작업을 찾을 수 없습니다.")
        return job.model_dump()

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str) -> dict:
        try:
            job = jobs.retry_job(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if job is None:
            raise HTTPException(status_code=404, detail="분석 작업을 찾을 수 없습니다.")
        return job.model_dump()

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_events(job_id: str) -> StreamingResponse:
        if jobs.get(job_id) is None:
            raise HTTPException(status_code=404, detail="분석 작업을 찾을 수 없습니다.")

        async def _gen():
            last_ver = -1
            while True:
                job, ver = jobs.get_with_version(job_id)
                if job is None:
                    break
                if ver != last_ver:
                    last_ver = ver
                    yield f"data: {json.dumps(job.model_dump(), ensure_ascii=False)}\n\n"
                    if job.status in ("completed", "failed", "cancelled"):
                        break
                await asyncio.sleep(0.15)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    @app.get("/api/videos/{video_id}")
    def get_video_bundle(video_id: str) -> dict:
        meta = cache.load_meta(video_id)
        layout = cache.load_layout(video_id)
        if meta is None or layout is None:
            raise HTTPException(status_code=404, detail="분석된 영상 데이터를 찾을 수 없습니다.")
        charts = cache.load_all_charts(video_id)
        overrides = cache.load_overrides(video_id)

        plans = _solve_all_footings(layout, charts, overrides, StyleConfig(preset="standard"))
        footings: dict[str, dict] = {pf_id: plan.model_dump() for pf_id, plan in plans.items()}

        return {
            "meta": meta.model_dump(),
            "layout": layout.model_dump(),
            "charts": {k: v.model_dump() for k, v in charts.items()},
            "footings": footings,
            "overrides": overrides,
            "presets": {name: w.model_dump() for name, w in PRESET_WEIGHTS.items()},
            "has_local_video": cache.has_video(video_id),
        }

    @app.get("/api/videos/{video_id}/media")
    def stream_video_media(video_id: str, request: Request):
        path = cache.video_path(video_id)
        if not path.exists():
            raise HTTPException(status_code=404, detail="영상 파일을 찾을 수 없습니다.")

        file_size = path.stat().st_size
        range_header = request.headers.get("range")
        if not range_header:
            return FileResponse(
                path,
                media_type="video/mp4",
                headers={"Accept-Ranges": "bytes"},
            )

        # Parse single byte range: bytes=start-end
        try:
            unit, rng = range_header.split("=", 1)
            if unit.strip().lower() != "bytes":
                raise ValueError
            start_s, end_s = rng.split("-", 1)
            start = int(start_s) if start_s.strip() else 0
            end = int(end_s) if end_s.strip() else file_size - 1
            start = max(0, start)
            end = min(file_size - 1, end)
            if start > end:
                raise ValueError
        except ValueError:
            raise HTTPException(status_code=416, detail="유효하지 않은 Range 헤더입니다.")

        content_length = end - start + 1
        return StreamingResponse(
            _file_chunk_iterator(path, start, end),
            status_code=206,
            media_type="video/mp4",
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(content_length),
            },
        )

    @app.put("/api/videos/{video_id}/layout")
    def save_layout_only(video_id: str, layout: LayoutData) -> dict:
        meta = cache.load_meta(video_id)
        if meta is None:
            raise HTTPException(status_code=404, detail="캐시된 영상을 찾을 수 없습니다.")
        cache.save_layout(video_id, layout)
        return {"layout": layout.model_dump()}

    @app.post("/api/videos/{video_id}/layout")
    def update_layout_and_reextract(video_id: str, layout: LayoutData) -> dict:
        meta = cache.load_meta(video_id)
        if meta is None or (not cache.has_video(video_id) and meta.source_type != "youtube"):
            raise HTTPException(status_code=404, detail="캐시된 영상을 찾을 수 없습니다.")
        job = jobs.start_reextract_job(video_id, layout)
        return job.model_dump()

    @app.post("/api/videos/reanalyze/batch")
    def reanalyze_video_batch(req: BatchReanalyzeRequest) -> dict:
        return jobs.start_reanalyze_batch(req.video_ids)

    @app.post("/api/videos/{video_id}/reanalyze")
    async def reanalyze_video(video_id: str, request: Request) -> dict:
        meta = cache.load_meta(video_id)
        if meta is None or (not cache.has_video(video_id) and meta.source_type != "youtube"):
            raise HTTPException(status_code=404, detail="캐시된 영상을 찾을 수 없습니다.")
        source_mode = "auto"
        try:
            body = await request.body()
            if body:
                parsed = ReanalyzeRequest.model_validate_json(body)
                if parsed.source in ("auto", "vision"):
                    source_mode = parsed.source
        except Exception:
            pass
        job = jobs.start_reanalyze_job(video_id, source_mode=source_mode)
        return job.model_dump()

    @app.post("/api/videos/{video_id}/apply-simfile")
    def apply_simfile(video_id: str, req: ApplySimfileRequest) -> dict:
        layout = cache.load_layout(video_id)
        if layout is None:
            raise HTTPException(status_code=404, detail="분석된 영상 데이터를 찾을 수 없습니다.")
        ssc_text = req.ssc_text
        song_meta: dict = {"id": "custom", "path": req.song_path or "custom.ssc", "title": "Custom SSC"}
        if not ssc_text:
            if not req.song_path:
                raise HTTPException(status_code=400, detail="song_path 또는 ssc_text가 필요합니다.")
            sim_root = get_simfiles_dir().resolve()
            ssc_file = (sim_root / req.song_path).resolve()
            if sim_root not in ssc_file.parents and ssc_file != sim_root:
                raise HTTPException(status_code=400, detail="잘못된 채보 경로입니다.")
            if not ssc_file.exists():
                raise HTTPException(status_code=404, detail="지정한 .ssc 파일을 찾을 수 없습니다.")
            ssc_text = ssc_file.read_text(encoding="utf-8", errors="replace")
            index = load_local_index()
            if index:
                found = next((s for s in index.get("songs", []) if s.get("path") == req.song_path), None)
                if found:
                    song_meta = found

        sync_trace = cache.load_sync_trace(video_id)
        if sync_trace is None:
            existing_charts = cache.load_all_charts(video_id)
            if not existing_charts:
                raise HTTPException(status_code=404, detail="싱크 기준 채보 또는 트레이스를 찾을 수 없습니다.")
            sync_trace = build_sync_trace_from_charts(video_id, existing_charts, layout)

        speed_scale = max(0.85, min(1.15, float(req.speed_scale or 1.0)))
        charts, sync_info = sync_simfile_for_layout(
            ssc_text=ssc_text,
            song_meta=song_meta,
            chart_assignments=req.chart_assignments,
            layout=layout,
            trace=sync_trace,
            video_id=video_id,
            speed_scale=speed_scale,
            strict=False,
        )
        if charts is None:
            raise HTTPException(status_code=400, detail=f"SSC 싱크 정렬에 실패했습니다: {sync_info}")

        cache.clear_charts(video_id)
        for ch in charts.values():
            cache.save_chart(ch)
        overrides: dict[str, dict[str, FootSide]] = {}
        cache.save_overrides(video_id, overrides)

        plans = _solve_all_footings(layout, charts, overrides, StyleConfig(preset="standard"))
        return {
            "charts": {k: v.model_dump() for k, v in charts.items()},
            "footings": {k: v.model_dump() for k, v in plans.items()},
            "overrides": overrides,
            "sync_info": sync_info,
        }

    @app.post("/api/videos/{video_id}/footing")
    def recompute_footing(video_id: str, req: FootingRequest) -> dict:
        chart = cache.load_chart(video_id, req.playfield_id)
        if chart is None:
            raise HTTPException(status_code=404, detail="해당 플레이필드 채보를 찾을 수 없습니다.")

        if req.notes is not None:
            sorted_notes = sorted(req.notes, key=lambda n: (n.time_sec, n.lane, n.id))
            chart = chart.model_copy(update={"notes": sorted_notes})
            cache.save_chart(chart)

        all_overrides = cache.load_overrides(video_id)
        if req.overrides is not None:
            all_overrides[req.playfield_id] = req.overrides
            cache.save_overrides(video_id, all_overrides)

        pf_overrides = all_overrides.get(req.playfield_id, {})
        layout = cache.load_layout(video_id)
        if layout is not None and layout.layout_type in ("coop_2", "coop_3"):
            all_charts = cache.load_all_charts(video_id)
            all_charts[req.playfield_id] = chart
            plans = _solve_all_footings(layout, all_charts, all_overrides, req.style)
            plan = plans[req.playfield_id]
        else:
            plan = solve_footing(chart, style=req.style, overrides=pf_overrides)
        return {
            "chart": chart.model_dump(),
            "footing": plan.model_dump(),
            "overrides": pf_overrides,
        }

    # Serve static Vanilla HTML/CSS/JS frontend
    if static_root.exists():
        @app.get("/")
        def index_page() -> FileResponse:
            return FileResponse(
                static_root / "index.html",
                headers={"Cache-Control": "no-cache"},
            )

        app.mount("/", StaticFiles(directory=str(static_root)), name="web")

    return app
