from __future__ import annotations

import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Callable

from piufeets.ingest.downloader import (
    DownloadCancelledError,
    download_youtube_video,
    extract_youtube_id,
    import_local_video,
)
from piufeets.models import JobStatus, LayoutData, QueueState
from piufeets.storage import CacheStorage
from piufeets.vision.pipeline import analyze_video, analyze_video_hybrid

_DEFAULT_ANALYZE_VIDEO = analyze_video


class JobCancelledError(Exception):
    """Raised when a queued or running analysis job is cancelled cooperatively."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobManager:
    """Thread-safe FIFO analysis queue with live concurrency control, pause, cancel, and retry."""

    def __init__(self, storage: CacheStorage, max_workers: int = 2) -> None:
        self.storage = storage
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._max_workers = max(1, min(4, int(max_workers)))
        self._paused = False
        self._queue: deque[str] = deque()
        self._jobs: dict[str, JobStatus] = {}
        self._job_order: list[str] = []
        self._versions: dict[str, int] = {}
        self._queue_version = 1
        self._tasks: dict[str, Callable[[threading.Event], None]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._running_ids: set[str] = set()

        self._dispatcher = threading.Thread(target=self._dispatch_loop, name="piufeets-dispatcher", daemon=True)
        self._dispatcher.start()

    def _bump_queue_locked(self) -> None:
        self._queue_version += 1
        self._cond.notify_all()

    def _dispatch_loop(self) -> None:
        while True:
            with self._cond:
                while self._paused or len(self._running_ids) >= self._max_workers or not self._queue:
                    self._cond.wait()
                job_id = self._queue.popleft()
                job = self._jobs.get(job_id)
                task = self._tasks.get(job_id)
                cancel_event = self._cancel_events.get(job_id)
                if job is None or task is None or cancel_event is None or job.status != "queued":
                    continue
                self._running_ids.add(job_id)
                data = job.model_dump()
                data["status"] = "running"
                data["stage"] = "start"
                data["progress"] = 0.02
                data["message"] = "분석 시작..."
                data["error"] = None
                data["started_at"] = _now_iso()
                data["finished_at"] = None
                self._jobs[job_id] = JobStatus(**data)
                self._versions[job_id] = self._versions.get(job_id, 0) + 1
                self._bump_queue_locked()

            worker = threading.Thread(
                target=self._run_worker,
                args=(job_id, task, cancel_event),
                name=f"piufeets-job-{job_id}",
                daemon=True,
            )
            worker.start()

    def _run_worker(
        self,
        job_id: str,
        fn: Callable[[threading.Event], None],
        cancel_event: threading.Event,
    ) -> None:
        try:
            if cancel_event.is_set():
                raise JobCancelledError("작업이 취소되었습니다.")
            fn(cancel_event)
        except (JobCancelledError, DownloadCancelledError):
            self._update(
                job_id,
                status="cancelled",
                stage="cancelled",
                message="취소됨",
                error=None,
                finished_at=_now_iso(),
            )
        except Exception as exc:
            if cancel_event.is_set():
                self._update(
                    job_id,
                    status="cancelled",
                    stage="cancelled",
                    message="취소됨",
                    error=None,
                    finished_at=_now_iso(),
                )
            else:
                self._update(
                    job_id,
                    status="failed",
                    stage="error",
                    message=str(exc),
                    error=str(exc),
                    finished_at=_now_iso(),
                )
        finally:
            with self._cond:
                self._running_ids.discard(job_id)
                self._cond.notify_all()

    def get(self, job_id: str) -> JobStatus | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.model_copy() if j is not None else None

    def get_with_version(self, job_id: str) -> tuple[JobStatus | None, int]:
        with self._lock:
            j = self._jobs.get(job_id)
            v = self._versions.get(job_id, 0)
            return (j.model_copy() if j is not None else None), v

    def get_queue_state(self) -> QueueState:
        state, _ = self.get_queue_state_with_version()
        return state

    def get_queue_state_with_version(self) -> tuple[QueueState, int]:
        with self._lock:
            jobs = [
                self._jobs[jid].model_copy()
                for jid in reversed(self._job_order)
                if jid in self._jobs
            ]
            return QueueState(max_workers=self._max_workers, paused=self._paused, jobs=jobs), self._queue_version

    def has_active_video(self, video_id: str) -> bool:
        with self._lock:
            return any(
                j.video_id == video_id and j.status in ("queued", "running")
                for j in self._jobs.values()
            )

    def update_config(
        self,
        *,
        max_workers: int | None = None,
        paused: bool | None = None,
    ) -> QueueState:
        with self._cond:
            if max_workers is not None:
                self._max_workers = max(1, min(4, int(max_workers)))
            if paused is not None:
                self._paused = bool(paused)
            self._bump_queue_locked()
            jobs = [
                self._jobs[jid].model_copy()
                for jid in reversed(self._job_order)
                if jid in self._jobs
            ]
            return QueueState(max_workers=self._max_workers, paused=self._paused, jobs=jobs)

    def cancel_job(self, job_id: str) -> JobStatus | None:
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in ("completed", "failed", "cancelled"):
                return job.model_copy()

            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()

            if job.status == "queued":
                try:
                    self._queue.remove(job_id)
                except ValueError:
                    pass
                data = job.model_dump()
                data["status"] = "cancelled"
                data["stage"] = "cancelled"
                data["message"] = "취소됨"
                data["error"] = None
                data["finished_at"] = _now_iso()
                updated = JobStatus(**data)
            else:
                data = job.model_dump()
                data["message"] = "취소 요청됨..."
                updated = JobStatus(**data)

            self._jobs[job_id] = updated
            self._versions[job_id] = self._versions.get(job_id, 0) + 1
            self._bump_queue_locked()
            return updated.model_copy()

    def retry_job(self, job_id: str) -> JobStatus | None:
        with self._cond:
            job = self._jobs.get(job_id)
            task = self._tasks.get(job_id)
            if job is None or task is None:
                return None
            if job.status not in ("failed", "cancelled"):
                raise ValueError("실패하거나 취소된 작업만 재시도할 수 있습니다.")

            self._cancel_events[job_id] = threading.Event()
            data = job.model_dump()
            data["status"] = "queued"
            data["stage"] = "queued"
            data["progress"] = 0.0
            data["message"] = "재시도 대기 중..."
            data["error"] = None
            data["started_at"] = None
            data["finished_at"] = None
            updated = JobStatus(**data)
            self._jobs[job_id] = updated
            self._versions[job_id] = self._versions.get(job_id, 0) + 1
            self._queue.append(job_id)
            self._bump_queue_locked()
            return updated.model_copy()

    def retry_all_failed(self) -> list[JobStatus]:
        retried: list[JobStatus] = []
        with self._cond:
            for jid in self._job_order:
                job = self._jobs.get(jid)
                task = self._tasks.get(jid)
                if job is None or task is None or job.status not in ("failed", "cancelled"):
                    continue
                self._cancel_events[jid] = threading.Event()
                data = job.model_dump()
                data["status"] = "queued"
                data["stage"] = "queued"
                data["progress"] = 0.0
                data["message"] = "재시도 대기 중..."
                data["error"] = None
                data["started_at"] = None
                data["finished_at"] = None
                updated = JobStatus(**data)
                self._jobs[jid] = updated
                self._versions[jid] = self._versions.get(jid, 0) + 1
                self._queue.append(jid)
                retried.append(updated.model_copy())
            if retried:
                self._bump_queue_locked()
        return retried

    def clear_finished(self) -> int:
        with self._cond:
            to_remove = [
                jid for jid, job in self._jobs.items() if job.status in ("completed", "failed", "cancelled")
            ]
            for jid in to_remove:
                self._jobs.pop(jid, None)
                self._tasks.pop(jid, None)
                self._cancel_events.pop(jid, None)
                self._versions.pop(jid, None)
            if to_remove:
                rm_set = set(to_remove)
                self._job_order = [jid for jid in self._job_order if jid not in rm_set]
                self._bump_queue_locked()
            return len(to_remove)

    def _enqueue_job(
        self,
        *,
        fn: Callable[[str, threading.Event], None],
        video_id: str | None = None,
        title: str = "",
        source_type: str = "youtube",
        source_label: str = "",
        message: str = "대기 중...",
    ) -> JobStatus:
        job_id = uuid.uuid4().hex[:12]
        job = JobStatus(
            job_id=job_id,
            video_id=video_id,
            title=title or video_id or source_label,
            source_type=source_type,  # type: ignore[arg-type]
            source_label=source_label,
            status="queued",
            stage="queued",
            progress=0.0,
            message=message,
            created_at=_now_iso(),
        )
        with self._cond:
            self._jobs[job_id] = job
            self._job_order.append(job_id)
            self._versions[job_id] = 1
            self._cancel_events[job_id] = threading.Event()
            self._tasks[job_id] = lambda ev, _jid=job_id: fn(_jid, ev)
            self._queue.append(job_id)
            self._bump_queue_locked()
            return job.model_copy()

    def _update(
        self,
        job_id: str,
        *,
        video_id: str | None = None,
        title: str | None = None,
        status: str | None = None,
        stage: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        error: str | None = None,
        finished_at: str | None = None,
    ) -> None:
        with self._cond:
            cur = self._jobs.get(job_id)
            if cur is None:
                return
            data = cur.model_dump()
            if video_id is not None:
                data["video_id"] = video_id
            if title is not None:
                data["title"] = title
            if status is not None:
                data["status"] = status
            if stage is not None:
                data["stage"] = stage
            if progress is not None:
                data["progress"] = round(max(0.0, min(1.0, progress)), 4)
            if message is not None:
                data["message"] = message
            if error is not None or status in ("completed", "cancelled"):
                data["error"] = error
            if finished_at is not None:
                data["finished_at"] = finished_at
            self._jobs[job_id] = JobStatus(**data)
            self._versions[job_id] = self._versions.get(job_id, 0) + 1
            self._bump_queue_locked()

    def start_youtube_job(
        self,
        url: str,
        *,
        title: str = "",
        overwrite: bool = False,
    ) -> JobStatus:
        raw = url.strip()
        try:
            vid: str | None = extract_youtube_id(raw)
        except ValueError:
            vid = None

        def _task(job_id: str, cancel_event: threading.Event) -> None:
            meta = download_youtube_video(
                raw,
                self.storage,
                progress_cb=lambda p, msg: self._progress_guard(
                    job_id, cancel_event, "download", 0.02 + 0.33 * p, msg
                ),
                cancel_event=cancel_event,
            )
            self._update(job_id, video_id=meta.video_id, title=meta.title)
            if overwrite:
                self.storage.clear_charts(meta.video_id)
            self._run_vision(
                job_id,
                meta.video_id,
                meta.difficulty_hints,
                override_layout=None,
                cleanup_video=True,
                cancel_event=cancel_event,
            )

        return self._enqueue_job(
            fn=_task,
            video_id=vid,
            title=title or (vid or raw),
            source_type="youtube",
            source_label=raw,
            message="유튜브 영상 대기 중...",
        )

    def start_youtube_batch(
        self,
        urls: list[str],
        *,
        overwrite: bool = False,
        titles: dict[str, str] | None = None,
    ) -> dict:
        title_map = titles or {}
        enqueued: list[dict] = []
        skipped: list[dict] = []
        errors: list[dict] = []
        seen_in_batch: set[str] = set()

        for raw_url in urls:
            raw = (raw_url or "").strip()
            if not raw:
                continue
            try:
                vid = extract_youtube_id(raw)
            except ValueError as exc:
                errors.append({"input": raw, "error": str(exc)})
                continue

            if vid in seen_in_batch:
                skipped.append({"input": raw, "video_id": vid, "reason": "duplicate_in_batch"})
                continue
            seen_in_batch.add(vid)

            if self.has_active_video(vid):
                skipped.append({"input": raw, "video_id": vid, "reason": "already_queued"})
                continue

            if not overwrite and self.storage.has_charts(vid):
                skipped.append({"input": raw, "video_id": vid, "reason": "already_cached"})
                continue

            job = self.start_youtube_job(raw, title=title_map.get(vid, ""), overwrite=overwrite)
            enqueued.append(job.model_dump())

        return {"enqueued": enqueued, "skipped": skipped, "errors": errors}

    def start_local_upload_job(self, data: bytes, filename: str) -> JobStatus:
        meta = import_local_video(data, filename, self.storage)

        def _task(job_id: str, cancel_event: threading.Event) -> None:
            if cancel_event.is_set():
                raise JobCancelledError("작업이 취소되었습니다.")
            self._update(
                job_id,
                video_id=meta.video_id,
                title=meta.title,
                stage="download",
                progress=0.20,
                message="로컬 영상 로드 완료",
            )
            self._run_vision(
                job_id,
                meta.video_id,
                meta.difficulty_hints,
                override_layout=None,
                cancel_event=cancel_event,
            )

        return self._enqueue_job(
            fn=_task,
            video_id=meta.video_id,
            title=meta.title,
            source_type="local",
            source_label=filename,
            message="로컬 영상 분석 대기 중...",
        )

    def start_reextract_job(self, video_id: str, layout: LayoutData) -> JobStatus:
        meta_init = self.storage.load_meta(video_id)
        init_title = meta_init.title if meta_init else video_id

        def _task(job_id: str, cancel_event: threading.Event) -> None:
            meta = self.storage.load_meta(video_id)
            if meta is None:
                raise RuntimeError("캐시된 메타데이터를 찾을 수 없습니다.")
            cleanup_after = False
            if not self.storage.has_video(video_id):
                if meta.source_type == "youtube":
                    download_youtube_video(
                        meta.source_url or video_id,
                        self.storage,
                        progress_cb=lambda p, msg: self._progress_guard(
                            job_id, cancel_event, "download", 0.02 + 0.30 * p, msg
                        ),
                        cancel_event=cancel_event,
                    )
                    cleanup_after = True
                else:
                    raise RuntimeError("로컬 영상 파일을 찾을 수 없습니다.")
            if cancel_event.is_set():
                raise JobCancelledError("작업이 취소되었습니다.")
            self.storage.save_layout(video_id, layout)
            self.storage.clear_charts(video_id)
            self._run_vision(
                job_id,
                video_id,
                meta.difficulty_hints,
                override_layout=layout,
                cleanup_video=cleanup_after,
                cancel_event=cancel_event,
            )

        return self._enqueue_job(
            fn=_task,
            video_id=video_id,
            title=init_title,
            source_type="reextract",
            source_label=video_id,
            message="보정된 레이아웃 재추출 대기 중...",
        )

    def start_reanalyze_job(self, video_id: str, source_mode: str = "auto") -> JobStatus:
        meta_init = self.storage.load_meta(video_id)
        init_title = meta_init.title if meta_init else video_id

        def _task(job_id: str, cancel_event: threading.Event) -> None:
            meta = self.storage.load_meta(video_id)
            if meta is None:
                raise RuntimeError("캐시된 메타데이터를 찾을 수 없습니다.")
            cleanup_after = False
            if not self.storage.has_video(video_id):
                if meta.source_type == "youtube":
                    download_youtube_video(
                        meta.source_url or video_id,
                        self.storage,
                        progress_cb=lambda p, msg: self._progress_guard(
                            job_id, cancel_event, "download", 0.02 + 0.30 * p, msg
                        ),
                        cancel_event=cancel_event,
                    )
                    cleanup_after = True
                else:
                    raise RuntimeError("로컬 영상 파일을 찾을 수 없습니다.")
            if cancel_event.is_set():
                raise JobCancelledError("작업이 취소되었습니다.")
            self.storage.clear_charts(video_id)
            self._run_vision(
                job_id,
                video_id,
                meta.difficulty_hints,
                override_layout=None,
                cleanup_video=cleanup_after,
                cancel_event=cancel_event,
                source_mode=source_mode,
            )

        return self._enqueue_job(
            fn=_task,
            video_id=video_id,
            title=init_title,
            source_type="reanalyze",
            source_label=video_id,
            message="영상 노트 재분석 대기 중...",
        )

    def start_reanalyze_batch(self, video_ids: list[str]) -> dict:
        enqueued: list[dict] = []
        skipped: list[dict] = []
        errors: list[dict] = []
        seen: set[str] = set()

        for raw_id in video_ids:
            vid = (raw_id or "").strip()
            if not vid:
                continue
            if vid in seen:
                skipped.append({"input": vid, "video_id": vid, "reason": "duplicate_in_batch"})
                continue
            seen.add(vid)

            meta = self.storage.load_meta(vid)
            if meta is None or (not self.storage.has_video(vid) and meta.source_type != "youtube"):
                errors.append({"input": vid, "error": "캐시된 영상을 찾을 수 없습니다."})
                continue

            if self.has_active_video(vid):
                skipped.append({"input": vid, "video_id": vid, "reason": "already_queued"})
                continue

            job = self.start_reanalyze_job(vid)
            enqueued.append(job.model_dump())

        return {"enqueued": enqueued, "skipped": skipped, "errors": errors}

    def _progress_guard(
        self,
        job_id: str,
        cancel_event: threading.Event,
        stage: str,
        progress: float,
        msg: str,
    ) -> None:
        if cancel_event.is_set():
            raise JobCancelledError("작업이 취소되었습니다.")
        self._update(job_id, stage=stage, progress=progress, message=msg)

    def _run_vision(
        self,
        job_id: str,
        video_id: str,
        difficulty_hints: list[str],
        override_layout: LayoutData | None,
        cleanup_video: bool = False,
        cancel_event: threading.Event | None = None,
        source_mode: str = "auto",
    ) -> None:
        ev = cancel_event or threading.Event()
        video_path = self.storage.video_path(video_id)
        meta = self.storage.load_meta(video_id)
        title = meta.title if meta is not None else ""

        def _stage_cb(stage: str, p: float, msg: str) -> None:
            if ev.is_set():
                raise JobCancelledError("작업이 취소되었습니다.")
            if stage == "layout":
                total_p = 0.35 + 0.20 * p
            else:
                total_p = 0.55 + 0.42 * p
            self._update(job_id, stage=stage, progress=total_p, message=msg)

        sync_trace = None
        if analyze_video is _DEFAULT_ANALYZE_VIDEO:
            layout, charts, sync_trace = analyze_video_hybrid(
                video_path=video_path,
                video_id=video_id,
                title=title,
                difficulty_hints=difficulty_hints,
                override_layout=override_layout,
                source_mode=source_mode,
                progress_cb=_stage_cb,
            )
        else:
            layout, charts = analyze_video(
                video_path=video_path,
                video_id=video_id,
                difficulty_hints=difficulty_hints,
                override_layout=override_layout,
                progress_cb=_stage_cb,
            )
        if ev.is_set():
            if cleanup_video:
                self.storage.delete_video_file(video_id)
            raise JobCancelledError("작업이 취소되었습니다.")

        self.storage.save_layout(video_id, layout)
        self.storage.clear_charts(video_id)
        for chart in charts.values():
            self.storage.save_chart(chart)
        if sync_trace is not None:
            self.storage.save_sync_trace(video_id, sync_trace)
        if cleanup_video:
            self.storage.delete_video_file(video_id)

        self._update(
            job_id,
            video_id=video_id,
            status="completed",
            stage="done",
            progress=1.0,
            message="분석 완료",
            finished_at=_now_iso(),
        )
