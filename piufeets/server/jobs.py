from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from piufeets.ingest.downloader import download_youtube_video, import_local_video
from piufeets.models import JobStatus, LayoutData
from piufeets.storage import CacheStorage
from piufeets.vision.pipeline import analyze_video


class JobManager:
    """Thread-backed offline analysis job runner with thread-safe progress tracking."""

    def __init__(self, storage: CacheStorage, max_workers: int = 2) -> None:
        self.storage = storage
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._lock = threading.Lock()
        self._jobs: dict[str, JobStatus] = {}
        self._versions: dict[str, int] = {}

    def get(self, job_id: str) -> JobStatus | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.model_copy() if j is not None else None

    def get_with_version(self, job_id: str) -> tuple[JobStatus | None, int]:
        with self._lock:
            j = self._jobs.get(job_id)
            v = self._versions.get(job_id, 0)
            return (j.model_copy() if j is not None else None), v

    def _create_job(self, video_id: str | None = None, message: str = "대기 중...") -> JobStatus:
        job_id = uuid.uuid4().hex[:12]
        job = JobStatus(
            job_id=job_id,
            video_id=video_id,
            status="queued",
            stage="queued",
            progress=0.0,
            message=message,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._versions[job_id] = 1
        return job.model_copy()

    def _update(
        self,
        job_id: str,
        *,
        video_id: str | None = None,
        status: str | None = None,
        stage: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            cur = self._jobs[job_id]
            data = cur.model_dump()
            if video_id is not None:
                data["video_id"] = video_id
            if status is not None:
                data["status"] = status
            if stage is not None:
                data["stage"] = stage
            if progress is not None:
                data["progress"] = round(max(0.0, min(1.0, progress)), 4)
            if message is not None:
                data["message"] = message
            if error is not None:
                data["error"] = error
            self._jobs[job_id] = JobStatus(**data)
            self._versions[job_id] = self._versions.get(job_id, 0) + 1

    def _run_wrapper(self, job_id: str, fn: Callable[[], None]) -> None:
        self._update(job_id, status="running", stage="start", progress=0.02, message="분석 시작...")
        try:
            fn()
        except Exception as exc:
            self._update(
                job_id,
                status="failed",
                stage="error",
                message=str(exc),
                error=str(exc),
            )

    def start_youtube_job(self, url: str) -> JobStatus:
        job = self._create_job(message="유튜브 영상 준비 중...")

        def _task() -> None:
            meta = download_youtube_video(
                url,
                self.storage,
                progress_cb=lambda p, msg: self._update(
                    job.job_id, stage="download", progress=0.02 + 0.33 * p, message=msg
                ),
            )
            self._update(job.job_id, video_id=meta.video_id)
            self._run_vision(
                job.job_id,
                meta.video_id,
                meta.difficulty_hints,
                override_layout=None,
                cleanup_video=True,
            )

        self._executor.submit(self._run_wrapper, job.job_id, _task)
        return job

    def start_local_upload_job(self, data: bytes, filename: str) -> JobStatus:
        job = self._create_job(message="로컬 영상 저장 중...")

        def _task() -> None:
            self._update(job.job_id, stage="download", progress=0.10, message="로컬 MP4 확인 중...")
            meta = import_local_video(data, filename, self.storage)
            self._update(job.job_id, video_id=meta.video_id, progress=0.20, message="로컬 영상 로드 완료")
            self._run_vision(job.job_id, meta.video_id, meta.difficulty_hints, override_layout=None)

        self._executor.submit(self._run_wrapper, job.job_id, _task)
        return job

    def start_reextract_job(self, video_id: str, layout: LayoutData) -> JobStatus:
        job = self._create_job(video_id=video_id, message="보정된 레이아웃으로 노트 재추출 준비 중...")

        def _task() -> None:
            meta = self.storage.load_meta(video_id)
            if meta is None:
                raise RuntimeError("캐시된 메타데이터를 찾을 수 없습니다.")
            cleanup_after = False
            if not self.storage.has_video(video_id):
                if meta.source_type == "youtube":
                    download_youtube_video(
                        meta.source_url or video_id,
                        self.storage,
                        progress_cb=lambda p, msg: self._update(
                            job.job_id, stage="download", progress=0.02 + 0.30 * p, message=msg
                        ),
                    )
                    cleanup_after = True
                else:
                    raise RuntimeError("로컬 영상 파일을 찾을 수 없습니다.")
            self.storage.save_layout(video_id, layout)
            self.storage.clear_charts(video_id)
            self._run_vision(
                job.job_id,
                video_id,
                meta.difficulty_hints,
                override_layout=layout,
                cleanup_video=cleanup_after,
            )

        self._executor.submit(self._run_wrapper, job.job_id, _task)
        return job

    def start_reanalyze_job(self, video_id: str) -> JobStatus:
        job = self._create_job(video_id=video_id, message="영상 노트 재분석 준비 중...")

        def _task() -> None:
            meta = self.storage.load_meta(video_id)
            if meta is None:
                raise RuntimeError("캐시된 메타데이터를 찾을 수 없습니다.")
            cleanup_after = False
            if not self.storage.has_video(video_id):
                if meta.source_type == "youtube":
                    download_youtube_video(
                        meta.source_url or video_id,
                        self.storage,
                        progress_cb=lambda p, msg: self._update(
                            job.job_id, stage="download", progress=0.02 + 0.30 * p, message=msg
                        ),
                    )
                    cleanup_after = True
                else:
                    raise RuntimeError("로컬 영상 파일을 찾을 수 없습니다.")
            self.storage.clear_charts(video_id)
            self._run_vision(
                job.job_id,
                video_id,
                meta.difficulty_hints,
                override_layout=None,
                cleanup_video=cleanup_after,
            )

        self._executor.submit(self._run_wrapper, job.job_id, _task)
        return job

    def _run_vision(
        self,
        job_id: str,
        video_id: str,
        difficulty_hints: list[str],
        override_layout: LayoutData | None,
        cleanup_video: bool = False,
    ) -> None:
        video_path = self.storage.video_path(video_id)

        def _stage_cb(stage: str, p: float, msg: str) -> None:
            if stage == "layout":
                total_p = 0.35 + 0.20 * p
            else:
                total_p = 0.55 + 0.42 * p
            self._update(job_id, stage=stage, progress=total_p, message=msg)

        layout, charts = analyze_video(
            video_path=video_path,
            video_id=video_id,
            difficulty_hints=difficulty_hints,
            override_layout=override_layout,
            progress_cb=_stage_cb,
        )
        self.storage.save_layout(video_id, layout)
        self.storage.clear_charts(video_id)
        for chart in charts.values():
            self.storage.save_chart(chart)
        if cleanup_video:
            self.storage.delete_video_file(video_id)

        self._update(
            job_id,
            video_id=video_id,
            status="completed",
            stage="done",
            progress=1.0,
            message="분석 완료",
        )
