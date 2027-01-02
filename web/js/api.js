import { t } from "./i18n.js";

export async function listVideos() {
  const res = await fetch("/api/videos");
  if (!res.ok) throw new Error(t("errors.api_videos_load", null, "캐시된 영상 목록을 불러오지 못했습니다."));
  return res.json();
}

export async function startAnalyzeUrl(url) {
  const res = await fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_analyze_start", null, "분석 시작에 실패했습니다."));
  }
  return res.json();
}

export async function uploadLocalVideo(file) {
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/upload", { method: "POST", body: fd });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_upload", null, "파일 업로드에 실패했습니다."));
  }
  return res.json();
}

export function subscribeJob(jobId, onUpdate) {
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
  es.onmessage = (ev) => {
    try {
      const data = JSON.parse(ev.data);
      onUpdate(data);
      if (data.status === "completed" || data.status === "failed" || data.status === "cancelled") {
        es.close();
      }
    } catch {
      // Ignore malformed SSE chunk
    }
  };
  es.onerror = () => {
    es.close();
  };
  return () => es.close();
}

export async function fetchVideoBundle(videoId) {
  const res = await fetch(`/api/videos/${encodeURIComponent(videoId)}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_video_data", null, "영상 데이터를 불러오지 못했습니다."));
  }
  return res.json();
}

export async function recomputeFooting(videoId, payload) {
  const res = await fetch(`/api/videos/${encodeURIComponent(videoId)}/footing`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_footing_recalc", null, "발 배치 재계산에 실패했습니다."));
  }
  return res.json();
}

export async function saveLayoutOnly(videoId, layout) {
  const res = await fetch(`/api/videos/${encodeURIComponent(videoId)}/layout`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(layout),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_layout_save", null, "레이아웃 저장에 실패했습니다."));
  }
  return res.json();
}

export async function saveLayoutAndReextract(videoId, layout) {
  const res = await fetch(`/api/videos/${encodeURIComponent(videoId)}/layout`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(layout),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_layout_reextract", null, "레이아웃 재추출 시작에 실패했습니다."));
  }
  return res.json();
}

export async function reanalyzeVideo(videoId, source = "auto") {
  const res = await fetch(`/api/videos/${encodeURIComponent(videoId)}/reanalyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_reanalyze", null, "노트 재분석 시작에 실패했습니다."));
  }
  return res.json();
}

export async function searchSimfiles(q = "", mode = null, limit = 30) {
  const params = new URLSearchParams({ q, limit: String(limit) });
  if (mode) params.set("mode", mode);
  const res = await fetch(`/api/simfiles/search?${params.toString()}`);
  if (!res.ok) throw new Error(t("errors.api_simfile_search", null, "SSC 채보 검색에 실패했습니다."));
  return res.json();
}

export async function applySimfile(videoId, payload) {
  const res = await fetch(`/api/videos/${encodeURIComponent(videoId)}/apply-simfile`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_simfile_apply", null, "SSC 채보 적용에 실패했습니다."));
  }
  return res.json();
}

export async function fetchSimfileBatchPreview() {
  const res = await fetch("/api/simfiles/batch-preview");
  if (!res.ok) throw new Error(t("errors.api_simfile_batch_preview", null, "SSC 자동 매칭 목록을 불러오지 못했습니다."));
  return res.json();
}

export async function applySimfileBatch(items, { strict = false } = {}) {
  const res = await fetch("/api/simfiles/batch-apply", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ items, strict }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_simfile_batch_apply", null, "SSC 일괄 연결에 실패했습니다."));
  }
  return res.json();
}

export async function fetchQueueState() {
  const res = await fetch("/api/jobs");
  if (!res.ok) throw new Error(t("errors.api_queue_load", null, "분석 큐 상태를 불러오지 못했습니다."));
  return res.json();
}

export function subscribeQueue(onState, { onError = null } = {}) {
  const es = new EventSource("/api/jobs/events");
  es.onmessage = (ev) => {
    try {
      onState(JSON.parse(ev.data));
    } catch {
      // Ignore malformed SSE chunk
    }
  };
  es.onerror = () => {
    if (onError) onError();
  };
  return () => es.close();
}

export async function updateQueueConfig(patch) {
  const res = await fetch("/api/queue/config", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_queue_settings", null, "큐 설정 변경에 실패했습니다."));
  }
  return res.json();
}

export async function enqueueYoutubeBatch(urls, { overwrite = false, titles = {} } = {}) {
  const res = await fetch("/api/analyze/batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ urls, overwrite, titles }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_batch_youtube", null, "유튜브 일괄 등록에 실패했습니다."));
  }
  return res.json();
}

export async function expandYoutubePlaylist(url) {
  const res = await fetch("/api/playlist/expand", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_playlist_expand", null, "재생목록을 불러오지 못했습니다."));
  }
  return res.json();
}

export async function uploadLocalBatch(files) {
  const fd = new FormData();
  for (const file of files) fd.append("files", file);
  const res = await fetch("/api/upload/batch", { method: "POST", body: fd });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_batch_upload", null, "MP4 일괄 업로드에 실패했습니다."));
  }
  return res.json();
}

export async function enqueueReanalyzeBatch(videoIds) {
  const res = await fetch("/api/videos/reanalyze/batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ video_ids: videoIds }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_batch_reanalyze", null, "일괄 재분석 등록에 실패했습니다."));
  }
  return res.json();
}

export async function cancelJob(jobId) {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_job_cancel", null, "작업 취소에 실패했습니다."));
  }
  return res.json();
}

export async function retryJob(jobId) {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || t("errors.api_job_retry", null, "작업 재시도에 실패했습니다."));
  }
  return res.json();
}

export async function retryAllFailed() {
  const res = await fetch("/api/jobs/retry-failed", { method: "POST" });
  if (!res.ok) throw new Error(t("errors.api_jobs_retry_failed", null, "실패 작업 일괄 재시도에 실패했습니다."));
  return res.json();
}

export async function clearFinishedJobs() {
  const res = await fetch("/api/jobs/clear-finished", { method: "POST" });
  if (!res.ok) throw new Error(t("errors.api_jobs_clear", null, "완료 항목 정리에 실패했습니다."));
  return res.json();
}
