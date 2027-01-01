export async function listVideos() {
  const res = await fetch("/api/videos");
  if (!res.ok) throw new Error("캐시된 영상 목록을 불러오지 못했습니다.");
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
    throw new Error(err.detail || "분석 시작에 실패했습니다.");
  }
  return res.json();
}

export async function uploadLocalVideo(file) {
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/upload", { method: "POST", body: fd });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "파일 업로드에 실패했습니다.");
  }
  return res.json();
}

export function subscribeJob(jobId, onUpdate) {
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
  es.onmessage = (ev) => {
    try {
      const data = JSON.parse(ev.data);
      onUpdate(data);
      if (data.status === "completed" || data.status === "failed") {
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
    throw new Error(err.detail || "영상 데이터를 불러오지 못했습니다.");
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
    throw new Error(err.detail || "발 배치 재계산에 실패했습니다.");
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
    throw new Error(err.detail || "레이아웃 재추출 시작에 실패했습니다.");
  }
  return res.json();
}

export async function reanalyzeVideo(videoId) {
  const res = await fetch(`/api/videos/${encodeURIComponent(videoId)}/reanalyze`, {
    method: "POST",
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "노트 재분석 시작에 실패했습니다.");
  }
  return res.json();
}
