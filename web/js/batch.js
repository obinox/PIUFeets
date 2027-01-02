import {
  cancelJob,
  clearFinishedJobs,
  enqueueReanalyzeBatch,
  enqueueYoutubeBatch,
  expandYoutubePlaylist,
  fetchQueueState,
  listVideos,
  retryAllFailed,
  retryJob,
  subscribeQueue,
  updateQueueConfig,
  uploadLocalBatch,
} from "./api.js";

const $ = (id) => document.getElementById(id);

const els = {
  summaryPill: $("queue-summary-pill"),
  inputTabs: $("input-tabs"),
  tabYoutube: $("tab-youtube"),
  tabLocal: $("tab-local"),
  tabReanalyze: $("tab-reanalyze"),
  ytUrlsInput: $("yt-urls-input"),
  ytOverwrite: $("yt-overwrite"),
  ytEnqueueBtn: $("yt-enqueue-btn"),
  ytExpandBtn: $("yt-expand-btn"),
  playlistPreview: $("playlist-preview"),
  playlistTitle: $("playlist-title"),
  playlistItems: $("playlist-items"),
  plSelectAll: $("pl-select-all"),
  plSelectNew: $("pl-select-new"),
  plCloseBtn: $("pl-close-btn"),
  plEnqueueBtn: $("pl-enqueue-btn"),
  mp4Dropzone: $("mp4-dropzone"),
  mp4BatchInput: $("mp4-batch-input"),
  mp4StagedList: $("mp4-staged-list"),
  mp4UploadBtn: $("mp4-upload-btn"),
  mp4ClearBtn: $("mp4-clear-btn"),
  cachedSearch: $("cached-search"),
  cachedRefreshBtn: $("cached-refresh-btn"),
  cachedSelectAll: $("cached-select-all"),
  cachedSelectNone: $("cached-select-none"),
  cachedSelectedCnt: $("cached-selected-cnt"),
  cachedList: $("cached-list"),
  cachedEnqueueBtn: $("cached-enqueue-btn"),
  feedback: $("batch-feedback"),
  feedbackSummary: $("batch-feedback-summary"),
  feedbackDetails: $("batch-feedback-details"),
  workersGroup: $("workers-group"),
  queuePauseBtn: $("queue-pause-btn"),
  queueFilterGroup: $("queue-filter-group"),
  retryFailedBtn: $("retry-failed-btn"),
  clearFinishedBtn: $("clear-finished-btn"),
  queueBanner: $("queue-banner"),
  queueList: $("batch-queue-list"),
};

const STATUS_META = {
  queued: { label: "대기", cls: "queued" },
  running: { label: "실행 중", cls: "running" },
  completed: { label: "완료", cls: "completed" },
  failed: { label: "실패", cls: "failed" },
  cancelled: { label: "취소됨", cls: "cancelled" },
};

const SOURCE_META = {
  youtube: "YT",
  local: "MP4",
  reanalyze: "재분석",
  reextract: "재추출",
};

const SKIP_REASON_LABEL = {
  duplicate_in_batch: "중복 URL",
  already_queued: "이미 대기/실행 중",
  already_cached: "이미 캐시됨",
};

const state = {
  queue: { max_workers: 2, paused: false, jobs: [] },
  filter: "all",
  stagedFiles: [],
  playlistItems: [],
  cachedVideos: [],
  selectedCachedIds: new Set(),
  lastCompletedCount: 0,
  unsubQueue: null,
  reconnectTimer: null,
};

function showFeedback(result, { isError = false, message = "" } = {}) {
  els.feedback.classList.remove("hidden", "error");
  els.feedbackDetails.innerHTML = "";
  if (isError) {
    els.feedback.classList.add("error");
    els.feedbackSummary.textContent = message || "요청 처리에 실패했습니다.";
    return;
  }
  const enq = result.enqueued?.length || 0;
  const skip = result.skipped?.length || 0;
  const err = result.errors?.length || 0;
  els.feedbackSummary.textContent = message || `등록 ${enq} · 건너뜀 ${skip} · 오류 ${err}`;
  for (const s of result.skipped || []) {
    const li = document.createElement("li");
    li.className = "muted";
    const reason = SKIP_REASON_LABEL[s.reason] || s.reason;
    li.textContent = `건너뜀 (${reason}): ${s.video_id || s.input}`;
    els.feedbackDetails.appendChild(li);
  }
  for (const e of result.errors || []) {
    const li = document.createElement("li");
    li.className = "err";
    li.textContent = `오류: ${e.input} — ${e.error}`;
    els.feedbackDetails.appendChild(li);
  }
}

function parseUrlTokens(text) {
  return (text || "")
    .split(/[\s,]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

// --- Tabs ---
els.inputTabs.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-tab]");
  if (!btn) return;
  const tab = btn.dataset.tab;
  for (const b of els.inputTabs.querySelectorAll("button")) {
    b.classList.toggle("active", b === btn);
  }
  els.tabYoutube.classList.toggle("hidden", tab !== "youtube");
  els.tabLocal.classList.toggle("hidden", tab !== "local");
  els.tabReanalyze.classList.toggle("hidden", tab !== "reanalyze");
  if (tab === "reanalyze") refreshCachedVideos();
});

// --- Tab 1: YouTube URLs / Playlist ---
els.ytEnqueueBtn.addEventListener("click", async () => {
  const urls = parseUrlTokens(els.ytUrlsInput.value);
  if (!urls.length) {
    showFeedback(null, { isError: true, message: "유튜브 URL을 하나 이상 입력해 주세요." });
    return;
  }
  els.ytEnqueueBtn.disabled = true;
  try {
    const res = await enqueueYoutubeBatch(urls, { overwrite: els.ytOverwrite.checked });
    showFeedback(res);
    if (res.errors.length === 0 && res.enqueued.length > 0) {
      els.ytUrlsInput.value = "";
    }
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  } finally {
    els.ytEnqueueBtn.disabled = false;
  }
});

function renderPlaylistPreview() {
  els.playlistItems.innerHTML = "";
  for (const item of state.playlistItems) {
    const row = document.createElement("label");
    row.className = "batch-check-row";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = !item.already_cached || els.ytOverwrite.checked;
    cb.dataset.videoId = item.video_id;

    const title = document.createElement("span");
    title.className = "check-title";
    title.textContent = item.title || item.video_id;
    title.title = item.title || item.video_id;

    row.appendChild(cb);
    row.appendChild(title);
    if (item.already_cached) {
      const tag = document.createElement("span");
      tag.className = "mini-tag cached";
      tag.textContent = "캐시됨";
      row.appendChild(tag);
    }
    els.playlistItems.appendChild(row);
  }
}

els.ytExpandBtn.addEventListener("click", async () => {
  const tokens = parseUrlTokens(els.ytUrlsInput.value);
  const url = tokens[0];
  if (!url) {
    showFeedback(null, { isError: true, message: "재생목록 URL을 입력해 주세요." });
    return;
  }
  els.ytExpandBtn.disabled = true;
  els.ytExpandBtn.textContent = "불러오는 중...";
  try {
    const data = await expandYoutubePlaylist(url);
    state.playlistItems = data.items || [];
    els.playlistTitle.textContent = `${data.playlist_title} (${state.playlistItems.length}곡)`;
    renderPlaylistPreview();
    els.playlistPreview.classList.remove("hidden");
    showFeedback(
      { enqueued: [], skipped: [], errors: [] },
      { message: `재생목록에서 ${state.playlistItems.length}개 영상을 찾았습니다.` }
    );
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  } finally {
    els.ytExpandBtn.disabled = false;
    els.ytExpandBtn.textContent = "재생목록 펼치기";
  }
});

els.plSelectAll.addEventListener("click", () => {
  for (const cb of els.playlistItems.querySelectorAll("input[type='checkbox']")) cb.checked = true;
});
els.plSelectNew.addEventListener("click", () => {
  const cachedSet = new Set(state.playlistItems.filter((x) => x.already_cached).map((x) => x.video_id));
  for (const cb of els.playlistItems.querySelectorAll("input[type='checkbox']")) {
    cb.checked = !cachedSet.has(cb.dataset.videoId);
  }
});
els.plCloseBtn.addEventListener("click", () => {
  els.playlistPreview.classList.add("hidden");
});
els.plEnqueueBtn.addEventListener("click", async () => {
  const selectedIds = new Set(
    Array.from(els.playlistItems.querySelectorAll("input[type='checkbox']:checked")).map(
      (cb) => cb.dataset.videoId
    )
  );
  const chosen = state.playlistItems.filter((it) => selectedIds.has(it.video_id));
  if (!chosen.length) {
    showFeedback(null, { isError: true, message: "추가할 영상을 선택해 주세요." });
    return;
  }
  const titles = {};
  for (const it of chosen) titles[it.video_id] = it.title;
  els.plEnqueueBtn.disabled = true;
  try {
    const res = await enqueueYoutubeBatch(
      chosen.map((it) => it.url),
      { overwrite: els.ytOverwrite.checked, titles }
    );
    showFeedback(res);
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  } finally {
    els.plEnqueueBtn.disabled = false;
  }
});

// --- Tab 2: Local MP4 batch upload ---
function renderStagedFiles() {
  els.mp4StagedList.innerHTML = "";
  state.stagedFiles.forEach((file, idx) => {
    const row = document.createElement("div");
    row.className = "batch-check-row";
    const name = document.createElement("span");
    name.className = "check-title";
    name.textContent = file.name;
    name.title = file.name;
    const size = document.createElement("span");
    size.className = "mono muted";
    size.style.fontSize = "11px";
    size.textContent = `${(file.size / (1024 * 1024)).toFixed(1)}MB`;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "btn compact-btn";
    rm.textContent = "제거";
    rm.addEventListener("click", () => {
      state.stagedFiles.splice(idx, 1);
      renderStagedFiles();
    });
    row.append(name, size, rm);
    els.mp4StagedList.appendChild(row);
  });
  const hasFiles = state.stagedFiles.length > 0;
  els.mp4UploadBtn.disabled = !hasFiles;
  els.mp4ClearBtn.disabled = !hasFiles;
}

function addLocalFiles(fileList) {
  for (const f of Array.from(fileList || [])) {
    if (!state.stagedFiles.some((x) => x.name === f.name && x.size === f.size)) {
      state.stagedFiles.push(f);
    }
  }
  renderStagedFiles();
}

els.mp4Dropzone.addEventListener("click", () => els.mp4BatchInput.click());
els.mp4Dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    els.mp4BatchInput.click();
  }
});
els.mp4BatchInput.addEventListener("change", () => {
  addLocalFiles(els.mp4BatchInput.files);
  els.mp4BatchInput.value = "";
});
els.mp4Dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.mp4Dropzone.classList.add("dragover");
});
els.mp4Dropzone.addEventListener("dragleave", () => {
  els.mp4Dropzone.classList.remove("dragover");
});
els.mp4Dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.mp4Dropzone.classList.remove("dragover");
  addLocalFiles(e.dataTransfer?.files);
});
els.mp4ClearBtn.addEventListener("click", () => {
  state.stagedFiles = [];
  renderStagedFiles();
});
els.mp4UploadBtn.addEventListener("click", async () => {
  if (!state.stagedFiles.length) return;
  els.mp4UploadBtn.disabled = true;
  els.mp4UploadBtn.textContent = "업로드 중...";
  try {
    const res = await uploadLocalBatch(state.stagedFiles);
    showFeedback(res);
    state.stagedFiles = [];
    renderStagedFiles();
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  } finally {
    els.mp4UploadBtn.textContent = "선택 파일 일괄 분석";
    renderStagedFiles();
  }
});

// --- Tab 3: Cached songs reanalyze ---
function renderCachedList() {
  const q = (els.cachedSearch.value || "").trim().toLowerCase();
  els.cachedList.innerHTML = "";
  const filtered = state.cachedVideos.filter(
    (v) => !q || (v.title || "").toLowerCase().includes(q) || v.video_id.toLowerCase().includes(q)
  );
  for (const v of filtered) {
    const row = document.createElement("label");
    row.className = "batch-check-row";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selectedCachedIds.has(v.video_id);
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedCachedIds.add(v.video_id);
      else state.selectedCachedIds.delete(v.video_id);
      updateCachedSelectionUI();
    });

    const title = document.createElement("span");
    title.className = "check-title";
    title.textContent = (v.title || v.video_id).replace(/^\s*\[[^\]]+\]\s*/, "");
    title.title = v.title || v.video_id;

    const src = document.createElement("span");
    src.className = "mini-tag";
    src.textContent = v.source_type === "local" ? "MP4" : "YT";

    row.append(cb, title, src);
    els.cachedList.appendChild(row);
  }
  updateCachedSelectionUI();
}

function updateCachedSelectionUI() {
  const cnt = state.selectedCachedIds.size;
  els.cachedSelectedCnt.textContent = `${cnt}곡 선택`;
  els.cachedEnqueueBtn.disabled = cnt === 0;
}

async function refreshCachedVideos() {
  try {
    state.cachedVideos = await listVideos();
    renderCachedList();
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  }
}

els.cachedSearch.addEventListener("input", renderCachedList);
els.cachedRefreshBtn.addEventListener("click", refreshCachedVideos);
els.cachedSelectAll.addEventListener("click", () => {
  const q = (els.cachedSearch.value || "").trim().toLowerCase();
  for (const v of state.cachedVideos) {
    if (!q || (v.title || "").toLowerCase().includes(q)) state.selectedCachedIds.add(v.video_id);
  }
  renderCachedList();
});
els.cachedSelectNone.addEventListener("click", () => {
  state.selectedCachedIds.clear();
  renderCachedList();
});
els.cachedEnqueueBtn.addEventListener("click", async () => {
  const ids = Array.from(state.selectedCachedIds);
  if (!ids.length) return;
  els.cachedEnqueueBtn.disabled = true;
  try {
    const res = await enqueueReanalyzeBatch(ids);
    showFeedback(res);
    state.selectedCachedIds.clear();
    renderCachedList();
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  } finally {
    updateCachedSelectionUI();
  }
});

// --- Queue controls & rendering ---
els.workersGroup.addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-workers]");
  if (!btn) return;
  const n = Number(btn.dataset.workers);
  try {
    const qState = await updateQueueConfig({ max_workers: n });
    applyQueueState(qState);
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  }
});

els.queuePauseBtn.addEventListener("click", async () => {
  try {
    const qState = await updateQueueConfig({ paused: !state.queue.paused });
    applyQueueState(qState);
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  }
});

els.queueFilterGroup.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-filter]");
  if (!btn) return;
  state.filter = btn.dataset.filter;
  for (const b of els.queueFilterGroup.querySelectorAll("button")) {
    b.classList.toggle("active", b === btn);
  }
  renderQueueList();
});

els.retryFailedBtn.addEventListener("click", async () => {
  try {
    const res = await retryAllFailed();
    showFeedback({ enqueued: res.retried || [], skipped: [], errors: [] }, { message: `${(res.retried || []).length}개 작업을 다시 대기열에 추가했습니다.` });
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  }
});

els.clearFinishedBtn.addEventListener("click", async () => {
  try {
    const res = await clearFinishedJobs();
    showFeedback({ enqueued: [], skipped: [], errors: [] }, { message: `완료·실패·취소 항목 ${res.cleared || 0}개를 정리했습니다.` });
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  }
});

function matchesFilter(job) {
  if (state.filter === "active") return job.status === "queued" || job.status === "running";
  if (state.filter === "completed") return job.status === "completed";
  if (state.filter === "failed") return job.status === "failed" || job.status === "cancelled";
  return true;
}

function renderQueueList() {
  const jobs = state.queue.jobs || [];
  let running = 0;
  let queued = 0;
  let completed = 0;
  let failedOrCancelled = 0;
  for (const j of jobs) {
    if (j.status === "running") running++;
    else if (j.status === "queued") queued++;
    else if (j.status === "completed") completed++;
    else failedOrCancelled++;
  }

  els.summaryPill.textContent = `실행 ${running} · 대기 ${queued} · 완료 ${completed}`;
  els.retryFailedBtn.disabled = failedOrCancelled === 0;
  els.clearFinishedBtn.disabled = completed + failedOrCancelled === 0;

  if (state.queue.paused) {
    els.queueBanner.textContent = "큐가 일시정지되어 있습니다. 대기 중인 작업은 '재개'를 누르면 시작됩니다.";
    els.queueBanner.classList.remove("hidden");
  } else {
    els.queueBanner.classList.add("hidden");
  }

  const visible = jobs.filter(matchesFilter);
  els.queueList.innerHTML = "";
  if (!visible.length) {
    const empty = document.createElement("div");
    empty.className = "batch-empty";
    empty.textContent = jobs.length
      ? "선택한 상태 필터에 해당하는 작업이 없습니다."
      : "아직 등록된 분석 작업이 없습니다. 왼쪽에서 유튜브 URL, 재생목록, MP4 또는 캐시곡을 추가해 보세요.";
    els.queueList.appendChild(empty);
    return;
  }

  for (const job of visible) {
    const st = STATUS_META[job.status] || { label: job.status, cls: "" };
    const card = document.createElement("article");
    card.className = `job-card status-${st.cls}`;

    const head = document.createElement("div");
    head.className = "job-card-head";

    const badge = document.createElement("span");
    badge.className = `job-status-badge ${st.cls}`;
    badge.textContent = st.label;

    const srcTag = document.createElement("span");
    srcTag.className = "mini-tag";
    srcTag.textContent = SOURCE_META[job.source_type] || job.source_type;

    const title = document.createElement("span");
    title.className = "job-card-title";
    title.textContent = job.title || job.video_id || job.source_label || job.job_id;
    title.title = job.title || job.source_label || job.job_id;

    const pct = document.createElement("span");
    pct.className = "job-card-pct mono";
    pct.textContent = `${Math.round((job.progress || 0) * 100)}%`;

    head.append(badge, srcTag, title, pct);
    card.appendChild(head);

    const bar = document.createElement("div");
    bar.className = "job-card-bar";
    const fill = document.createElement("div");
    fill.className = `job-card-fill ${st.cls}`;
    fill.style.width = `${Math.round((job.progress || 0) * 100)}%`;
    bar.appendChild(fill);
    card.appendChild(bar);

    const foot = document.createElement("div");
    foot.className = "job-card-foot";

    const msg = document.createElement("span");
    msg.className = `job-card-msg${job.status === "failed" ? " err" : ""}`;
    msg.textContent = job.status === "failed" && job.error ? job.error : job.message || "";
    msg.title = msg.textContent;
    foot.appendChild(msg);

    const actions = document.createElement("div");
    actions.className = "job-card-actions";
    if (job.status === "completed" && job.video_id) {
      const openLink = document.createElement("a");
      openLink.className = "btn primary compact-btn link-btn";
      openLink.href = `/?v=${encodeURIComponent(job.video_id)}`;
      openLink.textContent = "뷰어에서 열기";
      actions.appendChild(openLink);
    } else if (job.status === "queued" || job.status === "running") {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "btn compact-btn";
      cancelBtn.textContent = "취소";
      cancelBtn.addEventListener("click", () => {
        cancelJob(job.job_id).catch((err) => showFeedback(null, { isError: true, message: err.message }));
      });
      actions.appendChild(cancelBtn);
    } else if (job.status === "failed" || job.status === "cancelled") {
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "btn compact-btn";
      retryBtn.textContent = "재시도";
      retryBtn.addEventListener("click", () => {
        retryJob(job.job_id).catch((err) => showFeedback(null, { isError: true, message: err.message }));
      });
      actions.appendChild(retryBtn);
    }
    foot.appendChild(actions);
    card.appendChild(foot);
    els.queueList.appendChild(card);
  }
}

function applyQueueState(qState) {
  if (!qState) return;
  const prevDone = state.lastCompletedCount;
  state.queue = qState;
  const curDone = (qState.jobs || []).filter((j) => j.status === "completed").length;
  state.lastCompletedCount = curDone;

  for (const b of els.workersGroup.querySelectorAll("button[data-workers]")) {
    b.classList.toggle("active", Number(b.dataset.workers) === qState.max_workers);
  }
  els.queuePauseBtn.textContent = qState.paused ? "재개" : "일시정지";
  els.queuePauseBtn.classList.toggle("active-toggle", Boolean(qState.paused));

  renderQueueList();
  if (curDone > prevDone) {
    refreshCachedVideos();
  }
}

function connectQueueStream() {
  if (state.unsubQueue) state.unsubQueue();
  state.unsubQueue = subscribeQueue(
    (qState) => applyQueueState(qState),
    {
      onError: () => {
        if (state.unsubQueue) state.unsubQueue();
        clearTimeout(state.reconnectTimer);
        state.reconnectTimer = setTimeout(connectQueueStream, 2000);
      },
    }
  );
}

fetchQueueState()
  .then((qState) => applyQueueState(qState))
  .catch(() => {});
refreshCachedVideos();
connectQueueStream();
