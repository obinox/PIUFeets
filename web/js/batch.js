import {
  applySimfileBatch,
  cancelJob,
  clearFinishedJobs,
  enqueueReanalyzeBatch,
  enqueueYoutubeBatch,
  expandYoutubePlaylist,
  fetchQueueState,
  fetchSimfileBatchPreview,
  listVideos,
  retryAllFailed,
  retryJob,
  searchSimfiles,
  subscribeQueue,
  updateQueueConfig,
  uploadLocalBatch,
} from "./api.js";
import { applyI18n, initI18n, t } from "./i18n.js";

const $ = (id) => document.getElementById(id);

const els = {
  summaryPill: $("queue-summary-pill"),
  inputTabs: $("input-tabs"),
  tabYoutube: $("tab-youtube"),
  tabLocal: $("tab-local"),
  tabReanalyze: $("tab-reanalyze"),
  tabSimfile: $("tab-simfile"),
  sscBatchSearch: $("ssc-batch-search"),
  sscBatchRefreshBtn: $("ssc-batch-refresh-btn"),
  sscBatchOnlyVision: $("ssc-batch-only-vision"),
  sscSelectMatched: $("ssc-select-matched"),
  sscSelectAll: $("ssc-select-all"),
  sscSelectNone: $("ssc-select-none"),
  sscSelectedCnt: $("ssc-selected-cnt"),
  sscBatchList: $("ssc-batch-list"),
  sscBatchApplyBtn: $("ssc-batch-apply-btn"),
  simfileModal: $("simfile-modal"),
  simfileCurrentBadge: $("simfile-current-badge"),
  simfileCloseBtn: $("simfile-close-btn"),
  simfileSearch: $("simfile-search"),
  simfileIncludeUcs: $("simfile-include-ucs"),
  simfileSongList: $("simfile-song-list"),
  simfileChartAssign: $("simfile-chart-assign"),
  simfileSpeedScale: $("simfile-speed-scale"),
  simfileSpeedVal: $("simfile-speed-val"),
  simfileApplyNowBtn: $("simfile-apply-now-btn"),
  simfileApplyBtn: $("simfile-apply-btn"),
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

const STATUS_CLS = {
  queued: "queued",
  running: "running",
  completed: "completed",
  failed: "failed",
  cancelled: "cancelled",
};

function getStatusMeta(status) {
  const cls = STATUS_CLS[status];
  if (!cls) return { label: status, cls: "" };
  return { label: t(`batch.status.${status}`, null, status), cls };
}

function getSourceLabel(sourceType) {
  if (sourceType === "youtube") return t("batch.src_yt", null, "YT");
  if (sourceType === "local") return t("batch.src_mp4", null, "MP4");
  if (sourceType === "reanalyze") return t("batch.job_kind.reanalyze", null, "재분석");
  if (sourceType === "reextract") return t("batch.job_kind.reextract", null, "재추출");
  return sourceType;
}

function getSkipReasonLabel(reason) {
  if (reason === "duplicate_in_batch" || reason === "already_queued" || reason === "already_cached") {
    return t(`batch.skip_reason.${reason}`, null, reason);
  }
  return reason;
}

const state = {
  queue: { max_workers: 2, paused: false, jobs: [] },
  filter: "all",
  stagedFiles: [],
  playlistItems: [],
  cachedVideos: [],
  selectedCachedIds: new Set(),
  simfileAvailable: true,
  simfileItems: [],
  simfileInitialized: false,
  selectedSscIds: new Set(),
  manualSscOverrides: new Map(), // video_id -> { path, title, chart_assignments, chart_labels, speed_scale }
  lastCompletedCount: 0,
  unsubQueue: null,
  reconnectTimer: null,
};

function showFeedback(result, { isError = false, message = "" } = {}) {
  els.feedback.classList.remove("hidden", "error");
  els.feedbackDetails.innerHTML = "";
  if (isError) {
    els.feedback.classList.add("error");
    els.feedbackSummary.textContent = message || t("batch.feedback_error_default", null, "요청 처리에 실패했습니다.");
    return;
  }
  const enq = result.enqueued?.length || 0;
  const skip = result.skipped?.length || 0;
  const err = result.errors?.length || 0;
  els.feedbackSummary.textContent =
    message ||
    t("batch.feedback_summary", { enqueued: enq, skipped: skip, errors: err }, `등록 ${enq} · 건너뜀 ${skip} · 오류 ${err}`);
  for (const s of result.skipped || []) {
    const li = document.createElement("li");
    li.className = "muted";
    const reason = getSkipReasonLabel(s.reason);
    li.textContent = t(
      "batch.feedback_skipped",
      { reason, target: s.video_id || s.input },
      `건너뜀 (${reason}): ${s.video_id || s.input}`
    );
    els.feedbackDetails.appendChild(li);
  }
  for (const e of result.errors || []) {
    const li = document.createElement("li");
    li.className = "err";
    li.textContent = t("batch.feedback_error", { input: e.input, error: e.error }, `오류: ${e.input} — ${e.error}`);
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
  els.tabSimfile?.classList.toggle("hidden", tab !== "simfile");
  if (tab === "reanalyze") refreshCachedVideos();
  if (tab === "simfile") refreshSimfilePreview();
});

// --- Tab 1: YouTube URLs / Playlist ---
els.ytEnqueueBtn.addEventListener("click", async () => {
  const urls = parseUrlTokens(els.ytUrlsInput.value);
  if (!urls.length) {
    showFeedback(null, { isError: true, message: t("batch.err_need_yt_url", null, "유튜브 URL을 하나 이상 입력해 주세요.") });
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
      tag.textContent = t("batch.pl_cached_tag", null, "캐시됨");
      row.appendChild(tag);
    }
    els.playlistItems.appendChild(row);
  }
}

els.ytExpandBtn.addEventListener("click", async () => {
  const tokens = parseUrlTokens(els.ytUrlsInput.value);
  const url = tokens[0];
  if (!url) {
    showFeedback(null, { isError: true, message: t("batch.err_need_playlist_url", null, "재생목록 URL을 입력해 주세요.") });
    return;
  }
  els.ytExpandBtn.disabled = true;
  els.ytExpandBtn.textContent = t("batch.yt_expanding", null, "불러오는 중...");
  try {
    const data = await expandYoutubePlaylist(url);
    state.playlistItems = data.items || [];
    els.playlistTitle.textContent = t("batch.pl_title", { title: data.playlist_title, count: state.playlistItems.length }, `${data.playlist_title} (${state.playlistItems.length}곡)`);
    renderPlaylistPreview();
    els.playlistPreview.classList.remove("hidden");
    showFeedback(
      { enqueued: [], skipped: [], errors: [] },
      { message: t("batch.pl_found", { count: state.playlistItems.length }, `재생목록에서 ${state.playlistItems.length}개 영상을 찾았습니다.`) }
    );
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  } finally {
    els.ytExpandBtn.disabled = false;
    els.ytExpandBtn.textContent = t("batch.yt_expand", null, "재생목록 펼치기");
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
    showFeedback(null, { isError: true, message: t("batch.err_select_video", null, "추가할 영상을 선택해 주세요.") });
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
    rm.textContent = t("batch.mp4_remove", null, "제거");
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
  els.mp4UploadBtn.textContent = t("batch.mp4_uploading", null, "업로드 중...");
  try {
    const res = await uploadLocalBatch(state.stagedFiles);
    showFeedback(res);
    state.stagedFiles = [];
    renderStagedFiles();
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  } finally {
    els.mp4UploadBtn.textContent = t("batch.mp4_upload", null, "선택 파일 일괄 분석");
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
    src.textContent = v.source_type === "local" ? t("batch.src_mp4", null, "MP4") : t("batch.src_yt", null, "YT");

    row.append(cb, title, src);
    els.cachedList.appendChild(row);
  }
  updateCachedSelectionUI();
}

function updateCachedSelectionUI() {
  const cnt = state.selectedCachedIds.size;
  els.cachedSelectedCnt.textContent = t("batch.selected_count", { count: cnt }, `${cnt}곡 선택`);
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

// --- Tab 4: Batch SSC auto-match & linking ---
function extractDefaultSimfileQuery(rawTitle) {
  const cleaned = String(rawTitle || "").normalize("NFKC").replace(/\[[^\]]*\]/g, " ");
  const parenRe = /\(([^)]*)\)/g;
  let m;
  while ((m = parenRe.exec(cleaned)) !== null) {
    const inner = (m[1] || "").trim();
    if (!inner) continue;
    if (!/[A-Za-z]/.test(inner) || /[가-힣]/.test(inner)) continue;
    if (/^\d+$|SHD\d+|EZ2ON|BEMANI|OFFICIAL|VER\.|SHORT\s*CUT|FULL\s*SONG|REMIX|CO[\s\-_]?OP/i.test(inner)) continue;
    return inner;
  }
  return cleaned
    .replace(/\([^)]*\)/g, " ")
    .replace(/\b(?:CO[\s\-_]?OP\s*(?:X?\s*[234]\s*P?|\(\s*[234]\s*\))?|SP\s*\d{1,2}|DP\s*\d{1,2}|[SD]\s*\d{1,2}|HD\s*\d{1,2})\b/gi, " ")
    .replace(/[,/|]+/g, " ")
    .replace(/\s+/g, " ")
    .replace(/[\s:\-]+$/g, "")
    .trim();
}

function getEffectiveSscMatch(item) {
  return state.manualSscOverrides.get(item.video_id) || item.auto_match || null;
}

function updateSscSelectionUI() {
  const cnt = state.selectedSscIds.size;
  if (els.sscSelectedCnt) els.sscSelectedCnt.textContent = t("batch.selected_count", { count: cnt }, `${cnt}곡 선택`);
  if (els.sscBatchApplyBtn) els.sscBatchApplyBtn.disabled = cnt === 0;
}

function renderSimfileBatchList() {
  if (!els.sscBatchList) return;
  els.sscBatchList.innerHTML = "";
  if (!state.simfileAvailable) {
    els.sscBatchList.innerHTML =
      `<div class="simfile-empty">${t("simfile.no_local_clone_short", null, "로컬 data/PIU-Simfiles 클론이 없습니다.")}</div>`;
    updateSscSelectionUI();
    return;
  }
  const q = (els.sscBatchSearch?.value || "").trim().toLowerCase();
  const onlyVision = Boolean(els.sscBatchOnlyVision?.checked);
  const filtered = state.simfileItems.filter((it) => {
    if (onlyVision && it.current_source === "simfile") return false;
    if (!q) return true;
    const match = getEffectiveSscMatch(it);
    return (
      (it.title || "").toLowerCase().includes(q) ||
      it.video_id.toLowerCase().includes(q) ||
      (match?.title || "").toLowerCase().includes(q)
    );
  });

  if (!filtered.length) {
    els.sscBatchList.innerHTML = `<div class="simfile-empty">${t("batch.ssc_no_cached", null, "조건에 맞는 캐시곡이 없습니다.")}</div>`;
    updateSscSelectionUI();
    return;
  }

  for (const item of filtered) {
    const match = getEffectiveSscMatch(item);
    const isManual = state.manualSscOverrides.has(item.video_id);
    const row = document.createElement("div");
    row.className = "ssc-batch-row";

    const main = document.createElement("div");
    main.className = "ssc-row-main";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.disabled = !match;
    cb.checked = Boolean(match) && state.selectedSscIds.has(item.video_id);
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedSscIds.add(item.video_id);
      else state.selectedSscIds.delete(item.video_id);
      updateSscSelectionUI();
    });

    const title = document.createElement("span");
    title.className = "check-title";
    title.textContent = (item.title || item.video_id).replace(/^\s*\[[^\]]+\]\s*/, "");
    title.title = item.title || item.video_id;

    const srcTag = document.createElement("span");
    srcTag.className = `mini-tag${item.current_source === "simfile" ? " simfile" : ""}`;
    srcTag.textContent = item.current_source === "simfile" ? t("simfile.badge_ssc", null, "SSC") : t("simfile.badge_vision", null, "비전");

    main.append(cb, title, srcTag);

    const sub = document.createElement("div");
    sub.className = "ssc-row-sub";

    const matchEl = document.createElement("span");
    if (match) {
      matchEl.className = "ssc-match-text ssc-match-ok mono";
      matchEl.textContent = `${isManual ? t("batch.ssc_tag_manual", null, "지정") : t("batch.ssc_tag_auto", null, "매칭")}: ${match.title} · ${match.chart_labels || ""}`;
      matchEl.title = `${match.path} (${match.chart_labels || ""})`;
    } else {
      matchEl.className = "ssc-match-text ssc-match-miss";
      matchEl.textContent = t("batch.ssc_no_match", null, "자동 매칭 없음");
    }

    const pickBtn = document.createElement("button");
    pickBtn.type = "button";
    pickBtn.className = "btn compact-btn";
    pickBtn.textContent = match ? t("batch.ssc_btn_change", null, "변경") : t("batch.ssc_btn_search", null, "검색");
    pickBtn.addEventListener("click", () => openBatchSimfileModal(item));

    sub.append(matchEl, pickBtn);
    row.append(main, sub);
    els.sscBatchList.appendChild(row);
  }
  updateSscSelectionUI();
}

async function refreshSimfilePreview({ autoSelectUnlinked = false } = {}) {
  if (!els.sscBatchList) return;
  els.sscBatchList.innerHTML = `<div class="simfile-empty">${t("batch.ssc_searching", null, "자동 매칭 검색 중...")}</div>`;
  try {
    const data = await fetchSimfileBatchPreview();
    state.simfileAvailable = Boolean(data.available);
    state.simfileItems = data.items || [];
    if (autoSelectUnlinked || !state.simfileInitialized) {
      state.simfileInitialized = true;
      state.selectedSscIds.clear();
      for (const it of state.simfileItems) {
        if (it.current_source !== "simfile" && getEffectiveSscMatch(it)) {
          state.selectedSscIds.add(it.video_id);
        }
      }
    }
    renderSimfileBatchList();
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
    els.sscBatchList.innerHTML = `<div class="simfile-empty">${err.message}</div>`;
  }
}

els.sscBatchSearch?.addEventListener("input", renderSimfileBatchList);
els.sscBatchOnlyVision?.addEventListener("change", renderSimfileBatchList);
els.sscBatchRefreshBtn?.addEventListener("click", () => refreshSimfilePreview({ autoSelectUnlinked: true }));
els.sscSelectMatched?.addEventListener("click", () => {
  state.selectedSscIds.clear();
  for (const it of state.simfileItems) {
    if (it.current_source !== "simfile" && getEffectiveSscMatch(it)) {
      state.selectedSscIds.add(it.video_id);
    }
  }
  renderSimfileBatchList();
});
els.sscSelectAll?.addEventListener("click", () => {
  for (const it of state.simfileItems) {
    if (getEffectiveSscMatch(it)) state.selectedSscIds.add(it.video_id);
  }
  renderSimfileBatchList();
});
els.sscSelectNone?.addEventListener("click", () => {
  state.selectedSscIds.clear();
  renderSimfileBatchList();
});

async function executeSscBatchApply(items) {
  if (!items.length) return;
  const res = await applySimfileBatch(items, { strict: false });
  const appList = res.applied || [];
  const skipList = res.skipped || [];
  const errList = res.errors || [];
  els.feedback.classList.remove("hidden", "error");
  els.feedbackDetails.innerHTML = "";
  els.feedbackSummary.textContent = t(
    "batch.ssc_feedback_summary",
    { applied: appList.length, skipped: skipList.length, errors: errList.length },
    `SSC 연결 ${appList.length} · 건너뜀 ${skipList.length} · 오류 ${errList.length}`
  );
  for (const a of appList) {
    const li = document.createElement("li");
    li.className = "muted";
    const ms = Math.round((a.delta_t || 0) * 1000);
    const syncStr = `${ms >= 0 ? "+" : ""}${ms}`;
    li.textContent = t(
      "batch.ssc_feedback_applied",
      { title: a.song_title, charts: a.chart_labels, notes: a.note_count, sync: syncStr, z: a.z_score },
      `연결: ${a.song_title} · ${a.chart_labels} (${a.note_count}노트, ${syncStr}ms, Z=${a.z_score})`
    );
    els.feedbackDetails.appendChild(li);
  }
  for (const s of skipList) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = t(
      "batch.ssc_feedback_skipped",
      { reason: s.reason, id: s.video_id },
      `건너뜀 (${s.reason}): ${s.video_id}`
    );
    els.feedbackDetails.appendChild(li);
  }
  for (const e of errList) {
    const li = document.createElement("li");
    li.className = "err";
    li.textContent = t("batch.ssc_feedback_error", { id: e.video_id, error: e.error }, `오류: ${e.video_id} — ${e.error}`);
    els.feedbackDetails.appendChild(li);
  }
  for (const a of appList) {
    state.selectedSscIds.delete(a.video_id);
    state.manualSscOverrides.delete(a.video_id);
  }
  await refreshSimfilePreview();
}

els.sscBatchApplyBtn?.addEventListener("click", async () => {
  const payload = [];
  for (const it of state.simfileItems) {
    if (!state.selectedSscIds.has(it.video_id)) continue;
    const match = getEffectiveSscMatch(it);
    if (!match) continue;
    payload.push({
      video_id: it.video_id,
      song_path: match.path,
      chart_assignments: match.chart_assignments,
      speed_scale: match.speed_scale || 1.0,
    });
  }
  if (!payload.length) return;
  els.sscBatchApplyBtn.disabled = true;
  els.sscBatchApplyBtn.textContent = t("batch.ssc_applying_btn", { count: payload.length }, `연결 중... (${payload.length}곡)`);
  try {
    await executeSscBatchApply(payload);
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  } finally {
    els.sscBatchApplyBtn.textContent = t("batch.ssc_apply_btn", null, "선택 곡 SSC 일괄 연결");
    updateSscSelectionUI();
  }
});

// Manual per-row SSC override modal
const sscModalState = {
  targetItem: null,
  selectedSong: null,
  assignments: {},
  searchTimer: null,
  busy: false,
};

function renderModalChartSelectors() {
  const box = els.simfileChartAssign;
  const target = sscModalState.targetItem;
  const song = sscModalState.selectedSong;
  if (!box || !target || !song) {
    box?.classList.add("hidden");
    if (box) box.innerHTML = "";
    if (els.simfileApplyBtn) els.simfileApplyBtn.disabled = true;
    if (els.simfileApplyNowBtn) els.simfileApplyNowBtn.disabled = true;
    return;
  }
  const includeUcs = Boolean(els.simfileIncludeUcs?.checked);
  const allCharts = song.charts || [];
  const filtered = includeUcs ? allCharts : allCharts.filter((c) => c.o === 1);
  const usable = filtered.length ? filtered : allCharts;
  const isCoop = target.layout_type === "coop_2" || target.layout_type === "coop_3";
  const rows = isCoop
    ? [{ key: "coop", label: `CO-OP (${target.playfields.length}P)` }]
    : target.playfields.map((pf) => ({ key: pf.id, label: `${pf.label} (${pf.mode})` }));

  box.classList.remove("hidden");
  box.innerHTML = "";
  sscModalState.assignments = {};
  for (const row of rows) {
    const wrap = document.createElement("div");
    wrap.className = "simfile-assign-row";
    const lbl = document.createElement("span");
    lbl.textContent = row.label;
    const sel = document.createElement("select");
    sel.className = "select compact";

    const matching = isCoop
      ? usable.filter((c) => c.t === (target.layout_type === "coop_3" ? "c3" : "c2"))
      : target.layout_type === "double"
        ? usable.filter((c) => c.t === "d" || c.t === "hd")
        : usable.filter((c) => c.t === "s");
    const list = matching.length ? matching : usable;
    for (const c of list) {
      const opt = document.createElement("option");
      opt.value = String(c.i);
      opt.textContent = `${c.l}${c.d && c.d !== c.l ? ` (${c.d})` : ""}${c.o ? "" : t("simfile.unofficial_suffix", null, " · 비공식")}`;
      sel.appendChild(opt);
    }
    if (list.length) sscModalState.assignments[row.key] = list[0].i;
    sel.addEventListener("change", () => {
      sscModalState.assignments[row.key] = Number(sel.value);
    });
    wrap.append(lbl, sel);
    box.appendChild(wrap);
  }
  const hasAssign = Object.keys(sscModalState.assignments).length > 0;
  if (els.simfileApplyBtn) els.simfileApplyBtn.disabled = !hasAssign;
  if (els.simfileApplyNowBtn) els.simfileApplyNowBtn.disabled = !hasAssign;
}

async function runModalSimfileSearch(query) {
  if (!els.simfileSongList || !sscModalState.targetItem) return;
  els.simfileSongList.innerHTML = `<div class="simfile-empty">${t("simfile.searching", null, "검색 중...")}</div>`;
  try {
    const lt = sscModalState.targetItem.layout_type;
    const mode = lt === "coop_2" || lt === "coop_3" ? "coop" : lt === "double" ? "double" : "single";
    const data = await searchSimfiles(query, query.trim() ? null : mode, 30);
    if (!data.available) {
      els.simfileSongList.innerHTML = `<div class="simfile-empty">${t("simfile.no_local_clone_short", null, "로컬 data/PIU-Simfiles 클론이 없습니다.")}</div>`;
      return;
    }
    const songs = data.songs || [];
    if (!songs.length) {
      els.simfileSongList.innerHTML = `<div class="simfile-empty">${t("simfile.no_match", null, "일치하는 곡이 없습니다.")}</div>`;
      return;
    }
    els.simfileSongList.innerHTML = "";
    for (const song of songs) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "simfile-song-item";
      if (sscModalState.selectedSong?.path === song.path) btn.classList.add("active");
      const titleEl = document.createElement("span");
      titleEl.textContent = song.title;
      const metaEl = document.createElement("span");
      metaEl.className = "simfile-song-meta mono";
      metaEl.textContent = `${song.artist || ""} · ${song.series}`;
      btn.append(titleEl, metaEl);
      btn.addEventListener("click", () => {
        sscModalState.selectedSong = song;
        for (const el of els.simfileSongList.querySelectorAll(".simfile-song-item")) {
          el.classList.toggle("active", el === btn);
        }
        renderModalChartSelectors();
      });
      els.simfileSongList.appendChild(btn);
    }
  } catch (err) {
    els.simfileSongList.innerHTML = `<div class="simfile-empty">${err.message}</div>`;
  }
}

function openBatchSimfileModal(item) {
  if (!els.simfileModal) return;
  sscModalState.targetItem = item;
  sscModalState.selectedSong = null;
  const curMatch = getEffectiveSscMatch(item);
  if (els.simfileCurrentBadge) {
    els.simfileCurrentBadge.classList.toggle("is-simfile", item.current_source === "simfile");
    els.simfileCurrentBadge.textContent = (item.title || item.video_id).replace(/^\s*\[[^\]]+\]\s*/, "").slice(0, 28);
  }
  const initScale = curMatch?.speed_scale || 1.0;
  if (els.simfileSpeedScale) els.simfileSpeedScale.value = String(initScale);
  if (els.simfileSpeedVal) els.simfileSpeedVal.textContent = `${Number(initScale).toFixed(2)}x`;
  if (els.simfileSearch) {
    els.simfileSearch.value = curMatch?.title || extractDefaultSimfileQuery(item.title || "");
  }
  renderModalChartSelectors();
  els.simfileModal.classList.remove("hidden");
  runModalSimfileSearch(els.simfileSearch?.value || "");
}

function closeBatchSimfileModal() {
  if (sscModalState.busy) return;
  els.simfileModal?.classList.add("hidden");
}

function buildManualChartLabels(song, assignments) {
  const byIdx = new Map((song.charts || []).map((c) => [c.i, c.l || c.d || `#${c.i}`]));
  return Object.keys(assignments)
    .sort()
    .map((k) => byIdx.get(assignments[k]) || "")
    .filter(Boolean)
    .join(", ");
}

els.simfileCloseBtn?.addEventListener("click", closeBatchSimfileModal);
els.simfileModal?.addEventListener("click", (ev) => {
  if (ev.target === els.simfileModal) closeBatchSimfileModal();
});
els.simfileIncludeUcs?.addEventListener("change", renderModalChartSelectors);
els.simfileSpeedScale?.addEventListener("input", () => {
  if (els.simfileSpeedVal) {
    els.simfileSpeedVal.textContent = `${Number(els.simfileSpeedScale.value).toFixed(2)}x`;
  }
});
els.simfileSearch?.addEventListener("input", () => {
  clearTimeout(sscModalState.searchTimer);
  sscModalState.searchTimer = setTimeout(() => {
    runModalSimfileSearch(els.simfileSearch.value);
  }, 180);
});
els.simfileApplyBtn?.addEventListener("click", () => {
  const target = sscModalState.targetItem;
  const song = sscModalState.selectedSong;
  if (!target || !song) return;
  const speedScale = Number(els.simfileSpeedScale?.value || 1.0);
  state.manualSscOverrides.set(target.video_id, {
    song_id: song.id,
    path: song.path,
    title: song.title,
    chart_assignments: { ...sscModalState.assignments },
    chart_labels: buildManualChartLabels(song, sscModalState.assignments),
    speed_scale: speedScale,
  });
  state.selectedSscIds.add(target.video_id);
  closeBatchSimfileModal();
  renderSimfileBatchList();
});
els.simfileApplyNowBtn?.addEventListener("click", async () => {
  if (sscModalState.busy) return;
  const target = sscModalState.targetItem;
  const song = sscModalState.selectedSong;
  if (!target || !song) return;
  const speedScale = Number(els.simfileSpeedScale?.value || 1.0);
  let ok = false;
  try {
    sscModalState.busy = true;
    els.simfileApplyNowBtn.disabled = true;
    els.simfileApplyNowBtn.textContent = t("simfile.batch_applying_now", null, "연결 중...");
    if (els.simfileApplyBtn) els.simfileApplyBtn.disabled = true;
    if (els.simfileCloseBtn) els.simfileCloseBtn.disabled = true;
    await executeSscBatchApply([
      {
        video_id: target.video_id,
        song_path: song.path,
        chart_assignments: { ...sscModalState.assignments },
        speed_scale: speedScale,
      },
    ]);
    ok = true;
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  } finally {
    sscModalState.busy = false;
    els.simfileApplyNowBtn.disabled = false;
    els.simfileApplyNowBtn.textContent = t("simfile.batch_apply_now", null, "이 곡 즉시 연결");
    if (els.simfileApplyBtn) els.simfileApplyBtn.disabled = false;
    if (els.simfileCloseBtn) els.simfileCloseBtn.disabled = false;
    if (ok) closeBatchSimfileModal();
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
    showFeedback({ enqueued: res.retried || [], skipped: [], errors: [] }, { message: t("batch.retried_msg", { count: (res.retried || []).length }, `${(res.retried || []).length}개 작업을 다시 대기열에 추가했습니다.`) });
  } catch (err) {
    showFeedback(null, { isError: true, message: err.message });
  }
});

els.clearFinishedBtn.addEventListener("click", async () => {
  try {
    const res = await clearFinishedJobs();
    showFeedback({ enqueued: [], skipped: [], errors: [] }, { message: t("batch.cleared_msg", { count: res.cleared || 0 }, `완료·실패·취소 항목 ${res.cleared || 0}개를 정리했습니다.`) });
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

  els.summaryPill.textContent = t("batch.summary_pill", { running, queued, completed }, `실행 ${running} · 대기 ${queued} · 완료 ${completed}`);
  els.retryFailedBtn.disabled = failedOrCancelled === 0;
  els.clearFinishedBtn.disabled = completed + failedOrCancelled === 0;

  if (state.queue.paused) {
    els.queueBanner.textContent = t("batch.banner_paused", null, "큐가 일시정지되어 있습니다. 대기 중인 작업은 '재개'를 누르면 시작됩니다.");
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
      ? t("batch.empty_filtered", null, "선택한 상태 필터에 해당하는 작업이 없습니다.")
      : t("batch.empty_queue", null, "아직 등록된 분석 작업이 없습니다. 왼쪽에서 유튜브 URL, 재생목록, MP4 또는 캐시곡을 추가해 보세요.");
    els.queueList.appendChild(empty);
    return;
  }

  for (const job of visible) {
    const st = getStatusMeta(job.status);
    const card = document.createElement("article");
    card.className = `job-card status-${st.cls}`;

    const head = document.createElement("div");
    head.className = "job-card-head";

    const badge = document.createElement("span");
    badge.className = `job-status-badge ${st.cls}`;
    badge.textContent = st.label;

    const srcTag = document.createElement("span");
    srcTag.className = "mini-tag";
    srcTag.textContent = getSourceLabel(job.source_type);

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
      openLink.textContent = t("batch.open_viewer", null, "뷰어에서 열기");
      actions.appendChild(openLink);
    } else if (job.status === "queued" || job.status === "running") {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "btn compact-btn";
      cancelBtn.textContent = t("batch.cancel", null, "취소");
      cancelBtn.addEventListener("click", () => {
        cancelJob(job.job_id).catch((err) => showFeedback(null, { isError: true, message: err.message }));
      });
      actions.appendChild(cancelBtn);
    } else if (job.status === "failed" || job.status === "cancelled") {
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "btn compact-btn";
      retryBtn.textContent = t("batch.retry", null, "재시도");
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
  els.queuePauseBtn.textContent = qState.paused ? t("batch.resume", null, "재개") : t("batch.pause", null, "일시정지");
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

initI18n().then(() => {
  applyI18n();
  fetchQueueState()
    .then((qState) => applyQueueState(qState))
    .catch(() => {});
  refreshCachedVideos();
  connectQueueStream();
});
