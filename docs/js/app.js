import { applyI18n, initI18n, t } from "./i18n.js";
import { PRESET_WEIGHTS } from "./footing/presets.js";
import {
  fetchSscText,
  loadSimfileIndex,
  matchVideoToSimfile,
  searchSongs,
} from "./simfiles/catalog.js";
import { parseSscHeader } from "./simfiles/parser.js";
import { MinimapRenderer, findActiveStepIndex } from "./minimap.js";
import { OverlayRenderer } from "./overlay.js";
import {
  loadFolderEntry,
  loadSavedDirHandle,
  pickLocalFolder,
  queryFolderPermission,
  requestFolderPermission,
  saveBundleToLocalFolder,
  scanFileListFallback,
  scanLocalFolder,
  supportsDirectoryPicker,
} from "./storage.js";
import { TimelineRenderer } from "./timeline.js";
import { scanLocalMp4InBrowser, scanYouTubeViaTabCapture } from "./vision/scanner.js";
import { YouTubeController, extractYouTubeId, parseDifficultyHints } from "./youtube.js";

const PAGE_MODE = document.body.dataset.page === "youtube" ? "youtube" : "local";
const $ = (id) => document.getElementById(id);

const els = {
  urlForm: $("url-form"),
  urlInput: $("url-input"),
  loadYtBtn: $("load-yt-btn"),
  scanRateSelect: $("scan-rate-select"),
  scanBtn: $("scan-btn"),
  cancelScanBtn: $("cancel-scan-btn"),
  folderBtn: $("folder-btn"),
  folderSelect: $("folder-select"),
  folderInput: $("folder-input"),
  uploadBtn: $("upload-btn"),
  fileInput: $("file-input"),
  pfSwitcher: $("pf-switcher"),
  reanalyzeBtn: $("reanalyze-btn"),
  calibrateBtn: $("calibrate-btn"),
  simfileBtn: $("simfile-btn"),
  simfileModal: $("simfile-modal"),
  simfileCurrentBadge: $("simfile-current-badge"),
  simfileCloseBtn: $("simfile-close-btn"),
  simfileSearch: $("simfile-search"),
  simfileIncludeUcs: $("simfile-include-ucs"),
  simfileSongList: $("simfile-song-list"),
  simfileChartAssign: $("simfile-chart-assign"),
  simfileSpeedScale: $("simfile-speed-scale"),
  simfileSpeedVal: $("simfile-speed-val"),
  simfileUploadBtn: $("simfile-upload-btn"),
  simfileFileInput: $("simfile-file-input"),
  simfileRevertBtn: $("simfile-revert-btn"),
  simfileApplyBtn: $("simfile-apply-btn"),
  jobBar: $("job-bar"),
  jobFill: $("job-fill"),
  statusStrip: $("status-strip"),
  statusText: $("status-text"),
  statusPct: $("status-pct"),
  calBar: $("calibration-bar"),
  calLayoutType: $("cal-layout-type"),
  calApplyBtn: $("cal-apply-btn"),
  calCancelBtn: $("cal-cancel-btn"),
  stageWrap: $("stage-wrap"),
  playerFrame: $("player-frame"),
  ytMount: $("yt-mount"),
  localVideo: $("local-video"),
  overlayCanvas: $("overlay-canvas"),
  scanBlocker: $("scan-blocker"),
  emptyState: $("empty-state"),
  minimapCanvas: $("minimap-canvas"),
  facingReadout: $("facing-readout"),
  stepTags: $("step-tags"),
  presetGroup: $("preset-group"),
  optHeelToe: $("opt-heel-toe"),
  optTrail: $("opt-trail"),
  optCom: $("opt-com"),
  optNextFoot: $("opt-next-foot"),
  optComStyle: $("opt-com-style"),
  comStyleRow: $("com-style-row"),
  optCoopDimWrap: $("opt-coop-dim-wrap"),
  optCoopDim: $("opt-coop-dim"),
  wTwist: $("w-twist"),
  wSpin: $("w-spin"),
  wDouble: $("w-double"),
  wBracket: $("w-bracket"),
  valTwist: $("val-twist"),
  valSpin: $("val-spin"),
  valDouble: $("val-double"),
  valBracket: $("val-bracket"),
  stepCountReadout: $("step-count-readout"),
  cntTwist: $("cnt-twist"),
  cntBack: $("cnt-back"),
  cntSpin: $("cnt-spin"),
  cntBracket: $("cnt-bracket"),
  cntDouble: $("cnt-double"),
  cntLowconf: $("cnt-lowconf"),
  playBtn: $("play-btn"),
  prevStepBtn: $("prev-step-btn"),
  nextStepBtn: $("next-step-btn"),
  timeReadout: $("time-readout"),
  speedGroup: $("speed-group"),
  loopABtn: $("loop-a-btn"),
  loopBBtn: $("loop-b-btn"),
  loopClearBtn: $("loop-clear-btn"),
  syncMinusBtn: $("sync-minus-btn"),
  syncReadout: $("sync-readout"),
  syncPlusBtn: $("sync-plus-btn"),
  timelineCanvas: $("timeline-canvas"),
};

// Web Worker bridge
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let workerReqId = 1;
const workerPending = new Map();

worker.onmessage = (ev) => {
  const { id, type, progress, message, result, error } = ev.data;
  const entry = workerPending.get(id);
  if (!entry) return;
  if (type === "progress") {
    if (entry.onProgress) entry.onProgress(progress, message);
  } else if (type === "result") {
    workerPending.delete(id);
    entry.resolve(result);
  } else if (type === "error") {
    workerPending.delete(id);
    entry.reject(new Error(error));
  }
};

function callWorker(type, payload, { transfer = [], onProgress = null, signal = null } = {}) {
  return new Promise((resolve, reject) => {
    const id = workerReqId++;
    const onAbort = () => {
      worker.postMessage({ id, type: "cancel" });
    };
    if (signal) {
      if (signal.aborted) {
        reject(new Error(t("errors.scan_cancelled", null, "스캔이 취소되었습니다.")));
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });
    }
    const cleanup = () => {
      if (signal) signal.removeEventListener("abort", onAbort);
    };
    workerPending.set(id, {
      resolve: (val) => {
        cleanup();
        resolve(val);
      },
      reject: (err) => {
        cleanup();
        reject(err);
      },
      onProgress,
    });
    worker.postMessage({ id, type, payload }, transfer);
  });
}

const state = {
  sourceType: null, // "youtube" | "local"
  videoId: null,
  localObjectUrl: null,
  activeLocalFile: null,
  title: "",
  durationSec: 0,
  isScanning: false,
  scanAbort: null,
  folderHandle: null,
  pendingFolderHandle: null,
  folderWritable: false,
  folderEntries: [],
  activeFolderEntry: null,
  layout: null,
  charts: {},
  footings: {},
  overrides: {},
  activeView: "p1",
  inspectorPfId: "p1",
  style: { preset: "standard", weights: { ...PRESET_WEIGHTS.standard }, heel_toe: true },
  showTrail: true,
  showCom: true,
  showNextFoot: true,
  comStyle: "shoulders",
  dimOtherCoop: true,
  syncOffsetMs: 0,
  loopA: null,
  loopB: null,
  calibrationMode: false,
  calDraftLayout: null,
  calDrag: null,
  lastStepIdx: -999,
  lastTagKey: "",
  changedStepTimes: [],
  getVisiblePlayfields() {
    if (!this.layout) return [];
    if (this.activeView === "both") return this.layout.playfields;
    return this.layout.playfields.filter((pf) => pf.id === this.activeView);
  },
};

const yt =
  PAGE_MODE === "youtube"
    ? new YouTubeController("yt-player-slot", {
        onStateChange: () => syncPlayButtonUI(),
      })
    : null;

const overlay = new OverlayRenderer(els.overlayCanvas);
const minimap = new MinimapRenderer(els.minimapCanvas);
const timeline = new TimelineRenderer(els.timelineCanvas, (sec) => seekMedia(sec));

// Keep #player-frame strictly 16:9 inside #stage-wrap
function fitPlayerFrame16x9() {
  const sw = els.stageWrap.clientWidth;
  const sh = els.stageWrap.clientHeight;
  if (sw <= 0 || sh <= 0) return;
  const targetRatio = 16 / 9;
  let w = sw;
  let h = sw / targetRatio;
  if (h > sh) {
    h = sh;
    w = sh * targetRatio;
  }
  els.playerFrame.style.width = `${Math.floor(w)}px`;
  els.playerFrame.style.height = `${Math.floor(h)}px`;
}
window.addEventListener("resize", fitPlayerFrame16x9);
new ResizeObserver(fitPlayerFrame16x9).observe(els.stageWrap);
fitPlayerFrame16x9();

// Unified media transport abstraction (YouTube IFrame vs Local <video>)
function isMediaPaused() {
  if (state.sourceType === "youtube" && yt) return !yt.isPlaying;
  if (state.sourceType === "local" && els.localVideo) return els.localVideo.paused;
  return true;
}

function getMediaTime() {
  if (state.sourceType === "youtube" && yt) return yt.getSmoothTime();
  if (state.sourceType === "local" && els.localVideo) return els.localVideo.currentTime || 0;
  return 0;
}

function getMediaDuration() {
  if (state.sourceType === "youtube" && yt) return yt.getDuration() || state.durationSec || 0;
  if (state.sourceType === "local" && els.localVideo) return els.localVideo.duration || state.durationSec || 0;
  return 0;
}

function playMedia() {
  if (state.sourceType === "youtube" && yt) yt.play();
  else if (state.sourceType === "local" && els.localVideo) els.localVideo.play();
}

function pauseMedia() {
  if (state.sourceType === "youtube" && yt) yt.pause();
  else if (state.sourceType === "local" && els.localVideo) els.localVideo.pause();
}

function seekMedia(sec) {
  if (state.sourceType === "youtube" && yt) yt.seekTo(sec);
  else if (state.sourceType === "local" && els.localVideo) {
    els.localVideo.currentTime = Math.max(0, sec);
  }
}

function setMediaRate(rate) {
  if (state.sourceType === "youtube" && yt) yt.setPlaybackRate(rate);
  else if (state.sourceType === "local" && els.localVideo) els.localVideo.playbackRate = rate;
}

function togglePlay() {
  if (!state.sourceType || state.isScanning) return;
  if (isMediaPaused()) playMedia();
  else pauseMedia();
}

function syncPlayButtonUI() {
  const paused = isMediaPaused();
  els.playBtn.textContent = paused ? t("transport.play", null, "재생") : t("transport.pause", null, "정지");
}

els.localVideo?.addEventListener("play", syncPlayButtonUI);
els.localVideo?.addEventListener("pause", syncPlayButtonUI);

function formatTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.000";
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(3).padStart(6, "0")}`;
}

let statusHideTimer = null;

function setStatus(message, progress = null, isError = false, autoHideMs = 0) {
  if (statusHideTimer) {
    clearTimeout(statusHideTimer);
    statusHideTimer = null;
  }
  if (!message) {
    els.statusStrip.classList.add("hidden");
    els.statusStrip.classList.remove("dismissible");
    els.jobBar.classList.add("hidden");
    return;
  }
  els.statusStrip.classList.remove("hidden");
  els.statusStrip.classList.toggle("error", isError);
  els.statusStrip.classList.toggle("dismissible", progress === null);
  els.statusText.textContent = message;
  if (progress !== null) {
    els.jobBar.classList.remove("hidden");
    const pct = Math.round(progress * 100);
    els.jobFill.style.width = `${pct}%`;
    els.statusPct.textContent = `${pct}%`;
  } else {
    els.jobBar.classList.add("hidden");
    els.statusPct.textContent = "";
    if (!isError && autoHideMs > 0) {
      statusHideTimer = setTimeout(() => setStatus(""), autoHideMs);
    }
  }
}

els.statusStrip.addEventListener("click", () => {
  if (els.jobBar.classList.contains("hidden")) setStatus("");
});

function enablePlaybackControls(enabled) {
  for (const btn of [
    els.playBtn,
    els.prevStepBtn,
    els.nextStepBtn,
    els.loopABtn,
    els.loopBBtn,
    els.loopClearBtn,
    els.syncMinusBtn,
    els.syncPlusBtn,
  ]) {
    btn.disabled = !enabled;
  }
}

function buildPlayfieldSwitcher() {
  els.pfSwitcher.innerHTML = "";
  const isCoop = Boolean(
    state.layout &&
      (state.layout.layout_type === "coop_2" || state.layout.layout_type === "coop_3")
  );
  if (els.optCoopDimWrap) {
    els.optCoopDimWrap.classList.toggle("hidden", !isCoop);
  }
  if (!state.layout || state.layout.playfields.length === 0) {
    els.pfSwitcher.classList.add("hidden");
    return;
  }
  els.pfSwitcher.classList.remove("hidden");

  const options = state.layout.playfields.map((pf) => ({
    key: pf.id,
    label: pf.label || pf.id.toUpperCase(),
  }));
  if (state.layout.layout_type === "dual_single") {
    options.push({ key: "both", label: t("topbar.pf_both_dual", null, "양쪽") });
  } else if (state.layout.layout_type === "coop_2" || state.layout.layout_type === "coop_3") {
    options.push({ key: "both", label: t("topbar.pf_both_coop", null, "전체") });
  }

  for (const opt of options) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = opt.label;
    btn.classList.toggle("active", state.activeView === opt.key);
    btn.addEventListener("click", () => {
      state.activeView = opt.key;
      if (opt.key !== "both") state.inspectorPfId = opt.key;
      state.lastStepIdx = -999;
      buildPlayfieldSwitcher();
      updateSummaryPanel();
      updateOverrideResetVisibility();
    });
    els.pfSwitcher.appendChild(btn);
  }
}

function syncSlidersToWeights(weights) {
  if (!weights) return;
  els.wTwist.value = weights.twist;
  els.wSpin.value = weights.spin_bonus;
  els.wDouble.value = weights.double_step;
  els.wBracket.value = weights.bracket;
  els.valTwist.textContent = Number(weights.twist).toFixed(1);
  els.valSpin.textContent = Number(weights.spin_bonus).toFixed(2);
  els.valDouble.textContent = Number(weights.double_step).toFixed(1);
  els.valBracket.textContent = Number(weights.bracket).toFixed(1);
}

function setActivePresetButton(presetName) {
  for (const btn of els.presetGroup.querySelectorAll("button")) {
    btn.classList.toggle("active", btn.dataset.preset === presetName);
  }
}

function updateOverrideResetVisibility() {}

function updateSummaryPanel() {
  const footing = state.footings[state.inspectorPfId];
  if (!footing) return;
  const s = footing.summary;
  els.stepCountReadout.textContent = t("summary.steps_count", { count: s.total_steps }, `${s.total_steps} steps`);
  els.cntTwist.textContent = s.twist_count;
  els.cntBack.textContent = s.back_180_count;
  els.cntSpin.textContent = s.spin_count;
  els.cntBracket.textContent = s.bracket_count;
  els.cntDouble.textContent = s.double_step_count;
  els.cntLowconf.textContent = s.low_confidence_count;
}

function applyAnalysisResult({ layout, charts, footings }) {
  state.layout = layout;
  state.charts = charts;
  state.footings = footings;
  state.overrides = {};
  state.calibrationMode = false;
  state.calDraftLayout = null;
  els.calBar.classList.add("hidden");
  els.calibrateBtn.disabled = false;
  els.calibrateBtn.classList.remove("active-toggle");

  const firstPf = layout.playfields[0];
  state.inspectorPfId = firstPf ? firstPf.id : "p1";
  const isCoop = layout.layout_type === "coop_2" || layout.layout_type === "coop_3";
  state.activeView = isCoop ? "both" : state.inspectorPfId;
  state.lastStepIdx = -999;

  buildPlayfieldSwitcher();
  updateSimfileBadge();
  updateSummaryPanel();
  updateOverrideResetVisibility();
  enablePlaybackControls(true);
  syncPlayButtonUI();

  const minConf = Math.min(...layout.playfields.map((pf) => pf.confidence ?? 1));
  if (minConf < 0.55) {
    setStatus(t("status.low_layout_conf", null, "레이아웃 자동 탐지 신뢰도가 낮습니다. 상단 '보정'으로 리셉터 위치를 맞춰주세요."), null, false);
    toggleCalibration(true);
  } else {
    const totalNotes = Object.values(charts).reduce((s, c) => s + c.notes.length, 0);
    const hasSsc = Object.values(charts).some((c) => c && c.chart_source === "simfile");
    setStatus(
      hasSsc
        ? t("status.ssc_auto_sync_done", { layout: layout.layout_type, notes: totalNotes }, `SSC 채보 자동 싱크 완료 (${layout.layout_type} · ${totalNotes}노트)`)
        : t("status.analyze_done", { layout: layout.layout_type, notes: totalNotes }, `분석 완료 (${layout.layout_type} · ${totalNotes}노트 추출)`),
      null,
      false,
      3000
    );
  }
}

async function resolveSimfileCandidateForTitle(title, difficultyHints) {
  try {
    const index = await loadSimfileIndex();
    if (!index) return null;
    const match = matchVideoToSimfile(index, title, difficultyHints, null);
    if (!match) return null;
    const sscText = await fetchSscText(match.song.path, index);
    return {
      song: match.song,
      chartAssignments: match.chart_assignments,
      sscText,
    };
  } catch {
    return null;
  }
}

async function runWorkerOnScan(scanData, difficultyHints, forceVision = false) {
  const simfileCandidate = forceVision
    ? null
    : await resolveSimfileCandidateForTitle(state.title, difficultyHints);
  const transfer = [
    ...scanData.packedFrames.map((a) => a.buffer),
    ...scanData.grayThumbnails.map((a) => a.buffer),
  ];
  const res = await callWorker(
    "analyze_scan",
    {
      videoId: state.videoId,
      packedFrames: scanData.packedFrames,
      grayThumbnails: scanData.grayThumbnails,
      timestamps: scanData.timestamps,
      width: scanData.width,
      height: scanData.height,
      durationSec: scanData.durationSec,
      difficultyHints,
      style: state.style,
      simfileCandidate,
      forceVision,
    },
    {
      transfer,
      onProgress: (p, msg) => setStatus(msg, 0.72 + 0.28 * p, false),
    }
  );
  applyAnalysisResult(res);
  await persistCurrentChartToFolder();
}

async function scanAndAnalyzeLocalFile(file, difficultyHints, signal, forceVision = false) {
  const simfileCandidate = forceVision
    ? null
    : await resolveSimfileCandidateForTitle(state.title, difficultyHints);
  try {
    const res = await callWorker(
      "analyze_local_mp4",
      {
        file,
        videoId: state.videoId,
        durationSec: state.durationSec,
        difficultyHints,
        style: state.style,
        simfileCandidate,
        forceVision,
      },
      {
        signal,
        onProgress: (p, msg) => setStatus(msg, p, false),
      }
    );
    applyAnalysisResult(res);
    await persistCurrentChartToFolder();
  } catch (err) {
    const msg = err?.message || "";
    if (signal?.aborted || msg === t("errors.scan_cancelled", null, "스캔이 취소되었습니다.") || msg.includes("취소")) throw err;
    if (!msg.startsWith("WEBCODECS_UNSUPPORTED")) throw err;

    console.info("WebCodecs fallback to <video> scan:", msg);
    const scanData = await scanLocalMp4InBrowser({
      videoEl: els.localVideo,
      scanRate: 4.0,
      signal,
      onProgress: (p, m) => setStatus(m, 0.04 + 0.68 * p, false),
    });
    await runWorkerOnScan(scanData, difficultyHints, forceVision);
  }
}

// --- Local Folder Storage (File System Access API, JSON written directly into folder) ---
function renderFolderSelect(selectedKey = "") {
  if (!els.folderSelect) return;
  els.folderSelect.innerHTML = "";
  if (!state.folderEntries.length) {
    els.folderSelect.classList.add("hidden");
    return;
  }
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = t("topbar.folder_count", { count: state.folderEntries.length }, `폴더 곡 (${state.folderEntries.length})`);
  els.folderSelect.appendChild(placeholder);

  for (const entry of state.folderEntries) {
    const opt = document.createElement("option");
    opt.value = entry.key;
    const mark = entry.hasChart ? "✓" : "○";
    const displayTitle = (entry.title || "").replace(/^\s*\[[^\]]+\]\s*/, "");
    opt.textContent = `${mark} ${displayTitle}`;
    opt.title = entry.title || displayTitle;
    els.folderSelect.appendChild(opt);
  }
  els.folderSelect.value = selectedKey;
  els.folderSelect.classList.remove("hidden");
}

async function activateFolderHandle(dirHandle, writable = true, { silent = false } = {}) {
  state.folderHandle = dirHandle;
  state.pendingFolderHandle = null;
  state.folderWritable = writable;
  state.folderEntries = await scanLocalFolder(dirHandle, { localOnly: true });
  const analyzedCnt = state.folderEntries.filter((e) => e.hasChart).length;
  els.folderBtn.textContent = t("topbar.folder_connected_btn", { name: dirHandle.name }, `폴더: ${dirHandle.name}`);
  els.folderBtn.classList.add("connected");
  renderFolderSelect(state.activeFolderEntry?.key || "");
  if (!silent) {
    setStatus(
      t("status.folder_connected", { name: dirHandle.name, total: state.folderEntries.length, analyzed: analyzedCnt }, `로컬 폴더 연결됨 (${dirHandle.name} · 총 ${state.folderEntries.length}곡, 채보 ${analyzedCnt}곡)`),
      null,
      false,
      2500
    );
  }
}

async function persistCurrentChartToFolder() {
  if (
    PAGE_MODE !== "local" ||
    !state.folderHandle ||
    !state.activeFolderEntry ||
    !state.layout ||
    !state.charts
  ) {
    return;
  }
  try {
    const meta = {
      video_id: state.videoId,
      title: state.title || state.videoId,
      source_url: null,
      source_type: "local",
      duration_sec: state.durationSec || 0,
      fps: state.layout.fps || 60,
      width: state.layout.width || 1280,
      height: state.layout.height || 720,
    };
    const saved = await saveBundleToLocalFolder(state.folderHandle, state.activeFolderEntry, {
      meta,
      layout: state.layout,
      charts: state.charts,
    });
    if (saved) {
      const prevKey = state.activeFolderEntry.key;
      state.folderEntries = await scanLocalFolder(state.folderHandle, { localOnly: true });
      state.activeFolderEntry =
        state.folderEntries.find((e) => e.key === prevKey) || state.activeFolderEntry;
      renderFolderSelect(state.activeFolderEntry?.key || "");
    }
  } catch (err) {
    console.warn("Failed to save chart JSON into local folder:", err);
  }
}

async function openFolderEntry(entry) {
  if (!entry || state.isScanning) return;
  pauseMedia();
  if (state.localObjectUrl) {
    URL.revokeObjectURL(state.localObjectUrl);
    state.localObjectUrl = null;
  }

  state.activeFolderEntry = entry;
  state.videoId = entry.videoId;
  state.title = entry.title;
  state.layout = null;
  state.charts = {};
  state.footings = {};
  state.overrides = {};
  state.loopA = null;
  state.loopB = null;

  try {
    setStatus(t("status.folder_loading", null, "로컬 폴더에서 영상/채보 불러오는 중..."), null, false);
    const { videoFile, meta, layout, charts } = await loadFolderEntry(entry);
    if (meta?.title) state.title = meta.title;
    if (!videoFile) {
      throw new Error(t("errors.local_video_not_found", null, "로컬 영상 파일을 찾을 수 없습니다."));
    }

    state.sourceType = "local";
    state.activeLocalFile = videoFile;
    state.localObjectUrl = URL.createObjectURL(videoFile);
    els.emptyState.classList.add("hidden");
    els.localVideo.classList.remove("hidden");
    els.localVideo.src = state.localObjectUrl;

    await new Promise((resolve, reject) => {
      els.localVideo.onloadedmetadata = () => resolve();
      els.localVideo.onerror = () => reject(new Error(t("errors.local_video_open", null, "로컬 영상 파일을 열 수 없습니다.")));
    });
    state.durationSec = els.localVideo.duration || meta?.duration_sec || 0;
    if (els.reanalyzeBtn) els.reanalyzeBtn.disabled = false;

    if (layout && charts && Object.keys(charts).length > 0) {
      const { footings } = await callWorker("solve_all_footings", {
        layout,
        charts,
        style: state.style,
        overrides: {},
      });
      applyAnalysisResult({ layout, charts, footings });
      setStatus(t("status.folder_loaded", { title: state.title }, `로컬 폴더 채보 로드 완료 (${state.title})`), null, false, 2500);
      return;
    }

    // No saved chart JSON yet for this local MP4 -> fast WebCodecs worker decode (fallback: 4x <video>)
    state.isScanning = true;
    state.scanAbort = new AbortController();
    els.cancelScanBtn.classList.remove("hidden");
    els.uploadBtn.disabled = true;
    els.folderBtn.disabled = true;
    if (els.reanalyzeBtn) els.reanalyzeBtn.disabled = true;
    try {
      const hints = parseDifficultyHints(state.title);
      await scanAndAnalyzeLocalFile(videoFile, hints, state.scanAbort.signal);
    } finally {
      state.isScanning = false;
      state.scanAbort = null;
      els.cancelScanBtn.classList.add("hidden");
      els.uploadBtn.disabled = false;
      els.folderBtn.disabled = false;
      if (els.reanalyzeBtn) els.reanalyzeBtn.disabled = !state.activeLocalFile;
      syncPlayButtonUI();
    }
  } catch (err) {
    setStatus(err.message || t("errors.local_folder_open", null, "로컬 폴더 항목을 열지 못했습니다."), null, true);
  }
}

async function initSavedFolder() {
  if (PAGE_MODE !== "local" || !supportsDirectoryPicker()) return;
  const saved = await loadSavedDirHandle();
  if (!saved) return;
  const perm = await queryFolderPermission(saved, true);
  if (perm === "granted") {
    await activateFolderHandle(saved, true, { silent: true });
  } else {
    state.pendingFolderHandle = saved;
    els.folderBtn.textContent = t("topbar.folder_reconnect_btn", { name: saved.name }, `재연결: ${saved.name}`);
    els.folderBtn.classList.add("connected");
  }
}

if (PAGE_MODE === "local") {
  els.folderBtn.addEventListener("click", async (e) => {
    if (state.isScanning) return;
    if (!supportsDirectoryPicker()) {
      els.folderInput.click();
      return;
    }
    try {
      // One-click reconnect if we have a remembered handle awaiting permission (Shift+click picks new folder)
      if (state.pendingFolderHandle && !e.shiftKey) {
        const ok = await requestFolderPermission(state.pendingFolderHandle, true);
        if (ok) {
          await activateFolderHandle(state.pendingFolderHandle, true);
          return;
        }
      }
      const { handle, writable } = await pickLocalFolder();
      await activateFolderHandle(handle, writable);
    } catch (err) {
      if (err?.name !== "AbortError") {
        setStatus(err.message || t("errors.local_folder_connect", null, "로컬 폴더 연결에 실패했습니다."), null, true);
      }
    }
  });

  els.folderInput.addEventListener("change", async () => {
    const files = els.folderInput.files;
    if (!files || !files.length) return;
    try {
      state.folderHandle = null;
      state.folderWritable = false;
      state.folderEntries = await scanFileListFallback(files, { localOnly: true });
      els.folderBtn.textContent = t("topbar.folder_readonly_btn", { count: state.folderEntries.length }, `폴더 (${state.folderEntries.length})`);
      els.folderBtn.classList.add("connected");
      renderFolderSelect("");
      setStatus(t("status.folder_readonly_connected", { count: state.folderEntries.length }, `폴더 연결됨 (읽기 전용 · ${state.folderEntries.length}곡)`), null, false, 2500);
    } catch (err) {
      setStatus(err.message || t("errors.local_folder_read", null, "폴더를 읽지 못했습니다."), null, true);
    } finally {
      els.folderInput.value = "";
    }
  });

  els.folderSelect.addEventListener("change", () => {
    const key = els.folderSelect.value;
    if (!key) return;
    const entry = state.folderEntries.find((e) => e.key === key);
    if (entry) openFolderEntry(entry);
  });

  // --- Local MP4 Direct Browser Scan ---
  els.reanalyzeBtn?.addEventListener("click", async () => {
    if (!state.activeLocalFile || state.isScanning) return;
    toggleCalibration(false);
    pauseMedia();
    state.isScanning = true;
    state.scanAbort = new AbortController();
    els.cancelScanBtn.classList.remove("hidden");
    els.uploadBtn.disabled = true;
    els.folderBtn.disabled = true;
    els.reanalyzeBtn.disabled = true;
    try {
      const hints = parseDifficultyHints(state.title);
      await scanAndAnalyzeLocalFile(state.activeLocalFile, hints, state.scanAbort.signal);
    } catch (err) {
      setStatus(err.message || t("errors.reanalyze_failed", null, "노트 재분석에 실패했습니다."), null, true);
    } finally {
      state.isScanning = false;
      state.scanAbort = null;
      els.cancelScanBtn.classList.add("hidden");
      els.uploadBtn.disabled = false;
      els.folderBtn.disabled = false;
      els.reanalyzeBtn.disabled = !state.activeLocalFile;
      syncPlayButtonUI();
    }
  });

  els.uploadBtn.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", async () => {
    const file = els.fileInput.files?.[0];
    if (!file) return;
    els.fileInput.value = "";

    pauseMedia();
    if (state.localObjectUrl) URL.revokeObjectURL(state.localObjectUrl);
    state.localObjectUrl = URL.createObjectURL(file);
    state.activeLocalFile = file;
    state.activeFolderEntry = null;
    state.sourceType = "local";
    state.videoId = `local_${Date.now().toString(36)}`;
    state.title = file.name;
    state.layout = null;
    state.charts = {};
    state.footings = {};
    state.overrides = {};
    state.loopA = null;
    state.loopB = null;

    els.emptyState.classList.add("hidden");
    els.localVideo.classList.remove("hidden");
    els.localVideo.src = state.localObjectUrl;

    await new Promise((resolve, reject) => {
      els.localVideo.onloadedmetadata = () => resolve();
      els.localVideo.onerror = () => reject(new Error(t("errors.mp4_open", null, "MP4 파일을 열 수 없습니다.")));
    }).catch((err) => {
      setStatus(err.message, null, true);
      return;
    });

    state.durationSec = els.localVideo.duration || 0;
    state.isScanning = true;
    state.scanAbort = new AbortController();
    els.cancelScanBtn.classList.remove("hidden");
    els.uploadBtn.disabled = true;
    els.folderBtn.disabled = true;
    if (els.reanalyzeBtn) els.reanalyzeBtn.disabled = true;

    try {
      const hints = parseDifficultyHints(file.name);
      await scanAndAnalyzeLocalFile(file, hints, state.scanAbort.signal);
    } catch (err) {
      setStatus(err.message || t("errors.mp4_analyze_failed", null, "로컬 MP4 분석에 실패했습니다."), null, true);
    } finally {
      state.isScanning = false;
      state.scanAbort = null;
      els.cancelScanBtn.classList.add("hidden");
      els.uploadBtn.disabled = false;
      els.folderBtn.disabled = false;
      if (els.reanalyzeBtn) els.reanalyzeBtn.disabled = !state.activeLocalFile;
      syncPlayButtonUI();
    }
  });
}

if (PAGE_MODE === "youtube") {
  // --- Load YouTube URL ---
  els.urlForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const raw = els.urlInput.value.trim();
    if (!raw) return;
    try {
      const videoId = extractYouTubeId(raw);
      pauseMedia();
      state.activeFolderEntry = null;
      state.sourceType = "youtube";
      state.videoId = videoId;
      state.layout = null;
      state.charts = {};
      state.footings = {};
      state.overrides = {};
      state.loopA = null;
      state.loopB = null;

      els.emptyState.classList.add("hidden");
      els.ytMount.classList.remove("hidden");
      els.pfSwitcher.classList.add("hidden");
      els.calibrateBtn.disabled = true;

      setStatus(t("status.yt_loading", null, "유튜브 플레이어 불러오는 중..."), null, false);
      await yt.load(videoId);
      state.title = yt.getTitle();
      state.durationSec = yt.getDuration();
      els.scanBtn.disabled = false;
      enablePlaybackControls(true);
      setStatus(t("status.yt_ready", null, "영상 준비 완료 — 상단 '스캔' 버튼을 눌러 현재 탭 공유를 허용하면 분석이 시작됩니다."), null, false);
    } catch (err) {
      setStatus(err.message, null, true);
    }
  });

  // --- Tab-Capture YouTube Scan ---
  els.scanBtn.addEventListener("click", async () => {
    if (state.sourceType !== "youtube" || state.isScanning) return;
    state.isScanning = true;
    state.scanAbort = new AbortController();
    els.scanBtn.classList.add("hidden");
    els.cancelScanBtn.classList.remove("hidden");
    els.loadYtBtn.disabled = true;
    els.scanBlocker.classList.remove("hidden");
    setStatus(t("status.yt_share_prompt", null, "브라우저 상단 팝업에서 '현재 탭' 공유를 허용해 주세요..."), 0.02, false);

    try {
      const scanRate = Number(els.scanRateSelect.value || 1);
      const scanData = await scanYouTubeViaTabCapture({
        yt,
        playerBoxEl: els.playerFrame,
        scanRate,
        signal: state.scanAbort.signal,
        onProgress: (p, msg) => setStatus(msg, 0.04 + 0.68 * p, false),
      });
      state.title = yt.getTitle() || state.title;
      state.durationSec = scanData.durationSec;
      const hints = parseDifficultyHints(state.title);
      await runWorkerOnScan(scanData, hints);
    } catch (err) {
      setStatus(err.message || t("errors.scan_failed", null, "스캔에 실패했습니다."), null, true);
      yt.pause();
      yt.setPlaybackRate(1.0);
      yt.unMute();
    } finally {
      state.isScanning = false;
      state.scanAbort = null;
      els.scanBtn.classList.remove("hidden");
      els.cancelScanBtn.classList.add("hidden");
      els.loadYtBtn.disabled = false;
      els.scanBlocker.classList.add("hidden");
      syncPlayButtonUI();
    }
  });
}

els.cancelScanBtn?.addEventListener("click", () => {
  if (state.scanAbort) state.scanAbort.abort();
});

// --- Instant Browser DP Recalculation ---
let recalcTimer = null;

async function recomputePlayfield(pfId) {
  const chart = state.charts[pfId];
  if (!chart) return;
  const ov = state.overrides[pfId] || {};
  const { footing } = await callWorker("solve_footing", {
    chart,
    style: state.style,
    overrides: ov,
  });
  state.footings[pfId] = footing;
  state.lastStepIdx = -999;
  updateSummaryPanel();
}

async function recomputeAllPlayfields() {
  if (!state.layout) return;
  const isCoop =
    state.layout.layout_type === "coop_2" || state.layout.layout_type === "coop_3";
  if (isCoop) {
    const { footings } = await callWorker("solve_all_footings", {
      layout: state.layout,
      charts: state.charts,
      style: state.style,
      overrides: state.overrides,
    });
    state.footings = footings;
    state.lastStepIdx = -999;
    updateSummaryPanel();
    return;
  }
  for (const pf of state.layout.playfields) {
    await recomputePlayfield(pf.id);
  }
}

function scheduleStyleRecalc() {
  clearTimeout(recalcTimer);
  recalcTimer = setTimeout(() => {
    recomputeAllPlayfields().catch((err) => setStatus(err.message, null, true));
  }, 45);
}

// --- Calibration ---
function buildDefaultLayoutForType(type) {
  const base = state.layout;
  const mkLanes = (cx, dx, count) => {
    const out = [];
    const mid = (count - 1) * 0.5;
    for (let i = 0; i < count; i++) out.push(Number((cx + (i - mid) * dx).toFixed(4)));
    return out;
  };
  if (type === "single_solo") {
    return {
      ...base,
      layout_type: "single_solo",
      playfields: [
        {
          id: "p1",
          label: "P1",
          mode: "single",
          receptor_y: 0.135,
          lane_x: mkLanes(0.5, 0.064, 5),
          lane_width: 0.064,
          scan_y_top: 0.175,
          scan_y_bottom: 0.92,
          confidence: 1.0,
        },
      ],
    };
  }
  if (type === "dual_single") {
    return {
      ...base,
      layout_type: "dual_single",
      playfields: [
        {
          id: "p1",
          label: "P1",
          mode: "single",
          receptor_y: 0.135,
          lane_x: mkLanes(0.31, 0.066, 5),
          lane_width: 0.066,
          scan_y_top: 0.175,
          scan_y_bottom: 0.92,
          confidence: 1.0,
        },
        {
          id: "p2",
          label: "P2",
          mode: "single",
          receptor_y: 0.135,
          lane_x: mkLanes(0.685, 0.066, 5),
          lane_width: 0.066,
          scan_y_top: 0.175,
          scan_y_bottom: 0.92,
          confidence: 1.0,
        },
      ],
    };
  }
  if (type === "coop_2" || type === "coop_3") {
    const laneX = mkLanes(0.5, 0.062, 10);
    const specs = [
      ["p1", "1P", "red"],
      ["p2", "2P", "blue"],
    ];
    if (type === "coop_3") specs.push(["p3", "3P", "yellow"]);
    return {
      ...base,
      layout_type: type,
      playfields: specs.map(([id, label, color_channel]) => ({
        id,
        label,
        mode: "double",
        receptor_y: 0.135,
        lane_x: [...laneX],
        lane_width: 0.062,
        scan_y_top: 0.175,
        scan_y_bottom: 0.92,
        confidence: 1.0,
        color_channel,
      })),
    };
  }
  return {
    ...base,
    layout_type: "double",
    playfields: [
      {
        id: "double",
        label: "DOUBLE",
        mode: "double",
        receptor_y: 0.135,
        lane_x: mkLanes(0.5, 0.062, 10),
        lane_width: 0.062,
        scan_y_top: 0.175,
        scan_y_bottom: 0.92,
        confidence: 1.0,
      },
    ],
  };
}

function isSscLayoutOnlyMode(draft) {
  return Boolean(
    getActiveSimfileRef() &&
      state.layout &&
      draft &&
      draft.layout_type === state.layout.layout_type
  );
}

function syncCalibrationApplyUI() {
  const helpEl = els.calBar?.querySelector(".cal-help");
  if (isSscLayoutOnlyMode(state.calDraftLayout)) {
    els.calApplyBtn.textContent = t("calibration.apply_save_layout", null, "레이아웃 저장");
    if (helpEl) helpEl.textContent = t("calibration.help_ssc", null, "SSC 채보는 노트를 유지한 채 리셉터·레인 위치만 즉시 저장합니다.");
  } else {
    els.calApplyBtn.textContent = t("calibration.apply_reextract", null, "노트 재추출");
    if (helpEl) helpEl.textContent = t("calibration.help_docs", null, "영상 위 노란 리셉터 선과 좌/우 경계 핸들을 드래그해 맞춘 뒤 재추출하세요. (재스캔 불필요)");
  }
}

function toggleCalibration(forceOn = null) {
  if (!state.layout) return;
  const next = forceOn !== null ? forceOn : !state.calibrationMode;
  state.calibrationMode = next;
  els.calBar.classList.toggle("hidden", !next);
  els.calibrateBtn.classList.toggle("active-toggle", next);
  if (next) {
    pauseMedia();
    state.calDraftLayout = structuredClone(state.layout);
    els.calLayoutType.value = state.calDraftLayout.layout_type;
    syncCalibrationApplyUI();
  } else {
    state.calDraftLayout = null;
    state.calDrag = null;
  }
  syncPlayButtonUI();
}

els.calibrateBtn.addEventListener("click", () => toggleCalibration());
els.calCancelBtn.addEventListener("click", () => toggleCalibration(false));
els.calLayoutType.addEventListener("change", () => {
  state.calDraftLayout = buildDefaultLayoutForType(els.calLayoutType.value);
  syncCalibrationApplyUI();
});
els.calApplyBtn.addEventListener("click", async () => {
  if (!state.calDraftLayout) return;
  try {
    const draft = structuredClone(state.calDraftLayout);
    if (isSscLayoutOnlyMode(draft)) {
      state.layout = draft;
      toggleCalibration(false);
      await persistCurrentChartToFolder();
      setStatus(t("status.layout_saved_ssc", null, "레이아웃 위치 저장 완료 (SSC 채보 유지)"), null, false, 2500);
      return;
    }
    toggleCalibration(false);
    setStatus(t("status.cal_reextracting", null, "보정된 레이아웃으로 노트 재추출 중..."), 0.1, false);
    const res = await callWorker(
      "reextract_layout",
      { layout: draft, style: state.style },
      { onProgress: (p, msg) => setStatus(msg, p, false) }
    );
    applyAnalysisResult(res);
    await persistCurrentChartToFolder();
  } catch (err) {
    setStatus(err.message, null, true);
  }
});

// --- Presets & Sliders ---
els.presetGroup.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-preset]");
  if (!btn || !state.layout) return;
  const preset = btn.dataset.preset;
  setActivePresetButton(preset);
  const heelToe = Boolean(state.style.heel_toe);
  if (preset !== "custom" && PRESET_WEIGHTS[preset]) {
    state.style = { preset, weights: { ...PRESET_WEIGHTS[preset] }, heel_toe: heelToe };
    syncSlidersToWeights(state.style.weights);
  } else {
    state.style.preset = "custom";
  }
  scheduleStyleRecalc();
});

els.optHeelToe.addEventListener("change", () => {
  state.style.heel_toe = Boolean(els.optHeelToe.checked);
  if (!state.layout) return;
  recomputeAllPlayfields().catch((err) => setStatus(err.message, null, true));
});

els.optTrail.addEventListener("change", () => {
  state.showTrail = Boolean(els.optTrail.checked);
});

els.optCom.addEventListener("change", () => {
  state.showCom = Boolean(els.optCom.checked);
  if (els.optComStyle) els.optComStyle.disabled = !state.showCom;
  els.comStyleRow?.classList.toggle("disabled", !state.showCom);
});

els.optNextFoot?.addEventListener("change", () => {
  state.showNextFoot = Boolean(els.optNextFoot.checked);
});

els.optComStyle?.addEventListener("change", () => {
  state.comStyle = els.optComStyle.value || "shoulders";
});

if (els.optCoopDim) {
  els.optCoopDim.addEventListener("change", () => {
    state.dimOtherCoop = Boolean(els.optCoopDim.checked);
  });
}

for (const [input, out, key, digits] of [
  [els.wTwist, els.valTwist, "twist", 1],
  [els.wSpin, els.valSpin, "spin_bonus", 2],
  [els.wDouble, els.valDouble, "double_step", 1],
  [els.wBracket, els.valBracket, "bracket", 1],
]) {
  input.addEventListener("input", () => {
    if (state.sourceType && !isMediaPaused()) pauseMedia();
    const val = Number(input.value);
    out.textContent = val.toFixed(digits);
    state.style.preset = "custom";
    state.style.weights[key] = val;
    if (key === "twist") {
      state.style.weights.back_twist = Number(Math.max(3.0, val * 3.8).toFixed(2));
      state.style.weights.front_back_cross = Number(Math.max(0.8, val * 0.95).toFixed(2));
    }
    setActivePresetButton("custom");
    scheduleStyleRecalc();
  });
}

// Transport
function jumpStep(delta) {
  const footing = state.footings[state.inspectorPfId];
  if (!footing || !footing.steps.length) return;
  const tNow = getMediaTime() + state.syncOffsetMs / 1000;
  let idx = findActiveStepIndex(footing.steps, tNow);
  idx = Math.max(0, Math.min(footing.steps.length - 1, idx + delta));
  pauseMedia();
  seekMedia(Math.max(0, footing.steps[idx].time_sec - state.syncOffsetMs / 1000));
}

els.playBtn.addEventListener("click", togglePlay);
els.prevStepBtn.addEventListener("click", () => jumpStep(-1));
els.nextStepBtn.addEventListener("click", () => jumpStep(1));

els.speedGroup.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-rate]");
  if (!btn) return;
  setMediaRate(Number(btn.dataset.rate));
  for (const b of els.speedGroup.querySelectorAll("button")) {
    b.classList.toggle("active", b === btn);
  }
});

els.loopABtn.addEventListener("click", () => {
  state.loopA = getMediaTime();
  if (state.loopB != null && state.loopB <= state.loopA) state.loopB = null;
  els.loopABtn.classList.add("active-toggle");
});
els.loopBBtn.addEventListener("click", () => {
  state.loopB = getMediaTime();
  if (state.loopA == null || state.loopB <= state.loopA) {
    state.loopA = Math.max(0, state.loopB - 3);
    els.loopABtn.classList.add("active-toggle");
  }
  els.loopBBtn.classList.add("active-toggle");
});
els.loopClearBtn.addEventListener("click", () => {
  state.loopA = null;
  state.loopB = null;
  els.loopABtn.classList.remove("active-toggle");
  els.loopBBtn.classList.remove("active-toggle");
});

function adjustSync(deltaMs) {
  state.syncOffsetMs = Math.max(-500, Math.min(500, state.syncOffsetMs + deltaMs));
  els.syncReadout.textContent = `${state.syncOffsetMs >= 0 ? "+" : ""}${state.syncOffsetMs}ms`;
}
els.syncMinusBtn.addEventListener("click", () => adjustSync(-10));
els.syncPlusBtn.addEventListener("click", () => adjustSync(10));

// Direct canvas click editing & calibration drag
els.overlayCanvas.addEventListener("pointerdown", async (e) => {
  if (!state.sourceType || state.isScanning) return;
  const bounds = els.overlayCanvas.getBoundingClientRect();
  const px = e.clientX - bounds.left;
  const py = e.clientY - bounds.top;

  if (state.calibrationMode) {
    const h = overlay.pickCalHandleAt(px, py);
    if (h) {
      state.calDrag = h;
      els.overlayCanvas.setPointerCapture(e.pointerId);
    }
    return;
  }

  togglePlay();
});

els.overlayCanvas.addEventListener("pointermove", (e) => {
  if (!state.calibrationMode || !state.calDrag || !state.calDraftLayout) return;
  const bounds = els.overlayCanvas.getBoundingClientRect();
  const px = e.clientX - bounds.left;
  const py = e.clientY - bounds.top;
  const pf = state.calDraftLayout.playfields[state.calDrag.pfIdx];
  const xNorm = Math.max(0.02, Math.min(0.98, px / Math.max(1, bounds.width)));
  const yNorm = Math.max(0.04, Math.min(0.45, py / Math.max(1, bounds.height)));
  const n = pf.lane_x.length;

  const isCoop =
    state.calDraftLayout.layout_type === "coop_2" ||
    state.calDraftLayout.layout_type === "coop_3";
  const targets = isCoop ? state.calDraftLayout.playfields : [pf];

  if (state.calDrag.kind === "receptor_y") {
    const recY = Number(yNorm.toFixed(4));
    for (const tpf of targets) {
      tpf.receptor_y = recY;
      tpf.scan_y_top = Number(Math.min(0.88, yNorm + tpf.lane_width * 0.45).toFixed(4));
    }
  } else {
    let leftEdge = pf.lane_x[0] - pf.lane_width * 0.5;
    let rightEdge = pf.lane_x[n - 1] + pf.lane_width * 0.5;
    if (state.calDrag.kind === "left") leftEdge = Math.min(rightEdge - 0.12, xNorm);
    if (state.calDrag.kind === "right") rightEdge = Math.max(leftEdge + 0.12, xNorm);
    const lw = (rightEdge - leftEdge) / n;
    const lwR = Number(lw.toFixed(4));
    const lanesR = Array.from({ length: n }, (_, i) => Number((leftEdge + (i + 0.5) * lw).toFixed(4)));
    for (const tpf of targets) {
      tpf.lane_width = lwR;
      tpf.lane_x = [...lanesR];
    }
  }
});

els.overlayCanvas.addEventListener("pointerup", () => {
  state.calDrag = null;
});

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.code === "Space") {
    e.preventDefault();
    togglePlay();
  } else if (e.code === "ArrowLeft") {
    e.preventDefault();
    jumpStep(-1);
  } else if (e.code === "ArrowRight") {
    e.preventDefault();
    jumpStep(1);
  } else if (e.key === "[") {
    els.loopABtn.click();
  } else if (e.key === "]") {
    els.loopBBtn.click();
  }
});

const TAG_HOLD_SEC = 0.9;

const TAG_CLASSES = {
  TWIST: "twist",
  BACK_180: "back180",
  SPIN_360: "spin",
  BRACKET: "bracket",
  DOUBLE_STEP: "double",
  HOLD_SWITCH: "warn",
  UNRESOLVED: "danger",
};

function getTagMeta(tag) {
  const cls = TAG_CLASSES[tag];
  if (!cls) return { full: tag, short: tag, cls: "" };
  return {
    full: t(`tags.${tag}.full`, null, tag),
    short: t(`tags.${tag}.short`, null, tag),
    cls,
  };
}

function collectStepTags(steps, stepIdx, tNow) {
  const tagState = new Map();
  if (!steps || stepIdx < 0) return tagState;
  const step = steps[stepIdx];
  for (const tag of step.tags || []) tagState.set(tag, "current");
  for (let k = stepIdx - 1; k >= 0; k--) {
    const s = steps[k];
    if (tNow - s.time_sec > TAG_HOLD_SEC) break;
    for (const tag of s.tags || []) {
      if (!tagState.has(tag)) tagState.set(tag, "recent");
    }
  }
  return tagState;
}

function appendTagBadges(container, tagState, compact) {
  for (const [tag, mode] of tagState.entries()) {
    const meta = getTagMeta(tag);
    const span = document.createElement("span");
    span.className = `step-tag ${meta.cls}${compact ? " compact" : ""}${mode === "recent" ? " recent" : ""}`;
    span.textContent = compact ? meta.short : meta.full;
    if (compact) span.title = meta.full;
    container.appendChild(span);
  }
}

function updateStepTagsUI(entries, tNow) {
  if (!entries || entries.length === 0) {
    if (state.lastTagKey !== "EMPTY") {
      state.lastTagKey = "EMPTY";
      els.facingReadout.textContent = t("minimap.facing_default", null, "0° · 정면");
      els.stepTags.classList.remove("split", "split-3");
      els.stepTags.innerHTML = "";
    }
    return;
  }

  const isSplit = entries.length >= 2;
  const isSplit3 = entries.length >= 3;
  const resolved = entries.map((entry) => {
    const stepIdx = entry.steps ? findActiveStepIndex(entry.steps, tNow) : -1;
    const step = entry.steps && stepIdx >= 0 ? entry.steps[stepIdx] : null;
    const tagState = collectStepTags(entry.steps, stepIdx, tNow);
    return { label: entry.label, step, tagState };
  });

  if (isSplit) {
    const facingText = resolved
      .map((r) => {
        if (!r.step) return `${r.label} 0°`;
        const f = r.step.facing_deg;
        return `${r.label} ${f >= 0 ? "+" : ""}${f}°`;
      })
      .join(" · ");
    els.facingReadout.textContent = facingText;
  } else {
    const step = resolved[0].step;
    if (!step) {
      els.facingReadout.textContent = t("minimap.facing_default", null, "0° · 정면");
    } else {
      const f = step.facing_deg;
      const dirLabel =
        f === 0
          ? t("minimap.facing_front", null, "정면")
          : Math.abs(f) >= 165
            ? t("minimap.facing_back", null, "뒤돌기")
            : f > 0
              ? t("minimap.facing_right", null, "우측 틀기")
              : t("minimap.facing_left", null, "좌측 틀기");
      els.facingReadout.textContent = t(
        "minimap.facing_readout",
        { deg: `${f >= 0 ? "+" : ""}${f}`, dir: dirLabel },
        `${f >= 0 ? "+" : ""}${f}° · ${dirLabel}`
      );
    }
  }

  const key =
    (isSplit ? "split:" : "single:") +
    resolved
      .map((r) =>
        Array.from(r.tagState.entries())
          .map(([t, st]) => `${t}:${st}`)
          .join("|")
      )
      .join(";;");

  if (key === state.lastTagKey) return;
  state.lastTagKey = key;

  els.stepTags.classList.toggle("split", isSplit && !isSplit3);
  els.stepTags.classList.toggle("split-3", isSplit3);
  els.stepTags.innerHTML = "";

  if (isSplit) {
    for (const r of resolved) {
      const col = document.createElement("div");
      col.className = "step-tags-col";
      appendTagBadges(col, r.tagState, true);
      els.stepTags.appendChild(col);
    }
  } else {
    appendTagBadges(els.stepTags, resolved[0].tagState, false);
  }
}

function getActiveSimfileRef() {
  if (!state.charts) return null;
  for (const ch of Object.values(state.charts)) {
    if (ch && ch.chart_source === "simfile" && ch.simfile_ref) return ch.simfile_ref;
  }
  return null;
}

function updateSimfileBadge() {
  if (!els.simfileBtn) return;
  els.simfileBtn.disabled = !state.layout;
  const ref = getActiveSimfileRef();
  if (ref) {
    els.simfileBtn.textContent = t("simfile.badge_ssc", null, "SSC");
    els.simfileBtn.classList.add("is-simfile");
    const syncStr = `${ref.sync_offset_sec >= 0 ? "+" : ""}${Math.round(ref.sync_offset_sec * 1000)}`;
    els.simfileBtn.title = t(
      "simfile.btn_ssc_title",
      { title: ref.title, desc: ref.chart_desc, sync: syncStr, z: ref.sync_confidence },
      `SSC 적용됨: ${ref.title} · ${ref.chart_desc} (싱크 ${syncStr}ms, Z=${ref.sync_confidence})`
    );
  } else {
    els.simfileBtn.textContent = t("simfile.badge_vision", null, "비전");
    els.simfileBtn.classList.remove("is-simfile");
    els.simfileBtn.title = t("simfile.btn_vision_title", null, "비전 추출 채보 — 클릭해 SSC 공식 채보 선택");
  }
}

const simfileModalState = {
  index: null,
  selectedSong: null,
  customSscText: null,
  assignments: {},
  busy: false,
};

function setSimfileModalBusy(busy, statusText = "") {
  simfileModalState.busy = busy;
  const hasAssign = Object.keys(simfileModalState.assignments).length > 0;
  const hasRef = Boolean(getActiveSimfileRef());
  if (els.simfileApplyBtn) {
    els.simfileApplyBtn.disabled = busy || !hasAssign;
    els.simfileApplyBtn.textContent = busy ? t("simfile.applying_btn", null, "적용 중...") : t("simfile.apply_btn", null, "적용");
  }
  if (els.simfileRevertBtn) {
    els.simfileRevertBtn.classList.toggle("hidden", !hasRef);
    els.simfileRevertBtn.disabled = busy || !hasRef;
  }
  if (els.simfileUploadBtn) els.simfileUploadBtn.disabled = busy;
  if (els.simfileCloseBtn) els.simfileCloseBtn.disabled = busy;
  if (els.simfileSearch) els.simfileSearch.disabled = busy;
  if (els.simfileIncludeUcs) els.simfileIncludeUcs.disabled = busy;
  if (els.simfileSpeedScale) els.simfileSpeedScale.disabled = busy;
  if (els.simfileChartAssign) {
    for (const sel of els.simfileChartAssign.querySelectorAll("select")) {
      sel.disabled = busy;
    }
  }
  if (els.simfileCurrentBadge) {
    if (busy) {
      els.simfileCurrentBadge.classList.remove("is-simfile");
      els.simfileCurrentBadge.textContent = statusText || t("simfile.computing", null, "싱크 · 발 배치 계산 중...");
    } else {
      const ref = getActiveSimfileRef();
      els.simfileCurrentBadge.classList.toggle("is-simfile", Boolean(ref));
      els.simfileCurrentBadge.textContent = ref
        ? `${ref.title} · ${ref.chart_desc} (Z=${ref.sync_confidence})`
        : t("simfile.badge_vision_extract", null, "비전 추출");
    }
  }
}

function renderSimfileChartSelectors() {
  const box = els.simfileChartAssign;
  if (!box) return;
  const song = simfileModalState.selectedSong;
  if (!song || !state.layout) {
    box.classList.add("hidden");
    box.innerHTML = "";
    if (els.simfileApplyBtn) els.simfileApplyBtn.disabled = true;
    return;
  }
  const includeUcs = Boolean(els.simfileIncludeUcs?.checked);
  const allCharts = song.charts || [];
  const filteredCharts = includeUcs ? allCharts : allCharts.filter((c) => c.o === 1);
  const usable = filteredCharts.length ? filteredCharts : allCharts;
  const isCoop = state.layout.layout_type === "coop_2" || state.layout.layout_type === "coop_3";
  const rows = isCoop
    ? [{ key: "coop", label: `CO-OP (${state.layout.playfields.length}P)` }]
    : state.layout.playfields.map((pf) => ({ key: pf.id, label: `${pf.label || pf.id.toUpperCase()} (${pf.mode})` }));

  box.classList.remove("hidden");
  box.innerHTML = "";
  simfileModalState.assignments = {};
  for (const row of rows) {
    const wrap = document.createElement("div");
    wrap.className = "simfile-assign-row";
    const lbl = document.createElement("span");
    lbl.textContent = row.label;
    const sel = document.createElement("select");
    sel.className = "select compact";

    const matching = isCoop
      ? usable.filter((c) => c.t === (state.layout.layout_type === "coop_3" ? "c3" : "c2"))
      : state.layout.layout_type === "double"
        ? usable.filter((c) => c.t === "d" || c.t === "hd")
        : usable.filter((c) => c.t === "s");
    const list = matching.length ? matching : usable;
    for (const c of list) {
      const opt = document.createElement("option");
      opt.value = String(c.i);
      opt.textContent = `${c.l}${c.d && c.d !== c.l ? ` (${c.d})` : ""}${c.o ? "" : t("simfile.unofficial_suffix", null, " · 비공식")}`;
      sel.appendChild(opt);
    }
    if (list.length) {
      simfileModalState.assignments[row.key] = list[0].i;
    }
    sel.addEventListener("change", () => {
      simfileModalState.assignments[row.key] = Number(sel.value);
    });
    wrap.appendChild(lbl);
    wrap.appendChild(sel);
    box.appendChild(wrap);
  }
  if (els.simfileApplyBtn) els.simfileApplyBtn.disabled = Object.keys(simfileModalState.assignments).length === 0;
}

async function runSimfileSearch(query) {
  if (!els.simfileSongList) return;
  if (!simfileModalState.index) {
    els.simfileSongList.innerHTML = `<div class="simfile-empty">${t("simfile.loading_catalog", null, "카탈로그 불러오는 중...")}</div>`;
    simfileModalState.index = await loadSimfileIndex();
  }
  if (!simfileModalState.index) {
    els.simfileSongList.innerHTML =
      `<div class="simfile-empty">${t("simfile.catalog_load_error", null, "simfiles_index.json을 불러오지 못했습니다. .ssc 파일 첨부는 가능합니다.")}</div>`;
    return;
  }
  const mode =
    state.layout?.layout_type === "coop_2" || state.layout?.layout_type === "coop_3"
      ? "coop"
      : state.layout?.layout_type === "double"
        ? "double"
        : "single";
  const songs = searchSongs(simfileModalState.index, query, query.trim() ? null : mode, 30);
  if (!songs.length) {
    els.simfileSongList.innerHTML = `<div class="simfile-empty">${t("simfile.no_match", null, "일치하는 곡이 없습니다.")}</div>`;
    return;
  }
  els.simfileSongList.innerHTML = "";
  for (const song of songs) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "simfile-song-item";
    if (simfileModalState.selectedSong?.path === song.path) btn.classList.add("active");
    const titleEl = document.createElement("span");
    titleEl.textContent = song.title;
    const metaEl = document.createElement("span");
    metaEl.className = "simfile-song-meta mono";
    metaEl.textContent = `${song.artist || ""} · ${song.series}`;
    btn.appendChild(titleEl);
    btn.appendChild(metaEl);
    btn.addEventListener("click", () => {
      simfileModalState.selectedSong = song;
      simfileModalState.customSscText = null;
      for (const el of els.simfileSongList.querySelectorAll(".simfile-song-item")) {
        el.classList.toggle("active", el === btn);
      }
      renderSimfileChartSelectors();
    });
    els.simfileSongList.appendChild(btn);
  }
}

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

function openSimfileModal() {
  if (!els.simfileModal || !state.layout) return;
  if (state.calibrationMode) toggleCalibration(false);
  const ref = getActiveSimfileRef();
  const initScale = ref?.speed_scale || 1.0;
  if (els.simfileSpeedScale) els.simfileSpeedScale.value = String(initScale);
  if (els.simfileSpeedVal) els.simfileSpeedVal.textContent = `${Number(initScale).toFixed(2)}x`;
  if (els.simfileSearch) {
    els.simfileSearch.value = ref?.title || extractDefaultSimfileQuery(state.title || "");
  }
  simfileModalState.selectedSong = null;
  simfileModalState.customSscText = null;
  renderSimfileChartSelectors();
  setSimfileModalBusy(false);
  els.simfileModal.classList.remove("hidden");
  runSimfileSearch(els.simfileSearch?.value || "");
}

function closeSimfileModal() {
  if (simfileModalState.busy) return;
  els.simfileModal?.classList.add("hidden");
}

els.simfileBtn?.addEventListener("click", openSimfileModal);
els.simfileCloseBtn?.addEventListener("click", closeSimfileModal);
els.simfileModal?.addEventListener("click", (ev) => {
  if (ev.target === els.simfileModal) closeSimfileModal();
});
els.simfileIncludeUcs?.addEventListener("change", renderSimfileChartSelectors);
els.simfileSpeedScale?.addEventListener("input", () => {
  if (els.simfileSpeedVal) {
    els.simfileSpeedVal.textContent = `${Number(els.simfileSpeedScale.value).toFixed(2)}x`;
  }
});
els.simfileSearch?.addEventListener("input", () => {
  runSimfileSearch(els.simfileSearch.value);
});
els.simfileUploadBtn?.addEventListener("click", () => els.simfileFileInput?.click());
els.simfileFileInput?.addEventListener("change", async () => {
  const file = els.simfileFileInput.files?.[0];
  if (!file) return;
  const text = await file.text();
  const hdr = parseSscHeader(text);
  const charts = hdr.charts.map((c) => ({
    i: c.index,
    t: c.chart_type,
    m: c.meter,
    l: c.label,
    d: c.desc,
    o: c.is_official ? 1 : 0,
  }));
  simfileModalState.customSscText = text;
  simfileModalState.selectedSong = {
    id: "custom",
    path: file.name,
    title: hdr.title || file.name,
    artist: hdr.artist || t("simfile.local_file_artist", null, "로컬 파일"),
    series: t("simfile.local_file_series", null, "첨부"),
    charts,
  };
  renderSimfileChartSelectors();
  els.simfileFileInput.value = "";
});
els.simfileApplyBtn?.addEventListener("click", async () => {
  if (simfileModalState.busy || !state.layout || !simfileModalState.selectedSong) return;
  const chosenTitle = simfileModalState.selectedSong.title;
  let ok = false;
  try {
    setSimfileModalBusy(true, t("simfile.computing", null, "싱크 · 발 배치 계산 중..."));
    setStatus(t("simfile.loading", null, "SSC 채보 불러오는 중..."), null, false);
    const sscText =
      simfileModalState.customSscText ||
      (await fetchSscText(simfileModalState.selectedSong.path, simfileModalState.index));
    const speedScale = Number(els.simfileSpeedScale?.value || 1.0);
    const res = await callWorker("apply_simfile", {
      videoId: state.videoId,
      layout: state.layout,
      existingCharts: state.charts,
      sscText,
      songMeta: simfileModalState.selectedSong,
      chartAssignments: simfileModalState.assignments,
      speedScale,
      style: state.style,
    });
    state.charts = res.charts;
    state.footings = res.footings;
    state.overrides = {};
    state.lastStepIdx = -999;
    updateSimfileBadge();
    updateSummaryPanel();
    await persistCurrentChartToFolder();
    ok = true;
    setStatus(t("simfile.applied", { title: chosenTitle }, `SSC 채보 적용 완료 (${chosenTitle})`), null, false, 3000);
  } catch (err) {
    setStatus(err.message, null, true);
  } finally {
    setSimfileModalBusy(false);
    if (ok) closeSimfileModal();
  }
});
els.simfileRevertBtn?.addEventListener("click", async () => {
  if (simfileModalState.busy || !state.layout || !getActiveSimfileRef()) return;
  closeSimfileModal();
  if (PAGE_MODE === "local" && state.activeLocalFile) {
    state.isScanning = true;
    state.scanAbort = new AbortController();
    try {
      const hints = parseDifficultyHints(state.title);
      await scanAndAnalyzeLocalFile(state.activeLocalFile, hints, state.scanAbort.signal, true);
    } catch (err) {
      setStatus(err.message, null, true);
    } finally {
      state.isScanning = false;
      state.scanAbort = null;
      syncPlayButtonUI();
    }
  } else {
    try {
      setStatus(t("simfile.reverting_vision", null, "비전으로 노트 재추출 중..."), 0.2, false);
      const res = await callWorker(
        "reextract_layout",
        { layout: state.layout, style: state.style },
        { onProgress: (p, msg) => setStatus(msg, p, false) }
      );
      applyAnalysisResult(res);
      await persistCurrentChartToFolder();
    } catch (err) {
      setStatus(err.message, null, true);
    }
  }
});

// 60fps render loop
function tick() {
  if (state.sourceType && !state.isScanning) {
    const rawT = getMediaTime();
    const dur = getMediaDuration();

    if (
      state.loopA != null &&
      state.loopB != null &&
      state.loopB > state.loopA &&
      rawT >= state.loopB
    ) {
      seekMedia(state.loopA);
    }

    const tNow = rawT + state.syncOffsetMs / 1000;
    els.timeReadout.textContent = `${formatTime(rawT)} / ${formatTime(dur)}`;

    overlay.render(state, tNow);

    const visiblePfs = state.getVisiblePlayfields();
    const isCoop =
      state.layout &&
      (state.layout.layout_type === "coop_2" || state.layout.layout_type === "coop_3");
    const coopDimMode = isCoop && state.activeView !== "both" && state.dimOtherCoop;
    const minimapPfs = coopDimMode ? state.layout.playfields : visiblePfs;
    const minimapEntries = minimapPfs.map((pf) => ({
      label: pf.label || pf.id.toUpperCase(),
      mode: pf.mode,
      footing: state.footings[pf.id],
      colorChannel: pf.color_channel || null,
      dimmed: coopDimMode && pf.id !== state.activeView,
    }));
    minimap.renderPlayfields(minimapEntries, tNow, {
      showTrail: state.showTrail,
      showCom: state.showCom,
      showNextFoot: state.showNextFoot,
      comStyle: state.comStyle,
    });

    const inspFooting = state.footings[state.inspectorPfId];
    const inspChart = state.charts[state.inspectorPfId];
    const stepIdx = inspFooting ? findActiveStepIndex(inspFooting.steps, tNow) : -1;
    state.lastStepIdx = stepIdx;
    const tagEntries = visiblePfs.map((pf) => ({
      label: pf.label || pf.id.toUpperCase(),
      steps: state.footings[pf.id] ? state.footings[pf.id].steps : null,
    }));
    updateStepTagsUI(tagEntries, tNow);

    const timelineEntries = visiblePfs.map((pf) => ({
      label: pf.label || pf.id.toUpperCase(),
      chart: state.charts[pf.id],
      footing: state.footings[pf.id],
    }));
    timeline.render({
      duration: dur,
      currentTime: rawT,
      entries: timelineEntries,
      loopA: state.loopA,
      loopB: state.loopB,
    });
  } else {
    minimap.renderPlayfields([], 0);
  }
  requestAnimationFrame(tick);
}

initI18n().then(() => {
  applyI18n();
  if (PAGE_MODE === "local") {
    initSavedFolder();
  }
  loadSimfileIndex().catch(() => null);
});
requestAnimationFrame(tick);
