import { PRESET_WEIGHTS } from "./footing/presets.js";
import { MinimapRenderer, findActiveStepIndex } from "./minimap.js";
import { OverlayRenderer } from "./overlay.js";
import { TimelineRenderer } from "./timeline.js";
import { scanLocalMp4InBrowser, scanYouTubeViaTabCapture } from "./vision/scanner.js";
import { YouTubeController, extractYouTubeId, parseDifficultyHints } from "./youtube.js";

const $ = (id) => document.getElementById(id);

const els = {
  urlForm: $("url-form"),
  urlInput: $("url-input"),
  loadYtBtn: $("load-yt-btn"),
  scanRateSelect: $("scan-rate-select"),
  scanBtn: $("scan-btn"),
  cancelScanBtn: $("cancel-scan-btn"),
  uploadBtn: $("upload-btn"),
  fileInput: $("file-input"),
  pfSwitcher: $("pf-switcher"),
  calibrateBtn: $("calibrate-btn"),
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
  editHint: $("edit-hint"),
  minimapCanvas: $("minimap-canvas"),
  facingReadout: $("facing-readout"),
  stepTags: $("step-tags"),
  presetGroup: $("preset-group"),
  optHeelToe: $("opt-heel-toe"),
  diffStrip: $("diff-strip"),
  diffText: $("diff-text"),
  jumpDiffBtn: $("jump-diff-btn"),
  resetOverridesBtn: $("reset-overrides-btn"),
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

function callWorker(type, payload, { transfer = [], onProgress = null } = {}) {
  return new Promise((resolve, reject) => {
    const id = workerReqId++;
    workerPending.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, type, payload }, transfer);
  });
}

const state = {
  sourceType: null, // "youtube" | "local"
  videoId: null,
  localObjectUrl: null,
  title: "",
  durationSec: 0,
  isScanning: false,
  scanAbort: null,
  layout: null,
  charts: {},
  footings: {},
  overrides: {},
  activeView: "p1",
  inspectorPfId: "p1",
  style: { preset: "standard", weights: { ...PRESET_WEIGHTS.standard }, heel_toe: false },
  syncOffsetMs: 0,
  loopA: null,
  loopB: null,
  calibrationMode: false,
  calDraftLayout: null,
  calDrag: null,
  lastStepIdx: -999,
  changedStepTimes: [],
  getVisiblePlayfields() {
    if (!this.layout) return [];
    if (this.activeView === "both") return this.layout.playfields;
    return this.layout.playfields.filter((pf) => pf.id === this.activeView);
  },
};

const yt = new YouTubeController("yt-mount", {
  onStateChange: () => syncPlayButtonUI(),
});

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
  if (state.sourceType === "youtube") return !yt.isPlaying;
  if (state.sourceType === "local") return els.localVideo.paused;
  return true;
}

function getMediaTime() {
  if (state.sourceType === "youtube") return yt.getSmoothTime();
  if (state.sourceType === "local") return els.localVideo.currentTime || 0;
  return 0;
}

function getMediaDuration() {
  if (state.sourceType === "youtube") return yt.getDuration() || state.durationSec || 0;
  if (state.sourceType === "local") return els.localVideo.duration || state.durationSec || 0;
  return 0;
}

function playMedia() {
  if (state.sourceType === "youtube") yt.play();
  else if (state.sourceType === "local") els.localVideo.play();
}

function pauseMedia() {
  if (state.sourceType === "youtube") yt.pause();
  else if (state.sourceType === "local") els.localVideo.pause();
}

function seekMedia(sec) {
  if (state.sourceType === "youtube") yt.seekTo(sec);
  else if (state.sourceType === "local") els.localVideo.currentTime = Math.max(0, sec);
}

function setMediaRate(rate) {
  if (state.sourceType === "youtube") yt.setPlaybackRate(rate);
  else if (state.sourceType === "local") els.localVideo.playbackRate = rate;
}

function togglePlay() {
  if (!state.sourceType || state.isScanning) return;
  if (isMediaPaused()) playMedia();
  else pauseMedia();
}

function syncPlayButtonUI() {
  const paused = isMediaPaused();
  els.playBtn.textContent = paused ? "재생" : "정지";
  const showEdit = Boolean(state.layout) && paused && !state.calibrationMode && !state.isScanning;
  els.editHint.classList.toggle("hidden", !showEdit);
}

els.localVideo.addEventListener("play", syncPlayButtonUI);
els.localVideo.addEventListener("pause", syncPlayButtonUI);

function formatTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.000";
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(3).padStart(6, "0")}`;
}

function setStatus(message, progress = null, isError = false) {
  if (!message) {
    els.statusStrip.classList.add("hidden");
    els.jobBar.classList.add("hidden");
    return;
  }
  els.statusStrip.classList.remove("hidden");
  els.statusStrip.classList.toggle("error", isError);
  els.statusText.textContent = message;
  if (progress !== null) {
    els.jobBar.classList.remove("hidden");
    const pct = Math.round(progress * 100);
    els.jobFill.style.width = `${pct}%`;
    els.statusPct.textContent = `${pct}%`;
  } else {
    els.jobBar.classList.add("hidden");
    els.statusPct.textContent = "";
  }
}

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
    options.push({ key: "both", label: "양쪽" });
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

function updateOverrideResetVisibility() {
  const ov = state.overrides[state.inspectorPfId] || {};
  els.resetOverridesBtn.classList.toggle("hidden", Object.keys(ov).length === 0);
}

function updateSummaryPanel() {
  const footing = state.footings[state.inspectorPfId];
  if (!footing) return;
  const s = footing.summary;
  els.stepCountReadout.textContent = `${s.total_steps} steps`;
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
  state.activeView = state.inspectorPfId;
  state.lastStepIdx = -999;

  buildPlayfieldSwitcher();
  updateSummaryPanel();
  updateOverrideResetVisibility();
  enablePlaybackControls(true);
  syncPlayButtonUI();

  const minConf = Math.min(...layout.playfields.map((pf) => pf.confidence ?? 1));
  if (minConf < 0.55) {
    setStatus("레이아웃 자동 탐지 신뢰도가 낮습니다. 상단 '보정'으로 리셉터 위치를 맞춰주세요.", null, false);
    toggleCalibration(true);
  } else {
    const totalNotes = Object.values(charts).reduce((s, c) => s + c.notes.length, 0);
    setStatus(`분석 완료 (${layout.layout_type} · ${totalNotes}노트 추출)`, null, false);
  }
}

async function runWorkerOnScan(scanData, difficultyHints) {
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
    },
    {
      transfer,
      onProgress: (p, msg) => setStatus(msg, 0.72 + 0.28 * p, false),
    }
  );
  applyAnalysisResult(res);
}

// --- Load YouTube URL ---
els.urlForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const raw = els.urlInput.value.trim();
  if (!raw) return;
  try {
    const videoId = extractYouTubeId(raw);
    pauseMedia();
    if (state.localObjectUrl) {
      URL.revokeObjectURL(state.localObjectUrl);
      state.localObjectUrl = null;
    }
    state.sourceType = "youtube";
    state.videoId = videoId;
    state.layout = null;
    state.charts = {};
    state.footings = {};
    state.overrides = {};
    state.loopA = null;
    state.loopB = null;

    els.emptyState.classList.add("hidden");
    els.localVideo.classList.add("hidden");
    els.ytMount.classList.remove("hidden");
    els.pfSwitcher.classList.add("hidden");
    els.calibrateBtn.disabled = true;

    setStatus("유튜브 플레이어 불러오는 중...", null, false);
    await yt.load(videoId);
    state.title = yt.getTitle();
    state.durationSec = yt.getDuration();
    els.scanBtn.disabled = false;
    enablePlaybackControls(true);
    setStatus("영상 준비 완료 — 상단 '스캔' 버튼을 눌러 현재 탭 공유를 허용하면 분석이 시작됩니다.", null, false);
  } catch (err) {
    setStatus(err.message, null, true);
  }
});

// --- 2x Tab-Capture YouTube Scan ---
els.scanBtn.addEventListener("click", async () => {
  if (state.sourceType !== "youtube" || state.isScanning) return;
  state.isScanning = true;
  state.scanAbort = new AbortController();
  els.scanBtn.classList.add("hidden");
  els.cancelScanBtn.classList.remove("hidden");
  els.loadYtBtn.disabled = true;
  els.uploadBtn.disabled = true;
  els.scanBlocker.classList.remove("hidden");
  setStatus("브라우저 상단 팝업에서 '현재 탭' 공유를 허용해 주세요...", 0.02, false);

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
    setStatus(err.message || "스캔에 실패했습니다.", null, true);
    yt.pause();
    yt.setPlaybackRate(1.0);
    yt.unMute();
  } finally {
    state.isScanning = false;
    state.scanAbort = null;
    els.scanBtn.classList.remove("hidden");
    els.cancelScanBtn.classList.add("hidden");
    els.loadYtBtn.disabled = false;
    els.uploadBtn.disabled = false;
    els.scanBlocker.classList.add("hidden");
    syncPlayButtonUI();
  }
});

els.cancelScanBtn.addEventListener("click", () => {
  if (state.scanAbort) state.scanAbort.abort();
});

// --- Local MP4 Direct Browser Scan ---
els.uploadBtn.addEventListener("click", () => els.fileInput.click());
els.fileInput.addEventListener("change", async () => {
  const file = els.fileInput.files?.[0];
  if (!file) return;
  els.fileInput.value = "";

  pauseMedia();
  if (state.localObjectUrl) URL.revokeObjectURL(state.localObjectUrl);
  state.localObjectUrl = URL.createObjectURL(file);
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
  els.ytMount.classList.add("hidden");
  els.localVideo.classList.remove("hidden");
  els.scanBtn.disabled = true;
  els.localVideo.src = state.localObjectUrl;

  await new Promise((resolve, reject) => {
    els.localVideo.onloadedmetadata = () => resolve();
    els.localVideo.onerror = () => reject(new Error("MP4 파일을 열 수 없습니다."));
  }).catch((err) => {
    setStatus(err.message, null, true);
    return;
  });

  state.durationSec = els.localVideo.duration || 0;
  state.isScanning = true;
  state.scanAbort = new AbortController();
  els.cancelScanBtn.classList.remove("hidden");
  els.loadYtBtn.disabled = true;
  els.uploadBtn.disabled = true;

  try {
    const scanData = await scanLocalMp4InBrowser({
      videoEl: els.localVideo,
      scanRate: 4.0,
      signal: state.scanAbort.signal,
      onProgress: (p, msg) => setStatus(msg, 0.04 + 0.68 * p, false),
    });
    const hints = parseDifficultyHints(file.name);
    await runWorkerOnScan(scanData, hints);
  } catch (err) {
    setStatus(err.message || "로컬 MP4 분석에 실패했습니다.", null, true);
  } finally {
    state.isScanning = false;
    state.scanAbort = null;
    els.cancelScanBtn.classList.add("hidden");
    els.loadYtBtn.disabled = false;
    els.uploadBtn.disabled = false;
    syncPlayButtonUI();
  }
});

// --- Instant Browser DP Recalculation ---
let recalcTimer = null;

function diffFootingSteps(prevPlan, nextPlan) {
  if (!prevPlan || !nextPlan || !prevPlan.steps || !nextPlan.steps) return [];
  const changed = [];
  const n = Math.min(prevPlan.steps.length, nextPlan.steps.length);
  for (let i = 0; i < n; i++) {
    const a = prevPlan.steps[i];
    const b = nextPlan.steps[i];
    const sameL = a.left_panels.join(",") === b.left_panels.join(",");
    const sameR = a.right_panels.join(",") === b.right_panels.join(",");
    const sameF = a.facing_deg === b.facing_deg;
    if (!sameL || !sameR || !sameF) {
      changed.push(b.time_sec);
    }
  }
  return changed;
}

function updateDiffStrip(changedTimes) {
  state.changedStepTimes = changedTimes;
  els.diffStrip.classList.remove("hidden");
  if (changedTimes.length > 0) {
    els.diffStrip.classList.add("changed");
    els.diffText.textContent = `변경됨: ${changedTimes.length}개 스텝`;
    els.jumpDiffBtn.classList.remove("hidden");
  } else {
    els.diffStrip.classList.remove("changed");
    els.diffText.textContent = "변경 없음 (현재 채보 동일)";
    els.jumpDiffBtn.classList.add("hidden");
  }
}

async function recomputePlayfield(pfId, { trackDiff = false } = {}) {
  const chart = state.charts[pfId];
  if (!chart) return;
  const prevPlan = state.footings[pfId];
  const ov = state.overrides[pfId] || {};
  const { footing } = await callWorker("solve_footing", {
    chart,
    style: state.style,
    overrides: ov,
  });
  state.footings[pfId] = footing;
  if (trackDiff && pfId === state.inspectorPfId) {
    updateDiffStrip(diffFootingSteps(prevPlan, footing));
  }
  state.lastStepIdx = -999;
  updateSummaryPanel();
  updateOverrideResetVisibility();
}

async function recomputeAllPlayfields({ trackDiff = true } = {}) {
  if (!state.layout) return;
  for (const pf of state.layout.playfields) {
    await recomputePlayfield(pf.id, { trackDiff });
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
});
els.calApplyBtn.addEventListener("click", async () => {
  if (!state.calDraftLayout) return;
  try {
    const draft = structuredClone(state.calDraftLayout);
    toggleCalibration(false);
    setStatus("보정된 레이아웃으로 노트 재추출 중...", 0.1, false);
    const res = await callWorker(
      "reextract_layout",
      { layout: draft, style: state.style },
      { onProgress: (p, msg) => setStatus(msg, p, false) }
    );
    applyAnalysisResult(res);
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
  recomputeAllPlayfields({ trackDiff: false }).catch((err) => setStatus(err.message, null, true));
});

for (const [input, out, key, digits] of [
  [els.wTwist, els.valTwist, "twist", 1],
  [els.wSpin, els.valSpin, "spin_bonus", 2],
  [els.wDouble, els.valDouble, "double_step", 1],
  [els.wBracket, els.valBracket, "bracket", 1],
]) {
  input.addEventListener("input", () => {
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

els.jumpDiffBtn.addEventListener("click", () => {
  if (!state.changedStepTimes.length) return;
  const now = getMediaTime() + state.syncOffsetMs / 1000;
  const next = state.changedStepTimes.find((t) => t > now + 0.05) ?? state.changedStepTimes[0];
  pauseMedia();
  seekMedia(Math.max(0, next - state.syncOffsetMs / 1000));
});

els.resetOverridesBtn.addEventListener("click", () => {
  state.overrides[state.inspectorPfId] = {};
  recomputePlayfield(state.inspectorPfId).catch((err) => setStatus(err.message, null, true));
});

// Pattern jump buttons
document.querySelectorAll(".metric-cell[data-jump-tag]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tag = btn.dataset.jumpTag;
    const footing = state.footings[state.inspectorPfId];
    const chart = state.charts[state.inspectorPfId];
    if (!footing || !chart) return;
    const now = getMediaTime() + state.syncOffsetMs / 1000;

    let targetSec = null;
    if (tag === "LOW_CONF") {
      const lows = chart.notes.filter((n) => n.confidence < 0.55);
      if (!lows.length) return;
      const next = lows.find((n) => n.time_sec > now + 0.05) || lows[0];
      targetSec = next.time_sec;
    } else {
      const matches = footing.steps.filter((s) => s.tags.includes(tag));
      if (!matches.length) return;
      const next = matches.find((s) => s.time_sec > now + 0.05) || matches[0];
      targetSec = next.time_sec;
    }
    if (targetSec != null) {
      seekMedia(Math.max(0, targetSec - state.syncOffsetMs / 1000));
    }
  });
});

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

  if (!state.layout || !isMediaPaused()) {
    togglePlay();
    return;
  }

  const hit = overlay.pickNoteAt(px, py);
  if (hit) {
    state.inspectorPfId = hit.pfId;
    const ov = { ...(state.overrides[hit.pfId] || {}) };
    if (e.altKey) delete ov[hit.note.id];
    else {
      const curFoot = ov[hit.note.id] || hit.foot || "L";
      ov[hit.note.id] = curFoot === "L" ? "R" : "L";
    }
    state.overrides[hit.pfId] = ov;
    await recomputePlayfield(hit.pfId);
    return;
  }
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

  if (state.calDrag.kind === "receptor_y") {
    pf.receptor_y = Number(yNorm.toFixed(4));
    pf.scan_y_top = Number(Math.min(0.88, yNorm + pf.lane_width * 0.45).toFixed(4));
  } else {
    let leftEdge = pf.lane_x[0] - pf.lane_width * 0.5;
    let rightEdge = pf.lane_x[n - 1] + pf.lane_width * 0.5;
    if (state.calDrag.kind === "left") leftEdge = Math.min(rightEdge - 0.12, xNorm);
    if (state.calDrag.kind === "right") rightEdge = Math.max(leftEdge + 0.12, xNorm);
    const lw = (rightEdge - leftEdge) / n;
    pf.lane_width = Number(lw.toFixed(4));
    pf.lane_x = Array.from({ length: n }, (_, i) => Number((leftEdge + (i + 0.5) * lw).toFixed(4)));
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

function updateStepTagsUI(step) {
  if (!step) {
    els.facingReadout.textContent = "0° · 정면";
    els.stepTags.innerHTML = "";
    return;
  }
  const f = step.facing_deg;
  const dirLabel =
    f === 0 ? "정면" : f === 180 ? "뒤돌기" : f > 0 ? "우측 틀기" : "좌측 틀기";
  els.facingReadout.textContent = `${f >= 0 ? "+" : ""}${f}° · ${dirLabel}`;

  const labels = {
    TWIST: ["틀기", ""],
    BACK_180: ["180° 등지기", "warn"],
    SPIN_360: ["360° 회전", "spin"],
    BRACKET: ["브라켓", ""],
    DOUBLE_STEP: ["더블스텝", "danger"],
    HOLD_SWITCH: ["홀드 전환", "warn"],
    UNRESOLVED: ["해석 불가", "danger"],
  };
  els.stepTags.innerHTML = "";
  for (const t of step.tags) {
    const [txt, cls] = labels[t] || [t, ""];
    const span = document.createElement("span");
    span.className = `step-tag ${cls}`;
    span.textContent = txt;
    els.stepTags.appendChild(span);
  }
}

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
    const minimapEntries = visiblePfs.map((pf) => ({
      label: pf.label || pf.id.toUpperCase(),
      mode: pf.mode,
      footing: state.footings[pf.id],
    }));
    minimap.renderPlayfields(minimapEntries, tNow);

    const inspFooting = state.footings[state.inspectorPfId];
    const inspChart = state.charts[state.inspectorPfId];
    const stepIdx = inspFooting ? findActiveStepIndex(inspFooting.steps, tNow) : -1;
    if (stepIdx !== state.lastStepIdx) {
      state.lastStepIdx = stepIdx;
      updateStepTagsUI(inspFooting && stepIdx >= 0 ? inspFooting.steps[stepIdx] : null);
    }

    timeline.render({
      duration: dur,
      currentTime: rawT,
      chart: inspChart,
      footing: inspFooting,
      loopA: state.loopA,
      loopB: state.loopB,
    });
  } else {
    minimap.renderPlayfields([], 0);
  }
  requestAnimationFrame(tick);
}

requestAnimationFrame(tick);
