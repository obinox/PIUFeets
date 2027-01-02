import { initI18n, t } from "./i18n.js";
import { resolveCoopSpacing, solveFooting } from "./footing/solver.js";
import {
  buildSyncTraceFromCharts,
  buildSyncTraceFromRawStrips,
  syncSimfileForLayout,
} from "./simfiles/sync.js";
import { encodeRgbaToPacked } from "./vision/color_masks.js";
import { detectLayoutFromPacked } from "./vision/layout_detector.js";
import { createBufferedSliceReader, parseMp4VideoTrack } from "./vision/mp4_demuxer.js";
import {
  extractChartsFromPacked,
  extractChartsFromPrebuiltStrips,
  extractStripsAndVelocitiesFromPacked,
} from "./vision/note_extractor.js";

const SCAN_W = 320;
const SCAN_H = 180;
const MAX_GRAY_THUMBS = 72;
const TARGET_SAMPLE_FPS = 31.0; // ~30fps on 60fps videos, full native fps on <=30fps videos
const cancelledIds = new Set();

// Retain last scan buffers in worker RAM so Layout Calibration -> Re-extract
// finishes in ~2s without forcing the user to re-scan the video.
let lastScan = null;
let lastSyncTrace = null;

function waitForQueueDrain(decoder, maxQueue = 12) {
  if (decoder.decodeQueueSize < maxQueue) return Promise.resolve();
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(finish, 25);
    decoder.ondequeue = () => {
      if (decoder.decodeQueueSize < maxQueue) finish();
    };
  });
}

async function scanLocalMp4Fast({ id, file, fallbackDurationSec = 0, onProgress }) {
  if (
    typeof VideoDecoder !== "function" ||
    typeof EncodedVideoChunk !== "function" ||
    typeof OffscreenCanvas !== "function"
  ) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.unsupported_browser", null, "WebCodecs 또는 OffscreenCanvas를 지원하지 않는 브라우저입니다.")}`);
  }

  const track = await parseMp4VideoTrack(file);
  const support = await VideoDecoder.isConfigSupported(track.config);
  if (!support || !support.supported) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.unsupported_codec", { codec: track.config.codec }, `코덱 미지원 (${track.config.codec})`)}`);
  }

  const durationSec = track.durationSec || fallbackDurationSec || 0;
  const minSampleInterval = 1 / TARGET_SAMPLE_FPS;
  const grayInterval = Math.max(0.4, durationSec / MAX_GRAY_THUMBS);

  const offCanvas = new OffscreenCanvas(SCAN_W, SCAN_H);
  const ctx = offCanvas.getContext("2d", { willReadFrequently: true });

  const packedFrames = [];
  const timestamps = [];
  const grayThumbnails = [];
  let nextGrayTime = 0.2;
  let lastSampledT = -Infinity;
  let decodeErr = null;

  const decoder = new VideoDecoder({
    output(frame) {
      try {
        const tSec = frame.timestamp / 1e6;
        if (tSec < -0.005) return;
        if (lastSampledT > -Infinity && tSec < lastSampledT + minSampleInterval) return;
        lastSampledT = tSec;

        ctx.drawImage(frame, 0, 0, SCAN_W, SCAN_H);
        const img = ctx.getImageData(0, 0, SCAN_W, SCAN_H);
        const wantGray = tSec >= nextGrayTime && grayThumbnails.length < MAX_GRAY_THUMBS;
        const gray = wantGray ? new Uint8Array(SCAN_W * SCAN_H) : null;
        const packed = encodeRgbaToPacked(img.data, SCAN_W, SCAN_H, null, gray);
        packedFrames.push(packed);
        timestamps.push(tSec);
        if (gray) {
          grayThumbnails.push(gray);
          nextGrayTime = tSec + grayInterval;
        }
      } finally {
        frame.close();
      }
    },
    error(err) {
      decodeErr = err;
    },
  });

  const reader = createBufferedSliceReader(file);
  const samples = track.samples;
  const totalSamples = samples.length;
  let lastProgressAt = 0;

  try {
    decoder.configure(support.config || track.config);

    let firstKeyIdx = samples.findIndex((s) => s.isKey);
    if (firstKeyIdx < 0) {
      throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.no_keyframe", null, "키프레임을 찾을 수 없습니다.")}`);
    }

    for (let i = firstKeyIdx; i < totalSamples; i++) {
      if (cancelledIds.has(id)) {
        throw new Error(t("errors.scan_cancelled", null, "스캔이 취소되었습니다."));
      }
      if (decodeErr) {
        throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.decode_error", { detail: decodeErr.message || decodeErr }, `디코딩 오류 (${decodeErr.message || decodeErr})`)}`);
      }

      const s = samples[i];
      if (s.size === 0) continue;
      const bytes = await reader.read(s.offset, s.size);
      const chunk = new EncodedVideoChunk({
        type: s.isKey ? "key" : "delta",
        timestamp: Math.round(s.ptsSec * 1e6),
        duration: Math.max(0, Math.round((s.duration / track.timescale) * 1e6)),
        data: bytes,
      });
      decoder.decode(chunk);

      if (decoder.decodeQueueSize >= 12) {
        await waitForQueueDrain(decoder, 8);
      }

      const now = performance.now();
      if (onProgress && now - lastProgressAt >= 140) {
        lastProgressAt = now;
        const frac = (i + 1) / totalSamples;
        const curSec = Math.max(0, s.ptsSec);
        onProgress(
          frac,
          t(
            "worker.fast_decoding",
            { cur: Math.floor(curSec), dur: Math.floor(durationSec), frames: packedFrames.length },
            `고속 디코딩 중... (${Math.floor(curSec)}s / ${Math.floor(durationSec)}s · ${packedFrames.length}프레임)`
          )
        );
      }
    }

    await decoder.flush();
    if (decodeErr) {
      throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.decode_error", { detail: decodeErr.message || decodeErr }, `디코딩 오류 (${decodeErr.message || decodeErr})`)}`);
    }
  } finally {
    try {
      if (decoder.state !== "closed") decoder.close();
    } catch {
      // ignore close error
    }
  }

  if (packedFrames.length < 10) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.too_few_frames", null, "디코딩된 프레임이 너무 적습니다.")}`);
  }

  // Ensure timestamps are strictly monotonic if decoder delivered out-of-order PTS
  if (timestamps.length >= 2) {
    let ordered = true;
    for (let i = 1; i < timestamps.length; i++) {
      if (timestamps[i] < timestamps[i - 1]) {
        ordered = false;
        break;
      }
    }
    if (!ordered) {
      const idx = timestamps.map((_, i) => i).sort((a, b) => timestamps[a] - timestamps[b]);
      const pfSorted = idx.map((i) => packedFrames[i]);
      const tsSorted = idx.map((i) => timestamps[i]);
      return {
        packedFrames: pfSorted,
        grayThumbnails,
        timestamps: tsSorted,
        width: SCAN_W,
        height: SCAN_H,
        durationSec,
      };
    }
  }

  return {
    packedFrames,
    grayThumbnails,
    timestamps,
    width: SCAN_W,
    height: SCAN_H,
    durationSec,
  };
}

function solveAllFootings(layout, charts, style, overrides = {}) {
  const isCoop =
    layout &&
    (layout.layout_type === "coop_2" || layout.layout_type === "coop_3") &&
    layout.playfields.length >= 2;
  const footings = {};
  for (const pf of layout.playfields) {
    const ch = charts[pf.id];
    if (!ch) continue;
    const others = isCoop
      ? layout.playfields
          .filter((o) => o.id !== pf.id && charts[o.id])
          .map((o) => charts[o.id])
      : null;
    footings[pf.id] = solveFooting(ch, style || { preset: "standard" }, overrides[pf.id] || {}, others);
  }
  if (isCoop) {
    resolveCoopSpacing(footings, style?.heel_toe !== false);
  }
  return footings;
}

function runAnalysisPipeline({
  id,
  videoId,
  packedFrames,
  grayThumbnails,
  timestamps,
  width,
  height,
  durationSec,
  difficultyHints,
  style,
  simfileCandidate = null,
  forceVision = false,
  progressBase = 0.0,
  progressSpan = 1.0,
}) {
  lastScan = {
    videoId,
    packedFrames,
    grayThumbnails,
    timestamps,
    width,
    height,
    durationSec,
    difficultyHints,
  };

  self.postMessage({
    id,
    type: "progress",
    progress: progressBase + progressSpan * 0.15,
    message: t("worker.detecting_layout", null, "리셉터 및 싱글/더블 레이아웃 탐지 중..."),
  });
  const layout = detectLayoutFromPacked({
    packedFrames,
    grayThumbnails,
    timestamps,
    width,
    height,
    durationSec,
    difficultyHints,
  });

  const { stripMap, velMap, sharedVel } = extractStripsAndVelocitiesFromPacked({
    packedFrames,
    timestamps,
    width,
    height,
    layout,
  });
  lastSyncTrace = buildSyncTraceFromRawStrips(videoId, stripMap, velMap, timestamps, layout);

  let charts = null;
  if (!forceVision && simfileCandidate && simfileCandidate.sscText && simfileCandidate.song) {
    self.postMessage({
      id,
      type: "progress",
      progress: progressBase + progressSpan * 0.55,
      message: t("worker.ssc_auto_syncing", { title: simfileCandidate.song.title }, `SSC 채보(${simfileCandidate.song.title}) 자동 싱크 정렬 중...`),
    });
    try {
      const synced = syncSimfileForLayout({
        sscText: simfileCandidate.sscText,
        songMeta: simfileCandidate.song,
        chartAssignments: simfileCandidate.chartAssignments,
        layout,
        trace: lastSyncTrace,
        videoId,
        speedScale: 1.0,
        strict: true,
      });
      if (synced && synced.charts) {
        charts = synced.charts;
      }
    } catch {
      charts = null;
    }
  }

  if (!charts) {
    charts = extractChartsFromPrebuiltStrips({
      videoId,
      packedFrames,
      timestamps,
      width,
      height,
      layout,
      stripMap,
      velMap,
      sharedVel,
      onProgress: (p, msg) => {
        self.postMessage({
          id,
          type: "progress",
          progress: progressBase + progressSpan * (0.30 + 0.55 * p),
          message: msg,
        });
      },
    });
  }

  self.postMessage({
    id,
    type: "progress",
    progress: progressBase + progressSpan * 0.90,
    message: t("worker.solving_footing", null, "생체역학 발 배치(DP) 계산 중..."),
  });
  const footings = solveAllFootings(layout, charts, style || { preset: "standard" }, {});

  return { layout, charts, footings };
}

self.onmessage = async (ev) => {
  const { id, type, payload } = ev.data;
  if (type === "cancel") {
    cancelledIds.add(id);
    return;
  }

  try {
    await initI18n();
    if (type === "analyze_local_mp4") {
      const { file, videoId, durationSec, difficultyHints, style, simfileCandidate, forceVision } = payload;
      const scanData = await scanLocalMp4Fast({
        id,
        file,
        fallbackDurationSec: durationSec,
        onProgress: (p, msg) => {
          self.postMessage({ id, type: "progress", progress: 0.04 + 0.68 * p, message: msg });
        },
      });
      if (cancelledIds.has(id)) {
        throw new Error(t("errors.scan_cancelled", null, "스캔이 취소되었습니다."));
      }
      const result = runAnalysisPipeline({
        id,
        videoId,
        packedFrames: scanData.packedFrames,
        grayThumbnails: scanData.grayThumbnails,
        timestamps: scanData.timestamps,
        width: scanData.width,
        height: scanData.height,
        durationSec: scanData.durationSec,
        difficultyHints,
        style,
        simfileCandidate: simfileCandidate || null,
        forceVision: Boolean(forceVision),
        progressBase: 0.72,
        progressSpan: 0.28,
      });
      self.postMessage({ id, type: "result", result });
      return;
    }

    if (type === "analyze_scan") {
      const result = runAnalysisPipeline({
        id,
        ...payload,
        progressBase: 0.0,
        progressSpan: 1.0,
      });
      self.postMessage({ id, type: "result", result });
      return;
    }

    if (type === "reextract_layout") {
      if (!lastScan) {
        throw new Error(t("worker.no_previous_scan", null, "이전 스캔 데이터가 없습니다. 먼저 영상을 스캔해 주세요."));
      }
      const { layout, style } = payload;
      const charts = extractChartsFromPacked({
        videoId: lastScan.videoId,
        packedFrames: lastScan.packedFrames,
        timestamps: lastScan.timestamps,
        width: lastScan.width,
        height: lastScan.height,
        layout,
        onProgress: (p, msg) => {
          self.postMessage({ id, type: "progress", progress: 0.10 + 0.75 * p, message: msg });
        },
      });

      self.postMessage({ id, type: "progress", progress: 0.90, message: t("worker.recalculating_footing", null, "발 배치 재계산 중...") });
      const footings = solveAllFootings(layout, charts, style || { preset: "standard" }, {});

      self.postMessage({ id, type: "result", result: { layout, charts, footings } });
      return;
    }

    if (type === "apply_simfile") {
      const { videoId, layout, existingCharts, sscText, songMeta, chartAssignments, speedScale, style } = payload;
      const trace =
        lastSyncTrace && lastSyncTrace.video_id === videoId
          ? lastSyncTrace
          : buildSyncTraceFromCharts(videoId, existingCharts || {}, layout);
      const synced = syncSimfileForLayout({
        sscText,
        songMeta,
        chartAssignments,
        layout,
        trace,
        videoId,
        speedScale: speedScale ?? 1.0,
        strict: false,
      });
      if (!synced || !synced.charts) {
        throw new Error(t("simfile.sync_failed", { reason: synced?.info?.reason || "unknown" }, `SSC 싱크 정렬 실패: ${synced?.info?.reason || "unknown"}`));
      }
      const footings = solveAllFootings(layout, synced.charts, style || { preset: "standard" }, {});
      self.postMessage({ id, type: "result", result: { charts: synced.charts, footings, syncInfo: synced.info } });
      return;
    }

    if (type === "solve_all_footings") {
      const { layout, charts, style, overrides } = payload;
      const footings = solveAllFootings(layout, charts, style || { preset: "standard" }, overrides || {});
      self.postMessage({ id, type: "result", result: { footings } });
      return;
    }

    if (type === "solve_footing") {
      const { chart, style, overrides } = payload;
      const footing = solveFooting(chart, style, overrides);
      self.postMessage({ id, type: "result", result: { footing } });
      return;
    }

    throw new Error(`Unknown worker task: ${type}`);
  } catch (err) {
    self.postMessage({ id, type: "error", error: err?.message || String(err) });
  } finally {
    cancelledIds.delete(id);
  }
};
