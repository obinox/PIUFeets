import { solveFooting } from "./footing/solver.js";
import { detectLayoutFromPacked } from "./vision/layout_detector.js";
import { extractChartsFromPacked } from "./vision/note_extractor.js";

// Retain last scan buffers in worker RAM so Layout Calibration -> Re-extract
// finishes in ~2s without forcing the user to re-scan the YouTube video.
let lastScan = null;

self.onmessage = (ev) => {
  const { id, type, payload } = ev.data;
  try {
    if (type === "analyze_scan") {
      const {
        videoId,
        packedFrames,
        grayThumbnails,
        timestamps,
        width,
        height,
        durationSec,
        difficultyHints,
        style,
      } = payload;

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

      self.postMessage({ id, type: "progress", progress: 0.15, message: "리셉터 및 싱글/더블 레이아웃 탐지 중..." });
      const layout = detectLayoutFromPacked({
        packedFrames,
        grayThumbnails,
        timestamps,
        width,
        height,
        durationSec,
        difficultyHints,
      });

      const charts = extractChartsFromPacked({
        videoId,
        packedFrames,
        timestamps,
        width,
        height,
        layout,
        onProgress: (p, msg) => {
          self.postMessage({ id, type: "progress", progress: 0.30 + 0.55 * p, message: msg });
        },
      });

      self.postMessage({ id, type: "progress", progress: 0.90, message: "생체역학 발 배치(DP) 계산 중..." });
      const footings = {};
      for (const pf of layout.playfields) {
        footings[pf.id] = solveFooting(charts[pf.id], style || { preset: "standard" }, {});
      }

      self.postMessage({ id, type: "result", result: { layout, charts, footings } });
      return;
    }

    if (type === "reextract_layout") {
      if (!lastScan) {
        throw new Error("이전 스캔 데이터가 없습니다. 먼저 영상을 스캔해 주세요.");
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

      self.postMessage({ id, type: "progress", progress: 0.90, message: "발 배치 재계산 중..." });
      const footings = {};
      for (const pf of layout.playfields) {
        footings[pf.id] = solveFooting(charts[pf.id], style || { preset: "standard" }, {});
      }

      self.postMessage({ id, type: "result", result: { layout, charts, footings } });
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
  }
};
