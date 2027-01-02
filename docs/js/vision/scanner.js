import { t } from "../i18n.js";
import { encodeRgbaToPacked } from "./color_masks.js";

export const SCAN_W = 320;
export const SCAN_H = 180;
const MAX_GRAY_THUMBS = 72;

/**
 * Scan a YouTube IFrame video at 2x speed using getDisplayMedia (+ Region Capture API when available).
 * Captures compact 1-byte-per-pixel PIU color frames and phase-locked video timestamps.
 */
export async function scanYouTubeViaTabCapture({
  yt,
  playerBoxEl,
  scanRate = 2.0,
  signal = null,
  onProgress = null,
}) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
    throw new Error(
      t("errors.scan_unsupported_browser", null, "이 브라우저는 탭 화면 캡처(getDisplayMedia)를 지원하지 않습니다. Chrome 또는 Edge를 사용해 주세요.")
    );
  }

  // Request current-tab capture (exclude mouse cursor)
  const stream = await navigator.mediaDevices.getDisplayMedia({
    video: {
      frameRate: { ideal: 60, max: 60 },
      displaySurface: "browser",
      cursor: "never",
    },
    audio: false,
    preferCurrentTab: true,
    selfBrowserSurface: "include",
  });

  const track = stream.getVideoTracks()[0];
  let usedRegionCrop = false;
  try {
    if (window.CropTarget && typeof window.CropTarget.fromElement === "function" && typeof track.cropTo === "function") {
      const target = await window.CropTarget.fromElement(playerBoxEl);
      await track.cropTo(target);
      usedRegionCrop = true;
    }
  } catch {
    usedRegionCrop = false;
  }

  const capVideo = document.createElement("video");
  capVideo.muted = true;
  capVideo.playsInline = true;
  capVideo.srcObject = stream;
  await capVideo.play();

  const offCanvas = document.createElement("canvas");
  offCanvas.width = SCAN_W;
  offCanvas.height = SCAN_H;
  const ctx = offCanvas.getContext("2d", { willReadFrequently: true });

  const packedFrames = [];
  const timestamps = [];
  const grayThumbnails = [];

  try {
    yt.mute();
    yt.forceCleanHighQuality();
    yt.setPlaybackRate(scanRate);
    yt.seekTo(0);
    yt.play();

    // Wait briefly until playback actually starts and duration is known
    const startWait = performance.now();
    while (performance.now() - startWait < 8000) {
      if (signal?.aborted) throw new Error(t("errors.scan_cancelled", null, "스캔이 취소되었습니다."));
      if (yt.isPlaying && yt.getDuration() > 1) break;
      await new Promise((r) => setTimeout(r, 80));
    }
    const duration = yt.getDuration();
    if (!duration || duration <= 1) {
      throw new Error(
        t("errors.scan_yt_duration", null, "유튜브 영상 길이를 읽지 못했습니다. 재생이 차단된 영상일 수 있습니다.")
      );
    }

    // Re-apply caption-off + HD quality hint and let stream stabilize cleanly at 0s
    yt.forceCleanHighQuality();
    yt.seekTo(0);
    await new Promise((r) => setTimeout(r, 320));

    const grayInterval = Math.max(0.5, duration / MAX_GRAY_THUMBS);
    let nextGrayTime = 0.2;
    let lastCapturedT = -1;
    let stalledSince = null;

    await new Promise((resolve, reject) => {
      let finished = false;
      const done = (err = null) => {
        if (finished) return;
        finished = true;
        if (err) reject(err);
        else resolve();
      };

      track.addEventListener("ended", () => done(new Error(t("errors.scan_tab_ended", null, "탭 공유가 중단되었습니다."))), { once: true });

      const sampleFrame = () => {
        if (finished) return;
        if (signal?.aborted) {
          done(new Error(t("errors.scan_cancelled", null, "스캔이 취소되었습니다.")));
          return;
        }

        const tNow = yt.getSmoothTime();
        const ended = tNow >= duration - 0.35 || (!yt.isPlaying && tNow > duration * 0.92 && packedFrames.length > 30);
        if (ended) {
          done();
          return;
        }

        // Only sample when YouTube is actively playing and video time advanced (>= 14ms -> <= ~60 video fps)
        if (yt.isPlaying && tNow > lastCapturedT + 0.014 && capVideo.videoWidth > 0) {
          stalledSince = null;
          lastCapturedT = tNow;

          if (usedRegionCrop) {
            ctx.drawImage(capVideo, 0, 0, SCAN_W, SCAN_H);
          } else {
            // Fallback crop using viewport-relative bounding box of playerBoxEl
            const rect = playerBoxEl.getBoundingClientRect();
            const scaleX = capVideo.videoWidth / Math.max(1, window.innerWidth);
            const scaleY = capVideo.videoHeight / Math.max(1, window.innerHeight);
            ctx.drawImage(
              capVideo,
              Math.max(0, rect.left * scaleX),
              Math.max(0, rect.top * scaleY),
              Math.max(1, rect.width * scaleX),
              Math.max(1, rect.height * scaleY),
              0,
              0,
              SCAN_W,
              SCAN_H
            );
          }

          const img = ctx.getImageData(0, 0, SCAN_W, SCAN_H);
          const wantGray = tNow >= nextGrayTime && grayThumbnails.length < MAX_GRAY_THUMBS;
          const gray = wantGray ? new Uint8Array(SCAN_W * SCAN_H) : null;
          const packed = encodeRgbaToPacked(img.data, SCAN_W, SCAN_H, null, gray);
          packedFrames.push(packed);
          timestamps.push(tNow);
          if (gray) {
            grayThumbnails.push(gray);
            nextGrayTime = tNow + grayInterval;
          }

          if (onProgress) {
            const frac = Math.min(0.99, tNow / duration);
            onProgress(
              frac,
              t(
                "worker.yt_scanning",
                { cur: Math.floor(tNow), dur: Math.floor(duration), frames: packedFrames.length },
                `유튜브 스캔 중... (${Math.floor(tNow)}s / ${Math.floor(duration)}s · ${packedFrames.length}프레임)`
              )
            );
          }
        } else if (!yt.isPlaying && packedFrames.length > 0) {
          if (stalledSince === null) stalledSince = performance.now();
          else if (performance.now() - stalledSince > 3500) {
            // YouTube stopped at end of video
            done();
            return;
          }
        }

        if (typeof capVideo.requestVideoFrameCallback === "function") {
          capVideo.requestVideoFrameCallback(sampleFrame);
        } else {
          requestAnimationFrame(sampleFrame);
        }
      };

      if (typeof capVideo.requestVideoFrameCallback === "function") {
        capVideo.requestVideoFrameCallback(sampleFrame);
      } else {
        requestAnimationFrame(sampleFrame);
      }
    });

    yt.pause();
    yt.setPlaybackRate(1.0);
    yt.unMute();
    yt.seekTo(0);

    return {
      packedFrames,
      grayThumbnails,
      timestamps,
      width: SCAN_W,
      height: SCAN_H,
      durationSec: yt.getDuration(),
    };
  } finally {
    stream.getTracks().forEach((t) => t.stop());
    capVideo.srcObject = null;
  }
}

/**
 * Scan a local MP4 file directly in-browser via an offscreen <video> at 4x muted speed
 * (no tab-share prompt needed!).
 */
export async function scanLocalMp4InBrowser({
  videoEl,
  scanRate = 4.0,
  signal = null,
  onProgress = null,
}) {
  const offCanvas = document.createElement("canvas");
  offCanvas.width = SCAN_W;
  offCanvas.height = SCAN_H;
  const ctx = offCanvas.getContext("2d", { willReadFrequently: true });

  const duration = videoEl.duration || 0;
  if (!duration || duration <= 0.5) {
    throw new Error(t("errors.scan_local_duration", null, "로컬 MP4 영상 길이를 읽지 못했습니다."));
  }

  const packedFrames = [];
  const timestamps = [];
  const grayThumbnails = [];
  const grayInterval = Math.max(0.4, duration / MAX_GRAY_THUMBS);
  let nextGrayTime = 0.2;
  let lastT = -1;

  const prevMuted = videoEl.muted;
  videoEl.muted = true;
  videoEl.currentTime = 0;
  videoEl.playbackRate = scanRate;
  await videoEl.play();

  try {
    await new Promise((resolve, reject) => {
      let finished = false;
      const done = (err = null) => {
        if (finished) return;
        finished = true;
        if (err) reject(err);
        else resolve();
      };

      videoEl.addEventListener("ended", () => done(), { once: true });

      const sampleFrame = () => {
        if (finished) return;
        if (signal?.aborted) {
          done(new Error(t("errors.scan_cancelled", null, "스캔이 취소되었습니다.")));
          return;
        }
        const tNow = videoEl.currentTime;
        if (videoEl.ended || tNow >= duration - 0.08) {
          done();
          return;
        }
        if (tNow > lastT + 0.008 && videoEl.videoWidth > 0) {
          lastT = tNow;
          ctx.drawImage(videoEl, 0, 0, SCAN_W, SCAN_H);
          const img = ctx.getImageData(0, 0, SCAN_W, SCAN_H);
          const wantGray = tNow >= nextGrayTime && grayThumbnails.length < MAX_GRAY_THUMBS;
          const gray = wantGray ? new Uint8Array(SCAN_W * SCAN_H) : null;
          const packed = encodeRgbaToPacked(img.data, SCAN_W, SCAN_H, null, gray);
          packedFrames.push(packed);
          timestamps.push(tNow);
          if (gray) {
            grayThumbnails.push(gray);
            nextGrayTime = tNow + grayInterval;
          }
          if (onProgress) {
            const frac = Math.min(0.99, tNow / duration);
            onProgress(
              frac,
              t(
                "worker.local_scanning",
                { cur: Math.floor(tNow), dur: Math.floor(duration), frames: packedFrames.length },
                `로컬 MP4 스캔 중... (${Math.floor(tNow)}s / ${Math.floor(duration)}s · ${packedFrames.length}프레임)`
              )
            );
          }
        }
        if (typeof videoEl.requestVideoFrameCallback === "function") {
          videoEl.requestVideoFrameCallback(sampleFrame);
        } else {
          requestAnimationFrame(sampleFrame);
        }
      };

      if (typeof videoEl.requestVideoFrameCallback === "function") {
        videoEl.requestVideoFrameCallback(sampleFrame);
      } else {
        requestAnimationFrame(sampleFrame);
      }
    });
  } finally {
    videoEl.pause();
    videoEl.playbackRate = 1.0;
    videoEl.muted = prevMuted;
    videoEl.currentTime = 0;
  }

  return {
    packedFrames,
    grayThumbnails,
    timestamps,
    width: SCAN_W,
    height: SCAN_H,
    durationSec: duration,
  };
}
