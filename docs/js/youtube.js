import { t } from "./i18n.js";

const YT_ID_RE = /^[A-Za-z0-9_-]{11}$/;
const DIFF_RE = /(?<![A-Za-z0-9])([SDsd])(?:[Pp])?(\d{1,2})(?![A-Za-z0-9])/g;
const COOP_RE = /(?<![A-Za-z0-9])CO[\s-]?OP\s*[xX×]?\s*([23])(?![A-Za-z0-9])/gi;

export function extractYouTubeId(input) {
  const text = (input || "").trim();
  if (YT_ID_RE.test(text)) return text;

  try {
    const parsed = new URL(text);
    const host = parsed.hostname.toLowerCase().replace(/^www\./, "").replace(/^m\./, "");
    if (host === "youtu.be") {
      const id = parsed.pathname.replace(/^\/+/, "").split("/")[0];
      if (YT_ID_RE.test(id)) return id;
    } else if (
      host === "youtube.com" ||
      host === "music.youtube.com" ||
      host === "youtube-nocookie.com"
    ) {
      if (parsed.pathname === "/watch") {
        const v = parsed.searchParams.get("v");
        if (v && YT_ID_RE.test(v)) return v;
      }
      const parts = parsed.pathname.split("/").filter(Boolean);
      if (parts.length >= 2 && ["shorts", "embed", "live", "v"].includes(parts[0])) {
        if (YT_ID_RE.test(parts[1])) return parts[1];
      }
    }
  } catch {
    // invalid URL
  }
  throw new Error(t("errors.yt_invalid_url", null, "유효한 유튜브 영상 URL이 아닙니다."));
}

export function parseDifficultyHints(title) {
  const hints = [];
  if (!title) return hints;
  let m;
  COOP_RE.lastIndex = 0;
  while ((m = COOP_RE.exec(title)) !== null) {
    const tag = `COOP${m[1]}`;
    if (!hints.includes(tag)) hints.push(tag);
  }
  DIFF_RE.lastIndex = 0;
  while ((m = DIFF_RE.exec(title)) !== null) {
    const prefix = m[1].toUpperCase();
    const lv = Number(m[2]);
    if (lv >= 1 && lv <= 30) {
      const tag = `${prefix}${lv}`;
      if (!hints.includes(tag)) hints.push(tag);
    }
  }
  return hints;
}

let ytApiPromise = null;

export function loadYouTubeApi() {
  if (window.YT && window.YT.Player) return Promise.resolve(window.YT);
  if (ytApiPromise) return ytApiPromise;
  ytApiPromise = new Promise((resolve, reject) => {
    const prev = window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady = () => {
      if (prev) prev();
      resolve(window.YT);
    };
    const script = document.createElement("script");
    script.src = "https://www.youtube.com/iframe_api";
    script.onerror = () => reject(new Error(t("errors.yt_iframe_load", null, "YouTube IFrame API를 불러오지 못했습니다.")));
    document.head.appendChild(script);
  });
  return ytApiPromise;
}

/**
 * Clean YouTube IFrame wrapper with a phase-locked 60fps smooth clock
 * (eliminates YouTube's coarse ~4-10Hz getCurrentTime() stepping).
 */
export class YouTubeController {
  constructor(mountId, { onStateChange = null } = {}) {
    this.mountId = mountId;
    this.onStateChange = onStateChange;
    this.player = null;
    this.videoId = null;
    this.isPlaying = false;
    this.rate = 1.0;

    // Phase-locked clock anchors
    this._anchorYt = 0;
    this._anchorPerf = performance.now();
    this._lastRawYt = -1;
  }

  async load(videoId) {
    const YT = await loadYouTubeApi();
    this.videoId = videoId;
    this._anchorYt = 0;
    this._anchorPerf = performance.now();
    this._lastRawYt = -1;

    if (this.player) {
      return new Promise((resolve) => {
        this._readyCueResolve = resolve;
        this.player.cueVideoById(videoId, 0);
        setTimeout(() => {
          if (this._readyCueResolve) {
            const fn = this._readyCueResolve;
            this._readyCueResolve = null;
            fn();
          }
        }, 1200);
      });
    }

    return new Promise((resolve, reject) => {
      this.player = new YT.Player(this.mountId, {
        width: "100%",
        height: "100%",
        videoId,
        playerVars: {
          controls: 0,
          disablekb: 1,
          modestbranding: 1,
          rel: 0,
          iv_load_policy: 3,
          cc_load_policy: 0,
          fs: 0,
          playsinline: 1,
          vq: "hd720",
          origin: window.location.origin,
        },
        events: {
          onReady: () => {
            this.forceCleanHighQuality();
            resolve();
          },
          onError: (ev) => reject(new Error(t("errors.yt_play_error", { code: ev.data }, `유튜브 재생 오류 (코드 ${ev.data})`))),
          onStateChange: (ev) => {
            const state = ev.data;
            this.isPlaying = state === YT.PlayerState.PLAYING;
            if (this.isPlaying) this.forceCleanHighQuality();
            this._syncClockAnchor();
            if (state === YT.PlayerState.CUED && this._readyCueResolve) {
              const fn = this._readyCueResolve;
              this._readyCueResolve = null;
              fn();
            }
            if (this.onStateChange) this.onStateChange(state);
          },
        },
      });
    });
  }

  _syncClockAnchor() {
    if (!this.player || typeof this.player.getCurrentTime !== "function") return;
    const raw = Number(this.player.getCurrentTime() || 0);
    this._anchorYt = raw;
    this._anchorPerf = performance.now();
    this._lastRawYt = raw;
  }

  getSmoothTime() {
    if (!this.player || typeof this.player.getCurrentTime !== "function") return 0;
    const raw = Number(this.player.getCurrentTime() || 0);
    const now = performance.now();
    if (!this.isPlaying) {
      this._anchorYt = raw;
      this._anchorPerf = now;
      this._lastRawYt = raw;
      return raw;
    }
    const predicted = this._anchorYt + ((now - this._anchorPerf) / 1000) * this.rate;
    if (raw !== this._lastRawYt) {
      this._lastRawYt = raw;
      // Smoothly phase-lock if drift is moderate; snap on seek
      if (Math.abs(raw - predicted) > 0.14) {
        this._anchorYt = raw;
        this._anchorPerf = now;
        return raw;
      }
      this._anchorYt = predicted * 0.35 + raw * 0.65;
      this._anchorPerf = now;
      return this._anchorYt;
    }
    return predicted;
  }

  getDuration() {
    if (!this.player || typeof this.player.getDuration !== "function") return 0;
    return Number(this.player.getDuration() || 0);
  }

  getTitle() {
    if (!this.player || typeof this.player.getVideoData !== "function") return this.videoId || "";
    const data = this.player.getVideoData();
    return (data && data.title) || this.videoId || "";
  }

  play() {
    if (!this.player) return;
    this.player.playVideo();
  }

  pause() {
    if (!this.player) return;
    this.player.pauseVideo();
    this._syncClockAnchor();
  }

  seekTo(sec) {
    if (!this.player) return;
    const s = Math.max(0, sec);
    this.player.seekTo(s, true);
    this._anchorYt = s;
    this._anchorPerf = performance.now();
    this._lastRawYt = s;
  }

  setPlaybackRate(rate) {
    this.rate = rate;
    if (this.player && typeof this.player.setPlaybackRate === "function") {
      this.player.setPlaybackRate(rate);
    }
    this._syncClockAnchor();
  }

  mute() {
    if (this.player && typeof this.player.mute === "function") this.player.mute();
  }

  unMute() {
    if (this.player && typeof this.player.unMute === "function") this.player.unMute();
  }

  /** Disable captions/subtitles and hint 720p/1080p60 playback quality. */
  forceCleanHighQuality() {
    if (!this.player) return;
    try {
      if (typeof this.player.unloadModule === "function") {
        this.player.unloadModule("captions");
        this.player.unloadModule("cc");
      }
      if (typeof this.player.setPlaybackQualityRange === "function") {
        this.player.setPlaybackQualityRange("hd720", "hd1080");
      }
      if (typeof this.player.setPlaybackQuality === "function") {
        this.player.setPlaybackQuality("hd1080");
      }
    } catch {
      // YouTube IFrame ignores quality hints on some browsers; safe no-op
    }
  }
}
