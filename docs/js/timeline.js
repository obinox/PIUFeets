export class TimelineRenderer {
  constructor(canvas, onSeek) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onSeek = onSeek;
    this.duration = 0;
    this._dragging = false;

    this.canvas.addEventListener("pointerdown", (e) => {
      if (this.duration <= 0) return;
      this._dragging = true;
      this.canvas.setPointerCapture(e.pointerId);
      this._seekFromEvent(e);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (this._dragging) this._seekFromEvent(e);
    });
    this.canvas.addEventListener("pointerup", () => {
      this._dragging = false;
    });
  }

  _seekFromEvent(e) {
    const rect = this.canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    this.onSeek(frac * this.duration);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  render({ duration, currentTime, chart, footing, entries, loopA, loopB }) {
    this.duration = duration || 0;
    this.resize();
    const ctx = this.ctx;
    const cw = this.canvas.clientWidth;
    const ch = this.canvas.clientHeight;
    ctx.clearRect(0, 0, cw, ch);

    if (!duration || duration <= 0) return;

    // A-B loop region shading
    if (loopA != null && loopB != null && loopB > loopA) {
      const x0 = (loopA / duration) * cw;
      const x1 = (loopB / duration) * cw;
      ctx.fillStyle = "rgba(45, 212, 191, 0.12)";
      ctx.fillRect(x0, 0, x1 - x0, ch);
      ctx.strokeStyle = "rgba(45, 212, 191, 0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, 0);
      ctx.lineTo(x0, ch);
      ctx.moveTo(x1, 0);
      ctx.lineTo(x1, ch);
      ctx.stroke();
    } else if (loopA != null) {
      const x0 = (loopA / duration) * cw;
      ctx.strokeStyle = "rgba(45, 212, 191, 0.65)";
      ctx.beginPath();
      ctx.moveTo(x0, 0);
      ctx.lineTo(x0, ch);
      ctx.stroke();
    }

    const tracks =
      entries && entries.length > 0 ? entries : [{ label: "", chart, footing }];
    const nTracks = tracks.length;
    const trackH = ch / nTracks;

    for (let tIdx = 0; tIdx < nTracks; tIdx++) {
      const tr = tracks[tIdx];
      const y0 = Math.floor(tIdx * trackH);
      const h = Math.floor((tIdx + 1) * trackH) - y0;
      this._renderTrack(ctx, {
        cw,
        y0,
        h,
        duration,
        chart: tr.chart,
        footing: tr.footing,
        label: nTracks > 1 ? tr.label || "" : "",
        compact: nTracks > 1,
      });
      if (tIdx > 0) {
        ctx.strokeStyle = "#2b2b30";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, y0 + 0.5);
        ctx.lineTo(cw, y0 + 0.5);
        ctx.stroke();
      }
    }

    // Playhead needle
    const px = Math.max(0, Math.min(cw, (currentTime / duration) * cw));
    ctx.strokeStyle = "#e6e6e8";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, ch);
    ctx.stroke();
  }

  _renderTrack(ctx, { cw, y0, h, duration, chart, footing, label, compact }) {
    const markerMax = compact ? 6 : 10;
    const lowH = compact ? 3 : 4;
    const barAvail = Math.max(4, h - markerMax - lowH - 2);

    // Note density histogram bars
    if (chart && chart.notes && chart.notes.length > 0) {
      const bins = Math.max(40, Math.min(260, Math.floor(cw / 4)));
      const counts = new Float32Array(bins);
      for (const n of chart.notes) {
        const b = Math.min(bins - 1, Math.max(0, Math.floor((n.time_sec / duration) * bins)));
        counts[b] += 1;
      }
      const maxC = Math.max(1, ...counts);
      const bw = cw / bins;
      ctx.fillStyle = "#2b2b33";
      for (let i = 0; i < bins; i++) {
        if (counts[i] <= 0) continue;
        const bh = Math.max(2, (counts[i] / maxC) * barAvail);
        ctx.fillRect(i * bw, y0 + h - bh - lowH, Math.max(1, bw - 1), bh);
      }

      // Low-confidence note markers (bottom yellow ticks)
      ctx.fillStyle = "#eab308";
      for (const n of chart.notes) {
        if (n.confidence < 0.55) {
          const x = (n.time_sec / duration) * cw;
          ctx.fillRect(x - 1, y0 + h - lowH, 2, lowH);
        }
      }
    }

    // Pattern markers along top strip of this track
    if (footing && footing.steps) {
      for (const st of footing.steps) {
        const x = (st.time_sec / duration) * cw;
        if (st.tags.includes("UNRESOLVED")) {
          ctx.fillStyle = "#ef4444";
          ctx.fillRect(x - 1.25, y0, 2.5, compact ? 6 : 10);
        } else if (st.tags.includes("SPIN_360")) {
          ctx.fillStyle = "#2dd4bf";
          ctx.fillRect(x - 1.5, y0, 3, compact ? 6 : 10);
        } else if (st.tags.includes("BACK_180")) {
          ctx.fillStyle = "#c054ff";
          ctx.fillRect(x - 1, y0, 2, compact ? 5 : 8);
        } else if (st.tags.includes("BRACKET")) {
          ctx.fillStyle = "#f5ff38";
          ctx.fillRect(x - 1, y0, 2, compact ? 5 : 7);
        } else if (st.tags.includes("DOUBLE_STEP")) {
          ctx.fillStyle = "#22c55e";
          ctx.fillRect(x - 1, y0, 2, compact ? 4 : 6);
        } else if (st.tags.includes("TWIST")) {
          ctx.fillStyle = "#71717a";
          ctx.fillRect(x - 0.5, y0, 1.5, compact ? 3 : 5);
        }
      }
    }

    if (label) {
      ctx.save();
      ctx.font = '600 9.5px "JetBrains Mono", monospace';
      const tw = ctx.measureText(label).width;
      ctx.fillStyle = "rgba(15, 15, 18, 0.78)";
      ctx.fillRect(4, y0 + 3, tw + 8, 13);
      ctx.fillStyle = "#a1a1aa";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, 8, y0 + 9.5);
      ctx.restore();
    }
  }
}
