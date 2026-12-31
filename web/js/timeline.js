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

  render({ duration, currentTime, chart, footing, loopA, loopB }) {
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
        const bh = Math.max(2, (counts[i] / maxC) * (ch - 18));
        ctx.fillRect(i * bw, ch - bh - 4, Math.max(1, bw - 1), bh);
      }

      // Low-confidence note markers (bottom yellow ticks)
      ctx.fillStyle = "#eab308";
      for (const n of chart.notes) {
        if (n.confidence < 0.55) {
          const x = (n.time_sec / duration) * cw;
          ctx.fillRect(x - 1, ch - 4, 2, 4);
        }
      }
    }

    // Pattern markers along top strip (Twist / 180 / Spin / Bracket / Double-step)
    if (footing && footing.steps) {
      for (const st of footing.steps) {
        const x = (st.time_sec / duration) * cw;
        if (st.tags.includes("SPIN_360")) {
          ctx.fillStyle = "#2dd4bf";
          ctx.fillRect(x - 1.5, 0, 3, 10);
        } else if (st.tags.includes("BACK_180")) {
          ctx.fillStyle = "#eab308";
          ctx.fillRect(x - 1, 0, 2, 8);
        } else if (st.tags.includes("BRACKET")) {
          ctx.fillStyle = "#fb923c";
          ctx.fillRect(x - 1, 0, 2, 7);
        } else if (st.tags.includes("DOUBLE_STEP")) {
          ctx.fillStyle = "#ef4444";
          ctx.fillRect(x - 1, 0, 2, 6);
        } else if (st.tags.includes("TWIST")) {
          ctx.fillStyle = "#71717a";
          ctx.fillRect(x - 0.5, 0, 1.5, 5);
        }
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
}
