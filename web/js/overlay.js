const FOOT_COLORS = {
  L: { stroke: "#f43f5e", bg: "rgba(32, 10, 14, 0.90)", hold: "rgba(244, 63, 94, 0.30)" },
  R: { stroke: "#38bdf8", bg: "rgba(10, 22, 34, 0.90)", hold: "rgba(56, 189, 248, 0.30)" },
};

const PLAYER_OVERLAY_COLORS = {
  red: { stroke: "#f43f5e", bg: "rgba(38, 10, 16, 0.90)", hold: "rgba(244, 63, 94, 0.30)" },
  blue: { stroke: "#38bdf8", bg: "rgba(10, 22, 34, 0.90)", hold: "rgba(56, 189, 248, 0.30)" },
  yellow: { stroke: "#facc15", bg: "rgba(38, 30, 6, 0.90)", hold: "rgba(250, 204, 21, 0.28)" },
};

/**
 * Compute the exact pixel rect of the letterboxed video content inside its <video> element.
 */
export function getVideoContentRect(video, canvas) {
  const cw = canvas.clientWidth;
  const ch = canvas.clientHeight;
  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;
  const videoAspect = vw / vh;
  const boxAspect = cw / Math.max(1, ch);

  if (boxAspect > videoAspect) {
    const h = ch;
    const w = h * videoAspect;
    return { x: (cw - w) * 0.5, y: 0, w, h };
  }
  const w = cw;
  const h = w / videoAspect;
  return { x: 0, y: (ch - h) * 0.5, w, h };
}

/**
 * Integrate piecewise-constant scroll velocity (norm_vy_per_sec) between tStart and tEnd.
 */
export function integrateScrollY(segments, tStart, tEnd) {
  if (!segments || segments.length === 0) {
    return (tEnd - tStart) * 0.72;
  }
  const sign = tEnd >= tStart ? 1 : -1;
  const lo = Math.min(tStart, tEnd);
  const hi = Math.max(tStart, tEnd);
  let total = 0;

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    const s0 = i === 0 ? Math.min(seg.start_sec, lo) : seg.start_sec;
    const s1 = i === segments.length - 1 ? Math.max(seg.end_sec, hi) : seg.end_sec;
    const ov0 = Math.max(lo, s0);
    const ov1 = Math.min(hi, s1);
    if (ov1 > ov0) {
      total += (ov1 - ov0) * seg.norm_vy_per_sec;
    }
  }
  return sign * total;
}

/**
 * Invert scroll integration: given deltaY = y - receptor_y, return approximate hit time offset.
 */
export function invertScrollTime(segments, tNow, deltaNormY) {
  let vy = 0.72;
  if (segments && segments.length > 0) {
    const found = segments.find((s) => tNow >= s.start_sec && tNow <= s.end_sec) || segments[0];
    vy = Math.max(0.15, found.norm_vy_per_sec || 0.72);
  }
  return tNow + deltaNormY / vy;
}

export class OverlayRenderer {
  constructor(canvas, video) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.video = video;
    this.hitTargets = []; // clickable note badges rendered in last frame
    this.calHandles = []; // draggable calibration handles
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

  render(state, tNow) {
    this.resize();
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.clientWidth, this.canvas.clientHeight);
    this.hitTargets = [];
    this.calHandles = [];

    if (!state.layout) return;
    const rect = getVideoContentRect(this.video, this.canvas);

    if (state.calibrationMode && state.calDraftLayout) {
      this._renderCalibration(rect, state.calDraftLayout);
      return;
    }

    const activePlayfields = state.getVisiblePlayfields();

    // In dual_single single-chart view, gently dim the inactive side so only the chosen chart stands out
    if (state.layout.layout_type === "dual_single" && state.activeView !== "both") {
      const inactive = state.layout.playfields.filter((pf) => pf.id !== state.activeView);
      ctx.save();
      ctx.fillStyle = "rgba(8, 8, 10, 0.72)";
      for (const pf of inactive) {
        const x0 = rect.x + Math.max(0, pf.lane_x[0] - pf.lane_width * 0.9) * rect.w;
        const x1 = rect.x + Math.min(1, pf.lane_x[pf.lane_x.length - 1] + pf.lane_width * 0.9) * rect.w;
        ctx.fillRect(x0, rect.y, x1 - x0, rect.h);
      }
      ctx.restore();
    }

    const isCoopLayout =
      state.layout.layout_type === "coop_2" ||
      state.layout.layout_type === "coop_3";
    const coopDimMode =
      isCoopLayout &&
      state.activeView !== "both" &&
      Boolean(state.dimOtherCoop);
    const renderPlayfields = coopDimMode
      ? [
          ...state.layout.playfields.filter((pf) => pf.id !== state.activeView),
          ...state.layout.playfields.filter((pf) => pf.id === state.activeView),
        ]
      : activePlayfields;

    const isCoopMulti =
      renderPlayfields.length >= 2 &&
      (isCoopLayout || renderPlayfields.every((pf) => pf.color_channel));

    for (let i = 0; i < renderPlayfields.length; i++) {
      const pf = renderPlayfields[i];
      const chart = state.charts[pf.id];
      const footing = state.footings[pf.id];
      if (!chart || !footing) continue;
      const isDimmed = coopDimMode && pf.id !== state.activeView;
      const playerColor =
        isCoopMulti || (pf.color_channel && state.layout.layout_type.startsWith("coop_"))
          ? PLAYER_OVERLAY_COLORS[pf.color_channel] || null
          : null;
      this._renderPlayfieldOverlay(rect, pf, chart, footing, state.overrides[pf.id] || {}, tNow, {
        playerColor,
        drawReceptorLine: !isCoopMulti || i === 0,
        opacityScale: isDimmed ? 0.24 : 1.0,
        interactive: !isDimmed,
      });
    }
  }

  _renderPlayfieldOverlay(rect, pf, chart, footing, overrides, tNow, options = {}) {
    const playerColor = options.playerColor || null;
    const drawReceptorLine = options.drawReceptorLine !== false;
    const opacityScale = options.opacityScale ?? 1.0;
    const interactive = options.interactive !== false;
    const ctx = this.ctx;
    const recY = rect.y + pf.receptor_y * rect.h;
    const lanePxW = pf.lane_width * rect.w;
    const badgeR = Math.max(11, Math.min(20, lanePxW * 0.27));

    // Map note_id -> FootAssignment (head assignment)
    const asnByNote = new Map();
    const bracketPairsByTime = [];
    for (const step of footing.steps) {
      for (const [nid, asn] of Object.entries(step.assignments)) {
        if (!asn.is_hold_continuation) {
          asnByNote.set(nid, asn);
        }
      }
      if (step.left_panels.length === 2) {
        bracketPairsByTime.push({ t: step.time_sec, panels: step.left_panels, foot: "L" });
      }
      if (step.right_panels.length === 2) {
        bracketPairsByTime.push({ t: step.time_sec, panels: step.right_panels, foot: "R" });
      }
    }

    // Subtle receptor hairline marker
    if (drawReceptorLine) {
      const xLeft = rect.x + (pf.lane_x[0] - pf.lane_width * 0.5) * rect.w;
      const xRight = rect.x + (pf.lane_x[pf.lane_x.length - 1] + pf.lane_width * 0.5) * rect.w;
      ctx.strokeStyle = "rgba(230, 230, 232, 0.22)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(xLeft, recY);
      ctx.lineTo(xRight, recY);
      ctx.stroke();
    }

    // Draw bracket connector bars first
    for (const br of bracketPairsByTime) {
      const dyNorm = integrateScrollY(chart.scroll_segments, tNow, br.t);
      const yNorm = pf.receptor_y + dyNorm;
      if (yNorm < pf.receptor_y - 0.04 || yNorm > 0.98) continue;
      const yPx = rect.y + yNorm * rect.h;
      const x1 = rect.x + pf.lane_x[br.panels[0]] * rect.w;
      const x2 = rect.x + pf.lane_x[br.panels[1]] * rect.w;
      ctx.save();
      ctx.globalAlpha = opacityScale;
      ctx.strokeStyle = (playerColor || FOOT_COLORS[br.foot]).stroke;
      ctx.lineWidth = 2.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(x1, yPx);
      ctx.lineTo(x2, yPx);
      ctx.stroke();
      ctx.restore();
    }

    // Draw hold body tint & scrolling note L/R badges
    for (const note of chart.notes) {
      const asn = asnByNote.get(note.id);
      const foot = asn ? asn.foot : null;
      const col =
        playerColor ||
        (foot
          ? FOOT_COLORS[foot]
          : { stroke: "#eab308", bg: "rgba(32, 26, 10, 0.88)", hold: "rgba(234,179,8,0.22)" });

      const dyHead = integrateScrollY(chart.scroll_segments, tNow, note.time_sec);
      const yHeadNorm = pf.receptor_y + dyHead;
      const xPx = rect.x + pf.lane_x[note.lane] * rect.w;

      // Hold tail overlay
      if (note.kind === "hold" && note.end_sec != null) {
        const dyTail = integrateScrollY(chart.scroll_segments, tNow, note.end_sec);
        const yTailNorm = pf.receptor_y + dyTail;
        const yTopPx = rect.y + Math.max(pf.receptor_y, yHeadNorm) * rect.h;
        const yBotPx = rect.y + Math.min(0.98, yTailNorm) * rect.h;
        if (yBotPx > yTopPx && yTailNorm >= pf.receptor_y - 0.02 && yHeadNorm <= 0.98) {
          const barW = Math.max(4, badgeR * 0.42);
          ctx.save();
          ctx.globalAlpha = opacityScale;
          ctx.fillStyle = col.hold;
          ctx.fillRect(xPx - barW * 0.5, yTopPx, barW, yBotPx - yTopPx);
          ctx.restore();
        }
      }

      if (yHeadNorm < pf.receptor_y - 0.05 || yHeadNorm > 0.98) continue;
      const yPx = rect.y + yHeadNorm * rect.h;
      const alpha = yHeadNorm < pf.receptor_y ? Math.max(0.15, 1 - (pf.receptor_y - yHeadNorm) / 0.05) : 1.0;

      ctx.save();
      ctx.globalAlpha = alpha * opacityScale;

      // Badge disc
      ctx.beginPath();
      ctx.arc(xPx, yPx, badgeR, 0, Math.PI * 2);
      ctx.fillStyle = col.bg;
      ctx.fill();

      // Low-confidence notes get a dashed yellow halo
      if (note.confidence < 0.55) {
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "#eab308";
      } else {
        ctx.strokeStyle = col.stroke;
      }
      ctx.lineWidth = 2.2;
      ctx.stroke();
      ctx.setLineDash([]);

      // Label: L / R (plus T/H suffix for Toe/Heel brackets)
      let label = foot || "?";
      if (asn && asn.part === "toe") label = `${foot}T`;
      else if (asn && asn.part === "heel") label = `${foot}H`;

      ctx.fillStyle = "#ffffff";
      ctx.font = `700 ${label.length > 1 ? Math.round(badgeR * 0.92) : Math.round(badgeR * 1.15)}px "JetBrains Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, xPx, yPx + 0.5);

      // Manual override pin dot (top-right corner)
      if (overrides[note.id]) {
        ctx.beginPath();
        ctx.arc(xPx + badgeR * 0.72, yPx - badgeR * 0.72, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.fill();
      }
      ctx.restore();

      if (interactive) {
        this.hitTargets.push({
          pfId: pf.id,
          note,
          foot,
          x: xPx,
          y: yPx,
          r: badgeR + 4,
        });
      }
    }
  }

  _renderCalibration(rect, layout) {
    const ctx = this.ctx;
    ctx.save();
    const isCoop = layout.layout_type === "coop_2" || layout.layout_type === "coop_3";
    const calCount = isCoop ? 1 : layout.playfields.length;
    for (let pfIdx = 0; pfIdx < calCount; pfIdx++) {
      const pf = layout.playfields[pfIdx];
      const recY = rect.y + pf.receptor_y * rect.h;
      const scanBotY = rect.y + pf.scan_y_bottom * rect.h;
      const xFirst = rect.x + pf.lane_x[0] * rect.w;
      const xLast = rect.x + pf.lane_x[pf.lane_x.length - 1] * rect.w;
      const halfW = pf.lane_width * 0.5 * rect.w;

      // Playfield box
      ctx.strokeStyle = "rgba(234, 179, 8, 0.85)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(xFirst - halfW, recY, xLast - xFirst + halfW * 2, scanBotY - recY);

      // Individual lane vertical guides
      ctx.strokeStyle = "rgba(234, 179, 8, 0.35)";
      ctx.setLineDash([4, 4]);
      for (const lx of pf.lane_x) {
        const px = rect.x + lx * rect.w;
        ctx.beginPath();
        ctx.moveTo(px, recY);
        ctx.lineTo(px, scanBotY);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // Receptor line
      ctx.strokeStyle = "#eab308";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(xFirst - halfW, recY);
      ctx.lineTo(xLast + halfW, recY);
      ctx.stroke();

      // Label
      ctx.fillStyle = "#eab308";
      ctx.font = '700 12px "JetBrains Mono", monospace';
      const boxLabel = isCoop ? `CO-OP (${layout.playfields.length}P)` : `${pf.label} (${pf.mode})`;
      ctx.fillText(boxLabel, xFirst - halfW + 4, recY - 8);

      // Draggable handles: top (receptor_y), left edge, right edge
      const midX = (xFirst + xLast) * 0.5;
      const handles = [
        { pfIdx, kind: "receptor_y", x: midX, y: recY },
        { pfIdx, kind: "left", x: xFirst - halfW, y: (recY + scanBotY) * 0.45 },
        { pfIdx, kind: "right", x: xLast + halfW, y: (recY + scanBotY) * 0.45 },
      ];
      for (const h of handles) {
        ctx.fillStyle = "#0f0f10";
        ctx.strokeStyle = "#eab308";
        ctx.lineWidth = 2;
        ctx.fillRect(h.x - 6, h.y - 6, 12, 12);
        ctx.strokeRect(h.x - 6, h.y - 6, 12, 12);
        this.calHandles.push(h);
      }
    }
    ctx.restore();
  }

  pickNoteAt(px, py) {
    for (let i = this.hitTargets.length - 1; i >= 0; i--) {
      const t = this.hitTargets[i];
      if (Math.hypot(px - t.x, py - t.y) <= t.r) return t;
    }
    return null;
  }

  pickCalHandleAt(px, py) {
    for (const h of this.calHandles) {
      if (Math.abs(px - h.x) <= 12 && Math.abs(py - h.y) <= 12) return h;
    }
    return null;
  }
}
