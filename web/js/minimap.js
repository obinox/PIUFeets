// Physical panel layout in grid units (+x right, +y up toward screen).
// Screen canvas draws +y downward, so panel y is inverted when mapping to pixels.
const PANEL_GRID = {
  0: { x: 0, y: 0, sym: "↙", tint: "rgba(56, 189, 248, 0.28)", border: "#38bdf8" },
  1: { x: 0, y: 2, sym: "↖", tint: "rgba(248, 113, 113, 0.28)", border: "#f87171" },
  2: { x: 1, y: 1, sym: "●", tint: "rgba(250, 204, 21, 0.28)", border: "#facc15" },
  3: { x: 2, y: 2, sym: "↗", tint: "rgba(248, 113, 113, 0.28)", border: "#f87171" },
  4: { x: 2, y: 0, sym: "↘", tint: "rgba(56, 189, 248, 0.28)", border: "#38bdf8" },
  5: { x: 3, y: 0, sym: "↙", tint: "rgba(56, 189, 248, 0.28)", border: "#38bdf8" },
  6: { x: 3, y: 2, sym: "↖", tint: "rgba(248, 113, 113, 0.28)", border: "#f87171" },
  7: { x: 4, y: 1, sym: "●", tint: "rgba(250, 204, 21, 0.28)", border: "#facc15" },
  8: { x: 5, y: 2, sym: "↗", tint: "rgba(248, 113, 113, 0.28)", border: "#f87171" },
  9: { x: 5, y: 0, sym: "↘", tint: "rgba(56, 189, 248, 0.28)", border: "#38bdf8" },
};

const FOOT_STYLE = {
  L: { fill: "rgba(244, 63, 94, 0.24)", stroke: "#f43f5e", text: "#ffe4e6" },
  R: { fill: "rgba(56, 189, 248, 0.24)", stroke: "#38bdf8", text: "#e0f2fe" },
};

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(u) {
  const t = clamp01(u);
  return t * t * (3 - 2 * t);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

export function findActiveStepIndex(steps, tNow) {
  if (!steps || steps.length === 0) return -1;
  let lo = 0;
  let hi = steps.length - 1;
  let ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (steps[mid].time_sec <= tNow + 0.015) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans;
}

function getFootPosePx(step, side, panelCenter, gridToPx) {
  const panels = side === "L" ? step.left_panels : step.right_panels;
  const part = side === "L" ? (step.left_part || "full") : (step.right_part || "full");
  const freePos = side === "L" ? step.left_pos : step.right_pos;
  const toeLane = side === "L" ? step.left_toe_lane : step.right_toe_lane;
  const heelLane = side === "L" ? step.left_heel_lane : step.right_heel_lane;
  if (!panels || panels.length === 0) return null;

  if (panels.length === 2 && toeLane != null && heelLane != null) {
    const pT = panelCenter(toeLane);
    const pH = panelCenter(heelLane);
    return {
      isBracket: true,
      part: "bracket",
      panels,
      cx: (pT.x + pH.x) * 0.5,
      cy: (pT.y + pH.y) * 0.5,
      tx: pT.x,
      ty: pT.y,
      hx: pH.x,
      hy: pH.y,
    };
  }
  const c = panelCenter(panels[0]);
  let cx = c.x;
  let cy = c.y;
  if (freePos && freePos.length === 2 && gridToPx) {
    const pt = gridToPx(freePos[0], freePos[1]);
    cx = pt.x;
    cy = pt.y;
  }
  return {
    isBracket: false,
    part,
    panels,
    cx,
    cy,
    tx: c.x,
    ty: c.y,
    hx: c.x,
    hy: c.y,
  };
}

function samePanels(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

/**
 * Compute continuous interpolated foot/torso pose at exact playback time tNow.
 * Feet stay planted on prevStep, then lift & glide smoothly onto nextStep right before nextStep.time_sec.
 */
function sampleContinuousPose(steps, tNow, panelCenter, gridToPx) {
  if (!steps || steps.length === 0) return null;

  const idx = findActiveStepIndex(steps, tNow);
  if (idx < 0) {
    // Before first step: gently move into step[0] during the 0.25s lead-in
    const s0 = steps[0];
    return {
      stepIdx: -1,
      displayStep: s0,
      nextStep: s0,
      yawDeg: s0.cumulative_yaw_deg ?? s0.facing_deg,
      facingDeg: s0.facing_deg,
      L: { pose: getFootPosePx(s0, "L", panelCenter, gridToPx), fromPose: null, moveU: 0, landingPulse: 0, trail: [] },
      R: { pose: getFootPosePx(s0, "R", panelCenter, gridToPx), fromPose: null, moveU: 0, landingPulse: 0, trail: [] },
      pressedNow: new Set(),
      tags: [],
    };
  }

  const prev = steps[idx];
  const next = idx + 1 < steps.length ? steps[idx + 1] : null;
  const dtSincePrev = tNow - prev.time_sec;
  const landingPulse = dtSincePrev >= 0 && dtSincePrev < 0.11 ? 1 - dtSincePrev / 0.11 : 0;

  let moveU = 0;
  let eased = 0;
  if (next) {
    const gap = Math.max(0.03, next.time_sec - prev.time_sec);
    // Glide window: up to 0.20s before next hit, or 75% of the inter-step interval on fast streams
    const travelDur = Math.min(0.20, Math.max(0.045, gap * 0.75));
    const travelStart = next.time_sec - travelDur;
    if (tNow > travelStart) {
      moveU = clamp01((tNow - travelStart) / travelDur);
      eased = smoothstep(moveU);
    }
  }

  const prevYaw = prev.cumulative_yaw_deg ?? prev.facing_deg;
  const nextYaw = next ? next.cumulative_yaw_deg ?? next.facing_deg : prevYaw;
  const interpYaw = lerp(prevYaw, nextYaw, eased);

  const collectTrail = (side, curPose) => {
    const pts = [];
    let lastX = curPose ? curPose.cx : null;
    let lastY = curPose ? curPose.cy : null;
    for (let k = idx; k >= 0 && pts.length < 4; k--) {
      const pk = getFootPosePx(steps[k], side, panelCenter, gridToPx);
      if (!pk) continue;
      if (lastX !== null && Math.hypot(pk.cx - lastX, pk.cy - lastY) < 2.0) continue;
      pts.unshift({ x: pk.cx, y: pk.cy });
      lastX = pk.cx;
      lastY = pk.cy;
    }
    if (curPose) pts.push({ x: curPose.cx, y: curPose.cy });
    return pts;
  };

  const buildFoot = (side) => {
    const p0 = getFootPosePx(prev, side, panelCenter, gridToPx);
    const p1 = next ? getFootPosePx(next, side, panelCenter, gridToPx) : p0;
    if (!p0) return { pose: p1, fromPose: null, moveU: 0, landingPulse: 0, trail: [] };
    const nextPressesSide =
      next &&
      Object.values(next.assignments || {}).some(
        (a) => a.foot === side && !a.is_hold_continuation
      );
    if (!p1 || eased <= 0.001) {
      return { pose: p0, fromPose: null, toPose: p1, moveU: 0, landingPulse, trail: collectTrail(side, p0) };
    }
    if (samePanels(p0.panels, p1.panels) && Math.hypot(p0.cx - p1.cx, p0.cy - p1.cy) < 1.5) {
      // Same-panel jack tap: subtle lift bounce before next hit
      return { pose: p0, fromPose: null, toPose: p1, moveU: nextPressesSide ? moveU : 0, landingPulse, trail: collectTrail(side, p0) };
    }
    // Interpolate smoothly from p0 -> p1
    const interpPose = {
      isBracket: eased < 0.5 ? p0.isBracket : p1.isBracket,
      morphBracket: p0.isBracket || p1.isBracket,
      part: eased < 0.5 ? p0.part : p1.part,
      panels: eased < 0.5 ? p0.panels : p1.panels,
      cx: lerp(p0.cx, p1.cx, eased),
      cy: lerp(p0.cy, p1.cy, eased),
      tx: lerp(p0.tx, p1.tx, eased),
      ty: lerp(p0.ty, p1.ty, eased),
      hx: lerp(p0.hx, p1.hx, eased),
      hy: lerp(p0.hy, p1.hy, eased),
    };
    return {
      pose: interpPose,
      fromPose: p0,
      toPose: p1,
      moveU,
      landingPulse: 0,
      trail: collectTrail(side, interpPose),
    };
  };

  const pressedNow = new Set();
  for (const asn of Object.values(prev.assignments)) {
    if (asn.is_hold_continuation || dtSincePrev < 0.14) {
      pressedNow.add(asn.lane);
    }
  }

  return {
    stepIdx: idx,
    displayStep: prev,
    nextStep: next,
    yawDeg: interpYaw,
    facingDeg: prev.facing_deg,
    L: buildFoot("L"),
    R: buildFoot("R"),
    pressedNow,
    tags: prev.tags || [],
  };
}

export class MinimapRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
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

  /**
   * Render 1 playfield (Single or Double) or 2 playfields side-by-side (Dual Single "양쪽" mode).
   * entries: [{ label, mode, footing }]
   */
  renderPlayfields(entries, tNow, options = {}) {
    this.resize();
    const ctx = this.ctx;
    const cw = this.canvas.clientWidth;
    const ch = this.canvas.clientHeight;
    ctx.clearRect(0, 0, cw, ch);
    const showTrail = Boolean(options.showTrail);

    if (!entries || entries.length === 0) {
      this._renderSingleSlot(ctx, { x: 0, y: 0, w: cw, h: ch }, null, "single", null, tNow, false, showTrail);
      return;
    }

    if (entries.length === 1) {
      const e = entries[0];
      this._renderSingleSlot(ctx, { x: 0, y: 0, w: cw, h: ch }, e.label, e.mode, e.footing, tNow, false, showTrail);
      return;
    }

    // Dual-Single side-by-side split (P1 left | P2 right)
    const halfW = Math.floor(cw * 0.5);
    this._renderSingleSlot(ctx, { x: 0, y: 0, w: halfW, h: ch }, entries[0].label, entries[0].mode, entries[0].footing, tNow, true, showTrail);
    ctx.strokeStyle = "#2b2b30";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(halfW + 0.5, 6);
    ctx.lineTo(halfW + 0.5, ch - 6);
    ctx.stroke();
    this._renderSingleSlot(ctx, { x: halfW, y: 0, w: cw - halfW, h: ch }, entries[1].label, entries[1].mode, entries[1].footing, tNow, true, showTrail);
  }

  _renderSingleSlot(ctx, box, label, mode, footing, tNow, compact, showTrail) {
    const isDouble = mode === "double";
    const cols = isDouble ? 6 : 3;
    const rows = 3;

    const topPad = compact ? 30 : 28;
    const pad = compact ? 8 : 12;
    const availW = box.w - pad * 2;
    const availH = box.h - topPad - pad;
    const cell = Math.floor(Math.min(availW / cols, availH / rows));
    const gridW = cell * cols;
    const gridH = cell * rows;
    const ox = Math.floor(box.x + (box.w - gridW) * 0.5);
    const oy = Math.floor(box.y + topPad + (availH - gridH) * 0.5);

    const gridToPx = (gx, gy) => ({
      x: ox + (gx + 0.5) * cell,
      y: oy + (2 - gy + 0.5) * cell,
    });
    const panelCenter = (p) => {
      const g = PANEL_GRID[p];
      return gridToPx(g.x, g.y);
    };

    const sample =
      footing && footing.steps ? sampleContinuousPose(footing.steps, tNow, panelCenter, gridToPx) : null;

    // Stage frame
    ctx.strokeStyle = "#2b2b30";
    ctx.lineWidth = 1;
    ctx.strokeRect(ox - 2, oy - 2, gridW + 4, gridH + 4);
    if (isDouble) {
      ctx.beginPath();
      ctx.moveTo(ox + cell * 3, oy - 2);
      ctx.lineTo(ox + cell * 3, oy + gridH + 2);
      ctx.stroke();
    }

    // Draw panels
    const panelCount = isDouble ? 10 : 5;
    for (let p = 0; p < panelCount; p++) {
      const g = PANEL_GRID[p];
      const px = ox + g.x * cell;
      const py = oy + (2 - g.y) * cell;
      const isLit = sample ? sample.pressedNow.has(p) : false;

      ctx.fillStyle = isLit ? g.tint : "#161619";
      ctx.fillRect(px + 2, py + 2, cell - 4, cell - 4);
      ctx.strokeStyle = isLit ? g.border : "#2e2e35";
      ctx.lineWidth = isLit ? 1.6 : 1;
      ctx.strokeRect(px + 2, py + 2, cell - 4, cell - 4);

      ctx.fillStyle = isLit ? "#e6e6e8" : "#4a4a54";
      ctx.font = `600 ${Math.max(9, Math.round(cell * 0.27))}px "JetBrains Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(g.sym, px + cell * 0.5, py + cell * 0.5);
    }

    if (!sample) {
      this._drawTorsoCompass(ctx, box, label, 0, 0, [], compact);
      return;
    }

    // Next-step ghost markers (only for the foot that is about to change panel)
    if (sample.nextStep) {
      if (!samePanels(sample.displayStep.left_panels, sample.nextStep.left_panels)) {
        this._drawGhostFoot(ctx, sample.nextStep.left_panels, panelCenter, cell, FOOT_STYLE.L.stroke, "L");
      }
      if (!samePanels(sample.displayStep.right_panels, sample.nextStep.right_panels)) {
        this._drawGhostFoot(ctx, sample.nextStep.right_panels, panelCenter, cell, FOOT_STYLE.R.stroke, "R");
      }
    }

    // Draw trajectory trails when '궤적' toggle is enabled + active glide trails
    if (showTrail) {
      this._drawMinMovementTrail(ctx, sample.L, FOOT_STYLE.L.stroke);
      this._drawMinMovementTrail(ctx, sample.R, FOOT_STYLE.R.stroke);
    }
    this._drawTravelTrail(ctx, sample.L, FOOT_STYLE.L.stroke);
    this._drawTravelTrail(ctx, sample.R, FOOT_STYLE.R.stroke);

    // Draw compass + smoothly rotated & gliding feet
    this._drawTorsoCompass(ctx, box, label, sample.yawDeg, sample.facingDeg, sample.tags, compact);
    this._drawContinuousFoot(ctx, "L", sample.L, sample.yawDeg, cell);
    this._drawContinuousFoot(ctx, "R", sample.R, sample.yawDeg, cell);
  }

  _drawMinMovementTrail(ctx, footSample, color) {
    if (!footSample) return;
    const pts = footSample.trail || [];
    ctx.save();
    if (pts.length >= 2) {
      for (let i = 1; i < pts.length; i++) {
        const a = pts[i - 1];
        const b = pts[i];
        const frac = i / (pts.length - 1);
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.14 + 0.34 * frac;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        ctx.fillStyle = color;
        ctx.globalAlpha = 0.18 + 0.32 * frac;
        ctx.beginPath();
        ctx.arc(a.x, a.y, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    // Faint dashed lookahead to next minimum-movement anchor
    if (footSample.pose && footSample.toPose) {
      const dx = footSample.toPose.cx - footSample.pose.cx;
      const dy = footSample.toPose.cy - footSample.pose.cy;
      if (Math.hypot(dx, dy) > 3) {
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.24;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(footSample.pose.cx, footSample.pose.cy);
        ctx.lineTo(footSample.toPose.cx, footSample.toPose.cy);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  _drawTravelTrail(ctx, footSample, color) {
    if (!footSample || !footSample.fromPose || !footSample.toPose || footSample.moveU <= 0.01) {
      return;
    }
    const { fromPose, pose } = footSample;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(fromPose.cx, fromPose.cy);
    ctx.lineTo(pose.cx, pose.cy);
    ctx.stroke();
    ctx.restore();
  }

  _drawTorsoCompass(ctx, box, label, yawDeg, facingDeg, tags, compact) {
    const cx = box.x + box.w * 0.5;
    const cy = box.y + 15;
    ctx.save();

    const rad = (yawDeg * Math.PI) / 180;
    const r = compact ? 7.5 : 9;
    const circleX = compact ? box.x + 18 : cx - 54;

    ctx.strokeStyle = "#3e3e46";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(circleX, cy, r, 0, Math.PI * 2);
    ctx.stroke();

    const nx = circleX + Math.sin(rad) * r;
    const ny = cy - Math.cos(rad) * r;
    ctx.strokeStyle = tags.includes("SPIN_360")
      ? "#2dd4bf"
      : Math.abs(facingDeg) >= 135
        ? "#eab308"
        : "#e6e6e8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(circleX, cy);
    ctx.lineTo(nx, ny);
    ctx.stroke();

    ctx.fillStyle = "#a1a1aa";
    ctx.font = `600 ${compact ? 10 : 11}px "JetBrains Mono", monospace`;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const text = compact
      ? `${label || ""} ${facingDeg >= 0 ? "+" : ""}${facingDeg}°`
      : `${label ? label + " · " : ""}${facingDeg >= 0 ? "+" : ""}${facingDeg}° (누적 ${Math.round(yawDeg)}°)`;
    ctx.fillText(text, circleX + r + 7, cy + 0.5);
    ctx.restore();
  }

  _drawGhostFoot(ctx, panels, panelCenter, cell, color, label) {
    if (!panels || panels.length === 0) return;
    const pts = panels.map(panelCenter);
    const gx = pts.reduce((a, p) => a + p.x, 0) / pts.length;
    const gy = pts.reduce((a, p) => a + p.y, 0) / pts.length;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.34;
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(gx, gy, Math.max(7, cell * 0.21), 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.font = '600 9px "JetBrains Mono", monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, gx, gy);
    ctx.restore();
  }

  _drawContinuousFoot(ctx, side, footSample, yawDeg, cell) {
    if (!footSample || !footSample.pose) return;
    const { pose, moveU, landingPulse } = footSample;
    const st = FOOT_STYLE[side];

    // Lift scale while stepping between panels (0 -> peak 1.15 -> 1.0 on landing)
    const liftScale = moveU > 0 ? 1.0 + 0.16 * Math.sin(Math.PI * moveU) : 1.0;

    ctx.save();

    // Landing impact ring
    if (landingPulse > 0.05) {
      ctx.beginPath();
      ctx.arc(pose.cx, pose.cy, cell * (0.28 + (1 - landingPulse) * 0.18), 0, Math.PI * 2);
      ctx.strokeStyle = st.stroke;
      ctx.globalAlpha = landingPulse * 0.6;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.globalAlpha = 1.0;
    }

    const spanDist = Math.hypot(pose.tx - pose.hx, pose.ty - pose.hy);
    if (pose.morphBracket && spanDist > cell * 0.25) {
      // Keep natural foot proportions and place centered right on the boundary between the 2 panels
      const footLen = Math.max(18, cell * 0.66) * liftScale;
      const footW = Math.max(11, cell * 0.34) * liftScale;
      const ang = Math.atan2(pose.ty - pose.hy, pose.tx - pose.hx);

      // Subtle corner-to-corner bridge indicator between the two bracketed panels
      ctx.strokeStyle = st.stroke;
      ctx.globalAlpha = 0.35;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(pose.hx, pose.hy);
      ctx.lineTo(pose.tx, pose.ty);
      ctx.stroke();
      ctx.globalAlpha = 1.0;

      ctx.translate(pose.cx, pose.cy);
      ctx.rotate(ang);
      this._footCapsule(ctx, footLen, footW, st, moveU > 0);

      // Center L/R label on the foot + tiny T/H markers toward each panel
      ctx.rotate(-ang);
      ctx.fillStyle = st.text;
      ctx.font = `700 ${Math.max(10, Math.round(cell * 0.24))}px "JetBrains Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(side, 0, 0.5);

      ctx.font = `600 ${Math.max(8, Math.round(cell * 0.17))}px "JetBrains Mono", monospace`;
      ctx.fillStyle = st.stroke;
      ctx.fillText("T", (pose.tx - pose.cx) * 0.88, (pose.ty - pose.cy) * 0.88);
      ctx.fillText("H", (pose.hx - pose.cx) * 0.88, (pose.hy - pose.cy) * 0.88);
    } else {
      const footLen = Math.max(16, cell * 0.56) * liftScale;
      const footW = Math.max(10, cell * 0.32) * liftScale;
      const ang = ((yawDeg - 90) * Math.PI) / 180;
      const part = pose.part === "toe" || pose.part === "heel" ? pose.part : "full";

      ctx.translate(pose.cx, pose.cy);
      ctx.rotate(ang);
      this._footCapsule(ctx, footLen, footW, st, moveU > 0, part);

      ctx.rotate(-ang);
      const label = part === "toe" ? `${side}T` : part === "heel" ? `${side}H` : side;
      ctx.fillStyle = st.text;
      ctx.font = `700 ${Math.max(9, Math.round(cell * (part === "full" ? 0.24 : 0.20)))}px "JetBrains Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, 0, 0.5);
    }
    ctx.restore();
  }

  _footCapsule(ctx, length, width, style, isLifted, part = "full") {
    const hl = length * 0.5;
    const hw = width * 0.5;
    ctx.beginPath();
    ctx.moveTo(-hl + hw * 0.7, -hw * 0.72);
    ctx.lineTo(hl - hw * 0.9, -hw);
    ctx.quadraticCurveTo(hl + 2, -hw, hl + 2, 0);
    ctx.quadraticCurveTo(hl + 2, hw, hl - hw * 0.9, hw);
    ctx.lineTo(-hl + hw * 0.7, hw * 0.72);
    ctx.quadraticCurveTo(-hl, hw * 0.65, -hl, 0);
    ctx.quadraticCurveTo(-hl, -hw * 0.65, -hl + hw * 0.7, -hw * 0.72);
    ctx.closePath();

    ctx.fillStyle = isLifted ? "rgba(15, 15, 18, 0.85)" : style.fill;
    ctx.fill();
    ctx.strokeStyle = style.stroke;
    ctx.lineWidth = isLifted ? 2.2 : 1.8;
    ctx.stroke();

    if (part === "toe") {
      // Highlight front toe contact pad (+x)
      ctx.fillStyle = style.stroke;
      ctx.globalAlpha = 0.65;
      ctx.beginPath();
      ctx.ellipse(hl - hw * 0.55, 0, hw * 0.55, hw * 0.72, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1.0;
    } else if (part === "heel") {
      // Highlight back heel contact pad (-x)
      ctx.fillStyle = style.stroke;
      ctx.globalAlpha = 0.65;
      ctx.beginPath();
      ctx.ellipse(-hl + hw * 0.52, 0, hw * 0.48, hw * 0.56, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1.0;
    } else {
      // Toe directional dot at front tip (+x)
      ctx.fillStyle = style.stroke;
      ctx.beginPath();
      ctx.arc(hl - hw * 0.45, 0, Math.max(2, width * 0.14), 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
