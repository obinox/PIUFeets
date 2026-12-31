// Physical panel layout in grid units (+x right, +y up toward screen).
// Screen canvas draws +y downward, so panel y is inverted when mapping to pixels.
const PANEL_GRID = {
  0: { x: 0, y: 0, sym: "↙", tint: "rgba(56, 189, 248, 0.25)", border: "#38bdf8" },
  1: { x: 0, y: 2, sym: "↖", tint: "rgba(248, 113, 113, 0.25)", border: "#f87171" },
  2: { x: 1, y: 1, sym: "●", tint: "rgba(250, 204, 21, 0.25)", border: "#facc15" },
  3: { x: 2, y: 2, sym: "↗", tint: "rgba(248, 113, 113, 0.25)", border: "#f87171" },
  4: { x: 2, y: 0, sym: "↘", tint: "rgba(56, 189, 248, 0.25)", border: "#38bdf8" },
  5: { x: 3, y: 0, sym: "↙", tint: "rgba(56, 189, 248, 0.25)", border: "#38bdf8" },
  6: { x: 3, y: 2, sym: "↖", tint: "rgba(248, 113, 113, 0.25)", border: "#f87171" },
  7: { x: 4, y: 1, sym: "●", tint: "rgba(250, 204, 21, 0.25)", border: "#facc15" },
  8: { x: 5, y: 2, sym: "↗", tint: "rgba(248, 113, 113, 0.25)", border: "#f87171" },
  9: { x: 5, y: 0, sym: "↘", tint: "rgba(56, 189, 248, 0.25)", border: "#38bdf8" },
};

const FOOT_STYLE = {
  L: { fill: "rgba(45, 212, 191, 0.22)", stroke: "#2dd4bf", text: "#ccfbf1" },
  R: { fill: "rgba(251, 146, 60, 0.22)", stroke: "#fb923c", text: "#ffedd5" },
};

export function findActiveStepIndex(steps, tNow) {
  if (!steps || steps.length === 0) return -1;
  let lo = 0;
  let hi = steps.length - 1;
  let ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (steps[mid].time_sec <= tNow + 0.03) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans;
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

  render(mode, footing, stepIdx) {
    this.resize();
    const ctx = this.ctx;
    const cw = this.canvas.clientWidth;
    const ch = this.canvas.clientHeight;
    ctx.clearRect(0, 0, cw, ch);

    const isDouble = mode === "double";
    const cols = isDouble ? 6 : 3;
    const rows = 3;

    // Reserve top 26px for torso facing compass bar
    const topPad = 28;
    const pad = 12;
    const availW = cw - pad * 2;
    const availH = ch - topPad - pad;
    const cell = Math.floor(Math.min(availW / cols, availH / rows));
    const gridW = cell * cols;
    const gridH = cell * rows;
    const ox = Math.floor((cw - gridW) * 0.5);
    const oy = Math.floor(topPad + (availH - gridH) * 0.5);

    const panelCenter = (p) => {
      const g = PANEL_GRID[p];
      return {
        x: ox + (g.x + 0.5) * cell,
        y: oy + (2 - g.y + 0.5) * cell,
      };
    };

    const step = footing && stepIdx >= 0 ? footing.steps[stepIdx] : null;
    const nextStep =
      footing && stepIdx + 1 < footing.steps.length ? footing.steps[stepIdx + 1] : null;

    // Pressed/held panel sets on current step
    const activeL = new Set(step ? step.left_panels : []);
    const activeR = new Set(step ? step.right_panels : []);
    const pressedNow = new Set();
    if (step) {
      for (const asn of Object.values(step.assignments)) {
        pressedNow.add(asn.lane);
      }
    }

    // Draw stage frame
    ctx.strokeStyle = "#2b2b30";
    ctx.lineWidth = 1;
    ctx.strokeRect(ox - 2, oy - 2, gridW + 4, gridH + 4);
    if (isDouble) {
      ctx.beginPath();
      ctx.moveTo(ox + cell * 3, oy - 2);
      ctx.lineTo(ox + cell * 3, oy + gridH + 2);
      ctx.stroke();
    }

    // Draw inactive corner dead-squares subtly
    const panelCount = isDouble ? 10 : 5;
    for (let p = 0; p < panelCount; p++) {
      const g = PANEL_GRID[p];
      const px = ox + g.x * cell;
      const py = oy + (2 - g.y) * cell;
      const isLit = pressedNow.has(p);

      ctx.fillStyle = isLit ? g.tint : "#161619";
      ctx.fillRect(px + 2, py + 2, cell - 4, cell - 4);
      ctx.strokeStyle = isLit ? g.border : "#2e2e35";
      ctx.lineWidth = isLit ? 1.5 : 1;
      ctx.strokeRect(px + 2, py + 2, cell - 4, cell - 4);

      ctx.fillStyle = isLit ? "#e6e6e8" : "#4a4a54";
      ctx.font = `600 ${Math.max(10, Math.round(cell * 0.28))}px "JetBrains Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(g.sym, px + cell * 0.5, py + cell * 0.5);
    }

    // Draw next-step ghost markers
    if (nextStep) {
      this._drawGhostFoot(ctx, nextStep.left_panels, panelCenter, cell, FOOT_STYLE.L.stroke, "L");
      this._drawGhostFoot(ctx, nextStep.right_panels, panelCenter, cell, FOOT_STYLE.R.stroke, "R");
    }

    // Draw current step feet rotated to facing_deg with Toe/Heel orientation
    if (step) {
      this._drawTorsoCompass(ctx, cw, step.facing_deg, step.cumulative_yaw_deg, step.tags);
      this._drawFoot(
        ctx,
        "L",
        step.left_panels,
        step.left_toe_lane,
        step.left_heel_lane,
        step.facing_deg,
        panelCenter,
        cell,
        activeL.size > 0
      );
      this._drawFoot(
        ctx,
        "R",
        step.right_panels,
        step.right_toe_lane,
        step.right_heel_lane,
        step.facing_deg,
        panelCenter,
        cell,
        activeR.size > 0
      );
    } else {
      this._drawTorsoCompass(ctx, cw, 0, 0, []);
    }
  }

  _drawTorsoCompass(ctx, cw, facingDeg, cumYaw, tags) {
    const cx = cw * 0.5;
    const cy = 14;
    ctx.save();
    // Forward direction indicator
    const rad = (facingDeg * Math.PI) / 180;
    const r = 9;
    ctx.strokeStyle = "#3e3e46";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(cx - 52, cy, r, 0, Math.PI * 2);
    ctx.stroke();

    // Facing needle (0° = straight up -y on canvas)
    const nx = cx - 52 + Math.sin(rad) * r;
    const ny = cy - Math.cos(rad) * r;
    ctx.strokeStyle = tags.includes("SPIN_360")
      ? "#2dd4bf"
      : Math.abs(facingDeg) >= 135
        ? "#eab308"
        : "#e6e6e8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx - 52, cy);
    ctx.lineTo(nx, ny);
    ctx.stroke();

    ctx.fillStyle = "#8b8b94";
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const yawLabel = `${facingDeg >= 0 ? "+" : ""}${facingDeg}° (누적 ${Math.round(cumYaw)}°)`;
    ctx.fillText(yawLabel, cx - 36, cy + 0.5);
    ctx.restore();
  }

  _drawGhostFoot(ctx, panels, panelCenter, cell, color, label) {
    if (!panels || panels.length === 0) return;
    const pts = panels.map(panelCenter);
    const gx = pts.reduce((a, p) => a + p.x, 0) / pts.length;
    const gy = pts.reduce((a, p) => a + p.y, 0) / pts.length;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.35;
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(gx, gy, Math.max(8, cell * 0.22), 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.font = '600 9px "JetBrains Mono", monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, gx, gy);
    ctx.restore();
  }

  _drawFoot(ctx, side, panels, toeLane, heelLane, facingDeg, panelCenter, cell) {
    if (!panels || panels.length === 0) return;
    const st = FOOT_STYLE[side];

    ctx.save();
    if (panels.length === 2 && toeLane != null && heelLane != null) {
      // Bracket foot spanning from Heel panel -> Toe panel
      const pH = panelCenter(heelLane);
      const pT = panelCenter(toeLane);
      const mx = (pH.x + pT.x) * 0.5;
      const my = (pH.y + pT.y) * 0.5;
      const len = Math.hypot(pT.x - pH.x, pT.y - pH.y) + cell * 0.42;
      const ang = Math.atan2(pT.y - pH.y, pT.x - pH.x);
      const footW = Math.max(12, cell * 0.34);

      ctx.translate(mx, my);
      ctx.rotate(ang);
      this._footCapsule(ctx, len, footW, st);

      // Draw T (toe) and H (heel) inside the bracketed foot
      ctx.rotate(-ang);
      ctx.fillStyle = st.text;
      ctx.font = '700 10px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`${side}T`, pT.x - mx, pT.y - my);
      ctx.fillText(`${side}H`, pH.x - mx, pH.y - my);
    } else {
      // Single-panel foot rotated to torso facing_deg
      const c = panelCenter(panels[0]);
      const footLen = Math.max(18, cell * 0.58);
      const footW = Math.max(11, cell * 0.33);
      // Canvas angle where 0° facing = pointing UP (-PI/2)
      const ang = ((facingDeg - 90) * Math.PI) / 180;

      ctx.translate(c.x, c.y);
      ctx.rotate(ang);
      this._footCapsule(ctx, footLen, footW, st);

      ctx.rotate(-ang);
      ctx.fillStyle = st.text;
      ctx.font = `700 ${Math.max(11, Math.round(cell * 0.25))}px "JetBrains Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(side, 0, 0.5);
    }
    ctx.restore();
  }

  /** Draw a directional shoe-like capsule centered at (0,0) pointing toward +x (toe = +x, heel = -x). */
  _footCapsule(ctx, length, width, style) {
    const hl = length * 0.5;
    const hw = width * 0.5;
    ctx.beginPath();
    // Rounded toe (front +x, slightly wider) -> narrower heel (-x)
    ctx.moveTo(-hl + hw * 0.7, -hw * 0.72);
    ctx.lineTo(hl - hw * 0.9, -hw);
    ctx.quadraticCurveTo(hl + 2, -hw, hl + 2, 0);
    ctx.quadraticCurveTo(hl + 2, hw, hl - hw * 0.9, hw);
    ctx.lineTo(-hl + hw * 0.7, hw * 0.72);
    ctx.quadraticCurveTo(-hl, hw * 0.65, -hl, 0);
    ctx.quadraticCurveTo(-hl, -hw * 0.65, -hl + hw * 0.7, -hw * 0.72);
    ctx.closePath();

    ctx.fillStyle = style.fill;
    ctx.fill();
    ctx.strokeStyle = style.stroke;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Toe directional notch at front tip (+x)
    ctx.fillStyle = style.stroke;
    ctx.beginPath();
    ctx.arc(hl - hw * 0.45, 0, Math.max(2, width * 0.14), 0, Math.PI * 2);
    ctx.fill();
  }
}
