export const PANEL_COORDS = {
  0: [0.0, 0.0], // P1 DL (↙)
  1: [0.0, 2.0], // P1 UL (↖)
  2: [1.0, 1.0], // P1 C  (●)
  3: [2.0, 2.0], // P1 UR (↗)
  4: [2.0, 0.0], // P1 DR (↘)
  5: [3.0, 0.0], // P2 DL (↙)
  6: [3.0, 2.0], // P2 UL (↖)
  7: [4.0, 1.0], // P2 C  (●)
  8: [5.0, 2.0], // P2 UR (↗)
  9: [5.0, 0.0], // P2 DR (↘)
};

export const FACINGS = [
  0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165,
  180, -165, -150, -135, -120, -105, -90, -75, -60, -45, -30, -15,
];
export const MAX_BRACKET_DIST = 1.45;
export const MAX_FOOT_SPAN = 5.45;

export function laneCountForMode(mode) {
  return mode === "single" ? 5 : 10;
}

export function panelDistance(p1, p2) {
  const [x1, y1] = PANEL_COORDS[p1];
  const [x2, y2] = PANEL_COORDS[p2];
  return Math.hypot(x2 - x1, y2 - y1);
}

export function isValidBracket(p1, p2) {
  if (p1 === p2 || !(p1 in PANEL_COORDS) || !(p2 in PANEL_COORDS)) return false;
  return panelDistance(p1, p2) <= MAX_BRACKET_DIST;
}

export function footCentroid(panels) {
  if (!panels || panels.length === 0) return [0, 0];
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < panels.length; i++) {
    const [x, y] = PANEL_COORDS[panels[i]];
    sx += x;
    sy += y;
  }
  return [sx / panels.length, sy / panels.length];
}

export function facingBasis(facingDeg) {
  const rad = (facingDeg * Math.PI) / 180;
  return {
    fx: Math.sin(rad),
    fy: Math.cos(rad),
    rx: Math.cos(rad),
    ry: -Math.sin(rad),
  };
}

export function projectToTorso(leftPos, rightPos, facingDeg) {
  const { fx, fy, rx, ry } = facingBasis(facingDeg);
  const vx = rightPos[0] - leftPos[0];
  const vy = rightPos[1] - leftPos[1];
  return [vx * rx + vy * ry, vx * fx + vy * fy];
}

export function shortestAngleDiff(fromDeg, toDeg) {
  let diff = ((toDeg - fromDeg) % 360 + 360) % 360;
  if (diff > 180) diff -= 360;
  return diff;
}

export function classifyBracketToeHeel(p1, p2, facingDeg, foot = "L") {
  const { fx, fy, rx, ry } = facingBasis(facingDeg);
  const [x1, y1] = PANEL_COORDS[p1];
  const [x2, y2] = PANEL_COORDS[p2];

  const proj1 = x1 * fx + y1 * fy;
  const proj2 = x2 * fx + y2 * fy;

  let toe;
  let heel;
  if (Math.abs(proj1 - proj2) > 1e-6) {
    if (proj1 > proj2) {
      toe = p1;
      heel = p2;
    } else {
      toe = p2;
      heel = p1;
    }
  } else {
    const lat1 = x1 * rx + y1 * ry;
    const lat2 = x2 * rx + y2 * ry;
    if (foot === "L") {
      toe = lat1 > lat2 ? p1 : p2;
      heel = lat1 > lat2 ? p2 : p1;
    } else {
      toe = lat1 < lat2 ? p1 : p2;
      heel = lat1 < lat2 ? p2 : p1;
    }
  }

  const [tx, ty] = PANEL_COORDS[toe];
  const [hx, hy] = PANEL_COORDS[heel];
  const dx = tx - hx;
  const dy = ty - hy;
  const len = Math.hypot(dx, dy);
  const alignCos = len < 1e-9 ? 1.0 : Math.min(1.0, Math.max(0.0, Math.abs((dx * fx + dy * fy) / len)));
  return { toe, heel, alignCos };
}
