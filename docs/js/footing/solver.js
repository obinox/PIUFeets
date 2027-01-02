import {
  FACINGS,
  MAX_FOOT_SPAN,
  PANEL_COORDS,
  classifyBracketToeHeel,
  footCentroid,
  isValidBracket,
  laneCountForMode,
  projectToTorso,
  shortestAngleDiff,
} from "./geometry.js";
import { resolveStyleConfig } from "./presets.js";

const CHORD_WINDOW_SEC = 0.025;
const BOTTOM_ARROW_CHORD_WINDOW_SEC = 0.040;
const HOLD_RELEASE_EPS = 0.015;
const LOW_CONFIDENCE_THRESHOLD = 0.55;

function buildEvents(chart) {
  if (!chart || !chart.notes || chart.notes.length === 0) return [];
  const nLanes = laneCountForMode(chart.mode);
  const validNotes = chart.notes
    .filter((n) => n.lane >= 0 && n.lane < nLanes)
    .slice()
    .sort((a, b) => a.time_sec - b.time_sec || a.lane - b.lane || a.id.localeCompare(b.id));

  const groups = [];
  for (const note of validNotes) {
    if (groups.length === 0) {
      groups.push([note]);
      continue;
    }
    const grp = groups[groups.length - 1];
    const dt = note.time_sec - grp[0].time_sec;
    const sameLane = grp.some((g) => g.lane === note.lane);
    const isBottomLag =
      !sameLane &&
      (note.lane % 5 === 0 || note.lane % 5 === 4) &&
      grp.some((g) => {
        const m = g.lane % 5;
        return m === 1 || m === 2 || m === 3;
      });
    const tol = isBottomLag ? BOTTOM_ARROW_CHORD_WINDOW_SEC : CHORD_WINDOW_SEC;
    if (dt > tol) {
      groups.push([note]);
    } else {
      grp.push(note);
    }
  }

  const holds = validNotes.filter((n) => n.kind === "hold" && n.end_sec != null);
  const events = [];

  for (const grp of groups) {
    const byLane = new Map();
    for (const n of grp) {
      const ex = byLane.get(n.lane);
      if (!ex || n.confidence > ex.confidence) byLane.set(n.lane, n);
    }
    const pressed = Array.from(byLane.values()).sort((a, b) => a.lane - b.lane);
    const tMean = Number(
      (pressed.reduce((s, n) => s + n.time_sec, 0) / pressed.length).toFixed(4)
    );
    const pressedIds = new Set(pressed.map((n) => n.id));
    const pressedLanes = new Set(pressed.map((n) => n.lane));

    const activeHolds = [];
    for (const h of holds) {
      if (pressedIds.has(h.id) || pressedLanes.has(h.lane)) continue;
      if (h.time_sec < tMean - CHORD_WINDOW_SEC && h.end_sec > tMean + HOLD_RELEASE_EPS) {
        activeHolds.push(h);
      }
    }
    activeHolds.sort((a, b) => a.lane - b.lane);
    events.push({ time_sec: tMean, pressedNotes: pressed, activeHoldNotes: activeHolds });
  }
  return events;
}

function validFootSubsets(lanes) {
  const out = [[]];
  for (const p of lanes) out.push([p]);
  for (let i = 0; i < lanes.length; i++) {
    for (let j = i + 1; j < lanes.length; j++) {
      if (isValidBracket(lanes[i], lanes[j])) out.push([lanes[i], lanes[j]]);
    }
  }
  return out;
}

function partitionLanes(reqLanes, pinnedL, pinnedR) {
  if (reqLanes.length === 0 || reqLanes.length > 4) return [];
  const splits = [];
  for (const leftSub of validFootSubsets(reqLanes)) {
    const leftSet = new Set(leftSub);
    let ok = true;
    for (const p of pinnedL) if (!leftSet.has(p)) { ok = false; break; }
    if (!ok) continue;
    for (const p of pinnedR) if (leftSet.has(p)) { ok = false; break; }
    if (!ok) continue;

    const rightSub = reqLanes.filter((p) => !leftSet.has(p));
    if (rightSub.length > 2) continue;
    if (rightSub.length === 2 && !isValidBracket(rightSub[0], rightSub[1])) continue;
    splits.push([leftSub, rightSub]);
  }
  return splits;
}

function combinationsOf(arr, k) {
  const out = [];
  const cur = [];
  const dfs = (start) => {
    if (cur.length === k) {
      out.push([...cur]);
      return;
    }
    for (let i = start; i <= arr.length - (k - cur.length); i++) {
      cur.push(arr[i]);
      dfs(i + 1);
      cur.pop();
    }
  };
  dfs(0);
  return out;
}

function generateFootSplits(event, overrides) {
  const pressedSet = new Set();
  for (const n of event.pressedNotes) pressedSet.add(n.lane);
  const holdSet = new Set();
  for (const n of event.activeHoldNotes) {
    if (!pressedSet.has(n.lane)) holdSet.add(n.lane);
  }
  const holdLanes = Array.from(holdSet).sort((a, b) => a - b);
  const reqLanes = Array.from(new Set([...pressedSet, ...holdLanes])).sort((a, b) => a - b);
  if (reqLanes.length === 0 || pressedSet.size > 4) return [];

  const pinnedL = new Set();
  const pinnedR = new Set();
  for (const n of event.pressedNotes) {
    const ov = overrides[n.id];
    if (ov === "L") pinnedL.add(n.lane);
    else if (ov === "R") pinnedR.add(n.lane);
  }
  for (const p of pinnedL) {
    if (pinnedR.has(p)) return [];
  }

  const splits = partitionLanes(reqLanes, pinnedL, pinnedR);
  if (splits.length > 0 || holdLanes.length === 0) return splits;

  for (let keepK = holdLanes.length - 1; keepK >= 0; keepK--) {
    const seen = new Set();
    const fbSplits = [];
    for (const kept of combinationsOf(holdLanes, keepK)) {
      const candLanes = Array.from(new Set([...pressedSet, ...kept])).sort((a, b) => a - b);
      for (const sp of partitionLanes(candLanes, pinnedL, pinnedR)) {
        const key = `${sp[0].join(",")}|${sp[1].join(",")}`;
        if (!seen.has(key)) {
          seen.add(key);
          fbSplits.push(sp);
        }
      }
    }
    if (fbSplits.length > 0) return fbSplits;
  }
  return [];
}

function nearbyRestPanels(anchorPanels, mode) {
  const nLanes = laneCountForMode(mode);
  const [ax, ay] = footCentroid(anchorPanels);
  const anchorSet = new Set(anchorPanels);
  const scored = [];
  for (let p = 0; p < nLanes; p++) {
    if (anchorSet.has(p)) continue;
    const [px, py] = PANEL_COORDS[p];
    const d = Math.hypot(px - ax, py - ay);
    if (d <= 2.6) scored.push([d, p]);
  }
  scored.sort((a, b) => a[0] - b[0]);
  return scored.slice(0, 5).map((item) => [item[1]]);
}

function panelsDisjoint(a, b) {
  for (let i = 0; i < a.length; i++) {
    for (let j = 0; j < b.length; j++) {
      if (a[i] === b[j]) return false;
    }
  }
  return true;
}

function poseCost(leftPanels, rightPanels, facing, nRequired, weights, mode) {
  const lPos = footCentroid(leftPanels);
  const rPos = footCentroid(rightPanels);
  const span = Math.hypot(rPos[0] - lPos[0], rPos[1] - lPos[1]);
  if (span > MAX_FOOT_SPAN) return null;

  const [lateral, frontBack] = projectToTorso(lPos, rPos, facing);
  // Front-facing bar-play stride (heel-back / toe-forward, legs not horizontally crossed)
  const isFrontInline = facing === 0 && lateral >= -0.05 && Math.abs(frontBack) <= 2.05;
  if (span > 0.25) {
    if (lateral / span < 0.35 && !isFrontInline) return null;
  } else if (lateral < -0.2) {
    return null;
  }

  let cost = 0;
  if (span > 0.25) {
    if (isFrontInline) {
      cost += (lateral < 0.5 ? 0.28 : 0.14) * Math.abs(frontBack) * weights.front_back_cross;
    } else {
      const hipDeg = (Math.atan2(Math.abs(frontBack), Math.max(lateral, 1e-6)) * 180) / Math.PI;
      if (hipDeg > 16.0) {
        const k = (hipDeg - 16.0) / 20.0;
        const hipScale = Math.abs(facing) >= 75 && Math.abs(facing) <= 105 ? 0.95 : 1.9;
        cost += k * k * hipScale * weights.front_back_cross;
      } else {
        cost += (hipDeg / 45.0) * 0.2 * weights.front_back_cross;
      }
    }
  }

  const absF = Math.abs(facing);
  if (absF <= 45) cost += (absF / 45.0) * 0.35 * weights.twist;
  else if (absF <= 90) cost += (0.35 + ((absF - 45.0) / 45.0) * 0.65) * weights.twist;
  else if (absF <= 135) {
    const tB = (absF - 90.0) / 45.0;
    cost += (1.0 - tB) * (1.0 * weights.twist) + tB * (0.85 * weights.back_twist);
  } else {
    cost += (0.85 + ((absF - 135.0) / 45.0) * 0.15) * weights.back_twist;
  }

  let nBrackets = 0;
  if (leftPanels.length === 2) {
    nBrackets++;
    const { alignCos } = classifyBracketToeHeel(leftPanels[0], leftPanels[1], facing, "L");
    cost += (1.0 - alignCos) * 2.6;
    if (alignCos < 0.25) cost += 1.2;
  }
  if (rightPanels.length === 2) {
    nBrackets++;
    const { alignCos } = classifyBracketToeHeel(rightPanels[0], rightPanels[1], facing, "R");
    cost += (1.0 - alignCos) * 2.6;
    if (alignCos < 0.25) cost += 1.2;
  }

  if (nBrackets > 0 && nRequired <= 2) {
    cost += nBrackets * weights.bracket;
  }

  const midX = mode === "single" ? 1.0 : 2.5;
  if (facing === 0) {
    if (lPos[0] > midX) cost += weights.side_bias * (lPos[0] - midX);
    if (rPos[0] < midX) cost += weights.side_bias * (midX - rPos[0]);
  }
  if (span > 2.6) cost += (span - 2.6) * 0.9;
  if (span > 3.65) cost += (span - 3.65) * 1.8;
  return cost;
}

function transitionCost(
  prev,
  cur,
  pressedL,
  pressedR,
  dt,
  dtAvailL,
  dtAvailR,
  weights,
  holdSwitched,
  footswitched
) {
  const safeDt = Math.max(0.05, dt);
  const speedFactor = Math.min(2.2, 0.32 / safeDt);
  let cost = 0;

  if ((cur.lastMoved === "L" || cur.lastMoved === "R") && cur.lastMoved === prev.lastMoved && safeDt < 0.55) {
    const isSamePanelJack =
      (cur.lastMoved === "L" && cur.leftPanels.join(",") === prev.leftPanels.join(",")) ||
      (cur.lastMoved === "R" && cur.rightPanels.join(",") === prev.rightPanels.join(","));
    let dsMult;
    if (isSamePanelJack) {
      dsMult = Math.min(1.8, 0.35 * Math.pow(0.18 / safeDt, 2.2));
    } else {
      dsMult = safeDt <= 0.175 ? Math.min(2.4, 0.30 / safeDt) : 1.714 * Math.pow(0.175 / safeDt, 2.4);
    }
    const dtOther = cur.lastMoved === "L" ? dtAvailR : dtAvailL;
    if (dtOther <= 0.045) {
      if (pressedL.length === 2 || pressedR.length === 2) dsMult = 0.0;
      else dsMult *= 0.12;
    } else if (dtOther < 0.25 && safeDt >= 0.15) {
      const rec = 0.25 + 0.75 * ((dtOther - 0.045) / 0.205);
      dsMult *= rec;
    }
    cost += weights.double_step * dsMult;
  } else if (
    (((prev.lastMoved === "L" || prev.lastMoved === "R") && cur.lastMoved === "BOTH") ||
      (prev.lastMoved === "BOTH" && (cur.lastMoved === "L" || cur.lastMoved === "R"))) &&
    safeDt < 0.18
  ) {
    const repeated = prev.lastMoved === "L" || prev.lastMoved === "R" ? prev.lastMoved : cur.lastMoved;
    const samePanels = (a, b) => a.length === b.length && a.every((v, idx) => v === b[idx]);
    const relocated =
      (repeated === "L" && !samePanels(cur.leftPanels, prev.leftPanels)) ||
      (repeated === "R" && !samePanels(cur.rightPanels, prev.rightPanels));
    if (relocated) {
      const dtOther = repeated === "L" ? dtAvailR : dtAvailL;
      if (dtOther > 0.045) {
        const jumpDs = Math.min(1.4, 0.70 * Math.pow(0.11 / safeDt, 2.2));
        cost += weights.double_step * jumpDs;
      }
    }
  }

  const prevL = footCentroid(prev.leftPanels);
  const prevR = footCentroid(prev.rightPanels);
  const curL = footCentroid(cur.leftPanels);
  const curR = footCentroid(cur.rightPanels);

  if (pressedL.length > 0) {
    const dL = Math.max(0.04, dtAvailL);
    const sfL = Math.min(3.8, 0.32 / dL);
    const pauseDecayL = dL <= 0.35 ? 1.0 : Math.pow(0.35 / dL, 1.5);
    cost += Math.hypot(curL[0] - prevL[0], curL[1] - prevL[1]) * weights.move_speed * (0.45 + 0.55 * sfL) * pauseDecayL;
  }
  if (pressedR.length > 0) {
    const dR = Math.max(0.04, dtAvailR);
    const sfR = Math.min(3.8, 0.32 / dR);
    const pauseDecayR = dR <= 0.35 ? 1.0 : Math.pow(0.35 / dR, 1.5);
    cost += Math.hypot(curR[0] - prevR[0], curR[1] - prevR[1]) * weights.move_speed * (0.45 + 0.55 * sfR) * pauseDecayR;
  }

  // Planted-foot occlusion penalty: post-hold / tight full-pad diagonal leap straight through pivot foot
  if (pressedL.length > 0 && pressedR.length === 0 && dtAvailL < 0.28) {
    const [ax, ay] = prevL;
    const [bx, by] = curL;
    const [px, py] = curR;
    const distAb = Math.hypot(bx - ax, by - ay);
    if (distAb >= 2.5) {
      const tProj = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / (distAb * distAb);
      if (tProj > 0.2 && tProj < 0.8) {
        const perp = Math.hypot(px - ax - tProj * (bx - ax), py - ay - tProj * (by - ay));
        if (perp < 0.25) {
          const occ = (0.25 - perp) / 0.25;
          const dL = Math.max(0.05, dtAvailL);
          const sfOcc = Math.min(3.2, 0.32 / dL);
          cost += occ * (distAb - 1.2) * 8.5 * (0.45 + 0.55 * sfOcc);
        }
      }
    }
  } else if (pressedR.length > 0 && pressedL.length === 0 && dtAvailR < 0.28) {
    const [ax, ay] = prevR;
    const [bx, by] = curR;
    const [px, py] = curL;
    const distAb = Math.hypot(bx - ax, by - ay);
    if (distAb >= 2.5) {
      const tProj = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / (distAb * distAb);
      if (tProj > 0.2 && tProj < 0.8) {
        const perp = Math.hypot(px - ax - tProj * (bx - ax), py - ay - tProj * (by - ay));
        if (perp < 0.25) {
          const occ = (0.25 - perp) / 0.25;
          const dR = Math.max(0.05, dtAvailR);
          const sfOcc = Math.min(3.2, 0.32 / dR);
          cost += occ * (distAb - 1.2) * 8.5 * (0.45 + 0.55 * sfOcc);
        }
      }
    }
  }

  if (pressedL.length > 0 && pressedR.length === 0) {
    const [, prevFb] = projectToTorso(prevL, prevR, prev.facing);
    const [, curFb] = projectToTorso(curL, curR, cur.facing);
    if (curFb > 0.8 && curFb > prevFb + 0.5) cost += 0.3 * weights.front_back_cross;
  } else if (pressedR.length > 0 && pressedL.length === 0) {
    const [, prevFb] = projectToTorso(prevL, prevR, prev.facing);
    const [, curFb] = projectToTorso(curL, curR, cur.facing);
    if (curFb < -0.8 && curFb < prevFb - 0.5) cost += 0.3 * weights.front_back_cross;
  }

  const delta = shortestAngleDiff(prev.facing, cur.facing);
  const absD = Math.abs(delta);
  if (absD > 135) {
    cost += 14.0 * speedFactor;
  } else if (absD > 0) {
    let rotCost = (absD / 90.0) * weights.spin_bonus * (0.5 + 0.5 * speedFactor);
    const curDir = delta > 0 ? 1 : -1;
    if (prev.rotDir === curDir && Math.abs(prev.facing) >= 90) {
      rotCost *= 0.65;
    } else if (prev.rotDir === -curDir && absD >= 90 && safeDt < 0.35) {
      rotCost += 1.25 * weights.spin_bonus;
    }
    cost += rotCost;
  }

  if (safeDt >= 0.45 && Math.abs(cur.facing) >= 90) {
    cost += 2.6;
  }

  // Hold + 2-note chord: prefer keeping the holding foot steady and bracketing the chord with the free foot
  if (
    (pressedR.length === 2 && pressedL.length === 0 && dtAvailL <= 0.045) ||
    (pressedL.length === 2 && pressedR.length === 0 && dtAvailR <= 0.045)
  ) {
    cost -= 3.5;
  }

  if (footswitched) cost += 3.0 * (0.5 + 0.5 * speedFactor);
  if (holdSwitched) cost += 35.0;
  return cost;
}

function idleOptions(prevPanels, otherReq, mode, blockedLanes = null) {
  if (panelsDisjoint(prevPanels, otherReq)) {
    const opts = prevPanels.length === 1 ? [[prevPanels, false]] : [[prevPanels, false]];
    if (prevPanels.length !== 1) {
      for (const p of prevPanels) opts.push([[p], false]);
    }
    if (blockedLanes && blockedLanes.size > 0 && prevPanels.some((p) => blockedLanes.has(p))) {
      for (const rest of nearbyRestPanels(otherReq, mode)) {
        if (!rest.some((p) => blockedLanes.has(p)) && !samePanelList(rest, prevPanels)) {
          opts.push([rest, false]);
        }
      }
    }
    return opts;
  }
  return nearbyRestPanels(otherReq, mode).map((rest) => [rest, true]);
}

function buildCoopObstacles(events, otherCharts) {
  const otherOccupied = events.map(() => new Set());
  const otherCentroids = events.map(() => []);
  if (!events.length || !otherCharts || !otherCharts.length) {
    return { otherOccupied, otherCentroids };
  }

  const perChartNotes = otherCharts.map((oc) => {
    const items = [];
    for (const n of oc.notes || []) {
      if (n.lane >= 0 && n.lane < 10) {
        const tEnd = n.kind === "hold" && n.end_sec != null ? n.end_sec : n.time_sec;
        items.push([n.time_sec, tEnd, n.lane]);
      }
    }
    items.sort((a, b) => a[0] - b[0]);
    return items;
  });

  const occWin = 0.35;
  const comWin = 0.55;
  for (let idx = 0; idx < events.length; idx++) {
    const t = events[idx].time_sec;
    const occ = otherOccupied[idx];
    const coms = otherCentroids[idx];
    for (const items of perChartNotes) {
      let sx = 0;
      let sy = 0;
      let cnt = 0;
      for (let i = 0; i < items.length; i++) {
        const [t0, t1, lane] = items[i];
        if (t0 > t + comWin) break;
        if (t1 < t - comWin) continue;
        if (t0 <= t + occWin && t1 >= t - occWin) occ.add(lane);
        const [px, py] = PANEL_COORDS[lane];
        sx += px;
        sy += py;
        cnt++;
      }
      if (cnt > 0) coms.push([sx / cnt, sy / cnt]);
    }
  }
  return { otherOccupied, otherCentroids };
}

function coopStatePenalty(lPan, rPan, reqSet, blockedLanes, otherComs) {
  let pen = 0;
  if (blockedLanes && blockedLanes.size > 0) {
    for (const p of lPan) if (!reqSet.has(p) && blockedLanes.has(p)) pen += 14.0;
    for (const p of rPan) if (!reqSet.has(p) && blockedLanes.has(p)) pen += 14.0;
  }
  if (otherComs && otherComs.length > 0) {
    const [lx, ly] = footCentroid(lPan);
    const [rx, ry] = footCentroid(rPan);
    const cx = (lx + rx) * 0.5;
    const cy = (ly + ry) * 0.5;
    for (const [ox, oy] of otherComs) {
      const d = Math.hypot(cx - ox, cy - oy);
      if (d < 1.55) {
        const k = (1.55 - d) / 0.75;
        pen += k * k * 3.0;
      }
    }
  }
  return pen;
}

function stateKey(st) {
  return `${st.leftPanels.join(",")}|${st.rightPanels.join(",")}|${st.facing}|${st.lastMoved}|${st.rotDir}`;
}

export function solveFooting(chart, style = null, overrides = null, otherCharts = null) {
  const { style: resolvedStyle, weights } = resolveStyleConfig(style);
  const overrideMap = overrides || {};
  const events = buildEvents(chart);
  const emptySummary = {
    total_steps: 0,
    twist_count: 0,
    spin_count: 0,
    back_180_count: 0,
    bracket_count: 0,
    double_step_count: 0,
    low_confidence_count: 0,
    unresolved_count: 0,
  };
  if (events.length === 0) {
    return { playfield_id: chart.playfield_id, style: resolvedStyle, steps: [], summary: emptySummary };
  }

  const isCoop = Boolean(otherCharts && otherCharts.length > 0);
  const { otherOccupied, otherCentroids } = buildCoopObstacles(events, otherCharts || []);

  const beamWidth = chart.mode === "single" ? 96 : 100;
  const poseCache = new Map();
  const validFacingsFor = (lPan, rPan, nReq) => {
    const key = `${lPan.join(",")}|${rPan.join(",")}|${nReq}`;
    let cached = poseCache.get(key);
    if (cached) return cached;
    cached = [];
    let zeroItem = null;
    for (const f of FACINGS) {
      const pc = poseCost(lPan, rPan, f, nReq, weights, chart.mode);
      if (pc !== null) {
        const item = [f, pc];
        cached.push(item);
        if (f === 0) zeroItem = item;
      }
    }
    if (cached.length > 3) {
      cached.sort((a, b) => a[1] - b[1]);
      const top = cached.slice(0, 3);
      if (zeroItem && !top.some((it) => it[0] === 0)) top[top.length - 1] = zeroItem;
      cached = top;
    }
    poseCache.set(key, cached);
    return cached;
  };

  const dpLayers = [];
  const unresolvedIndices = new Set();
  let lastValidLayerIdx = null;

  for (let idx = 0; idx < events.length; idx++) {
    const event = events[idx];
    const splits = generateFootSplits(event, overrideMap);
    if (splits.length === 0) {
      unresolvedIndices.add(idx);
      dpLayers.push(new Map());
      continue;
    }

    const pressedLanes = new Set(event.pressedNotes.map((n) => n.lane));
    const holdLanes = new Set(event.activeHoldNotes.map((n) => n.lane));
    const nReq = new Set([...pressedLanes, ...holdLanes]).size;

    if (lastValidLayerIdx === null) {
      const init = new Map();
      const reqAllInit = new Set([...pressedLanes, ...holdLanes]);
      const blkInit = isCoop ? otherOccupied[idx] : null;
      const oComsInit = isCoop ? otherCentroids[idx] : null;
      for (const [lReq, rReq] of splits) {
        const splitNReq = new Set([...lReq, ...rReq]).size;
        const lCands = lReq.length ? [lReq] : nearbyRestPanels(rReq, chart.mode);
        const rCands = rReq.length ? [rReq] : nearbyRestPanels(lReq, chart.mode);
        const pL = lReq.filter((p) => pressedLanes.has(p));
        const pR = rReq.filter((p) => pressedLanes.has(p));
        const moved = pL.length && pR.length ? "BOTH" : pL.length ? "L" : pR.length ? "R" : "NONE";

        for (const lPan of lCands) {
          for (const rPan of rCands) {
            if (!panelsDisjoint(lPan, rPan)) continue;
            const coopPen = isCoop ? coopStatePenalty(lPan, rPan, reqAllInit, blkInit, oComsInit) : 0;
            for (const [facing, pc] of validFacingsFor(lPan, rPan, splitNReq)) {
              const initBias = facing === 0 ? 0 : (Math.abs(facing) / 90.0) * 1.2;
              const st = { leftPanels: lPan, rightPanels: rPan, facing, lastMoved: moved, rotDir: 0 };
              const k = stateKey(st);
              const total = pc + initBias + coopPen;
              const ex = init.get(k);
              if (!ex || total < ex.cost) {
                init.set(k, { st, cost: total, prevKey: null, holdSw: false });
              }
            }
          }
        }
      }
      if (init.size === 0) {
        unresolvedIndices.add(idx);
        dpLayers.push(new Map());
        continue;
      }
      const trimmed = new Map(
        Array.from(init.entries())
          .sort((a, b) => a[1].cost - b[1].cost)
          .slice(0, beamWidth)
      );
      dpLayers.push(trimmed);
      lastValidLayerIdx = idx;
      continue;
    }

    const prevLayer = dpLayers[lastValidLayerIdx];
    const prevEvent = events[lastValidLayerIdx];
    const dt = event.time_sec - prevEvent.time_sec;
    const prevHoldEnds = new Map();
    for (let prevI = Math.max(0, lastValidLayerIdx - 2); prevI <= lastValidLayerIdx; prevI++) {
      const evP = events[prevI];
      for (const hn of evP.pressedNotes) {
        if (hn.kind === "hold" && hn.end_sec != null) {
          prevHoldEnds.set(hn.lane, Math.max(prevHoldEnds.get(hn.lane) || 0, hn.end_sec));
        }
      }
      for (const hn of evP.activeHoldNotes) {
        if (hn.end_sec != null) {
          prevHoldEnds.set(hn.lane, Math.max(prevHoldEnds.get(hn.lane) || 0, hn.end_sec));
        }
      }
    }
    const prevPressedLanes = new Set(prevEvent.pressedNotes.map((n) => n.lane));
    const prevPrevTime =
      lastValidLayerIdx >= 1 ? events[lastValidLayerIdx - 1].time_sec : prevEvent.time_sec;
    const hasHoldStep =
      holdLanes.size > 0 || event.pressedNotes.some((n) => n.kind === "hold");
    const nextLayer = new Map();

    for (const [prevKey, prevEntry] of prevLayer.entries()) {
      const prevSt = prevEntry.st;
      const prevLSet = new Set(prevSt.leftPanels);
      const prevRSet = new Set(prevSt.rightPanels);

      for (const [lReq, rReq] of splits) {
        let holdSw = false;
        for (const h of holdLanes) {
          if (prevLSet.has(h) && !lReq.includes(h)) { holdSw = true; break; }
          if (prevRSet.has(h) && !rReq.includes(h)) { holdSw = true; break; }
        }
        const pL = lReq.filter((p) => pressedLanes.has(p));
        const pR = rReq.filter((p) => pressedLanes.has(p));
        const moved = pL.length && pR.length ? "BOTH" : pL.length ? "L" : pR.length ? "R" : "NONE";

        let earlyHoldRelPen = 0;
        if (pL.length > 0 && pL.some((p) => !prevLSet.has(p))) {
          let maxEnd = -Infinity;
          for (const p of prevSt.leftPanels) {
            const he = prevHoldEnds.get(p);
            if (he != null && he > maxEnd) maxEnd = he;
          }
          if (maxEnd > -Infinity) {
            const gapL = event.time_sec - maxEnd;
            if (gapL < 0.08) {
              earlyHoldRelPen += 9.0 * (1.0 - Math.max(0, gapL) / 0.08);
            }
          }
        }
        if (pR.length > 0 && pR.some((p) => !prevRSet.has(p))) {
          let maxEnd = -Infinity;
          for (const p of prevSt.rightPanels) {
            const he = prevHoldEnds.get(p);
            if (he != null && he > maxEnd) maxEnd = he;
          }
          if (maxEnd > -Infinity) {
            const gapR = event.time_sec - maxEnd;
            if (gapR < 0.08) {
              earlyHoldRelPen += 9.0 * (1.0 - Math.max(0, gapR) / 0.08);
            }
          }
        }

        const reqAll = new Set([...pressedLanes, ...holdLanes]);
        const blk = isCoop ? otherOccupied[idx] : null;
        const oComs = isCoop ? otherCentroids[idx] : null;
        const lOpts = lReq.length ? [[lReq, false]] : idleOptions(prevSt.leftPanels, rReq, chart.mode, blk);
        const rOpts = rReq.length ? [[rReq, false]] : idleOptions(prevSt.rightPanels, lReq, chart.mode, blk);

        const splitNReq = new Set([...lReq, ...rReq]).size;
        for (const [lPan, fsL] of lOpts) {
          for (const [rPan, fsR] of rOpts) {
            if (!panelsDisjoint(lPan, rPan)) continue;
            const footswitched = fsL || fsR;
            const coopPen = isCoop ? coopStatePenalty(lPan, rPan, reqAll, blk, oComs) : 0;
            for (const [facing, pc] of validFacingsFor(lPan, rPan, splitNReq)) {
              let holdBackPen = 0;
              if (hasHoldStep) {
                if (Math.abs(facing) >= 135) {
                  holdBackPen = 5.5;
                } else if (Math.abs(facing) >= 75 && Math.abs(facing) <= 120) {
                  const lpC = footCentroid(lPan);
                  const rpC = footCentroid(rPan);
                  if (rpC[0] - lpC[0] < -0.25) holdBackPen = 4.2 * weights.twist;
                }
              }
              let holdBracketPen = 0;
              if (holdLanes.size > 0) {
                const lHasHold = lPan.length === 2 && lPan.some((p) => holdLanes.has(p));
                const rHasHold = rPan.length === 2 && rPan.some((p) => holdLanes.has(p));
                if (lHasHold || rHasHold) {
                  if (splitNReq <= 2) holdBracketPen = weights.bracket * 1.4;
                  else if (splitNReq === 3) holdBracketPen = 6.5;
                }
              }
              const baseRelL = prevSt.leftPanels.some((p) => prevPressedLanes.has(p))
                ? prevEvent.time_sec
                : prevPrevTime;
              const baseRelR = prevSt.rightPanels.some((p) => prevPressedLanes.has(p))
                ? prevEvent.time_sec
                : prevPrevTime;
              let relL = baseRelL;
              for (const p of prevSt.leftPanels) relL = Math.max(relL, prevHoldEnds.get(p) ?? baseRelL);
              let relR = baseRelR;
              for (const p of prevSt.rightPanels) relR = Math.max(relR, prevHoldEnds.get(p) ?? baseRelR);
              const dtAvailL = Math.max(0.04, event.time_sec - Math.min(event.time_sec, relL));
              const dtAvailR = Math.max(0.04, event.time_sec - Math.min(event.time_sec, relR));

              const delta = shortestAngleDiff(prevSt.facing, facing);
              const nextRotDir = delta > 0 ? 1 : delta < 0 ? -1 : Math.abs(facing) >= 90 ? prevSt.rotDir : 0;
              const curSt = { leftPanels: lPan, rightPanels: rPan, facing, lastMoved: moved, rotDir: nextRotDir };
              const tc = transitionCost(
                prevSt,
                curSt,
                pL,
                pR,
                dt,
                dtAvailL,
                dtAvailR,
                weights,
                holdSw,
                footswitched
              );
              const total = prevEntry.cost + pc + holdBackPen + holdBracketPen + earlyHoldRelPen + coopPen + tc;
              const k = stateKey(curSt);
              const ex = nextLayer.get(k);
              if (!ex || total < ex.cost) {
                nextLayer.set(k, { st: curSt, cost: total, prevKey, holdSw });
              }
            }
          }
        }
      }
    }

    if (nextLayer.size === 0) {
      unresolvedIndices.add(idx);
      dpLayers.push(new Map());
      continue;
    }

    if (nextLayer.size > beamWidth) {
      const trimmed = new Map(
        Array.from(nextLayer.entries())
          .sort((a, b) => a[1].cost - b[1].cost)
          .slice(0, beamWidth)
      );
      dpLayers.push(trimmed);
    } else {
      dpLayers.push(nextLayer);
    }
    lastValidLayerIdx = idx;
  }

  // Backtrack optimal path
  const chosenStates = new Map();
  if (lastValidLayerIdx !== null) {
    const finalLayer = dpLayers[lastValidLayerIdx];
    let bestKey = null;
    let bestCost = Infinity;
    for (const [k, entry] of finalLayer.entries()) {
      if (entry.cost < bestCost) {
        bestCost = entry.cost;
        bestKey = k;
      }
    }
    const validIndices = [];
    for (let i = 0; i < events.length; i++) {
      if (!unresolvedIndices.has(i)) validIndices.push(i);
    }
    let pos = validIndices.length - 1;
    let curKey = bestKey;
    while (pos >= 0 && curKey !== null) {
      const layerI = validIndices[pos];
      const entry = dpLayers[layerI].get(curKey);
      chosenStates.set(layerI, { st: entry.st, holdSw: entry.holdSw });
      curKey = entry.prevKey;
      pos--;
    }
  }

  // Build steps + summary
  const steps = [];
  const summary = {
    total_steps: events.length,
    twist_count: 0,
    spin_count: 0,
    back_180_count: 0,
    bracket_count: 0,
    double_step_count: 0,
    low_confidence_count: chart.notes.filter((n) => n.confidence < LOW_CONFIDENCE_THRESHOLD).length,
    unresolved_count: 0,
  };

  let prevValidSt = null;
  let prevValidTime = null;
  let cumYaw = 0;
  let spinAccum = 0;

  for (let idx = 0; idx < events.length; idx++) {
    const event = events[idx];
    const chosen = chosenStates.get(idx);
    if (!chosen) {
      summary.unresolved_count++;
      steps.push({
        step_index: idx,
        time_sec: event.time_sec,
        assignments: {},
        left_panels: prevValidSt ? [...prevValidSt.leftPanels] : [0],
        right_panels: prevValidSt ? [...prevValidSt.rightPanels] : [4],
        left_toe_lane: null,
        left_heel_lane: null,
        right_toe_lane: null,
        right_heel_lane: null,
        facing_deg: prevValidSt ? prevValidSt.facing : 0,
        cumulative_yaw_deg: Number(cumYaw.toFixed(1)),
        tags: ["UNRESOLVED"],
      });
      continue;
    }

    const { st, holdSw } = chosen;
    const tags = [];

    if (prevValidSt) {
      const delta = shortestAngleDiff(prevValidSt.facing, st.facing);
      cumYaw += delta;
      if (delta !== 0) {
        if (spinAccum === 0 || (spinAccum > 0 && delta > 0) || (spinAccum < 0 && delta < 0)) {
          spinAccum += delta;
        } else {
          spinAccum = delta;
        }
        if (Math.abs(spinAccum) >= 315) {
          tags.push("SPIN_360");
          summary.spin_count++;
          spinAccum = 0;
        }
      } else if (st.facing === 0) {
        spinAccum = 0;
      }

      const dt = event.time_sec - prevValidTime;
      if ((st.lastMoved === "L" || st.lastMoved === "R") && st.lastMoved === prevValidSt.lastMoved && dt < 0.45) {
        tags.push("DOUBLE_STEP");
        summary.double_step_count++;
      }
    }

    if (Math.abs(st.facing) >= 165) {
      tags.push("BACK_180");
      summary.back_180_count++;
    } else if (Math.abs(st.facing) >= 75 && Math.abs(st.facing) < 165) {
      tags.push("TWIST");
      summary.twist_count++;
    }
    if (holdSw) tags.push("HOLD_SWITCH");

    let lToe = null;
    let lHeel = null;
    let rToe = null;
    let rHeel = null;

    if (st.leftPanels.length === 2) {
      const res = classifyBracketToeHeel(st.leftPanels[0], st.leftPanels[1], st.facing, "L");
      lToe = res.toe;
      lHeel = res.heel;
    }
    if (st.rightPanels.length === 2) {
      const res = classifyBracketToeHeel(st.rightPanels[0], st.rightPanels[1], st.facing, "R");
      rToe = res.toe;
      rHeel = res.heel;
    }
    if (st.leftPanels.length === 2 || st.rightPanels.length === 2) {
      tags.push("BRACKET");
      summary.bracket_count++;
    }

    const assignments = {};
    const lSet = new Set(st.leftPanels);
    const partFor = (foot, lane) => {
      if (foot === "L" && st.leftPanels.length === 2) return lane === lToe ? "toe" : "heel";
      if (foot === "R" && st.rightPanels.length === 2) return lane === rToe ? "toe" : "heel";
      return "full";
    };

    for (const note of event.pressedNotes) {
      const foot = lSet.has(note.lane) ? "L" : "R";
      assignments[note.id] = {
        foot,
        part: partFor(foot, note.lane),
        lane: note.lane,
        is_hold_continuation: false,
      };
    }
    const rSet = new Set(st.rightPanels);
    for (const note of event.activeHoldNotes) {
      let foot;
      if (lSet.has(note.lane)) foot = "L";
      else if (rSet.has(note.lane)) foot = "R";
      else continue;
      assignments[note.id] = {
        foot,
        part: partFor(foot, note.lane),
        lane: note.lane,
        is_hold_continuation: true,
      };
    }

    steps.push({
      step_index: idx,
      time_sec: event.time_sec,
      assignments,
      left_panels: [...st.leftPanels],
      right_panels: [...st.rightPanels],
      left_part: st.leftPanels.length === 2 ? "bracket" : "full",
      right_part: st.rightPanels.length === 2 ? "bracket" : "full",
      left_toe_lane: lToe,
      left_heel_lane: lHeel,
      right_toe_lane: rToe,
      right_heel_lane: rHeel,
      facing_deg: st.facing,
      cumulative_yaw_deg: Number(cumYaw.toFixed(1)),
      tags,
    });

    prevValidSt = st;
    prevValidTime = event.time_sec;
  }

  if (resolvedStyle.heel_toe && steps.length > 0) {
    assignHeelToeMinMovement(steps, isCoop);
  }

  return { playfield_id: chart.playfield_id, style: resolvedStyle, steps, summary };
}

const PANEL_SENSOR_RADIUS = 0.32;
const SHOE_HALF_REACH = 0.30;

function projectToPanelMinkowski(tx, ty, px, py, facingDeg) {
  const rad = (facingDeg * Math.PI) / 180;
  const fx = Math.sin(rad);
  const fy = Math.cos(rad);
  const r = PANEL_SENSOR_RADIUS;
  const d = SHOE_HALF_REACH;
  let bestX = px;
  let bestY = py;
  let bestD2 = Infinity;
  const samples = [-d, -d * 0.5, 0, d * 0.5, d];
  for (let k = 0; k < samples.length; k++) {
    const u = samples[k];
    const cx = Math.max(px - r, Math.min(px + r, tx + u * fx));
    const cy = Math.max(py - r, Math.min(py + r, ty + u * fy));
    const sx = cx - u * fx;
    const sy = cy - u * fy;
    const d2 = (sx - tx) * (sx - tx) + (sy - ty) * (sy - ty);
    if (d2 < bestD2) {
      bestD2 = d2;
      bestX = sx;
      bestY = sy;
    }
  }
  return [bestX, bestY];
}

function samePanelList(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function assignHeelToeMinMovement(steps, coopMode = false) {
  const n = steps.length;
  if (n === 0) return;

  const anchorW = coopMode ? 0.45 : 0.05;
  const maxPull = coopMode ? 1.2 : 3.5;
  const pullNum = coopMode ? 0.22 : 0.35;

  const segs = { L: [], R: [] };
  const stepToSeg = { L: new Int32Array(n), R: new Int32Array(n) };
  const segPos = { L: [], R: [] };

  for (const side of ["L", "R"]) {
    let i = 0;
    while (i < n) {
      const panels = side === "L" ? steps[i].left_panels : steps[i].right_panels;
      let j = i + 1;
      while (j < n) {
        const nxt = side === "L" ? steps[j].left_panels : steps[j].right_panels;
        if (!samePanelList(nxt, panels)) break;
        j++;
      }
      const sIdx = segs[side].length;
      segs[side].push({ i0: i, i1: j, panels, facing: steps[i].facing_deg });
      for (let k = i; k < j; k++) stepToSeg[side][k] = sIdx;
      segPos[side].push(panels.length > 0 ? footCentroid(panels) : [0, 0]);
      i = j;
    }
  }

  for (let iter = 0; iter < 24; iter++) {
    for (const side of ["L", "R"]) {
      const sList = segs[side];
      const pList = segPos[side];
      const m = sList.length;
      for (let sIdx = 0; sIdx < m; sIdx++) {
        const { i0, i1, panels, facing } = sList[sIdx];
        if (panels.length !== 1) {
          pList[sIdx] = panels.length > 0 ? footCentroid(panels) : [0, 0];
          continue;
        }
        const [px, py] = PANEL_COORDS[panels[0]];
        let wx = anchorW * px;
        let wy = anchorW * py;
        let wSum = anchorW;
        if (sIdx > 0) {
          const dt = Math.max(0.06, steps[i0].time_sec - steps[i0 - 1].time_sec);
          const w = Math.min(maxPull, pullNum / dt);
          wx += w * pList[sIdx - 1][0];
          wy += w * pList[sIdx - 1][1];
          wSum += w;
        }
        if (sIdx + 1 < m) {
          const dt = Math.max(0.06, steps[i1].time_sec - steps[i1 - 1].time_sec);
          const w = Math.min(maxPull, pullNum / dt);
          wx += w * pList[sIdx + 1][0];
          wy += w * pList[sIdx + 1][1];
          wSum += w;
        }
        pList[sIdx] = projectToPanelMinkowski(wx / wSum, wy / wSum, px, py, facing);
      }
    }

    const minSep = 0.56;
    for (let i = 0; i < n; i++) {
      const ls = stepToSeg.L[i];
      const rs = stepToSeg.R[i];
      const [lx, ly] = segPos.L[ls];
      const [rx, ry] = segPos.R[rs];
      const dx = rx - lx;
      const dy = ry - ly;
      const dist = Math.hypot(dx, dy);
      if (dist > 1e-4 && dist < minSep) {
        const push = (minSep - dist) * 0.5;
        const ux = dx / dist;
        const uy = dy / dist;
        const lSeg = segs.L[ls];
        const rSeg = segs.R[rs];
        if (lSeg.panels.length === 1) {
          const [px, py] = PANEL_COORDS[lSeg.panels[0]];
          segPos.L[ls] = projectToPanelMinkowski(lx - push * ux, ly - push * uy, px, py, lSeg.facing);
        }
        if (rSeg.panels.length === 1) {
          const [px, py] = PANEL_COORDS[rSeg.panels[0]];
          segPos.R[rs] = projectToPanelMinkowski(rx + push * ux, ry + push * uy, px, py, rSeg.facing);
        }
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const st = steps[i];
    const rad = (st.facing_deg * Math.PI) / 180;
    const fx = Math.sin(rad);
    const fy = Math.cos(rad);
    for (const side of ["L", "R"]) {
      const panels = side === "L" ? st.left_panels : st.right_panels;
      const [sx, sy] = segPos[side][stepToSeg[side][i]];
      const posOut = [Number(sx.toFixed(3)), Number(sy.toFixed(3))];
      let part = "full";
      if (panels.length >= 2) {
        part = "bracket";
      } else if (panels.length === 1) {
        const [px, py] = PANEL_COORDS[panels[0]];
        const proj = (px - sx) * fx + (py - sy) * fy;
        if (proj > 0.14) part = "toe";
        else if (proj < -0.14) part = "heel";
      }
      if (side === "L") {
        st.left_pos = posOut;
        st.left_part = part;
      } else {
        st.right_pos = posOut;
        st.right_part = part;
      }
      for (const asn of Object.values(st.assignments)) {
        if (asn.foot === side && panels.length === 1) {
          asn.part = part;
        }
      }
    }
  }
}

export function resolveCoopSpacing(plans, heelToe = true) {
  const pids = Object.keys(plans || {}).sort();
  if (pids.length < 2) return;
  const pidRank = {};
  pids.forEach((pid, idx) => { pidRank[pid] = idx; });

  const segs = {};
  const stepToSeg = {};
  const segPos = {};
  const stepTimes = {};
  const allSegs = [];

  for (const pid of pids) {
    const steps = plans[pid].steps || [];
    const n = steps.length;
    stepTimes[pid] = steps.map((s) => s.time_sec);
    for (const side of ["L", "R"]) {
      const key = `${pid}:${side}`;
      const sList = [];
      const sMap = new Int32Array(n);
      const pList = [];
      let i = 0;
      while (i < n) {
        const panels = side === "L" ? steps[i].left_panels : steps[i].right_panels;
        let j = i + 1;
        while (j < n) {
          const nxt = side === "L" ? steps[j].left_panels : steps[j].right_panels;
          if (!samePanelList(nxt, panels)) break;
          j++;
        }
        const tStart = steps[i].time_sec - 0.16;
        const tEnd = (j < n ? steps[j].time_sec : steps[n - 1].time_sec + 0.45) + 0.16;
        const sIdx = sList.length;
        const facing = steps[i].facing_deg;
        const seg = { i0: i, i1: j, tStart, tEnd, panels, facing };
        sList.push(seg);
        for (let k = i; k < j; k++) sMap[k] = sIdx;
        pList.push(panels.length > 0 ? footCentroid(panels) : [0, 0]);
        allSegs.push({ pid, side, idx: sIdx, tStart, tEnd, panels, facing });
        i = j;
      }
      segs[key] = sList;
      stepToSeg[key] = sMap;
      segPos[key] = pList;
    }
  }

  const crossPairs = [];
  for (let aI = 0; aI < allSegs.length; aI++) {
    const a = allSegs[aI];
    if (a.panels.length !== 1) continue;
    for (let bI = aI + 1; bI < allSegs.length; bI++) {
      const b = allSegs[bI];
      if (a.pid === b.pid || b.panels.length !== 1) continue;
      if (a.tEnd < b.tStart || b.tEnd < a.tStart) continue;
      crossPairs.push([a, b]);
    }
  }

  const minIntraSep = 0.56;
  const minCrossFootSep = 1.25;
  const minBodySep = 2.15;

  // Precompute active partner segment links per step once before iterating
  const bodyLinks = [];
  for (const pidA of pids) {
    const stepsA = plans[pidA].steps || [];
    const kLa = `${pidA}:L`;
    const kRa = `${pidA}:R`;
    for (let i = 0; i < stepsA.length; i++) {
      const t = stepsA[i].time_sec;
      const links = [];
      for (const pidB of pids) {
        if (pidB === pidA) continue;
        const ts = stepTimes[pidB];
        if (!ts.length) continue;
        let lo = 0;
        let hi = ts.length;
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (ts[mid] <= t + 0.015) lo = mid + 1;
          else hi = mid;
        }
        const pos = lo - 1;
        if (pos < 0 || Math.abs(t - ts[pos]) > 1.5) continue;
        links.push([
          `${pidB}:L`,
          stepToSeg[`${pidB}:L`][pos],
          `${pidB}:R`,
          stepToSeg[`${pidB}:R`][pos],
          pidB,
        ]);
      }
      if (links.length > 0) {
        bodyLinks.push([pidA, kLa, stepToSeg[kLa][i], kRa, stepToSeg[kRa][i], links]);
      }
    }
  }

  for (let iter = 0; iter < 14; iter++) {
    for (const pid of pids) {
      const steps = plans[pid].steps || [];
      for (const side of ["L", "R"]) {
        const key = `${pid}:${side}`;
        const sList = segs[key];
        const pList = segPos[key];
        const m = sList.length;
        for (let sIdx = 0; sIdx < m; sIdx++) {
          const { i0, i1, panels, facing } = sList[sIdx];
          if (panels.length !== 1) {
            pList[sIdx] = panels.length > 0 ? footCentroid(panels) : [0, 0];
            continue;
          }
          const [px, py] = PANEL_COORDS[panels[0]];
          if (!heelToe) {
            pList[sIdx] = [px, py];
            continue;
          }
          let wx = 0.45 * px;
          let wy = 0.45 * py;
          let wSum = 0.45;
          if (sIdx > 0) {
            const dt = Math.max(0.06, steps[i0].time_sec - steps[i0 - 1].time_sec);
            const w = Math.min(1.2, 0.22 / dt);
            wx += w * pList[sIdx - 1][0];
            wy += w * pList[sIdx - 1][1];
            wSum += w;
          }
          if (sIdx + 1 < m) {
            const dt = Math.max(0.06, steps[i1].time_sec - steps[i1 - 1].time_sec);
            const w = Math.min(1.2, 0.22 / dt);
            wx += w * pList[sIdx + 1][0];
            wy += w * pList[sIdx + 1][1];
            wSum += w;
          }
          pList[sIdx] = projectToPanelMinkowski(wx / wSum, wy / wSum, px, py, facing);
        }
      }
    }

    for (const pid of pids) {
      const n = (plans[pid].steps || []).length;
      const kL = `${pid}:L`;
      const kR = `${pid}:R`;
      for (let i = 0; i < n; i++) {
        const ls = stepToSeg[kL][i];
        const rs = stepToSeg[kR][i];
        const [lx, ly] = segPos[kL][ls];
        const [rx, ry] = segPos[kR][rs];
        const dx = rx - lx;
        const dy = ry - ly;
        const dist = Math.hypot(dx, dy);
        if (dist > 1e-4 && dist < minIntraSep) {
          const push = (minIntraSep - dist) * 0.5;
          const ux = dx / dist;
          const uy = dy / dist;
          const lSeg = segs[kL][ls];
          const rSeg = segs[kR][rs];
          if (lSeg.panels.length === 1) {
            const [px, py] = PANEL_COORDS[lSeg.panels[0]];
            segPos[kL][ls] = projectToPanelMinkowski(lx - push * ux, ly - push * uy, px, py, lSeg.facing);
          }
          if (rSeg.panels.length === 1) {
            const [px, py] = PANEL_COORDS[rSeg.panels[0]];
            segPos[kR][rs] = projectToPanelMinkowski(rx + push * ux, ry + push * uy, px, py, rSeg.facing);
          }
        }
      }
    }

    for (let p = 0; p < crossPairs.length; p++) {
      const [a, b] = crossPairs[p];
      const ka = `${a.pid}:${a.side}`;
      const kb = `${b.pid}:${b.side}`;
      const [ax, ay] = segPos[ka][a.idx];
      const [bx, by] = segPos[kb][b.idx];
      const dx = bx - ax;
      const dy = by - ay;
      const dist = Math.hypot(dx, dy);
      if (dist < minCrossFootSep) {
        let ux;
        let uy;
        if (dist > 1e-4) {
          ux = dx / dist;
          uy = dy / dist;
        } else {
          ux = pidRank[a.pid] < pidRank[b.pid] ? 1.0 : -1.0;
          uy = 0.0;
        }
        const push = (minCrossFootSep - dist) * 0.55;
        const [pxa, pya] = PANEL_COORDS[a.panels[0]];
        const [pxb, pyb] = PANEL_COORDS[b.panels[0]];
        segPos[ka][a.idx] = projectToPanelMinkowski(ax - push * ux, ay - push * uy, pxa, pya, a.facing);
        segPos[kb][b.idx] = projectToPanelMinkowski(bx + push * ux, by + push * uy, pxb, pyb, b.facing);
      }
    }

    for (let b = 0; b < bodyLinks.length; b++) {
      const [pidA, kLa, lsA, kRa, rsA, links] = bodyLinks[b];
      const [lax, lay] = segPos[kLa][lsA];
      const [rax, ray] = segPos[kRa][rsA];
      const comAx = (lax + rax) * 0.5;
      const comAy = (lay + ray) * 0.5;
      for (let j = 0; j < links.length; j++) {
        const [kLb, lsB, kRb, rsB, pidB] = links[j];
        const [lbx, lby] = segPos[kLb][lsB];
        const [rbx, rby] = segPos[kRb][rsB];
        const comBx = (lbx + rbx) * 0.5;
        const comBy = (lby + rby) * 0.5;
        const dx = comAx - comBx;
        const dy = comAy - comBy;
        const dist = Math.hypot(dx, dy);
        if (dist < minBodySep) {
          const ux = dist > 1e-4 ? dx / dist : pidRank[pidA] < pidRank[pidB] ? -1.0 : 1.0;
          const uy = dist > 1e-4 ? dy / dist : 0.0;
          const push = Math.min(0.22, (minBodySep - dist) * 0.25);
          const lSeg = segs[kLa][lsA];
          const rSeg = segs[kRa][rsA];
          if (lSeg.panels.length === 1) {
            const [px, py] = PANEL_COORDS[lSeg.panels[0]];
            segPos[kLa][lsA] = projectToPanelMinkowski(lax + push * ux, lay + push * uy, px, py, lSeg.facing);
          }
          if (rSeg.panels.length === 1) {
            const [px, py] = PANEL_COORDS[rSeg.panels[0]];
            segPos[kRa][rsA] = projectToPanelMinkowski(rax + push * ux, ray + push * uy, px, py, rSeg.facing);
          }
        }
      }
    }
  }

  for (const pid of pids) {
    const steps = plans[pid].steps || [];
    for (let i = 0; i < steps.length; i++) {
      const st = steps[i];
      const rad = (st.facing_deg * Math.PI) / 180;
      const fx = Math.sin(rad);
      const fy = Math.cos(rad);
      for (const side of ["L", "R"]) {
        const key = `${pid}:${side}`;
        const panels = side === "L" ? st.left_panels : st.right_panels;
        const [sx, sy] = segPos[key][stepToSeg[key][i]];
        const posOut = [Number(sx.toFixed(3)), Number(sy.toFixed(3))];
        let part = "full";
        if (panels.length >= 2) {
          part = "bracket";
        } else if (panels.length === 1) {
          const [px, py] = PANEL_COORDS[panels[0]];
          const proj = (px - sx) * fx + (py - sy) * fy;
          if (proj > 0.14) part = "toe";
          else if (proj < -0.14) part = "heel";
        }
        if (side === "L") {
          st.left_pos = posOut;
          st.left_part = part;
        } else {
          st.right_pos = posOut;
          st.right_part = part;
        }
        for (const asn of Object.values(st.assignments)) {
          if (asn.foot === side && panels.length === 1) {
            asn.part = part;
          }
        }
      }
    }
  }
}
