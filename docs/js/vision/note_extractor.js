import { t } from "../i18n.js";
import { laneColorClass } from "./color_masks.js";

const EVAL_FPS = 50.0; // Output 1D hit-signal grid (20ms bins + parabolic sub-frame refinement)
const CHORD_ALIGN_SEC = 0.022;
const CHORD_ALIGN_MIX_SEC = 0.032;
const CHORD_ALIGN_BOTTOM_SEC = 0.038;

function percentileSorted(sorted, q) {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(sorted.length * q)));
  return sorted[idx];
}

function medianFilter1D(arr, k) {
  const n = arr.length;
  const out = new Float32Array(n);
  const half = k >> 1;
  const win = [];
  for (let i = 0; i < n; i++) {
    win.length = 0;
    for (let j = Math.max(0, i - half); j <= Math.min(n - 1, i + half); j++) win.push(arr[j]);
    win.sort((a, b) => a - b);
    out[i] = win[win.length >> 1];
  }
  return out;
}

/**
 * Extract raw per-captured-frame lane strips WITHOUT temporal linear interpolation
 * (eliminates ghosting/smearing on fast scrolling arrows at 2x tab-capture frame rates!).
 */
const COLOR_CHANNEL_CLASS = { blue: 1, red: 2, yellow: 3 };

function extractRawPlayfieldStrips(packedFrames, width, height, pf) {
  const nRaw = packedFrames.length;
  const nLanes = pf.lane_x.length;
  const y0 = Math.max(0, Math.round(pf.receptor_y * height));
  const y1 = Math.min(height, Math.max(y0 + 16, Math.round(pf.scan_y_bottom * height)));
  const stripH = y1 - y0;
  const fixedCls = pf.color_channel ? COLOR_CHANNEL_CLASS[pf.color_channel] || 0 : 0;
  const halfW = Math.max(1, Math.round(pf.lane_width * width * (fixedCls ? 0.40 : 0.32)));

  const laneRanges = pf.lane_x.map((lx, k) => {
    const cx = Math.round(lx * width);
    return {
      x0: Math.max(0, cx - halfW),
      x1: Math.min(width - 1, cx + halfW),
      cls: fixedCls || laneColorClass(k),
    };
  });

  const strips = Array.from({ length: nLanes }, () => new Float32Array(nRaw * stripH));
  for (let f = 0; f < nRaw; f++) {
    const fr = packedFrames[f];
    const baseOut = f * stripH;
    for (let k = 0; k < nLanes; k++) {
      const { x0, x1, cls } = laneRanges[k];
      const dst = strips[k];
      for (let r = 0; r < stripH; r++) {
        const rowOff = (y0 + r) * width;
        let top1 = 0;
        let top2 = 0;
        for (let x = x0; x <= x1; x++) {
          const v = fr[rowOff + x];
          if (v !== 0 && (v >> 6) === cls) {
            const val = (v & 63) / 63.0;
            if (val >= top1) {
              top2 = top1;
              top1 = val;
            } else if (val > top2) {
              top2 = val;
            }
          }
        }
        dst[baseOut + r] = x1 > x0 ? 0.5 * (top1 + top2) : top1;
      }
    }
  }
  return { strips, nRaw, stripH };
}

/**
 * Direct timestamp-aware velocity estimation in strip-rows/sec (zero temporal interpolation!).
 * Pairs each captured frame f with a later frame g where dt = t[g] - t[f] is ~0.07..0.13s,
 * computes upward spatial displacement dy via cross-correlation, and yields dy / dt.
 */
function estimateScrollVelocityDirect(strips, timestamps, nRaw, stripH, pf) {
  const spanY = Math.max(0.05, pf.scan_y_bottom - pf.receptor_y);
  const t0 = timestamps.length > 0 ? timestamps[0] : 0;
  const tEnd = timestamps.length > 0 ? timestamps[nRaw - 1] : 0;
  const nEval = Math.max(2, Math.floor((tEnd - t0) * EVAL_FPS) + 1);

  if (nRaw < 8 || tEnd - t0 < 0.3) {
    const defRowsPerSec = (stripH * 1.1) / spanY;
    const vPerEval = new Float32Array(nEval).fill(defRowsPerSec / EVAL_FPS);
    return {
      vPerEval,
      t0,
      nEval,
      segments: [
        {
          start_sec: Number(t0.toFixed(3)),
          end_sec: Number(tEnd.toFixed(3)),
          norm_vy_per_sec: 1.1,
        },
      ],
    };
  }

  const nLanes = strips.length;
  const arrowHNorm = pf.lane_width * (16.0 / 9.0) * 0.72;
  const arrowHRows = Math.max(4, Math.round((arrowHNorm / spanY) * stripH));
  const aboveShift = Math.max(3, Math.round(arrowHRows * 0.85));

  const yLo = Math.round(stripH * 0.14);
  const yHi = Math.round(stripH * 0.94);
  const hSub = Math.max(10, yHi - yLo);

  // Spatial leading+trailing edge before temporal onset suppresses stationary vertical hold-body flicker
  const fgPooled = new Float32Array(nRaw * hSub);
  const curEdge = new Float32Array(hSub);
  const prevEdge = new Float32Array(hSub);
  const fgRow = new Float32Array(hSub);
  const colSample = [];
  for (let k = 0; k < nLanes; k++) {
    const src = strips[k];
    const rowBg = new Float32Array(hSub);
    const stepT = Math.max(1, Math.floor(nRaw / 120));
    for (let r = 0; r < hSub; r++) {
      colSample.length = 0;
      for (let f = 0; f < nRaw; f += stepT) colSample.push(src[f * stripH + yLo + r]);
      colSample.sort((a, b) => a - b);
      rowBg[r] = percentileSorted(colSample, 0.15);
    }
    prevEdge.fill(0);
    for (let f = 0; f < nRaw; f++) {
      const oCur = f * stripH + yLo;
      for (let r = 0; r < hSub; r++) {
        fgRow[r] = Math.max(0, src[oCur + r] - rowBg[r]);
      }
      for (let r = 0; r < hSub; r++) {
        const ab = r >= aboveShift ? fgRow[r - aboveShift] : 0;
        const bl = r + aboveShift < hSub ? fgRow[r + aboveShift] : 0;
        const lead = Math.max(0, fgRow[r] - 0.75 * ab);
        const trail = Math.max(0, fgRow[r] - 0.75 * bl);
        curEdge[r] = lead > trail ? lead : trail;
      }
      if (f >= 1) {
        const oOut = f * hSub;
        for (let r = 0; r < hSub; r++) {
          const onset = curEdge[r] - prevEdge[r];
          if (onset > fgPooled[oOut + r]) fgPooled[oOut + r] = onset;
        }
      }
      prevEdge.set(curEdge);
    }
  }

  // Dual-lag frame pairs (g1 ~0.048s, g2 ~0.095s) suppress 2x/3x periodic stream aliasing
  const targetLag1Sec = 0.048;
  const targetLag2Sec = 0.095;
  const pairs = [];
  let g1Cursor = 1;
  let g2Cursor = 1;
  for (let f = 1; f < nRaw - 1; f++) {
    while (g1Cursor < nRaw - 1 && timestamps[g1Cursor] - timestamps[f] < targetLag1Sec) {
      g1Cursor++;
    }
    let bestG1 = g1Cursor;
    if (g1Cursor - 1 > f) {
      const d1 = Math.abs(timestamps[g1Cursor] - timestamps[f] - targetLag1Sec);
      const d0 = Math.abs(timestamps[g1Cursor - 1] - timestamps[f] - targetLag1Sec);
      if (d0 < d1) bestG1 = g1Cursor - 1;
    }
    const dt1 = timestamps[bestG1] - timestamps[f];
    const hasG1 = dt1 >= 0.025 && dt1 <= 0.085;

    while (g2Cursor < nRaw - 1 && timestamps[g2Cursor] - timestamps[f] < targetLag2Sec) {
      g2Cursor++;
    }
    let bestG2 = g2Cursor;
    if (g2Cursor - 1 > f) {
      const d1 = Math.abs(timestamps[g2Cursor] - timestamps[f] - targetLag2Sec);
      const d0 = Math.abs(timestamps[g2Cursor - 1] - timestamps[f] - targetLag2Sec);
      if (d0 < d1) bestG2 = g2Cursor - 1;
    }
    const dt2 = timestamps[bestG2] - timestamps[f];
    if (dt2 >= 0.060 && dt2 <= 0.150) {
      pairs.push({
        f,
        g1: hasG1 ? bestG1 : -1,
        dt1: hasG1 ? dt1 : 0,
        g2: bestG2,
        dt2,
        tMid: 0.5 * (timestamps[f] + timestamps[bestG2]),
      });
    }
  }

  // Group pairs into 0.45s sliding windows (hop 0.22s) and vote over velocity in rows/sec
  const winSec = 0.45;
  const hopSec = 0.22;
  // Reasonable PIU scroll speeds: 0.22..2.80 screen-heights/sec (covers deep slowdowns!)
  const minVNorm = 0.22;
  const maxVNorm = 2.80;
  const minRowsPerSec = (minVNorm / spanY) * stripH;
  const maxRowsPerSec = (maxVNorm / spanY) * stripH;

  const centersT = [];
  const velSamples = []; // rows/sec

  for (let wStart = t0; wStart < tEnd - 0.2; wStart += hopSec) {
    const wEnd = wStart + winSec;
    const wPairs = [];
    for (let i = 0; i < pairs.length; i++) {
      if (pairs[i].tMid >= wStart && pairs[i].tMid <= wEnd) wPairs.push(pairs[i]);
    }
    if (wPairs.length < 3) continue;

    // Quick energy check
    let energy = 0;
    for (const p of wPairs) {
      const o = p.f * hSub;
      for (let r = 0; r < hSub; r++) energy += fgPooled[o + r] * fgPooled[o + r];
    }
    if (energy < 0.12) continue;

    const nBins = 110;
    const stepV = (maxRowsPerSec - minRowsPerSec) / (nBins - 1);
    const scores = new Float32Array(nBins);
    let bestBin = 0;
    let bestCorr = -1;

    for (let b = 0; b < nBins; b++) {
      const vRps = minRowsPerSec + b * stepV;
      let dot2 = 0, aa2 = 0, bb2 = 0;
      let dot1 = 0, aa1 = 0, bb1 = 0;
      let used1 = 0;
      let ovSum = 0;
      let ovCnt = 0;
      for (let pi = 0; pi < wPairs.length; pi++) {
        const { f, g1, dt1, g2, dt2 } = wPairs[pi];
        const dy2 = Math.round(vRps * dt2);
        if (dy2 >= 2 && dy2 < hSub - 6) {
          const oA = f * hSub + dy2;
          const oB = g2 * hSub;
          const lim = hSub - dy2;
          for (let r = 0; r < lim; r++) {
            const va = fgPooled[oA + r];
            const vb = fgPooled[oB + r];
            dot2 += va * vb;
            aa2 += va * va;
            bb2 += vb * vb;
          }
          ovSum += Math.sqrt(lim / hSub);
          ovCnt++;
        }
        if (g1 >= 0) {
          const dy1 = Math.round(vRps * dt1);
          if (dy1 >= 1 && dy1 < hSub - 6) {
            const oA = f * hSub + dy1;
            const oB = g1 * hSub;
            const lim = hSub - dy1;
            for (let r = 0; r < lim; r++) {
              const va = fgPooled[oA + r];
              const vb = fgPooled[oB + r];
              dot1 += va * vb;
              aa1 += va * va;
              bb1 += vb * vb;
            }
            used1++;
          }
        }
      }
      if (ovCnt === 0) continue;
      const c2 = dot2 / (Math.sqrt(aa2 * bb2) + 1e-6);
      const ov = ovSum / ovCnt;
      const c =
        used1 > 0
          ? (0.65 * c2 + 0.35 * (dot1 / (Math.sqrt(aa1 * bb1) + 1e-6))) * ov
          : c2 * ov;
      scores[b] = c;
      if (c > bestCorr) {
        bestCorr = c;
        bestBin = b;
      }
    }

    if (bestCorr > 0.24) {
      let refinedBin = bestBin;
      if (bestBin > 0 && bestBin < nBins - 1) {
        const yl = scores[bestBin - 1];
        const yc = scores[bestBin];
        const yr = scores[bestBin + 1];
        const denom = yl - 2 * yc + yr;
        if (Math.abs(denom) > 1e-6) {
          refinedBin = bestBin + Math.max(-0.5, Math.min(0.5, (0.5 * (yl - yr)) / denom));
        }
      }
      centersT.push(0.5 * (wStart + wEnd));
      velSamples.push(minRowsPerSec + refinedBin * stepV);
    }
  }

  let vRpsEval;
  if (velSamples.length === 0) {
    vRpsEval = new Float32Array(nEval).fill((1.1 / spanY) * stripH);
  } else {
    let vs = new Float32Array(velSamples);
    if (vs.length >= 3) vs = medianFilter1D(vs, 3);
    const sorted = Array.from(vs).sort((a, b) => a - b);
    const vMed = sorted[sorted.length >> 1];
    const tol = Math.max(6.0, 0.12 * vMed);
    let maxRun = 0;
    let curRun = 0;
    const inliers = [];
    for (let i = 0; i < vs.length; i++) {
      if (Math.abs(vs[i] - vMed) > tol) {
        curRun++;
        if (curRun > maxRun) maxRun = curRun;
      } else {
        curRun = 0;
        inliers.push(vs[i]);
      }
    }
    inliers.sort((a, b) => a - b);
    const cleanMed = inliers.length > 0 ? inliers[inliers.length >> 1] : vMed;
    if (maxRun < 3 && vs.length >= 5) {
      vs.fill(cleanMed);
    } else {
      const jitterTol = Math.max(4.0, 0.06 * cleanMed);
      for (let i = 0; i < vs.length; i++) {
        if (Math.abs(vs[i] - cleanMed) <= jitterTol) vs[i] = cleanMed;
      }
    }

    vRpsEval = new Float32Array(nEval);
    let cIdx = 0;
    for (let k = 0; k < nEval; k++) {
      const tk = t0 + k / EVAL_FPS;
      while (cIdx < centersT.length - 1 && centersT[cIdx + 1] < tk) cIdx++;
      if (tk <= centersT[0]) {
        vRpsEval[k] = vs[0];
      } else if (tk >= centersT[centersT.length - 1]) {
        vRpsEval[k] = vs[vs.length - 1];
      } else {
        const tA = centersT[cIdx];
        const tB = centersT[cIdx + 1];
        const a = tB > tA ? (tk - tA) / (tB - tA) : 0;
        vRpsEval[k] = vs[cIdx] * (1 - a) + vs[cIdx + 1] * a;
      }
    }
  }

  // Convert rows/sec -> rows per EVAL_FPS tick & compress into ScrollSegments
  const vPerEval = new Float32Array(nEval);
  const scaleToNorm = spanY / stripH;
  for (let k = 0; k < nEval; k++) vPerEval[k] = vRpsEval[k] / EVAL_FPS;

  const segments = [];
  let segStart = 0;
  let segVal = vRpsEval[0] * scaleToNorm;
  for (let k = 1; k < nEval; k++) {
    const curV = vRpsEval[k] * scaleToNorm;
    if (Math.abs(curV - segVal) > Math.max(0.04, 0.10 * Math.max(segVal, 0.2))) {
      if (k - segStart >= Math.max(2, Math.round(EVAL_FPS * 0.15))) {
        let sum = 0;
        for (let i = segStart; i < k; i++) sum += vRpsEval[i] * scaleToNorm;
        segments.push({
          start_sec: Number((t0 + segStart / EVAL_FPS).toFixed(3)),
          end_sec: Number((t0 + k / EVAL_FPS).toFixed(3)),
          norm_vy_per_sec: Number((sum / (k - segStart)).toFixed(4)),
        });
        segStart = k;
        segVal = curV;
      }
    }
  }
  let tailSum = 0;
  for (let i = segStart; i < nEval; i++) tailSum += vRpsEval[i] * scaleToNorm;
  segments.push({
    start_sec: Number((t0 + segStart / EVAL_FPS).toFixed(3)),
    end_sec: Number((t0 + nEval / EVAL_FPS).toFixed(3)),
    norm_vy_per_sec: Number((tailSum / Math.max(1, nEval - segStart)).toFixed(4)),
  });

  return { vPerEval, t0, nEval, segments };
}

function findPeaks1D(signal, minHeight, minProminence, minDist) {
  const n = signal.length;
  const raw = [];
  for (let i = 1; i < n - 1; i++) {
    const v = signal[i];
    if (v >= minHeight && v >= signal[i - 1] && v > signal[i + 1]) {
      const rad = Math.max(4, minDist * 3);
      let leftMin = v;
      for (let j = i - 1; j >= Math.max(0, i - rad); j--) {
        if (signal[j] < leftMin) leftMin = signal[j];
        if (signal[j] > v) break;
      }
      let rightMin = v;
      for (let j = i + 1; j <= Math.min(n - 1, i + rad); j++) {
        if (signal[j] < rightMin) rightMin = signal[j];
        if (signal[j] > v) break;
      }
      const prom = v - Math.max(leftMin, rightMin);
      if (prom >= minProminence) raw.push({ idx: i, height: v, prom });
    }
  }
  raw.sort((a, b) => b.height - a.height);
  const kept = [];
  const blocked = new Uint8Array(n);
  for (const pk of raw) {
    if (blocked[pk.idx]) continue;
    kept.push(pk);
    for (let j = Math.max(0, pk.idx - minDist); j <= Math.min(n - 1, pk.idx + minDist); j++) {
      blocked[j] = 1;
    }
  }
  kept.sort((a, b) => a.idx - b.idx);
  return kept;
}

/**
 * Direct timestamp trajectory integration: projects every actual captured frame f
 * along exact scroll curve cumY(t_hit) - cumY(timestamps[f]) with zero ghosting!
 */
function extractLaneNotesDirect(rawLane, timestamps, nRaw, stripH, vPerEval, t0, nEval, pf, lane) {
  if (nRaw < 8 || nEval < 10) return [];
  const spanY = Math.max(0.05, pf.scan_y_bottom - pf.receptor_y);
  const arrowHNorm = pf.lane_width * (16.0 / 9.0) * 0.72;
  const arrowHRows = Math.max(4, Math.round((arrowHNorm / spanY) * stripH));

  // Subtract 18th-percentile static per-row background
  const rowFloor = new Float32Array(stripH);
  const stepF = Math.max(1, Math.floor(nRaw / 160));
  const col = [];
  for (let r = 0; r < stripH; r++) {
    col.length = 0;
    for (let f = 0; f < nRaw; f += stepF) col.push(rawLane[f * stripH + r]);
    col.sort((a, b) => a - b);
    rowFloor[r] = percentileSorted(col, 0.18);
  }

  const cleanColor = new Float32Array(nRaw * stripH);
  const headMap = new Float32Array(nRaw * stripH);
  const aboveShift = Math.max(3, Math.round(arrowHRows * 0.85));

  for (let f = 0; f < nRaw; f++) {
    const off = f * stripH;
    for (let r = 0; r < stripH; r++) {
      const fl = rowFloor[r];
      cleanColor[off + r] = Math.max(0, Math.min(1, (rawLane[off + r] - fl) / Math.max(0.25, 1.0 - fl)));
    }
    for (let r = 0; r < stripH; r++) {
      const ab = r >= aboveShift ? cleanColor[off + r - aboveShift] : 0;
      const lead = Math.max(0, cleanColor[off + r] - 0.75 * ab);
      headMap[off + r] = 0.35 * cleanColor[off + r] + 1.0 * lead;
    }
  }

  const rowWeights = new Float32Array(stripH).fill(1.0);
  const skipTop = Math.max(4, Math.round(arrowHRows * 1.1));
  for (let r = 0; r < Math.min(stripH, skipTop); r++) rowWeights[r] = 0;
  for (let r = skipTop; r < stripH; r++) {
    const yScreen = pf.receptor_y + (r / stripH) * spanY;
    if (yScreen >= 0.34 && yScreen <= 0.56) rowWeights[r] = 0.2;
  }

  // Cumulative upward scroll distance on the EVAL_FPS grid
  const cumY = new Float64Array(nEval);
  for (let k = 1; k < nEval; k++) cumY[k] = cumY[k - 1] + vPerEval[k - 1];

  const sampleCumY = (tSec) => {
    const kf = (tSec - t0) * EVAL_FPS;
    if (kf <= 0) return cumY[0];
    if (kf >= nEval - 1) return cumY[nEval - 1];
    const k0 = Math.floor(kf);
    const a = kf - k0;
    return cumY[k0] * (1 - a) + cumY[k0 + 1] * a;
  };

  // Precompute cumY at each captured frame timestamp
  const frameCumY = new Float64Array(nRaw);
  for (let f = 0; f < nRaw; f++) frameCumY[f] = sampleCumY(timestamps[f]);

  const vPos = Array.from(vPerEval).filter((v) => v > 0.1).sort((a, b) => a - b);
  const medianV = vPos.length ? Math.max(0.4, vPos[vPos.length >> 1]) : 2.0;
  const minV = vPos.length ? Math.max(0.25 * medianV, percentileSorted(vPos, 0.02)) : 0.5;
  const maxTravelSec = Math.min(4.5, Math.max(0.4, ((stripH / Math.max(0.25, minV)) * 1.35) / EVAL_FPS));

  const hitSig = new Float32Array(nEval);
  const bodySig = new Float32Array(nEval);
  const wAcc = new Float32Array(nEval);
  const lowerR = Math.max(skipTop + 6, Math.min(stripH - 10, Math.round(((0.58 - pf.receptor_y) / spanY) * stripH)));
  const lowerSig = new Float32Array(nEval);
  const lowerWAcc = new Float32Array(nEval);
  const lowerHit = new Float32Array(nEval);

  // For each actual captured frame f, scatter/accumulate into candidate future hit bins k
  for (let f = 0; f < nRaw; f++) {
    const tau = timestamps[f];
    const cyTau = frameCumY[f];
    const kMin = Math.max(0, Math.ceil((tau - t0) * EVAL_FPS));
    const kMax = Math.min(nEval - 1, Math.floor((tau + maxTravelSec - t0) * EVAL_FPS));
    const offF = f * stripH;

    for (let k = kMin; k <= kMax; k++) {
      const yr = Math.round(cumY[k] - cyTau);
      if (yr < skipTop) continue;
      if (yr >= stripH) break;
      const w = rowWeights[yr];
      if (w <= 0) continue;
      const cVal = cleanColor[offF + yr];
      hitSig[k] += headMap[offF + yr] * w;
      bodySig[k] += cVal * w;
      wAcc[k] += w;
      if (yr >= lowerR) {
        lowerSig[k] += cVal;
        lowerWAcc[k] += 1;
        if (cVal >= 0.18) lowerHit[k] += 1;
      }
    }
  }

  for (let k = 0; k < nEval; k++) {
    if (wAcc[k] > 1.2) {
      hitSig[k] /= wAcc[k];
      bodySig[k] /= wAcc[k];
    } else {
      hitSig[k] = 0;
      bodySig[k] = 0;
    }
  }

  // 3-tap smoothing
  const hitSmooth = new Float32Array(nEval);
  for (let k = 0; k < nEval; k++) {
    const a = k > 0 ? hitSig[k - 1] : hitSig[k];
    const b = hitSig[k];
    const c = k + 1 < nEval ? hitSig[k + 1] : hitSig[k];
    hitSmooth[k] = (a + b + c) / 3.0;
  }

  const sortedH = Array.from(hitSmooth).sort((a, b) => a - b);
  const noiseMed = sortedH[sortedH.length >> 1];
  const absDev = sortedH.map((v) => Math.abs(v - noiseMed)).sort((a, b) => a - b);
  const mad = absDev[absDev.length >> 1] + 1e-4;

  const minHeight = Math.max(0.16, noiseMed + 3.8 * mad);
  const minProm = Math.max(0.08, 2.4 * mad);
  const minDist = Math.max(3, Math.round(EVAL_FPS * 0.065));
  const rawPeaks = findPeaks1D(hitSmooth, minHeight, minProm, minDist);

  // Reject ghost peaks caused by localized receptor explosion halos or mid-screen PERFECT/COMBO flashes
  // that lack real upward scroll support in the lower playfield (y_screen >= 0.58).
  const validLowerMeans = [];
  const rawHeights = [];
  for (const pk of rawPeaks) {
    rawHeights.push(pk.height);
    if (lowerWAcc[pk.idx] >= 4) {
      validLowerMeans.push(lowerSig[pk.idx] / lowerWAcc[pk.idx]);
    }
  }
  const hasRef = validLowerMeans.length >= 4;
  let lanePeakRef = 0;
  let laneLowerRef = 0;
  if (hasRef) {
    rawHeights.sort((a, b) => a - b);
    validLowerMeans.sort((a, b) => a - b);
    lanePeakRef = percentileSorted(rawHeights, 0.75);
    laneLowerRef = percentileSorted(validLowerMeans, 0.75);
  }
  const peaks = rawPeaks.filter((pk) => {
    const lW = lowerWAcc[pk.idx];
    if (lW >= 4) {
      const lMean = lowerSig[pk.idx] / lW;
      const lFrac = lowerHit[pk.idx] / lW;
      if (lMean < 0.05 || lFrac < 0.08) return false;
      if (hasRef && pk.height < 0.34 * lanePeakRef && lMean < 0.32 * laneLowerRef) return false;
    }
    return true;
  });

  const validBodies = [];
  for (let k = 0; k < nEval; k++) if (wAcc[k] > 1.2) validBodies.push(bodySig[k]);
  validBodies.sort((a, b) => a - b);
  const bodyFloor = percentileSorted(validBodies, 0.25);
  const bodyThresh = Math.max(0.20, bodyFloor + 0.18);
  const hardBreakThresh = bodyFloor + 0.08;
  const tapFrames = Math.max(2.0, arrowHRows / Math.max(0.4, medianV));
  const minHoldFrames = Math.max(4, Math.round(tapFrames * 1.25));

  const notes = [];
  let activeHoldUntil = -1;

  for (let pI = 0; pI < peaks.length; pI++) {
    const pk = peaks[pI];
    const pkI = pk.idx;
    if (pkI <= activeHoldUntil) continue;

    let subPk = pkI;
    if (pkI >= 1 && pkI < nEval - 1) {
      const yl = hitSmooth[pkI - 1];
      const yc = hitSmooth[pkI];
      const yr = hitSmooth[pkI + 1];
      const denom = yl - 2 * yc + yr;
      if (Math.abs(denom) > 1e-6) {
        subPk += Math.max(-0.5, Math.min(0.5, (0.5 * (yl - yr)) / denom));
      }
    }

    const vHere = Math.max(0.25, vPerEval[pkI] > 0.15 ? vPerEval[pkI] : medianV);
    const centerOffset = -Math.min(EVAL_FPS * 0.035, (arrowHRows * 0.10) / vHere);
    const hitT = t0 + (subPk + centerOffset) / EVAL_FPS;

    let endIdx = pkI;
    let gapUsed = 0;
    for (let scanK = pkI + 1; scanK < nEval; scanK++) {
      const val = bodySig[scanK];
      if (val >= bodyThresh) {
        endIdx = scanK;
        gapUsed = 0;
      } else if (val < hardBreakThresh) {
        break;
      } else {
        gapUsed++;
        if (gapUsed > 2) break;
      }
    }

    const sustained = endIdx - pkI;
    const sustainedRows = cumY[endIdx] - cumY[pkI];
    const snr = (pk.height - noiseMed) / Math.max(0.05, mad * 4.0);
    const conf = Math.max(
      0.15,
      Math.min(0.99, 0.35 + 0.45 * Math.min(1, snr / 4.0) + 0.20 * Math.min(1, pk.prom / 0.3))
    );

    let hasBridgedTail = false;
    if (pI + 1 < peaks.length) {
      const npk = peaks[pI + 1].idx;
      if (npk > pkI && npk <= endIdx && cumY[npk] - cumY[pkI] >= arrowHRows * 0.85) {
        let valleyMin = Infinity;
        for (let f = pkI; f <= npk; f++) {
          if (bodySig[f] < valleyMin) valleyMin = bodySig[f];
        }
        if (valleyMin >= Math.max(0.14, bodyFloor + 0.11)) {
          hasBridgedTail = true;
        }
      }
    }

    const isHold =
      (sustainedRows >= arrowHRows * 1.50 && sustained >= 4) ||
      (hasBridgedTail && sustainedRows >= arrowHRows * 1.05 && sustained >= 3);

    if (isHold) {
      const vEnd = Math.max(0.25, vPerEval[endIdx] > 0.2 ? vPerEval[endIdx] : medianV);
      const localTapEnd = Math.max(2.0, arrowHRows / vEnd);
      const tailFrame = Math.max(pkI + 2, endIdx - Math.round(localTapEnd * 0.35));
      activeHoldUntil = endIdx + 1;
      notes.push({
        id: `tmp_${lane}_${pkI}`,
        lane,
        time_sec: Number(hitT.toFixed(4)),
        end_sec: Number((t0 + tailFrame / EVAL_FPS).toFixed(4)),
        kind: "hold",
        confidence: Number(conf.toFixed(3)),
        source: "auto",
      });
    } else {
      notes.push({
        id: `tmp_${lane}_${pkI}`,
        lane,
        time_sec: Number(hitT.toFixed(4)),
        end_sec: null,
        kind: "tap",
        confidence: Number(conf.toFixed(3)),
        source: "auto",
      });
    }
  }
  return notes;
}

function alignChordsAndNumber(notes) {
  if (notes.length === 0) return [];
  notes.sort((a, b) => a.time_sec - b.time_sec || a.lane - b.lane);

  const groups = [];
  for (const n of notes) {
    if (groups.length === 0) {
      groups.push([n]);
      continue;
    }
    const grp = groups[groups.length - 1];
    const dt = n.time_sec - grp[0].time_sec;
    const sameLane = grp.some((g) => g.lane === n.lane);
    const hasMix = grp.some((g) => g.kind !== n.kind);
    const isBottomLag =
      (n.lane % 5 === 0 || n.lane % 5 === 4) &&
      grp.some((g) => {
        const m = g.lane % 5;
        return m === 1 || m === 2 || m === 3;
      });
    const tol = isBottomLag ? CHORD_ALIGN_BOTTOM_SEC : (hasMix ? CHORD_ALIGN_MIX_SEC : CHORD_ALIGN_SEC);
    if (sameLane || dt > tol) {
      groups.push([n]);
    } else {
      grp.push(n);
    }
  }

  const aligned = [];
  let counter = 1;
  for (const grp of groups) {
    let wSum = 0;
    let tSum = 0;
    for (const n of grp) {
      wSum += n.confidence;
      tSum += n.time_sec * n.confidence;
    }
    const meanT = Number((tSum / Math.max(1e-6, wSum)).toFixed(4));
    grp.sort((a, b) => a.lane - b.lane);
    for (const n of grp) {
      aligned.push({
        ...n,
        id: `n_${String(counter).padStart(4, "0")}`,
        time_sec: meanT,
      });
      counter++;
    }
  }
  return aligned;
}

function quantizeNotes96th(notes, vPerEval = null, t0 = 0) {
  if (!notes || notes.length < 10) return notes;
  let svMask = null;
  if (vPerEval && vPerEval.length > 0) {
    const pos = [];
    for (let i = 0; i < vPerEval.length; i++) if (vPerEval[i] > 0.05) pos.push(vPerEval[i]);
    if (pos.length > 0) {
      pos.sort((a, b) => a - b);
      const vMain = pos[pos.length >> 1];
      const n = vPerEval.length;
      const rawSv = new Uint8Array(n);
      let anySv = false;
      for (let i = 0; i < n; i++) {
        if (Math.abs(vPerEval[i] - vMain) > 0.08 * vMain) {
          rawSv[i] = 1;
          anySv = true;
        }
      }
      if (anySv) {
        const pad = Math.max(1, Math.round(EVAL_FPS * 0.5));
        svMask = new Uint8Array(n);
        for (let i = 0; i < n; i++) {
          if (!rawSv[i]) continue;
          const lo = Math.max(0, i - pad);
          const hi = Math.min(n - 1, i + pad);
          for (let j = lo; j <= hi; j++) svMask[j] = 1;
        }
      }
    }
  }
  const inSv = (tVal) => {
    if (!svMask) return false;
    let idx = Math.round((tVal - t0) * EVAL_FPS);
    if (idx < 0) idx = 0;
    else if (idx >= svMask.length) idx = svMask.length - 1;
    return svMask[idx] === 1;
  };
  const times = notes.map((n) => n.time_sec).sort((a, b) => a - b);
  const ev = [];
  for (let i = 0; i < times.length; i++) {
    if (ev.length === 0 || times[i] - ev[ev.length - 1] > 0.022) ev.push(times[i]);
  }
  if (ev.length < 10) return notes;

  const evalBpm = (bpm) => {
    const k16 = (2 * Math.PI * bpm) / 15.0;
    const k8 = (2 * Math.PI * bpm) / 30.0;
    let c16 = 0, s16 = 0, c8 = 0, s8 = 0;
    for (let i = 0; i < ev.length; i++) {
      const t = ev[i];
      c16 += Math.cos(k16 * t);
      s16 += Math.sin(k16 * t);
      c8 += Math.cos(k8 * t);
      s8 += Math.sin(k8 * t);
    }
    const coh16 = Math.hypot(c16, s16) / ev.length;
    const coh8 = Math.hypot(c8, s8) / ev.length;
    return 0.75 * coh16 + 0.25 * coh8;
  };

  let bestBpm = 140.0;
  let bestCoh = -1;
  for (let b = 80.0; b <= 220.001; b += 0.2) {
    const prior = b >= 100.0 && b <= 200.0 ? 1.0 : 0.92;
    const sc = evalBpm(b) * prior;
    if (sc > bestCoh) {
      bestCoh = sc;
      bestBpm = b;
    }
  }
  const cBpm = bestBpm;
  for (let b = cBpm - 0.3; b <= cBpm + 0.301; b += 0.01) {
    const sc = evalBpm(b);
    if (sc > bestCoh) {
      bestCoh = sc;
      bestBpm = b;
    }
  }

  if (bestCoh < 0.45) return notes;

  const beatSec = 60.0 / bestBpm;
  const g16 = beatSec / 4.0;
  let ps = 0, pc = 0;
  for (let i = 0; i < ev.length; i++) {
    const ang = (2 * Math.PI * (((ev[i] % g16) + g16) % g16)) / g16;
    ps += Math.sin(ang);
    pc += Math.cos(ang);
  }
  const p16 = (((Math.atan2(ps, pc) / (2 * Math.PI)) * g16) % g16 + g16) % g16;

  let bestK = 0;
  let bestHits = -1;
  for (let k = 0; k < 4; k++) {
    const ph = p16 + k * g16;
    let hits = 0;
    for (let i = 0; i < ev.length; i++) {
      const rem = (((ev[i] - ph) % beatSec) + beatSec) % beatSec;
      if (Math.min(rem, beatSec - rem) <= 0.02) hits++;
    }
    if (hits > bestHits) {
      bestHits = hits;
      bestK = k;
    }
  }
  const phaseBeat = (((p16 + bestK * g16) % beatSec) + beatSec) % beatSec;
  const tick96 = beatSec / 24.0;

  const snap = (tVal) => {
    const tf = (tVal - phaseBeat) / tick96;
    const k6 = Math.round(tf / 6) * 6;
    const t6 = phaseBeat + k6 * tick96;
    if (Math.abs(tVal - t6) <= 0.022) return Number(t6.toFixed(4));
    const k4 = Math.round(tf / 4) * 4;
    const t4 = phaseBeat + k4 * tick96;
    if (Math.abs(tVal - t4) <= 0.014) return Number(t4.toFixed(4));
    const k3 = Math.round(tf / 3) * 3;
    const t3 = phaseBeat + k3 * tick96;
    if (Math.abs(tVal - t3) <= 0.01) return Number(t3.toFixed(4));
    return Number(tVal.toFixed(4));
  };

  return notes.map((n) => {
    const newT = inSv(n.time_sec) ? Number(n.time_sec.toFixed(4)) : snap(n.time_sec);
    let newEnd = n.end_sec;
    if (newEnd != null) {
      const candEnd = inSv(newEnd) ? Number(newEnd.toFixed(4)) : snap(newEnd);
      if (candEnd > newT + 0.04) newEnd = candEnd;
    }
    return { ...n, time_sec: newT, end_sec: newEnd };
  });
}

function extractReceptorFlashEval(packedFrames, timestamps, width, height, pf, t0, nEval) {
  const nRaw = packedFrames.length;
  const nLanes = pf.lane_x.length;
  const out = new Float32Array(nEval * nLanes);
  if (nRaw === 0 || nEval === 0 || nLanes === 0) return out;

  const ry = Math.round(pf.receptor_y * height);
  const rh = Math.max(2, Math.round(pf.lane_width * width * 0.35));
  const rw = Math.max(2, Math.round(pf.lane_width * width * 0.28));
  const y0 = Math.max(0, ry - rh);
  const y1 = Math.min(height - 1, ry + rh);
  const lanes = pf.lane_x.map((lx) => {
    const cx = Math.round(lx * width);
    return {
      x0: Math.max(0, cx - rw),
      x1: Math.min(width - 1, cx + rw),
    };
  });

  const rawFlash = new Float32Array(nRaw * nLanes);
  for (let f = 0; f < nRaw; f++) {
    const fr = packedFrames[f];
    const rowBase = f * nLanes;
    for (let k = 0; k < nLanes; k++) {
      const { x0, x1 } = lanes[k];
      let sum = 0;
      let cnt = 0;
      for (let y = y0; y <= y1; y++) {
        const off = y * width;
        for (let x = x0; x <= x1; x++) {
          const v = fr[off + x];
          if ((v >> 6) === 0) sum += (v & 63) / 63.0;
          cnt++;
        }
      }
      rawFlash[rowBase + k] = cnt > 0 ? sum / cnt : 0;
    }
  }

  let rIdx = 0;
  for (let e = 0; e < nEval; e++) {
    const te = t0 + e / EVAL_FPS;
    while (rIdx + 1 < nRaw && timestamps[rIdx + 1] <= te) rIdx++;
    const outOff = e * nLanes;
    if (rIdx + 1 >= nRaw || te <= timestamps[0]) {
      const srcOff = (te <= timestamps[0] ? 0 : nRaw - 1) * nLanes;
      for (let k = 0; k < nLanes; k++) out[outOff + k] = rawFlash[srcOff + k];
    } else {
      const tA = timestamps[rIdx];
      const tB = timestamps[rIdx + 1];
      const alpha = tB > tA + 1e-6 ? Math.max(0, Math.min(1, (te - tA) / (tB - tA))) : 0;
      const offA = rIdx * nLanes;
      const offB = (rIdx + 1) * nLanes;
      for (let k = 0; k < nLanes; k++) {
        out[outOff + k] = rawFlash[offA + k] * (1 - alpha) + rawFlash[offB + k] * alpha;
      }
    }
  }
  return out;
}

export function calibrateWithReceptorFlash(
  notes,
  recFlash,
  nEval,
  nLanes,
  t0,
  evalFps = EVAL_FPS,
  colorChannel = null
) {
  if (!notes || notes.length === 0 || !recFlash || nEval < 15 || nLanes <= 0) {
    return notes;
  }

  // Common-mode removal: subtract per-frame 2nd-lowest lane flash to cancel beat-sync pulsing.
  const net = new Float32Array(nEval * nLanes);
  const bgCol = Math.min(1, nLanes - 1);
  const rowTmp = new Float32Array(nLanes);
  for (let f = 0; f < nEval; f++) {
    const off = f * nLanes;
    for (let k = 0; k < nLanes; k++) rowTmp[k] = recFlash[off + k];
    rowTmp.sort();
    const bg = rowTmp[bgCol];
    for (let k = 0; k < nLanes; k++) {
      const d = recFlash[off + k] - bg;
      net[off + k] = d > 0 ? d : 0;
    }
  }

  const ds = new Float32Array(nEval * nLanes);
  for (let f = 1; f < nEval; f++) {
    const off = f * nLanes;
    const prev = (f - 1) * nLanes;
    for (let k = 0; k < nLanes; k++) ds[off + k] = net[off + k] - net[prev + k];
  }

  const byLaneT = Array.from({ length: nLanes }, () => []);
  for (const n of notes) {
    if (n.lane >= 0 && n.lane < nLanes) byLaneT[n.lane].push(n.time_sec);
  }

  const groupName = (lane) => {
    if (colorChannel === "blue" || colorChannel === "red" || colorChannel === "yellow") {
      return colorChannel;
    }
    const m = lane % 5;
    if (m === 0 || m === 4) return "blue";
    if (m === 2) return "yellow";
    return "red";
  };

  const deltas = { blue: [], red: [], yellow: [] };
  const preWin = Math.round(evalFps * 0.04);
  const postWin = Math.round(evalFps * 0.09);

  for (const n of notes) {
    if (n.confidence < 0.65) continue;
    const k = n.lane;
    if (k < 0 || k >= nLanes) continue;
    // Same-lane isolation
    if (byLaneT[k].some((t2) => n.time_sec - t2 > 0.001 && n.time_sec - t2 < 0.24)) continue;
    // Adjacent-lane isolation
    let adjBusy = false;
    for (const ak of [k - 1, k + 1]) {
      if (ak < 0 || ak >= nLanes) continue;
      if (byLaneT[ak].some((t2) => t2 - n.time_sec > -0.16 && t2 - n.time_sec < 0.08)) {
        adjBusy = true;
        break;
      }
    }
    if (adjBusy) continue;

    const cF = Math.round((n.time_sec - t0) * evalFps);
    const lo = Math.max(1, cF - preWin);
    const hi = Math.min(nEval - 2, cF + postWin);
    if (hi <= lo + 2) continue;

    // Quiet pre-baseline check
    const preVals = [];
    for (let f = Math.max(0, lo - 3); f <= lo; f++) preVals.push(net[f * nLanes + k]);
    preVals.sort((a, b) => a - b);
    if (percentileSorted(preVals, 0.5) > 0.20) continue;

    let relPk = 0;
    let pkVal = -Infinity;
    for (let f = lo; f < hi; f++) {
      const v = ds[f * nLanes + k];
      if (v > pkVal) {
        pkVal = v;
        relPk = f - lo;
      }
    }
    if (pkVal < 0.10) continue;

    const idx = lo + relPk;
    if (net[Math.min(nEval - 1, idx + 1) * nLanes + k] < 0.25) continue;

    let sub = idx;
    if (idx >= 1 && idx < nEval - 1) {
      const yl = ds[(idx - 1) * nLanes + k];
      const yc = ds[idx * nLanes + k];
      const yr = ds[(idx + 1) * nLanes + k];
      const den = yl - 2 * yc + yr;
      if (Math.abs(den) > 1e-6) {
        sub += Math.max(-0.5, Math.min(0.5, (0.5 * (yl - yr)) / den));
      }
    }
    deltas[groupName(k)].push(t0 + sub / evalFps - n.time_sec);
  }

  const groupStats = {};
  const reliableMeds = [];
  for (const g of ["blue", "red", "yellow"]) {
    const arr = deltas[g];
    if (arr.length >= 5) {
      arr.sort((a, b) => a - b);
      const med = percentileSorted(arr, 0.5);
      const iqr = percentileSorted(arr, 0.75) - percentileSorted(arr, 0.25);
      const reliable = iqr <= 0.036;
      groupStats[g] = { med, iqr, count: arr.length, reliable };
      if (reliable) reliableMeds.push(med);
    } else {
      groupStats[g] = { med: 0, iqr: Infinity, count: arr.length, reliable: false };
    }
  }

  if (reliableMeds.length === 0) return notes;
  reliableMeds.sort((a, b) => a - b);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const globalMed = clamp(percentileSorted(reliableMeds, 0.5), -0.045, 0.075);

  const shifts = {};
  for (const g of ["blue", "red", "yellow"]) {
    const st = groupStats[g];
    shifts[g] = st.reliable
      ? clamp(clamp(st.med, globalMed - 0.040, globalMed + 0.040), -0.045, 0.075)
      : globalMed;
  }

  return notes.map((n) => {
    const shift = shifts[groupName(n.lane)];
    const newT = Number(Math.max(0, n.time_sec + shift).toFixed(4));
    const newEnd =
      n.end_sec != null ? Number(Math.max(newT + 0.04, n.end_sec + shift).toFixed(4)) : null;
    return { ...n, time_sec: newT, end_sec: newEnd };
  });
}

export function extractStripsAndVelocitiesFromPacked({
  packedFrames,
  timestamps,
  width,
  height,
  layout,
}) {
  const isCoop =
    layout.layout_type === "coop_2" ||
    layout.layout_type === "coop_3" ||
    (layout.playfields.length >= 2 && layout.playfields.every((pf) => pf.color_channel));
  const stripMap = {};
  const velMap = {};
  for (const pf of layout.playfields) {
    stripMap[pf.id] = extractRawPlayfieldStrips(packedFrames, width, height, pf);
  }
  let sharedVel = null;
  if (isCoop && layout.playfields.length > 0) {
    const first = stripMap[layout.playfields[0].id];
    const combinedStrips = first.strips.map((laneArr) => new Float32Array(laneArr));
    for (let i = 1; i < layout.playfields.length; i++) {
      const cur = stripMap[layout.playfields[i].id];
      for (let lane = 0; lane < combinedStrips.length; lane++) {
        const dst = combinedStrips[lane];
        const src = cur.strips[lane];
        if (!src || src.length !== dst.length) continue;
        for (let idx = 0; idx < dst.length; idx++) {
          if (src[idx] > dst[idx]) dst[idx] = src[idx];
        }
      }
    }
    sharedVel = estimateScrollVelocityDirect(
      combinedStrips,
      timestamps,
      first.nRaw,
      first.stripH,
      layout.playfields[0]
    );
    for (const pf of layout.playfields) velMap[pf.id] = sharedVel;
  } else {
    for (const pf of layout.playfields) {
      const { strips, nRaw, stripH } = stripMap[pf.id];
      velMap[pf.id] = estimateScrollVelocityDirect(strips, timestamps, nRaw, stripH, pf);
    }
  }
  return { stripMap, velMap, sharedVel };
}

export function extractChartsFromPrebuiltStrips({
  videoId,
  packedFrames,
  timestamps,
  width,
  height,
  layout,
  stripMap,
  velMap,
  sharedVel = null,
  onProgress = null,
}) {
  const charts = {};
  const totalPfs = Math.max(1, layout.playfields.length);

  for (let i = 0; i < layout.playfields.length; i++) {
    const pf = layout.playfields[i];
    if (onProgress) {
      onProgress(
        i / totalPfs,
        t("worker.extracting_playfield", { label: pf.label }, `${pf.label} 시공간 궤적 및 롱노트 분석 중...`)
      );
    }
    const { strips, nRaw, stripH } =
      stripMap[pf.id] || extractRawPlayfieldStrips(packedFrames, width, height, pf);
    const { vPerEval, t0, nEval, segments } =
      sharedVel || velMap[pf.id] || estimateScrollVelocityDirect(strips, timestamps, nRaw, stripH, pf);

    const allNotes = [];
    for (let lane = 0; lane < strips.length; lane++) {
      allNotes.push(
        ...extractLaneNotesDirect(strips[lane], timestamps, nRaw, stripH, vPerEval, t0, nEval, pf, lane)
      );
    }

    const minNoteT = (layout.play_start_sec || 0) + 0.40;
    const maxNoteT = (layout.play_end_sec || Infinity) + 0.15;
    const inWindow = allNotes.filter((n) => n.time_sec >= minNoteT && n.time_sec <= maxNoteT);
    const recFlash = extractReceptorFlashEval(packedFrames, timestamps, width, height, pf, t0, nEval);
    const calibrated = calibrateWithReceptorFlash(
      inWindow,
      recFlash,
      nEval,
      strips.length,
      t0,
      EVAL_FPS,
      pf.color_channel || null
    );
    const quantized = quantizeNotes96th(calibrated, vPerEval, t0);
    const aligned = alignChordsAndNumber(quantized);

    charts[pf.id] = {
      video_id: videoId,
      playfield_id: pf.id,
      label: pf.label,
      mode: pf.mode,
      scroll_segments: segments,
      notes: aligned,
      chart_source: "vision",
      simfile_ref: null,
    };
  }

  if (onProgress) onProgress(1.0, t("worker.extract_done", null, "노트 추출 완료"));
  return charts;
}

export function extractChartsFromPacked({
  videoId,
  packedFrames,
  timestamps,
  width,
  height,
  layout,
  onProgress = null,
}) {
  const { stripMap, velMap, sharedVel } = extractStripsAndVelocitiesFromPacked({
    packedFrames,
    timestamps,
    width,
    height,
    layout,
  });
  return extractChartsFromPrebuiltStrips({
    videoId,
    packedFrames,
    timestamps,
    width,
    height,
    layout,
    stripMap,
    velMap,
    sharedVel,
    onProgress,
  });
}
