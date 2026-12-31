import { laneColorClass } from "./color_masks.js";

const RESAMPLE_FPS = 50.0;
const CHORD_ALIGN_SEC = 0.022;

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
 * Sample packedFrames along a playfield's lanes and resample onto a uniform 50fps grid.
 * Returns { strips: Float32Array[] (length nLanes, each T*H), nFrames, stripH, t0, fps }.
 */
function buildUniformPlayfieldStrips(packedFrames, timestamps, width, height, pf) {
  const nRaw = packedFrames.length;
  const nLanes = pf.lane_x.length;
  const y0 = Math.max(0, Math.round(pf.receptor_y * height));
  const y1 = Math.min(height, Math.max(y0 + 16, Math.round(pf.scan_y_bottom * height)));
  const stripH = y1 - y0;
  const halfW = Math.max(1, Math.round(pf.lane_width * width * 0.30));

  const laneRanges = pf.lane_x.map((lx, k) => {
    const cx = Math.round(lx * width);
    return {
      x0: Math.max(0, cx - halfW),
      x1: Math.min(width - 1, cx + halfW),
      cls: laneColorClass(k),
    };
  });

  // Extract raw per-frame lane strips: raw[lane][f * stripH + r]
  const raw = Array.from({ length: nLanes }, () => new Float32Array(nRaw * stripH));
  for (let f = 0; f < nRaw; f++) {
    const fr = packedFrames[f];
    const baseOut = f * stripH;
    for (let k = 0; k < nLanes; k++) {
      const { x0, x1, cls } = laneRanges[k];
      const dst = raw[k];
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

  // Resample irregular timestamps onto uniform RESAMPLE_FPS grid
  const t0 = timestamps.length > 0 ? timestamps[0] : 0;
  const tEnd = timestamps.length > 0 ? timestamps[nRaw - 1] : 0;
  const nFrames = Math.max(2, Math.floor((tEnd - t0) * RESAMPLE_FPS) + 1);
  const strips = Array.from({ length: nLanes }, () => new Float32Array(nFrames * stripH));

  let cursor = 0;
  for (let u = 0; u < nFrames; u++) {
    const tu = t0 + u / RESAMPLE_FPS;
    while (cursor < nRaw - 2 && timestamps[cursor + 1] < tu) cursor++;
    const ta = timestamps[cursor];
    const tb = cursor + 1 < nRaw ? timestamps[cursor + 1] : ta;
    const alpha = tb > ta + 1e-6 ? Math.max(0, Math.min(1, (tu - ta) / (tb - ta))) : 0;
    const offA = cursor * stripH;
    const offB = Math.min(nRaw - 1, cursor + 1) * stripH;
    const offOut = u * stripH;

    for (let k = 0; k < nLanes; k++) {
      const src = raw[k];
      const dst = strips[k];
      for (let r = 0; r < stripH; r++) {
        dst[offOut + r] = src[offA + r] * (1 - alpha) + src[offB + r] * alpha;
      }
    }
  }

  return { strips, nFrames, stripH, t0, fps: RESAMPLE_FPS };
}

function estimateScrollVelocity(strips, nFrames, stripH, t0, fps, pf) {
  const spanY = Math.max(0.05, pf.scan_y_bottom - pf.receptor_y);
  if (nFrames < 14) {
    const defV = (stripH * 0.9) / fps;
    const vArr = new Float32Array(nFrames).fill(defV);
    return {
      vArr,
      segments: [
        {
          start_sec: Number(t0.toFixed(3)),
          end_sec: Number((t0 + nFrames / fps).toFixed(3)),
          norm_vy_per_sec: Number(((defV * fps * spanY) / stripH).toFixed(4)),
        },
      ],
    };
  }

  const nLanes = strips.length;
  const yLo = Math.round(stripH * 0.14);
  const yHi = Math.round(stripH * 0.94);
  const hSub = Math.max(10, yHi - yLo);

  // Per-lane low-percentile static background removal + 2-frame onset, pooled across lanes
  const nM = nFrames - 2;
  const edge = new Float32Array(nM * hSub);
  const colSample = [];

  for (let k = 0; k < nLanes; k++) {
    const src = strips[k];
    const rowBg = new Float32Array(hSub);
    const stepT = Math.max(1, Math.floor(nFrames / 120));
    for (let r = 0; r < hSub; r++) {
      colSample.length = 0;
      for (let t = 0; t < nFrames; t += stepT) colSample.push(src[t * stripH + yLo + r]);
      colSample.sort((a, b) => a - b);
      rowBg[r] = percentileSorted(colSample, 0.15);
    }
    for (let t = 0; t < nM; t++) {
      const o0 = t * stripH + yLo;
      const o2 = (t + 2) * stripH + yLo;
      const oe = t * hSub;
      for (let r = 0; r < hSub; r++) {
        const fg0 = Math.max(0, src[o0 + r] - rowBg[r]);
        const fg2 = Math.max(0, src[o2 + r] - rowBg[r]);
        const m = Math.max(0, fg2 - fg0);
        if (m > edge[oe + r]) edge[oe + r] = m;
      }
    }
  }

  const lag = 4; // 80ms @ 50fps
  const maxDyLag = Math.min(hSub - 6, Math.max(18, Math.round(stripH * 0.44)));
  const winFrames = Math.max(16, Math.round(fps * 0.6));
  const hop = Math.max(6, winFrames >> 1);

  const centers = [];
  const velSamples = [];
  const scores = new Float32Array(maxDyLag + 1);

  for (let start = 0; start < nM - lag - 2; start += hop) {
    const end = Math.min(nM - lag, start + winFrames);
    if (end - start < 6) continue;

    let energy = 0;
    for (let t = start; t < end; t++) {
      const o = t * hSub;
      for (let r = 0; r < hSub; r++) energy += edge[o + r] * edge[o + r];
    }
    if (energy < 0.18) continue;

    let bestDy = lag;
    let bestCorr = -1;
    scores.fill(0);

    for (let dy = lag; dy <= maxDyLag; dy++) {
      let dot = 0;
      let aa = 0;
      let bb = 0;
      const lim = hSub - dy;
      for (let t = start; t < end; t++) {
        const oA = t * hSub + dy;
        const oB = (t + lag) * hSub;
        for (let r = 0; r < lim; r++) {
          const va = edge[oA + r];
          const vb = edge[oB + r];
          dot += va * vb;
          aa += va * va;
          bb += vb * vb;
        }
      }
      const c = dot / (Math.sqrt(aa * bb) + 1e-6);
      scores[dy] = c;
      if (c > bestCorr) {
        bestCorr = c;
        bestDy = dy;
      }
    }

    let refinedDy = bestDy;
    if (bestDy > lag && bestDy < maxDyLag && scores[bestDy] > 0.2) {
      const yl = scores[bestDy - 1];
      const yc = scores[bestDy];
      const yr = scores[bestDy + 1];
      const denom = yl - 2 * yc + yr;
      if (Math.abs(denom) > 1e-6) {
        refinedDy = bestDy + Math.max(-0.5, Math.min(0.5, (0.5 * (yl - yr)) / denom));
      }
    }

    if (bestCorr > 0.2) {
      centers.push(((start + end) >> 1) + 1);
      velSamples.push(refinedDy / lag);
    }
  }

  let vArr;
  if (velSamples.length === 0) {
    vArr = new Float32Array(nFrames).fill((stripH * 0.9) / fps);
  } else {
    let vs = new Float32Array(velSamples);
    if (vs.length >= 3) vs = medianFilter1D(vs, Math.min(7, vs.length | 1));
    const sorted = Array.from(vs).sort((a, b) => a - b);
    const vMed = sorted[sorted.length >> 1];
    const tol = Math.max(0.22, 0.13 * vMed);
    const inliers = sorted.filter((v) => Math.abs(v - vMed) <= tol);
    if (vs.length >= 5 && inliers.length / vs.length >= 0.72) {
      const cleanMed = inliers[inliers.length >> 1];
      vs.fill(cleanMed);
    }

    vArr = new Float32Array(nFrames);
    let cIdx = 0;
    for (let t = 0; t < nFrames; t++) {
      while (cIdx < centers.length - 1 && centers[cIdx + 1] < t) cIdx++;
      if (t <= centers[0]) {
        vArr[t] = vs[0];
      } else if (t >= centers[centers.length - 1]) {
        vArr[t] = vs[vs.length - 1];
      } else {
        const tA = centers[cIdx];
        const tB = centers[cIdx + 1];
        const a = tB > tA ? (t - tA) / (tB - tA) : 0;
        vArr[t] = vs[cIdx] * (1 - a) + vs[cIdx + 1] * a;
      }
    }
  }

  // Compress into ScrollSegments
  const scaleToNorm = (fps * spanY) / stripH;
  const segments = [];
  let segStart = 0;
  let segVal = vArr[0] * scaleToNorm;
  for (let t = 1; t < nFrames; t++) {
    const curV = vArr[t] * scaleToNorm;
    if (Math.abs(curV - segVal) > Math.max(0.04, 0.10 * Math.max(segVal, 0.2))) {
      if (t - segStart >= Math.max(2, Math.round(fps * 0.1))) {
        let sum = 0;
        for (let i = segStart; i < t; i++) sum += vArr[i] * scaleToNorm;
        segments.push({
          start_sec: Number((t0 + segStart / fps).toFixed(3)),
          end_sec: Number((t0 + t / fps).toFixed(3)),
          norm_vy_per_sec: Number((sum / (t - segStart)).toFixed(4)),
        });
        segStart = t;
        segVal = curV;
      }
    }
  }
  let tailSum = 0;
  for (let i = segStart; i < nFrames; i++) tailSum += vArr[i] * scaleToNorm;
  segments.push({
    start_sec: Number((t0 + segStart / fps).toFixed(3)),
    end_sec: Number((t0 + nFrames / fps).toFixed(3)),
    norm_vy_per_sec: Number((tailSum / Math.max(1, nFrames - segStart)).toFixed(4)),
  });

  return { vArr, segments };
}

function findPeaks1D(signal, minHeight, minProminence, minDist) {
  const n = signal.length;
  const raw = [];
  for (let i = 1; i < n - 1; i++) {
    const v = signal[i];
    if (v >= minHeight && v >= signal[i - 1] && v > signal[i + 1]) {
      // Local prominence within ±minDist*3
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
      if (prom >= minProminence) {
        raw.push({ idx: i, height: v, prom });
      }
    }
  }
  // Greedy NMS by height descending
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

function extractLaneNotes(rawLane, nFrames, stripH, vArr, t0, fps, pf, lane) {
  if (nFrames < 10) return [];
  const spanY = Math.max(0.05, pf.scan_y_bottom - pf.receptor_y);
  const arrowHNorm = pf.lane_width * (16.0 / 9.0) * 0.72;
  const arrowHRows = Math.max(4, Math.round((arrowHNorm / spanY) * stripH));

  // Subtract 18th-percentile static per-row background
  const rowFloor = new Float32Array(stripH);
  const stepT = Math.max(1, Math.floor(nFrames / 160));
  const col = [];
  for (let r = 0; r < stripH; r++) {
    col.length = 0;
    for (let t = 0; t < nFrames; t += stepT) col.push(rawLane[t * stripH + r]);
    col.sort((a, b) => a - b);
    rowFloor[r] = percentileSorted(col, 0.18);
  }

  const cleanColor = new Float32Array(nFrames * stripH);
  const headMap = new Float32Array(nFrames * stripH);
  const aboveShift = Math.max(3, Math.round(arrowHRows * 0.85));

  for (let t = 0; t < nFrames; t++) {
    const off = t * stripH;
    for (let r = 0; r < stripH; r++) {
      const fl = rowFloor[r];
      const cc = Math.max(0, Math.min(1, (rawLane[off + r] - fl) / Math.max(0.25, 1.0 - fl)));
      cleanColor[off + r] = cc;
    }
    for (let r = 0; r < stripH; r++) {
      const ab = r >= aboveShift ? cleanColor[off + r - aboveShift] : 0;
      const lead = Math.max(0, cleanColor[off + r] - 0.75 * ab);
      headMap[off + r] = 0.55 * cleanColor[off + r] + 0.85 * lead;
    }
  }

  // Vertical weights: skip receptor flash halo, down-weight PERFECT/COMBO zone
  const rowWeights = new Float32Array(stripH).fill(1.0);
  const skipTop = Math.max(4, Math.round(arrowHRows * 1.15));
  for (let r = 0; r < Math.min(stripH, skipTop); r++) rowWeights[r] = 0;
  for (let r = skipTop; r < stripH; r++) {
    const yScreen = pf.receptor_y + (r / stripH) * spanY;
    if (yScreen >= 0.34 && yScreen <= 0.56) rowWeights[r] = 0.2;
  }

  const cumY = new Float64Array(nFrames);
  for (let t = 1; t < nFrames; t++) cumY[t] = cumY[t - 1] + vArr[t - 1];
  const vPos = Array.from(vArr).filter((v) => v > 0.1).sort((a, b) => a - b);
  const medianV = vPos.length ? Math.max(0.4, vPos[vPos.length >> 1]) : 2.0;
  const maxLookback = Math.min(nFrames - 1, Math.max(14, Math.round((stripH / medianV) * 1.35)));

  const hitSig = new Float32Array(nFrames);
  const bodySig = new Float32Array(nFrames);
  const wAcc = new Float32Array(nFrames);

  for (let lag = 1; lag <= maxLookback; lag++) {
    for (let t = lag; t < nFrames; t++) {
      const yr = Math.round(cumY[t] - cumY[t - lag]);
      if (yr < skipTop || yr >= stripH) continue;
      const w = rowWeights[yr];
      const offTau = (t - lag) * stripH + yr;
      hitSig[t] += headMap[offTau] * w;
      bodySig[t] += cleanColor[offTau] * w;
      wAcc[t] += w;
    }
  }

  for (let t = 0; t < nFrames; t++) {
    if (wAcc[t] > 1.5) {
      hitSig[t] /= wAcc[t];
      bodySig[t] /= wAcc[t];
    } else {
      hitSig[t] = 0;
      bodySig[t] = 0;
    }
  }

  // 3-tap smoothing
  const hitSmooth = new Float32Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    const a = t > 0 ? hitSig[t - 1] : hitSig[t];
    const b = hitSig[t];
    const c = t + 1 < nFrames ? hitSig[t + 1] : hitSig[t];
    hitSmooth[t] = (a + b + c) / 3.0;
  }

  const sortedH = Array.from(hitSmooth).sort((a, b) => a - b);
  const noiseMed = sortedH[sortedH.length >> 1];
  const absDev = sortedH.map((v) => Math.abs(v - noiseMed)).sort((a, b) => a - b);
  const mad = absDev[absDev.length >> 1] + 1e-4;

  const minHeight = Math.max(0.17, noiseMed + 4.0 * mad);
  const minProm = Math.max(0.09, 2.6 * mad);
  const minDist = Math.max(3, Math.round(fps * 0.065));
  const peaks = findPeaks1D(hitSmooth, minHeight, minProm, minDist);

  const validBodies = [];
  for (let t = 0; t < nFrames; t++) if (wAcc[t] > 1.5) validBodies.push(bodySig[t]);
  validBodies.sort((a, b) => a - b);
  const bodyFloor = percentileSorted(validBodies, 0.25);
  const bodyThresh = Math.max(0.22, bodyFloor + 0.20);
  const tapFrames = Math.max(2.0, arrowHRows / Math.max(0.4, medianV));
  const minHoldFrames = Math.max(5, Math.round(tapFrames * 1.9));

  const notes = [];
  let activeHoldUntil = -1;

  for (const pk of peaks) {
    const pkI = pk.idx;
    if (pkI <= activeHoldUntil) continue;

    let subPk = pkI;
    if (pkI >= 1 && pkI < nFrames - 1) {
      const yl = hitSmooth[pkI - 1];
      const yc = hitSmooth[pkI];
      const yr = hitSmooth[pkI + 1];
      const denom = yl - 2 * yc + yr;
      if (Math.abs(denom) > 1e-6) {
        subPk += Math.max(-0.5, Math.min(0.5, (0.5 * (yl - yr)) / denom));
      }
    }

    const vHere = Math.max(0.4, vArr[pkI] > 0.25 ? vArr[pkI] : medianV);
    const centerOffset = -(arrowHRows * 0.15) / vHere;
    const hitT = t0 + (subPk + centerOffset) / fps;

    // Trace trailing hold body
    let endIdx = pkI;
    let gapUsed = 0;
    for (let scanT = pkI + 1; scanT < nFrames; scanT++) {
      if (bodySig[scanT] >= bodyThresh) {
        endIdx = scanT;
        gapUsed = 0;
      } else {
        gapUsed++;
        if (gapUsed > 2) break;
      }
    }

    const sustained = endIdx - pkI;
    const snr = (pk.height - noiseMed) / Math.max(0.05, mad * 4.0);
    const conf = Math.max(
      0.15,
      Math.min(0.99, 0.35 + 0.45 * Math.min(1, snr / 4.0) + 0.20 * Math.min(1, pk.prom / 0.3))
    );

    if (sustained >= minHoldFrames) {
      const tailFrame = Math.max(pkI + 2, endIdx - Math.round(tapFrames * 0.35));
      activeHoldUntil = endIdx + 1;
      notes.push({
        id: `tmp_${lane}_${pkI}`,
        lane,
        time_sec: Number(hitT.toFixed(4)),
        end_sec: Number((t0 + tailFrame / fps).toFixed(4)),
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
    if (groups.length === 0 || n.time_sec - groups[groups.length - 1][0].time_sec > CHORD_ALIGN_SEC) {
      groups.push([n]);
    } else {
      groups[groups.length - 1].push(n);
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

/**
 * Pass 2-3 in browser/Worker: extract ChartData for every playfield from packed scan frames.
 */
export function extractChartsFromPacked({
  videoId,
  packedFrames,
  timestamps,
  width,
  height,
  layout,
  onProgress = null,
}) {
  const charts = {};
  const totalPfs = Math.max(1, layout.playfields.length);

  for (let i = 0; i < layout.playfields.length; i++) {
    const pf = layout.playfields[i];
    if (onProgress) {
      onProgress(i / totalPfs, `${pf.label} 시공간 궤적 및 롱노트 분석 중...`);
    }
    const { strips, nFrames, stripH, t0, fps } = buildUniformPlayfieldStrips(
      packedFrames,
      timestamps,
      width,
      height,
      pf
    );
    const { vArr, segments } = estimateScrollVelocity(strips, nFrames, stripH, t0, fps, pf);

    const allNotes = [];
    for (let lane = 0; lane < strips.length; lane++) {
      allNotes.push(...extractLaneNotes(strips[lane], nFrames, stripH, vArr, t0, fps, pf, lane));
    }

    charts[pf.id] = {
      video_id: videoId,
      playfield_id: pf.id,
      label: pf.label,
      mode: pf.mode,
      scroll_segments: segments,
      notes: alignChordsAndNumber(allNotes),
    };
  }

  if (onProgress) onProgress(1.0, "노트 추출 완료");
  return charts;
}
