function boxSmooth1D(arr, k) {
  const n = arr.length;
  const out = new Float32Array(n);
  const half = k >> 1;
  let sum = 0;
  for (let i = 0; i < Math.min(n, half + 1); i++) sum += arr[i];
  for (let i = 0; i < n; i++) {
    const addIdx = i + half + 1;
    const remIdx = i - half;
    if (i > 0) {
      if (addIdx - 1 < n) sum += arr[addIdx - 1];
      if (remIdx - 1 >= 0) sum -= arr[remIdx - 1];
    }
    const lo = Math.max(0, i - half);
    const hi = Math.min(n - 1, i + half);
    out[i] = sum / (hi - lo + 1);
  }
  return out;
}

function linearFit(xs, ys) {
  const n = xs.length;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i];
    sy += ys[i];
    sxx += xs[i] * xs[i];
    sxy += xs[i] * ys[i];
  }
  const denom = n * sxx - sx * sx;
  if (Math.abs(denom) < 1e-9) return { slope: 0, intercept: sy / Math.max(1, n) };
  const slope = (n * sxy - sx * sy) / denom;
  const intercept = (sy - slope * sx) / n;
  return { slope, intercept };
}

function match5PanelComb(blueCol, redCol, yellowCol) {
  const w = blueCol.length;
  const minDx = Math.max(8, Math.round(w * 0.042));
  const maxDx = Math.round(w * 0.092);
  const kw = Math.max(3, Math.round(w * 0.025) | 1);

  const bS = boxSmooth1D(blueCol, kw);
  const rS = boxSmooth1D(redCol, kw);
  const yS = boxSmooth1D(yellowCol, kw);

  const bNet = new Float32Array(w);
  const rNet = new Float32Array(w);
  const yNet = new Float32Array(w);
  for (let x = 0; x < w; x++) {
    bNet[x] = Math.max(0, bS[x] - 0.35 * (rS[x] + yS[x]));
    rNet[x] = Math.max(0, rS[x] - 0.35 * (bS[x] + yS[x]));
    yNet[x] = Math.max(0, yS[x] - 0.35 * (bS[x] + rS[x]));
  }

  const bestScore = new Float32Array(w);
  const bestDx = new Float32Array(w).fill(Math.round(w * 0.06));

  for (let dx = minDx; dx <= maxDx; dx++) {
    const halfSpan = 2 * dx;
    const xStart = halfSpan + 2;
    const xEnd = w - halfSpan - 2;
    for (let x = xStart; x < xEnd; x++) {
      const vals = [bNet[x - 2 * dx], rNet[x - dx], yNet[x], rNet[x + dx], bNet[x + 2 * dx]];
      const mean = (vals[0] + vals[1] + vals[2] + vals[3] + vals[4]) * 0.2;
      vals.sort((a, b) => a - b);
      const support = 0.5 * vals[1] + 0.5 * vals[2];
      const sc = mean * 0.65 + support * 0.75;
      if (sc > bestScore[x]) {
        bestScore[x] = sc;
        bestDx[x] = dx;
      }
    }
  }

  // NMS across x centers
  const work = new Float32Array(bestScore);
  const candidates = [];
  for (let c = 0; c < 4; c++) {
    let idx = 0;
    let sc = -1;
    for (let x = 0; x < w; x++) {
      if (work[x] > sc) {
        sc = work[x];
        idx = x;
      }
    }
    if (sc <= 1e-4) break;
    const dxVal = bestDx[idx];
    candidates.push({ score: sc, xCenter: idx, dx: dxVal });
    const suppressR = Math.round(dxVal * 3.8);
    const lo = Math.max(0, idx - suppressR);
    const hi = Math.min(w, idx + suppressR + 1);
    for (let x = lo; x < hi; x++) work[x] = 0;
  }
  return candidates;
}

function refine5LaneX(xCenter, dx, blueCol, redCol, yellowCol) {
  const w = blueCol.length;
  const profs = [blueCol, redCol, yellowCol, redCol, blueCol];
  const searchR = Math.max(3, Math.round(dx * 0.35));
  const refined = [];

  for (let k = 0; k < 5; k++) {
    const approx = xCenter + (k - 2) * dx;
    const lo = Math.max(0, Math.round(approx - searchR));
    const hi = Math.min(w, Math.round(approx + searchR + 1));
    const prof = profs[k];
    let pk = lo;
    let pkVal = 0;
    for (let x = lo; x < hi; x++) {
      if (prof[x] > pkVal) {
        pkVal = prof[x];
        pk = x;
      }
    }
    if (pkVal > 1e-4) {
      let ws = 0;
      let xs = 0;
      for (let x = Math.max(lo, pk - 2); x <= Math.min(hi - 1, pk + 2); x++) {
        ws += prof[x];
        xs += x * prof[x];
      }
      refined.push(ws > 1e-6 ? xs / ws : approx);
    } else {
      refined.push(approx);
    }
  }

  let { slope, intercept } = linearFit([0, 1, 2, 3, 4], refined);
  if (slope < w * 0.035 || slope > w * 0.095) {
    slope = dx;
    intercept = xCenter - 2 * dx;
  }
  const fitted = [];
  for (let k = 0; k < 5; k++) fitted.push((intercept + k * slope) / w);
  return { laneX: fitted, laneWidth: slope / w };
}

function computeMedianGray(grayThumbnails, width, height) {
  const n = width * height;
  const out = new Uint8Array(n);
  const count = grayThumbnails.length;
  if (count === 0) return out;
  const tmp = new Uint8Array(count);
  const mid = count >> 1;
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < count; k++) tmp[k] = grayThumbnails[k][i];
    tmp.sort();
    out[i] = tmp[mid];
  }
  return out;
}

function detectReceptorY(medianGray, activityMap, width, height, laneXNorm, laneWNorm) {
  const mask = new Uint8Array(width);
  const halfW = Math.max(2, Math.round(laneWNorm * width * 0.42));
  let maskCount = 0;
  for (const lx of laneXNorm) {
    const cx = Math.round(lx * width);
    for (let x = Math.max(0, cx - halfW); x <= Math.min(width - 1, cx + halfW); x++) {
      if (!mask[x]) {
        mask[x] = 1;
        maskCount++;
      }
    }
  }
  if (maskCount === 0) return 0.135;

  const edgeProf = new Float32Array(height);
  const brightProf = new Float32Array(height);
  const actProf = new Float32Array(height);

  for (let y = 1; y < height - 1; y++) {
    let eSum = 0;
    let bSum = 0;
    let aSum = 0;
    const rowOff = y * width;
    for (let x = 1; x < width - 1; x++) {
      if (!mask[x]) continue;
      const gx = medianGray[rowOff + x + 1] - medianGray[rowOff + x - 1];
      const gy = medianGray[rowOff + width + x] - medianGray[rowOff - width + x];
      eSum += Math.hypot(gx, gy);
      bSum += Math.max(0, Math.min(1, (medianGray[rowOff + x] - 40) / 180));
      aSum += activityMap[rowOff + x];
    }
    edgeProf[y] = eSum / maskCount;
    brightProf[y] = bSum / maskCount;
    actProf[y] = aSum / maskCount;
  }

  let eMax = 1e-5;
  for (let y = Math.floor(height * 0.06); y < Math.floor(height * 0.26); y++) {
    if (edgeProf[y] > eMax) eMax = edgeProf[y];
  }
  const rawMass = new Float32Array(height);
  for (let y = 0; y < height; y++) {
    rawMass[y] = 0.65 * (edgeProf[y] / eMax) + 0.35 * brightProf[y];
  }

  const arrowHPx = Math.max(5, Math.round(laneWNorm * width * 0.85) | 1);
  const receptorMass = boxSmooth1D(rawMass, arrowHPx);
  const actS = boxSmooth1D(actProf, 5);
  const actCenter = new Float32Array(height);
  const halfH = arrowHPx >> 1;

  for (let y = Math.floor(height * 0.07); y < Math.floor(height * 0.25); y++) {
    const yBot = Math.min(height - 1, y + halfH);
    const yTop = Math.max(0, y - halfH);
    let below = 0;
    let bCnt = 0;
    for (let yy = yBot; yy < Math.min(height, yBot + arrowHPx); yy++) {
      below += actS[yy];
      bCnt++;
    }
    let above = 0;
    let aCnt = 0;
    for (let yy = Math.max(0, yTop - arrowHPx); yy < yTop; yy++) {
      above += actS[yy];
      aCnt++;
    }
    actCenter[y] = Math.max(0, below / Math.max(1, bCnt) - (aCnt > 0 ? above / aCnt : 0));
  }

  const yLo = Math.round(height * 0.08);
  const yHi = Math.round(height * 0.23);
  let rMax = 1e-5;
  let aMax = 1e-5;
  for (let y = yLo; y < yHi; y++) {
    if (receptorMass[y] > rMax) rMax = receptorMass[y];
    if (actCenter[y] > aMax) aMax = actCenter[y];
  }

  let bestY = yLo;
  let bestScore = -1;
  for (let y = yLo; y < yHi; y++) {
    const sc = 0.72 * (receptorMass[y] / rMax) + 0.28 * (actCenter[y] / aMax);
    if (sc > bestScore) {
      bestScore = sc;
      bestY = y;
    }
  }
  return bestY / height;
}

function refinePlayWindowByReceptors(grayThumbnails, timestamps, medianGray, width, height, playfields) {
  if (!grayThumbnails || grayThumbnails.length < 3 || !playfields.length) {
    return {
      playStart: timestamps.length ? timestamps[0] : 0,
      playEnd: timestamps.length ? timestamps[timestamps.length - 1] : 0,
    };
  }
  const recY = playfields.reduce((s, pf) => s + pf.receptor_y, 0) / playfields.length;
  const minX = Math.min(...playfields.map((pf) => pf.lane_x[0] - pf.lane_width * 0.5));
  const maxX = Math.max(...playfields.map((pf) => pf.lane_x[pf.lane_x.length - 1] + pf.lane_width * 0.5));

  const y0 = Math.max(0, Math.round((recY - 0.045) * height));
  const y1 = Math.min(height, Math.max(y0 + 4, Math.round((recY + 0.045) * height)));
  const x0 = Math.max(0, Math.round(minX * width));
  const x1 = Math.min(width, Math.max(x0 + 8, Math.round(maxX * width)));

  const nPix = (y1 - y0) * (x1 - x0);
  let tMean = 0;
  for (let y = y0; y < y1; y++) {
    const off = y * width;
    for (let x = x0; x < x1; x++) tMean += medianGray[off + x];
  }
  tMean /= Math.max(1, nPix);

  let tNormSq = 0;
  for (let y = y0; y < y1; y++) {
    const off = y * width;
    for (let x = x0; x < x1; x++) {
      const d = medianGray[off + x] - tMean;
      tNormSq += d * d;
    }
  }
  const tNorm = Math.sqrt(tNormSq);
  if (tNorm < 1e-3) {
    return {
      playStart: timestamps.length ? timestamps[0] : 0,
      playEnd: timestamps.length ? timestamps[timestamps.length - 1] : 0,
    };
  }

  const nThumbs = grayThumbnails.length;
  const corrs = new Float32Array(nThumbs);
  for (let i = 0; i < nThumbs; i++) {
    const g = grayThumbnails[i];
    let gMean = 0;
    for (let y = y0; y < y1; y++) {
      const off = y * width;
      for (let x = x0; x < x1; x++) gMean += g[off + x];
    }
    gMean /= Math.max(1, nPix);
    let dot = 0;
    let gNormSq = 0;
    for (let y = y0; y < y1; y++) {
      const off = y * width;
      for (let x = x0; x < x1; x++) {
        const dg = g[off + x] - gMean;
        const dt = medianGray[off + x] - tMean;
        dot += dg * dt;
        gNormSq += dg * dg;
      }
    }
    corrs[i] = dot / (Math.sqrt(gNormSq) * tNorm + 1e-6);
  }

  let startI = 0;
  for (let i = 0; i < nThumbs; i++) {
    if (corrs[i] >= 0.42 && (i + 1 >= nThumbs || corrs[i + 1] >= 0.42)) {
      startI = i;
      break;
    }
  }
  let endI = nThumbs - 1;
  for (let i = nThumbs - 1; i >= 0; i--) {
    if (corrs[i] >= 0.42) {
      endI = i;
      break;
    }
  }
  if (endI <= startI || timestamps.length === 0) {
    return {
      playStart: timestamps.length ? timestamps[0] : 0,
      playEnd: timestamps.length ? timestamps[timestamps.length - 1] : 0,
    };
  }
  const tStart = timestamps[Math.min(timestamps.length - 1, Math.floor((startI / Math.max(1, nThumbs - 1)) * (timestamps.length - 1)))];
  const tEnd = timestamps[Math.min(timestamps.length - 1, Math.floor((endI / Math.max(1, nThumbs - 1)) * (timestamps.length - 1)))];
  return { playStart: tStart, playEnd: tEnd };
}

/**
 * Pass 1 in browser/Worker: detect single_solo / dual_single / double layout from packed frames.
 */
export function detectLayoutFromPacked({
  packedFrames,
  grayThumbnails,
  timestamps,
  width,
  height,
  durationSec,
  difficultyHints = [],
}) {
  const nFrames = packedFrames.length;
  const nPixels = width * height;

  // Sample up to 90 packed frames evenly across the scan for column color activity
  const sampleCount = Math.min(90, nFrames);
  const blueAcc = new Float32Array(nPixels);
  const redAcc = new Float32Array(nPixels);
  const yellowAcc = new Float32Array(nPixels);

  // Build quick per-pixel static class baseline (count how often each pixel stays lit)
  const litCounts = new Uint16Array(nPixels);
  const sampleIndices = [];
  for (let s = 0; s < sampleCount; s++) {
    const idx = Math.min(nFrames - 1, Math.floor((s * nFrames) / Math.max(1, sampleCount)));
    sampleIndices.push(idx);
    const fr = packedFrames[idx];
    for (let i = 0; i < nPixels; i++) {
      if ((fr[i] >> 6) !== 0 && (fr[i] & 63) > 12) litCounts[i]++;
    }
  }

  const staticLimit = Math.max(3, Math.floor(sampleCount * 0.65));
  for (const idx of sampleIndices) {
    const fr = packedFrames[idx];
    for (let i = 0; i < nPixels; i++) {
      // Skip static pixels (e.g., rainbow lifebar, static UI chrome)
      if (litCounts[i] > staticLimit) continue;
      const v = fr[i];
      if (v === 0) continue;
      const cls = v >> 6;
      const val = (v & 63) / 63.0;
      if (cls === 1) blueAcc[i] += val;
      else if (cls === 2) redAcc[i] += val;
      else if (cls === 3) yellowAcc[i] += val;
    }
  }

  const invS = 1.0 / Math.max(1, sampleCount);
  const activityMap = new Float32Array(nPixels);
  for (let i = 0; i < nPixels; i++) {
    blueAcc[i] *= invS;
    redAcc[i] *= invS;
    yellowAcc[i] *= invS;
    activityMap[i] = blueAcc[i] + redAcc[i] + yellowAcc[i];
  }

  const yLo = Math.round(height * 0.20);
  const yHi = Math.round(height * 0.88);
  const bandH = Math.max(1, yHi - yLo);
  const blueCol = new Float32Array(width);
  const redCol = new Float32Array(width);
  const yellowCol = new Float32Array(width);
  for (let y = yLo; y < yHi; y++) {
    const off = y * width;
    for (let x = 0; x < width; x++) {
      blueCol[x] += blueAcc[off + x];
      redCol[x] += redAcc[off + x];
      yellowCol[x] += yellowAcc[off + x];
    }
  }
  for (let x = 0; x < width; x++) {
    blueCol[x] /= bandH;
    redCol[x] /= bandH;
    yellowCol[x] /= bandH;
  }

  const medianGray = computeMedianGray(grayThumbnails, width, height);
  const candidates = match5PanelComb(blueCol, redCol, yellowCol);

  const singleHints = difficultyHints.filter((h) => h.startsWith("S"));
  const doubleHints = difficultyHints.filter((h) => h.startsWith("D"));

  const playStart = timestamps.length ? timestamps[0] : 0;
  const playEnd = timestamps.length ? timestamps[timestamps.length - 1] : durationSec;

  if (candidates.length === 0) {
    return {
      layout_type: "single_solo",
      width: 1280,
      height: 720,
      fps: 50,
      duration_sec: Number(durationSec.toFixed(3)),
      play_start_sec: Number(playStart.toFixed(3)),
      play_end_sec: Number(playEnd.toFixed(3)),
      playfields: [
        {
          id: "p1",
          label: singleHints[0] || "P1",
          mode: "single",
          receptor_y: 0.135,
          lane_x: [0.38, 0.44, 0.5, 0.56, 0.62],
          lane_width: 0.06,
          scan_y_top: 0.175,
          scan_y_bottom: 0.92,
          confidence: 0.25,
        },
      ],
    };
  }

  const totalCol = Array.from({ length: width }, (_, x) => blueCol[x] + redCol[x] + yellowCol[x]).sort(
    (a, b) => a - b
  );
  const colBg = totalCol[width >> 1] + 1e-4;
  const peakConf = (sc) => {
    const ratio = sc / Math.max(1e-4, colBg);
    return Number(Math.max(0.25, Math.min(0.99, ratio / (ratio + 0.55))).toFixed(3));
  };

  const top1 = candidates[0];
  const hasSecond = candidates.length >= 2 && candidates[1].score >= top1.score * 0.35;
  let layoutType;
  const playfields = [];

  if (hasSecond) {
    const [gLeft, gRight] = [candidates[0], candidates[1]].sort((a, b) => a.xCenter - b.xCenter);
    const leftRef = refine5LaneX(gLeft.xCenter, gLeft.dx, blueCol, redCol, yellowCol);
    const rightRef = refine5LaneX(gRight.xCenter, gRight.dx, blueCol, redCol, yellowCol);
    let avgLw = 0.5 * (leftRef.laneWidth + rightRef.laneWidth);
    const centerGap = rightRef.laneX[0] - leftRef.laneX[4];

    let isDouble = centerGap < avgLw * 1.3;
    if (centerGap >= avgLw * 1.15 && centerGap <= avgLw * 1.75) {
      if (doubleHints.length && !singleHints.length) isDouble = true;
      else if (singleHints.length >= 2 && !doubleHints.length) isDouble = false;
    }

    if (isDouble) {
      layoutType = "double";
      const raw10 = [...leftRef.laneX, ...rightRef.laneX];
      const { slope, intercept } = linearFit([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], raw10);
      const allLanes = Array.from({ length: 10 }, (_, k) => Number((intercept + k * slope).toFixed(4)));
      avgLw = slope;
      const recY = detectReceptorY(medianGray, activityMap, width, height, allLanes, avgLw);
      playfields.push({
        id: "double",
        label: doubleHints[0] || "DOUBLE",
        mode: "double",
        receptor_y: Number(recY.toFixed(4)),
        lane_x: allLanes,
        lane_width: Number(avgLw.toFixed(4)),
        scan_y_top: Number(Math.min(0.9, recY + avgLw * 0.65).toFixed(4)),
        scan_y_bottom: 0.92,
        confidence: peakConf(0.5 * (gLeft.score + gRight.score)),
      });
    } else {
      layoutType = "dual_single";
      const recYL = detectReceptorY(medianGray, activityMap, width, height, leftRef.laneX, leftRef.laneWidth);
      const recYR = detectReceptorY(medianGray, activityMap, width, height, rightRef.laneX, rightRef.laneWidth);
      const recY = Math.abs(recYL - recYR) < 0.04 ? 0.5 * (recYL + recYR) : recYL;
      playfields.push({
        id: "p1",
        label: singleHints[0] || "P1",
        mode: "single",
        receptor_y: Number((Math.abs(recYL - recYR) < 0.04 ? recY : recYL).toFixed(4)),
        lane_x: leftRef.laneX.map((x) => Number(x.toFixed(4))),
        lane_width: Number(leftRef.laneWidth.toFixed(4)),
        scan_y_top: Number(Math.min(0.9, recY + leftRef.laneWidth * 0.65).toFixed(4)),
        scan_y_bottom: 0.92,
        confidence: peakConf(gLeft.score),
      });
      playfields.push({
        id: "p2",
        label: singleHints[1] || "P2",
        mode: "single",
        receptor_y: Number((Math.abs(recYL - recYR) < 0.04 ? recY : recYR).toFixed(4)),
        lane_x: rightRef.laneX.map((x) => Number(x.toFixed(4))),
        lane_width: Number(rightRef.laneWidth.toFixed(4)),
        scan_y_top: Number(Math.min(0.9, recY + rightRef.laneWidth * 0.65).toFixed(4)),
        scan_y_bottom: 0.92,
        confidence: peakConf(gRight.score),
      });
    }
  } else {
    layoutType = "single_solo";
    const ref = refine5LaneX(top1.xCenter, top1.dx, blueCol, redCol, yellowCol);
    const recY = detectReceptorY(medianGray, activityMap, width, height, ref.laneX, ref.laneWidth);
    playfields.push({
      id: "p1",
      label: singleHints[0] || "P1",
      mode: "single",
      receptor_y: Number(recY.toFixed(4)),
      lane_x: ref.laneX.map((x) => Number(x.toFixed(4))),
      lane_width: Number(ref.laneWidth.toFixed(4)),
      scan_y_top: Number(Math.min(0.9, recY + ref.laneWidth * 0.65).toFixed(4)),
      scan_y_bottom: 0.92,
      confidence: peakConf(top1.score),
    });
  }

  const refinedWin = refinePlayWindowByReceptors(
    grayThumbnails,
    timestamps,
    medianGray,
    width,
    height,
    playfields
  );

  return {
    layout_type: layoutType,
    width: 1280,
    height: 720,
    fps: 50,
    duration_sec: Number(durationSec.toFixed(3)),
    play_start_sec: Number(refinedWin.playStart.toFixed(3)),
    play_end_sec: Number(refinedWin.playEnd.toFixed(3)),
    playfields,
  };
}
