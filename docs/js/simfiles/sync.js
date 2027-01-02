import { parseSscChart } from "./parser.js";

export const SYNC_SAMPLE_HZ = 100.0;
const MIN_Z_SCORE = 4.0;
const MIN_PEAK_RATIO = 1.25;

function percentile(arr, q) {
  if (!arr.length) return 0;
  const copy = Float32Array.from(arr);
  copy.sort();
  return copy[Math.min(copy.length - 1, Math.max(0, Math.floor(copy.length * q)))];
}

function gaussianKernel(sigmaBins) {
  const half = Math.max(1, Math.round(sigmaBins * 3));
  const k = new Float32Array(half * 2 + 1);
  let sum = 0;
  const s = Math.max(0.5, sigmaBins);
  for (let i = -half; i <= half; i++) {
    const v = Math.exp(-0.5 * (i / s) * (i / s));
    k[i + half] = v;
    sum += v;
  }
  for (let i = 0; i < k.length; i++) k[i] /= sum || 1;
  return k;
}

function convolveSame(sig, kern) {
  const n = sig.length;
  const half = kern.length >> 1;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = sig[i];
    if (v === 0) continue;
    const j0 = Math.max(0, i - half);
    const j1 = Math.min(n - 1, i + half);
    for (let j = j0; j <= j1; j++) {
      out[j] += v * kern[j - i + half];
    }
  }
  return out;
}

// Iterative radix-2 Cooley-Tukey complex FFT (in-place)
function fftRadix2(re, im, invert = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((invert ? 2 : -2) * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextRe;
      }
    }
  }
  if (invert) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

export function buildSyncTraceFromRawStrips(videoId, stripMap, velMap, timestamps, layout) {
  const dur = Math.max(
    layout.duration_sec || 0,
    timestamps.length > 0 ? timestamps[timestamps.length - 1] : 0
  );
  const nOut = Math.max(10, Math.ceil(dur * SYNC_SAMPLE_HZ));
  const outPfs = {};

  for (const pf of layout.playfields) {
    const data = stripMap[pf.id];
    if (!data || data.nRaw < 4) continue;
    const { strips, nRaw, stripH } = data;
    const nLanes = strips.length;
    const topRows = Math.max(2, Math.min(stripH, Math.round(stripH * 0.14)));
    const onsets = [];

    for (let lane = 0; lane < nLanes; lane++) {
      const sArr = strips[lane];
      const topSig = new Float32Array(nRaw);
      for (let f = 0; f < nRaw; f++) {
        const base = f * stripH;
        let mx = 0;
        for (let r = 0; r < topRows; r++) {
          if (sArr[base + r] > mx) mx = sArr[base + r];
        }
        topSig[f] = mx;
      }
      const bg = percentile(topSig, 0.2);
      const dc = new Float32Array(nRaw);
      for (let f = 1; f < nRaw; f++) {
        const prev = Math.max(0, topSig[f - 1] - bg);
        const cur = Math.max(0, topSig[f] - bg);
        if (cur > prev) dc[f] = cur - prev;
      }
      const p99 = percentile(dc, 0.995);
      const scale = p99 > 1e-4 ? 1 / p99 : 0;
      const laneOut = new Float32Array(nOut);
      let fi = 0;
      for (let i = 0; i < nOut; i++) {
        const t = i / SYNC_SAMPLE_HZ;
        while (fi + 1 < nRaw && timestamps[fi + 1] <= t) fi++;
        const f1 = Math.min(nRaw - 1, fi + 1);
        const t0 = timestamps[fi];
        const t1 = timestamps[f1];
        const u = t1 > t0 ? Math.max(0, Math.min(1, (t - t0) / (t1 - t0))) : 0;
        const val = dc[fi] * (1 - u) + dc[f1] * u;
        laneOut[i] = Math.min(1, Math.max(0, val * scale));
      }
      onsets.push(laneOut);
    }

    const vel = velMap[pf.id];
    const velTimes = [];
    const velNormVy = [];
    if (vel && vel.segments && vel.segments.length) {
      for (const seg of vel.segments) {
        velTimes.push(Number((0.5 * (seg.start_sec + seg.end_sec)).toFixed(3)));
        velNormVy.push(Number(seg.norm_vy_per_sec.toFixed(4)));
      }
    }
    const medVy = velNormVy.length ? percentile(velNormVy, 0.5) : 0.72;
    outPfs[pf.id] = {
      playfield_id: pf.id,
      n_lanes: nLanes,
      n_samples: nOut,
      sample_hz: SYNC_SAMPLE_HZ,
      onsets,
      vel_times: velTimes,
      vel_norm_vy: velNormVy,
      median_vy: Number(Math.max(0.25, Math.min(2.6, medVy)).toFixed(4)),
    };
  }

  return {
    video_id: videoId,
    duration_sec: Number(dur.toFixed(4)),
    sample_hz: SYNC_SAMPLE_HZ,
    playfields: outPfs,
  };
}

export function buildSyncTraceFromCharts(videoId, charts, layout) {
  let dur = layout.duration_sec || 0;
  for (const ch of Object.values(charts || {})) {
    for (const n of ch.notes || []) {
      dur = Math.max(dur, (n.end_sec || n.time_sec) + 2);
    }
  }
  const nOut = Math.max(100, Math.ceil(dur * SYNC_SAMPLE_HZ));
  const kern = gaussianKernel(1.6);
  const outPfs = {};

  for (const pf of layout.playfields) {
    const ch = charts[pf.id];
    if (!ch) continue;
    const nLanes = pf.lane_x.length;
    const onsets = Array.from({ length: nLanes }, () => new Float32Array(nOut));
    for (const n of ch.notes || []) {
      const idx = Math.round(n.time_sec * SYNC_SAMPLE_HZ);
      if (idx >= 0 && idx < nOut && n.lane >= 0 && n.lane < nLanes) {
        onsets[n.lane][idx] = 1;
      }
    }
    for (let l = 0; l < nLanes; l++) {
      const conv = convolveSame(onsets[l], kern);
      for (let i = 0; i < nOut; i++) conv[i] = Math.min(1, conv[i] * 3);
      onsets[l] = conv;
    }
    const velTimes = [];
    const velNormVy = [];
    for (const seg of ch.scroll_segments || []) {
      velTimes.push(Number((0.5 * (seg.start_sec + seg.end_sec)).toFixed(3)));
      velNormVy.push(Number(seg.norm_vy_per_sec.toFixed(4)));
    }
    const medVy = velNormVy.length ? percentile(velNormVy, 0.5) : 0.72;
    outPfs[pf.id] = {
      playfield_id: pf.id,
      n_lanes: nLanes,
      n_samples: nOut,
      sample_hz: SYNC_SAMPLE_HZ,
      onsets,
      vel_times: velTimes,
      vel_norm_vy: velNormVy,
      median_vy: Number(Math.max(0.25, Math.min(2.6, medVy)).toFixed(4)),
    };
  }

  return {
    video_id: videoId,
    duration_sec: Number(dur.toFixed(4)),
    sample_hz: SYNC_SAMPLE_HZ,
    playfields: outPfs,
  };
}

function normRateAt(relSegments, tSsc) {
  for (const [s0, s1, rate] of relSegments) {
    if (tSsc >= s0 && tSsc < s1) return rate;
  }
  return relSegments.length ? relSegments[relSegments.length - 1][2] : 1;
}

function computeAlignment(notes, traceOnsets, sampleHz) {
  const nLanes = traceOnsets.length;
  const nVid = nLanes ? traceOnsets[0].length : 0;
  if (!notes.length || nVid < 20) return { deltaT: 0, zScore: 0, peakRatio: 0 };

  let maxNoteT = 0;
  for (const n of notes) if (n.time_sec > maxNoteT) maxNoteT = n.time_sec;
  const nSsc = Math.max(10, Math.ceil((maxNoteT + 0.5) * sampleHz));
  const kern = gaussianKernel(2.0);
  const sscImp = Array.from({ length: nLanes }, () => new Float32Array(nSsc));
  for (const n of notes) {
    if (n.lane >= 0 && n.lane < nLanes) {
      const idx = Math.round(n.time_sec * sampleHz);
      if (idx >= 0 && idx < nSsc) sscImp[n.lane][idx] += 1;
    }
  }
  for (let l = 0; l < nLanes; l++) {
    sscImp[l] = convolveSame(sscImp[l], kern);
  }

  let fftLen = 1;
  while (fftLen < nVid + nSsc) fftLen <<= 1;
  const corrSum = new Float64Array(fftLen);
  const vRe = new Float64Array(fftLen);
  const vIm = new Float64Array(fftLen);
  const sRe = new Float64Array(fftLen);
  const sIm = new Float64Array(fftLen);

  for (let l = 0; l < nLanes; l++) {
    const v = traceOnsets[l];
    const s = sscImp[l];
    let vMax = 0;
    let vMean = 0;
    for (let i = 0; i < nVid; i++) {
      if (v[i] > vMax) vMax = v[i];
      vMean += v[i];
    }
    vMean /= nVid;
    let sMax = 0;
    for (let i = 0; i < nSsc; i++) if (s[i] > sMax) sMax = s[i];
    if (vMax <= 1e-6 || sMax <= 1e-6) continue;

    vRe.fill(0);
    vIm.fill(0);
    sRe.fill(0);
    sIm.fill(0);
    for (let i = 0; i < nVid; i++) vRe[i] = v[i] - vMean;
    for (let i = 0; i < nSsc; i++) sRe[i] = s[i];
    fftRadix2(vRe, vIm, false);
    fftRadix2(sRe, sIm, false);
    for (let i = 0; i < fftLen; i++) {
      const re = vRe[i] * sRe[i] + vIm[i] * sIm[i];
      const im = vIm[i] * sRe[i] - vRe[i] * sIm[i];
      vRe[i] = re;
      vIm[i] = im;
    }
    fftRadix2(vRe, vIm, true);
    for (let i = 0; i < fftLen; i++) corrSum[i] += vRe[i];
  }

  const minLag = -Math.round(10 * sampleHz);
  const maxLag = Math.max(1, nVid - Math.round(sampleHz));
  const count = maxLag - minLag + 1;
  const vals = new Float64Array(count);
  let bestI = 0;
  let bestVal = -Infinity;
  let sum = 0;
  for (let i = 0; i < count; i++) {
    const lag = minLag + i;
    const idx = ((lag % fftLen) + fftLen) % fftLen;
    const val = corrSum[idx];
    vals[i] = val;
    sum += val;
    if (val > bestVal) {
      bestVal = val;
      bestI = i;
    }
  }
  const mean = sum / count;
  let varSum = 0;
  for (let i = 0; i < count; i++) {
    const d = vals[i] - mean;
    varSum += d * d;
  }
  const std = Math.sqrt(varSum / count) + 1e-9;
  const zScore = (bestVal - mean) / std;

  const excl = Math.round(0.5 * sampleHz);
  let secondVal = -Infinity;
  for (let i = 0; i < count; i++) {
    if (Math.abs(i - bestI) <= excl) continue;
    if (vals[i] > secondVal) secondVal = vals[i];
  }
  if (!Number.isFinite(secondVal)) secondVal = mean;
  const denom = Math.max(1e-6, secondVal - mean);
  const peakRatio = denom > 0 ? (bestVal - mean) / denom : bestVal > mean ? 99 : 0;

  let bestLag = minLag + bestI;
  if (bestI > 0 && bestI < count - 1) {
    const yl = vals[bestI - 1];
    const yc = vals[bestI];
    const yr = vals[bestI + 1];
    const dp = yl - 2 * yc + yr;
    if (Math.abs(dp) > 1e-9) {
      bestLag += Math.max(-0.5, Math.min(0.5, (0.5 * (yl - yr)) / dp));
    }
  }
  return {
    deltaT: bestLag / sampleHz,
    zScore: Number(zScore.toFixed(2)),
    peakRatio: Number(peakRatio.toFixed(2)),
  };
}

function estimateBaseVy(relSegments, deltaT, tracePf) {
  const ratios = [];
  for (let i = 0; i < tracePf.vel_times.length; i++) {
    const vt = tracePf.vel_times[i];
    const vv = tracePf.vel_norm_vy[i];
    if (vv <= 0.15 || vv >= 3.0) continue;
    const tSsc = vt - deltaT;
    if (tSsc < 0) continue;
    const nr = normRateAt(relSegments, tSsc);
    if (nr >= 0.25) ratios.push(vv / nr);
  }
  if (ratios.length >= 4) {
    const med = percentile(ratios, 0.5);
    return Number(Math.max(0.25, Math.min(2.6, med)).toFixed(4));
  }
  return Number(Math.max(0.25, Math.min(2.6, tracePf.median_vy || 0.72)).toFixed(4));
}

function synthesizeScrollSegments(relSegments, deltaT, baseVy, speedScale, durationSec) {
  const scale = Math.max(0.1, baseVy * speedScale);
  const endLim = Math.max(durationSec + 2, 10);
  const out = [];
  for (const [s0, s1, nr] of relSegments) {
    let v0 = s0 + deltaT;
    let v1 = s1 + deltaT;
    if (v1 <= 0) continue;
    v0 = Math.max(0, v0);
    v1 = Math.min(endLim, v1);
    if (v1 <= v0 + 1e-4) continue;
    out.push({
      start_sec: Number(v0.toFixed(4)),
      end_sec: Number(v1.toFixed(4)),
      norm_vy_per_sec: Number(Math.max(0, nr * scale).toFixed(4)),
    });
  }
  if (!out.length) {
    return [{ start_sec: 0, end_sec: endLim, norm_vy_per_sec: Number(scale.toFixed(4)) }];
  }
  if (out[0].start_sec > 0) {
    out.unshift({ start_sec: 0, end_sec: out[0].start_sec, norm_vy_per_sec: out[0].norm_vy_per_sec });
  }
  return out;
}

export function alignSscToTrace({
  parsedChart,
  tracePf,
  durationSec,
  videoId,
  songMeta,
  chartIndex,
  pfSpecs,
  playerKeys,
  speedScale = 1.0,
  strict = true,
  extraTracePfs = null,
  forcedDeltaT = null,
}) {
  const onsets = tracePf.onsets.map((l) => new Float32Array(l));
  if (extraTracePfs && extraTracePfs.length) {
    for (const epf of extraTracePfs) {
      if (epf.n_lanes !== tracePf.n_lanes || epf.n_samples !== tracePf.n_samples) continue;
      for (let l = 0; l < onsets.length; l++) {
        for (let i = 0; i < onsets[l].length; i++) {
          if (epf.onsets[l][i] > onsets[l][i]) onsets[l][i] = epf.onsets[l][i];
        }
      }
    }
  }

  const allNotes = playerKeys.flatMap((pk) => parsedChart.notes_by_player[pk] || []);
  if (!allNotes.length) {
    return { charts: null, info: { ok: false, z_score: 0, peak_ratio: 0, reason: "empty_notes" } };
  }

  const { deltaT, zScore, peakRatio } =
    forcedDeltaT !== null
      ? { deltaT: forcedDeltaT, zScore: 9.9, peakRatio: 9.9 }
      : computeAlignment(allNotes, onsets, tracePf.sample_hz);

  const confident = zScore >= MIN_Z_SCORE && peakRatio >= MIN_PEAK_RATIO;
  if (strict && !confident) {
    return {
      charts: null,
      info: { ok: false, delta_t: Number(deltaT.toFixed(4)), z_score: zScore, peak_ratio: peakRatio, reason: "low_confidence" },
    };
  }

  const baseVy = estimateBaseVy(parsedChart.rel_scroll_segments, deltaT, tracePf);
  const scrollSegs = synthesizeScrollSegments(
    parsedChart.rel_scroll_segments,
    deltaT,
    baseVy,
    speedScale,
    durationSec
  );

  const ref = {
    song_id: String(songMeta?.id || ""),
    path: String(songMeta?.path || ""),
    title: String(songMeta?.title || parsedChart.title),
    chart_index: chartIndex,
    chart_desc: parsedChart.desc,
    sync_offset_sec: Number(deltaT.toFixed(4)),
    base_vy: baseVy,
    speed_scale: Number(speedScale.toFixed(3)),
    sync_confidence: zScore,
  };

  const chartsOut = {};
  for (let i = 0; i < pfSpecs.length; i++) {
    const [pfId, label, mode] = pfSpecs[i];
    const pk = playerKeys[i];
    const shifted = [];
    for (const n of parsedChart.notes_by_player[pk] || []) {
      let nt = n.time_sec + deltaT;
      if (nt < -0.05) continue;
      nt = Math.max(0, nt);
      const ne = n.end_sec != null ? Number(Math.max(nt + 0.04, n.end_sec + deltaT).toFixed(4)) : null;
      shifted.push({
        id: `${pfId}_${n.id}`,
        lane: n.lane,
        time_sec: Number(nt.toFixed(4)),
        end_sec: ne,
        kind: n.kind,
        confidence: 1.0,
        source: "simfile",
      });
    }
    chartsOut[pfId] = {
      video_id: videoId,
      playfield_id: pfId,
      label,
      mode,
      scroll_segments: scrollSegs,
      notes: shifted,
      chart_source: "simfile",
      simfile_ref: ref,
    };
  }

  return {
    charts: chartsOut,
    info: { ok: true, confident, delta_t: Number(deltaT.toFixed(4)), z_score: zScore, peak_ratio: peakRatio, base_vy: baseVy },
  };
}

export function syncSimfileForLayout({
  sscText,
  songMeta,
  chartAssignments,
  layout,
  trace,
  videoId,
  speedScale = 1.0,
  strict = true,
}) {
  const isCoop = layout.layout_type === "coop_2" || layout.layout_type === "coop_3";
  if (isCoop) {
    let chIdx = chartAssignments.coop;
    if (chIdx === undefined) chIdx = Object.values(chartAssignments)[0];
    if (chIdx === undefined) return { charts: null, info: { ok: false, reason: "missing_chart_index" } };
    const parsed = parseSscChart(sscText, chIdx);
    const pfTraces = layout.playfields.map((pf) => trace.playfields[pf.id]).filter(Boolean);
    if (!pfTraces.length) return { charts: null, info: { ok: false, reason: "missing_trace" } };
    const pfSpecs = layout.playfields.map((pf) => [pf.id, pf.label, pf.mode]);
    const pKeys = Object.keys(parsed.notes_by_player).sort();
    while (pKeys.length < pfSpecs.length) pKeys.push(pKeys[pKeys.length - 1] || "p1");
    return alignSscToTrace({
      parsedChart: parsed,
      tracePf: pfTraces[0],
      durationSec: layout.duration_sec || trace.duration_sec,
      videoId,
      songMeta,
      chartIndex: chIdx,
      pfSpecs,
      playerKeys: pKeys.slice(0, pfSpecs.length),
      speedScale,
      strict,
      extraTracePfs: pfTraces.slice(1),
    });
  }

  const chartsOut = {};
  const infos = {};
  let fallbackDelta = null;
  for (const pf of layout.playfields) {
    let chIdx = chartAssignments[pf.id];
    if (chIdx === undefined && layout.playfields.length === 1) chIdx = Object.values(chartAssignments)[0];
    if (chIdx === undefined) return { charts: null, info: { ok: false, reason: `missing_chart_for_${pf.id}` } };
    const tracePf = trace.playfields[pf.id];
    if (!tracePf) return { charts: null, info: { ok: false, reason: `missing_trace_for_${pf.id}` } };
    const parsed = parseSscChart(sscText, chIdx);
    const pk = Object.keys(parsed.notes_by_player)[0] || "main";
    let res = alignSscToTrace({
      parsedChart: parsed,
      tracePf,
      durationSec: layout.duration_sec || trace.duration_sec,
      videoId,
      songMeta,
      chartIndex: chIdx,
      pfSpecs: [[pf.id, pf.label, pf.mode]],
      playerKeys: [pk],
      speedScale,
      strict,
    });
    if (!res.charts && fallbackDelta !== null && !strict) {
      res = alignSscToTrace({
        parsedChart: parsed,
        tracePf,
        durationSec: layout.duration_sec || trace.duration_sec,
        videoId,
        songMeta,
        chartIndex: chIdx,
        pfSpecs: [[pf.id, pf.label, pf.mode]],
        playerKeys: [pk],
        speedScale,
        strict: false,
        forcedDeltaT: fallbackDelta,
      });
    }
    if (!res.charts) return { charts: null, info: { ok: false, failed_pf: pf.id, ...res.info } };
    if (res.info.confident && fallbackDelta === null) fallbackDelta = res.info.delta_t;
    Object.assign(chartsOut, res.charts);
    infos[pf.id] = res.info;
  }

  const keys = Object.keys(infos);
  if (keys.length === 2 && Math.abs(infos[keys[0]].delta_t - infos[keys[1]].delta_t) > 0.25) {
    const [strong, weak] =
      infos[keys[0]].z_score >= infos[keys[1]].z_score ? [keys[0], keys[1]] : [keys[1], keys[0]];
    if (infos[strong].z_score >= MIN_Z_SCORE) {
      const pfW = layout.playfields.find((p) => p.id === weak);
      const chIdxW = chartAssignments[weak];
      const parsedW = parseSscChart(sscText, chIdxW);
      const pkW = Object.keys(parsedW.notes_by_player)[0] || "main";
      const rw = alignSscToTrace({
        parsedChart: parsedW,
        tracePf: trace.playfields[weak],
        durationSec: layout.duration_sec || trace.duration_sec,
        videoId,
        songMeta,
        chartIndex: chIdxW,
        pfSpecs: [[pfW.id, pfW.label, pfW.mode]],
        playerKeys: [pkW],
        speedScale,
        strict: false,
        forcedDeltaT: infos[strong].delta_t,
      });
      if (rw.charts) {
        Object.assign(chartsOut, rw.charts);
        infos[weak] = rw.info;
      }
    }
  }

  return { charts: chartsOut, info: { ok: true, playfields: infos } };
}
