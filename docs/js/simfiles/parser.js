const COMMENT_RE = /\/\/[^\r\n]*/g;
const TAG_RE = /#([A-Za-z0-9_]+):([\s\S]*?);/g;
const UNOFFICIAL_RE =
  /\b(UCS|SUCS|DUCS|QUEST|HIDDEN|JUMP|PERF|PERFORMANCE|TRAIN|TRAINING|CUSTOM|EDIT|MOD|MODS|STEPF2|INDO|ROND|NO\s*BAR|BRAZ|FAN)\b/i;
const COOP_RE = /(?:CO[\s\-_]?OP|ROUTINE)\s*(?:X?\s*([234])\s*P?)?/i;
const HALFDOUBLE_TO_DOUBLE = [2, 3, 4, 5, 6, 7];

const COOP_TAP_PLAYER = { X: "p1", Y: "p2", Z: "p3", W: "p4" };
const COOP_HOLD_PLAYER = { x: "p1", y: "p2", z: "p3", w: "p4" };

export function unescapeSsc(text) {
  let out = "";
  const s = String(text || "");
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === "\\" && i + 1 < s.length && ":;=\\#".includes(s[i + 1])) {
      out += s[i + 1];
      i++;
    } else {
      out += ch;
    }
  }
  return out;
}

function stripComments(text) {
  return String(text || "").replace(COMMENT_RE, "");
}

function parseTags(block, stopBeforeNotes = false) {
  const tags = {};
  let cleaned = stripComments(String(block || "").replace(/^\uFEFF/, ""));
  if (stopBeforeNotes) {
    const idx = cleaned.indexOf("#NOTES:");
    if (idx >= 0) cleaned = cleaned.slice(0, idx);
  }
  TAG_RE.lastIndex = 0;
  let m;
  while ((m = TAG_RE.exec(cleaned)) !== null) {
    const key = m[1].toUpperCase();
    if (key !== "NOTES" && key !== "NOTES2") {
      tags[key] = m[2].trim();
    }
  }
  return tags;
}

function parsePairs(raw) {
  if (!raw || !raw.trim()) return [];
  const pairs = [];
  for (const item of raw.split(",")) {
    const t = item.trim();
    if (!t || !t.includes("=")) continue;
    const eq = t.indexOf("=");
    const b = Number(t.slice(0, eq).trim());
    const v = Number(t.slice(eq + 1).trim());
    if (Number.isFinite(b) && Number.isFinite(v)) {
      pairs.push([b, v]);
    }
  }
  pairs.sort((a, b) => a[0] - b[0]);
  const dedup = [];
  for (const p of pairs) {
    if (dedup.length && Math.abs(dedup[dedup.length - 1][0] - p[0]) < 1e-6) {
      dedup[dedup.length - 1] = p;
    } else {
      dedup.push(p);
    }
  }
  return dedup;
}

function parseSpeeds(raw) {
  if (!raw || !raw.trim()) return [];
  const out = [];
  for (const item of raw.split(",")) {
    const t = item.trim();
    if (!t || !t.includes("=")) continue;
    const parts = t.split("=").map((p) => p.trim());
    if (parts.length < 2) continue;
    const beat = Number(parts[0]);
    const ratio = Number(parts[1]);
    const dur = parts.length >= 3 && parts[2] !== "" ? Number(parts[2]) : 0;
    const unit = parts.length >= 4 && parts[3] !== "" ? Math.trunc(Number(parts[3])) : 0;
    if (Number.isFinite(beat) && Number.isFinite(ratio) && Number.isFinite(dur)) {
      out.push([beat, ratio, Math.max(0, dur), unit === 1 ? 1 : 0]);
    }
  }
  out.sort((a, b) => a[0] - b[0]);
  const dedup = [];
  for (const it of out) {
    if (dedup.length && Math.abs(dedup[dedup.length - 1][0] - it[0]) < 1e-6) {
      dedup[dedup.length - 1] = it;
    } else {
      dedup.push(it);
    }
  }
  return dedup;
}

function classifyChart(stepstype, meterRaw, descRaw) {
  const st = String(stepstype || "").trim().toLowerCase();
  if (!["pump-single", "pump-double", "pump-halfdouble", "pump-routine"].includes(st)) {
    return null;
  }
  const desc = unescapeSsc(descRaw || "").trim();
  const meterNum = meterRaw && meterRaw.trim() ? Math.trunc(Number(meterRaw.trim())) : 0;
  const meter = Number.isFinite(meterNum) ? meterNum : 0;

  let isUnofficial = UNOFFICIAL_RE.test(desc);
  const coopM = COOP_RE.exec(desc);
  const isCoop = st === "pump-routine" || coopM !== null;
  if (isCoop) {
    let players = 2;
    const up = desc.toUpperCase();
    if (coopM && coopM[1]) players = Number(coopM[1]);
    else if (up.includes("3P") || up.includes("COOP 3") || up.includes("CO-OPX3")) players = 3;
    else if (up.includes("4P") || up.includes("COOP 4") || up.includes("CO-OPX4")) players = 4;
    const chartType = `c${players}`;
    const label = `CO-OPx${players}`;
    return {
      index: -1,
      stepstype: st,
      chart_type: chartType,
      meter,
      label,
      desc: desc || label,
      is_official: !isUnofficial,
      coop_players: players,
    };
  }

  let chartType = "d";
  let label = meter > 0 ? `D${meter}` : desc || "D";
  if (st === "pump-single") {
    chartType = "s";
    label = meter > 0 ? `S${meter}` : desc || "S";
  } else if (st === "pump-halfdouble") {
    chartType = "hd";
    label = meter > 0 ? `D${meter}` : desc || "HD";
  }

  if (!isUnofficial && desc && meter > 0) {
    const upperD = desc.toUpperCase().replace(/\s+/g, "");
    const m2 = String(meter).padStart(2, "0");
    const stdSet = new Set([`S${meter}`, `D${meter}`, `SP${meter}`, `DP${meter}`, `S${m2}`, `D${m2}`, `HD${meter}`]);
    if (!stdSet.has(upperD)) {
      let cleanedD = desc
        .replace(/\b(XX|PHOENIX|PRIME|PRIME2|FIESTA|FIESTA2|EX|INFINITY|PRO|PRO2|NX|NX2|NXA|arcade|NEW|OLD)\b/gi, "")
        .replace(/[\s\(\)\[\]\-_:/+]/g, "")
        .toUpperCase();
      if (cleanedD && !stdSet.has(cleanedD)) {
        isUnofficial = true;
      }
    }
  }

  return {
    index: -1,
    stepstype: st,
    chart_type: chartType,
    meter,
    label,
    desc: desc || label,
    is_official: !isUnofficial,
    coop_players: 0,
  };
}

export function parseSscHeader(text) {
  const parts = String(text || "").split("#NOTEDATA:;");
  const hdr = parseTags(parts[0]);
  const title = unescapeSsc(hdr.TITLE || "").trim();
  const title_translit = unescapeSsc(hdr.TITLETRANSLIT || "").trim();
  const artist = unescapeSsc(hdr.ARTIST || "").trim();
  const offset = Number(hdr.OFFSET || 0) || 0;
  const charts = [];
  for (let i = 1; i < parts.length; i++) {
    const tags = parseTags(parts[i], true);
    const summary = classifyChart(tags.STEPSTYPE, tags.METER, tags.DESCRIPTION);
    if (!summary) continue;
    summary.index = i - 1;
    charts.push(summary);
  }
  return { title, title_translit, artist, offset, charts };
}

class TimingMap {
  constructor(offset, bpms, stops, delays, warps) {
    this.offset = offset;
    const validBpms = bpms.filter(([, b]) => b > 1e-3);
    this.bpmMap = validBpms.length ? validBpms : [[0, 120]];
    this.stops = stops.filter(([, d]) => d > 1e-6);
    this.delays = delays.filter(([, d]) => d > 1e-6);
    const rawWarps = warps.filter(([, l]) => l > 1e-6).sort((a, b) => a[0] - b[0]);

    const intervals = [];
    for (const [wb, wl] of rawWarps) {
      const we = wb + wl;
      if (intervals.length && wb <= intervals[intervals.length - 1][1] + 1e-6) {
        intervals[intervals.length - 1][1] = Math.max(intervals[intervals.length - 1][1], we);
      } else {
        intervals.push([wb, we]);
      }
    }
    this.warpIntervals = intervals;

    const beatsSet = new Set([0]);
    for (const [b] of this.bpmMap) if (b >= 0) beatsSet.add(b);
    for (const [b] of this.stops) if (b >= 0) beatsSet.add(b);
    for (const [b] of this.delays) if (b >= 0) beatsSet.add(b);
    for (const [ws, we] of this.warpIntervals) {
      if (ws >= 0) beatsSet.add(ws);
      if (we >= 0) beatsSet.add(we);
    }

    this.stopMap = new Map(this.stops.map(([b, d]) => [b.toFixed(6), d]));
    this.delayMap = new Map(this.delays.map(([b, d]) => [b.toFixed(6), d]));
    this.eventBeats = Array.from(beatsSet).sort((a, b) => a - b);

    this.segTArrive = [];
    this.segTNote = [];
    this.segTDepart = [];
    this.segBpm = [];
    this.segWarped = [];
    this.pauseIntervals = [];

    let tCur = -this.offset;
    let prevBeat = 0;
    for (let i = 0; i < this.eventBeats.length; i++) {
      const b = this.eventBeats[i];
      if (i > 0) {
        const mid = 0.5 * (prevBeat + b);
        if (!this.isBeatWarped(mid)) {
          tCur += (b - prevBeat) * (60 / this.bpmAtBeat(prevBeat));
        }
      }
      const tArrive = tCur;
      const key = b.toFixed(6);
      const delayS = !this.isBeatWarpedStrict(b) ? this.delayMap.get(key) || 0 : 0;
      if (delayS > 0) {
        this.pauseIntervals.push([tCur, tCur + delayS]);
        tCur += delayS;
      }
      const tNote = tCur;
      const stopS = !this.isBeatWarpedStrict(b) ? this.stopMap.get(key) || 0 : 0;
      if (stopS > 0) {
        this.pauseIntervals.push([tCur, tCur + stopS]);
        tCur += stopS;
      }
      const tDepart = tCur;
      this.segTArrive.push(tArrive);
      this.segTNote.push(tNote);
      this.segTDepart.push(tDepart);
      this.segBpm.push(this.bpmAtBeat(b));
      this.segWarped.push(this.isBeatWarped(b + 1e-6));
      prevBeat = b;
    }
  }

  isBeatWarped(beat) {
    for (const [ws, we] of this.warpIntervals) {
      if (beat >= ws - 1e-6 && beat < we - 1e-6) return true;
    }
    return false;
  }

  isBeatWarpedStrict(beat) {
    for (const [ws, we] of this.warpIntervals) {
      if (beat > ws + 1e-6 && beat < we - 1e-6) return true;
    }
    return false;
  }

  bpmAtBeat(beat) {
    let bpm = this.bpmMap[0][1];
    for (const [b, val] of this.bpmMap) {
      if (b <= beat + 1e-6) bpm = val;
      else break;
    }
    return bpm;
  }

  beatToTime(beat) {
    if (beat <= 0) return -this.offset + beat * (60 / this.bpmMap[0][1]);
    let lo = 0;
    let hi = this.eventBeats.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.eventBeats[mid] <= beat + 1e-6) lo = mid + 1;
      else hi = mid;
    }
    const idx = Math.max(0, lo - 1);
    const eb = this.eventBeats[idx];
    if (Math.abs(beat - eb) <= 1e-6) return this.segTNote[idx];
    if (this.segWarped[idx]) return this.segTDepart[idx];
    return this.segTDepart[idx] + (beat - eb) * (60 / this.segBpm[idx]);
  }

  timeToBeat(tSec) {
    if (tSec <= this.segTNote[0]) {
      return Math.max(0, (tSec + this.offset) * (this.bpmMap[0][1] / 60));
    }
    const n = this.eventBeats.length;
    for (let i = 0; i < n - 1; i++) {
      const t0 = this.segTDepart[i];
      const t1 = this.segTArrive[i + 1];
      if (tSec < this.segTNote[i] || tSec <= t0) return this.eventBeats[i];
      if (tSec <= t1) {
        if (this.segWarped[i]) return this.eventBeats[i + 1];
        return this.eventBeats[i] + (tSec - t0) * (this.segBpm[i] / 60);
      }
    }
    const last = n - 1;
    const t0 = this.segTDepart[last];
    if (tSec <= t0) return this.eventBeats[last];
    return this.eventBeats[last] + (tSec - t0) * (this.segBpm[last] / 60);
  }

  isPausedAtTime(tSec) {
    for (const [p0, p1] of this.pauseIntervals) {
      if (tSec >= p0 - 1e-5 && tSec < p1 - 1e-5) return true;
    }
    return false;
  }
}

function tokenizeNoteRow(line) {
  const tokens = [];
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === " " || ch === "\t" || ch === "\r" || ch === "\n") continue;
    if (ch === "{") {
      const close = line.indexOf("}", i);
      if (close >= 0) {
        tokens.push(line.slice(i, close + 1));
        i = close;
        continue;
      }
    }
    tokens.push(ch);
  }
  return tokens;
}

function decodeToken(tok) {
  if (tok.length === 1) return tok;
  if (tok.startsWith("{") && tok.endsWith("}")) {
    const parts = tok.slice(1, -1).split("|");
    const base = (parts[0] || "").trim();
    const attrs = parts.slice(1).join("").toLowerCase();
    if (attrs.includes("f")) return null;
    return base ? base[0] : null;
  }
  return tok[0];
}

function stepValueAt(pairs, beat, fallback) {
  let val = fallback;
  for (const [b, v] of pairs) {
    if (b <= beat + 1e-6) val = v;
    else break;
  }
  return val;
}

function speedAt(speeds, timing, beat, tSec) {
  if (!speeds.length) return 1;
  let prev = 1;
  for (const [b, ratio, dur, unit] of speeds) {
    if (beat + 1e-6 < b) return prev;
    if (dur <= 1e-6) {
      prev = ratio;
      continue;
    }
    if (unit === 1) {
      const ts = timing.beatToTime(b);
      const te = ts + dur;
      if (tSec < te - 1e-6) {
        const u = Math.max(0, Math.min(1, (tSec - ts) / dur));
        return prev + (ratio - prev) * u;
      }
      prev = ratio;
    } else {
      const be = b + dur;
      if (beat < be - 1e-6) {
        const u = Math.max(0, Math.min(1, (beat - b) / dur));
        return prev + (ratio - prev) * u;
      }
      prev = ratio;
    }
  }
  return prev;
}

function buildRelScrollSegments(timing, scrolls, speeds, noteTimes, maxT) {
  if (maxT <= 0) return { segments: [[0, 1, 1]], refRate: 1 };
  const step = 0.05;
  const nPts = Math.max(2, Math.ceil(maxT / step) + 1);
  const times = [];
  const rawRates = [];
  for (let i = 0; i < nPts; i++) {
    const t = Math.min(maxT, i * step);
    times.push(t);
    if (timing.isPausedAtTime(t)) {
      rawRates.push(0);
      continue;
    }
    const b = timing.timeToBeat(t);
    const rate = timing.bpmAtBeat(b) * stepValueAt(scrolls, b, 1) * speedAt(speeds, timing, b, t);
    rawRates.push(Math.max(0, rate));
  }

  let refSamples = [];
  for (const nt of noteTimes) {
    if (timing.isPausedAtTime(nt)) continue;
    const b = timing.timeToBeat(nt);
    const bpm = timing.bpmAtBeat(b);
    const scr = stepValueAt(scrolls, b, 1);
    if (bpm >= 5000 || scr >= 20) continue;
    const r = bpm * scr * speedAt(speeds, timing, b, nt);
    if (r > 1e-3) refSamples.push(r);
  }
  if (!refSamples.length) refSamples = rawRates.filter((r) => r > 1e-3);
  if (!refSamples.length) return { segments: [[0, maxT, 1]], refRate: 1 };

  refSamples.sort((a, b) => a - b);
  const refRate = refSamples[refSamples.length >> 1];
  const normRates = [];
  let prevNorm = 1;
  for (const r of rawRates) {
    if (r <= 0) {
      normRates.push(0);
    } else {
      const nr = r / refRate;
      if (nr > 4) {
        normRates.push(prevNorm);
      } else {
        normRates.push(nr);
        prevNorm = nr;
      }
    }
  }

  const segments = [];
  let segStart = times[0];
  let segSum = normRates[0];
  let segCnt = 1;
  let segAnchor = normRates[0];
  for (let i = 1; i < nPts; i++) {
    const val = normRates[i];
    const t = times[i];
    if (Math.abs(val - segAnchor) <= Math.max(0.03, 0.04 * Math.max(segAnchor, val))) {
      segSum += val;
      segCnt++;
    } else {
      segments.push([Number(segStart.toFixed(4)), Number(t.toFixed(4)), Number((segSum / segCnt).toFixed(4))]);
      segStart = t;
      segSum = val;
      segCnt = 1;
      segAnchor = val;
    }
  }
  segments.push([
    Number(segStart.toFixed(4)),
    Number((maxT + 2).toFixed(4)),
    Number((segSum / segCnt).toFixed(4)),
  ]);
  return { segments, refRate };
}

function dedupPlayerNotes(notes, minSepSec = 0.02) {
  const ordered = [...notes].sort(
    (a, b) => a.time_sec - b.time_sec || a.lane - b.lane || a.id.localeCompare(b.id)
  );
  const out = [];
  const lastByLane = new Map();
  for (const n of ordered) {
    const prev = lastByLane.get(n.lane);
    if (prev && n.time_sec - prev.time_sec < minSepSec) {
      if (n.kind === "hold" && (prev.kind !== "hold" || (n.end_sec || 0) > (prev.end_sec || 0))) {
        prev.kind = "hold";
        prev.end_sec = n.end_sec;
      }
      continue;
    }
    out.push(n);
    lastByLane.set(n.lane, n);
  }
  return out;
}

function mergeBeatIntervals(pairs) {
  const intervals = [];
  const sorted = [...pairs].sort((a, b) => a[0] - b[0]);
  for (const [sb, sl] of sorted) {
    if (sl <= 1e-6) continue;
    const se = sb + sl;
    if (intervals.length && sb <= intervals[intervals.length - 1][1] + 1e-6) {
      intervals[intervals.length - 1][1] = Math.max(intervals[intervals.length - 1][1], se);
    } else {
      intervals.push([sb, se]);
    }
  }
  return intervals;
}

function isInBeatIntervals(beat, intervals) {
  for (const [s, e] of intervals) {
    if (beat >= s - 1e-6 && beat < e - 1e-6) return true;
  }
  return false;
}

function parseGridNotes(
  gridText,
  timing,
  rawLanes,
  laneMap,
  isCoop,
  fixedPlayer = null,
  fakeIntervals = null
) {
  const cleaned = stripComments(gridText);
  const measures = cleaned.split(",");
  const notesByPlayer = {};
  const openHolds = new Map(); // key -> { head, rawStartT }
  let seq = 0;
  let maxT = 0;

  const closeHold = (entry, tSec) => {
    const { head, rawStartT } = entry;
    if (tSec - rawStartT < 0.02) {
      head.kind = "tap";
      head.end_sec = null;
    } else {
      head.end_sec = Number(Math.max(head.time_sec + 0.04, tSec).toFixed(4));
      if (head.end_sec > maxT) maxT = head.end_sec;
    }
  };

  const addNote = (player, lane, tSec, kind) => {
    seq++;
    if (tSec > maxT) maxT = tSec;
    const note = {
      id: `ssc_${player}_${seq}`,
      lane,
      time_sec: Number(Math.max(0, tSec).toFixed(4)),
      end_sec: null,
      kind,
      confidence: 1.0,
      source: "simfile",
    };
    if (!notesByPlayer[player]) notesByPlayer[player] = [];
    notesByPlayer[player].push(note);
    return note;
  };

  for (let mIdx = 0; mIdx < measures.length; mIdx++) {
    const rows = measures[mIdx]
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!rows.length) continue;
    const nRows = rows.length;
    for (let rIdx = 0; rIdx < nRows; rIdx++) {
      const beat = mIdx * 4 + (rIdx * 4) / nRows;
      if (timing.isBeatWarpedStrict(beat)) continue;
      if (fakeIntervals && fakeIntervals.length && isInBeatIntervals(beat, fakeIntervals)) continue;
      const tSec = timing.beatToTime(beat);
      const tokens = tokenizeNoteRow(rows[rIdx]);
      if (tokens.length < rawLanes) continue;
      for (let rawLane = 0; rawLane < rawLanes; rawLane++) {
        const code = decodeToken(tokens[rawLane]);
        if (!code || "0MFKL".includes(code)) continue;
        const lane = laneMap ? laneMap[rawLane] : rawLane;
        if (isCoop && !fixedPlayer) {
          if (COOP_TAP_PLAYER[code]) {
            addNote(COOP_TAP_PLAYER[code], lane, tSec, "tap");
          } else if (COOP_HOLD_PLAYER[code]) {
            const p = COOP_HOLD_PLAYER[code];
            const key = `${p}:${lane}`;
            if (openHolds.has(key)) {
              const prev = openHolds.get(key);
              openHolds.delete(key);
              closeHold(prev, tSec);
            }
            openHolds.set(key, { head: addNote(p, lane, tSec, "hold"), rawStartT: tSec });
          } else if (code === "1") {
            addNote("p1", lane, tSec, "tap");
          } else if (code === "2" || code === "4") {
            const key = `p1:${lane}`;
            if (openHolds.has(key)) {
              const prev = openHolds.get(key);
              openHolds.delete(key);
              closeHold(prev, tSec);
            }
            openHolds.set(key, { head: addNote("p1", lane, tSec, "hold"), rawStartT: tSec });
          } else if (code === "3") {
            for (const pk of ["p1", "p2", "p3", "p4"]) {
              const key = `${pk}:${lane}`;
              if (openHolds.has(key)) {
                const entry = openHolds.get(key);
                openHolds.delete(key);
                closeHold(entry, tSec);
                break;
              }
            }
          }
        } else {
          const p = fixedPlayer || "main";
          if ("1XYZW".includes(code)) {
            addNote(p, lane, tSec, "tap");
          } else if ("24xyzw".includes(code)) {
            const key = `${p}:${lane}`;
            if (openHolds.has(key)) {
              const prev = openHolds.get(key);
              openHolds.delete(key);
              closeHold(prev, tSec);
            }
            openHolds.set(key, { head: addNote(p, lane, tSec, "hold"), rawStartT: tSec });
          } else if (code === "3") {
            const key = `${p}:${lane}`;
            if (openHolds.has(key)) {
              const entry = openHolds.get(key);
              openHolds.delete(key);
              closeHold(entry, tSec);
            }
          }
        }
      }
    }
  }

  for (const { head } of openHolds.values()) {
    head.end_sec = Number((head.time_sec + 0.2).toFixed(4));
    if (head.end_sec > maxT) maxT = head.end_sec;
  }

  for (const [pk, plist] of Object.entries(notesByPlayer)) {
    notesByPlayer[pk] = dedupPlayerNotes(plist);
  }

  return { notesByPlayer, maxT };
}

export function parseSscChart(text, chartIndex) {
  const parts = String(text || "").split("#NOTEDATA:;");
  if (chartIndex < 0 || chartIndex >= parts.length - 1) {
    throw new Error(`SSC chart_index out of range: ${chartIndex}`);
  }
  const hdr = parseTags(parts[0]);
  const chRaw = parts[chartIndex + 1];
  const ch = parseTags(chRaw, true);

  const summary = classifyChart(ch.STEPSTYPE, ch.METER, ch.DESCRIPTION);
  if (!summary) {
    throw new Error(`Unsupported SSC chart stepstype: ${ch.STEPSTYPE || ""}`);
  }

  const pick = (tag) => (ch[tag] && ch[tag].trim() ? ch[tag] : hdr[tag] || "");
  const offset = Number(pick("OFFSET") || 0) || 0;
  const timing = new TimingMap(
    offset,
    parsePairs(pick("BPMS")),
    parsePairs(pick("STOPS")),
    parsePairs(pick("DELAYS")),
    parsePairs(pick("WARPS"))
  );
  const scrolls = parsePairs(pick("SCROLLS"));
  // Drop extreme blink/teleport #SPEEDS gimmick spikes (>4x or <0.05x) while keeping musical SV ramps
  const speeds = parseSpeeds(pick("SPEEDS")).filter((sp) => sp[1] >= 0.05 && sp[1] <= 4.0);
  const fakeIntervals = mergeBeatIntervals(parsePairs(pick("FAKES")));

  const nm = /#NOTES:\s*([\s\S]*)/.exec(chRaw);
  if (!nm) throw new Error(`No #NOTES section found in chart ${chartIndex}`);
  let notesBody = nm[1];
  const semiIdx = notesBody.indexOf(";");
  if (semiIdx >= 0) notesBody = notesBody.slice(0, semiIdx);

  const st = summary.stepstype;
  const rawLanes = st === "pump-single" ? 5 : st === "pump-halfdouble" ? 6 : 10;
  const laneMap = st === "pump-halfdouble" ? HALFDOUBLE_TO_DOUBLE : null;
  const mode = st === "pump-single" ? "single" : "double";
  const nLanes = mode === "single" ? 5 : 10;
  const isCoop = summary.chart_type.startsWith("c") || /[XYZ]/.test(notesBody);

  let notesByPlayer = {};
  let maxT = 0;
  if (notesBody.includes("&") && st === "pump-routine") {
    const blocks = notesBody.split("&");
    for (let i = 0; i < blocks.length; i++) {
      const res = parseGridNotes(
        blocks[i],
        timing,
        rawLanes,
        laneMap,
        true,
        `p${i + 1}`,
        fakeIntervals
      );
      Object.assign(notesByPlayer, res.notesByPlayer);
      maxT = Math.max(maxT, res.maxT);
    }
  } else {
    const res = parseGridNotes(notesBody, timing, rawLanes, laneMap, isCoop, null, fakeIntervals);
    notesByPlayer = res.notesByPlayer;
    maxT = res.maxT;
  }

  const allNotes = Object.values(notesByPlayer).flat();
  const noteTimes = allNotes.map((n) => n.time_sec).sort((a, b) => a - b);
  const pCount = Object.keys(notesByPlayer).length;
  const chartType = isCoop && pCount >= 2 ? `c${Math.max(2, pCount)}` : summary.chart_type;
  const { segments, refRate } = buildRelScrollSegments(timing, scrolls, speeds, noteTimes, maxT);

  return {
    title: unescapeSsc(hdr.TITLE || "").trim(),
    artist: unescapeSsc(hdr.ARTIST || "").trim(),
    stepstype: st,
    meter: summary.meter,
    desc: summary.desc,
    chart_type: chartType,
    mode,
    n_lanes: nLanes,
    coop_players: isCoop ? pCount : 0,
    duration_sec: Number(maxT.toFixed(4)),
    notes_by_player: notesByPlayer,
    rel_scroll_segments: segments,
    ref_scroll_rate: refRate,
  };
}
