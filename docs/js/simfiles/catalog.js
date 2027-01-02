import { t } from "../i18n.js";
import { unescapeSsc } from "./parser.js";

const DEFAULT_RAW_BASE =
  "https://raw.githubusercontent.com/rayden-61/PIU-Simfiles/stepp1-phoenix/";

const BRACKET_TAG_RE = /\[[^\]]*\]/g;
const PAREN_RE = /\(([^)]*)\)/g;
const DIFF_TOKEN_RE =
  /\b(?:CO[\s\-_]?OP\s*(?:X?\s*[234]\s*P?|\(\s*[234]\s*\))?|SP\s*\d{1,2}|DP\s*\d{1,2}|[SD]\s*\d{1,2}|HD\s*\d{1,2})\b/gi;
const NON_ALNUM_RE = /[^a-z0-9가-힣]+/g;
const VARIANT_SHORT_RE = /\[?\s*short\s*cut\s*\]?/i;
const VARIANT_FULL_RE = /\[?\s*full\s*song\s*\]?/i;
const VARIANT_REMIX_RE = /\[?\s*remix\s*\]?/i;

let cachedIndex = null;
let indexPromise = null;
const sscTextCache = new Map();

function detectVariant(text) {
  if (VARIANT_SHORT_RE.test(text)) return "short_cut";
  if (VARIANT_FULL_RE.test(text)) return "full_song";
  if (VARIANT_REMIX_RE.test(text)) return "remix";
  return "arcade";
}

function normKey(text) {
  let t = unescapeSsc(text || "").normalize("NFKC").toLowerCase();
  t = t
    .replace(VARIANT_SHORT_RE, " ")
    .replace(VARIANT_FULL_RE, " ")
    .replace(VARIANT_REMIX_RE, " ")
    .replace(NON_ALNUM_RE, "");
  return t;
}

function seqRatio(a, b) {
  if (!a || !b) return 0;
  if (a === b) return 1;
  // Fast Dice / bigram similarity close to SequenceMatcher ratio for short song titles
  const la = a.length;
  const lb = b.length;
  if (la < 2 || lb < 2) return a === b ? 1 : 0;
  const dp = new Uint16Array((lb + 1));
  const m = Array.from({ length: la + 1 }, () => new Uint16Array(lb + 1));
  for (let i = 1; i <= la; i++) {
    for (let j = 1; j <= lb; j++) {
      if (a[i - 1] === b[j - 1]) m[i][j] = m[i - 1][j - 1] + 1;
      else m[i][j] = Math.max(m[i - 1][j], m[i][j - 1]);
    }
  }
  void dp;
  return (2 * m[la][lb]) / (la + lb);
}

export function normalizeTitle(rawTitle) {
  const t = unescapeSsc(rawTitle || "").normalize("NFKC").trim();
  const variant = detectVariant(t);
  const cleaned = t.replace(BRACKET_TAG_RE, " ");
  const parens = [];
  PAREN_RE.lastIndex = 0;
  let m;
  while ((m = PAREN_RE.exec(cleaned)) !== null) {
    const inner = (m[1] || "").trim();
    if (!inner || /^\d+$/.test(inner)) continue;
    if (/SHD\d+|EZ2ON|BEMANI|OFFICIAL|VER\./i.test(inner)) continue;
    parens.push(inner);
  }
  const outer = cleaned
    .replace(PAREN_RE, " ")
    .replace(DIFF_TOKEN_RE, " ")
    .replace(/[,/|]+/g, " ")
    .trim();

  const candidates = [];
  const seen = new Set();
  for (const rawC of [outer, ...parens]) {
    const k = normKey(rawC);
    if (k && !seen.has(k)) {
      seen.add(k);
      candidates.push(k);
    }
  }
  return { candidates, variant };
}

export async function loadSimfileIndex(url = "./simfiles_index.json") {
  if (cachedIndex) return cachedIndex;
  if (!indexPromise) {
    indexPromise = fetch(url)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && Array.isArray(data.songs)) cachedIndex = data;
        return cachedIndex;
      })
      .catch(() => null);
  }
  return indexPromise;
}

export async function fetchSscText(songPath, index = null) {
  if (!songPath) throw new Error(t("simfile.empty_path", null, "SSC 경로가 비어 있습니다."));
  if (sscTextCache.has(songPath)) return sscTextCache.get(songPath);
  const branch = index?.branch || "stepp1-phoenix";
  const repo = index?.repo || "rayden-61/PIU-Simfiles";
  const base =
    repo === "rayden-61/PIU-Simfiles" && branch === "stepp1-phoenix"
      ? DEFAULT_RAW_BASE
      : `https://raw.githubusercontent.com/${repo}/${branch}/`;
  const encodedPath = songPath
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  const res = await fetch(`${base}${encodedPath}`);
  if (!res.ok) {
    throw new Error(
      t("simfile.fetch_failed", { status: res.status, path: songPath }, `SSC 파일을 불러오지 못했습니다 (${res.status}): ${songPath}`)
    );
  }
  const text = await res.text();
  sscTextCache.set(songPath, text);
  return text;
}

export function searchSongs(index, query = "", mode = null, limit = 25) {
  if (!index || !Array.isArray(index.songs)) return [];
  const q = normKey(query);
  const rawQ = String(query || "").trim().toLowerCase();
  const scored = [];
  for (const song of index.songs) {
    if (mode === "single" && !song.charts.some((c) => c.t === "s")) continue;
    if (mode === "double" && !song.charts.some((c) => c.t === "d" || c.t === "hd")) continue;
    if (mode === "coop" && !song.charts.some((c) => c.t.startsWith("c"))) continue;
    if (!q) {
      scored.push([0, song]);
      continue;
    }
    const tNorm = normKey(song.title);
    const tlNorm = normKey(song.title_translit || "");
    const arNorm = normKey(song.artist || "");
    const srL = String(song.series || "").toLowerCase();
    let score = 0;
    if (q === tNorm || (tlNorm && q === tlNorm)) score = 100;
    else if (tNorm.startsWith(q) || (tlNorm && tlNorm.startsWith(q))) score = 80;
    else if (tNorm.includes(q) || (tlNorm && tlNorm.includes(q))) score = 60;
    else if (arNorm.includes(q) || (rawQ && srL.includes(rawQ))) score = 35;
    else {
      let sim = seqRatio(q, tNorm);
      if (tlNorm) sim = Math.max(sim, seqRatio(q, tlNorm));
      if (sim >= 0.65) score = sim * 50;
    }
    if (score > 0) {
      if (song.variant === "arcade") score += 1;
      scored.push([score, song]);
    }
  }
  scored.sort((a, b) => b[0] - a[0] || a[1].title.toLowerCase().localeCompare(b[1].title.toLowerCase()));
  return scored.slice(0, limit).map(([, s]) => s);
}

function parseHintToken(hint) {
  const h = String(hint || "").trim().toUpperCase().replace(/[\s\-]/g, "");
  if (h.startsWith("COOP")) {
    const m = /([234])/.exec(h);
    return [m ? `c${m[1]}` : "c2", 0];
  }
  const m = /^([SD])P?(\d{1,2})$/.exec(h);
  if (m) return [m[1] === "S" ? "s" : "d", Number(m[2])];
  return null;
}

function findOfficialChart(charts, wantType, wantMeter = 0) {
  const cands = charts.filter((c) => c.o === 1);
  if (wantType.startsWith("c")) {
    return cands.find((c) => c.t === wantType) || null;
  }
  if (wantType === "s") {
    return cands.find((c) => c.t === "s" && (wantMeter <= 0 || c.m === wantMeter)) || null;
  }
  if (wantType === "d") {
    const hits = cands.filter((c) => (c.t === "d" || c.t === "hd") && (wantMeter <= 0 || c.m === wantMeter));
    hits.sort((a, b) => (a.t === "d" ? 0 : 1) - (b.t === "d" ? 0 : 1));
    return hits[0] || null;
  }
  return null;
}

export function matchVideoToSimfile(index, title, difficultyHints = [], layout = null) {
  if (!index || !Array.isArray(index.songs) || !title) return null;
  if (/\b(UCS|FEFEMZ|SHD\d+|EZ2ON|CUSTOM)\b/i.test(title)) return null;

  const { candidates, variant: wantVariant } = normalizeTitle(title);
  if (!candidates.length) return null;

  let parsedHints = (difficultyHints || []).map(parseHintToken).filter(Boolean);
  if (!parsedHints.length) {
    DIFF_TOKEN_RE.lastIndex = 0;
    let m;
    while ((m = DIFF_TOKEN_RE.exec(title)) !== null) {
      const ph = parseHintToken(m[0]);
      if (ph) parsedHints.push(ph);
    }
  }

  const scored = [];
  for (const song of index.songs) {
    const songNames = [normKey(song.title)];
    if (song.title_translit) songNames.push(normKey(song.title_translit));
    const valid = songNames.filter(Boolean);
    if (!valid.length) continue;

    let best = 0;
    for (const ck of candidates) {
      for (const sn of valid) {
        if (ck === sn) best = Math.max(best, 1);
        else if (
          ck.length >= 4 &&
          sn.length >= 4 &&
          ((sn.includes(ck) && ck.length / sn.length >= 0.72) ||
            (ck.includes(sn) && sn.length / ck.length >= 0.72))
        ) {
          best = Math.max(best, 0.92);
        } else {
          const r = seqRatio(ck, sn);
          if (r >= 0.82) best = Math.max(best, r);
        }
      }
    }
    if (best < 0.82) continue;
    best += song.variant === wantVariant ? 0.15 : -0.25;
    if (best >= 0.8) scored.push([best, song]);
  }
  if (!scored.length) return null;
  scored.sort((a, b) => b[0] - a[0]);

  const lt = layout ? layout.layout_type : null;
  for (const [score, song] of scored.slice(0, 8)) {
    const charts = song.charts;
    if (lt === "coop_2" || lt === "coop_3") {
      const ch = findOfficialChart(charts, lt === "coop_2" ? "c2" : "c3");
      if (ch) return { song, chart_assignments: { coop: ch.i }, score };
      continue;
    }
    if (lt === "dual_single" && layout) {
      const sHints = parsedHints.filter(([t, m]) => t === "s" && m > 0).map(([, m]) => m);
      if (sHints.length >= 2) {
        const c0 = findOfficialChart(charts, "s", sHints[0]);
        const c1 = findOfficialChart(charts, "s", sHints[1]);
        if (c0 && c1) {
          return {
            song,
            chart_assignments: { [layout.playfields[0].id]: c0.i, [layout.playfields[1].id]: c1.i },
            score,
          };
        }
      } else if (sHints.length === 1) {
        const c0 = findOfficialChart(charts, "s", sHints[0]);
        if (c0) {
          return {
            song,
            chart_assignments: { [layout.playfields[0].id]: c0.i, [layout.playfields[1].id]: c0.i },
            score,
          };
        }
      }
      continue;
    }
    if (lt === "double" && layout) {
      const dHints = parsedHints.filter(([t, m]) => t === "d" && m > 0).map(([, m]) => m);
      if (dHints.length) {
        const ch = findOfficialChart(charts, "d", dHints[0]);
        if (ch) return { song, chart_assignments: { [layout.playfields[0].id]: ch.i }, score };
      }
      continue;
    }
    if (lt === "single_solo" && layout) {
      const sHints = parsedHints.filter(([t, m]) => t === "s" && m > 0).map(([, m]) => m);
      if (sHints.length) {
        const ch = findOfficialChart(charts, "s", sHints[0]);
        if (ch) return { song, chart_assignments: { [layout.playfields[0].id]: ch.i }, score };
      }
      continue;
    }
    if (parsedHints.length) {
      const coopHint = parsedHints.find(([t]) => t.startsWith("c"));
      if (coopHint) {
        const ch = findOfficialChart(charts, coopHint[0]);
        if (ch) return { song, chart_assignments: { coop: ch.i }, score };
      } else {
        const sHints = parsedHints.filter(([t, m]) => t === "s" && m > 0).map(([, m]) => m);
        const dHints = parsedHints.filter(([t, m]) => t === "d" && m > 0).map(([, m]) => m);
        if (sHints.length >= 2) {
          const c0 = findOfficialChart(charts, "s", sHints[0]);
          const c1 = findOfficialChart(charts, "s", sHints[1]);
          if (c0 && c1) return { song, chart_assignments: { p1: c0.i, p2: c1.i }, score };
        } else if (sHints.length === 1) {
          const c0 = findOfficialChart(charts, "s", sHints[0]);
          if (c0) return { song, chart_assignments: { p1: c0.i }, score };
        } else if (dHints.length === 1) {
          const c0 = findOfficialChart(charts, "d", dHints[0]);
          if (c0) return { song, chart_assignments: { double: c0.i }, score };
        }
      }
    }
  }
  return null;
}
