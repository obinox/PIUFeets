from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from piufeets.models import LayoutData
from piufeets.simfiles.parser import parse_ssc_header, unescape_ssc

DEFAULT_REPO = "rayden-61/PIU-Simfiles"
DEFAULT_BRANCH = "stepp1-phoenix"

_BRACKET_TAG_RE = re.compile(r"\[[^\]]*\]")
_PAREN_RE = re.compile(r"\(([^)]*)\)")
_DIFF_TOKEN_RE = re.compile(
    r"\b(?:CO[\s\-_]?OP\s*(?:X?\s*[234]\s*P?|\(\s*[234]\s*\))?|SP\s*\d{1,2}|DP\s*\d{1,2}|[SD]\s*\d{1,2}|HD\s*\d{1,2})\b",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9가-힣]+")
_VARIANT_SHORT_RE = re.compile(r"\[?\s*short\s*cut\s*\]?", re.IGNORECASE)
_VARIANT_FULL_RE = re.compile(r"\[?\s*full\s*song\s*\]?", re.IGNORECASE)
_VARIANT_REMIX_RE = re.compile(r"\[?\s*remix\s*\]?", re.IGNORECASE)


def get_simfiles_dir() -> Path:
    return Path(os.environ.get("PIU_SIMFILES_DIR", "data/PIU-Simfiles"))


def _detect_variant(text: str) -> str:
    if _VARIANT_SHORT_RE.search(text):
        return "short_cut"
    if _VARIANT_FULL_RE.search(text):
        return "full_song"
    if _VARIANT_REMIX_RE.search(text):
        return "remix"
    return "arcade"


def _norm_key(text: str) -> str:
    t = unicodedata.normalize("NFKC", unescape_ssc(text or "")).lower()
    t = _VARIANT_SHORT_RE.sub(" ", t)
    t = _VARIANT_FULL_RE.sub(" ", t)
    t = _VARIANT_REMIX_RE.sub(" ", t)
    t = _NON_ALNUM_RE.sub("", t)
    return t


def normalize_title(raw_title: str) -> tuple[list[str], str]:
    """
    Extract normalized candidate title strings and variant tag from a YouTube/local video title.
    Handles both 'Euphorianic (유포리아닉) S16, S19' and '판매왕 (King of Sales) D23'.
    """
    t = unicodedata.normalize("NFKC", unescape_ssc(raw_title or "")).strip()
    variant = _detect_variant(t)
    # Remove [PUMP IT UP ...] or [FEFEMZ*] tags
    cleaned = _BRACKET_TAG_RE.sub(" ", t)
    # Collect parenthetical aliases before stripping them
    parens: list[str] = []
    for m in _PAREN_RE.finditer(cleaned):
        inner = m.group(1).strip()
        if not inner:
            continue
        # Ignore pure CO-OP count like "(2)" or "(3)"
        if re.fullmatch(r"\d+", inner):
            continue
        if re.search(r"SHD\d+|EZ2ON|BEMANI|OFFICIAL|VER\.", inner, re.IGNORECASE):
            continue
        parens.append(inner)
    outer = _PAREN_RE.sub(" ", cleaned)
    # Remove trailing difficulty specs & punctuation
    outer = _DIFF_TOKEN_RE.sub(" ", outer)
    outer = re.sub(r"[,/|]+", " ", outer).strip()

    candidates: list[str] = []
    seen: set[str] = set()
    for raw_c in [outer, *parens]:
        k = _norm_key(raw_c)
        if k and k not in seen:
            seen.add(k)
            candidates.append(k)
    return candidates, variant


def build_simfile_index(simfiles_dir: Path | None = None) -> dict[str, Any]:
    """Scan local PIU-Simfiles clone and produce a compact JSON-serializable catalog index."""
    root = simfiles_dir or get_simfiles_dir()
    songs: list[dict[str, Any]] = []
    if not root.exists():
        return {"version": 1, "repo": DEFAULT_REPO, "branch": DEFAULT_BRANCH, "songs": songs}

    for ssc_path in sorted(root.rglob("*.ssc")):
        rel = ssc_path.relative_to(root).as_posix()
        parts = rel.split("/")
        if len(parts) < 2:
            continue
        series = parts[0]
        folder_name = parts[-2]
        try:
            text = ssc_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        header = parse_ssc_header(text)
        if not header.charts:
            continue
        title = header.title or re.sub(r"^[\(\)\w\s]+-\s*", "", folder_name).strip()
        variant = _detect_variant(f"{folder_name} {title}")
        charts = [
            {
                "i": ch.index,
                "t": ch.chart_type,
                "m": ch.meter,
                "l": ch.label,
                "d": ch.desc,
                "o": 1 if ch.is_official else 0,
            }
            for ch in header.charts
        ]
        song_id = "/".join(parts[:-1])
        songs.append(
            {
                "id": song_id,
                "title": title,
                "title_translit": header.title_translit,
                "artist": header.artist,
                "series": series,
                "variant": variant,
                "path": rel,
                "charts": charts,
            }
        )

    return {
        "version": 1,
        "repo": DEFAULT_REPO,
        "branch": DEFAULT_BRANCH,
        "songs": songs,
    }


_INDEX_CACHE: dict[str, Any] = {"mtime": -1.0, "dir": "", "index": None}


def load_local_index(
    simfiles_dir: Path | None = None,
    cache_path: Path = Path("data/simfiles_index.json"),
) -> dict[str, Any] | None:
    """Load cached local simfile index, rebuilding automatically when needed."""
    root = simfiles_dir or get_simfiles_dir()
    if not root.exists():
        return None
    dir_str = str(root.resolve())
    try:
        dir_mtime = root.stat().st_mtime
    except OSError:
        return None

    if (
        _INDEX_CACHE["index"] is not None
        and _INDEX_CACHE["dir"] == dir_str
        and _INDEX_CACHE["mtime"] == dir_mtime
    ):
        return _INDEX_CACHE["index"]

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("songs") and cached.get("source_dir") == dir_str:
                _INDEX_CACHE["index"] = cached
                _INDEX_CACHE["dir"] = dir_str
                _INDEX_CACHE["mtime"] = dir_mtime
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    index = build_simfile_index(root)
    index["source_dir"] = dir_str
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    except OSError:
        pass
    _INDEX_CACHE["index"] = index
    _INDEX_CACHE["dir"] = dir_str
    _INDEX_CACHE["mtime"] = dir_mtime
    return index


def search_songs(
    index: dict[str, Any] | None,
    query: str = "",
    mode: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    if not index or not index.get("songs"):
        return []
    q = _norm_key(query)
    raw_q = query.strip().lower()
    results: list[tuple[float, dict[str, Any]]] = []
    for song in index["songs"]:
        if mode == "single" and not any(c["t"] == "s" for c in song["charts"]):
            continue
        if mode == "double" and not any(c["t"] in ("d", "hd") for c in song["charts"]):
            continue
        if mode == "coop" and not any(c["t"].startswith("c") for c in song["charts"]):
            continue

        if not q:
            results.append((0.0, song))
            continue

        t_norm = _norm_key(song["title"])
        tl_norm = _norm_key(song.get("title_translit", ""))
        ar_norm = _norm_key(song.get("artist", ""))
        sr_l = song.get("series", "").lower()

        score = 0.0
        if q == t_norm or (tl_norm and q == tl_norm):
            score = 100.0
        elif t_norm.startswith(q) or (tl_norm and tl_norm.startswith(q)):
            score = 80.0
        elif q in t_norm or (tl_norm and q in tl_norm):
            score = 60.0
        elif q in ar_norm or (raw_q and raw_q in sr_l):
            score = 35.0
        else:
            sim = SequenceMatcher(None, q, t_norm).ratio()
            if tl_norm:
                sim = max(sim, SequenceMatcher(None, q, tl_norm).ratio())
            if sim >= 0.65:
                score = sim * 50.0
        if score > 0.0:
            # Prefer arcade cut slightly on ties
            if song.get("variant") == "arcade":
                score += 1.0
            results.append((score, song))

    results.sort(key=lambda x: (-x[0], x[1]["title"].lower()))
    return [s for _, s in results[:limit]]


def _parse_hint_token(hint: str) -> tuple[str, int] | None:
    h = hint.strip().upper().replace(" ", "").replace("-", "")
    if h.startswith("COOP"):
        m = re.search(r"([234])", h)
        return (f"c{m.group(1)}" if m else "c2", 0)
    m = re.fullmatch(r"([SD])P?(\d{1,2})", h)
    if m:
        return ("s" if m.group(1) == "S" else "d", int(m.group(2)))
    return None


def _find_official_chart(
    charts: list[dict[str, Any]],
    want_type: str,
    want_meter: int = 0,
) -> dict[str, Any] | None:
    cands = [c for c in charts if c.get("o") == 1]
    if want_type.startswith("c"):
        exact = [c for c in cands if c["t"] == want_type]
        if exact:
            return exact[0]
        return None
    if want_type == "s":
        exact = [c for c in cands if c["t"] == "s" and (want_meter <= 0 or c["m"] == want_meter)]
        return exact[0] if exact else None
    if want_type == "d":
        exact = [c for c in cands if c["t"] in ("d", "hd") and (want_meter <= 0 or c["m"] == want_meter)]
        if exact:
            exact.sort(key=lambda c: 0 if c["t"] == "d" else 1)
            return exact[0]
        return None
    return None


@dataclass
class SimfileMatch:
    song: dict[str, Any]
    chart_assignments: dict[str, int]  # {pf_id: chart_index} or {"coop": chart_index}
    score: float


def match_video_to_simfile(
    index: dict[str, Any] | None,
    title: str,
    difficulty_hints: list[str] | None = None,
    layout: LayoutData | None = None,
) -> SimfileMatch | None:
    """
    Auto-match a video title + difficulty hints + detected layout to an official PIU-Simfiles chart.
    Returns None when song similarity < 0.82 or required official chart(s) do not exist.
    """
    if not index or not index.get("songs") or not title:
        return None

    candidates, want_variant = normalize_title(title)
    if not candidates:
        return None

    parsed_hints = [ph for h in (difficulty_hints or []) if (ph := _parse_hint_token(h)) is not None]
    # Also scan raw title for inline difficulty tokens when hints are sparse
    if not parsed_hints:
        for m in _DIFF_TOKEN_RE.finditer(title):
            tok = m.group(0).upper().replace(" ", "").replace("-", "")
            if tok.startswith("COOP"):
                pm = re.search(r"([234])", tok)
                parsed_hints.append((f"c{pm.group(1)}" if pm else "c2", 0))
            else:
                ph = _parse_hint_token(tok)
                if ph:
                    parsed_hints.append(ph)

    # Disallow obvious non-official chart titles (e.g. EZ2ON custom, FEFEMZ UCS)
    if re.search(r"\b(UCS|FEFEMZ|SHD\d+|EZ2ON|CUSTOM)\b", title, re.IGNORECASE):
        return None

    # Score candidate songs
    scored: list[tuple[float, dict[str, Any]]] = []
    for song in index["songs"]:
        song_names = [_norm_key(song["title"])]
        if song.get("title_translit"):
            song_names.append(_norm_key(song["title_translit"]))
        song_names = [sn for sn in song_names if sn]
        if not song_names:
            continue

        best = 0.0
        for ck in candidates:
            for sn in song_names:
                if ck == sn:
                    best = max(best, 1.0)
                elif len(ck) >= 4 and len(sn) >= 4 and (ck == sn or (ck in sn and len(ck) / len(sn) >= 0.72) or (sn in ck and len(sn) / len(ck) >= 0.72)):
                    best = max(best, 0.92)
                else:
                    ratio = SequenceMatcher(None, ck, sn).ratio()
                    if ratio >= 0.82:
                        best = max(best, ratio)
        if best < 0.82:
            continue
        # Strongly prefer matching variant (arcade vs short_cut vs full_song vs remix)
        if song.get("variant") == want_variant:
            best += 0.15
        else:
            best -= 0.25
        if best >= 0.80:
            scored.append((best, song))

    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])

    # Determine required chart assignments from layout & hints
    lt = layout.layout_type if layout is not None else None
    for score, song in scored[:8]:
        charts = song["charts"]
        if lt in ("coop_2", "coop_3"):
            want_c = "c2" if lt == "coop_2" else "c3"
            ch = _find_official_chart(charts, want_c)
            if ch is not None:
                return SimfileMatch(song=song, chart_assignments={"coop": ch["i"]}, score=score)
            continue

        if lt == "dual_single" and layout is not None:
            s_hints = [m for t, m in parsed_hints if t == "s" and m > 0]
            if len(s_hints) >= 2:
                c0 = _find_official_chart(charts, "s", s_hints[0])
                c1 = _find_official_chart(charts, "s", s_hints[1])
                if c0 is not None and c1 is not None:
                    return SimfileMatch(
                        song=song,
                        chart_assignments={layout.playfields[0].id: c0["i"], layout.playfields[1].id: c1["i"]},
                        score=score,
                    )
            elif len(s_hints) == 1:
                c0 = _find_official_chart(charts, "s", s_hints[0])
                if c0 is not None:
                    return SimfileMatch(
                        song=song,
                        chart_assignments={layout.playfields[0].id: c0["i"], layout.playfields[1].id: c0["i"]},
                        score=score,
                    )
            continue

        if lt == "double" and layout is not None:
            d_hints = [m for t, m in parsed_hints if t == "d" and m > 0]
            if d_hints:
                ch = _find_official_chart(charts, "d", d_hints[0])
                if ch is not None:
                    return SimfileMatch(song=song, chart_assignments={layout.playfields[0].id: ch["i"]}, score=score)
            continue

        if lt == "single_solo" and layout is not None:
            s_hints = [m for t, m in parsed_hints if t == "s" and m > 0]
            if s_hints:
                ch = _find_official_chart(charts, "s", s_hints[0])
                if ch is not None:
                    return SimfileMatch(song=song, chart_assignments={layout.playfields[0].id: ch["i"]}, score=score)
            continue

        # Layout-less matching (used for pre-fetching .ssc on static web before video scan!)
        if parsed_hints:
            if any(t.startswith("c") for t, _ in parsed_hints):
                want_c = next(t for t, _ in parsed_hints if t.startswith("c"))
                ch = _find_official_chart(charts, want_c)
                if ch is not None:
                    return SimfileMatch(song=song, chart_assignments={"coop": ch["i"]}, score=score)
            else:
                assign: dict[str, int] = {}
                s_hints = [m for t, m in parsed_hints if t == "s" and m > 0]
                d_hints = [m for t, m in parsed_hints if t == "d" and m > 0]
                if len(s_hints) >= 2:
                    c0 = _find_official_chart(charts, "s", s_hints[0])
                    c1 = _find_official_chart(charts, "s", s_hints[1])
                    if c0 and c1:
                        assign = {"p1": c0["i"], "p2": c1["i"]}
                elif s_hints:
                    c0 = _find_official_chart(charts, "s", s_hints[0])
                    if c0:
                        assign = {"p1": c0["i"]}
                elif d_hints:
                    c0 = _find_official_chart(charts, "d", d_hints[0])
                    if c0:
                        assign = {"double": c0["i"]}
                if assign:
                    return SimfileMatch(song=song, chart_assignments=assign, score=score)

    return None
