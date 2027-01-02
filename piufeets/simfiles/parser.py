from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from piufeets.models import ChartNote

_COMMENT_RE = re.compile(r"//[^\r\n]*")
_TAG_RE = re.compile(r"#([A-Za-z0-9_]+):(.*?);", re.S)
_CURLY_RE = re.compile(r"\{([^}]+)\}")
_UNOFFICIAL_RE = re.compile(
    r"\b(UCS|SUCS|DUCS|QUEST|HIDDEN|JUMP|PERF|PERFORMANCE|TRAIN|TRAINING|CUSTOM|EDIT|MOD|MODS|STEPF2|INDO|ROND|NO\s*BAR|BRAZ|FAN)\b",
    re.IGNORECASE,
)
_COOP_RE = re.compile(r"(?:CO[\s\-_]?OP|ROUTINE)\s*(?:X?\s*([234])\s*P?)?", re.IGNORECASE)
_HALFDOUBLE_TO_DOUBLE = (2, 3, 4, 5, 6, 7)

_COOP_TAP_PLAYER = {"X": "p1", "Y": "p2", "Z": "p3", "W": "p4"}
_COOP_HOLD_PLAYER = {"x": "p1", "y": "p2", "z": "p3", "w": "p4"}


def unescape_ssc(text: str) -> str:
    """Unescape StepMania/SSC escaped delimiters such as \\:, \\;, \\=, \\\\."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in (":", ";", "=", "\\", "#"):
            out.append(text[i + 1])
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _strip_comments(text: str) -> str:
    return _COMMENT_RE.sub("", text)


def _parse_tags(block: str, stop_before_notes: bool = False) -> dict[str, str]:
    tags: dict[str, str] = {}
    cleaned = _strip_comments(block.lstrip("\ufeff"))
    if stop_before_notes:
        idx = cleaned.find("#NOTES:")
        if idx >= 0:
            cleaned = cleaned[:idx]
    for m in _TAG_RE.finditer(cleaned):
        key = m.group(1).upper()
        if key not in ("NOTES", "NOTES2"):
            tags[key] = m.group(2).strip()
    return tags


def _parse_pairs(raw: str) -> list[tuple[float, float]]:
    if not raw or not raw.strip():
        return []
    pairs: list[tuple[float, float]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        try:
            b = float(k.strip())
            val = float(v.strip())
        except ValueError:
            continue
        if math.isfinite(b) and math.isfinite(val):
            pairs.append((b, val))
    pairs.sort(key=lambda x: x[0])
    # Deduplicate same beat (keep last entry)
    dedup: list[tuple[float, float]] = []
    for b, val in pairs:
        if dedup and abs(dedup[-1][0] - b) < 1e-6:
            dedup[-1] = (b, val)
        else:
            dedup.append((b, val))
    return dedup


def _parse_speeds(raw: str) -> list[tuple[float, float, float, int]]:
    """Parse #SPEEDS into sorted list of (beat, ratio, duration, unit). unit 0=beats, 1=seconds."""
    if not raw or not raw.strip():
        return []
    out: list[tuple[float, float, float, int]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        parts = [p.strip() for p in item.split("=")]
        if len(parts) < 2:
            continue
        try:
            beat = float(parts[0])
            ratio = float(parts[1])
            dur = float(parts[2]) if len(parts) >= 3 and parts[2] != "" else 0.0
            unit = int(float(parts[3])) if len(parts) >= 4 and parts[3] != "" else 0
        except ValueError:
            continue
        if math.isfinite(beat) and math.isfinite(ratio) and math.isfinite(dur):
            out.append((beat, ratio, max(0.0, dur), 1 if unit == 1 else 0))
    out.sort(key=lambda x: x[0])
    dedup: list[tuple[float, float, float, int]] = []
    for item in out:
        if dedup and abs(dedup[-1][0] - item[0]) < 1e-6:
            dedup[-1] = item
        else:
            dedup.append(item)
    return dedup


@dataclass
class SscChartSummary:
    index: int
    stepstype: str
    chart_type: str  # "s", "d", "hd", "c2", "c3", "c4"
    meter: int
    label: str
    desc: str
    is_official: bool
    coop_players: int = 0


@dataclass
class SscHeader:
    title: str
    title_translit: str
    artist: str
    offset: float
    charts: list[SscChartSummary] = field(default_factory=list)


@dataclass
class ParsedSscChart:
    title: str
    artist: str
    stepstype: str
    meter: int
    desc: str
    chart_type: str  # "s", "d", "hd", "c2", "c3", "c4"
    mode: str  # "single" | "double"
    n_lanes: int
    coop_players: int
    duration_sec: float
    notes_by_player: dict[str, list[ChartNote]]
    rel_scroll_segments: list[tuple[float, float, float]]  # (start_sec, end_sec, norm_rate)
    ref_scroll_rate: float


def _classify_chart(stepstype: str, meter_raw: str, desc_raw: str) -> SscChartSummary | None:
    st = stepstype.strip().lower()
    if st not in ("pump-single", "pump-double", "pump-halfdouble", "pump-routine"):
        return None
    desc = unescape_ssc(desc_raw).strip()
    try:
        meter = int(float(meter_raw.strip())) if meter_raw.strip() else 0
    except ValueError:
        meter = 0

    is_unofficial = bool(_UNOFFICIAL_RE.search(desc))
    coop_m = _COOP_RE.search(desc)
    is_coop = st == "pump-routine" or coop_m is not None
    if is_coop:
        players = 2
        if coop_m and coop_m.group(1):
            players = int(coop_m.group(1))
        elif "3P" in desc.upper() or "COOP 3" in desc.upper() or "CO-OPX3" in desc.upper():
            players = 3
        elif "4P" in desc.upper() or "COOP 4" in desc.upper() or "CO-OPX4" in desc.upper():
            players = 4
        chart_type = f"c{players}"
        label = f"CO-OPx{players}"
        # Keep official CO-OP charts marked official even with meter=99
        return SscChartSummary(
            index=-1,
            stepstype=st,
            chart_type=chart_type,
            meter=meter,
            label=label,
            desc=desc or label,
            is_official=not is_unofficial,
            coop_players=players,
        )

    if st == "pump-single":
        chart_type = "s"
        label = f"S{meter}" if meter > 0 else (desc or "S")
    elif st == "pump-halfdouble":
        chart_type = "hd"
        label = f"D{meter}" if meter > 0 else (desc or "HD")
    else:
        chart_type = "d"
        label = f"D{meter}" if meter > 0 else (desc or "D")

    # Treat non-standard descriptions like "CR QUEST" or "D25 UCS" as unofficial
    if not is_unofficial and desc:
        upper_d = desc.upper().replace(" ", "")
        std_set = {f"S{meter}", f"D{meter}", f"SP{meter}", f"DP{meter}", f"S{meter:02d}", f"D{meter:02d}", f"HD{meter}"}
        if upper_d not in std_set and meter > 0:
            # Allow simple version markers like "S19 (XX)" or "D23 PHOENIX"
            if re.search(r"[A-Z]{2,}", upper_d.replace(f"S{meter}", "").replace(f"D{meter}", "")):
                cleaned_d = re.sub(r"\b(XX|PHOENIX|PRIME|PRIME2|FIESTA|FIESTA2|EX|INFINITY|PRO|PRO2|NX|NX2|NXA| arcade|NEW|OLD)\b", "", desc, flags=re.I)
                cleaned_d = re.sub(r"[\s\(\)\[\]\-_:/+]", "", cleaned_d).upper()
                if cleaned_d and cleaned_d not in std_set:
                    is_unofficial = True

    return SscChartSummary(
        index=-1,
        stepstype=st,
        chart_type=chart_type,
        meter=meter,
        label=label,
        desc=desc or label,
        is_official=not is_unofficial,
        coop_players=0,
    )


def parse_ssc_header(text: str) -> SscHeader:
    """Fast header-only parse returning song metadata and summaries of all pump charts."""
    parts = text.split("#NOTEDATA:;")
    hdr_tags = _parse_tags(parts[0])
    title = unescape_ssc(hdr_tags.get("TITLE", "")).strip()
    title_translit = unescape_ssc(hdr_tags.get("TITLETRANSLIT", "")).strip()
    artist = unescape_ssc(hdr_tags.get("ARTIST", "")).strip()
    try:
        offset = float(hdr_tags.get("OFFSET", "0") or "0")
    except ValueError:
        offset = 0.0

    charts: list[SscChartSummary] = []
    for raw_idx, ch_block in enumerate(parts[1:]):
        tags = _parse_tags(ch_block, stop_before_notes=True)
        summary = _classify_chart(
            tags.get("STEPSTYPE", ""),
            tags.get("METER", ""),
            tags.get("DESCRIPTION", ""),
        )
        if summary is None:
            continue
        summary.index = raw_idx
        charts.append(summary)

    return SscHeader(
        title=title,
        title_translit=title_translit,
        artist=artist,
        offset=offset,
        charts=charts,
    )


class _TimingMap:
    """Exact StepMania/SSC beat <-> time converter supporting split BPMS/STOPS/DELAYS/WARPS."""

    def __init__(
        self,
        offset: float,
        bpms: list[tuple[float, float]],
        stops: list[tuple[float, float]],
        delays: list[tuple[float, float]],
        warps: list[tuple[float, float]],
    ) -> None:
        self.offset = offset
        valid_bpms = [(b, bpm) for b, bpm in bpms if bpm > 1e-3]
        self.bpms = valid_bpms if valid_bpms else [(0.0, 120.0)]
        self.stops = [(b, d) for b, d in stops if d > 1e-6]
        self.delays = [(b, d) for b, d in delays if d > 1e-6]
        self.warps = [(b, l) for b, l in warps if l > 1e-6]

        # Build merged warp intervals (start, end)
        intervals: list[tuple[float, float]] = []
        for wb, wl in sorted(self.warps):
            we = wb + wl
            if intervals and wb <= intervals[-1][1] + 1e-6:
                intervals[-1] = (intervals[-1][0], max(intervals[-1][1], we))
            else:
                intervals.append((wb, we))
        self.warp_intervals = intervals

        # Collect event beats for exact piecewise segment table
        beats_set: set[float] = {0.0}
        for b, _ in self.bpms:
            if b >= 0.0:
                beats_set.add(b)
        for b, _ in self.stops:
            if b >= 0.0:
                beats_set.add(b)
        for b, _ in self.delays:
            if b >= 0.0:
                beats_set.add(b)
        for ws, we in self.warp_intervals:
            if ws >= 0.0:
                beats_set.add(ws)
            if we >= 0.0:
                beats_set.add(we)

        self.bpm_map = self.bpms
        self.stop_map = {round(b, 6): d for b, d in self.stops}
        self.delay_map = {round(b, 6): d for b, d in self.delays}
        self.event_beats = sorted(beats_set)

        # Precompute time before delay, time after delay (== note time), and time after stop at each event beat
        self._seg_t_arrive: list[float] = []
        self._seg_t_note: list[float] = []
        self._seg_t_depart: list[float] = []
        self._seg_bpm: list[float] = []
        self._seg_warped: list[bool] = []
        self._pause_intervals: list[tuple[float, float]] = []

        t_cur = -self.offset
        prev_beat = 0.0
        for idx, b in enumerate(self.event_beats):
            if idx > 0:
                mid = 0.5 * (prev_beat + b)
                warped = self.is_beat_warped(mid)
                bpm_prev = self.bpm_at_beat(prev_beat)
                if not warped:
                    t_cur += (b - prev_beat) * (60.0 / bpm_prev)
            t_arrive = t_cur
            rb = round(b, 6)
            delay_s = self.delay_map.get(rb, 0.0) if not self.is_beat_warped_strict(b) else 0.0
            if delay_s > 0:
                self._pause_intervals.append((t_cur, t_cur + delay_s))
                t_cur += delay_s
            t_note = t_cur
            stop_s = self.stop_map.get(rb, 0.0) if not self.is_beat_warped_strict(b) else 0.0
            if stop_s > 0:
                self._pause_intervals.append((t_cur, t_cur + stop_s))
                t_cur += stop_s
            t_depart = t_cur
            self._seg_t_arrive.append(t_arrive)
            self._seg_t_note.append(t_note)
            self._seg_t_depart.append(t_depart)
            self._seg_bpm.append(self.bpm_at_beat(b))
            self._seg_warped.append(self.is_beat_warped(b + 1e-6))
            prev_beat = b

    def is_beat_warped(self, beat: float) -> bool:
        for ws, we in self.warp_intervals:
            if ws - 1e-6 <= beat < we - 1e-6:
                return True
        return False

    def is_beat_warped_strict(self, beat: float) -> bool:
        for ws, we in self.warp_intervals:
            if ws + 1e-6 < beat < we - 1e-6:
                return True
        return False

    def bpm_at_beat(self, beat: float) -> float:
        bpm = self.bpm_map[0][1]
        for b, val in self.bpm_map:
            if b <= beat + 1e-6:
                bpm = val
            else:
                break
        return bpm

    def beat_to_time(self, beat: float) -> float:
        if beat <= 0.0:
            return -self.offset + beat * (60.0 / self.bpm_map[0][1])
        # Find last event_beat <= beat
        lo, hi = 0, len(self.event_beats)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.event_beats[mid] <= beat + 1e-6:
                lo = mid + 1
            else:
                hi = mid
        idx = max(0, lo - 1)
        eb = self.event_beats[idx]
        if abs(beat - eb) <= 1e-6:
            return self._seg_t_note[idx]
        if self._seg_warped[idx]:
            return self._seg_t_depart[idx]
        return self._seg_t_depart[idx] + (beat - eb) * (60.0 / self._seg_bpm[idx])

    def time_to_beat(self, t_sec: float) -> float:
        if t_sec <= self._seg_t_note[0]:
            return max(0.0, (t_sec + self.offset) * (self.bpm_map[0][1] / 60.0))
        n = len(self.event_beats)
        for idx in range(n - 1):
            t0 = self._seg_t_depart[idx]
            t1 = self._seg_t_arrive[idx + 1]
            if t_sec < self._seg_t_note[idx]:
                return self.event_beats[idx]
            if t_sec <= t0:
                return self.event_beats[idx]
            if t_sec <= t1:
                if self._seg_warped[idx]:
                    return self.event_beats[idx + 1]
                return self.event_beats[idx] + (t_sec - t0) * (self._seg_bpm[idx] / 60.0)
        last_idx = n - 1
        t0 = self._seg_t_depart[last_idx]
        if t_sec <= t0:
            return self.event_beats[last_idx]
        return self.event_beats[last_idx] + (t_sec - t0) * (self._seg_bpm[last_idx] / 60.0)

    def is_paused_at_time(self, t_sec: float) -> bool:
        for p0, p1 in self._pause_intervals:
            if p0 - 1e-5 <= t_sec < p1 - 1e-5:
                return True
        return False


def _tokenize_note_row(line: str) -> list[str]:
    """Tokenize one SSC row, keeping {base|...} curly tokens intact."""
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "{":
            close = line.find("}", i)
            if close >= 0:
                tokens.append(line[i : close + 1])
                i = close + 1
                continue
        tokens.append(ch)
        i += 1
    return tokens


def _decode_token(tok: str) -> str | None:
    """Return base note code or None if fake/ignored."""
    if len(tok) == 1:
        return tok
    if tok.startswith("{") and tok.endswith("}"):
        inner = tok[1:-1]
        parts = inner.split("|")
        base = parts[0].strip()
        attrs = "".join(parts[1:]).lower()
        if "f" in attrs:
            return None
        return base[:1] if base else None
    return tok[:1]


def _step_value_at(pairs: list[tuple[float, float]], beat: float, default: float) -> float:
    val = default
    for b, v in pairs:
        if b <= beat + 1e-6:
            val = v
        else:
            break
    return val


def _speed_at(
    speeds: list[tuple[float, float, float, int]],
    timing: _TimingMap,
    beat: float,
    t_sec: float,
) -> float:
    if not speeds:
        return 1.0
    prev_ratio = 1.0
    for b, ratio, dur, unit in speeds:
        if beat + 1e-6 < b:
            return prev_ratio
        if dur <= 1e-6:
            prev_ratio = ratio
            continue
        if unit == 1:
            t_start = timing.beat_to_time(b)
            t_end = t_start + dur
            if t_sec < t_end - 1e-6:
                u = max(0.0, min(1.0, (t_sec - t_start) / dur))
                return prev_ratio + (ratio - prev_ratio) * u
            prev_ratio = ratio
        else:
            b_end = b + dur
            if beat < b_end - 1e-6:
                u = max(0.0, min(1.0, (beat - b) / dur))
                return prev_ratio + (ratio - prev_ratio) * u
            prev_ratio = ratio
    return prev_ratio


def _build_rel_scroll_segments(
    timing: _TimingMap,
    scrolls: list[tuple[float, float]],
    speeds: list[tuple[float, float, float, int]],
    note_times: list[float],
    max_t: float,
) -> tuple[list[tuple[float, float, float]], float]:
    if max_t <= 0.0:
        return [(0.0, 1.0, 1.0)], 1.0

    # Sample raw rate at 50ms steps across chart (fast & captures #SPEEDS linear ramps cleanly)
    step = 0.05
    n_pts = max(2, int(math.ceil(max_t / step)) + 1)
    times = [min(max_t, i * step) for i in range(n_pts)]
    raw_rates: list[float] = []
    for t in times:
        if timing.is_paused_at_time(t):
            raw_rates.append(0.0)
            continue
        b = timing.time_to_beat(t)
        bpm = timing.bpm_at_beat(b)
        scr = _step_value_at(scrolls, b, 1.0)
        spd = _speed_at(speeds, timing, b, t)
        rate = bpm * scr * spd
        raw_rates.append(max(0.0, rate))

    # Reference rate = median rate at active note timestamps (robust against brief gimmicks/slowdowns)
    ref_samples: list[float] = []
    for nt in note_times:
        if timing.is_paused_at_time(nt):
            continue
        b = timing.time_to_beat(nt)
        bpm = timing.bpm_at_beat(b)
        scr = _step_value_at(scrolls, b, 1.0)
        if bpm >= 5000.0 or scr >= 20.0:
            continue
        spd = _speed_at(speeds, timing, b, nt)
        r = bpm * scr * spd
        if r > 1e-3:
            ref_samples.append(r)
    if not ref_samples:
        ref_samples = [r for r in raw_rates if r > 1e-3]
    if not ref_samples:
        return [(0.0, max_t, 1.0)], 1.0

    ref_samples.sort()
    ref_rate = ref_samples[len(ref_samples) // 2]

    # Replace extreme teleport/warp spikes (>4x ref_rate, e.g. 1e10 BPM or 200x SCROLL) with previous normal rate
    norm_rates: list[float] = []
    prev_norm = 1.0
    for r in raw_rates:
        if r <= 0.0:
            norm_rates.append(0.0)
        else:
            nr = r / ref_rate
            if nr > 4.0:
                norm_rates.append(prev_norm)
            else:
                norm_rates.append(nr)
                prev_norm = nr

    # Compress adjacent bins with nearly identical rates into clean piecewise-constant segments
    segments: list[tuple[float, float, float]] = []
    seg_start = times[0]
    seg_sum = norm_rates[0]
    seg_cnt = 1
    seg_anchor = norm_rates[0]
    for i in range(1, n_pts):
        val = norm_rates[i]
        t = times[i]
        same = abs(val - seg_anchor) <= max(0.03, 0.04 * max(seg_anchor, val))
        if same:
            seg_sum += val
            seg_cnt += 1
        else:
            segments.append((round(seg_start, 4), round(t, 4), round(seg_sum / seg_cnt, 4)))
            seg_start = t
            seg_sum = val
            seg_cnt = 1
            seg_anchor = val
    segments.append((round(seg_start, 4), round(max_t + 2.0, 4), round(seg_sum / seg_cnt, 4)))
    return segments, ref_rate


def _dedup_player_notes(notes: list[ChartNote], min_sep_sec: float = 0.02) -> list[ChartNote]:
    """Merge simultaneous same-lane notes (e.g. PIU 0-sec combo-tick holds stacked on taps)."""
    ordered = sorted(notes, key=lambda n: (n.time_sec, n.lane, n.id))
    out: list[ChartNote] = []
    last_by_lane: dict[int, ChartNote] = {}
    for n in ordered:
        prev = last_by_lane.get(n.lane)
        if prev is not None and (n.time_sec - prev.time_sec) < min_sep_sec:
            if n.kind == "hold" and (prev.kind != "hold" or (n.end_sec or 0.0) > (prev.end_sec or 0.0)):
                prev.kind = "hold"
                prev.end_sec = n.end_sec
            continue
        out.append(n)
        last_by_lane[n.lane] = n
    return out


def _merge_beat_intervals(pairs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for sb, sl in sorted(pairs):
        if sl <= 1e-6:
            continue
        se = sb + sl
        if intervals and sb <= intervals[-1][1] + 1e-6:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], se))
        else:
            intervals.append((sb, se))
    return intervals


def _is_in_beat_intervals(beat: float, intervals: list[tuple[float, float]]) -> bool:
    for s, e in intervals:
        if s - 1e-6 <= beat < e - 1e-6:
            return True
    return False


def _parse_grid_notes(
    grid_text: str,
    timing: _TimingMap,
    raw_lanes: int,
    lane_map: tuple[int, ...] | None,
    is_coop: bool,
    fixed_player: str | None = None,
    fake_intervals: list[tuple[float, float]] | None = None,
) -> tuple[dict[str, list[ChartNote]], float]:
    cleaned = _strip_comments(grid_text)
    measures = cleaned.split(",")
    notes_by_player: dict[str, list[ChartNote]] = {}
    # Open hold heads keyed by (player_key, mapped_lane) -> (head_note, raw_start_t)
    open_holds: dict[tuple[str, int], tuple[ChartNote, float]] = {}
    note_seq = 0
    max_t = 0.0

    def _close_hold(entry: tuple[ChartNote, float], t_sec: float) -> None:
        nonlocal max_t
        head, raw_start_t = entry
        if (t_sec - raw_start_t) < 0.02:
            head.kind = "tap"
            head.end_sec = None
        else:
            head.end_sec = round(max(head.time_sec + 0.04, t_sec), 4)
            max_t = max(max_t, head.end_sec)

    def _add_note(player: str, lane: int, t_sec: float, kind: str) -> ChartNote:
        nonlocal note_seq, max_t
        note_seq += 1
        max_t = max(max_t, t_sec)
        n = ChartNote(
            id=f"ssc_{player}_{note_seq}",
            lane=lane,
            time_sec=round(max(0.0, t_sec), 4),
            end_sec=None,
            kind=kind,  # type: ignore[arg-type]
            confidence=1.0,
            source="simfile",
        )
        notes_by_player.setdefault(player, []).append(n)
        return n

    for m_idx, raw_measure in enumerate(measures):
        rows = [ln.strip() for ln in raw_measure.splitlines() if ln.strip()]
        if not rows:
            continue
        n_rows = len(rows)
        for r_idx, row_str in enumerate(rows):
            beat = m_idx * 4.0 + (r_idx * 4.0) / n_rows
            if timing.is_beat_warped_strict(beat):
                continue
            if fake_intervals and _is_in_beat_intervals(beat, fake_intervals):
                continue
            t_sec = timing.beat_to_time(beat)
            tokens = _tokenize_note_row(row_str)
            if len(tokens) < raw_lanes:
                continue
            for raw_lane in range(raw_lanes):
                code = _decode_token(tokens[raw_lane])
                if code is None or code in ("0", "M", "F", "K", "L"):
                    continue
                lane = lane_map[raw_lane] if lane_map is not None else raw_lane
                if is_coop and fixed_player is None:
                    if code in _COOP_TAP_PLAYER:
                        player = _COOP_TAP_PLAYER[code]
                        _add_note(player, lane, t_sec, "tap")
                    elif code in _COOP_HOLD_PLAYER:
                        player = _COOP_HOLD_PLAYER[code]
                        key = (player, lane)
                        if key in open_holds:
                            _close_hold(open_holds.pop(key), t_sec)
                        open_holds[key] = (_add_note(player, lane, t_sec, "hold"), t_sec)
                    elif code == "1":
                        _add_note("p1", lane, t_sec, "tap")
                    elif code in ("2", "4"):
                        key = ("p1", lane)
                        if key in open_holds:
                            _close_hold(open_holds.pop(key), t_sec)
                        open_holds[key] = (_add_note("p1", lane, t_sec, "hold"), t_sec)
                    elif code == "3":
                        # Close whichever player currently has an open hold on this lane
                        for pk in ("p1", "p2", "p3", "p4"):
                            key = (pk, lane)
                            if key in open_holds:
                                _close_hold(open_holds.pop(key), t_sec)
                                break
                else:
                    player = fixed_player or "main"
                    if code in ("1", "X", "Y", "Z", "W"):
                        _add_note(player, lane, t_sec, "tap")
                    elif code in ("2", "4", "x", "y", "z", "w"):
                        key = (player, lane)
                        if key in open_holds:
                            _close_hold(open_holds.pop(key), t_sec)
                        open_holds[key] = (_add_note(player, lane, t_sec, "hold"), t_sec)
                    elif code == "3":
                        key = (player, lane)
                        if key in open_holds:
                            _close_hold(open_holds.pop(key), t_sec)

    # Close any dangling holds minimally
    for head, _ in open_holds.values():
        head.end_sec = round(head.time_sec + 0.20, 4)
        max_t = max(max_t, head.end_sec)

    # Sort and deduplicate simultaneous same-lane gimmick notes
    for pk, plist in list(notes_by_player.items()):
        notes_by_player[pk] = _dedup_player_notes(plist)

    return notes_by_player, max_t


def parse_ssc_chart(text: str, chart_index: int) -> ParsedSscChart:
    """Parse one chart from an .ssc file with full split-timing, SV, and CO-OP support."""
    parts = text.split("#NOTEDATA:;")
    if chart_index < 0 or chart_index >= len(parts) - 1:
        raise IndexError(f"SSC chart_index out of range: {chart_index}")

    hdr = _parse_tags(parts[0])
    ch_raw = parts[chart_index + 1]
    ch = _parse_tags(ch_raw, stop_before_notes=True)

    summary = _classify_chart(ch.get("STEPSTYPE", ""), ch.get("METER", ""), ch.get("DESCRIPTION", ""))
    if summary is None:
        raise ValueError(f"Unsupported SSC chart stepstype: {ch.get('STEPSTYPE', '')}")

    def _pick(tag: str) -> str:
        val = ch.get(tag, "")
        return val if val.strip() else hdr.get(tag, "")

    try:
        offset = float(_pick("OFFSET") or "0")
    except ValueError:
        offset = 0.0
    bpms = _parse_pairs(_pick("BPMS"))
    stops = _parse_pairs(_pick("STOPS"))
    delays = _parse_pairs(_pick("DELAYS"))
    warps = _parse_pairs(_pick("WARPS"))
    scrolls = _parse_pairs(_pick("SCROLLS"))
    # Drop extreme blink/teleport #SPEEDS gimmick spikes (>4x or <0.05x) while keeping musical SV ramps
    speeds = [sp for sp in _parse_speeds(_pick("SPEEDS")) if 0.05 <= sp[1] <= 4.0]
    fake_intervals = _merge_beat_intervals(_parse_pairs(_pick("FAKES")))

    timing = _TimingMap(offset=offset, bpms=bpms, stops=stops, delays=delays, warps=warps)

    # Extract #NOTES: body up to trailing semicolon
    nm = re.search(r"#NOTES:\s*(.*)", ch_raw, re.S)
    if not nm:
        raise ValueError(f"No #NOTES section found in chart {chart_index}")
    notes_body = nm.group(1)
    semi_idx = notes_body.find(";")
    if semi_idx >= 0:
        notes_body = notes_body[:semi_idx]

    st = summary.stepstype
    raw_lanes = 5 if st == "pump-single" else (6 if st == "pump-halfdouble" else 10)
    lane_map = _HALFDOUBLE_TO_DOUBLE if st == "pump-halfdouble" else None
    mode = "single" if st == "pump-single" else "double"
    n_lanes = 5 if mode == "single" else 10
    is_coop = summary.chart_type.startswith("c") or any(c in notes_body for c in ("X", "Y", "Z"))

    if "&" in notes_body and st == "pump-routine":
        p_blocks = notes_body.split("&")
        notes_by_player: dict[str, list[ChartNote]] = {}
        max_t = 0.0
        for p_idx, block in enumerate(p_blocks):
            pid = f"p{p_idx + 1}"
            p_notes, p_max = _parse_grid_notes(
                block,
                timing,
                raw_lanes,
                lane_map,
                is_coop=True,
                fixed_player=pid,
                fake_intervals=fake_intervals,
            )
            notes_by_player.update(p_notes)
            max_t = max(max_t, p_max)
    else:
        notes_by_player, max_t = _parse_grid_notes(
            notes_body,
            timing,
            raw_lanes,
            lane_map,
            is_coop=is_coop,
            fake_intervals=fake_intervals,
        )

    # Shift negative timestamps forward together if chart has early notes before 0
    all_notes = [n for plist in notes_by_player.values() for n in plist]
    note_times = sorted(n.time_sec for n in all_notes)
    coop_players = len(notes_by_player) if is_coop else 0
    chart_type = f"c{max(2, coop_players)}" if is_coop and len(notes_by_player) >= 2 else summary.chart_type

    rel_segments, ref_rate = _build_rel_scroll_segments(timing, scrolls, speeds, note_times, max_t)

    return ParsedSscChart(
        title=unescape_ssc(hdr.get("TITLE", "")).strip(),
        artist=unescape_ssc(hdr.get("ARTIST", "")).strip(),
        stepstype=st,
        meter=summary.meter,
        desc=summary.desc,
        chart_type=chart_type,
        mode=mode,
        n_lanes=n_lanes,
        coop_players=coop_players,
        duration_sec=round(max_t, 4),
        notes_by_player=notes_by_player,
        rel_scroll_segments=rel_segments,
        ref_scroll_rate=ref_rate,
    )
