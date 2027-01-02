from __future__ import annotations

from itertools import combinations
import math
from dataclasses import dataclass

from piufeets.footing.geometry import (
    FACINGS,
    MAX_FOOT_SPAN,
    PANEL_COORDS,
    classify_bracket_toe_heel,
    foot_centroid,
    is_valid_bracket,
    lane_count_for_mode,
    panel_distance,
    project_to_torso,
    shortest_angle_diff,
)
from piufeets.footing.presets import resolve_style_config
from piufeets.models import (
    ChartData,
    ChartNote,
    FootAssignment,
    FootingPlan,
    FootingStep,
    FootingSummary,
    FootSide,
    ModeType,
    StyleConfig,
    StyleWeights,
)

CHORD_WINDOW_SEC = 0.025
BOTTOM_ARROW_CHORD_WINDOW_SEC = 0.040
HOLD_RELEASE_EPS = 0.015
LOW_CONFIDENCE_THRESHOLD = 0.55


@dataclass(frozen=True)
class _StepEvent:
    time_sec: float
    pressed_notes: tuple[ChartNote, ...]
    active_hold_notes: tuple[ChartNote, ...]


@dataclass(frozen=True)
class _DPState:
    left_panels: tuple[int, ...]
    right_panels: tuple[int, ...]
    facing: int
    last_moved: str  # "L", "R", "BOTH", "NONE"
    rot_dir: int  # -1, 0, +1


def _build_events(chart: ChartData) -> list[_StepEvent]:
    """Group near-simultaneous notes into chronological step events with active holds."""
    if not chart.notes:
        return []

    n_lanes = lane_count_for_mode(chart.mode)
    valid_notes = [n for n in chart.notes if 0 <= n.lane < n_lanes]
    valid_notes.sort(key=lambda n: (n.time_sec, n.lane, n.id))

    groups: list[list[ChartNote]] = []
    for note in valid_notes:
        if not groups:
            groups.append([note])
            continue
        grp = groups[-1]
        dt = note.time_sec - grp[0].time_sec
        same_lane = any(g.lane == note.lane for g in grp)
        # Blue bottom arrows (1↙/3↘: lane % 5 in {0, 4}) point downward, so their
        # visual peak can lag top/center arrows (7↖/5●/9↗) by ~18–39ms on chords.
        is_bottom_lag = (
            not same_lane
            and (note.lane % 5 in (0, 4))
            and any(g.lane % 5 in (1, 2, 3) for g in grp)
        )
        tol = BOTTOM_ARROW_CHORD_WINDOW_SEC if is_bottom_lag else CHORD_WINDOW_SEC
        if dt > tol:
            groups.append([note])
        else:
            grp.append(note)

    events: list[_StepEvent] = []
    holds = [n for n in valid_notes if n.kind == "hold" and n.end_sec is not None]

    for grp in groups:
        # Deduplicate same lane inside one chord (keep highest confidence)
        by_lane: dict[int, ChartNote] = {}
        for n in grp:
            if n.lane not in by_lane or n.confidence > by_lane[n.lane].confidence:
                by_lane[n.lane] = n
        pressed = tuple(sorted(by_lane.values(), key=lambda x: x.lane))
        t_mean = round(sum(n.time_sec for n in pressed) / len(pressed), 4)
        pressed_ids = {n.id for n in pressed}
        pressed_lanes = {n.lane for n in pressed}

        active_holds: list[ChartNote] = []
        for h in holds:
            if h.id in pressed_ids or h.lane in pressed_lanes:
                continue
            assert h.end_sec is not None
            if h.time_sec < t_mean - CHORD_WINDOW_SEC and h.end_sec > t_mean + HOLD_RELEASE_EPS:
                active_holds.append(h)
        active_holds.sort(key=lambda x: x.lane)

        events.append(
            _StepEvent(
                time_sec=t_mean,
                pressed_notes=pressed,
                active_hold_notes=tuple(active_holds),
            )
        )
    return events


def _valid_foot_subsets(lanes: list[int]) -> list[tuple[int, ...]]:
    """Return all valid 0-, 1-, or 2-panel subsets of lanes that a single foot can cover."""
    out: list[tuple[int, ...]] = [()]
    for p in lanes:
        out.append((p,))
    for i in range(len(lanes)):
        for j in range(i + 1, len(lanes)):
            if is_valid_bracket(lanes[i], lanes[j]):
                out.append((lanes[i], lanes[j]))
    return out


def _partition_lanes(
    req_lanes: list[int],
    pinned_L: set[int],
    pinned_R: set[int],
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    if not req_lanes or len(req_lanes) > 4:
        return []
    req_set = set(req_lanes)
    splits: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for left_sub in _valid_foot_subsets(req_lanes):
        left_set = set(left_sub)
        if not pinned_L.issubset(left_set):
            continue
        if pinned_R & left_set:
            continue
        right_list = sorted(req_set - left_set)
        if len(right_list) > 2:
            continue
        if len(right_list) == 2 and not is_valid_bracket(right_list[0], right_list[1]):
            continue
        if not pinned_R.issubset(set(right_list)):
            continue
        splits.append((left_sub, tuple(right_list)))
    return splits


def _generate_foot_splits(
    event: _StepEvent,
    overrides: dict[str, FootSide],
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Partition required lanes (pressed + active holds) between Left and Right feet.
    If pressed+holds is physically impossible for 2 feet (e.g. 5 simultaneous panels),
    gracefully fall back to dropping the fewest active holds while covering all pressed notes.
    """
    pressed_lanes = {n.lane for n in event.pressed_notes}
    hold_lanes = sorted({n.lane for n in event.active_hold_notes} - pressed_lanes)
    req_lanes = sorted(pressed_lanes | set(hold_lanes))
    if not req_lanes or len(pressed_lanes) > 4:
        return []

    pinned_L: set[int] = set()
    pinned_R: set[int] = set()
    for n in event.pressed_notes:
        ov = overrides.get(n.id)
        if ov == "L":
            pinned_L.add(n.lane)
        elif ov == "R":
            pinned_R.add(n.lane)

    if pinned_L & pinned_R:
        return []

    splits = _partition_lanes(req_lanes, pinned_L, pinned_R)
    if splits or not hold_lanes:
        return splits

    # Fallback: keep all pressed notes, drop the fewest active holds needed to form valid 2-foot splits
    for keep_k in range(len(hold_lanes) - 1, -1, -1):
        seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
        fb_splits: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for kept_holds in combinations(hold_lanes, keep_k):
            cand_lanes = sorted(pressed_lanes | set(kept_holds))
            for sp in _partition_lanes(cand_lanes, pinned_L, pinned_R):
                if sp not in seen:
                    seen.add(sp)
                    fb_splits.append(sp)
        if fb_splits:
            return fb_splits
    return []


def _nearby_rest_panels(anchor_panels: tuple[int, ...], mode: ModeType) -> list[tuple[int, ...]]:
    """Return plausible resting single-panel placements for an idle foot near anchor_panels."""
    n_lanes = lane_count_for_mode(mode)
    ax, ay = foot_centroid(anchor_panels)
    anchor_set = set(anchor_panels)
    scored: list[tuple[float, int]] = []
    for p in range(n_lanes):
        if p in anchor_set:
            continue
        px, py = PANEL_COORDS[p]
        d = math.hypot(px - ax, py - ay)
        if d <= 2.6:
            scored.append((d, p))
    scored.sort()
    return [(p,) for _, p in scored[:5]]


def _pose_cost(
    left_panels: tuple[int, ...],
    right_panels: tuple[int, ...],
    facing: int,
    n_required: int,
    weights: StyleWeights,
    mode: ModeType,
) -> float | None:
    """Evaluate anatomical validity & static posture cost. Returns None if impossible."""
    l_pos = foot_centroid(left_panels)
    r_pos = foot_centroid(right_panels)
    span = math.hypot(r_pos[0] - l_pos[0], r_pos[1] - l_pos[1])
    if span > MAX_FOOT_SPAN:
        return None

    lateral, front_back = project_to_torso(l_pos, r_pos, facing)
    # Front-facing bar-play stride (heel-back / toe-forward, legs not horizontally crossed)
    is_front_inline = facing == 0 and lateral >= -0.05 and abs(front_back) <= 2.05
    if span > 0.25:
        lat_ratio = lateral / span
        # Physically, torso facing cannot diverge more than ~60° from the hip line (R - L),
        # except when facing forward (0°) in an uncrossed front-back bar stance.
        if lat_ratio < 0.35 and not is_front_inline:
            return None
    elif lateral < -0.2:
        return None

    cost = 0.0
    if span > 0.25:
        if is_front_inline:
            # Natural front-facing bar stance (e.g. LH on P1↘ + RT on P1↗ or P2↖)
            cost += (0.28 if lateral < 0.5 else 0.14) * abs(front_back) * weights.front_back_cross
        else:
            # Hip-to-torso alignment cost: strongly favor facing aligned with actual foot line
            # so the solver reports realistic 90°/180° twists instead of pretending 0°/45°.
            hip_angle_rad = math.atan2(abs(front_back), max(lateral, 1e-6))
            hip_deg = math.degrees(hip_angle_rad)
            if hip_deg > 16.0:
                hip_scale = 0.95 if 75 <= abs(facing) <= 105 else 1.9
                cost += ((hip_deg - 16.0) / 20.0) ** 2 * hip_scale * weights.front_back_cross
            else:
                cost += (hip_deg / 45.0) * 0.20 * weights.front_back_cross

    # Torso facing twist cost (piecewise-linear across 15° steps, continuous at 0/45/90/135/180)
    abs_f = abs(facing)
    if abs_f <= 45:
        cost += (abs_f / 45.0) * 0.35 * weights.twist
    elif abs_f <= 90:
        cost += (0.35 + ((abs_f - 45.0) / 45.0) * 0.65) * weights.twist
    elif abs_f <= 135:
        t_b = (abs_f - 90.0) / 45.0
        cost += (1.0 - t_b) * (1.00 * weights.twist) + t_b * (0.85 * weights.back_twist)
    else:
        cost += (0.85 + ((abs_f - 135.0) / 45.0) * 0.15) * weights.back_twist

    # Bracket toe/heel alignment + optional bracket preference
    n_brackets = (1 if len(left_panels) == 2 else 0) + (1 if len(right_panels) == 2 else 0)
    for foot_side, panels in (("L", left_panels), ("R", right_panels)):
        if len(panels) == 2:
            _, _, align_cos = classify_bracket_toe_heel(panels[0], panels[1], facing, foot_side)
            # Poor ankle alignment relative to torso facing adds ergonomic cost
            cost += (1.0 - align_cos) * 2.6
            if align_cos < 0.25:
                cost += 1.2

    if n_brackets > 0 and n_required <= 2:
        cost += n_brackets * weights.bracket

    # Subtle natural side preference (L on left half, R on right half)
    mid_x = 1.0 if mode == "single" else 2.5
    if facing == 0:
        if l_pos[0] > mid_x:
            cost += weights.side_bias * (l_pos[0] - mid_x)
        if r_pos[0] < mid_x:
            cost += weights.side_bias * (mid_x - r_pos[0])

    # Progressive stretch cost for wide Double splits (allows full pad when required)
    if span > 2.6:
        cost += (span - 2.6) * 0.9
    if span > 3.65:
        cost += (span - 3.65) * 1.8

    return cost


def _transition_cost(
    prev: _DPState,
    cur: _DPState,
    pressed_L: tuple[int, ...],
    pressed_R: tuple[int, ...],
    dt: float,
    dt_avail_L: float,
    dt_avail_R: float,
    weights: StyleWeights,
    hold_switched: bool,
    footswitched: bool,
) -> float:
    safe_dt = max(0.05, dt)
    speed_factor = min(2.2, 0.32 / safe_dt)
    cost = 0.0

    # 1. Physiological non-linear double-step & same-panel jack penalty
    #    - Long pauses (dt >= 0.55s): complete phrase reset -> zero double-step penalty.
    if cur.last_moved in ("L", "R") and cur.last_moved == prev.last_moved and safe_dt < 0.55:
        is_same_panel_jack = (
            (cur.last_moved == "L" and cur.left_panels == prev.left_panels)
            or (cur.last_moved == "R" and cur.right_panels == prev.right_panels)
        )
        if is_same_panel_jack:
            # Smooth same-panel jack curve (no cliff at 0.15s): 2-hit jacks down to ~0.12s
            # stay on the same foot rather than forcing unnatural same-panel footswitches.
            ds_mult = min(1.8, 0.35 * ((0.18 / safe_dt) ** 2.2))
        else:
            if safe_dt <= 0.175:
                ds_mult = min(2.4, 0.30 / safe_dt)
            else:
                ds_mult = 1.714 * ((0.175 / safe_dt) ** 2.4)
        # If the OTHER foot is currently pinned on an active hold (or just released <0.15s ago),
        # continuing (including same-panel or bracket jacks!) with the ONLY free foot is natural PIU technique.
        dt_other = dt_avail_R if cur.last_moved == "L" else dt_avail_L
        if dt_other <= 0.045:
            if len(pressed_L) == 2 or len(pressed_R) == 2:
                ds_mult = 0.0
            else:
                ds_mult *= 0.12
        elif dt_other < 0.25 and safe_dt >= 0.15:
            rec = 0.25 + 0.75 * ((dt_other - 0.045) / 0.205)
            ds_mult *= rec
        cost += weights.double_step * ds_mult
    elif (
        (prev.last_moved in ("L", "R") and cur.last_moved == "BOTH")
        or (prev.last_moved == "BOTH" and cur.last_moved in ("L", "R"))
    ) and safe_dt < 0.18:
        # Fast single <-> 2-foot jump where the repeated foot must relocate
        # to a different panel (e.g. 1:L -> 7:L+5:R in 49ms, or 5:L+9:R -> 1:L in 86ms):
        # prefer bracketing the chord with the free foot when possible.
        repeated = prev.last_moved if prev.last_moved in ("L", "R") else cur.last_moved
        relocated = (
            (repeated == "L" and cur.left_panels != prev.left_panels)
            or (repeated == "R" and cur.right_panels != prev.right_panels)
        )
        if relocated:
            dt_other = dt_avail_R if repeated == "L" else dt_avail_L
            if dt_other > 0.045:
                jump_ds = min(1.4, 0.70 * ((0.11 / safe_dt) ** 2.2))
                cost += weights.double_step * jump_ds

    # 2. Foot travel distance / speed using actual post-hold available travel time per foot.
    #    On long pauses (dt_avail >= 0.4s), foot travel effort decays smoothly toward zero.
    prev_l = foot_centroid(prev.left_panels)
    prev_r = foot_centroid(prev.right_panels)
    cur_l = foot_centroid(cur.left_panels)
    cur_r = foot_centroid(cur.right_panels)

    if pressed_L:
        dist_l = math.hypot(cur_l[0] - prev_l[0], cur_l[1] - prev_l[1])
        d_l = max(0.04, dt_avail_L)
        sf_l = min(3.8, 0.32 / d_l)
        pause_decay_l = 1.0 if d_l <= 0.35 else (0.35 / d_l) ** 1.5
        cost += dist_l * weights.move_speed * (0.45 + 0.55 * sf_l) * pause_decay_l
    if pressed_R:
        dist_r = math.hypot(cur_r[0] - prev_r[0], cur_r[1] - prev_r[1])
        d_r = max(0.04, dt_avail_R)
        sf_r = min(3.8, 0.32 / d_r)
        pause_decay_r = 1.0 if d_r <= 0.35 else (0.35 / d_r) ** 1.5
        cost += dist_r * weights.move_speed * (0.45 + 0.55 * sf_r) * pause_decay_r

    # 2b. Planted-foot occlusion penalty: post-hold / tight full-pad diagonal leap (>=2.5 panels)
    #     straight through the stationary pivot foot (e.g. 7↖(H) -> 3↘ across planted 5●).
    if pressed_L and not pressed_R and dt_avail_L < 0.28:
        ax, ay = prev_l
        bx, by = cur_l
        px, py = cur_r
        dist_ab = math.hypot(bx - ax, by - ay)
        if dist_ab >= 2.5:
            t_proj = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / (dist_ab * dist_ab)
            if 0.20 < t_proj < 0.80:
                perp = math.hypot((px - ax) - t_proj * (bx - ax), (py - ay) - t_proj * (by - ay))
                if perp < 0.25:
                    occ = (0.25 - perp) / 0.25
                    d_l = max(0.05, dt_avail_L)
                    sf_occ = min(3.2, 0.32 / d_l)
                    cost += occ * (dist_ab - 1.2) * 8.5 * (0.45 + 0.55 * sf_occ)
    elif pressed_R and not pressed_L and dt_avail_R < 0.28:
        ax, ay = prev_r
        bx, by = cur_r
        px, py = cur_l
        dist_ab = math.hypot(bx - ax, by - ay)
        if dist_ab >= 2.5:
            t_proj = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / (dist_ab * dist_ab)
            if 0.20 < t_proj < 0.80:
                perp = math.hypot((px - ax) - t_proj * (bx - ax), (py - ay) - t_proj * (by - ay))
                if perp < 0.25:
                    occ = (0.25 - perp) / 0.25
                    d_r = max(0.05, dt_avail_R)
                    sf_occ = min(3.2, 0.32 / d_r)
                    cost += occ * (dist_ab - 1.2) * 8.5 * (0.45 + 0.55 * sf_occ)

    # 3. Front-crossover vs back-crossover asymmetry when moving foot swings past pivot
    if pressed_L and not pressed_R:
        _, prev_fb = project_to_torso(prev_l, prev_r, prev.facing)
        _, cur_fb = project_to_torso(cur_l, cur_r, cur.facing)
        # Moving L behind R (front_back becomes strongly positive -> R ahead, L behind)
        if cur_fb > 0.8 and cur_fb > prev_fb + 0.5:
            cost += 0.30 * weights.front_back_cross
    elif pressed_R and not pressed_L:
        _, prev_fb_lr = project_to_torso(prev_l, prev_r, prev.facing)
        _, cur_fb_lr = project_to_torso(cur_l, cur_r, cur.facing)
        if cur_fb_lr < -0.8 and cur_fb_lr < prev_fb_lr - 0.5:
            cost += 0.30 * weights.front_back_cross

    # 4. Torso rotation / 360-degree spin continuity
    delta = shortest_angle_diff(prev.facing, cur.facing)
    abs_d = abs(delta)
    if abs_d > 135.0:
        # Impossible instant 180° teleport on fast notes
        cost += 14.0 * speed_factor
    elif abs_d > 0.0:
        rot_cost = (abs_d / 90.0) * weights.spin_bonus * (0.5 + 0.5 * speed_factor)
        cur_dir = 1 if delta > 0 else -1
        # Smooth continuous spin momentum when already turned >= 90° in the same direction
        if prev.rot_dir == cur_dir and abs(prev.facing) >= 90:
            rot_cost *= 0.65
        # Awkward rapid reverse snap while turned
        elif prev.rot_dir == -cur_dir and abs_d >= 90.0 and safe_dt < 0.35:
            rot_cost += 1.25 * weights.spin_bonus
        cost += rot_cost

    # On slow relaxed gaps (dt >= 0.45s), there is no reason to twist >=90° when a forward stance exists
    if safe_dt >= 0.45 and abs(cur.facing) >= 90:
        cost += 2.6

    # Hold + 2-note chord: prefer keeping the holding foot steady and bracketing the chord with the free foot
    if (len(pressed_R) == 2 and not pressed_L and dt_avail_L <= 0.045) or (
        len(pressed_L) == 2 and not pressed_R and dt_avail_R <= 0.045
    ):
        cost -= 3.5

    # 5. Footswitch & hold-switch penalties
    if footswitched:
        cost += 3.0 * (0.5 + 0.5 * speed_factor)
    if hold_switched:
        cost += 35.0

    return cost


def _idle_options(
    prev_panels: tuple[int, ...],
    other_req: tuple[int, ...],
    mode: ModeType,
) -> list[tuple[tuple[int, ...], bool]]:
    """
    Determine legal placements for a foot that has no required lanes on this step.
    Returns list of (panels, is_footswitch).
    """
    other_set = set(other_req)
    # If previous foot position is completely free of the active foot's panels, keep it planted
    if not (set(prev_panels) & other_set):
        opts: list[tuple[tuple[int, ...], bool]] = []
        if len(prev_panels) == 1:
            opts.append((prev_panels, False))
        else:
            # Relax a previous bracket onto either individual panel, or keep it
            opts.append((prev_panels, False))
            for p in prev_panels:
                opts.append(((p,), False))
        return opts

    # Previous foot was occupying a panel now claimed by the other foot -> footswitch step-off
    return [(rest, True) for rest in _nearby_rest_panels(other_req, mode)]


def _expand_initial_states(
    event: _StepEvent,
    splits: list[tuple[tuple[int, ...], tuple[int, ...]]],
    weights: StyleWeights,
    mode: ModeType,
) -> dict[_DPState, float]:
    n_req = len({n.lane for n in event.pressed_notes} | {n.lane for n in event.active_hold_notes})
    pressed_lanes = {n.lane for n in event.pressed_notes}
    states: dict[_DPState, float] = {}

    for l_req, r_req in splits:
        split_n_req = len(set(l_req) | set(r_req))
        l_cands = [l_req] if l_req else _nearby_rest_panels(r_req, mode)
        r_cands = [r_req] if r_req else _nearby_rest_panels(l_req, mode)
        p_l = tuple(p for p in l_req if p in pressed_lanes)
        p_r = tuple(p for p in r_req if p in pressed_lanes)
        moved = "BOTH" if (p_l and p_r) else ("L" if p_l else ("R" if p_r else "NONE"))

        for l_pan in l_cands:
            for r_pan in r_cands:
                if set(l_pan) & set(r_pan):
                    continue
                for facing in FACINGS:
                    pc = _pose_cost(l_pan, r_pan, facing, split_n_req, weights, mode)
                    if pc is None:
                        continue
                    # Strongly prefer opening a chart near facing 0° unless forced
                    init_facing_bias = 0.0 if facing == 0 else (abs(facing) / 90.0) * 1.2
                    st = _DPState(
                        left_panels=l_pan,
                        right_panels=r_pan,
                        facing=facing,
                        last_moved=moved,
                        rot_dir=0,
                    )
                    total = pc + init_facing_bias
                    if st not in states or total < states[st]:
                        states[st] = total
    return states


def solve_footing(
    chart: ChartData,
    style: StyleConfig | None = None,
    overrides: dict[str, FootSide] | None = None,
) -> FootingPlan:
    """
    Solve globally optimal Pump It Up foot placement via Viterbi DP (with beam pruning for Double).
    """
    resolved_style, weights = resolve_style_config(style)
    override_map = overrides or {}
    events = _build_events(chart)
    if not events:
        return FootingPlan(playfield_id=chart.playfield_id, style=resolved_style)

    beam_width = 96 if chart.mode == "single" else 100
    # Pre-cache pose_cost by (l_pan, r_pan, n_req) -> top-3 valid facings (always keeping 0°)
    pose_cache: dict[tuple[tuple[int, ...], tuple[int, ...], int], list[tuple[int, float]]] = {}

    def _valid_facings_for(
        l_pan: tuple[int, ...], r_pan: tuple[int, ...], n_req: int
    ) -> list[tuple[int, float]]:
        key = (l_pan, r_pan, n_req)
        cached = pose_cache.get(key)
        if cached is not None:
            return cached
        res: list[tuple[int, float]] = []
        zero_item: tuple[int, float] | None = None
        for f in FACINGS:
            pc = _pose_cost(l_pan, r_pan, f, n_req, weights, chart.mode)
            if pc is not None:
                item = (f, pc)
                res.append(item)
                if f == 0:
                    zero_item = item
        if len(res) > 3:
            res.sort(key=lambda it: it[1])
            top = res[:3]
            if zero_item is not None and all(f != 0 for f, _ in top):
                top[-1] = zero_item
            res = top
        pose_cache[key] = res
        return res

    # DP tables: dp_layers[i] maps _DPState -> (best_cost, prev_state_or_None, extra_flags)
    dp_layers: list[dict[_DPState, tuple[float, _DPState | None, bool]]] = []
    unresolved_indices: set[int] = set()
    # Keep track of the last valid layer index for unresolved skips
    last_valid_layer_idx: int | None = None

    for idx, event in enumerate(events):
        splits = _generate_foot_splits(event, override_map)
        if not splits:
            unresolved_indices.add(idx)
            dp_layers.append({})
            continue

        if last_valid_layer_idx is None:
            init = _expand_initial_states(event, splits, weights, chart.mode)
            if not init:
                unresolved_indices.add(idx)
                dp_layers.append({})
                continue
            trimmed = dict(sorted(init.items(), key=lambda kv: kv[1])[:beam_width])
            dp_layers.append({st: (cost, None, False) for st, cost in trimmed.items()})
            last_valid_layer_idx = idx
            continue

        prev_layer = dp_layers[last_valid_layer_idx]
        prev_event = events[last_valid_layer_idx]
        dt = event.time_sec - prev_event.time_sec
        # Track when each lane was last occupied (hold end or tap hit) before this event
        # so an idle tap foot gets its true multi-step travel time while a just-released hold
        # uses its tight post-release travel time (event.time_sec - hold_end_sec).
        prev_hold_ends: dict[int, float] = {}
        for prev_i in range(max(0, last_valid_layer_idx - 2), last_valid_layer_idx + 1):
            ev_p = events[prev_i]
            for hn in ev_p.pressed_notes:
                if hn.kind == "hold" and hn.end_sec is not None:
                    prev_hold_ends[hn.lane] = max(prev_hold_ends.get(hn.lane, 0.0), hn.end_sec)
            for hn in ev_p.active_hold_notes:
                if hn.end_sec is not None:
                    prev_hold_ends[hn.lane] = max(prev_hold_ends.get(hn.lane, 0.0), hn.end_sec)
        prev_pressed_lanes = {n.lane for n in prev_event.pressed_notes}
        prev_prev_time = events[last_valid_layer_idx - 1].time_sec if last_valid_layer_idx >= 1 else prev_event.time_sec

        pressed_lanes = {n.lane for n in event.pressed_notes}
        hold_lanes = {n.lane for n in event.active_hold_notes}
        has_hold_step = bool(hold_lanes) or any(n.kind == "hold" for n in event.pressed_notes)
        n_req = len(pressed_lanes | hold_lanes)

        next_layer: dict[_DPState, tuple[float, _DPState | None, bool]] = {}

        for prev_st, (prev_cost, _, _) in prev_layer.items():
            prev_l_set = set(prev_st.left_panels)
            prev_r_set = set(prev_st.right_panels)

            for l_req, r_req in splits:
                # Check hold continuity
                hold_switched = False
                for h in hold_lanes:
                    if h in prev_l_set and h not in l_req:
                        hold_switched = True
                        break
                    if h in prev_r_set and h not in r_req:
                        hold_switched = True
                        break

                p_l = tuple(p for p in l_req if p in pressed_lanes)
                p_r = tuple(p for p in r_req if p in pressed_lanes)
                moved = "BOTH" if (p_l and p_r) else ("L" if p_l else ("R" if p_r else "NONE"))

                # PIU judges hold releases strictly: avoid lifting a holding foot off its panel
                # at or right after hold.end_sec (<0.08s) when the free foot can cover or bracket.
                early_hold_rel_pen = 0.0
                if p_l and (set(p_l) - prev_l_set):
                    hl_ends = [prev_hold_ends[p] for p in prev_st.left_panels if p in prev_hold_ends]
                    if hl_ends:
                        gap_l = event.time_sec - max(hl_ends)
                        if gap_l < 0.08:
                            early_hold_rel_pen += 9.0 * (1.0 - max(0.0, gap_l) / 0.08)
                if p_r and (set(p_r) - prev_r_set):
                    hr_ends = [prev_hold_ends[p] for p in prev_st.right_panels if p in prev_hold_ends]
                    if hr_ends:
                        gap_r = event.time_sec - max(hr_ends)
                        if gap_r < 0.08:
                            early_hold_rel_pen += 9.0 * (1.0 - max(0.0, gap_r) / 0.08)

                l_opts = [(l_req, False)] if l_req else _idle_options(prev_st.left_panels, r_req, chart.mode)
                r_opts = [(r_req, False)] if r_req else _idle_options(prev_st.right_panels, l_req, chart.mode)

                split_n_req = len(set(l_req) | set(r_req))
                for l_pan, fs_l in l_opts:
                    for r_pan, fs_r in r_opts:
                        if set(l_pan) & set(r_pan):
                            continue
                        footswitched = fs_l or fs_r

                        for facing, pc in _valid_facings_for(l_pan, r_pan, split_n_req):
                            # Standing backwards (>=135°) or back-diagonal (>105° disguised as ±90°) while holding a long note is awkward
                            hold_back_pen = 0.0
                            if has_hold_step:
                                if abs(facing) >= 135:
                                    hold_back_pen = 5.5
                                elif 75 <= abs(facing) <= 120:
                                    lp_c = foot_centroid(l_pan)
                                    rp_c = foot_centroid(r_pan)
                                    if (rp_c[0] - lp_c[0]) < -0.25:
                                        hold_back_pen = 4.2 * weights.twist
                            # Avoid adding an unnecessary tap bracket onto a foot that is already pinned on a hold
                            # (both on n_req<=2 AND on hold + 2-note chord where the free foot can bracket the chord!)
                            hold_bracket_pen = 0.0
                            if hold_lanes:
                                l_hold_br = len(l_pan) == 2 and bool(set(l_pan) & hold_lanes)
                                r_hold_br = len(r_pan) == 2 and bool(set(r_pan) & hold_lanes)
                                if l_hold_br or r_hold_br:
                                    if split_n_req <= 2:
                                        hold_bracket_pen = weights.bracket * 1.4
                                    elif split_n_req == 3:
                                        hold_bracket_pen = 6.5
                            delta = shortest_angle_diff(prev_st.facing, facing)
                            if delta > 0:
                                next_rot_dir = 1
                            elif delta < 0:
                                next_rot_dir = -1
                            else:
                                next_rot_dir = prev_st.rot_dir if abs(facing) >= 90 else 0

                            cur_st = _DPState(
                                left_panels=l_pan,
                                right_panels=r_pan,
                                facing=facing,
                                last_moved=moved,
                                rot_dir=next_rot_dir,
                            )
                            # Compute true available travel time for L and R:
                            # - If the foot was pinned by a hold, it is only free after hold_end.
                            # - If the foot was NOT pressed on prev_event (idle tap foot), it had since prev_prev_event.
                            base_rel_l = prev_event.time_sec if (set(prev_st.left_panels) & prev_pressed_lanes) else prev_prev_time
                            base_rel_r = prev_event.time_sec if (set(prev_st.right_panels) & prev_pressed_lanes) else prev_prev_time
                            rel_l = max((prev_hold_ends.get(p, base_rel_l) for p in prev_st.left_panels), default=base_rel_l)
                            rel_r = max((prev_hold_ends.get(p, base_rel_r) for p in prev_st.right_panels), default=base_rel_r)
                            dt_avail_l = max(0.04, event.time_sec - min(event.time_sec, rel_l))
                            dt_avail_r = max(0.04, event.time_sec - min(event.time_sec, rel_r))

                            tc = _transition_cost(
                                prev_st,
                                cur_st,
                                p_l,
                                p_r,
                                dt,
                                dt_avail_l,
                                dt_avail_r,
                                weights,
                                hold_switched,
                                footswitched,
                            )
                            total = prev_cost + pc + hold_back_pen + hold_bracket_pen + early_hold_rel_pen + tc
                            existing = next_layer.get(cur_st)
                            if existing is None or total < existing[0]:
                                next_layer[cur_st] = (total, prev_st, hold_switched)

        if not next_layer:
            # Extremely rare: constraints conflicted with beam; mark unresolved and carry on
            unresolved_indices.add(idx)
            dp_layers.append({})
            continue

        if len(next_layer) > beam_width:
            sorted_items = sorted(next_layer.items(), key=lambda kv: kv[1][0])[:beam_width]
            next_layer = dict(sorted_items)

        dp_layers.append(next_layer)
        last_valid_layer_idx = idx

    # Backtrack optimal path across valid layers
    chosen_states: dict[int, tuple[_DPState, bool]] = {}
    if last_valid_layer_idx is not None:
        final_layer = dp_layers[last_valid_layer_idx]
        best_st = min(final_layer.items(), key=lambda kv: kv[1][0])[0]
        cur_idx: int | None = last_valid_layer_idx
        cur_st: _DPState | None = best_st
        valid_indices = [i for i in range(len(events)) if i not in unresolved_indices]
        pos = len(valid_indices) - 1
        while pos >= 0 and cur_st is not None:
            layer_i = valid_indices[pos]
            _, prev_st, hold_sw = dp_layers[layer_i][cur_st]
            chosen_states[layer_i] = (cur_st, hold_sw)
            cur_st = prev_st
            pos -= 1

    # Assemble FootingSteps + unwrapped cumulative yaw & pattern tags
    steps: list[FootingStep] = []
    summary = FootingSummary(total_steps=len(events))
    summary.low_confidence_count = sum(
        1 for n in chart.notes if n.confidence < LOW_CONFIDENCE_THRESHOLD
    )

    prev_valid_st: _DPState | None = None
    prev_valid_time: float | None = None
    cum_yaw = 0.0
    spin_accum = 0.0

    for idx, event in enumerate(events):
        if idx not in chosen_states:
            summary.unresolved_count += 1
            fallback_l = list(prev_valid_st.left_panels) if prev_valid_st else [0]
            fallback_r = list(prev_valid_st.right_panels) if prev_valid_st else [4]
            fallback_f = prev_valid_st.facing if prev_valid_st else 0
            steps.append(
                FootingStep(
                    step_index=idx,
                    time_sec=event.time_sec,
                    assignments={},
                    left_panels=fallback_l,
                    right_panels=fallback_r,
                    facing_deg=fallback_f,
                    cumulative_yaw_deg=round(cum_yaw, 1),
                    tags=["UNRESOLVED"],
                )
            )
            continue

        st, hold_sw = chosen_states[idx]
        tags: list[str] = []

        # Update cumulative yaw and detect 360° spins
        if prev_valid_st is not None:
            delta = shortest_angle_diff(prev_valid_st.facing, st.facing)
            cum_yaw += delta
            if delta != 0:
                if spin_accum == 0 or (spin_accum > 0 and delta > 0) or (spin_accum < 0 and delta < 0):
                    spin_accum += delta
                else:
                    spin_accum = delta
                if abs(spin_accum) >= 315.0:
                    tags.append("SPIN_360")
                    summary.spin_count += 1
                    spin_accum = 0.0
            elif st.facing == 0:
                spin_accum = 0.0

            # Double-step tag (only meaningful on non-pause intervals < 0.45s)
            assert prev_valid_time is not None
            dt = event.time_sec - prev_valid_time
            if st.last_moved in ("L", "R") and st.last_moved == prev_valid_st.last_moved and dt < 0.45:
                tags.append("DOUBLE_STEP")
                summary.double_step_count += 1

        if abs(st.facing) >= 165:
            tags.append("BACK_180")
            summary.back_180_count += 1
        elif 75 <= abs(st.facing) < 165:
            tags.append("TWIST")
            summary.twist_count += 1

        if hold_sw:
            tags.append("HOLD_SWITCH")

        # Toe / Heel assignment for brackets
        l_toe: int | None = None
        l_heel: int | None = None
        r_toe: int | None = None
        r_heel: int | None = None

        if len(st.left_panels) == 2:
            l_toe, l_heel, _ = classify_bracket_toe_heel(
                st.left_panels[0], st.left_panels[1], st.facing, "L"
            )
        if len(st.right_panels) == 2:
            r_toe, r_heel, _ = classify_bracket_toe_heel(
                st.right_panels[0], st.right_panels[1], st.facing, "R"
            )

        if len(st.left_panels) == 2 or len(st.right_panels) == 2:
            tags.append("BRACKET")
            summary.bracket_count += 1

        # Map each pressed & held note to its FootAssignment
        assignments: dict[str, FootAssignment] = {}
        l_set = set(st.left_panels)
        r_set = set(st.right_panels)

        def _part_for(foot: FootSide, lane: int) -> str:
            if foot == "L" and len(st.left_panels) == 2:
                return "toe" if lane == l_toe else "heel"
            if foot == "R" and len(st.right_panels) == 2:
                return "toe" if lane == r_toe else "heel"
            return "full"

        for note in event.pressed_notes:
            foot: FootSide = "L" if note.lane in l_set else "R"
            assignments[note.id] = FootAssignment(
                foot=foot,
                part=_part_for(foot, note.lane),  # type: ignore[arg-type]
                lane=note.lane,
                is_hold_continuation=False,
            )
        for note in event.active_hold_notes:
            if note.lane in l_set:
                foot = "L"
            elif note.lane in r_set:
                foot = "R"
            else:
                continue
            assignments[note.id] = FootAssignment(
                foot=foot,
                part=_part_for(foot, note.lane),  # type: ignore[arg-type]
                lane=note.lane,
                is_hold_continuation=True,
            )

        steps.append(
            FootingStep(
                step_index=idx,
                time_sec=event.time_sec,
                assignments=assignments,
                left_panels=list(st.left_panels),
                right_panels=list(st.right_panels),
                left_part="bracket" if len(st.left_panels) == 2 else "full",
                right_part="bracket" if len(st.right_panels) == 2 else "full",
                left_toe_lane=l_toe,
                left_heel_lane=l_heel,
                right_toe_lane=r_toe,
                right_heel_lane=r_heel,
                facing_deg=st.facing,
                cumulative_yaw_deg=round(cum_yaw, 1),
                tags=tags,
            )
        )
        prev_valid_st = st
        prev_valid_time = event.time_sec

    if resolved_style.heel_toe and steps:
        _assign_heel_toe_min_movement(steps)

    return FootingPlan(
        playfield_id=chart.playfield_id,
        style=resolved_style,
        steps=steps,
        summary=summary,
    )


_PANEL_SENSOR_RADIUS = 0.32
_SHOE_HALF_REACH = 0.30


def _project_to_panel_minkowski(
    tx: float, ty: float, px: float, py: float, facing_deg: int
) -> tuple[float, float]:
    """
    Project target shoe center (tx, ty) onto the continuous feasible region where
    any contact point along the shoe [-d, +d]*fwd touches the panel's inner sensor
    box [px-r, px+r] x [py-r, py+r].
    """
    rad = math.radians(facing_deg)
    fx = math.sin(rad)
    fy = math.cos(rad)
    r = _PANEL_SENSOR_RADIUS
    d = _SHOE_HALF_REACH
    best_x, best_y = px, py
    best_d2 = math.inf
    for u in (-d, -d * 0.5, 0.0, d * 0.5, d):
        cx = max(px - r, min(px + r, tx + u * fx))
        cy = max(py - r, min(py + r, ty + u * fy))
        sx = cx - u * fx
        sy = cy - u * fy
        d2 = (sx - tx) ** 2 + (sy - ty) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_x, best_y = sx, sy
    return (best_x, best_y)


def _assign_heel_toe_min_movement(steps: list[FootingStep]) -> None:
    """
    Continuous 2D minimum-movement trajectory optimizer (projected Gauss-Seidel).
    Groups contiguous same-panel runs so planted/held feet stay rock-solid stationary,
    freely places each shoe anywhere inside its panel+toe/heel Minkowski feasible region
    to minimize dt-weighted travel distance, separates L/R overlaps, and derives T/H/F
    contact labels directly from the resulting geometry.
    """
    n = len(steps)
    if n == 0:
        return

    # Build contiguous same-panel runs per foot: (start_idx, end_idx_excl, panels, rep_facing)
    segs: dict[str, list[tuple[int, int, list[int], int]]] = {"L": [], "R": []}
    step_to_seg: dict[str, list[int]] = {"L": [0] * n, "R": [0] * n}
    seg_pos: dict[str, list[tuple[float, float]]] = {"L": [], "R": []}

    for side in ("L", "R"):
        i = 0
        while i < n:
            panels = steps[i].left_panels if side == "L" else steps[i].right_panels
            j = i + 1
            while j < n:
                nxt = steps[j].left_panels if side == "L" else steps[j].right_panels
                if nxt != panels:
                    break
                j += 1
            s_idx = len(segs[side])
            segs[side].append((i, j, panels, steps[i].facing_deg))
            for k in range(i, j):
                step_to_seg[side][k] = s_idx
            seg_pos[side].append(foot_centroid(tuple(panels)) if panels else (0.0, 0.0))
            i = j

    # Projected Gauss-Seidel iterations minimizing dt-weighted squared path length
    for _ in range(24):
        for side in ("L", "R"):
            s_list = segs[side]
            p_list = seg_pos[side]
            m = len(s_list)
            for s_idx in range(m):
                i0, i1, panels, f_deg = s_list[s_idx]
                if len(panels) != 1:
                    p_list[s_idx] = foot_centroid(tuple(panels)) if panels else (0.0, 0.0)
                    continue
                px, py = PANEL_COORDS[panels[0]]
                wx = 0.05 * px
                wy = 0.05 * py
                w_sum = 0.05
                if s_idx > 0:
                    dt = max(0.06, steps[i0].time_sec - steps[i0 - 1].time_sec)
                    w = min(3.5, 0.35 / dt)
                    wx += w * p_list[s_idx - 1][0]
                    wy += w * p_list[s_idx - 1][1]
                    w_sum += w
                if s_idx + 1 < m:
                    dt = max(0.06, steps[i1].time_sec - steps[i1 - 1].time_sec)
                    w = min(3.5, 0.35 / dt)
                    wx += w * p_list[s_idx + 1][0]
                    wy += w * p_list[s_idx + 1][1]
                    w_sum += w
                p_list[s_idx] = _project_to_panel_minkowski(wx / w_sum, wy / w_sum, px, py, f_deg)

        # Gentle L/R collision separation on simultaneous steps
        min_sep = 0.56
        for i in range(n):
            ls = step_to_seg["L"][i]
            rs = step_to_seg["R"][i]
            lx, ly = seg_pos["L"][ls]
            rx, ry = seg_pos["R"][rs]
            dx, dy = rx - lx, ry - ly
            dist = math.hypot(dx, dy)
            if 1e-4 < dist < min_sep:
                push = (min_sep - dist) * 0.5
                ux, uy = dx / dist, dy / dist
                l_pan = segs["L"][ls][2]
                r_pan = segs["R"][rs][2]
                if len(l_pan) == 1:
                    px, py = PANEL_COORDS[l_pan[0]]
                    seg_pos["L"][ls] = _project_to_panel_minkowski(
                        lx - push * ux, ly - push * uy, px, py, segs["L"][ls][3]
                    )
                if len(r_pan) == 1:
                    px, py = PANEL_COORDS[r_pan[0]]
                    seg_pos["R"][rs] = _project_to_panel_minkowski(
                        rx + push * ux, ry + push * uy, px, py, segs["R"][rs][3]
                    )

    # Write optimized positions and geometry-derived Toe/Heel/Full labels onto steps
    for i, st in enumerate(steps):
        rad = math.radians(st.facing_deg)
        fx, fy = math.sin(rad), math.cos(rad)
        for side in ("L", "R"):
            panels = st.left_panels if side == "L" else st.right_panels
            sx, sy = seg_pos[side][step_to_seg[side][i]]
            pos_out = [round(sx, 3), round(sy, 3)]
            if len(panels) >= 2:
                part = "bracket"
            elif len(panels) == 1:
                px, py = PANEL_COORDS[panels[0]]
                proj = (px - sx) * fx + (py - sy) * fy
                if proj > 0.14:
                    part = "toe"
                elif proj < -0.14:
                    part = "heel"
                else:
                    part = "full"
            else:
                part = "full"

            if side == "L":
                st.left_pos = pos_out
                st.left_part = part  # type: ignore[assignment]
            else:
                st.right_pos = pos_out
                st.right_part = part  # type: ignore[assignment]
            for asn in st.assignments.values():
                if asn.foot == side and len(panels) == 1:
                    asn.part = part  # type: ignore[assignment]
