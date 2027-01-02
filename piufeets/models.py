from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


ModeType = Literal["single", "double"]
ColorChannel = Literal["blue", "red", "yellow"]
LayoutType = Literal["single_solo", "dual_single", "double", "coop_2", "coop_3"]
FootSide = Literal["L", "R"]
FootPart = Literal["full", "toe", "heel", "bracket"]
NoteKind = Literal["tap", "hold"]
PresetName = Literal["standard", "bracket", "low_twist", "custom"]


class VideoMeta(BaseModel):
    video_id: str
    title: str
    source_url: str | None = None
    source_type: Literal["youtube", "local"] = "youtube"
    channel: str | None = None
    duration_sec: float = 0.0
    fps: float = 60.0
    width: int = 1280
    height: int = 720
    difficulty_hints: list[str] = Field(default_factory=list)
    created_at: str = ""


class PlayfieldLayout(BaseModel):
    id: str  # "p1", "p2", or "double"
    label: str
    mode: ModeType
    receptor_y: float  # normalized 0..1
    lane_x: list[float]  # length 5 (single) or 10 (double), normalized 0..1
    lane_width: float  # normalized 0..1
    scan_y_top: float
    scan_y_bottom: float
    confidence: float = 1.0
    color_channel: ColorChannel | None = None


class LayoutData(BaseModel):
    layout_type: LayoutType
    width: int
    height: int
    fps: float
    duration_sec: float
    play_start_sec: float
    play_end_sec: float
    playfields: list[PlayfieldLayout]


class ScrollSegment(BaseModel):
    start_sec: float
    end_sec: float
    norm_vy_per_sec: float  # positive means notes move upward (decreasing y)


class ChartNote(BaseModel):
    id: str
    lane: int
    time_sec: float
    end_sec: float | None = None
    kind: NoteKind = "tap"
    confidence: float = 1.0
    source: Literal["auto", "manual", "simfile"] = "auto"


class SimfileChartRef(BaseModel):
    song_id: str
    path: str
    title: str
    chart_index: int
    chart_desc: str
    sync_offset_sec: float = 0.0
    base_vy: float = 0.72
    speed_scale: float = 1.0
    sync_confidence: float = 0.0


class ChartData(BaseModel):
    video_id: str
    playfield_id: str
    label: str
    mode: ModeType
    scroll_segments: list[ScrollSegment] = Field(default_factory=list)
    notes: list[ChartNote] = Field(default_factory=list)
    chart_source: Literal["vision", "simfile"] = "vision"
    simfile_ref: SimfileChartRef | None = None


class SyncTracePlayfield(BaseModel):
    playfield_id: str
    n_lanes: int
    n_samples: int
    sample_hz: float = 100.0
    t_start_sec: float = 0.0
    onsets_b64: str
    vel_times: list[float] = Field(default_factory=list)
    vel_norm_vy: list[float] = Field(default_factory=list)
    median_vy: float = 0.72


class SyncTrace(BaseModel):
    video_id: str
    duration_sec: float = 0.0
    sample_hz: float = 100.0
    playfields: dict[str, SyncTracePlayfield] = Field(default_factory=dict)


class StyleWeights(BaseModel):
    double_step: float = 12.0
    twist: float = 1.2
    back_twist: float = 4.5
    spin_bonus: float = 0.65  # lower = easier smooth 360 spins; higher = discourage spins
    bracket: float = 7.5
    move_speed: float = 1.4
    front_back_cross: float = 1.8
    side_bias: float = 0.25


class StyleConfig(BaseModel):
    preset: PresetName = "standard"
    weights: StyleWeights | None = None
    heel_toe: bool = True


class FootAssignment(BaseModel):
    foot: FootSide
    part: FootPart = "full"
    lane: int
    is_hold_continuation: bool = False


class FootingStep(BaseModel):
    step_index: int
    time_sec: float
    assignments: dict[str, FootAssignment] = Field(default_factory=dict)
    left_panels: list[int] = Field(default_factory=list)
    right_panels: list[int] = Field(default_factory=list)
    left_part: FootPart = "full"
    right_part: FootPart = "full"
    left_pos: list[float] | None = None
    right_pos: list[float] | None = None
    left_toe_lane: int | None = None
    left_heel_lane: int | None = None
    right_toe_lane: int | None = None
    right_heel_lane: int | None = None
    facing_deg: int = 0
    cumulative_yaw_deg: float = 0.0
    tags: list[str] = Field(default_factory=list)


class FootingSummary(BaseModel):
    total_steps: int = 0
    twist_count: int = 0
    spin_count: int = 0
    back_180_count: int = 0
    bracket_count: int = 0
    double_step_count: int = 0
    low_confidence_count: int = 0
    unresolved_count: int = 0


class FootingPlan(BaseModel):
    playfield_id: str
    style: StyleConfig
    steps: list[FootingStep] = Field(default_factory=list)
    summary: FootingSummary = Field(default_factory=FootingSummary)


class JobStatus(BaseModel):
    job_id: str
    video_id: str | None = None
    title: str = ""
    source_type: Literal["youtube", "local", "reanalyze", "reextract"] = "youtube"
    source_label: str = ""
    status: Literal["queued", "running", "completed", "failed", "cancelled"] = "queued"
    stage: str = "queued"
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    created_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None


class QueueState(BaseModel):
    max_workers: int = 2
    paused: bool = False
    jobs: list[JobStatus] = Field(default_factory=list)
