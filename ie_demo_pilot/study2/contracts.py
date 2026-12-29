"""Session log, turn log and a deliberately much smaller public display contract."""
from __future__ import annotations

import math
import re
import unicodedata
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum

POLICY_CORE_VERSION = "policy-v1.0-frozen"
REALIZER_VERSION = "realizer-v1.2"
STUDY2_CONFIG_VERSION = "study2-live-v1.0.1"
STUDY2_V1_1_CONFIG_VERSION = "study2-live-v1.1.1"


@dataclass(frozen=True)
class Study2Mechanisms:
    high_h_decoupling: bool = False
    inconsistency_cue: bool = False
    proactive_care: bool = False

    @property
    def any_enabled(self) -> bool:
        return self.high_h_decoupling or self.inconsistency_cue or self.proactive_care

    @classmethod
    def v1_0(cls):
        return cls()

    @classmethod
    def v1_1(cls):
        return cls(True, True, True)


class Study2Condition(StrEnum):
    OURS = "ours"
    BASELINE_EMOTION_ONLY = "baseline_emotion_only"


@dataclass(frozen=True)
class Study2Config:
    vad_utterance_end_s: float = 1.8
    passive_silence_window_s: float = 10.0

    def __post_init__(self):
        times = (self.vad_utterance_end_s, self.passive_silence_window_s)
        if not all(type(t) in (float, int) and math.isfinite(t) for t in times) or not 0 < times[0] < times[1]:
            raise ValueError("需满足 0 < 断句时间 < 被动观察时间")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(kw_only=True)
class Metadata:
    condition: Study2Condition
    config: Study2Config
    session_id: str
    session_status: str
    voided: bool
    policy_core_version: str = field(default=POLICY_CORE_VERSION, init=False)
    realizer_version: str = field(default=REALIZER_VERSION, init=False)
    mechanisms: Study2Mechanisms = field(default_factory=Study2Mechanisms)
    study2_config_version: str = field(default=STUDY2_CONFIG_VERSION, init=False)

    def __post_init__(self):
        if self.mechanisms.any_enabled:
            self.study2_config_version = STUDY2_V1_1_CONFIG_VERSION


@dataclass(kw_only=True)
class Turn(Metadata):
    schema: str = field(default="study2.turn.v1", init=False)
    turn_id: int
    timestamp: str = field(default_factory=utc)
    boundary: dict
    transcript: str
    observation: dict
    core_mode: str | None
    guarded_mode: str | None
    guardrail_flags: dict
    guardrail_state: dict
    mode_changed: bool
    defer_mode: str
    verbal_reply: str | None
    ambient_signal: dict
    journey: dict
    delivery: dict
    timing_ms: dict
    llm_called: bool
    error: str | None


TIMINGS = ("audio_ms", "visual_ms", "perception_wall_ms", "fusion_policy_ms",
           "generation_ms", "display_ms", "total_turn_ms")


def _percentile(values, p):
    """Linearly interpolate a sorted sample."""
    if not values:
        return None
    x = (len(values) - 1) * p
    lo = int(x)
    return round(values[lo] + (values[math.ceil(x)] - values[lo]) * (x - lo), 3)


def timing_summary(turns):
    summary = {}
    for key in TIMINGS:
        values = sorted(t.timing_ms[key] for t in turns if t.timing_ms.get(key) is not None)

        summary[key] = {"n": len(values), "p50": _percentile(values, .5), "p95": _percentile(values, .95)}
    return summary


def summarize_fps(samples=()):
    fps = sorted(rate for rate, _ in samples)
    frames = sorted(ms for _, ms in samples)
    return {
        "n": len(fps),
        "fps_min": round(fps[0], 3) if fps else None,
        "fps_p50": _percentile(fps, .5),
        "fps_p95": _percentile(fps, .95),
        "fps_mean": round(math.fsum(fps) / len(fps), 3) if fps else None,
        "frame_ms_p50": _percentile(frames, .5),
        "frame_ms_p95": _percentile(frames, .95),
    }


@dataclass(kw_only=True)
class Session(Metadata):
    schema: str = field(default="study2.session.v1", init=False)
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    config: Study2Config = field(default_factory=Study2Config)
    session_status: str = "ready"
    voided: bool = False
    created_at: str = field(default_factory=utc)
    turns: list[Turn] = field(default_factory=list)
    journey: list[dict] = field(default_factory=list)
    error: str | None = None
    mode: str = "demo"
    llm_backend: str = "mock"
    llm_model: str | None = None
    lock_llm_model: bool = False
    growth_count: int = 0
    lock_growth_stage: bool = False
    locked_stage: int = 4
    rejected_events: list[dict] = field(default_factory=list)
    fps_summary: dict = field(default_factory=summarize_fps)

    def record(self, event: str, **data):
        self.journey.append(dict(event=event, at=utc(), **data))

    def export(self):
        return asdict(self) | {"timing_summary_ms": timing_summary(self.turns)}


# Fail closed even under python -O. Match fullwidth text and untrusted model output.
_PRIVATE = re.compile(
    r"(?<![a-z])(?:ours|emotion[\s_-]*only|baseline|direct|tentative|confirm|wait|defer|"
    r"joy|happy|anger|angry|sadness|sad|fear|disgust|neutral|surprise|"
    r"policy[-_ ]?v|realizer[-_ ]?v|entropy|q[_ -]?fus|fps|frame_ms|fallback|content_guard|"
    r"generation[_ -]?id|merged[_ -]?segments|continuation[_ -]?merged|config[_ -]?check|"
    r"token[_ -]?usage|(?:prompt|completion|total)[_ -]?tokens|implicit_silent|explicit_(?:silent|ack)|"
    r"attempts|llm_backend|lock_growth_stage|locked_stage|vad_utterance_end_s|passive_silence_window_s|"
    r"policy_core_version|realizer_version|study2_config_version|study2[-_ ]?live|v1\.[01]|"
    r"mechanisms|study2mechanisms|disagreement_kind|positive_vs_negative|negative_vs_positive|negative_subtypes|"
    r"question_suppressed|last_question|(?:lock[_ -]?)?llm[_ -]?model|qwen[0-9.]*[-_ ]?(?:plus|max)?|"
    r"policy[-_ ]?profile|high[-_ ]?h[-_ ]?decoupl(?:ing|ed)|inconsistency[-_ ]?cue|"
    r"proactive[-_ ]?care)(?![a-z])|分歧度|预测熵|整体情感倾向|信息性质|感知确定度|提问约束|"
    r"跨模态一致性|回应原则|当前情境|偏轻快积极|偏紧绷高唤醒|偏低落沉重|偏平缓中性|"
    r"当前多模态线索|辅助参考,不代表用户真实感受|尚未证实具体感受|"
    r"(?<![a-z])[hc]\s*(?:值|为)?\s*[:=]?\s*[+-]?(?:\d|\.\d)|[\[\]【】]", re.I
)


def validate_caption(value):
    if value is None:
        return
    if type(value) is not str or not value.strip() or len(value) > 1200:
        raise ValueError("无效字幕")
    clean = unicodedata.normalize("NFKC", value)
    if (any(unicodedata.category(c) == "Cf" for c in clean)
            or _PRIVATE.search(clean) or _PRIVATE.search(re.sub(r"\s+", "", clean))):
        raise ValueError("字幕包含内部信息")


SPHERE_DEFAULTS = dict(warmth=.5, volume=0., spread=.15, glow=1., breath=.85)
GARDEN_DEFAULTS = dict(sky="still", mist=0., posture="open", stage=1)


def validate_garden(values):
    if type(values) is not dict or not values.keys() <= GARDEN_DEFAULTS.keys():
        raise ValueError("未知花园字段")
    v = GARDEN_DEFAULTS | values
    if (type(v["sky"]) is not str or v["sky"] not in ("sunny", "rain", "wind", "still")
            or type(v["posture"]) is not str or v["posture"] not in ("open", "lean", "listen", "rest", "fade")
            or type(v["stage"]) is not int or not 1 <= v["stage"] <= 4
            or type(v["mist"]) not in (int, float) or not 0 <= v["mist"] <= 1):
        raise ValueError("花园参数越界")


def project_participant_payload(turn: Turn | dict | None, *, screen="running", pulse=0.0,
                                garden=None):
    """Construct from a fixed allowlist. Never copy research keys or nested values."""
    if screen not in ("ready", "running", "ended"):
        raise ValueError("无效显示状态")
    row = asdict(turn) if isinstance(turn, Turn) else (turn or {})
    if screen != "running":
        row = {}
    caption = row.get("verbal_reply")
    validate_caption(caption)
    if row.get("delivery", {}).get("caption") == "superseded":
        caption = None
    if caption and (row.get("guarded_mode") == "WAIT" or
                    row.get("defer_mode") in ("implicit_silent", "explicit_silent")):
        raise ValueError("静默状态不得含字幕")
    signal = row.get("ambient_signal", SPHERE_DEFAULTS)
    if type(signal) is not dict or signal.keys() not in (
            SPHERE_DEFAULTS.keys(), (SPHERE_DEFAULTS | GARDEN_DEFAULTS).keys()):
        raise ValueError("无效显示字段")
    for x in (pulse, *(signal[k] for k in SPHERE_DEFAULTS)):
        if type(x) not in (int, float) or not 0 <= x <= 1:
            raise ValueError("显示参数越界")
    validate_garden({k:signal[k] for k in GARDEN_DEFAULTS if k in signal})
    if garden is None:
        garden = {}
    validate_garden(garden)
    visual = GARDEN_DEFAULTS | signal | garden
    return {"screen": screen, "caption": caption, "visual": visual, "pulse": pulse}
