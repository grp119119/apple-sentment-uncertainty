"""Pure observation adapter and interaction transitions. No conversation history here."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from affective.multimodal import Modality, MultimodalObservation
from affective.perception.adapter import build_observation_from_records, safe_fuse_records
from affective.fusion import fuse_observation
from ie_demo_pilot.policy_v1.policy_v1 import (
    EmotionOnlyV1Policy, PolicyV1, PolicyV1Input, Study2GuardrailState, Study2GuardrailWrapper,
)
from .contracts import Study2Condition, Study2Config


def bridge_input(observation, fusion=None, *, user_initiated, receptive=True):
    """Accept either PerceptionRecords or a native observation + optional FusionResult."""
    if isinstance(observation, MultimodalObservation):
        obs = observation
        fusion = fusion or fuse_observation(obs)
    else:
        records = tuple(observation)
        obs = build_observation_from_records(records)
        fusion = fusion or safe_fuse_records(records)
    active = {e.modality: e for e in obs.evidence if e.available and e.quality > 0}
    face = active.get(Modality.FACE)
    n = sum(e.emotion_distribution is not None for e in active.values())
    u = fusion.uncertainty
    c = u.cross_modal_disagreement
    if n >= 2 and c is None:
        raise ValueError("多路分类缺少分歧值")
    # Study 1 serialized the decision inputs to four places.
    return PolicyV1Input(
        has_language_channel=Modality.VOICE in active or Modality.TEXT in active,
        visual_available=face is not None, visual_quality=round(face.quality, 4) if face else None,
        signal_quality=round(u.signal_quality, 4), predictive_entropy=round(u.predictive_entropy, 4),
        cross_modal_disagreement=round(c, 4) if n >= 2 else None,
        dominant_emotion=fusion.affect.dominant_emotion,
        user_initiated=user_initiated, receptive=receptive,
    )


BASELINE_NEUTRAL_MIST = 0.25


def intent(text):
    """Demo command grammar, intentionally avoids treating quoted stories as commands."""
    s = re.sub(r"[\s，。？！,.!?、～~]+", "", text)
    s = re.sub(r"^(?:麻烦|请|我想要|我想|现在|能不能|可以帮我)*", "", s)
    s = re.sub(r"(?:了|吧|啦|好吗|谢谢|啊|呀|可以吗)+$", "", s)
    if re.fullmatch(r"(?:结束|退出|停止)(?:这次|本次)?(?:实验|体验|会话|互动|对话|测试)?|(?:我)?不想(?:再)?继续(?:实验|体验)?", s):
        return "exit"
    s = re.sub(r"^我(?:有点|有些|真的|很)?累(?:了)?(?:请)?", "", s)
    if re.fullmatch(r"我不想(?:再)?说话|(?:你)?(?:先)?(?:不用|别|不要)(?:回复|回应)我?", s):
        return "explicit_silent"
    if re.fullmatch(r"(?:你)?(?:先)?(?:闭嘴|安静|别出声|不要出声|别说(?:话)?|不要说(?:话)?|别再说话|不要再说话|不用回应|别回复|别讲话|别发出声音)", s):
        return "explicit_silent"
    if re.fullmatch(r"(?:你)?(?:先)?(?:别|不要|不用|别再|不要再)打扰(?:我)?|(?:让)?(?:我)?(?:想)?(?:自己)?(?:静静|静一静|安静一会儿?)|先暂停|暂停", s):
        return "explicit_ack"
    return "none"


@dataclass(frozen=True)
class State:
    guard: Study2GuardrailState = field(default_factory=Study2GuardrailState)
    last_delivered: str | None = None
    last_passive: bool = False
    passive_used: bool = False
    resting: bool = False
    exited: bool = False


@dataclass(frozen=True)
class Event:
    kind: str   # speech, text, initiated (explicit demo cue with no audio), silence
    text: str = ""
    seconds: float = 0.
    face_absent_continuous: bool = False

    def initiated(self, config: Study2Config):
        if self.kind == "silence":
            if self.text:
                raise ValueError("静默事件不能包含发言")
            return False if self.seconds >= config.passive_silence_window_s else None
        if self.kind == "speech" and self.seconds < config.vad_utterance_end_s:
            return None
        if self.kind not in ("speech", "text", "initiated"):
            raise ValueError("未知事件")
        if self.kind != "initiated" and not self.text.strip():
            return None
        return True


@dataclass(frozen=True)
class Decision:
    core_mode: str | None
    guarded_mode: str | None
    flags: dict
    guard_state: dict
    defer_mode: str
    next_state: State
    reasons: tuple = ()

    @property
    def mode_changed(self):
        return self.core_mode != self.guarded_mode


_CORE = PolicyV1()
_BASE = EmotionOnlyV1Policy()
_WRAPPER = Study2GuardrailWrapper(_CORE)


def transition(state, event, observation, fusion, condition, config):
    """None means no turn. Only a delivered question can start the response timer."""
    active = event.initiated(config)
    if state.exited or active is None:
        return None
    if state.resting and (not active or not event.text.strip()):
        return None
    followup = state.last_delivered in ("TENTATIVE", "CONFIRM")
    if not active and state.passive_used and not followup:
        return None
    command = intent(event.text)
    flags = {"confirm_cap": False, "passive_cooldown": False}
    before = state.guard
    edge = not active and state.last_passive and state.last_delivered == "TENTATIVE"
    audit = dict(before=asdict(before), after=asdict(before), unanswered_edge=edge)
    if command == "exit":
        return Decision(None, None, flags, audit, "none", State(exited=True)), None
    inp = bridge_input(observation, fusion, user_initiated=active, receptive=command == "none")
    ours = Study2Condition(condition) == Study2Condition.OURS
    core = (_CORE if ours else _BASE).decide(inp)
    final = core
    guard = Study2GuardrailState()
    if ours:
        final, guard = _WRAPPER.decide_turn(inp, before, previous_passive_tentative_unanswered=edge)
        flags["confirm_cap"] = core.mode.value == "CONFIRM" and before.consecutive_confirm_count >= 1
        flags["passive_cooldown"] = not active and inp.receptive and (
            edge or before.passive_cooldown_turns_remaining > 0)
    audit["after"] = asdict(guard)
    if not active and followup and ours:
        command = "implicit_silent"
    # Natural withdrawal is a presentation veto. Preserve the two unmodified policy results.
    new = State(guard, last_passive=not active, passive_used=not active, resting=command != "none")
    return Decision(core.mode.value, final.mode.value, flags, audit, command, new, final.reasons), inp


def sky_for(valence, arousal):
    if valence >= .2:
        return "sunny"
    if valence <= -.2 and arousal is not None:
        return "wind" if arousal >= .6 else "rain"
    return "still"


def mist_for(uncertainty):
    """Display only. Combine continuous cues, never branch on a policy action."""
    if uncertainty is None:
        return 0.

    def ramp(x, lo, hi):
        t = min(1., max(0., (x-lo)/(hi-lo)))
        return t*t*(3-2*t)

    u = uncertainty
    risk = max(ramp(u.predictive_entropy, .50, .90),
               ramp(u.cross_modal_disagreement or 0., .15, .65),
               ramp(1-u.signal_quality, .15, .75),
               ramp(1-u.data_coverage, 0., 2/3))
    return round(.05 + .90*risk, 4)


def ambient_signal(condition, valence, volume, decision, *, arousal=None, uncertainty=None, stage=1):
    ours = Study2Condition(condition) == Study2Condition.OURS
    posture = "open"
    if decision.guarded_mode == "DEFER" or (ours and decision.defer_mode == "implicit_silent"):
        posture = "fade"
    elif ours:
        posture = {"CONFIRM": "listen", "TENTATIVE": "lean", "WAIT": "rest"}.get(
            decision.guarded_mode, "open")
    signal = dict(warmth=max(0., min(1., .5 + valence * .5)), volume=volume,
                  spread=.15, glow=1., breath=.85, sky=sky_for(valence, arousal),
                  mist=mist_for(uncertainty) if ours else BASELINE_NEUTRAL_MIST, posture=posture, stage=stage)
    if ours:
        signal["spread"] = {"CONFIRM": .88, "TENTATIVE": .52}.get(decision.guarded_mode, .15)
        if decision.guarded_mode == "WAIT" or decision.defer_mode != "none":
            signal.update(glow=.32, breath=.28, spread=.32)
    return signal
