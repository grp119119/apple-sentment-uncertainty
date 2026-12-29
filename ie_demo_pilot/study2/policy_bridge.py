"""Study 2 adapter and pure transitions. Only displayed speech can seed care."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace

from affective.models import AffectLabel, InterventionMode
from affective.multimodal import Modality, MultimodalObservation
from affective.perception.adapter import build_observation_from_records, safe_fuse_records
from affective.fusion import fuse_observation
from ie_demo_pilot.policy_v1.policy_v1 import (
    EvidenceLevel, EmotionOnlyV1Policy, PolicyV1, PolicyV1Input, Study2GuardrailState, Study2GuardrailWrapper,
)
from .contracts import Study2Condition, Study2Config, Study2Mechanisms
from .semantics import interpret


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
    """Reject reported speech before splitting, then match only complete clauses."""
    text = re.sub(r"\s+", "", text)
    if re.search(r"(?:他|她|朋友|老板|导师|同事|别人|室友)们?"
                 r"(?:昨天|今天|当时|刚才|刚刚|之前|又|还|曾经|总是|经常|一直|对我|跟我|和我)*"
                 r"(?:说|让我|叫我|讲|觉得|喊|告诉我)", text):
        return "none"

    result = "none"
    for clause in re.split(r"[，。？！,.!?、；;～~]+", text):
        if not clause:
            continue
        # A denial ending at the separator can introduce a quoted command.
        if re.search(r"(?:没(?:有)?说|不是(?:说|让你|不想))$", clause):
            return result
        s = re.sub(r"^(?:是呀|是的|对呀|对啊|好呀|嗯|那?你(?:就|先)?|那?算了|行了|好了|好吧|得了|哎呀|其实|我?现在|我这会儿|"
                   r"我(?:有点|有些|真的|很)?累了?|麻烦|请|我?想要?|能不能|可以帮我)+", "", clause)
        s = re.sub(r"(?:了|吧|啦|好吗|行吗|谢谢|啊|呀|可以吗|好不好)+$", "", s)
        if re.fullmatch(r"(?:结束|退出|停止)(?:这次|本次)?(?:实验|体验|会话|互动|对话|测试)?|"
                        r"我?不想再?继续(?:实验|体验)?", s):
            return "exit"
        if re.fullmatch(r"我?不想再?(?:说话|听你(?:说话?|讲话))|你?先?(?:闭嘴|安静|"
                        r"(?:不用|别|不要)再?(?:出声|说话?|讲话|发出声音|(?:回复|回应)我?))", s):
            result = "explicit_silent"
        elif result == "none" and re.fullmatch(
                r"你?先?(?:别|不要|不用)再?打扰我?|让?我?想?(?:自己)?(?:静静|静一静|安静一会儿?)|"
                r"先?暂停(?:一下)?", s):
            result = "explicit_ack"
    return result


@dataclass(frozen=True)
class State:
    guard: Study2GuardrailState = field(default_factory=Study2GuardrailState)
    last_delivered: str | None = None
    last_passive: bool = False
    passive_used: bool = False
    resting: bool = False
    exited: bool = False
    last_question: bool = False

    @property
    def followup(self):
        return (self.last_delivered == "CONFIRM"
                or (self.last_passive and self.last_delivered == "TENTATIVE"))

    @property
    def allows_auto_silence(self):
        return (not self.resting and not self.exited and not self.passive_used
                and self.guard.passive_cooldown_turns_remaining == 0)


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


NEGATIVE_FACE_LABELS = frozenset({
    AffectLabel.SADNESS, AffectLabel.ANGER, AffectLabel.FEAR, AffectLabel.DISGUST,
})


def disagreement_kind(obs, inp, text):
    active = {e.modality: e for e in obs.evidence if e.available and e.quality > 0}
    face, audio = active.get(Modality.FACE), active.get(Modality.VOICE)
    c = inp.cross_modal_disagreement
    if c is None:
        return None
    high = c >= .50
    sem = interpret(text)
    if face and face.quality >= .45 and face.emotion_distribution and face.valence is not None:
        face_top1 = max(face.emotion_distribution, key=face.emotion_distribution.get)
        if (sem.direction == "positive" and face_top1 in NEGATIVE_FACE_LABELS
                and face.valence <= -.25
                and (high or (c >= .35 and audio
                              and audio.valence is not None and audio.valence <= -.25))):
            return "positive_vs_negative"
        if (sem.direction == "negative" and face_top1 == AffectLabel.JOY
                and face.emotion_distribution.get(AffectLabel.JOY, 0.) >= .35
                and face.valence >= .05 and c >= .35):
            return "negative_vs_positive"
    if high:
        # Correct a false positive text score locally, without modifying the observation.
        if all((sem.denied_positive and e.modality == Modality.TEXT)
               or (e.valence is not None and e.valence < 0) for e in active.values()):
            return "negative_subtypes"
        return "general"
    return None


def sustained_visual_sadness(obs, event) -> bool:
    if event.face_absent_continuous:
        return False
    active = {e.modality: e for e in obs.evidence if e.available and e.quality > 0}
    face = active.get(Modality.FACE)
    if not face or face.quality < .60 or not face.emotion_distribution or face.valence is None:
        return False
    top1 = max(face.emotion_distribution, key=face.emotion_distribution.get)
    return top1 == AffectLabel.SADNESS and face.valence <= -.35


def can_trigger_proactive_care(state, event, obs, session, config) -> bool:
    if (event.seconds < config.passive_silence_window_s or state.followup
            or not state.allows_auto_silence or state.last_question or not displayed_active(session)):
        return False
    last = session.turns[-1]
    if last.guarded_mode == "CONFIRM":
        return False
    sem = interpret(last.transcript)
    if sem.mild_refusal or sem.settled:
        return False
    return sem.distress or sem.companion_request or sustained_visual_sadness(obs, event)


def displayed_active(session):
    if not session or not session.turns:
        return False
    last = session.turns[-1]
    return (last.session_id == session.session_id and last.boundary["user_initiated"] is True
            and last.delivery.get("caption") == "displayed" and last.error is None
            and last.defer_mode == "none")


def transition(state, event, observation, fusion, condition, config, *,
               mechanisms=Study2Mechanisms(), session=None, automatic=False):
    """None means the event did not pass the turn boundary."""
    active = event.initiated(config)
    if state.exited or active is None:
        return None
    if state.resting and (not active or not event.text.strip()):
        return None
    if not active and state.passive_used and not state.followup:
        return None
    command = intent(event.text)
    if command == "exit":
        before = asdict(state.guard)
        return Decision(None, None, dict(confirm_cap=False, passive_cooldown=False),
                        dict(before=before, after=before.copy(), unanswered_edge=False),
                        "none", State(exited=True)), None
    if isinstance(observation, MultimodalObservation):
        obs = observation
    else:
        items = tuple(observation)
        obs = build_observation_from_records(items)
        fusion = fusion or safe_fuse_records(items)
    inp = bridge_input(obs, fusion, user_initiated=active, receptive=command == "none")
    return decide_snapshot(state, event, obs, inp, condition, mechanisms, session, automatic, command, config=config), inp


def decide_snapshot(state, event, obs, inp, condition, mechanisms, session, automatic, command, *, config=Study2Config()):
    """Run the same policy on a newly sensed or archived post-boundary input."""
    active = inp.user_initiated
    flags = {"confirm_cap": False, "passive_cooldown": False}
    before = state.guard
    edge = not active and state.last_passive and state.last_delivered == "TENTATIVE"
    audit = dict(before=asdict(before), after=asdict(before), unanswered_edge=edge)
    ours = Study2Condition(condition) == Study2Condition.OURS
    core = (_CORE if ours else _BASE).decide(inp)
    final = core
    guard = Study2GuardrailState()
    care_followup_wait = False
    if ours:
        if mechanisms.inconsistency_cue and active and inp.receptive:
            kind = disagreement_kind(obs, inp, event.text)
            if kind:
                flags["disagreement_kind"] = kind
        active_rem = (
            max(0, before.passive_cooldown_turns_remaining - 1)
            if (mechanisms.proactive_care and active and inp.receptive
                and before.passive_cooldown_turns_remaining > 0)
            else 0
        )
        if (mechanisms.high_h_decoupling and active and inp.receptive
                and core.mode == InterventionMode.CONFIRM
                and core.evidence_level != EvidenceLevel.INSUFFICIENT
                and inp.predictive_entropy >= .75 and inp.cross_modal_disagreement is not None
                and inp.cross_modal_disagreement < .50
                and flags.get("disagreement_kind") != "positive_vs_negative"):
            # Active TENTATIVE resets confirm_cap while decrementing proactive_care cooldown per active turn.
            flags["high_h_decoupled"] = True
            reason = "study2 v1.1: high-H (>=0.75) with valid low-C (<0.50) decoupled -> TENTATIVE"
            core = final = replace(core, mode=InterventionMode.TENTATIVE, reasons=core.reasons + (reason,))
            guard = Study2GuardrailState(0, active_rem)
        elif mechanisms.proactive_care and edge and inp.receptive and (
                session and session.turns and session.turns[-1].guardrail_flags.get("proactive_care")):
            # P0-2 Step 3: 2nd silence after proactive_care returns directly to quiet WAIT (no LLM, no deadlock).
            care_followup_wait = True
            flags["passive_cooldown"] = True
            reason = "study2 v1.1: second silence after proactive care -> quiet WAIT"
            final = replace(core, mode=InterventionMode.WAIT, reasons=core.reasons + (reason,))
            guard = Study2GuardrailState(0, max(1, before.passive_cooldown_turns_remaining))
        else:
            final, guard = _WRAPPER.decide_turn(inp, before, previous_passive_tentative_unanswered=edge)
            if mechanisms.proactive_care and before.passive_cooldown_turns_remaining > 0:
                # The frozen wrapper counts passive turns. Care counts only valid
                # user exchanges, committed by the matching display receipt.
                remaining = active_rem if active and inp.receptive else before.passive_cooldown_turns_remaining
                guard = replace(guard, passive_cooldown_turns_remaining=remaining)
            flags["confirm_cap"] = core.mode == InterventionMode.CONFIRM and before.consecutive_confirm_count >= 1
            flags["passive_cooldown"] = not active and inp.receptive and (
                edge or before.passive_cooldown_turns_remaining > 0)
        if (mechanisms.proactive_care and automatic and not active and core.mode == InterventionMode.WAIT
                and can_trigger_proactive_care(state, event, obs, session, config)):
            flags["proactive_care"] = True
            reason = "study2 v1.1: 10s contextual proactive care -> low-pressure TENTATIVE"
            final = replace(final, mode=InterventionMode.TENTATIVE, reasons=final.reasons + (reason,))
            guard = Study2GuardrailState(passive_cooldown_turns_remaining=2)
    audit["after"] = asdict(guard)
    if not active and state.followup and ours and not care_followup_wait:
        command = "implicit_silent"
    if state.last_question and command == "none" and final.mode in (
            InterventionMode.DIRECT, InterventionMode.CONFIRM, InterventionMode.TENTATIVE):
        flags["question_suppressed"] = True
    # Withdrawal vetoes presentation regardless of any speech recommendation.
    next_q = state.last_question if not active else False
    new = State(guard, last_passive=not active, passive_used=not active,
                resting=command != "none", last_question=next_q)
    return Decision(core.mode.value, final.mode.value, flags, audit, command, new, final.reasons)


def sky_for(valence, arousal):
    if valence >= .2:
        return "sunny"
    if valence <= -.36 and arousal is not None:
        return "wind" if arousal >= .6 else "rain"
    return "still"


def mist_for(uncertainty, *, visual_only=False):
    """Display only. Combine continuous cues, never branch on a policy action."""
    if uncertainty is None:
        return 0.

    def ramp(x, lo, hi):
        t = min(1., max(0., (x-lo)/(hi-lo)))
        return t*t*(3-2*t)

    u = uncertainty
    risk = max(ramp(u.predictive_entropy, .72, .93),
               0. if visual_only else ramp(u.cross_modal_disagreement or 0., .35, .75),
               ramp(1-u.signal_quality, .38, .80),
               0. if visual_only else ramp(1-u.data_coverage, 0., 2/3))
    return round(.05 + .90*risk, 4)


def ambient_signal(condition, valence, volume, decision, *, arousal=None, uncertainty=None, stage=1):
    ours = Study2Condition(condition) == Study2Condition.OURS
    posture = "open"
    if decision.guarded_mode == "DEFER" or decision.defer_mode != "none":
        posture = "fade"
    elif ours:
        posture = {"CONFIRM": "listen", "TENTATIVE": "lean", "WAIT": "rest"}.get(
            decision.guarded_mode, "open")
    signal = dict(warmth=max(0., min(1., .5 + valence * .5)), volume=volume,
                  spread=.15, glow=1., breath=.85, sky=sky_for(valence, arousal),
                  mist=mist_for(uncertainty) if ours else BASELINE_NEUTRAL_MIST, posture=posture, stage=stage)
    if posture == "fade":
        signal.update(glow=.32, breath=.28, spread=.32)
    elif posture == "rest":
        signal.update(glow=.78, breath=.58, spread=.26)
        if decision.next_state.last_passive:
            signal["mist"] = mist_for(uncertainty, visual_only=True)
    elif ours:
        signal["spread"] = {"CONFIRM": .88, "TENTATIVE": .52}.get(decision.guarded_mode, .15)
    return signal
