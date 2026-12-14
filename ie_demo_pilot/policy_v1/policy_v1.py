"""Policy v1.0 (policy-v1.0-frozen): Streamlined uncertainty-aware interaction policy.

Strictly isolated under `ie_demo_pilot/policy_v1/` — zero edits to legacy v0.3 `affective/*`.

Design summary:
  - Removed legacy v0.3 bloat: NO ensemble_variance, NO top_two_margin, NO interaction_stage,
    NO 7-class user_need, NO arousal intensity tiers, NO privacy/time_pressure branches,
    NO 6-class ESConv support_action rule tree.
  - Only 3 observable/manipulable input axes:
      1. Evidence Sufficiency : INSUFFICIENT / DEGRADED / SUFFICIENT
      2. Affect Ambiguity     : LOW / MODERATE / HIGH (from H and C; C is strictly None on <2 modalities)
      3. Interaction Boundary : user_initiated (bool) & receptive (bool)
  - Single core decision axis: InterventionMode (DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER).
  - Study 2 multi-turn guardrails are provided as an opt-in outer wrapper (`Study2GuardrailWrapper`),
    NEVER enabled during single-turn Study 1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from affective.fusion import FusionResult
from affective.models import AffectLabel, InterventionMode
from affective.multimodal import MultimodalObservation

POLICY_V1_VERSION = "policy-v1.0-frozen"
FROZEN_THRESHOLDS_PATH = Path(__file__).resolve().parent / "thresholds_v1_frozen.json"


class EvidenceLevel(str, Enum):
    INSUFFICIENT = "INSUFFICIENT"
    DEGRADED = "DEGRADED"
    SUFFICIENT = "SUFFICIENT"


class AmbiguityLevel(str, Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"


def _validate_unit(name: str, val: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be numeric")
    f = float(val)
    if not 0.0 <= f <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {f}")
    return f


@dataclass(frozen=True)
class PolicyV1Thresholds:
    """Frozen minimal thresholds calibrated from Task 3 31-clip distribution."""

    q_min: float = 0.45
    h_moderate: float = 0.69
    h_high: float = 0.75
    c_moderate: float = 0.35
    c_high: float = 0.50

    def __post_init__(self) -> None:
        for field_name in ("q_min", "h_moderate", "h_high", "c_moderate", "c_high"):
            object.__setattr__(self, field_name, _validate_unit(field_name, getattr(self, field_name)))
        if self.h_moderate >= self.h_high:
            raise ValueError("h_moderate must be strictly less than h_high")
        if self.c_moderate >= self.c_high:
            raise ValueError("c_moderate must be strictly less than c_high")

    @classmethod
    def load_frozen(cls, path: Path = FROZEN_THRESHOLDS_PATH) -> "PolicyV1Thresholds":
        raw = json.loads(path.read_text(encoding="utf-8"))
        t = raw["thresholds"]
        return cls(
            q_min=float(t["q_min"]),
            h_moderate=float(t["h_moderate"]),
            h_high=float(t["h_high"]),
            c_moderate=float(t["c_moderate"]),
            c_high=float(t["c_high"]),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "q_min": self.q_min,
            "h_moderate": self.h_moderate,
            "h_high": self.h_high,
            "c_moderate": self.c_moderate,
            "c_high": self.c_high,
        }


@dataclass(frozen=True)
class PolicyV1Input:
    """Minimal, strictly observable input contract for Policy v1.0 (zero removed v0.3 fields)."""

    has_language_channel: bool
    visual_available: bool
    visual_quality: float | None
    signal_quality: float
    predictive_entropy: float
    cross_modal_disagreement: float | None
    dominant_emotion: AffectLabel
    user_initiated: bool
    receptive: bool = True

    def __post_init__(self) -> None:
        for bname in ("has_language_channel", "visual_available", "user_initiated", "receptive"):
            if not isinstance(getattr(self, bname), bool):
                raise TypeError(f"{bname} must be a bool")

        if self.visual_available:
            if self.visual_quality is None:
                raise ValueError("visual_quality must be provided when visual_available is True")
            object.__setattr__(self, "visual_quality", _validate_unit("visual_quality", self.visual_quality))
        else:
            if self.visual_quality is not None:
                raise ValueError("visual_quality must be None when visual_available is False")

        object.__setattr__(self, "signal_quality", _validate_unit("signal_quality", self.signal_quality))
        object.__setattr__(self, "predictive_entropy", _validate_unit("predictive_entropy", self.predictive_entropy))

        if self.cross_modal_disagreement is not None:
            if not self.has_language_channel:
                raise ValueError(
                    "cross_modal_disagreement must be None when language channel is absent (single-modality E2-AT)"
                )
            object.__setattr__(
                self,
                "cross_modal_disagreement",
                _validate_unit("cross_modal_disagreement", self.cross_modal_disagreement),
            )

        if not isinstance(self.dominant_emotion, AffectLabel):
            object.__setattr__(self, "dominant_emotion", AffectLabel(self.dominant_emotion))

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_language_channel": self.has_language_channel,
            "visual_available": self.visual_available,
            "visual_quality": self.visual_quality,
            "signal_quality": self.signal_quality,
            "predictive_entropy": self.predictive_entropy,
            "cross_modal_disagreement": self.cross_modal_disagreement,
            "dominant_emotion": self.dominant_emotion.value,
            "user_initiated": self.user_initiated,
            "receptive": self.receptive,
        }


@dataclass(frozen=True)
class PolicyV1Decision:
    """Single-axis policy output (mode + diagnostic levels; zero support_action or intensity)."""

    mode: InterventionMode
    evidence_level: EvidenceLevel
    ambiguity_level: AmbiguityLevel
    reasons: tuple[str, ...]
    policy_name: str
    policy_version: str = POLICY_V1_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "evidence_level": self.evidence_level.value,
            "ambiguity_level": self.ambiguity_level.value,
            "reasons": list(self.reasons),
            "policy_name": self.policy_name,
            "policy_version": self.policy_version,
        }


def classify_evidence(inp: PolicyV1Input, t: PolicyV1Thresholds) -> tuple[EvidenceLevel, str]:
    if (not inp.has_language_channel) or (inp.signal_quality < t.q_min):
        if not inp.has_language_channel:
            return EvidenceLevel.INSUFFICIENT, "language channel unavailable (audio & text missing)"
        return EvidenceLevel.INSUFFICIENT, f"fused signal quality below floor ({inp.signal_quality:.3f} < {t.q_min:.2f})"

    if (not inp.visual_available) or (inp.visual_quality is not None and inp.visual_quality < t.q_min):
        if not inp.visual_available:
            return EvidenceLevel.DEGRADED, "visual modality unavailable while language channel is active"
        return EvidenceLevel.DEGRADED, f"visual quality degraded ({inp.visual_quality:.3f} < {t.q_min:.2f})"

    return EvidenceLevel.SUFFICIENT, "multimodal evidence is complete and meets quality floor"


def classify_ambiguity(inp: PolicyV1Input, t: PolicyV1Thresholds) -> tuple[AmbiguityLevel, str]:
    h = inp.predictive_entropy
    c = inp.cross_modal_disagreement

    high_h = h >= t.h_high
    high_c = c is not None and c >= t.c_high
    if high_h or high_c:
        parts = []
        if high_h:
            parts.append(f"H={h:.3f}>={t.h_high:.2f}")
        if high_c:
            parts.append(f"C={c:.3f}>={t.c_high:.2f}")
        return AmbiguityLevel.HIGH, "high ambiguity (" + ", ".join(parts) + ")"

    mod_h = h >= t.h_moderate
    mod_c = c is not None and c >= t.c_moderate
    if mod_h or mod_c:
        parts = []
        if mod_h:
            parts.append(f"H={h:.3f}>={t.h_moderate:.2f}")
        if mod_c:
            parts.append(f"C={c:.3f}>={t.c_moderate:.2f}")
        return AmbiguityLevel.MODERATE, "moderate ambiguity (" + ", ".join(parts) + ")"

    c_str = "None" if c is None else f"{c:.3f}"
    return AmbiguityLevel.LOW, f"low ambiguity (H={h:.3f}, C={c_str})"


class PolicyV1:
    """Frozen uncertainty-aware adaptive interaction policy v1.0 (Ours)."""

    name = "uncertainty_aware_v1"

    def __init__(
        self,
        thresholds: PolicyV1Thresholds | None = None,
        version: str = POLICY_V1_VERSION,
    ) -> None:
        self.thresholds = thresholds or PolicyV1Thresholds.load_frozen()
        self.version = version

    def decide(self, inp: PolicyV1Input) -> PolicyV1Decision:
        ev, ev_reason = classify_evidence(inp, self.thresholds)
        amb, amb_reason = classify_ambiguity(inp, self.thresholds)
        reasons = [ev_reason, amb_reason]

        # 1. Outer boundary gate
        if not inp.receptive:
            reasons.append("user is not receptive -> DEFER")
            return PolicyV1Decision(
                mode=InterventionMode.DEFER,
                evidence_level=ev,
                ambiguity_level=amb,
                reasons=tuple(reasons),
                policy_name=self.name,
                policy_version=self.version,
            )

        # 2. Passive observation (user_initiated == False): NEVER DIRECT
        if not inp.user_initiated:
            if ev in {EvidenceLevel.INSUFFICIENT, EvidenceLevel.DEGRADED}:
                reasons.append("passive observation with incomplete/degraded evidence -> WAIT")
                mode = InterventionMode.WAIT
            elif amb in {AmbiguityLevel.MODERATE, AmbiguityLevel.HIGH}:
                reasons.append("passive observation with moderate/high ambiguity -> WAIT")
                mode = InterventionMode.WAIT
            elif inp.dominant_emotion is not AffectLabel.NEUTRAL:
                reasons.append(
                    f"passive observation with sufficient low-ambiguity non-neutral affect ({inp.dominant_emotion.value}) -> TENTATIVE"
                )
                mode = InterventionMode.TENTATIVE
            else:
                reasons.append("passive observation with neutral affect requires no intervention -> WAIT")
                mode = InterventionMode.WAIT

            return PolicyV1Decision(
                mode=mode,
                evidence_level=ev,
                ambiguity_level=amb,
                reasons=tuple(reasons),
                policy_name=self.name,
                policy_version=self.version,
            )

        # 3. Active initiation (user_initiated == True)
        if ev is EvidenceLevel.INSUFFICIENT:
            reasons.append("active initiation with insufficient evidence -> CONFIRM")
            mode = InterventionMode.CONFIRM
        elif amb is AmbiguityLevel.HIGH:
            reasons.append("active initiation with high ambiguity/conflict -> CONFIRM")
            mode = InterventionMode.CONFIRM
        elif ev is EvidenceLevel.DEGRADED:
            reasons.append("active initiation with degraded/missing vision caps commitment at TENTATIVE")
            mode = InterventionMode.TENTATIVE
        elif amb is AmbiguityLevel.MODERATE:
            reasons.append("active initiation with sufficient evidence and moderate ambiguity -> TENTATIVE")
            mode = InterventionMode.TENTATIVE
        else:
            reasons.append("active initiation with sufficient evidence and low ambiguity -> DIRECT")
            mode = InterventionMode.DIRECT

        return PolicyV1Decision(
            mode=mode,
            evidence_level=ev,
            ambiguity_level=amb,
            reasons=tuple(reasons),
            policy_name=self.name,
            policy_version=self.version,
        )


class EmotionOnlyV1Policy:
    """Fair v1.0 baseline: ignores evidence sufficiency, ambiguity, and passive WAIT gating."""

    name = "emotion_only_v1"

    def __init__(
        self,
        thresholds: PolicyV1Thresholds | None = None,
        version: str = POLICY_V1_VERSION,
    ) -> None:
        # Thresholds kept ONLY for diagnostic audit tagging; NEVER used in branching.
        self.thresholds = thresholds or PolicyV1Thresholds.load_frozen()
        self.version = version

    def decide(self, inp: PolicyV1Input) -> PolicyV1Decision:
        ev, _ = classify_evidence(inp, self.thresholds)
        amb, _ = classify_ambiguity(inp, self.thresholds)

        if not inp.receptive:
            return PolicyV1Decision(
                mode=InterventionMode.DEFER,
                evidence_level=ev,
                ambiguity_level=amb,
                reasons=("user is not receptive -> DEFER",),
                policy_name=self.name,
                policy_version=self.version,
            )

        return PolicyV1Decision(
            mode=InterventionMode.DIRECT,
            evidence_level=ev,
            ambiguity_level=amb,
            reasons=("emotion-only baseline ignores uncertainty and passive waiting -> DIRECT",),
            policy_name=self.name,
            policy_version=self.version,
        )


@dataclass
class Study2GuardrailState:
    """Minimal multi-turn outer state reserved exclusively for Study 2 real-time interaction."""

    consecutive_confirm_count: int = 0
    passive_cooldown_turns_remaining: int = 0


class Study2GuardrailWrapper:
    """Study 2 outer anti-harassment guardrails wrapping frozen PolicyV1 (NEVER enabled in Study 1).

    Exactly two approved guardrails:
      1. Consecutive CONFIRM capped at 1: a 2nd consecutive CONFIRM is downgraded to TENTATIVE.
      2. Passive TENTATIVE without user response triggers a silent WAIT cooldown window.
    """

    def __init__(
        self,
        core_policy: PolicyV1 | None = None,
        passive_cooldown_turns: int = 2,
    ) -> None:
        self.core_policy = core_policy or PolicyV1()
        self.passive_cooldown_turns = max(1, int(passive_cooldown_turns))

    def decide_turn(
        self,
        inp: PolicyV1Input,
        state: Study2GuardrailState,
        *,
        previous_passive_tentative_unanswered: bool = False,
    ) -> tuple[PolicyV1Decision, Study2GuardrailState]:
        next_confirm_count = state.consecutive_confirm_count
        next_cooldown = state.passive_cooldown_turns_remaining

        if previous_passive_tentative_unanswered:
            next_cooldown = self.passive_cooldown_turns
        if inp.user_initiated:
            # User actively spoke -> clear passive silence cooldown
            next_cooldown = 0

        dec = self.core_policy.decide(inp)

        # Guardrail 2: Passive silent cooldown after unanswered passive TENTATIVE
        if (not inp.user_initiated) and inp.receptive and next_cooldown > 0:
            dec = replace(
                dec,
                mode=InterventionMode.WAIT,
                reasons=dec.reasons + ("study2 guardrail: silent cooldown after unanswered passive TENTATIVE -> WAIT",),
            )
            next_cooldown = max(0, next_cooldown - 1)
            next_confirm_count = 0
            return dec, Study2GuardrailState(next_confirm_count, next_cooldown)

        # Guardrail 1: Consecutive CONFIRM capped at 1
        if dec.mode is InterventionMode.CONFIRM:
            if next_confirm_count >= 1:
                dec = replace(
                    dec,
                    mode=InterventionMode.TENTATIVE,
                    reasons=dec.reasons + ("study2 guardrail: consecutive CONFIRM capped at 1 -> TENTATIVE",),
                )
                next_confirm_count = 0
            else:
                next_confirm_count += 1
        else:
            next_confirm_count = 0

        return dec, Study2GuardrailState(next_confirm_count, next_cooldown)


# ==================== Clean Adapter Helpers ====================

def input_from_fusion(
    observation: MultimodalObservation,
    fusion: FusionResult,
    *,
    user_initiated: bool,
    receptive: bool = True,
) -> PolicyV1Input:
    """Construct PolicyV1Input cleanly from live MultimodalObservation + FusionResult.

    Strictly sets cross_modal_disagreement=None whenever fewer than 2 active modalities
    have emotion distributions (fixing legacy v0.3 0.0 placeholder semantics without altering v0.3).
    """
    by_mod = {item.modality.lower(): item for item in observation.evidence}
    vis = by_mod.get("visual")
    aud = by_mod.get("audio")
    txt = by_mod.get("text")

    vis_avail = bool(vis is not None and vis.available and vis.quality > 0.0)
    vis_q = float(vis.quality) if vis_avail and vis is not None else None
    aud_avail = bool(aud is not None and aud.available and aud.quality > 0.0)
    txt_avail = bool(txt is not None and txt.available and txt.quality > 0.0)
    has_lang = aud_avail or txt_avail

    active_categorical = [
        item
        for item in observation.evidence
        if item.available and item.quality > 0.0 and item.emotion_distribution is not None
    ]
    c_interp = float(fusion.uncertainty.cross_modal_disagreement) if len(active_categorical) >= 2 else None

    return PolicyV1Input(
        has_language_channel=has_lang,
        visual_available=vis_avail,
        visual_quality=vis_q,
        signal_quality=float(fusion.uncertainty.signal_quality),
        predictive_entropy=float(fusion.uncertainty.predictive_entropy),
        cross_modal_disagreement=c_interp,
        dominant_emotion=fusion.affect.dominant_emotion,
        user_initiated=user_initiated,
        receptive=receptive,
    )


def input_from_stage3_snapshot(row: Mapping[str, Any]) -> PolicyV1Input:
    """Construct PolicyV1Input cleanly from a frozen Stage-3 JSONL record."""
    p = row["perception"]
    fus = row["fusion"]
    u = fus["uncertainty"]
    ctx = row["context"]

    vis = p["visual"]
    aud = p["audio"]
    txt = p["text"]

    vis_avail = bool(vis.get("available", False)) and float(vis.get("quality", 0.0)) > 0.0
    vis_q = float(vis["quality"]) if vis_avail else None
    has_lang = (
        (bool(aud.get("available", False)) and float(aud.get("quality", 0.0)) > 0.0)
        or (bool(txt.get("available", False)) and float(txt.get("quality", 0.0)) > 0.0)
    )

    active_count = sum(
        1
        for m in (vis, aud, txt)
        if bool(m.get("available", False)) and float(m.get("quality", 0.0)) > 0.0 and m.get("distribution")
    )
    c_raw = u.get("cross_modal_disagreement_interpretable")
    c_interp = float(c_raw) if (active_count >= 2 and c_raw is not None) else None

    return PolicyV1Input(
        has_language_channel=has_lang,
        visual_available=vis_avail,
        visual_quality=vis_q,
        signal_quality=float(u["signal_quality"]),
        predictive_entropy=float(u["predictive_entropy"]),
        cross_modal_disagreement=c_interp,
        dominant_emotion=AffectLabel(fus["dominant_emotion"]),
        user_initiated=bool(ctx["user_initiated"]),
        receptive=bool(ctx["receptive"]),
    )
