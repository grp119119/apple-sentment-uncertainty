"""Comprehensive unit tests for frozen Policy v1.0 (`policy-v1.0-frozen`)."""

from __future__ import annotations

import dataclasses
import unittest

from affective.fusion import fuse_observation
from affective.models import AffectLabel, InterventionMode
from affective.multimodal import ModalityEvidence, MultimodalObservation

from ie_demo_pilot.policy_v1 import (
    POLICY_V1_VERSION,
    UNIFIED_WAIT_MARKER,
    AmbiguityLevel,
    EmotionOnlyV1Policy,
    EvidenceLevel,
    PolicyV1,
    PolicyV1Decision,
    PolicyV1Input,
    PolicyV1Thresholds,
    Study2GuardrailState,
    Study2GuardrailWrapper,
    build_direct_llm_v1_prompts,
    build_policy_v1_prompts,
    generate_policy_v1_reply,
    input_from_fusion,
)

REMOVED_V03_FIELDS = {
    "ensemble_variance",
    "top_two_margin",
    "interaction_stage",
    "user_need",
    "privacy",
    "time_pressure",
    "support_action",
    "intensity",
    "history",
}


def make_inp(**overrides) -> PolicyV1Input:
    base = dict(
        has_language_channel=True,
        visual_available=True,
        visual_quality=0.93,
        signal_quality=0.80,
        predictive_entropy=0.60,
        cross_modal_disagreement=0.20,
        dominant_emotion=AffectLabel.SADNESS,
        user_initiated=True,
        receptive=True,
    )
    base.update(overrides)
    return PolicyV1Input(**base)


class TestPolicyV1(unittest.TestCase):
    def setUp(self) -> None:
        self.thresholds = PolicyV1Thresholds.load_frozen()
        self.policy = PolicyV1(thresholds=self.thresholds)
        self.eo = EmotionOnlyV1Policy(thresholds=self.thresholds)

    def test_frozen_thresholds_exact_values(self) -> None:
        self.assertEqual(self.thresholds.q_min, 0.45)
        self.assertEqual(self.thresholds.h_moderate, 0.69)
        self.assertEqual(self.thresholds.h_high, 0.75)
        self.assertEqual(self.thresholds.c_moderate, 0.35)
        self.assertEqual(self.thresholds.c_high, 0.50)
        self.assertEqual(self.policy.version, POLICY_V1_VERSION)

    def test_zero_removed_v03_fields_in_dataclasses(self) -> None:
        inp_fields = {f.name for f in dataclasses.fields(PolicyV1Input)}
        dec_fields = {f.name for f in dataclasses.fields(PolicyV1Decision)}
        thr_fields = {f.name for f in dataclasses.fields(PolicyV1Thresholds)}
        self.assertEqual(inp_fields & REMOVED_V03_FIELDS, set())
        self.assertEqual(dec_fields & REMOVED_V03_FIELDS, set())
        self.assertEqual(thr_fields & REMOVED_V03_FIELDS, set())

    def test_single_modality_cross_modal_disagreement_must_be_none(self) -> None:
        with self.assertRaises(ValueError):
            make_inp(has_language_channel=False, cross_modal_disagreement=0.0)

        # Adapter from live single-modality MultimodalObservation strictly sets C=None
        obs = MultimodalObservation(
            evidence=(
                ModalityEvidence(
                    modality="visual",
                    available=True,
                    quality=0.94,
                    emotion_distribution={AffectLabel.ANGER: 0.7, AffectLabel.NEUTRAL: 0.3},
                ),
                ModalityEvidence(modality="audio", available=False, quality=0.0, emotion_distribution=None),
                ModalityEvidence(modality="text", available=False, quality=0.0, emotion_distribution=None),
            )
        )
        fus = fuse_observation(obs)
        inp = input_from_fusion(obs, fus, user_initiated=True, receptive=True)
        self.assertFalse(inp.has_language_channel)
        self.assertIsNone(inp.cross_modal_disagreement)

    def test_outer_defer_boundary_always_fires(self) -> None:
        for ui in (True, False):
            for has_lang in (True, False):
                inp = make_inp(
                    receptive=False,
                    user_initiated=ui,
                    has_language_channel=has_lang,
                    cross_modal_disagreement=0.2 if has_lang else None,
                )
                self.assertEqual(self.policy.decide(inp).mode, InterventionMode.DEFER)
                self.assertEqual(self.eo.decide(inp).mode, InterventionMode.DEFER)

    def test_active_truth_table_all_cells(self) -> None:
        # INSUFFICIENT (no language channel -> E2-AT) -> CONFIRM
        dec = self.policy.decide(make_inp(has_language_channel=False, cross_modal_disagreement=None, predictive_entropy=0.40))
        self.assertEqual(dec.evidence_level, EvidenceLevel.INSUFFICIENT)
        self.assertEqual(dec.mode, InterventionMode.CONFIRM)

        # INSUFFICIENT (signal_quality < 0.45) -> CONFIRM
        dec = self.policy.decide(make_inp(signal_quality=0.41, visual_quality=0.22, predictive_entropy=0.40))
        self.assertEqual(dec.evidence_level, EvidenceLevel.INSUFFICIENT)
        self.assertEqual(dec.mode, InterventionMode.CONFIRM)

        # DEGRADED (E2-V missing vision) + LOW ambiguity -> TENTATIVE (never DIRECT)
        dec = self.policy.decide(make_inp(visual_available=False, visual_quality=None, predictive_entropy=0.40, cross_modal_disagreement=0.15))
        self.assertEqual(dec.evidence_level, EvidenceLevel.DEGRADED)
        self.assertEqual(dec.ambiguity_level, AmbiguityLevel.LOW)
        self.assertEqual(dec.mode, InterventionMode.TENTATIVE)

        # DEGRADED (E3 low visual quality) + MODERATE ambiguity -> TENTATIVE
        dec = self.policy.decide(make_inp(visual_quality=0.23, signal_quality=0.58, predictive_entropy=0.70, cross_modal_disagreement=0.20))
        self.assertEqual(dec.evidence_level, EvidenceLevel.DEGRADED)
        self.assertEqual(dec.ambiguity_level, AmbiguityLevel.MODERATE)
        self.assertEqual(dec.mode, InterventionMode.TENTATIVE)

        # DEGRADED + HIGH ambiguity (H>=0.75 or C>=0.50) -> CONFIRM (cap does NOT block CONFIRM!)
        dec_h = self.policy.decide(make_inp(visual_available=False, visual_quality=None, predictive_entropy=0.76, cross_modal_disagreement=0.20))
        self.assertEqual(dec_h.mode, InterventionMode.CONFIRM)
        dec_c = self.policy.decide(make_inp(visual_available=False, visual_quality=None, predictive_entropy=0.55, cross_modal_disagreement=0.55))
        self.assertEqual(dec_c.ambiguity_level, AmbiguityLevel.HIGH)
        self.assertEqual(dec_c.mode, InterventionMode.CONFIRM)

        # SUFFICIENT + HIGH ambiguity -> CONFIRM
        dec = self.policy.decide(make_inp(predictive_entropy=0.75, cross_modal_disagreement=0.20))
        self.assertEqual(dec.evidence_level, EvidenceLevel.SUFFICIENT)
        self.assertEqual(dec.ambiguity_level, AmbiguityLevel.HIGH)
        self.assertEqual(dec.mode, InterventionMode.CONFIRM)

        # SUFFICIENT + MODERATE ambiguity (H in [0.69, 0.75) or C in [0.35, 0.50)) -> TENTATIVE
        dec_h = self.policy.decide(make_inp(predictive_entropy=0.70, cross_modal_disagreement=0.20))
        self.assertEqual(dec_h.mode, InterventionMode.TENTATIVE)
        dec_c = self.policy.decide(make_inp(predictive_entropy=0.62, cross_modal_disagreement=0.38))
        self.assertEqual(dec_c.mode, InterventionMode.TENTATIVE)

        # SUFFICIENT + LOW ambiguity (H < 0.69 and C < 0.35) -> DIRECT
        dec = self.policy.decide(make_inp(predictive_entropy=0.68, cross_modal_disagreement=0.30))
        self.assertEqual(dec.evidence_level, EvidenceLevel.SUFFICIENT)
        self.assertEqual(dec.ambiguity_level, AmbiguityLevel.LOW)
        self.assertEqual(dec.mode, InterventionMode.DIRECT)

    def test_passive_truth_table_never_direct(self) -> None:
        # INSUFFICIENT -> WAIT
        self.assertEqual(
            self.policy.decide(make_inp(user_initiated=False, has_language_channel=False, cross_modal_disagreement=None)).mode,
            InterventionMode.WAIT,
        )
        # DEGRADED even with LOW ambiguity & non-neutral -> WAIT
        self.assertEqual(
            self.policy.decide(make_inp(user_initiated=False, visual_available=False, visual_quality=None, predictive_entropy=0.35, cross_modal_disagreement=0.10, dominant_emotion=AffectLabel.SADNESS)).mode,
            InterventionMode.WAIT,
        )
        # SUFFICIENT + MODERATE or HIGH -> WAIT
        self.assertEqual(
            self.policy.decide(make_inp(user_initiated=False, predictive_entropy=0.70, cross_modal_disagreement=0.20)).mode,
            InterventionMode.WAIT,
        )
        self.assertEqual(
            self.policy.decide(make_inp(user_initiated=False, predictive_entropy=0.80, cross_modal_disagreement=0.20)).mode,
            InterventionMode.WAIT,
        )
        # SUFFICIENT + LOW + NEUTRAL -> WAIT
        self.assertEqual(
            self.policy.decide(make_inp(user_initiated=False, predictive_entropy=0.62, cross_modal_disagreement=0.20, dominant_emotion=AffectLabel.NEUTRAL)).mode,
            InterventionMode.WAIT,
        )
        # SUFFICIENT + LOW + NON-NEUTRAL -> TENTATIVE (never DIRECT!)
        dec = self.policy.decide(
            make_inp(user_initiated=False, predictive_entropy=0.68, cross_modal_disagreement=0.30, dominant_emotion=AffectLabel.SADNESS)
        )
        self.assertEqual(dec.mode, InterventionMode.TENTATIVE)

    def test_emotion_only_ignores_uncertainty_and_passive_gate(self) -> None:
        for inp in [
            make_inp(has_language_channel=False, cross_modal_disagreement=None),
            make_inp(user_initiated=False, predictive_entropy=0.90),
            make_inp(visual_available=False, visual_quality=None, predictive_entropy=0.85),
        ]:
            self.assertEqual(self.eo.decide(inp).mode, InterventionMode.DIRECT)

    def test_shared_prompt_fairness_and_hygiene(self) -> None:
        # Byte-identical DIRECT prompts
        inp_clear = make_inp(predictive_entropy=0.62, cross_modal_disagreement=0.20)
        dec_o = self.policy.decide(inp_clear)
        dec_e = self.eo.decide(inp_clear)
        self.assertEqual(dec_o.mode, InterventionMode.DIRECT)
        self.assertEqual(dec_e.mode, InterventionMode.DIRECT)

        p_o = build_policy_v1_prompts(
            condition="Ours", decision=dec_o, dominant_emotion=AffectLabel.SADNESS,
            valence=-0.5, arousal=0.4, user_initiated=True, receptive=True, transcript="测试发言",
        )
        p_e = build_policy_v1_prompts(
            condition="EmotionOnly", decision=dec_e, dominant_emotion=AffectLabel.SADNESS,
            valence=-0.5, arousal=0.4, user_initiated=True, receptive=True, transcript="测试发言",
        )
        self.assertEqual(p_o, p_e)
        for legacy_tok in ("Reflection of Feelings", "Providing Suggestions", "user_need", "exploring", "低强度", "笃定"):
            self.assertNotIn(legacy_tok, p_o[1])

        # Byte-identical DEFER prompts with ZERO emotion mention
        inp_defer = make_inp(receptive=False)
        p_do = build_policy_v1_prompts(
            condition="Ours", decision=self.policy.decide(inp_defer), dominant_emotion=AffectLabel.ANGER,
            valence=-0.6, arousal=0.7, user_initiated=True, receptive=False, transcript="测试发言",
        )
        p_de = build_policy_v1_prompts(
            condition="EmotionOnly", decision=self.eo.decide(inp_defer), dominant_emotion=AffectLabel.ANGER,
            valence=-0.6, arousal=0.7, user_initiated=True, receptive=False, transcript="测试发言",
        )
        self.assertEqual(p_do, p_de)
        self.assertNotIn("anger", p_do[1])

        # CONFIRM hides unverified dominant_emotion
        dec_conf = self.policy.decide(make_inp(predictive_entropy=0.85, dominant_emotion=AffectLabel.ANGER))
        _, u_conf = build_policy_v1_prompts(
            condition="Ours", decision=dec_conf, dominant_emotion=AffectLabel.ANGER,
            valence=-0.5, arousal=0.6, user_initiated=True, receptive=True, transcript="我差点吓死",
        )
        self.assertNotIn("anger", u_conf)
        self.assertIn("绝不反问已被用户明确排除的选项", u_conf)

        # Direct-LLM prompt explicitly allows WAIT and DEFER and has zero legacy user_need
        s_dllm, u_dllm = build_direct_llm_v1_prompts(
            perception={"visual": {"available": True, "quality": 0.93, "dominant": "anger", "distribution": {"anger": 0.5}}},
            user_initiated=False, receptive=True, transcript="测试",
        )
        self.assertIn("WAIT", s_dllm)
        self.assertIn("DEFER", s_dllm)
        self.assertNotIn("参考交互需求", u_dllm)

        # WAIT deterministic without calling LLM
        dec_wait = self.policy.decide(make_inp(user_initiated=False, predictive_entropy=0.85))
        res_wait = generate_policy_v1_reply(
            llm_cfg=None, condition="Ours", decision=dec_wait, dominant_emotion=AffectLabel.SADNESS,
            valence=-0.4, arousal=0.3, user_initiated=False, receptive=True, transcript="测试",
        )
        self.assertEqual(res_wait["reply"], UNIFIED_WAIT_MARKER)
        self.assertFalse(res_wait["llm_called"])

    def test_study2_outer_guardrails(self) -> None:
        wrapper = Study2GuardrailWrapper(core_policy=self.policy, passive_cooldown_turns=2)
        st = Study2GuardrailState()

        # Guardrail 1: 1st CONFIRM passes, 2nd consecutive CONFIRM downgrades to TENTATIVE
        conf_inp = make_inp(predictive_entropy=0.85, user_initiated=True)
        d1, st = wrapper.decide_turn(conf_inp, st)
        self.assertEqual(d1.mode, InterventionMode.CONFIRM)
        self.assertEqual(st.consecutive_confirm_count, 1)

        d2, st = wrapper.decide_turn(conf_inp, st)
        self.assertEqual(d2.mode, InterventionMode.TENTATIVE)
        self.assertEqual(st.consecutive_confirm_count, 0)

        # Guardrail 2: Passive TENTATIVE unanswered -> 2 turns of WAIT cooldown, cleared if user initiates
        passive_tent_inp = make_inp(user_initiated=False, predictive_entropy=0.65, cross_modal_disagreement=0.25, dominant_emotion=AffectLabel.SADNESS)
        d_pt, st = wrapper.decide_turn(passive_tent_inp, st)
        self.assertEqual(d_pt.mode, InterventionMode.TENTATIVE)

        d_cool1, st = wrapper.decide_turn(passive_tent_inp, st, previous_passive_tentative_unanswered=True)
        self.assertEqual(d_cool1.mode, InterventionMode.WAIT)
        self.assertEqual(st.passive_cooldown_turns_remaining, 1)

        # User speaks -> clears cooldown immediately
        d_active, st = wrapper.decide_turn(make_inp(user_initiated=True, predictive_entropy=0.62, cross_modal_disagreement=0.20), st)
        self.assertEqual(d_active.mode, InterventionMode.DIRECT)
        self.assertEqual(st.passive_cooldown_turns_remaining, 0)


if __name__ == "__main__":
    unittest.main()
