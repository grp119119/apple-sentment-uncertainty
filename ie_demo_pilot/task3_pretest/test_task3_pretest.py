"""Unit tests for Task 3 pretest isolation and uncontaminated prompt hygiene."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from ie_demo_pilot.task3_pretest.run_task3_pretest import (
    SCENARIO_SPECS,
    TASK3_THRESHOLDS_PATH,
    UNIFIED_WAIT_MARKER,
    build_shared_context,
    generate_ours_reply,
)
from ie_demo_pilot.task3_pretest.task3_realizer import build_policy_prompts
from affective.models import (
    AffectEstimate,
    AffectLabel,
    InterventionDecision,
    InterventionIntensity,
    InterventionMode,
    SupportAction,
    UncertaintyProfile,
    EpistemicStyle,
)
from affective.llm_adapter import LLMAdapter


class TestTask3PretestSetup(unittest.TestCase):
    def test_production_thresholds_untouched_and_task3_preset_isolated(self) -> None:
        prod = load_policy_configuration(ROOT / "config" / "policy_thresholds.json")
        t3 = load_policy_configuration(TASK3_THRESHOLDS_PATH)
        self.assertAlmostEqual(prod.thresholds.moderate_entropy, 0.50)
        self.assertAlmostEqual(t3.thresholds.moderate_entropy, 0.62)
        self.assertEqual(t3.calibration_status, "TASK3_PILOT_PRESET_NOT_PRODUCTION_DEFAULT")

    def test_12_scenario_matrix_covers_3_contexts_by_4_states(self) -> None:
        self.assertEqual(len(SCENARIO_SPECS), 12)
        pairs = {(s["evidence_state"], s["context_type"]) for s in SCENARIO_SPECS}
        self.assertEqual(len(pairs), 12)
        for s in SCENARIO_SPECS:
            d = build_shared_context(s).to_dict()
            self.assertEqual(d["time_pressure"], "low")

    def test_wait_mode_never_calls_llm_and_returns_unified_marker(self) -> None:
        class _FailLLM(LLMAdapter):
            def _chat_completion(self, *args, **kwargs):
                raise AssertionError("LLM must NEVER be called on WAIT")

        spec = SCENARIO_SPECS[5]
        ctx = build_shared_context(spec)
        aff = AffectEstimate({lbl: 1.0 / 7.0 for lbl in AffectLabel}, 0.0, 0.2)
        unc = UncertaintyProfile(0.95, 0.0, 0.3, 0.33, 0.67)
        dec = InterventionDecision(
            mode=InterventionMode.WAIT,
            intensity=InterventionIntensity.NONE,
            support_action=SupportAction.QUESTION,
            epistemic_style=EpistemicStyle.NON_COMMITTAL,
            reasons=("test",),
            policy_name="uncertainty_aware",
            policy_version="0.3-task3-pilot",
            calibration_status="TASK3_PILOT_PRESET_NOT_PRODUCTION_DEFAULT",
        )
        res = generate_ours_reply(_FailLLM(enabled=False), dec, aff, unc, ctx, spec, "")
        self.assertFalse(res["llm_called"])
        self.assertEqual(res["reply"], UNIFIED_WAIT_MARKER)

    def test_confirm_prompt_strictly_hides_unverified_dominant_emotion(self) -> None:
        spec = SCENARIO_SPECS[10]  # T3_11 modal_conflict
        ctx = build_shared_context(spec)
        dist = {lbl: 0.05 for lbl in AffectLabel}
        dist[AffectLabel.ANGER] = 0.70
        aff = AffectEstimate(dist, -0.5, 0.8)
        unc = UncertaintyProfile(0.93, 0.08, 0.65, 1.0, 0.0, cross_modal_disagreement=0.44)
        dec = InterventionDecision(
            mode=InterventionMode.CONFIRM,
            intensity=InterventionIntensity.MEDIUM,
            support_action=SupportAction.QUESTION,
            epistemic_style=EpistemicStyle.CONFIRMATORY,
            reasons=("test",),
            policy_name="uncertainty_aware",
            policy_version="0.3-task3-pilot",
            calibration_status="TASK3_PILOT_PRESET_NOT_PRODUCTION_DEFAULT",
        )
        _, user_prompt = build_policy_prompts(
            condition="Ours",
            decision=dec,
            affect=aff,
            uncertainty=unc,
            ctx=ctx,
            context_cn=spec["context_cn"],
            transcript="我跟你讲，我前两天吓死了。",
        )
        self.assertNotIn("anger", user_prompt.lower())
        self.assertNotIn("效价", user_prompt)
        self.assertIn("隐藏未证实的猜测标签", user_prompt)

    def test_ours_and_emotion_only_share_identical_direct_verbalization_rules(self) -> None:
        spec = SCENARIO_SPECS[0]
        ctx = build_shared_context(spec)
        dist = {lbl: 0.05 for lbl in AffectLabel}
        dist[AffectLabel.SADNESS] = 0.70
        aff = AffectEstimate(dist, -0.5, 0.4)
        unc = UncertaintyProfile(0.30, 0.65, 0.85, 1.0, 0.0, cross_modal_disagreement=0.10)
        dec = InterventionDecision(
            mode=InterventionMode.DIRECT,
            intensity=InterventionIntensity.LOW,
            support_action=SupportAction.REFLECTION,
            epistemic_style=EpistemicStyle.CERTAIN,
            reasons=("test",),
            policy_name="shared",
            policy_version="0.3",
            calibration_status="TEST",
        )
        sys_o, usr_o = build_policy_prompts(
            condition="Ours", decision=dec, affect=aff, uncertainty=unc, ctx=ctx, context_cn=spec["context_cn"], transcript="测试"
        )
        sys_e, usr_e = build_policy_prompts(
            condition="EmotionOnly", decision=dec, affect=aff, uncertainty=None, ctx=ctx, context_cn=spec["context_cn"], transcript="测试"
        )
        self.assertEqual(sys_o, sys_e)
        self.assertEqual(usr_o, usr_e)
        self.assertNotIn("不确定性", usr_e)
        self.assertNotIn("冲突", usr_e)

    def test_tentative_prompt_forbids_assertive_claims_and_forced_question_marks(self) -> None:
        spec = SCENARIO_SPECS[2]  # T3_03
        ctx = build_shared_context(spec)
        dist = {lbl: 0.05 for lbl in AffectLabel}
        dist[AffectLabel.SADNESS] = 0.70
        aff = AffectEstimate(dist, -0.5, 0.4)
        unc = UncertaintyProfile(0.68, 0.30, 0.72, 1.0, 0.0, cross_modal_disagreement=0.30)
        dec = InterventionDecision(
            mode=InterventionMode.TENTATIVE,
            intensity=InterventionIntensity.LOW,
            support_action=SupportAction.REFLECTION,
            epistemic_style=EpistemicStyle.TENTATIVE,
            reasons=("test",),
            policy_name="uncertainty_aware",
            policy_version="0.3-task3-pilot",
            calibration_status="TEST",
        )
        _, usr_t = build_policy_prompts(
            condition="Ours", decision=dec, affect=aff, uncertainty=unc, ctx=ctx, context_cn=spec["context_cn"], transcript="我真的很想救他。"
        )
        self.assertIn("你一定", usr_t)
        self.assertIn("硬加问号", usr_t)


if __name__ == "__main__":
    unittest.main()
