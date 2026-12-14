"""Unit tests for isolated Task 3 Stage-3 Regression v2 policy gate and realizer."""

from __future__ import annotations

import unittest

from affective.models import (
    AffectEstimate,
    AffectLabel,
    EpistemicStyle,
    InteractionStage,
    InterventionIntensity,
    InterventionMode,
    PolicyContext,
    Privacy,
    SupportAction,
    UncertaintyProfile,
    UserNeed,
)
from affective.policy import EmotionOnlyPolicy, PilotThresholds

from ie_demo_pilot.task3_pretest.stage3.regression_v2.regression_v2_policy_and_realizer import (
    R2_REASON,
    RegressionV2UncertaintyPolicy,
    build_policy_prompts_v2,
    generate_policy_reply_v2,
)
from ie_demo_pilot.task3_pretest.task3_realizer import UNIFIED_DEFER_REPLY, UNIFIED_WAIT_MARKER


def make_affect(dom: AffectLabel = AffectLabel.NEUTRAL, valence: float = -0.1, arousal: float = 0.35) -> AffectEstimate:
    probs = {e: 0.05 for e in AffectLabel}
    probs[dom] = 0.70
    return AffectEstimate(
        distribution=probs,
        valence=valence,
        arousal=arousal,
    )


def make_unc(
    *,
    H: float = 0.40,
    M: float = 0.55,
    q: float = 0.75,
    cov: float = 1.0,
    C: float | None = 0.15,
) -> UncertaintyProfile:
    return UncertaintyProfile(
        predictive_entropy=H,
        top_two_margin=M,
        ensemble_variance=0.0,
        temporal_instability=0.0,
        signal_quality=q,
        data_coverage=cov,
        missingness=round(1.0 - cov, 4),
        cross_modal_disagreement=C,
    )


class TestRegressionV2(unittest.TestCase):
    def setUp(self) -> None:
        self.thresholds = PilotThresholds(moderate_entropy=0.62)
        self.policy = RegressionV2UncertaintyPolicy(thresholds=self.thresholds)

    def test_r2_does_not_block_active_explicit_need_with_e2v(self) -> None:
        """coverage < 1.0 ALONE must NOT block DIRECT when user_initiated=True & explicit user_need=LISTEN."""
        ctx = PolicyContext(
            user_initiated=True,
            user_need=UserNeed.LISTEN,
            receptive=True,
            privacy=Privacy.PRIVATE,
            interaction_stage=InteractionStage.EXPLORING,
        )
        dec = self.policy.decide(make_affect(), make_unc(H=0.46, q=0.71, cov=0.667), ctx)
        self.assertEqual(dec.mode, InterventionMode.DIRECT)
        self.assertNotIn(R2_REASON, dec.reasons)

    def test_r2_does_not_block_c06_e3_active_explicit_need(self) -> None:
        """C06 E3 (q=0.576, cov=1.0, active LISTEN) must remain DIRECT."""
        ctx = PolicyContext(
            user_initiated=True,
            user_need=UserNeed.LISTEN,
            receptive=True,
            privacy=Privacy.PRIVATE,
            interaction_stage=InteractionStage.EXPLORING,
        )
        dec = self.policy.decide(make_affect(), make_unc(H=0.488, q=0.576, cov=1.0), ctx)
        self.assertEqual(dec.mode, InterventionMode.DIRECT)

    def test_r2_caps_e2v_unknown_need_to_tentative(self) -> None:
        """C25 E2-V (cov=0.667, user_need=UNKNOWN) must be capped from DIRECT -> TENTATIVE."""
        ctx = PolicyContext(
            user_initiated=True,
            user_need=UserNeed.UNKNOWN,
            receptive=True,
            privacy=Privacy.PRIVATE,
            interaction_stage=InteractionStage.EXPLORING,
        )
        dec = self.policy.decide(make_affect(AffectLabel.SADNESS), make_unc(H=0.341, q=0.775, cov=0.667), ctx)
        self.assertEqual(dec.mode, InterventionMode.TENTATIVE)
        self.assertEqual(dec.epistemic_style, EpistemicStyle.TENTATIVE)
        self.assertIn(R2_REASON, dec.reasons)

    def test_r2_caps_passive_incomplete_or_degraded_to_tentative(self) -> None:
        """W3 C25 E2-V / E3 (user_initiated=False) must be capped from DIRECT -> TENTATIVE."""
        ctx = PolicyContext(
            user_initiated=False,
            user_need=UserNeed.LISTEN,  # even with LISTEN, passive + incomplete must not DIRECT
            receptive=True,
            privacy=Privacy.PRIVATE,
            interaction_stage=InteractionStage.EXPLORING,
        )
        dec_e2v = self.policy.decide(make_affect(), make_unc(H=0.34, q=0.77, cov=0.667), ctx)
        dec_e3 = self.policy.decide(make_affect(), make_unc(H=0.50, q=0.59, cov=1.0), ctx)
        self.assertEqual(dec_e2v.mode, InterventionMode.TENTATIVE)
        self.assertEqual(dec_e3.mode, InterventionMode.TENTATIVE)

    def test_r2_leaves_full_clean_direct_untouched(self) -> None:
        """Full clean evidence (cov=1.0, q>=0.60, low H/C) remains DIRECT even if user_need=UNKNOWN."""
        ctx = PolicyContext(
            user_initiated=True,
            user_need=UserNeed.UNKNOWN,
            receptive=True,
            privacy=Privacy.PRIVATE,
            interaction_stage=InteractionStage.EXPLORING,
        )
        dec = self.policy.decide(make_affect(), make_unc(H=0.35, q=0.80, cov=1.0), ctx)
        self.assertEqual(dec.mode, InterventionMode.DIRECT)

    def test_prompts_shared_byte_identical_and_no_mechanical_tentative_or_confirm_leak(self) -> None:
        ctx = PolicyContext(
            user_initiated=True,
            user_need=UserNeed.LISTEN,
            receptive=True,
            privacy=Privacy.PRIVATE,
            interaction_stage=InteractionStage.EXPLORING,
        )
        aff = make_affect(AffectLabel.ANGER)
        unc = make_unc(H=0.40, q=0.75, cov=0.667)

        dec_ours = self.policy.decide(aff, unc, ctx)
        dec_eo = EmotionOnlyPolicy().decide(aff, unc, ctx)
        self.assertEqual(dec_ours.mode, InterventionMode.DIRECT)
        self.assertEqual(dec_eo.mode, InterventionMode.DIRECT)

        p_ours = build_policy_prompts_v2(
            condition="Ours", decision=dec_ours, affect=aff, uncertainty=unc,
            ctx=ctx, context_cn="测试", transcript="我说前段时间发生一个事儿，我差点没吓死。",
        )
        p_eo = build_policy_prompts_v2(
            condition="EmotionOnly", decision=dec_eo, affect=aff, uncertainty=None,
            ctx=ctx, context_cn="测试", transcript="我说前段时间发生一个事儿，我差点没吓死。",
        )
        self.assertEqual(p_ours, p_eo)
        self.assertNotIn("笃定", p_ours[1])

        # TENTATIVE + QUESTION alignment & no forced disclaimer boilerplate
        ctx_unk = PolicyContext(
            user_initiated=True,
            user_need=UserNeed.UNKNOWN,
            receptive=True,
            privacy=Privacy.PRIVATE,
            interaction_stage=InteractionStage.EXPLORING,
        )
        dec_tent_q = self.policy.decide(make_affect(AffectLabel.SURPRISE), make_unc(H=0.52, q=0.75, cov=0.667), ctx_unk)
        self.assertEqual(dec_tent_q.mode, InterventionMode.TENTATIVE)
        self.assertEqual(dec_tent_q.support_action, SupportAction.QUESTION)
        _, u_tent = build_policy_prompts_v2(
            condition="Ours", decision=dec_tent_q, affect=make_affect(AffectLabel.SURPRISE),
            uncertainty=make_unc(H=0.52, q=0.75, cov=0.667), ctx=ctx_unk,
            context_cn="测试", transcript="我的妈哟。",
        )
        self.assertIn("禁止写「若是我猜得不对", u_tent)
        self.assertNotIn("不要为了显得试探而机械地在句尾硬加问号", u_tent)

        # CONFIRM hides emotion label and enforces user factual constraints
        dec_conf = self.policy.decide(aff, make_unc(H=0.90, q=0.65, cov=1.0, C=0.45), ctx)
        self.assertEqual(dec_conf.mode, InterventionMode.CONFIRM)
        _, u_conf = build_policy_prompts_v2(
            condition="Ours", decision=dec_conf, affect=aff, uncertainty=make_unc(H=0.90),
            ctx=ctx, context_cn="测试", transcript="只能走着去呀。",
        )
        self.assertNotIn("anger", u_conf)
        self.assertIn("绝不要反问已经被用户明确排除的选项", u_conf)

    def test_defer_and_wait_remain_unchanged_deterministic(self) -> None:
        ctx_defer = PolicyContext(user_initiated=True, user_need=UserNeed.LISTEN, receptive=False)
        dec_defer = self.policy.decide(make_affect(), make_unc(), ctx_defer)
        res_defer = generate_policy_reply_v2(
            llm_cfg=None,
            condition="Ours", decision=dec_defer, affect=make_affect(),
            uncertainty=make_unc(), ctx=ctx_defer, context_cn="测试", transcript="test",
        )
        self.assertEqual(res_defer["reply"], UNIFIED_DEFER_REPLY)
        self.assertFalse(res_defer["llm_called"])

        ctx_wait = PolicyContext(user_initiated=False, user_need=UserNeed.LISTEN, receptive=True)
        dec_wait = self.policy.decide(make_affect(), make_unc(H=0.90), ctx_wait)
        res_wait = generate_policy_reply_v2(
            llm_cfg=None,
            condition="Ours", decision=dec_wait, affect=make_affect(),
            uncertainty=make_unc(H=0.90), ctx=ctx_wait, context_cn="测试", transcript="test",
        )
        self.assertEqual(res_wait["reply"], UNIFIED_WAIT_MARKER)
        self.assertFalse(res_wait["llm_called"])


if __name__ == "__main__":
    unittest.main()
