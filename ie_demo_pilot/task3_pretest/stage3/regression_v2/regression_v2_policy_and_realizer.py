"""Isolated Task 3 Stage-3 Regression v2 Policy Wrapper & Generation Layer.

Strictly isolated under `ie_demo_pilot/task3_pretest/stage3/regression_v2/`.
Does NOT modify production `affective/*`, `config/*`, `task3_realizer.py`, or any frozen Stage-3 outputs.

Approved minimal fixes (exact scope):
  1. TENTATIVE verbalization + TENTATIVE/Question prompt conflict fix:
     - Removes forced mechanical disclaimer boilerplate ("若是我猜得不对，随时告诉我").
     - Preserves low-commitment, non-assertive phrasing + gentle optional space.
     - Explicitly aligns TENTATIVE + SupportAction.QUESTION so it never collides with
       "don't use ?" vs "ask an open question".
  2. DIRECT de-assertion (shared identically by Ours_v2 and EmotionOnly_v2):
     - Removes "笃定" to prevent over-assertive "一定很难受" on partial story openers
       (e.g., C05 E2-V), while keeping direct, warm, non-hedged support.
  3. R2 minimal epistemic gate (policy wrapper ONLY; zero new architecture dimensions):
     - Uses ONLY existing UncertaintyProfile (`data_coverage`, `signal_quality`) and
       PolicyContext (`user_initiated`, `user_need`).
     - Does NOT equate `data_coverage < 1.0` alone with uncertainty.
     - Caps DIRECT -> TENTATIVE ONLY when `(data_coverage < 1.0 or signal_quality < 0.60)`
       AND `(not user_initiated or user_need == UNKNOWN)`.
  4. CONFIRM factual constraint grounding (for GUIDANCE and general factual faithfulness):
     - Explicitly respects hard real-world constraints stated by the user and forbids
       asking back options already explicitly ruled out by the user (e.g., C15 "只能走着去").
  5. DEFER strictly unchanged: keeps `UNIFIED_DEFER_REPLY` with `llm_called=False`.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

from affective.llm_adapter import LLMConfig, _ACTION_GUIDANCE_ZH
from ie_demo_pilot.task3_pretest.stage3.run_task3_stage3 import stage3_chat_completion
from affective.models import (
    AffectEstimate,
    EpistemicStyle,
    InterventionDecision,
    InterventionIntensity,
    InterventionMode,
    PolicyContext,
    SupportAction,
    UncertaintyProfile,
    UserNeed,
)
from affective.policy import PilotThresholds, UncertaintyAwarePolicy, _cap_intensity
from affective.realizer import realize_response

from ie_demo_pilot.task3_pretest.task3_realizer import (
    SHARED_POLICY_SYSTEM_PROMPT,
    TASK3_INTENSITY_CONSTRAINT_ZH,
    UNIFIED_DEFER_REPLY,
    UNIFIED_WAIT_MARKER,
    format_context_summary_zh,
)

R2_MODERATE_QUALITY_CAP = 0.60
R2_REASON = (
    "R2 minimal epistemic gate: incomplete or degraded evidence without explicit active need "
    "caps DIRECT to TENTATIVE"
)


class RegressionV2UncertaintyPolicy:
    """Thin wrapper over frozen UncertaintyAwarePolicy adding ONLY the approved R2 minimal gate."""

    name = "uncertainty_aware_regression_v2"

    def __init__(
        self,
        thresholds: PilotThresholds,
        moderate_quality_cap: float = R2_MODERATE_QUALITY_CAP,
        version: str = "0.3-pilot-regression-v2",
    ) -> None:
        self.base_policy = UncertaintyAwarePolicy(
            thresholds=thresholds,
            version=version,
            calibration_status="PILOT_REGRESSION_V2_ISOLATED",
        )
        self.thresholds = thresholds
        self.moderate_quality_cap = moderate_quality_cap
        self.version = version

    def decide(
        self,
        affect: AffectEstimate,
        uncertainty: UncertaintyProfile,
        context: PolicyContext,
    ) -> InterventionDecision:
        base_dec = self.base_policy.decide(affect, uncertainty, context)
        if base_dec.mode is not InterventionMode.DIRECT:
            return base_dec

        evidence_partial_or_degraded = (
            uncertainty.data_coverage < 1.0
            or uncertainty.signal_quality < self.moderate_quality_cap
        )
        unanchored_interaction = (
            (not context.user_initiated)
            or (context.user_need is UserNeed.UNKNOWN)
        )

        if evidence_partial_or_degraded and unanchored_interaction:
            capped_intensity = _cap_intensity(base_dec.intensity, InterventionIntensity.MEDIUM)
            return replace(
                base_dec,
                mode=InterventionMode.TENTATIVE,
                intensity=capped_intensity,
                epistemic_style=EpistemicStyle.TENTATIVE,
                reasons=tuple(list(base_dec.reasons) + [R2_REASON]),
                policy_name=self.name,
                policy_version=self.version,
            )

        return base_dec


REGRESSION_V2_MODE_CONSTRAINT_ZH: dict[InterventionMode, str] = {
    InterventionMode.DIRECT: (
        "【直接介入 (DIRECT) · 自然清晰语气 (certain)】"
        "当前感知与情境线索较清晰，无需添加试探免责或纠错套话；请直接、自然、温暖地承接并执行推荐的支持动作。"
        "注意：不要使用「你一定很难受」「肯定……」等替用户下绝对断言的措辞；若用户只是刚起头讲述经历，可温和接住并自然留出愿意继续倾听的空间。"
    ),
    InterventionMode.TENTATIVE: (
        "【谨慎试探 (TENTATIVE) · 柔和低承诺语气 (tentative)】"
        "当前感知或情境存在部分不确定性。请用克制、低承诺、留有呼吸感的方式自然承接：\n"
        "  - 严禁使用「你一定……」「你肯定……」「显然……」等绝对断言；\n"
        "  - 严禁套用生硬的机械免责尾句（例如禁止写「若是我猜得不对，随时告诉我」「如果我猜错了」「如果我理解偏了也没关系」等客服式免责套话）；\n"
        "  - 用自然的低承诺措辞（如「听起来像是……」「似乎……」），并顺带留出温和、不施压的开放空间（如「如果你想多说一点，我随时听着；只想静静待会儿也可以」），让用户感到轻松、不被贴标签、也没有纠错负担。"
    ),
    InterventionMode.CONFIRM: (
        "【澄清确认 (CONFIRM) · 无预设标签且尊重事实边界的温和确认 (confirmatory)】"
        "当前情绪线索尚不明确或存在分歧。必须遵守四条铁律：\n"
        "  1. 严禁猜测、预设或念出任何用户未亲口说出的具体情绪标签（例如不要替用户猜是不是愤怒、悲伤、焦虑等）；\n"
        "  2. 严禁在信息不明时急着给出武断的行动建议；\n"
        "  3. 严格尊重用户已经说出的现实限制或既定条件，绝不要反问已经被用户明确排除的选项（例如用户已明确说「只能走着去」，就绝不要反问「除了走路还有别的办法吗」）；\n"
        "  4. 若用户已经说出了具体经历或现实困境，先用简短半句话准确接住既定事实，再围绕当前现实处境下最棘手的一点或此刻最想先缓解什么，只问一个具体、温和、低压力的开放问题；若用户未说话或只说了含糊短语，则温和开放地确认其当下意愿（想安静待会儿还是随便聊聊）。"
    ),
    InterventionMode.WAIT: "【静默观察 (WAIT)】不主动发声。",
    InterventionMode.DEFER: "【暂缓介入 (DEFER)】尊重边界，简短退让不打扰。",
}


def build_policy_prompts_v2(
    *,
    condition: str,
    decision: InterventionDecision,
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile | None,
    ctx: PolicyContext,
    context_cn: str,
    transcript: str,
) -> tuple[str, str]:
    """Build strictly shared, uncontaminated (system, user) prompts for Ours_v2 & EmotionOnly_v2."""
    if condition not in {"Ours", "EmotionOnly"}:
        raise ValueError(f"Unsupported policy condition: {condition}")

    # Evidence block:
    # - During CONFIRM, NEVER expose unverified dominant_emotion.
    # - EmotionOnly NEVER receives uncertainty/entropy/conflict hints.
    if decision.mode is InterventionMode.CONFIRM:
        evidence_block = (
            "【感知线索状态】\n"
            "- 当前多模态情绪线索不足或存在分歧，尚未确认用户具体情绪（已隐藏未证实的猜测标签，请仅基于用户实际说出的内容与现实条件温和确认）。\n"
        )
    else:
        lines = [
            "【情绪参考摘要】",
            f"- 参考主导情绪：{affect.dominant_emotion.value}（效价={affect.valence:+.2f}，唤醒度={affect.arousal:.2f}）",
        ]
        if condition == "Ours" and uncertainty is not None and decision.mode is InterventionMode.TENTATIVE:
            lines.append(
                "- 不确定性提示：当前判断存在部分不确定性，仅作温和低承诺参考，切勿替用户下定论。"
            )
        evidence_block = "\n".join(lines) + "\n"

    # Resolve TENTATIVE + SupportAction.QUESTION collision cleanly:
    # Keep mode guidance and action guidance aligned rather than contradicting each other.
    action_guidance = _ACTION_GUIDANCE_ZH[decision.support_action]
    if decision.mode is InterventionMode.TENTATIVE and decision.support_action is SupportAction.QUESTION:
        action_guidance = (
            "用温和、不施压的开放式承接留出话口：先轻声回应用户话语里的线索，"
            "再以轻松可选的口吻邀请对方按自己的节奏分享或只是安静待会儿，避免连续追问或质问感"
        )
    elif decision.mode is InterventionMode.TENTATIVE:
        action_guidance = (
            f"{action_guidance}；以温和陈述与可选留白为主，不为了显得试探而机械加问号"
        )

    intensity_guidance = TASK3_INTENSITY_CONSTRAINT_ZH[decision.intensity]
    if decision.mode is InterventionMode.TENTATIVE and decision.intensity is InterventionIntensity.LOW:
        intensity_guidance = "【低强度 (LOW)】轻声简短陪伴：控制在 1~2 句简短温和的话（约 20~50 字），不施压、不展开长篇大论。"

    user_prompt = (
        f"【交互情境】\n{format_context_summary_zh(ctx, context_cn)}\n\n"
        f"【用户本轮发言】\n{transcript if transcript else '[用户静默或语音不可用]'}\n\n"
        f"{evidence_block}\n"
        f"【必须严格执行的策略指令】\n"
        f"1. 介入模式与认知语气：{REGRESSION_V2_MODE_CONSTRAINT_ZH[decision.mode]}\n"
        f"2. 推荐支持动作：{decision.support_action.value}（{action_guidance}）\n"
        f"3. 介入强度控制：{intensity_guidance}\n\n"
        "请直接输出给用户看的最终中文回复（纯文本，不要加引号或前缀）："
    )
    return SHARED_POLICY_SYSTEM_PROMPT, user_prompt


def generate_policy_reply_v2(
    *,
    llm_cfg: LLMConfig | None,
    condition: str,
    decision: InterventionDecision,
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile | None,
    ctx: PolicyContext,
    context_cn: str,
    transcript: str,
    temperature: float = 0.45,
    max_tokens: int = 180,
    seed: int | None = 20260303,
) -> dict[str, Any]:
    """Generate final reply for Regression v2 while keeping WAIT and DEFER strictly unchanged."""
    if decision.mode is InterventionMode.WAIT or decision.intensity is InterventionIntensity.NONE:
        if decision.mode is InterventionMode.DEFER:
            return {
                "reply": UNIFIED_DEFER_REPLY,
                "llm_called": False,
                "fallback_used": False,
                "error": None,
                "prompt_sent": None,
                "raw_llm_output": None,
                "latency_ms": 0.0,
                "attempts": 0,
                "retries": 0,
                "seed_sent": None,
                "finish_reason": "deterministic_defer",
                "usage": None,
            }
        return {
            "reply": UNIFIED_WAIT_MARKER,
            "llm_called": False,
            "fallback_used": False,
            "error": None,
            "prompt_sent": None,
            "raw_llm_output": None,
            "latency_ms": 0.0,
            "attempts": 0,
            "retries": 0,
            "seed_sent": None,
            "finish_reason": "deterministic_wait",
            "usage": None,
        }

    if decision.mode is InterventionMode.DEFER:
        return {
            "reply": UNIFIED_DEFER_REPLY,
            "llm_called": False,
            "fallback_used": False,
            "error": None,
            "prompt_sent": None,
            "raw_llm_output": None,
            "latency_ms": 0.0,
            "attempts": 0,
            "retries": 0,
            "seed_sent": None,
            "finish_reason": "deterministic_defer",
            "usage": None,
        }

    assert llm_cfg is not None, "llm_cfg must be provided for active LLM generation"
    sys_prompt, user_prompt = build_policy_prompts_v2(
        condition=condition,
        decision=decision,
        affect=affect,
        uncertainty=uncertainty,
        ctx=ctx,
        context_cn=context_cn,
        transcript=transcript,
    )

    try:
        raw, meta = stage3_chat_completion(
            llm_cfg,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
            seed=seed,
        )
        reply = raw.strip().strip('"').strip("“”")
        if not reply:
            return {
                "reply": realize_response(decision),
                "llm_called": True,
                "fallback_used": True,
                "error": "empty_reply",
                "prompt_sent": {"system": sys_prompt, "user": user_prompt},
                "raw_llm_output": raw,
                **meta,
            }
        return {
            "reply": reply,
            "llm_called": True,
            "fallback_used": False,
            "error": None,
            "prompt_sent": {"system": sys_prompt, "user": user_prompt},
            "raw_llm_output": raw,
            **meta,
        }
    except Exception as exc:
        return {
            "reply": realize_response(decision),
            "llm_called": True,
            "fallback_used": True,
            "error": repr(exc),
            "prompt_sent": {"system": sys_prompt, "user": user_prompt},
            "raw_llm_output": None,
            "latency_ms": 0.0,
            "attempts": 1,
            "retries": 0,
            "seed_sent": seed,
            "finish_reason": "exception_fallback",
            "usage": None,
        }
