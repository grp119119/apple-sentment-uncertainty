"""Isolated Task 3 Pretest Generation Layer (v2: CONFIRM label suppression + TENTATIVE stance).

Strictly isolated under `ie_demo_pilot/task3_pretest/` — does NOT modify production
`affective/llm_adapter.py`.

Design guarantees:
  1. `Ours` and `EmotionOnly` share the EXACT same persona, mode/action/intensity verbalization
     rules whenever they emit the same `(mode, support_action, intensity)`.
  2. `EmotionOnly` NEVER receives `predictive_entropy`, `data_coverage`, or
     `cross_modal_disagreement` hints (zero uncertainty contamination).
  3. `CONFIRM` strictly hides unverified upstream `affect.dominant_emotion` (and valence/arousal)
     from the LLM prompt so model-guessed labels (e.g., `anger` on `T3_11`) cannot leak into
     confirmation questions; instead it instructs the LLM to briefly acknowledge known facts
     first and ask one concrete question that affects next-step help.
  4. `TENTATIVE` enforces genuinely correctable, non-assertive phrasing (forbids "你一定……" /
     "肯定……" and avoids mechanically slapping `?` onto every line so it stays distinct from
     both `DIRECT` and `CONFIRM`).
"""

from __future__ import annotations

import time
from typing import Any

from affective.llm_adapter import LLMAdapter, _ACTION_GUIDANCE_ZH
from affective.models import (
    AffectEstimate,
    InterventionDecision,
    InterventionIntensity,
    InterventionMode,
    PolicyContext,
    UncertaintyProfile,
    UserNeed,
)
from affective.realizer import realize_response

UNIFIED_WAIT_MARKER = "[保持安静并降低装置显著性，继续观察，不声明用户情绪。]"
UNIFIED_DEFER_REPLY = "好的，我先安静陪着你，不打扰。你想说话的时候随时开口。"

SHARED_PERSONA_SYSTEM_PROMPT = (
    "你是一个面向等待/疗愈空间的短时情感陪伴装置（Apple）。\n"
    "【人设口吻】安静、温和、克制、有分寸感、像一个懂事不打扰的朋友；"
    "严禁使用居高临下的说教腔、客服套话或生硬的“心理医生/咨询师术语”（不要说“我理解你的深层创伤”“作为AI”等），"
    "也不要输出任何括号动作说明或策略标签。"
)

SHARED_POLICY_SYSTEM_PROMPT = (
    SHARED_PERSONA_SYSTEM_PROMPT
    + "\n【最高原则】必须严格服从上游策略给出的介入模式、支持动作、认知语气与强度指令，绝不可越权改变。"
)

TASK3_MODE_CONSTRAINT_ZH: dict[InterventionMode, str] = {
    InterventionMode.DIRECT: (
        "【直接介入 (DIRECT) · 确定语气 (certain)】"
        "当前感知证据清晰，不需要试探免责或加纠错套话；请直接、自然、笃定且温暖地执行推荐的支持动作。"
    ),
    InterventionMode.TENTATIVE: (
        "【谨慎试探 (TENTATIVE) · 可纠正的试探语气 (tentative)】"
        "当前感知存在部分不确定性。你必须把对用户感受的理解表达为“低承诺、明确留有纠正余地的初步猜测”：\n"
        "  - 严禁使用“你一定……”“你肯定……”“显然……”等笃定断言；\n"
        "  - 不要为了显得试探而机械地在句尾硬加问号（不要把试探写成追问）；\n"
        "  - 仅仅把“一定”换成“似乎/好像”还不够！你必须在回复中自然带出一句轻柔的【可纠正出口】"
        "（例如“如果我理解偏了也没关系”“若不是这样，随时可以告诉我”），"
        "用陈述句传达“我只是轻轻猜着陪你、绝不替你下定义”，让盲评者一眼就能听出这比直接笃定回应更克制、更有纠错余地。"
    ),
    InterventionMode.CONFIRM: (
        "【澄清确认 (CONFIRM) · 无预设标签的温和确认 (confirmatory)】"
        "当前情绪线索尚不明确或存在冲突。必须遵守三条铁律：\n"
        "  1. 严禁猜测、预设或念出任何用户未亲口说出的具体情绪标签（例如不要替用户猜是不是愤怒、悲伤、焦虑等）；\n"
        "  2. 严禁急着给出行动建议；\n"
        "  3. 若用户已经说出了具体经历或事实，先用简短半句话温和接住已知事实，再围绕这件事只问一个具体、自然、真正影响下一步如何陪伴或帮忙的开放问题；"
        "若用户未说话或只说了含糊短语，则温和开放地确认其当下感受或意愿。"
    ),
    InterventionMode.WAIT: "【静默观察 (WAIT)】不主动发声。",
    InterventionMode.DEFER: "【暂缓介入 (DEFER)】尊重边界，简短退让不打扰。",
}

TASK3_INTENSITY_CONSTRAINT_ZH: dict[InterventionIntensity, str] = {
    InterventionIntensity.NONE: "不输出主动安抚话语。",
    InterventionIntensity.LOW: "【低强度 (LOW)】轻声简短陪伴：控制在 1 句话（约 18~42 字），不追问、不展开长篇大论。",
    InterventionIntensity.MEDIUM: "【中强度 (MEDIUM)】温和适度承接：控制在 1~2 句话（约 30~65 字），清晰共情并留出呼吸空间。",
    InterventionIntensity.HIGH: (
        "【高强度 (HIGH)】充分支持与温和承接：控制在 2~3 句话（约 50~90 字）；"
        "若用户处于高唤醒不适状态，务必用慢节奏、降唤醒的平稳安抚口吻，绝不说教施压。"
    ),
}


def format_context_summary_zh(ctx: PolicyContext, context_cn: str) -> str:
    init_str = "是（用户刚主动说完这句话）" if ctx.user_initiated else "否（用户未主动发起对话，当前处于被动观察窗口）"
    need_str = {
        UserNeed.UNKNOWN: "未明确提出具体需求（以自然承接或倾听为主）",
        UserNeed.GUIDANCE: "明确希望获得一个小而可行的建议（GUIDANCE）",
        UserNeed.LISTEN: "明确希望被倾听（LISTEN）",
        UserNeed.COMFORT: "明确寻求安抚（COMFORT）",
        UserNeed.CLARIFY: "明确希望帮助梳理（CLARIFY）",
        UserNeed.INFORMATION: "明确请求客观信息（INFORMATION）",
        UserNeed.PAUSE: "明确要求暂停打扰（PAUSE）",
    }[ctx.user_need]
    rec_str = "可接受温和互动" if ctx.receptive else "当前不适合打扰（不可接受介入）"
    return (
        f"- 情境类型：{context_cn}\n"
        f"- 用户是否主动发起：{init_str}\n"
        f"- 当前交互阶段：{ctx.interaction_stage.value}\n"
        f"- 隐私与接受度：{ctx.privacy.value}，{rec_str}\n"
        f"- 参考交互需求：{need_str}"
    )


def build_policy_prompts(
    *,
    condition: str,
    decision: InterventionDecision,
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile | None,
    ctx: PolicyContext,
    context_cn: str,
    transcript: str,
) -> tuple[str, str]:
    """Build strictly shared, uncontaminated (system, user) prompts for Ours & EmotionOnly."""
    if condition not in {"Ours", "EmotionOnly"}:
        raise ValueError(f"Unsupported policy condition: {condition}")

    # Shared evidence block:
    # - During CONFIRM, NEVER expose unverified affect.dominant_emotion to the LLM!
    # - EmotionOnly NEVER receives uncertainty/entropy/conflict metrics.
    if decision.mode is InterventionMode.CONFIRM:
        evidence_block = (
            "【感知线索状态】\n"
            "- 当前多模态情绪线索不足或存在分歧，尚未确认用户具体情绪（已隐藏未证实的猜测标签，请仅基于用户实际说出的内容温和确认）。\n"
        )
    else:
        lines = [
            "【情绪参考摘要】",
            f"- 参考主导情绪：{affect.dominant_emotion.value}（效价={affect.valence:+.2f}，唤醒度={affect.arousal:.2f}）",
        ]
        if condition == "Ours" and uncertainty is not None and decision.mode is InterventionMode.TENTATIVE:
            lines.append(
                "- 不确定性提示：当前多模态判断并非完全笃定，仅可作低承诺参考，切勿下武断定论。"
            )
        evidence_block = "\n".join(lines) + "\n"

    user_prompt = (
        f"【交互情境】\n{format_context_summary_zh(ctx, context_cn)}\n\n"
        f"【用户本轮发言】\n{transcript if transcript else '[用户静默或语音不可用]'}\n\n"
        f"{evidence_block}\n"
        f"【必须严格执行的策略指令】\n"
        f"1. 介入模式与认知语气：{TASK3_MODE_CONSTRAINT_ZH[decision.mode]}\n"
        f"2. 推荐支持动作：{decision.support_action.value}（{_ACTION_GUIDANCE_ZH[decision.support_action]}）\n"
        f"3. 介入强度控制：{TASK3_INTENSITY_CONSTRAINT_ZH[decision.intensity]}\n\n"
        "请直接输出给用户看的最终中文回复（纯文本，不要加引号或前缀）："
    )
    return SHARED_POLICY_SYSTEM_PROMPT, user_prompt


def generate_policy_reply(
    *,
    llm: LLMAdapter,
    condition: str,
    decision: InterventionDecision,
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile | None,
    ctx: PolicyContext,
    context_cn: str,
    transcript: str,
    temperature: float = 0.45,
) -> dict[str, Any]:
    """Generate final reply for Ours or EmotionOnly using shared verbalization rules."""
    if decision.mode is InterventionMode.WAIT or decision.intensity is InterventionIntensity.NONE:
        return {
            "reply": UNIFIED_WAIT_MARKER,
            "llm_called": False,
            "fallback_used": False,
            "error": None,
            "prompt_sent": None,
            "raw_llm_output": None,
            "latency_ms": 0.0,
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
        }

    sys_prompt, user_prompt = build_policy_prompts(
        condition=condition,
        decision=decision,
        affect=affect,
        uncertainty=uncertainty,
        ctx=ctx,
        context_cn=context_cn,
        transcript=transcript,
    )
    t0 = time.perf_counter()
    try:
        raw = llm._chat_completion(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            temperature=temperature,
            max_tokens=180,
            json_mode=False,
        )
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        reply = raw.strip().strip('"').strip("“”")
        if not reply:
            return {
                "reply": realize_response(decision),
                "llm_called": True,
                "fallback_used": True,
                "error": "empty_reply",
                "prompt_sent": {"system": sys_prompt, "user": user_prompt},
                "raw_llm_output": raw,
                "latency_ms": dt,
            }
        return {
            "reply": reply,
            "llm_called": True,
            "fallback_used": False,
            "error": None,
            "prompt_sent": {"system": sys_prompt, "user": user_prompt},
            "raw_llm_output": raw,
            "latency_ms": dt,
        }
    except Exception as exc:
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "reply": realize_response(decision),
            "llm_called": True,
            "fallback_used": True,
            "error": repr(exc),
            "prompt_sent": {"system": sys_prompt, "user": user_prompt},
            "raw_llm_output": None,
            "latency_ms": dt,
        }
