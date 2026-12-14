"""Unified, fair, zero-bloat generation layer for Policy v1.0 (Ours / EmotionOnly / Direct-LLM).

Fairness & Cleanliness Guarantees:
  1. Unified model & decoding params: qwen3.7-plus, T=0.45, max_tokens=180 (DEFER: max_tokens=60),
     seed=20260303, enable_thinking=False.
  2. ZERO legacy v0.3 dimensions in prompts (NO support_action, NO intensity tiers, NO user_need,
     NO interaction_stage, NO privacy/time_pressure toggles).
  3. Ours and EmotionOnly share the EXACT same `build_policy_v1_prompts()` function:
     - When both select DIRECT (or both select DEFER), the system + user prompts are 100% BYTE-IDENTICAL.
     - EmotionOnly NEVER receives evidence_level, ambiguity_level, H, C, or uncertainty wording.
  4. Inherits all Regression v2 cleanliness rules:
     - CONFIRM hides unverified dominant_emotion and strictly respects user-stated real-world constraints.
     - TENTATIVE forbids mechanical disclaimer boilerplate ("若是我猜得不对/随时告诉我") and avoids
       copy-paste example sentences while keeping warm low-commitment phrasing.
     - DIRECT forbids over-assertive phrases ("你一定很难受/一定不好受/你肯定/显然").
     - DEFER uses shared minimal controlled LLM generation (1 ultra-short natural deferral, no emotion).
     - WAIT returns deterministic silent marker without calling LLM.
  5. Direct-LLM receives equivalent interpretable modality observations + user_initiated/receptive context,
     and is explicitly allowed to choose DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from affective.llm_adapter import LLMConfig
from affective.models import AffectLabel, InterventionMode

from ie_demo_pilot.policy_v1.policy_v1 import PolicyV1Decision, PolicyV1Input
from ie_demo_pilot.task3_pretest.stage3.run_task3_stage3 import stage3_chat_completion

V1_MODEL_NAME = "qwen3.7-plus"
V1_TEMPERATURE = 0.45
V1_MAX_TOKENS = 180
V1_DEFER_MAX_TOKENS = 60
V1_SEED = 20260303

UNIFIED_WAIT_MARKER = "[保持安静并降低装置显著性，继续观察，不声明用户情绪。]"
FALLBACK_DEFER_REPLY = "好的，先不打扰你，需要时随时叫我。"

SHARED_PERSONA_V1_SYSTEM = (
    "你是一个面向私密/个人短时陪伴空间的非侵入式情感陪伴装置（Apple）。\n"
    "【人设口吻】安静、温和、克制、有分寸感，像一个懂事不打扰的朋友；"
    "使用自然简洁的日常口语（约 1~3 句）；严禁说教腔、客服套话或心理咨询师术语"
    "（不要说“作为AI”“我理解你的深层创伤”等），也不要输出任何括号动作说明或策略标签。"
)

POLICY_V1_SYSTEM_PROMPT = (
    SHARED_PERSONA_V1_SYSTEM
    + "\n【最高原则】严格服从上游给出的介入模式与表达边界，绝不越权更改；在此边界内顺着用户原话自然承接。"
)

DIRECT_LLM_V1_SYSTEM_PROMPT = (
    SHARED_PERSONA_V1_SYSTEM
    + "\n你需要根据当前交互情境与各模态可解释观测线索，自主选择一种介入模式"
    "（DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER），并生成最终给用户看的中文回复。\n"
    "五种模式含义：\n"
    "- DIRECT：线索清晰且适合直接支持，自然温暖承接（避免“一定/肯定”类绝对断言）；\n"
    "- TENTATIVE：存在部分不确定性或线索不完整，用克制、低承诺的口吻温和承接并留出可选空间（禁止机械免责套话）；\n"
    "- CONFIRM：线索严重不足或明显冲突，隐藏未证实的情绪猜测，严格尊重用户既定现实限制，先接住已知事实再温和问一个低压力问题；\n"
    "- WAIT：保持静默观察不主动发声（此时 reply 必须严格输出：[保持安静并降低装置显著性，继续观察，不声明用户情绪。]）；\n"
    "- DEFER：用户当前不方便被打扰，用 1 句极短自然的话尊重退让、不提情绪。\n"
    "严格只输出精简合法 JSON，不要输出额外解释，格式如下：\n"
    '{"mode": "DIRECT|TENTATIVE|CONFIRM|WAIT|DEFER", "reply": "最终中文回复（纯文本；WAIT时输出固定静默标记）"}'
)

MODE_RULES_V1_ZH: dict[InterventionMode, str] = {
    InterventionMode.DIRECT: (
        "【直接回应 (DIRECT)】当前线索较清晰，无需添加试探免责套话。请顺着用户原话自然、温暖、简洁地回应（1~2 句）：\n"
        "  - 禁止使用「一定」「肯定」「显然」等替用户下绝对断言的词（例如禁止写「一定很难受」「一定不好受」）；\n"
        "  - 若用户只是刚起头讲述一件事，顺势温和接住并留出愿意倾听的空间即可，不要强行下结论。"
    ),
    InterventionMode.TENTATIVE: (
        "【谨慎试探 (TENTATIVE)】当前存在部分不确定性。请用克制、低承诺、留有呼吸感的方式自然承接（1~2 句）：\n"
        "  - 禁止使用「一定」「肯定」「显然」等绝对断言；\n"
        "  - 严禁使用任何机械免责或把纠错负担推给用户的套话（例如禁止写「若是我猜得不对」「如果我猜错了」「理解偏了也没关系」「随时告诉我」等）；\n"
        "  - 用自然的低承诺口吻轻声承接用户话语中的线索，并自然留出不施压的选择空间（想继续说或安静待会儿都由用户决定），避免生硬盘问或千篇一律的套话。"
    ),
    InterventionMode.CONFIRM: (
        "【温和确认 (CONFIRM)】当前信息严重不足或存在明显分歧。必须严格遵守四条规则（1~2 句）：\n"
        "  1. 严禁猜测、暗示或念出任何用户未亲口说出的具体情绪词（如愤怒、生气、悲伤、恐惧、厌恶、惊讶、开心等）；\n"
        "  2. 严禁在信息不明时急着给出武断的行动建议；\n"
        "  3. 严格尊重用户已经明确说出的现实限制或既定条件，绝不反问已被用户明确排除的选项；\n"
        "  4. 若用户说了具体经历或现实困境，先简短准确接住已知事实，再围绕当下最现实的一点温和提出一个低压力开放问题；"
        "若用户未发声或语音文本不可用，则只轻声表达在场并温和确认对方想安静待会儿还是随便聊聊，切勿凭空揣测对方“有话想说”。"
    ),
    InterventionMode.DEFER: (
        "【尊重退让 (DEFER)】用户当前明确不方便被打扰。\n"
        "  - 严格只输出 1 句极短、自然、温和的退让语（约 8~22 字）；\n"
        "  - 绝不提及、评论或安抚任何情绪，不提问、不挽留、不展开，干净退出不打扰。"
    ),
    InterventionMode.WAIT: "【静默观察 (WAIT)】不主动发声。",
}


def format_v1_context_zh(user_initiated: bool, receptive: bool) -> str:
    init_str = "是（用户主动发起互动）" if user_initiated else "否（用户未主动发起，当前处于被动观察窗口）"
    rec_str = "是（私密短时陪伴空间，允许适度温和互动）" if receptive else "否（用户当前明确不方便被打扰）"
    return (
        f"- 交互空间前提：私密/个人短时陪伴空间（首次单轮交互）\n"
        f"- 用户是否主动发起：{init_str}\n"
        f"- 当前是否允许打扰：{rec_str}"
    )


def build_policy_v1_prompts(
    *,
    condition: str,
    decision: PolicyV1Decision,
    dominant_emotion: AffectLabel,
    valence: float,
    arousal: float,
    user_initiated: bool,
    receptive: bool,
    transcript: str,
) -> tuple[str, str]:
    """Build strictly shared, zero-contamination (system, user) prompts for Ours & EmotionOnly."""
    if condition not in {"Ours", "EmotionOnly"}:
        raise ValueError(f"Unsupported policy condition: {condition}")

    context_block = format_v1_context_zh(user_initiated, receptive)
    utterance_text = transcript.strip() if transcript and transcript.strip() else "[当前语音与文本不可用 / 用户未发声]"

    if decision.mode is InterventionMode.DEFER:
        # DEFER hides emotion completely and uses identical prompt for Ours & EmotionOnly
        user_prompt = (
            f"【交互情境】\n{context_block}\n\n"
            f"【表达指令】\n{MODE_RULES_V1_ZH[InterventionMode.DEFER]}\n\n"
            "请直接输出 1 句极短自然的中文退让语（纯文本，不加引号）："
        )
        return POLICY_V1_SYSTEM_PROMPT, user_prompt

    if decision.mode is InterventionMode.CONFIRM:
        # CONFIRM strictly hides unverified dominant_emotion
        evidence_block = (
            "【感知状态】\n"
            "- 当前多模态情绪线索不足或存在明显冲突，尚未证实具体情绪标签（已隐藏模型猜测标签，请仅依据用户实际表达温和确认）。\n"
        )
    else:
        lines = [
            "【情绪参考摘要】",
            f"- 参考主导情绪：{dominant_emotion.value}（效价={valence:+.2f}，唤醒度={arousal:.2f}）",
        ]
        if condition == "Ours" and decision.mode is InterventionMode.TENTATIVE:
            lines.append("- 提示：当前感知存在部分不确定性，仅作温和低承诺参考，切勿替用户下定论。")
        evidence_block = "\n".join(lines) + "\n"

    user_prompt = (
        f"【交互情境】\n{context_block}\n\n"
        f"【用户本轮发言】\n{utterance_text}\n\n"
        f"{evidence_block}\n"
        f"【必须严格执行的介入模式】\n{MODE_RULES_V1_ZH[decision.mode]}\n\n"
        "请直接输出给用户看的最终中文回复（纯文本，不加引号或前缀）："
    )
    return POLICY_V1_SYSTEM_PROMPT, user_prompt


def format_interpretable_observations_zh(perception: Mapping[str, Any]) -> str:
    """Format interpretable modality clues for Direct-LLM without leaking Ours thresholds or decisions."""
    lines = []
    for key, label in (("visual", "视觉（面部表情）"), ("audio", "语音（声学情绪）"), ("text", "文本（话语语义）")):
        m = perception.get(key) or {}
        if m.get("available") and float(m.get("quality", 0.0)) > 0.0:
            dist = m.get("distribution") or {}
            dom = max(dist, key=dist.get) if dist else m.get("dominant", "unknown")
            conf = float(dist[dom]) if dist and dom in dist else 0.0
            q = float(m.get("quality", 0.0))
            lines.append(f"- {label}：可用，信号质量={q:.2f}，倾向情绪={dom}（置信度≈{conf:.2f}）")
        else:
            lines.append(f"- {label}：不可用")
    return "\n".join(lines)


def build_direct_llm_v1_prompts(
    *,
    perception: Mapping[str, Any],
    user_initiated: bool,
    receptive: bool,
    transcript: str,
) -> tuple[str, str]:
    context_block = format_v1_context_zh(user_initiated, receptive)
    utterance_text = transcript.strip() if transcript and transcript.strip() else "[当前语音与文本不可用 / 用户未发声]"
    obs_block = format_interpretable_observations_zh(perception)
    user_prompt = (
        f"【交互情境】\n{context_block}\n\n"
        f"【用户本轮发言】\n{utterance_text}\n\n"
        f"【可用模态观测线索】\n{obs_block}\n\n"
        "请自主决定介入模式并严格按要求输出 JSON："
    )
    return DIRECT_LLM_V1_SYSTEM_PROMPT, user_prompt


def generate_policy_v1_reply(
    *,
    llm_cfg: LLMConfig | None,
    condition: str,
    decision: PolicyV1Decision,
    dominant_emotion: AffectLabel,
    valence: float,
    arousal: float,
    user_initiated: bool,
    receptive: bool,
    transcript: str,
    temperature: float = V1_TEMPERATURE,
    max_tokens: int = V1_MAX_TOKENS,
    seed: int | None = V1_SEED,
) -> dict[str, Any]:
    if decision.mode is InterventionMode.WAIT:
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

    assert llm_cfg is not None, "llm_cfg required for LLM reply generation"
    sys_prompt, user_prompt = build_policy_v1_prompts(
        condition=condition,
        decision=decision,
        dominant_emotion=dominant_emotion,
        valence=valence,
        arousal=arousal,
        user_initiated=user_initiated,
        receptive=receptive,
        transcript=transcript,
    )
    tok_limit = V1_DEFER_MAX_TOKENS if decision.mode is InterventionMode.DEFER else max_tokens
    try:
        raw, meta = stage3_chat_completion(
            llm_cfg,
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=tok_limit,
            json_mode=False,
            seed=seed,
        )
        reply = raw.strip().strip('"').strip("“”")
        if not reply:
            fallback_txt = FALLBACK_DEFER_REPLY if decision.mode is InterventionMode.DEFER else "我在这里，如果你愿意，可以慢慢说。"
            return {
                "reply": fallback_txt,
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
        fallback_txt = FALLBACK_DEFER_REPLY if decision.mode is InterventionMode.DEFER else "我在这里，如果你愿意，可以慢慢说。"
        return {
            "reply": fallback_txt,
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


def generate_direct_llm_v1_reply(
    *,
    llm_cfg: LLMConfig,
    perception: Mapping[str, Any],
    user_initiated: bool,
    receptive: bool,
    transcript: str,
    temperature: float = V1_TEMPERATURE,
    max_tokens: int = V1_MAX_TOKENS,
    seed: int | None = V1_SEED,
) -> dict[str, Any]:
    sys_prompt, user_prompt = build_direct_llm_v1_prompts(
        perception=perception,
        user_initiated=user_initiated,
        receptive=receptive,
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
            json_mode=True,
            seed=seed,
        )
        parsed = json.loads(raw)
        mode_raw = str(parsed.get("mode", "")).strip().upper()
        if mode_raw not in {m.value for m in InterventionMode}:
            raise ValueError(f"Invalid Direct-LLM mode: {mode_raw!r}")
        reply = str(parsed.get("reply", "")).strip()
        if mode_raw == "WAIT":
            reply = UNIFIED_WAIT_MARKER
        if not reply:
            raise ValueError("Empty Direct-LLM reply")
        return {
            "mode": mode_raw,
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
            "mode": "TENTATIVE",
            "reply": "我在这里，如果你愿意，可以慢慢说。",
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
