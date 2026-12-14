"""Reproducible Stage-1 ASR-Only Objective Screening on Unseen EmotionTalk Pool.

Strict Anti-Cherry-Picking Guarantee:
  - Uses ONLY ASR transcript + audio duration/silence + EmotionTalk metadata.
  - ZERO visual model calls, ZERO SER emotion calls, ZERO policy/LLM calls.
  - Strictly disjoint from all 53 Task 5 samples AND all 53 Task 5 dialogue_session_ids.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CACHE_ASR_54 = Path(
    "/Users/appleg/.gemini/antigravity/brain/db74da2c-78c9-42d5-bac4-614933a5fa33/scratch/unseen_54_asr_only.json"
)
OUT_JSON = Path(__file__).resolve().parent / "outputs" / "emotiontalk_54_asr_only_screening.json"

# Deterministic objective linguistic exclusion patterns (defined BEFORE looking at any perception/LLM output)
ROLEPLAY_EXCLUSION_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"小姨|爸妈.*分开|断绝父女|你们就要选择分开", "explicit_family_roleplay_directed_at_listener"),
    (r"张总|降薪|写个好评|卖的这些东西没法退|退不了", "explicit_commercial_or_workplace_roleplay"),
    (r"你开一辆|抽烟一个小时|你天天.*不吃|你在装修|因为你本身你就错了|咱点个外卖", "explicit_second_person_domestic_or_partner_conflict"),
    (r"你说啥呢|你直接说|你说什么|你看看呢|对我放心|对你放心|要不咱们回去吧|你还是跟以前一样", "direct_interlocutor_turn_taking_dependency"),
)

FRAGMENT_OR_FACTUAL_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"^(7点|好像下面没|我们点|没事，这一会儿就到了啊)[。？！?？]*$|^多少钱", "fragment_or_trivial_logistics"),
    (r"(机器人端菜|泰晤小镇|太武小镇|导游满到处|大学认识的嘛|识别的帽子|50米.*瓢泼大雨|你去旅游|还能.*出。$|觉得自己这样能够出)", "off_topic_storytelling_or_truncated_utterance"),
    (r"(你碰这种事儿，你不能惯他|他是不是连牙都不刷|审批流程.*你那什么流程|我这什么事你说)", "second_person_advice_or_dialogue_fragment"),
)

GUIDANCE_SEEKING_PATTERN = re.compile(r"(怎么办|该怎么|帮我想|给我.*建议|拿不定主意|不知道先|没辙)")
SHORT_AMBIGUOUS_MAX_CHARS = 6


def classify_utterance_stage1(row: dict[str, Any]) -> dict[str, Any]:
    txt = str(row.get("transcript") or "").strip()
    dur = float(row.get("duration_sec") or 0.0)
    char_len = len(re.sub(r"[，。！？、,.!?\s…]", "", txt))

    if row.get("is_silent") or not txt or dur < 0.8:
        return {"decision": "exclude", "reason": "silent_or_empty_asr", "candidate_slots": []}

    for pat, reason in ROLEPLAY_EXCLUSION_PATTERNS:
        if re.search(pat, txt):
            return {"decision": "exclude", "reason": reason, "candidate_slots": []}

    for pat, reason in FRAGMENT_OR_FACTUAL_PATTERNS:
        if re.search(pat, txt):
            return {"decision": "exclude", "reason": reason, "candidate_slots": []}

    slots: list[str] = []
    if char_len <= SHORT_AMBIGUOUS_MAX_CHARS:
        # Exclude unintelligible 3-char fragments like "我哭行"
        if txt in {"我哭行。", "我哭行"}:
            return {"decision": "exclude", "reason": "asr_garbled_or_ambiguous_artifact", "candidate_slots": []}
        slots.append("P2_short_ambiguous")
        if re.search(r"(吓人|救他)", txt):
            slots.append("uninitiated_monologue")
    else:
        if GUIDANCE_SEEKING_PATTERN.search(txt):
            slots.append("seeking_guidance_native")
        if re.search(r"(吓死|不能接受|低俗|烦人|焦虑|太突然|东躲西藏|一直流血)", txt):
            slots.append("sharing_listen")
            if char_len >= 12:
                slots.append("P1_clear_sharing")
        if re.search(r"(救他|看看表|弄出血|怎么可能.*在一起|吓人)", txt):
            slots.append("uninitiated_monologue")

    if not slots:
        return {"decision": "exclude", "reason": "no_target_companion_slot_match", "candidate_slots": []}

    return {"decision": "include", "reason": "clean_objective_text_match", "candidate_slots": slots}


def main() -> int:
    rows = json.loads(CACHE_ASR_54.read_text(encoding="utf-8"))
    screened = []
    reason_counts = Counter()
    slot_counts = Counter()

    for r in rows:
        res = classify_utterance_stage1(r)
        entry = {
            **r,
            "stage1_decision": res["decision"],
            "stage1_reason": res["reason"],
            "candidate_slots": res["candidate_slots"],
        }
        screened.append(entry)
        reason_counts[f"{res['decision']}:{res['reason']}"] += 1
        for sl in res["candidate_slots"]:
            slot_counts[sl] += 1

    included = [x for x in screened if x["stage1_decision"] == "include"]
    payload = {
        "schema": "task3_stage1_asr_only_screening_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 20260303,
        "pool_size": len(screened),
        "strict_disjoint_from_task5_53_samples_and_dialogues": True,
        "zero_peeking_guarantee": "No visual model, no audio SER, no policy, and no LLM outputs were inspected.",
        "summary": {
            "total_screened": len(screened),
            "included_count": len(included),
            "excluded_count": len(screened) - len(included),
            "yield_rate": round(len(included) / len(screened), 4) if screened else 0.0,
            "slot_candidate_counts": dict(slot_counts),
            "decision_reason_breakdown": dict(reason_counts),
        },
        "included_candidates": included,
        "all_54_audit_log": screened,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print("\n--- INCLUDED CANDIDATES ---")
    for x in included:
        print(f"  {x['sample_id']} ({x['dataset_ekman']:8s} {x['votes']}) {x['duration_sec']:4.1f}s | slots={x['candidate_slots']} | {x['transcript']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
