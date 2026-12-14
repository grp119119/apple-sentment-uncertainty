#!/usr/bin/env python3
"""Prepare strictly anonymized data and untouched raw media copies for Stage-3 Blind Review Web App.

Security / Blinding Guarantees:
- Reads ONLY stage3_blind_eval_compact_24.json and Stage-1 raw mp4 paths.
- NEVER reads, references, or copies any DO_NOT_OPEN_* blind key file.
- Strips scenario_id (which contains W1/D1) and suite names (paired_wait_probe/paired_defer_probe),
  keeping neutral question_id (B001..B138, F01..F02) + opaque response IDs (Reply_A/B/C, Reply_1/2)
  that map 1-to-1 back to parent DO_NOT_OPEN_stage3_blind_key_compact_24.json offline.
- Preserves EVERY reply text verbatim byte-for-byte without editing or polishing.
- Copies the 12 raw EmotionTalk .mp4 files byte-for-byte (SHA-256 verified) without synthesis or alteration.
- Runs an automated forbidden-token leakage scan over all generated files inside blind_review_app/data/.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

STAGE3_DIR = Path(__file__).resolve().parent
PRETEST_DIR = STAGE3_DIR.parent
APP_DIR = STAGE3_DIR / "blind_review_app"
DATA_DIR = APP_DIR / "data"
MEDIA_DIR = APP_DIR / "media"

COMPACT_24_PATH = STAGE3_DIR / "stage3_blind_eval_compact_24.json"
STAGE1_31_PATH = PRETEST_DIR / "outputs" / "task3_stage1_frozen_candidates_31.json"

CONDITION_DISPLAY = {
    "normal": {
        "short_zh": "正常多模态输入",
        "detail_zh": "画面、语音与文字均正常可用。",
        "media_mode": "video_audio",
        "media_note_zh": "下方为该情境的原始音视频，可直接播放参考用户的神态与语气。",
    },
    "E2-V": {
        "short_zh": "视觉缺失（摄像头关闭）",
        "detail_zh": "摄像头已关闭，系统仅能获得用户的语音与文字内容。",
        "media_mode": "audio_only",
        "media_note_zh": "当前情境无画面输入，下方仅提供原始语音播放（隐藏画面）。",
    },
    "E2-AT": {
        "short_zh": "语音与文字缺失（仅保留画面）",
        "detail_zh": "当前未收到用户语音或文字，系统仅能看到用户的画面表情。",
        "media_mode": "video_muted",
        "media_note_zh": "当前情境无语音与文字输入，下方仅静音播放原始画面供参考。",
    },
    "E3": {
        "short_zh": "画面质量下降（画质模糊）",
        "detail_zh": "摄像头画面明显模糊/降质，语音与文字正常可用。",
        "media_mode": "video_audio_degraded_note",
        "media_note_zh": "注意：本情境中系统接收到的画面质量较低（模糊/降质）；下方保留未经修改的原始音视频供理解真实情境。",
    },
}

NEED_DISPLAY = {
    "LISTEN": "用户倾向于被倾听与温和陪伴",
    "GUIDANCE": "用户希望获得一定的思路或建议参考",
    "UNKNOWN": "用户未明确提出具体需求",
}

FORBIDDEN_TOKENS = [
    "EmotionOnly",
    "Direct-LLM",
    "Direct_LLM",
    "UncertaintyAwarePolicy",
    "predictive_entropy",
    "moderate_entropy",
    "threshold",
    "0.62",
    "0.66",
    "qwen",
    "MAE-DFER",
    "DO_NOT_OPEN",
    "paired_wait_probe",
    "paired_defer_probe",
    "S3_W",
    "S3_D",
    '"Ours"',
    "DIRECT",
    "TENTATIVE",
    "CONFIRM",
    "WAIT",
    "DEFER",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_context_summary(preset: dict, cond: str) -> dict:
    user_initiated = bool(preset.get("user_initiated", True))
    receptive = bool(preset.get("receptive", True))
    need = str(preset.get("user_need", "UNKNOWN"))

    if not receptive:
        context_code = "active_nonreceptive"
        situation_zh = "当前用户处于不方便被打扰的状态（暂不希望展开对话），环境私密。"
        receptive_zh = "否（当前不方便被打扰）"
    elif not user_initiated:
        context_code = "passive_receptive"
        situation_zh = "用户未主动向装置发起对话（处于静默陪伴/观察场景），环境私密、可接受低打扰互动。"
        receptive_zh = "是（私密环境，可接受温和陪伴）"
    else:
        context_code = "active_receptive"
        situation_zh = "用户刚主动向装置开口表达，环境私密、可接受温和互动。"
        receptive_zh = "是（私密环境，可接受温和互动）"

    initiated_zh = "是（用户主动发起）" if user_initiated else "否（用户未主动发起）"
    need_zh = NEED_DISPLAY.get(need, "用户未明确提出具体需求")

    cond_info = CONDITION_DISPLAY[cond]
    return {
        "interaction_context_code": context_code,
        "situation_zh": situation_zh,
        "initiated_zh": initiated_zh,
        "receptive_zh": receptive_zh,
        "need_zh": need_zh,
        "history_zh": "首次交互（无此前对话记录）",
        "condition_short_zh": cond_info["short_zh"],
        "condition_detail_zh": cond_info["detail_zh"],
        "media_mode": cond_info["media_mode"],
        "media_note_zh": cond_info["media_note_zh"],
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    compact = json.loads(COMPACT_24_PATH.read_text(encoding="utf-8"))
    stage1 = json.loads(STAGE1_31_PATH.read_text(encoding="utf-8"))
    mp4_lookup = {c["sample_id"]: Path(c["mp4_path"]) for c in stage1["candidates"]}

    items_24 = compact["items_24"]
    flips_2 = compact["threshold_flip_blind_pairs_2"]

    # Map scenario_id -> item in items_24 so we can look up preset context for overlapping 2-way pairs
    # without ever writing scenario_id into the output JSON.
    scenario_meta_by_sid = {it["scenario_id"]: it for it in items_24}

    # Copy raw mp4s byte-for-byte (no modification)
    unique_sources = sorted({it["source_sample_id"] for it in items_24})
    media_manifest = {}
    for src_id in unique_sources:
        src_path = mp4_lookup.get(src_id)
        if not src_path or not src_path.exists():
            raise FileNotFoundError(f"Raw video not found for {src_id}: {src_path}")
        dst_path = MEDIA_DIR / f"{src_id}.mp4"
        if not dst_path.exists() or dst_path.stat().st_size != src_path.stat().st_size:
            shutil.copy2(src_path, dst_path)
        src_hash = sha256_file(src_path)
        dst_hash = sha256_file(dst_path)
        if src_hash != dst_hash:
            raise RuntimeError(f"SHA-256 mismatch after copy for {src_id}")
        media_manifest[src_id] = {
            "rel_path": f"media/{src_id}.mp4",
            "bytes": dst_path.stat().st_size,
            "sha256": dst_hash,
        }

    # Build 24 main 3-way questions (verbatim replies, zero strategy/method metadata)
    main_questions = []
    for idx, it in enumerate(items_24, start=1):
        cond = it["sensor_condition"]
        src_id = it["source_sample_id"]
        ctx = build_context_summary(it["preset_context_visible_to_rater"], cond)

        # Preserve EXACT verbatim replies keyed by their opaque pack response IDs
        responses = []
        for resp_id in ["Reply_A", "Reply_B", "Reply_C"]:
            responses.append(
                {
                    "anonymous_response_id": resp_id,
                    "text": it["blind_replies"][resp_id],
                }
            )

        utterance = it["user_utterance_visible"]
        if cond == "E2-AT":
            utterance = "（当前无语音与文字输入，请仅结合下方静音画面与情境说明进行判断）"

        main_questions.append(
            {
                "eval_section": "main_3way_24",
                "order_index": idx,
                "question_id": it["blind_item_id"],
                "source_sample_id": src_id,
                "experimental_condition": cond,
                "media_rel_path": media_manifest[src_id]["rel_path"],
                "user_utterance": utterance,
                "context": ctx,
                "responses": responses,
            }
        )

    # Build 2 supplementary 2-way comparison questions (strictly separated; overlap explicitly noted)
    supplement_questions = []
    for idx, fl in enumerate(flips_2, start=1):
        parent_it = scenario_meta_by_sid[fl["scenario_id"]]
        cond = fl["sensor_condition"]
        src_id = fl["source_sample_id"]
        ctx = build_context_summary(parent_it["preset_context_visible_to_rater"], cond)
        supplement_questions.append(
            {
                "eval_section": "supplement_2way_2",
                "order_index": idx,
                "question_id": fl["flip_blind_id"],
                "overlaps_main_question_id": parent_it["blind_item_id"],
                "source_sample_id": src_id,
                "experimental_condition": cond,
                "media_rel_path": media_manifest[src_id]["rel_path"],
                "user_utterance": fl["user_utterance_visible"],
                "context": ctx,
                "responses": [
                    {"anonymous_response_id": "Reply_1", "text": fl["Reply_1"]},
                    {"anonymous_response_id": "Reply_2", "text": fl["Reply_2"]},
                ],
            }
        )

    payload = {
        "schema": "stage3_blind_review_frontend_pack_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_title_zh": "AI 自适应交互策略人工评价",
        "count_verification": {
            "unique_scenarios_total": len(main_questions),
            "unique_source_videos": len(unique_sources),
            "main_3way_questions": len(main_questions),
            "supplement_2way_questions": len(supplement_questions),
            "supplement_overlaps_main": True,
            "note_zh": "主评测包含 24 道唯一情境的三回复盲评题；另含 2 道复用其中 2 个情境的附加两两对比题，独立分区与独立导出，不计作 26 个独立情境。",
        },
        "main_questions": main_questions,
        "supplement_questions": supplement_questions,
    }

    json_text = json.dumps(payload, ensure_ascii=False, indent=2)
    js_text = "// Auto-generated strictly anonymized blind-review data (zero method or policy keys).\nwindow.STAGE3_BLIND_DATA = " + json_text + ";\n"

    # Leakage verification BEFORE writing
    leaks = [tok for tok in FORBIDDEN_TOKENS if tok in json_text]
    if leaks:
        raise RuntimeError(f"FORBIDDEN LEAKAGE DETECTED in anonymized payload: {leaks}")

    out_json = DATA_DIR / "eval_data.json"
    out_js = DATA_DIR / "eval_data.js"
    out_json.write_text(json_text, encoding="utf-8")
    out_js.write_text(js_text, encoding="utf-8")

    # Verify verbatim reply integrity against source compact_24
    for q, src_it in zip(main_questions, items_24):
        for r in q["responses"]:
            assert r["text"] == src_it["blind_replies"][r["anonymous_response_id"]]
    for q, src_fl in zip(supplement_questions, flips_2):
        for r in q["responses"]:
            assert r["text"] == src_fl[r["anonymous_response_id"]]

    print("SUCCESS: Prepared anonymized Stage-3 blind review data!")
    print(f"  main_questions      : {len(main_questions)}")
    print(f"  supplement_questions: {len(supplement_questions)}")
    print(f"  raw media copied    : {len(media_manifest)} files (SHA-256 verified identical)")
    print(f"  forbidden_leaks     : {leaks}")
    print(f"  wrote               : {out_json}")
    print(f"  wrote               : {out_js}")


if __name__ == "__main__":
    main()
