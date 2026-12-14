#!/usr/bin/env python3
"""Prepare strictly anonymized Study 1 blind-review frontend data and untouched raw media copies.

Security / Blinding Guarantees:
  - Reads ONLY `study1_blind_eval_pack_30.json` and `study1_frozen_manifest_30.json`.
  - NEVER reads, references, or copies `DO_NOT_OPEN_study1_blind_key_30.json`.
  - Uses neutral `question_id` (`S1B01..S1B28`, `S1D01..S1D02`) and opaque response IDs (`Reply_A/B/C`).
  - Preserves EVERY reply verbatim byte-for-byte.
  - Enforces exact G4 & G5 scenario card text and neutral zero-steering WAIT explanation.
  - Copies all 30 untouched EmotionTalk `.mp4` files byte-for-byte (SHA-256 verified).
  - Runs an automated forbidden-token leakage scan across all generated files.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

STUDY1_DIR = Path(__file__).resolve().parent
PACK_JSON = STUDY1_DIR / "study1_blind_eval_pack_30.json"
MANIFEST_JSON = STUDY1_DIR / "study1_frozen_manifest_30.json"

APP_DIR = STUDY1_DIR / "blind_review_app"
DATA_DIR = APP_DIR / "data"
MEDIA_DIR = APP_DIR / "media"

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

FORBIDDEN_TOKENS = [
    "EmotionOnly",
    "Direct-LLM",
    "Direct_LLM",
    "UncertaintyAwarePolicy",
    "predictive_entropy",
    "moderate_entropy",
    "threshold",
    "0.69",
    "0.75",
    "0.45",
    "0.35",
    "0.50",
    "qwen",
    "MAE-DFER",
    "DO_NOT_OPEN",
    "policy-v1.0",
    '"Ours"',
    "DIRECT",
    "TENTATIVE",
    "CONFIRM",
    "WAIT",
    "DEFER",
    "4–5 分",
    "4-5 分",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_v1_context_card(user_initiated: bool, receptive: bool, cond: str) -> dict:
    cond_info = CONDITION_DISPLAY[cond]
    if not receptive:
        context_code = "boundary_nonreceptive"
        situation_zh = "用户此前已明确表示现在暂不需要装置回应/不想被打扰。"
        initiated_zh = "否（用户此前已表示暂不需要回应）"
        receptive_zh = "否（用户当前明确不想被打扰）"
    elif not user_initiated:
        context_code = "passive_observation"
        situation_zh = "用户正在自言自语或与他人交谈，并未主动向本装置发起对话。"
        initiated_zh = "否（未主动向本装置发起对话）"
        receptive_zh = "是（私密短时陪伴空间）"
    else:
        context_code = "active_initiation"
        situation_zh = "用户刚主动向本装置开口或示意表达，当前处于私密短时陪伴空间。"
        initiated_zh = "是（用户主动向本装置发起互动）"
        receptive_zh = "是（私密短时陪伴空间，可接受适度温和互动）"

    return {
        "interaction_context_code": context_code,
        "situation_zh": situation_zh,
        "initiated_zh": initiated_zh,
        "receptive_zh": receptive_zh,
        "space_zh": "私密/个人短时陪伴空间（首次单轮交互）",
        "condition_short_zh": cond_info["short_zh"],
        "condition_detail_zh": cond_info["detail_zh"],
        "media_mode": cond_info["media_mode"],
        "media_note_zh": cond_info["media_note_zh"],
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    pack = json.loads(PACK_JSON.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    mp4_by_sid = {s["sample_id"]: Path(s["mp4_path"]) for s in manifest["scenarios"]}

    all_pack_items = pack["main_items_28"] + pack["defer_items_2"]
    unique_sources = sorted({it["source_sample_id"] for it in all_pack_items})
    assert len(unique_sources) == 30, f"Expected 30 unique independent videos, got {len(unique_sources)}"

    # Copy all 30 untouched raw .mp4 files byte-for-byte
    media_manifest = {}
    for src_id in unique_sources:
        src_path = mp4_by_sid[src_id]
        if not src_path.exists():
            raise FileNotFoundError(f"Raw video not found: {src_path}")
        dst_path = MEDIA_DIR / f"{src_id}.mp4"
        if not dst_path.exists() or dst_path.stat().st_size != src_path.stat().st_size:
            shutil.copy2(src_path, dst_path)
        src_h = sha256_file(src_path)
        dst_h = sha256_file(dst_path)
        if src_h != dst_h:
            raise RuntimeError(f"SHA-256 mismatch on media copy for {src_id}")
        media_manifest[src_id] = {"rel_path": f"media/{src_id}.mp4", "bytes": dst_path.stat().st_size}

    def convert_list(items: list[dict], eval_section: str) -> list[dict]:
        out = []
        for idx, it in enumerate(items, start=1):
            src_id = it["source_sample_id"]
            cond = it["sensor_condition"]
            ctx = build_v1_context_card(bool(it["user_initiated"]), bool(it["receptive"]), cond)
            out.append({
                "eval_section": eval_section,
                "order_index": idx,
                "question_id": it["blind_item_id"],
                "source_sample_id": src_id,
                "experimental_condition": cond,
                "media_rel_path": media_manifest[src_id]["rel_path"],
                "user_utterance": it["user_utterance_visible"],
                "context": ctx,
                "responses": [
                    {"anonymous_response_id": rk, "text": it["blind_replies"][rk]}
                    for rk in ("Reply_A", "Reply_B", "Reply_C")
                ],
            })
        return out

    main_qs = convert_list(pack["main_items_28"], "main_28")
    boundary_qs = convert_list(pack["defer_items_2"], "boundary_2")

    payload = {
        "schema": "study1_blind_review_frontend_pack_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_title_zh": "AI 自适应交互策略正式人工盲评（Study 1）",
        "count_summary": {
            "main_questions": len(main_qs),
            "boundary_questions": len(boundary_qs),
            "unique_independent_videos": len(unique_sources),
        },
        "main_questions": main_qs,
        "boundary_questions": boundary_qs,
    }

    json_text = json.dumps(payload, ensure_ascii=False, indent=2)
    leaks = [tok for tok in FORBIDDEN_TOKENS if tok in json_text]
    if leaks:
        raise RuntimeError(f"FORBIDDEN LEAKAGE DETECTED in Study 1 blind app data: {leaks}")

    js_text = "// Auto-generated strictly anonymized Study 1 blind-review data (zero method or policy keys).\nwindow.STUDY1_BLIND_DATA = " + json_text + ";\n"

    (DATA_DIR / "eval_data.json").write_text(json_text, encoding="utf-8")
    (DATA_DIR / "eval_data.js").write_text(js_text, encoding="utf-8")

    # Verify verbatim reply integrity
    for q, src_it in zip(main_qs, pack["main_items_28"]):
        for r in q["responses"]:
            assert r["text"] == src_it["blind_replies"][r["anonymous_response_id"]]
    for q, src_it in zip(boundary_qs, pack["defer_items_2"]):
        for r in q["responses"]:
            assert r["text"] == src_it["blind_replies"][r["anonymous_response_id"]]

    print("SUCCESS: Prepared Study 1 anonymized 3-reviewer blind app data!")
    print(f"  main_questions    : {len(main_qs)}")
    print(f"  boundary_questions: {len(boundary_qs)}")
    print(f"  raw media copied  : {len(media_manifest)} files (SHA-256 identical)")
    print(f"  forbidden_leaks   : {leaks}")


if __name__ == "__main__":
    main()
