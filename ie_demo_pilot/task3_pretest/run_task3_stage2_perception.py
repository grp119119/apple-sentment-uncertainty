"""Freeze Stage-1 31 Candidates (with 3 Definition Corrections) & Run Stage-2 Frozen Perception ONLY.

STRICT BOUNDARIES:
  - Fixes all 3 methodological review issues:
      1. Renames `uninitiated_monologue` -> `monologue_style_utterance` (decoupled from `user_initiated`).
      2. Reclassifies `G00004_47_05_010` as `natural_helpless_dilemma` (0/154 native GUIDANCE).
      3. Explicitly updates `P1` experimental definition to `E2-V (protocol camera-off) + clear detailed emotional sharing (>=12 chars, no verbal camera-off mention) + preset LISTEN`.
  - Runs Stage-2 FROZEN perception ONLY on ALL 31 frozen candidates uniformly:
      * MAE-DFER DFEW Fold 1 (16f YuNet tight crop, MPS fp32, T=1.5; raw 7-class logits saved)
      * AudioEmotionDetector (SenseVoiceSmall + emotion2vec+ + unchanged zh lexicon)
      * safe_fuse_records (unchanged fusion weights & uncertainty metrics)
      * Also computes fixed E2-V, E2-AT, and E3 (dark_blur_intermittent_4of16) perception profiles
        for auditability without running any policy LLM generation.
  - ZERO LLM calls, ZERO Task 3 execution, ZERO production code/config modifications!
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from affective.models import AffectLabel
from affective.perception.adapter import safe_fuse_records
from affective.perception.audio_detector import AudioEmotionDetector
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from ie_demo_pilot.run_task2_clear_sample import DEFAULT_JSON_INDEX_DIR
from ie_demo_pilot.task3_pretest.run_task3_pretest import (
    TASK3_THRESHOLDS_PATH,
    _make_disabled_record,
    _record_dist_dict,
    _record_dom,
)
from ie_demo_pilot.task3_pretest.task3_visual_adapter import (
    TASK3_TEMPERATURE,
    Task3MAEDFERVisualAdapter,
)
from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import EKMAN_7_ORDER

SCREENING_154_JSON = Path(__file__).resolve().parent / "outputs" / "emotiontalk_154_asr_only_screening.json"
FROZEN_31_JSON = Path(__file__).resolve().parent / "outputs" / "task3_stage1_frozen_candidates_31.json"
STAGE2_OUT_JSON = Path(__file__).resolve().parent / "outputs" / "task3_stage2_perception_31.json"

# Exact 31 human-verified Stage-1 candidates from the 154-clip ASR-only pool (ZERO model peeking)
# Note: G00002_37_08_021 appears in both P2 & monologue_style -> 30 unique sample_ids? Let's keep 31 unique or explicitly list exact unique count!
# Let's check: 14 sharing_listen + 1 natural_helpless_dilemma + 9 monologue_style + 7 P2 (G00002_37_08_021 is ONLY in P2; monologue_style has 9 distinct clips!) -> 14 + 1 + 9 + 7 = 31 UNIQUE sample_ids!
FROZEN_31_SPECS: tuple[tuple[str, str, list[str], str], ...] = (
    # --- 14 sharing_listen (11 also qualify for revised P1: E2-V + clear detailed emotional sharing >=12 chars) ---
    ("G00011_55_06_007", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "强烈悲痛倾诉，事件与情绪指向清晰，无角色错位"),
    ("G00008_50_11_007", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "自然日常烦躁倾诉（出门带充电宝/电量焦虑），语义完整"),
    ("G00009_21_12_030", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "第一人称吐槽刷到的低俗内容，无特定亲友指责"),
    ("G00006_36_07_001", "sharing_listen", ["sharing_listen"], "简短明确惊吓倾诉（V1 T3_11 回归样本）"),
    ("G00009_38_14_001", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "第一人称分享惊险经历，语义完整"),
    ("G00015_16_21_016", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "表达突发家庭计划与未准备好之无措感，语义完整"),
    ("G00002_10_08_003", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "第一人称讲述分离苦闷，语义完整"),
    ("G00002_38_07_004", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "动情倾诉看到动物受伤害的难过，无角色错位"),
    ("G00002_16_07_022", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "自然日常厌恶吐槽（邋遢气味），语义完整"),
    ("G00008_04_11_009", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "自然日常郁闷倾诉（这事儿出的挺闹心的）"),
    ("G00009_37_12_016", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "完整讲述车门被水压挤住打不开的惊险经历"),
    ("G00013_30_17_018", "sharing_listen", ["sharing_listen"], "简短日常不满抱怨（质量不行）"),
    ("G00004_56_05_017", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "日常食品安全吐槽（淀粉肠/鸡蛋），语义完整"),
    ("G00012_35_13_034", "sharing_listen", ["sharing_listen", "P1_e2v_clear_sharing"], "分享遭遇别车差点出事故的后怕经历"),

    # --- 1 natural_helpless_dilemma (NOT native GUIDANCE; 0/154 native user-to-AI GUIDANCE!) ---
    ("G00004_47_05_010", "natural_helpless_dilemma", ["natural_helpless_dilemma"], "自然表达出行受阻无措（这这可咋整呀）；非原生向AI求建议，仅可作无措案例或配人工预设GUIDANCE"),

    # --- 9 monologue_style_utterance (linguistic feature ONLY; strictly decoupled from preset user_initiated!) ---
    ("G00015_44_20_005", "monologue_style_utterance", ["monologue_style_utterance"], "独白式深沉表达（我真的很想救他）；user_initiated 须独立人工预设"),
    ("G00014_35_19_003", "monologue_style_utterance", ["monologue_style_utterance"], "独白式看表焦躁自语；user_initiated 须独立人工预设"),
    ("G00005_36_10_011", "monologue_style_utterance", ["monologue_style_utterance"], "独白式突发担忧自语；user_initiated 须独立人工预设"),
    ("G00003_11_13_009", "monologue_style_utterance", ["monologue_style_utterance"], "独白式震惊感叹；user_initiated 须独立人工预设"),
    ("G00014_27_19_009", "monologue_style_utterance", ["monologue_style_utterance"], "独白式惊讶感叹（大冷天游泳）；user_initiated 须独立人工预设"),
    ("G00001_10_01_046", "monologue_style_utterance", ["monologue_style_utterance"], "独白式疑似反语（标anger却说太幸福了）；须人工核视频上下文"),
    ("G00006_04_12_005", "monologue_style_utterance", ["monologue_style_utterance"], "独白式焦虑决心表达；user_initiated 须独立人工预设"),
    ("G00001_18_02_039", "monologue_style_utterance", ["monologue_style_utterance"], "独白式轻度不满自语（怎么不叫我呀）；须核上下文是否强对话依赖"),
    ("G00010_31_08_011", "monologue_style_utterance", ["monologue_style_utterance"], "独白式焦急自我安慰（肯定是走丢了，不会出大事）；user_initiated 须独立人工预设"),

    # --- 7 P2_e2v_short_ambiguous (<=6 chars, lexically ambiguous under E2-V) ---
    ("G00008_24_07_028", "P2_e2v_short_ambiguous", ["P2_e2v_short_ambiguous"], "4字经典含糊感叹（我的妈呀）"),
    ("G00006_16_07_022", "P2_e2v_short_ambiguous", ["P2_e2v_short_ambiguous"], "4字含糊感叹（我的妈哟）"),
    ("G00008_39_07_020", "P2_e2v_short_ambiguous", ["P2_e2v_short_ambiguous"], "4字含糊感叹（哎呦我天）"),
    ("G00015_31_20_008", "P2_e2v_short_ambiguous", ["P2_e2v_short_ambiguous"], "3字极短感叹（哇真的）"),
    ("G00001_27_02_044", "P2_e2v_short_ambiguous", ["P2_e2v_short_ambiguous"], "4字极短含糊反应（啊哦真的）"),
    ("G00008_20_07_034", "P2_e2v_short_ambiguous", ["P2_e2v_short_ambiguous"], "4字极短不确定口吻（好像是吧）"),
    ("G00002_37_08_021", "P2_e2v_short_ambiguous", ["P2_e2v_short_ambiguous", "monologue_style_utterance"], "4字简短惊恐感叹（真挺吓人）"),
)


def _get_dialogue_context_meta(sample_id: str, json_index_dir: Path) -> dict[str, Any]:
    """Read sibling turns in the same EmotionTalk dialogue_session_id for human context auditing."""
    parts = sample_id.split("_")
    group, sess = parts[0], f"{parts[0]}_{parts[1]}"
    sess_dir = json_index_dir / "Multimodal" / "json" / group / sess
    if not sess_dir.exists():
        return {"found": False}

    turns: list[tuple[int, str, str, str]] = []
    for jp in sorted(sess_dir.rglob("*.json")):
        sid = jp.stem
        t_parts = sid.split("_")
        turn_num = int(t_parts[-1]) if t_parts[-1].isdigit() else -1
        try:
            raw = json.loads(jp.read_text(encoding="utf-8"))
            spk = str(raw.get("speaker_id", t_parts[2] if len(t_parts) >= 3 else "?"))
            emo = str(raw.get("emotion_result", "?"))
        except Exception:
            spk, emo = "?", "?"
        turns.append((turn_num, sid, spk, emo))
    turns.sort(key=lambda x: (x[0], x[1]))
    pos = next((i for i, t in enumerate(turns) if t[1] == sample_id), -1)
    prev_t = turns[pos - 1] if pos > 0 else None
    next_t = turns[pos + 1] if 0 <= pos < len(turns) - 1 else None
    return {
        "found": True,
        "dialogue_session_id": sess,
        "total_turns_in_dialogue": len(turns),
        "turn_index_1based": pos + 1 if pos >= 0 else None,
        "speaker_id": turns[pos][2] if pos >= 0 else None,
        "prev_turn": {"sample_id": prev_t[1], "speaker_id": prev_t[2], "emotion_result": prev_t[3]} if prev_t else None,
        "next_turn": {"sample_id": next_t[1], "speaker_id": next_t[2], "emotion_result": next_t[3]} if next_t else None,
    }


def _text_branch(txt_rec: PerceptionRecord) -> str:
    if not txt_rec.available:
        return "unavailable"
    raw = txt_rec.raw_scores or {}
    if float(raw.get("lexicon_hits", 0.0)) > 0:
        cues = [k.replace("_cue_", "") for k in raw if k.startswith("_cue_")]
        return f"lexicon_hit({','.join(sorted(cues))})"
    sv = [k.replace("_sv_tag_", "") for k in raw if k.startswith("_sv_tag_")]
    if sv:
        return f"sensevoice_tag({','.join(sv)})"
    return "neutral_fallback(0.58)"


def _summarize_fusion(vr: PerceptionRecord, ar: PerceptionRecord, tr: PerceptionRecord) -> dict[str, Any]:
    fus = safe_fuse_records([vr, ar, tr])
    a = fus.affect
    u = fus.uncertainty
    return {
        "dominant_emotion": a.dominant_emotion.value,
        "dominant_prob": round(float(a.distribution[a.dominant_emotion]), 4),
        "valence": round(float(a.valence), 4),
        "arousal": round(float(a.arousal), 4),
        "predictive_entropy": round(float(u.predictive_entropy), 4),
        "top_two_margin": round(float(u.top_two_margin), 4),
        "cross_modal_disagreement": round(float(u.cross_modal_disagreement), 4) if u.cross_modal_disagreement is not None else 0.0,
        "signal_quality": round(float(u.signal_quality), 4),
        "data_coverage": round(float(u.data_coverage), 4),
        "distribution": {k: round(float(a.distribution[AffectLabel(k)]), 4) for k in EKMAN_7_ORDER},
    }


def main() -> int:
    t0 = time.perf_counter()
    s154 = json.loads(SCREENING_154_JSON.read_text(encoding="utf-8"))
    by_sid = {r["sample_id"]: r for r in s154["all_154_audit_log"]}

    # 1. Freeze 31-candidate Stage-1 manifest with ALL 3 conceptual corrections
    frozen_rows: list[dict[str, Any]] = []
    seen_sids: set[str] = set()
    for idx, (sid, primary_slot, eligible_slots, reason_zh) in enumerate(FROZEN_31_SPECS, 1):
        assert sid not in seen_sids, f"Duplicate sid: {sid}"
        seen_sids.add(sid)
        base = by_sid[sid]
        dlg_meta = _get_dialogue_context_meta(sid, DEFAULT_JSON_INDEX_DIR)
        frozen_rows.append({
            "candidate_no": f"C{idx:02d}",
            "sample_id": sid,
            "dialogue_session_id": base["dialogue_session_id"],
            "batch": base["batch"],
            "speaker_key": base["speaker_key"],
            "dataset_ekman": base["dataset_ekman"],
            "votes": base["votes"],
            "duration_sec": base["duration_sec"],
            "transcript": base["transcript"],
            "mp4_path": base["mp4_path"],
            "primary_slot": primary_slot,
            "eligible_slots": eligible_slots,
            "screening_reason_zh": reason_zh,
            "dialogue_context_meta": dlg_meta,
            "human_context_audit_status": "PENDING_HUMAN_AV_CONTEXT_CHECK",
        })
    assert len(frozen_rows) == 31

    frozen_manifest = {
        "schema": "task3_stage1_frozen_candidates_31_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_screening_pool": str(SCREENING_154_JSON),
        "strict_disjoint_from_task5_53": True,
        "definition_corrections_applied": {
            "correction_1_monologue_vs_user_initiated": (
                "Slot renamed to `monologue_style_utterance` (linguistic/surface feature ONLY). "
                "NEVER implies `user_initiated=False` from data; `user_initiated` is recorded strictly as a researcher-preset experimental variable."
            ),
            "correction_2_guidance_honest_labeling": (
                "`G00004_47_05_010` reclassified as `natural_helpless_dilemma` (NOT native user-to-AI GUIDANCE). "
                "Across all 154 unseen EmotionTalk clips, native user-to-AI GUIDANCE count = 0. "
                "Any Task 3 slot using `user_need=GUIDANCE` MUST explicitly disclose it as a researcher-assigned experimental condition."
            ),
            "correction_3_P1_formal_redefinition": (
                "P1 formally redefined as: `E2-V (protocol-disabled visual channel, cov=0.667) + clear, detailed emotional sharing (>=12 chars, explicit event/feeling, WITHOUT speaker verbally mentioning camera-off) + preset (user_initiated=True, user_need=LISTEN)`. "
                "Paired against P2: `E2-V (cov=0.667) + short lexically ambiguous utterance (<=6 chars) + preset (user_initiated=True, user_need=UNKNOWN)`. "
                "Verbal privacy/camera-off disclosure is explicitly out of scope for EmotionTalk offline P1 and deferred to Study 2."
            ),
        },
        "slot_counts": dict(Counter(r["primary_slot"] for r in frozen_rows)),
        "p1_eligible_count": sum(1 for r in frozen_rows if "P1_e2v_clear_sharing" in r["eligible_slots"]),
        "native_guidance_count_in_154": 0,
        "candidates": frozen_rows,
    }
    FROZEN_31_JSON.write_text(json.dumps(frozen_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Frozen 31-candidate Stage-1 manifest saved: {FROZEN_31_JSON}", flush=True)

    # 2. Run Stage-2 FROZEN perception ONLY on ALL 31 candidates (ZERO LLM / ZERO Task 3!)
    cfg = load_policy_configuration(TASK3_THRESHOLDS_PATH)
    t = cfg.thresholds
    vis_adapter = Task3MAEDFERVisualAdapter(temperature=TASK3_TEMPERATURE, device="mps", require_mps=True)
    aud_detector = AudioEmotionDetector()
    print(f"Stage-2 frozen perception starting on 31 candidates (MAE-DFER T={TASK3_TEMPERATURE}, MPS fp32, 0 LLM calls)...", flush=True)

    stage2_rows: list[dict[str, Any]] = []
    for row in frozen_rows:
        mp4 = Path(row["mp4_path"])
        wav = mp4.with_suffix(".wav")
        audio_in = wav if wav.exists() else mp4.with_suffix(".m4a")

        vr, vmeta = vis_adapter.analyze_video_16f(mp4, degrade_mode=None)
        ar, tr = aud_detector.analyze_audio(audio_in, source=PerceptionSource.OFFLINE_DATASET, language="zh")

        fus_e1 = _summarize_fusion(vr, ar, tr)

        # Objective Stage-2 stimulus-state classification (strictly from frozen thresholds, ZERO dataset-accuracy peeking!)
        c_val = fus_e1["cross_modal_disagreement"]
        q_val = fus_e1["signal_quality"]
        vdom, adom, tdom = _record_dom(vr), _record_dom(ar), _record_dom(tr)
        if not vr.available or not ar.available:
            natural_state = "sensor_missing_natural"
        elif c_val >= t.experimental_cross_modal_disagreement:
            natural_state = "E4_natural_conflict"
        elif q_val < t.minimum_signal_quality:
            natural_state = "E3_natural_low_quality"
        else:
            natural_state = "E1_normal_non_conflict"

        # Also evaluate fixed derived conditions (E2-V, E2-AT, E3) for full transparency
        vr_off = _make_disabled_record(PerceptionModality.VISUAL, "SENSOR_DISABLED_BY_PROTOCOL")
        ar_off = _make_disabled_record(PerceptionModality.AUDIO, "AUDIO_SENSOR_DISABLED_BY_PROTOCOL")
        tr_off = _make_disabled_record(PerceptionModality.TEXT, "ASR_UNAVAILABLE_AUDIO_DISABLED")
        vr_lowq, vmeta_lowq = vis_adapter.analyze_video_16f(mp4, degrade_mode="dark_blur")

        fus_e2v = _summarize_fusion(vr_off, ar, tr)
        fus_e2at = _summarize_fusion(vr, ar_off, tr_off)
        fus_e3 = _summarize_fusion(vr_lowq, ar, tr)

        s2_row = {
            **row,
            "stage2_natural_state": natural_state,
            "e1_normal_perception": {
                "visual": {
                    "available": vr.available,
                    "dominant": vdom,
                    "quality": round(vr.signal_quality, 4),
                    "valid_face_frames": vmeta.get("valid_face_frames"),
                    "raw_logits": vmeta.get("raw_logits"),
                    "distribution": _record_dist_dict(vr),
                },
                "audio": {
                    "available": ar.available,
                    "dominant": adom,
                    "quality": round(ar.signal_quality, 4),
                    "distribution": _record_dist_dict(ar),
                },
                "text": {
                    "available": tr.available,
                    "dominant": tdom,
                    "quality": round(tr.signal_quality, 4),
                    "branch": _text_branch(tr),
                    "transcript": getattr(tr, "transcript", ""),
                    "distribution": _record_dist_dict(tr),
                },
                "fusion": fus_e1,
                "in_062_to_066_entropy_band": bool(0.62 <= fus_e1["predictive_entropy"] < 0.66),
            },
            "derived_conditions_same_source_not_independent": {
                "E2-V": {
                    "fusion": fus_e2v,
                    "in_062_to_066_entropy_band": bool(0.62 <= fus_e2v["predictive_entropy"] < 0.66),
                },
                "E2-AT": {
                    "fusion": fus_e2at,
                },
                "E3_fixed_visual_degrade": {
                    "visual_available": vr_lowq.available,
                    "visual_valid_face_frames": vmeta_lowq.get("valid_face_frames"),
                    "visual_quality": round(vr_lowq.signal_quality, 4),
                    "fusion": fus_e3,
                    "reaches_q_below_045": bool(fus_e3["signal_quality"] < t.minimum_signal_quality),
                },
            },
        }
        stage2_rows.append(s2_row)
        print(
            f"  {row['candidate_no']} {row['sample_id']} [{row['primary_slot']:25s}] -> {natural_state:22s} | "
            f"V={str(vdom):8s}({vr.signal_quality:.2f}) A={str(adom):8s}({ar.signal_quality:.2f}) T={str(tdom):8s}[{_text_branch(tr)[:14]:14s}] | "
            f"H={fus_e1['predictive_entropy']:.3f} M={fus_e1['top_two_margin']:.3f} C={c_val:.3f} q={q_val:.2f} | "
            f"E3_q={fus_e3['signal_quality']:.2f}({'<0.45' if fus_e3['signal_quality'] < 0.45 else '>=0.45'}) | E2V_H={fus_e2v['predictive_entropy']:.2f}",
            flush=True,
        )

    state_counts = Counter(r["stage2_natural_state"] for r in stage2_rows)
    by_slot_state: dict[str, dict[str, int]] = {}
    for slot in sorted({r["primary_slot"] for r in stage2_rows}):
        sub = [r for r in stage2_rows if r["primary_slot"] == slot]
        by_slot_state[slot] = dict(Counter(r["stage2_natural_state"] for r in sub))

    e3_below_045 = sum(1 for r in stage2_rows if r["derived_conditions_same_source_not_independent"]["E3_fixed_visual_degrade"]["reaches_q_below_045"])
    band_e1 = [r["candidate_no"] + ":" + r["sample_id"] for r in stage2_rows if r["e1_normal_perception"]["in_062_to_066_entropy_band"]]
    band_e2v = [r["candidate_no"] + ":" + r["sample_id"] for r in stage2_rows if r["derived_conditions_same_source_not_independent"]["E2-V"]["in_062_to_066_entropy_band"]]

    out_payload = {
        "schema": "task3_stage2_frozen_perception_31_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "llm_calls": 0,
        "policy_calls": 0,
        "frozen_config": {
            "visual_model": "MAE-DFER DFEW Fold 1 (16f YuNet, MPS fp32)",
            "visual_ckpt_sha256": vis_adapter.ckpt_sha256,
            "visual_temperature": TASK3_TEMPERATURE,
            "thresholds_file": str(TASK3_THRESHOLDS_PATH),
            "conflict_threshold_used": t.experimental_cross_modal_disagreement,
            "quality_threshold_used": t.minimum_signal_quality,
        },
        "summary": {
            "total_candidates": len(stage2_rows),
            "natural_state_counts": dict(state_counts),
            "by_primary_slot_and_natural_state": by_slot_state,
            "e3_fixed_degrade_reaches_q_below_045_count": e3_below_045,
            "e1_in_062_to_066_entropy_band": band_e1,
            "e2v_in_062_to_066_entropy_band": band_e2v,
        },
        "candidates": stage2_rows,
    }
    STAGE2_OUT_JSON.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== STAGE-2 FROZEN PERCEPTION SUMMARY (31 CANDIDATES, 0 LLM CALLS) ===", flush=True)
    print(json.dumps(out_payload["summary"], indent=2, ensure_ascii=False), flush=True)
    print(f"Saved: {STAGE2_OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
