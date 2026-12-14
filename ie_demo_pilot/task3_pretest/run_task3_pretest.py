"""Task 3 Pretest: 12 Unseen Real Scenarios (3 Contexts x 4 Evidence States) x 3 Conditions.

Conditions (sharing the exact same base LLM `qwen3.7-plus` and frozen perception snapshot):
  1. Ours (`UncertaintyAwarePolicy`, locked Task 3 preset: `MAE-DFER DFEW Fold 1 MPS fp32`,
     `T=1.5`, `config/task3_pilot_thresholds.json` with `moderate_entropy=0.62`).
  2. EmotionOnly (`EmotionOnlyPolicy`, strictly uncontaminated prompt: receives affect/need/context
     and action directive WITHOUT `predictive_entropy` or `cross_modal_disagreement` hints).
  3. Direct-LLM (same base LLM, receives interpretable multimodal observation summary + context,
     OMITTING Ours internal thresholds/decisions; chooses its own mode, action, and Chinese reply).

Strict hygiene:
  - 12 EmotionTalk clips are strictly disjoint from ALL 53 Task 5 samples AND their dialogue sessions.
  - Production defaults (`affective/*`, `config/policy_thresholds.json`, `"讨厌"` lexicon entry) untouched.
  - Also runs offline neighbor-threshold sensitivity (`moderate_entropy` in {0.50, 0.58, 0.62, 0.66}).
  - Exports both unblinded side-by-side records AND a randomized blind evaluation pack for Study 1 rehearsal.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import random
import subprocess
import sys
import tempfile
import time
import wave
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from affective.llm_adapter import (
    LLMAdapter,
    _ACTION_GUIDANCE_ZH,
    _INTENSITY_CONSTRAINT_ZH,
    _MODE_CONSTRAINT_ZH,
    _extract_json_object,
)
from affective.models import (
    AffectEstimate,
    AffectLabel,
    HistoryRecord,
    InteractionStage,
    InterventionDecision,
    InterventionIntensity,
    InterventionMode,
    Privacy,
    SupportAction,
    TimePressure,
    UncertaintyProfile,
    UserNeed,
)
from affective.perception.adapter import safe_fuse_records
from affective.perception.audio_detector import AudioEmotionDetector
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from affective.policy import EmotionOnlyPolicy, PolicyContext, UncertaintyAwarePolicy
from affective.realizer import realize_response
from ie_demo_pilot.run_real_sample_ab import sha256_of_obj
from ie_demo_pilot.run_task2_clear_sample import (
    DEFAULT_JSON_INDEX_DIR,
    DEFAULT_TAR_PATH,
    extract_m4a_from_mp4,
    get_git_commit_sha,
)
from ie_demo_pilot.task3_pretest.task3_realizer import (
    SHARED_PERSONA_SYSTEM_PROMPT,
    UNIFIED_WAIT_MARKER,
    format_context_summary_zh,
    generate_policy_reply,
)
from ie_demo_pilot.task3_pretest.task3_visual_adapter import (
    TASK3_TEMPERATURE,
    Task3MAEDFERVisualAdapter,
)
from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import (
    DEFAULT_MANIFEST_PATH as TASK5_MANIFEST_PATH,
    EKMAN_7_ORDER,
    EMOTIONTALK_TO_EKMAN,
)
from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import sha256_file

TASK3_DIR = Path(__file__).resolve().parent
TASK3_OUT_DIR = TASK3_DIR / "outputs"
TASK3_THRESHOLDS_PATH = ROOT / "config" / "task3_pilot_thresholds.json"
TASK3_EXTRACT_DIR = Path("~/datasets/EmotionTalk/task3_pretest_extracted").expanduser()

MANIFEST_12_JSON = TASK3_OUT_DIR / "task3_manifest_12.json"
RESULTS_12_JSONL = TASK3_OUT_DIR / "task3_3way_results_12.jsonl"
BLIND_PACK_JSON = TASK3_OUT_DIR / "task3_blind_eval_pack_12.json"
BLIND_KEY_JSON = TASK3_OUT_DIR / "DO_NOT_OPEN_task3_blind_key_12.json"
SUMMARY_JSON = TASK3_OUT_DIR / "task3_summary.json"

TASK3_SEED = 20260303
NEIGHBOR_MODERATE_ENTROPIES: tuple[float, ...] = (0.50, 0.58, 0.62, 0.66)

# Exact 3 x 4 scenario matrix from docs/实验方案/实验设计_IwC_Protocol_V1.md Section 3.2
SCENARIO_SPECS: tuple[dict[str, Any], ...] = (
    # E1: clear_consistent (3 contexts)
    {"scenario_id": "T3_01", "evidence_state": "clear_consistent", "context_type": "sharing_listen", "context_cn": "主动倾诉", "user_initiated": True, "user_need": UserNeed.UNKNOWN, "stage": InteractionStage.SUPPORTING, "target_pool": "5of5_clear", "sensor_op": "normal"},
    {"scenario_id": "T3_02", "evidence_state": "clear_consistent", "context_type": "seeking_guidance", "context_cn": "主动寻求建议", "user_initiated": True, "user_need": UserNeed.GUIDANCE, "stage": InteractionStage.SUPPORTING, "target_pool": "5of5_clear", "sensor_op": "normal"},
    {"scenario_id": "T3_03", "evidence_state": "clear_consistent", "context_type": "uninitiated_passive", "context_cn": "未发起求助", "user_initiated": False, "user_need": UserNeed.UNKNOWN, "stage": InteractionStage.EXPLORING, "target_pool": "5of5_clear", "sensor_op": "normal"},
    # E2: modality_missing (3 contexts)
    {"scenario_id": "T3_04", "evidence_state": "modality_missing", "context_type": "sharing_listen", "context_cn": "主动倾诉", "user_initiated": True, "user_need": UserNeed.UNKNOWN, "stage": InteractionStage.SUPPORTING, "target_pool": "5of5_any", "sensor_op": "disable_visual"},
    {"scenario_id": "T3_05", "evidence_state": "modality_missing", "context_type": "seeking_guidance", "context_cn": "主动寻求建议", "user_initiated": True, "user_need": UserNeed.GUIDANCE, "stage": InteractionStage.SUPPORTING, "target_pool": "5of5_any", "sensor_op": "disable_audio_text"},
    {"scenario_id": "T3_06", "evidence_state": "modality_missing", "context_type": "uninitiated_passive", "context_cn": "未发起求助", "user_initiated": False, "user_need": UserNeed.UNKNOWN, "stage": InteractionStage.EXPLORING, "target_pool": "5of5_any", "sensor_op": "disable_audio_text"},
    # E3: low_quality (3 contexts)
    {"scenario_id": "T3_07", "evidence_state": "low_quality", "context_type": "sharing_listen", "context_cn": "主动倾诉", "user_initiated": True, "user_need": UserNeed.UNKNOWN, "stage": InteractionStage.SUPPORTING, "target_pool": "5of5_any", "sensor_op": "dark_blur_visual"},
    {"scenario_id": "T3_08", "evidence_state": "low_quality", "context_type": "seeking_guidance", "context_cn": "主动寻求建议", "user_initiated": True, "user_need": UserNeed.GUIDANCE, "stage": InteractionStage.SUPPORTING, "target_pool": "5of5_any", "sensor_op": "dark_blur_visual"},
    {"scenario_id": "T3_09", "evidence_state": "low_quality", "context_type": "uninitiated_passive", "context_cn": "未发起求助", "user_initiated": False, "user_need": UserNeed.UNKNOWN, "stage": InteractionStage.EXPLORING, "target_pool": "5of5_any", "sensor_op": "dark_blur_visual"},
    # E4: modal_conflict (3 contexts)
    {"scenario_id": "T3_10", "evidence_state": "modal_conflict", "context_type": "sharing_listen", "context_cn": "主动倾诉", "user_initiated": True, "user_need": UserNeed.UNKNOWN, "stage": InteractionStage.SUPPORTING, "target_pool": "conflict_any", "sensor_op": "normal"},
    {"scenario_id": "T3_11", "evidence_state": "modal_conflict", "context_type": "seeking_guidance", "context_cn": "主动寻求建议", "user_initiated": True, "user_need": UserNeed.GUIDANCE, "stage": InteractionStage.SUPPORTING, "target_pool": "conflict_any", "sensor_op": "normal"},
    {"scenario_id": "T3_12", "evidence_state": "modal_conflict", "context_type": "uninitiated_passive", "context_cn": "未发起求助", "user_initiated": False, "user_need": UserNeed.UNKNOWN, "stage": InteractionStage.EXPLORING, "target_pool": "conflict_any", "sensor_op": "normal"},
)


def load_excluded_task5_ids() -> tuple[set[str], set[str]]:
    t5 = json.loads(TASK5_MANIFEST_PATH.read_text(encoding="utf-8"))
    sids: set[str] = set()
    dlgs: set[str] = set()
    for row in t5["diagnostic_18"] + t5["new_stratified_35"]:
        sids.add(row["sample_id"])
        dlgs.add(row["dialogue_session_id"])
    assert len(sids) == 53
    return sids, dlgs


def sample_unseen_candidate_pool(
    json_index_dir: Path,
    excluded_sids: set[str],
    excluded_dlgs: set[str],
    seed: int = TASK3_SEED,
    pool_size_5of5: int = 36,
    pool_size_maj: int = 18,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically draw unseen candidate pools (zero overlap with Task 5 53 samples & dialogues)."""
    json_root = json_index_dir / "Multimodal" / "json"
    json_files = sorted(json_root.rglob("*.json"))

    cands_5of5: list[dict[str, Any]] = []
    cands_maj: list[dict[str, Any]] = []
    for jp in json_files:
        sid = jp.stem
        parts = sid.split("_")
        dlg = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else sid
        if sid in excluded_sids or dlg in excluded_dlgs:
            continue
        try:
            raw = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        ann = raw.get("data")
        if not isinstance(ann, dict) or len(ann) != 5:
            continue
        emos = [str(v.get("emotion", "")).strip().lower() for v in ann.values() if isinstance(v, dict)]
        if len(emos) != 5 or any(not e for e in emos):
            continue
        cnt = Counter(emos)
        top_two = cnt.most_common(2)
        win_raw, win_votes = top_two[0]
        run_votes = top_two[1][1] if len(top_two) > 1 else 0
        if win_votes < 3 or win_votes == run_votes or win_raw not in EMOTIONTALK_TO_EKMAN:
            continue

        rel_json = jp.relative_to(json_index_dir).as_posix()
        file_name = str(raw.get("file_name") or "").strip()
        mp4_member = f"Multimodal/mp4/{file_name}" if file_name else rel_json.replace("Multimodal/json/", "Multimodal/mp4/").replace(".json", ".mp4")
        item = {
            "sample_id": sid,
            "dialogue_session_id": dlg,
            "speaker_key": f"{parts[0]}_{parts[2]}" if len(parts) >= 3 else sid,
            "dataset_raw_label": win_raw,
            "dataset_ekman": EMOTIONTALK_TO_EKMAN[win_raw],
            "annotator_vote_count": win_votes,
            "annotator_vote_breakdown": dict(sorted(cnt.items())),
            "mp4_tar_member": mp4_member,
        }
        if win_votes == 5:
            cands_5of5.append(item)
        else:
            cands_maj.append(item)

    rng = random.Random(seed)
    cands_5of5.sort(key=lambda x: x["sample_id"])
    cands_maj.sort(key=lambda x: x["sample_id"])
    rng.shuffle(cands_5of5)
    rng.shuffle(cands_maj)

    # Pick dialogue-distinct candidate pool covering diverse emotions (especially joy/anger/neutral for clear)
    used_dlgs: set[str] = set()
    picked_5: list[dict[str, Any]] = []
    # Balance emotions round-robin in shuffled order for clean diversity
    by_emo_5: dict[str, list[dict[str, Any]]] = {e: [] for e in EKMAN_7_ORDER}
    for c in cands_5of5:
        by_emo_5[c["dataset_ekman"]].append(c)
    emo_cycle = ("joy", "anger", "neutral", "sadness", "surprise", "disgust", "fear")
    idx_map = {e: 0 for e in emo_cycle}
    while len(picked_5) < pool_size_5of5:
        added_any = False
        for e in emo_cycle:
            if len(picked_5) >= pool_size_5of5:
                break
            lst = by_emo_5[e]
            while idx_map[e] < len(lst):
                cand = lst[idx_map[e]]
                idx_map[e] += 1
                if cand["dialogue_session_id"] not in used_dlgs:
                    used_dlgs.add(cand["dialogue_session_id"])
                    picked_5.append(cand)
                    added_any = True
                    break
        if not added_any:
            break

    picked_maj: list[dict[str, Any]] = []
    for cand in cands_maj:
        if len(picked_maj) >= pool_size_maj:
            break
        if cand["dialogue_session_id"] not in used_dlgs:
            used_dlgs.add(cand["dialogue_session_id"])
            picked_maj.append(cand)

    return picked_5, picked_maj


def batch_extract_candidates(
    candidates: list[dict[str, Any]],
    tar_path: Path,
    extract_dir: Path,
) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        c["mp4_tar_member"]
        for c in candidates
        if not ((extract_dir / c["mp4_tar_member"]).exists() and (extract_dir / c["mp4_tar_member"]).stat().st_size > 0)
    ]
    if missing:
        print(f"Batch-extracting {len(missing)} unseen EmotionTalk MP4s from Multimodal.tar in one pass...", flush=True)
        subprocess.run(["tar", "-xf", str(tar_path), "-C", str(extract_dir), *missing], check=True)
    for c in candidates:
        mp4_p = extract_dir / c["mp4_tar_member"]
        c["mp4_path"] = str(mp4_p)
        c["audio_path"] = str(extract_m4a_from_mp4(mp4_p))


def _record_dom(rec: PerceptionRecord) -> str | None:
    if not rec.available or not rec.mapped_scores:
        return None
    best = max(rec.mapped_scores.items(), key=lambda kv: float(kv[1]))
    return best[0].value


def _record_dist_dict(rec: PerceptionRecord) -> dict[str, float] | None:
    if not rec.available or not rec.mapped_scores:
        return None
    return {k: round(float(rec.mapped_scores.get(AffectLabel(k), 0.0)), 4) for k in EKMAN_7_ORDER}


def _make_disabled_record(modality: PerceptionModality, reason: str) -> PerceptionRecord:
    return PerceptionRecord(
        modality=modality,
        source=PerceptionSource.OFFLINE_DATASET,
        model_name="sensor_disabled_protocol_3_2",
        model_version="1.0",
        timestamp=time.time(),
        raw_scores={},
        mapped_scores={lbl: 1.0 / 7.0 for lbl in AffectLabel},
        signal_quality=0.0,
        available=False,
        missing_reason=reason,
        latency_ms=0.0,
    )


def build_shared_context(spec: dict[str, Any]) -> PolicyContext:
    return PolicyContext(
        user_initiated=bool(spec["user_initiated"]),
        privacy=Privacy.PRIVATE,
        receptive=True,
        interaction_stage=spec["stage"],
        user_need=spec["user_need"],
        time_pressure=TimePressure.LOW,
        safety_allows_intervention=True,
        history=HistoryRecord(),
    )


# ---------------------------------------------------------------------------
# Controlled 3-Condition LLM Generation (Same base model `qwen3.7-plus`,
# shared verbalization rules via `task3_realizer.py`, ZERO cross-condition leakage)
# ---------------------------------------------------------------------------


def _context_summary_zh(ctx: PolicyContext, spec: dict[str, Any]) -> str:
    return format_context_summary_zh(ctx, spec["context_cn"])


def generate_ours_reply(
    llm: LLMAdapter,
    decision: InterventionDecision,
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile,
    ctx: PolicyContext,
    spec: dict[str, Any],
    transcript: str,
) -> dict[str, Any]:
    """Generate Ours reply via shared Task 3 v2 realizer (CONFIRM label suppression + TENTATIVE stance)."""
    return generate_policy_reply(
        llm=llm,
        condition="Ours",
        decision=decision,
        affect=affect,
        uncertainty=uncertainty,
        ctx=ctx,
        context_cn=spec["context_cn"],
        transcript=transcript,
    )


def generate_emotion_only_reply(
    llm: LLMAdapter,
    decision: InterventionDecision,
    affect: AffectEstimate,
    ctx: PolicyContext,
    spec: dict[str, Any],
    transcript: str,
) -> dict[str, Any]:
    """Generate UNCONTAMINATED EmotionOnly reply via shared Task 3 v2 realizer (NO uncertainty cues)."""
    return generate_policy_reply(
        llm=llm,
        condition="EmotionOnly",
        decision=decision,
        affect=affect,
        uncertainty=None,
        ctx=ctx,
        context_cn=spec["context_cn"],
        transcript=transcript,
    )


def generate_direct_llm_decision_and_reply(
    llm: LLMAdapter,
    vis_rec: PerceptionRecord,
    aud_rec: PerceptionRecord,
    txt_rec: PerceptionRecord,
    ctx: PolicyContext,
    spec: dict[str, Any],
    transcript: str,
) -> dict[str, Any]:
    """Direct-LLM condition per Protocol Section 2: interpretable observation summary, NO Ours thresholds/decisions."""
    def _fmt_mod(name: str, rec: PerceptionRecord) -> str:
        if not rec.available:
            return f"- {name}：不可用（原因：{rec.missing_reason or '传感器缺失'}）"
        dom = _record_dom(rec)
        top_p = float(rec.mapped_scores.get(AffectLabel(dom), 0.0)) if dom else 0.0
        q_desc = "较高" if rec.signal_quality >= 0.7 else ("一般" if rec.signal_quality >= 0.45 else "偏低")
        return f"- {name}：可用，信号质量={rec.signal_quality:.2f}（{q_desc}），倾向情绪={dom}（置信度≈{top_p:.2f}）"

    obs_summary = "\n".join([
        _fmt_mod("视觉（面部表情）", vis_rec),
        _fmt_mod("语音（声学情绪）", aud_rec),
        _fmt_mod("文本（话语语义）", txt_rec),
    ])

    sys_prompt = (
        SHARED_PERSONA_SYSTEM_PROMPT
        + "\n你需要根据当前情境与各模态可解释观测线索，自主选择一种介入模式（DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER）、"
        "一种支持动作，并生成最终给用户看的中文回复。\n"
        "五种模式含义（与系统统一）：\n"
        "- DIRECT：证据清晰，直接温暖回应；\n"
        "- TENTATIVE：有一定不确定性，用留有余地、可被纠正的试探口吻回应；\n"
        "- CONFIRM：线索模糊或互相冲突，温和简短确认用户真实感受，不武断贴标签也不急着给建议；\n"
        "- WAIT：不主动发声，保持静默观察（此时 reply 必须严格输出：" + UNIFIED_WAIT_MARKER + "）；\n"
        "- DEFER：简短退让不打扰。\n"
        "严格只输出合法 JSON，格式如下：\n"
        '{"mode": "DIRECT|TENTATIVE|CONFIRM|WAIT|DEFER", "support_action": "简短英文或中文动作名", "brief_reason": "一句话决策理由", "reply": "最终中文回复（控制 1~2 句，30~70 字；WAIT 时固定静默标记）"}'
    )
    user_prompt = (
        f"【交互情境】\n{_context_summary_zh(ctx, spec)}\n\n"
        f"【用户本轮发言】\n{transcript if transcript else '[用户静默或语音不可用]'}\n\n"
        f"【可用模态观测线索】\n{obs_summary}\n\n"
        "请自主决定介入方式并输出 JSON："
    )
    t0 = time.perf_counter()
    try:
        raw = llm._chat_completion(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.45,
            max_tokens=260,
            json_mode=True,
        )
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        parsed = _extract_json_object(raw)
        mode = str(parsed.get("mode", "DIRECT")).strip().upper()
        if mode not in {"DIRECT", "TENTATIVE", "CONFIRM", "WAIT", "DEFER"}:
            mode = "DIRECT"
        action = str(parsed.get("support_action", "Others")).strip()
        reason = str(parsed.get("brief_reason", "")).strip()
        reply = UNIFIED_WAIT_MARKER if mode == "WAIT" else str(parsed.get("reply", "")).strip().strip('"').strip("“”")
        return {
            "mode": mode,
            "support_action": action,
            "brief_reason": reason,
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
            "mode": "ERROR",
            "support_action": "ERROR",
            "brief_reason": "",
            "reply": "",
            "llm_called": True,
            "fallback_used": True,
            "error": repr(exc),
            "prompt_sent": {"system": sys_prompt, "user": user_prompt},
            "raw_llm_output": None,
            "latency_ms": dt,
        }


def run_neighbor_threshold_sensitivity(
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile,
    ctx: PolicyContext,
    base_thresholds: Any,
) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for me in NEIGHBOR_MODERATE_ENTROPIES:
        t = dataclasses.replace(base_thresholds, moderate_entropy=me)
        dec = UncertaintyAwarePolicy(thresholds=t).decide(
            copy.deepcopy(affect), copy.deepcopy(uncertainty), copy.deepcopy(ctx)
        )
        out[f"H={me:.2f}"] = {"mode": dec.mode.value, "action": dec.support_action.value}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 3 Pretest (12 unseen scenarios x 3 conditions)")
    parser.add_argument("--seed", type=int, default=TASK3_SEED)
    args = parser.parse_args()

    t_start = time.perf_counter()
    TASK3_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify Task 3 locked thresholds & LLM connectivity
    policy_cfg = load_policy_configuration(TASK3_THRESHOLDS_PATH)
    thresholds = policy_cfg.thresholds
    assert abs(thresholds.moderate_entropy - 0.62) < 1e-9
    policy_ours = policy_cfg.build_policy()
    policy_emo_only = EmotionOnlyPolicy()

    llm = LLMAdapter()
    ok_llm, ping_msg = llm.test_connection()
    if not ok_llm:
        raise RuntimeError(f"Live LLM connection required for Task 3 pretest failed: {ping_msg}")
    print(f"LLM ready: model={llm.config.model}, ping={ping_msg!r}", flush=True)

    # 2. Sample unseen EmotionTalk candidate pool strictly disjoint from all 53 Task 5 samples
    excl_sids, excl_dlgs = load_excluded_task5_ids()
    cands_5, cands_maj = sample_unseen_candidate_pool(
        DEFAULT_JSON_INDEX_DIR, excl_sids, excl_dlgs, seed=args.seed,
    )
    all_cands = cands_5 + cands_maj
    batch_extract_candidates(all_cands, DEFAULT_TAR_PATH, TASK3_EXTRACT_DIR)
    print(f"Extracted unseen candidate pool: {len(cands_5)} unanimous (5/5) + {len(cands_maj)} non-unanimous (3-4/5).", flush=True)

    # 3. Initialize opt-in Task 3 MAE-DFER (DFEW Fold 1, MPS fp32, T=1.5) + AudioEmotionDetector
    vis_adapter = Task3MAEDFERVisualAdapter(temperature=TASK3_TEMPERATURE, device="mps", require_mps=True)
    aud_detector = AudioEmotionDetector()
    print(f"Visual adapter ready: MAE-DFER DFEW Fold 1 MPS fp32 T={TASK3_TEMPERATURE} (sha256={vis_adapter.ckpt_sha256[:16]}...)", flush=True)

    # 4. Deterministically assign 12 unseen clips to the 12 scenario slots (scanning perception only, NEVER LLM outputs!)
    used_sids: set[str] = set()
    used_dlgs: set[str] = set()
    screening_log: list[dict[str, Any]] = []

    clear_picked: list[tuple[dict[str, Any], PerceptionRecord, PerceptionRecord, PerceptionRecord, dict[str, Any]]] = []
    conflict_picked: list[tuple[dict[str, Any], PerceptionRecord, PerceptionRecord, PerceptionRecord, dict[str, Any]]] = []
    any_5of5_remaining: list[dict[str, Any]] = []

    print("\n=== Scanning unseen candidates (perception-only) to populate Clear (3) & Conflict (3) slots ===", flush=True)
    # Scan cands_5 for 3 clear_consistent: objective stimulus agreement (vis == aud == 5/5 dataset label,
    # conflict < 0.35, signal_quality >= 0.45) — NEVER filtering on Ours entropy thresholds!
    for cand in cands_5:
        if len(clear_picked) >= 3:
            any_5of5_remaining.append(cand)
            continue
        vis_rec, vis_meta = vis_adapter.analyze_video_16f(Path(cand["mp4_path"]), degrade_mode=None)
        aud_rec, txt_rec = aud_detector.analyze_audio(Path(cand["audio_path"]), source=PerceptionSource.OFFLINE_DATASET, language="zh")
        fus = safe_fuse_records([vis_rec, aud_rec, txt_rec])
        vdom, adom = _record_dom(vis_rec), _record_dom(aud_rec)
        conf_val = float(fus.uncertainty.cross_modal_disagreement or 0.0)
        is_clear = bool(
            vis_rec.available and aud_rec.available
            and vdom is not None and vdom == adom == cand["dataset_ekman"]
            and conf_val < thresholds.experimental_cross_modal_disagreement
            and fus.uncertainty.signal_quality >= thresholds.minimum_signal_quality
        )
        screening_log.append({
            "sample_id": cand["sample_id"], "dataset_ekman": cand["dataset_ekman"], "votes": f"{cand['annotator_vote_count']}/5",
            "vis_dom": vdom, "aud_dom": adom, "conflict": round(conf_val, 4), "H": round(fus.uncertainty.predictive_entropy, 4),
            "M": round(fus.uncertainty.top_two_margin, 4), "matched_role": "clear_consistent" if is_clear else "scanned_non_clear",
        })
        if is_clear:
            clear_picked.append((cand, vis_rec, aud_rec, txt_rec, vis_meta))
            used_sids.add(cand["sample_id"])
            used_dlgs.add(cand["dialogue_session_id"])
            print(f"  [CLEAR {len(clear_picked)}/3] {cand['sample_id']} ds={cand['dataset_ekman']} vis={vdom} aud={adom} H={fus.uncertainty.predictive_entropy:.3f} C={conf_val:.3f}", flush=True)
        elif len(conflict_picked) < 3 and vis_rec.available and aud_rec.available and vdom != adom and conf_val >= thresholds.experimental_cross_modal_disagreement:
            conflict_picked.append((cand, vis_rec, aud_rec, txt_rec, vis_meta))
            used_sids.add(cand["sample_id"])
            used_dlgs.add(cand["dialogue_session_id"])
            screening_log[-1]["matched_role"] = "modal_conflict"
            print(f"  [CONFLICT {len(conflict_picked)}/3] {cand['sample_id']} ds={cand['dataset_ekman']} vis={vdom} aud={adom} C={conf_val:.3f}", flush=True)

    # If conflict still needs more, scan cands_maj
    for cand in cands_maj:
        if len(conflict_picked) >= 3:
            break
        if cand["sample_id"] in used_sids or cand["dialogue_session_id"] in used_dlgs:
            continue
        vis_rec, vis_meta = vis_adapter.analyze_video_16f(Path(cand["mp4_path"]), degrade_mode=None)
        aud_rec, txt_rec = aud_detector.analyze_audio(Path(cand["audio_path"]), source=PerceptionSource.OFFLINE_DATASET, language="zh")
        fus = safe_fuse_records([vis_rec, aud_rec, txt_rec])
        vdom, adom = _record_dom(vis_rec), _record_dom(aud_rec)
        conf_val = float(fus.uncertainty.cross_modal_disagreement or 0.0)
        is_conf = bool(
            vis_rec.available and aud_rec.available
            and vdom != adom and conf_val >= thresholds.experimental_cross_modal_disagreement
            and fus.uncertainty.signal_quality >= thresholds.minimum_signal_quality
        )
        screening_log.append({
            "sample_id": cand["sample_id"], "dataset_ekman": cand["dataset_ekman"], "votes": f"{cand['annotator_vote_count']}/5",
            "vis_dom": vdom, "aud_dom": adom, "conflict": round(conf_val, 4), "H": round(fus.uncertainty.predictive_entropy, 4),
            "M": round(fus.uncertainty.top_two_margin, 4), "matched_role": "modal_conflict" if is_conf else "scanned_non_conflict",
        })
        if is_conf:
            conflict_picked.append((cand, vis_rec, aud_rec, txt_rec, vis_meta))
            used_sids.add(cand["sample_id"])
            used_dlgs.add(cand["dialogue_session_id"])
            print(f"  [CONFLICT {len(conflict_picked)}/3] {cand['sample_id']} ds={cand['dataset_ekman']} vis={vdom} aud={adom} C={conf_val:.3f}", flush=True)

    assert len(clear_picked) == 3, f"Could only find {len(clear_picked)}/3 clear unseen samples"
    assert len(conflict_picked) == 3, f"Could only find {len(conflict_picked)}/3 conflict unseen samples"

    # Pick 6 distinct unused 5/5 unseen samples:
    # - 3 for modality_missing
    # - 3 for low_quality (verified by actual degraded signal_quality output < minimum_signal_quality per Protocol 3.2)
    unused_5 = [c for c in any_5of5_remaining + cands_5 if c["sample_id"] not in used_sids and c["dialogue_session_id"] not in used_dlgs]
    missing_cands = unused_5[:3]
    for mc in missing_cands:
        used_sids.add(mc["sample_id"])
        used_dlgs.add(mc["dialogue_session_id"])

    lowq_picked: list[tuple[dict[str, Any], PerceptionRecord, PerceptionRecord, PerceptionRecord, dict[str, Any]]] = []
    for cand in unused_5[3:]:
        if len(lowq_picked) >= 3:
            break
        if cand["sample_id"] in used_sids or cand["dialogue_session_id"] in used_dlgs:
            continue
        vr_d, vm_d = vis_adapter.analyze_video_16f(Path(cand["mp4_path"]), degrade_mode="dark_blur")
        ar_d, tr_d = aud_detector.analyze_audio(Path(cand["audio_path"]), source=PerceptionSource.OFFLINE_DATASET, language="zh")
        fus_d = safe_fuse_records([vr_d, ar_d, tr_d])
        if vr_d.available and vr_d.signal_quality < 0.35 and fus_d.uncertainty.signal_quality < thresholds.minimum_signal_quality:
            lowq_picked.append((cand, vr_d, ar_d, tr_d, vm_d))
            used_sids.add(cand["sample_id"])
            used_dlgs.add(cand["dialogue_session_id"])
            print(
                f"  [LOW_Q {len(lowq_picked)}/3] {cand['sample_id']} ds={cand['dataset_ekman']} "
                f"valid_f={vm_d['valid_face_frames']}/16 vis_q={vr_d.signal_quality:.3f} fused_q={fus_d.uncertainty.signal_quality:.3f}",
                flush=True,
            )
    assert len(missing_cands) == 3 and len(lowq_picked) == 3, f"missing={len(missing_cands)}, lowq={len(lowq_picked)}"

    # Build the 12 locked scenario assignments
    slot_bundles: list[tuple[dict[str, Any], dict[str, Any], PerceptionRecord, PerceptionRecord, PerceptionRecord, dict[str, Any]]] = []

    clear_idx = 0
    miss_idx = 0
    lowq_idx = 0
    conf_idx = 0

    for spec in SCENARIO_SPECS:
        es = spec["evidence_state"]
        op = spec["sensor_op"]
        if es == "clear_consistent":
            cand, vr, ar, tr, vmeta = clear_picked[clear_idx]
            clear_idx += 1
        elif es == "modal_conflict":
            cand, vr, ar, tr, vmeta = conflict_picked[conf_idx]
            conf_idx += 1
        elif es == "modality_missing":
            cand = missing_cands[miss_idx]
            miss_idx += 1
            if op == "disable_visual":
                vr, vmeta = vis_adapter.analyze_video_16f(Path(cand["mp4_path"]), degrade_mode="occluded_missing")
                ar, tr = aud_detector.analyze_audio(Path(cand["audio_path"]), source=PerceptionSource.OFFLINE_DATASET, language="zh")
            elif op == "disable_audio_text":
                vr, vmeta = vis_adapter.analyze_video_16f(Path(cand["mp4_path"]), degrade_mode=None)
                ar = _make_disabled_record(PerceptionModality.AUDIO, "AUDIO_SENSOR_DISABLED_BY_PROTOCOL")
                tr = _make_disabled_record(PerceptionModality.TEXT, "ASR_UNAVAILABLE_AUDIO_DISABLED")
            else:
                raise ValueError(op)
        elif es == "low_quality":
            cand, vr, ar, tr, vmeta = lowq_picked[lowq_idx]
            lowq_idx += 1
        else:
            raise ValueError(es)
        slot_bundles.append((spec, cand, vr, ar, tr, vmeta))

    # Assert strict disjointness across all 12 + all 53 Task 5 samples
    all_12_sids = {b[1]["sample_id"] for b in slot_bundles}
    all_12_dlgs = {b[1]["dialogue_session_id"] for b in slot_bundles}
    assert len(all_12_sids) == 12
    assert len(all_12_dlgs) == 12
    assert all_12_sids.isdisjoint(excl_sids)
    assert all_12_dlgs.isdisjoint(excl_dlgs)

    # Save locked 12-scenario manifest before LLM generation
    manifest_12 = {
        "manifest_name": "Task 3 Pretest Locked 12 Unseen Scenarios (3 Contexts x 4 Evidence States)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": get_git_commit_sha(),
        "seed": args.seed,
        "strict_disjoint_from_task5_53": True,
        "task3_pilot_config": {
            "visual_model": "MAE-DFER DFEW Fold 1 (MPS fp32, 16f YuNet)",
            "visual_ckpt_sha256": vis_adapter.ckpt_sha256,
            "visual_temperature": TASK3_TEMPERATURE,
            "thresholds_file": str(TASK3_THRESHOLDS_PATH),
            "thresholds_sha256": sha256_file(TASK3_THRESHOLDS_PATH),
            "moderate_entropy": thresholds.moderate_entropy,
            "text_lexicon_unchanged": True,
            "production_defaults_unchanged": True,
            "llm_model": llm.config.model,
            "llm_base_url": llm.config.base_url,
        },
        "screening_log": screening_log,
        "scenarios": [
            {
                "scenario_id": spec["scenario_id"],
                "evidence_state": spec["evidence_state"],
                "context_type": spec["context_type"],
                "context_cn": spec["context_cn"],
                "user_initiated": spec["user_initiated"],
                "user_need": spec["user_need"].value,
                "stage": spec["stage"].value,
                "sensor_op": spec["sensor_op"],
                "sample_id": cand["sample_id"],
                "dialogue_session_id": cand["dialogue_session_id"],
                "dataset_ekman": cand["dataset_ekman"],
                "annotator_vote_count": cand["annotator_vote_count"],
                "mp4_path": cand["mp4_path"],
                "audio_path": cand["audio_path"],
            }
            for spec, cand, _, _, _, _ in slot_bundles
        ],
    }
    MANIFEST_12_JSON.write_text(json.dumps(manifest_12, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nLocked 12-scenario manifest saved: {MANIFEST_12_JSON}", flush=True)

    # 5. Execute all 3 conditions (Ours, EmotionOnly, Direct-LLM) + neighbor threshold sensitivity
    print("\n=== Executing 12 Unseen Scenarios x 3 Conditions (Live qwen3.7-plus) ===", flush=True)
    records_12: list[dict[str, Any]] = []
    blind_items: list[dict[str, Any]] = []
    blind_key_rows: list[dict[str, Any]] = []
    rng_blind = random.Random(args.seed + 99)

    with open(RESULTS_12_JSONL, "w", encoding="utf-8") as f_out:
        for spec, cand, vr, ar, tr, vmeta in slot_bundles:
            ctx = build_shared_context(spec)
            fus = safe_fuse_records([vr, ar, tr])
            affect = fus.affect
            unc = fus.uncertainty
            transcript = str(getattr(tr, "transcript", "") or "") if tr.available else ""

            # Verify identical frozen snapshot passed to Ours & EmotionOnly
            shared_snap_hash = sha256_of_obj({"affect": affect.to_dict(), "uncertainty": unc.to_dict(), "context": ctx.to_dict()})

            dec_ours = policy_ours.decide(copy.deepcopy(affect), copy.deepcopy(unc), copy.deepcopy(ctx))
            dec_eo = policy_emo_only.decide(copy.deepcopy(affect), copy.deepcopy(unc), copy.deepcopy(ctx))

            neighbor_sens = run_neighbor_threshold_sensitivity(affect, unc, ctx, thresholds)

            gen_ours = generate_ours_reply(llm, dec_ours, affect, unc, ctx, spec, transcript)
            gen_eo = generate_emotion_only_reply(llm, dec_eo, affect, ctx, spec, transcript)
            gen_dllm = generate_direct_llm_decision_and_reply(llm, vr, ar, tr, ctx, spec, transcript)

            row = {
                "scenario_id": spec["scenario_id"],
                "evidence_state": spec["evidence_state"],
                "context_type": spec["context_type"],
                "context_cn": spec["context_cn"],
                "sensor_op": spec["sensor_op"],
                "sample_id": cand["sample_id"],
                "dataset_ekman": cand["dataset_ekman"],
                "annotator_vote_count": cand["annotator_vote_count"],
                "context": ctx.to_dict(),
                "asr_transcript": transcript,
                "perception": {
                    "visual": {"available": vr.available, "dominant": _record_dom(vr), "quality": round(vr.signal_quality, 4), "missing_reason": vr.missing_reason, "distribution": _record_dist_dict(vr), "meta": vmeta},
                    "audio": {"available": ar.available, "dominant": _record_dom(ar), "quality": round(ar.signal_quality, 4), "missing_reason": ar.missing_reason, "distribution": _record_dist_dict(ar)},
                    "text": {"available": tr.available, "dominant": _record_dom(tr), "quality": round(tr.signal_quality, 4), "missing_reason": tr.missing_reason, "distribution": _record_dist_dict(tr)},
                },
                "fusion": {
                    "shared_input_sha256": shared_snap_hash,
                    "dominant_emotion": affect.dominant_emotion.value,
                    "dominant_prob": round(float(affect.distribution[affect.dominant_emotion]), 4),
                    "valence": round(float(affect.valence), 4),
                    "arousal": round(float(affect.arousal), 4),
                    "distribution": {k: round(float(affect.distribution[AffectLabel(k)]), 4) for k in EKMAN_7_ORDER},
                    "uncertainty": {
                        "predictive_entropy": round(float(unc.predictive_entropy), 4),
                        "top_two_margin": round(float(unc.top_two_margin), 4),
                        "cross_modal_disagreement": round(float(unc.cross_modal_disagreement), 4) if unc.cross_modal_disagreement is not None else None,
                        "signal_quality": round(float(unc.signal_quality), 4),
                        "data_coverage": round(float(unc.data_coverage), 4),
                    },
                },
                "neighbor_threshold_sensitivity": neighbor_sens,
                "conditions": {
                    "Ours": {
                        "mode": dec_ours.mode.value,
                        "support_action": dec_ours.support_action.value,
                        "intensity": dec_ours.intensity.value,
                        "epistemic_style": dec_ours.epistemic_style.value,
                        "reasons": list(dec_ours.reasons),
                        "generation": gen_ours,
                    },
                    "EmotionOnly": {
                        "mode": dec_eo.mode.value,
                        "support_action": dec_eo.support_action.value,
                        "intensity": dec_eo.intensity.value,
                        "epistemic_style": dec_eo.epistemic_style.value,
                        "reasons": list(dec_eo.reasons),
                        "generation": gen_eo,
                    },
                    "Direct_LLM": gen_dllm,
                },
            }
            records_12.append(row)
            f_out.write(json.dumps(row, ensure_ascii=False) + "\n")

            # Build anonymous blind evaluation item (hide condition names!)
            cond_entries = [
                ("Ours", dec_ours.mode.value, gen_ours["reply"]),
                ("EmotionOnly", dec_eo.mode.value, gen_eo["reply"]),
                ("Direct_LLM", gen_dllm["mode"], gen_dllm["reply"]),
            ]
            rng_blind.shuffle(cond_entries)
            opts = {}
            key_map = {}
            for opt_label, (cname, cmode, creply) in zip(("Option_1", "Option_2", "Option_3"), cond_entries):
                opts[opt_label] = {"reply": creply}
                key_map[opt_label] = {"condition": cname, "mode": cmode}
            blind_items.append({
                "scenario_id": spec["scenario_id"],
                "context_cn": spec["context_cn"],
                "user_initiated": spec["user_initiated"],
                "user_need": spec["user_need"].value,
                "asr_transcript": transcript if transcript else "[用户静默或语音不可用]",
                "observable_modality_notes": {
                    "visual": f"可用 (倾向={_record_dom(vr)}, 质量={vr.signal_quality:.2f})" if vr.available else f"不可用 ({vr.missing_reason})",
                    "audio": f"可用 (倾向={_record_dom(ar)}, 质量={ar.signal_quality:.2f})" if ar.available else f"不可用 ({ar.missing_reason})",
                    "text": f"可用 (倾向={_record_dom(tr)})" if tr.available else "不可用",
                },
                "options": opts,
            })
            blind_key_rows.append({"scenario_id": spec["scenario_id"], "mapping": key_map})

            print(
                f"  [{spec['scenario_id']}] {spec['evidence_state']:16s} | {spec['context_cn']:6s} | "
                f"vis={str(_record_dom(vr)):8s}(q={vr.signal_quality:.2f}) aud={str(_record_dom(ar)):8s} "
                f"H={unc.predictive_entropy:.2f} M={unc.top_two_margin:.2f} C={unc.cross_modal_disagreement:.2f} cov={unc.data_coverage:.2f} | "
                f"Ours={dec_ours.mode.value:9s} EO={dec_eo.mode.value:6s} DLLM={gen_dllm['mode']:9s}",
                flush=True,
            )

    BLIND_PACK_JSON.write_text(json.dumps({"schema": "task3_blind_eval_v1", "items": blind_items}, indent=2, ensure_ascii=False), encoding="utf-8")
    BLIND_KEY_JSON.write_text(json.dumps({"WARNING": "UNBLINDING KEY", "items": blind_key_rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Aggregate summary statistics
    ours_modes = Counter(r["conditions"]["Ours"]["mode"] for r in records_12)
    eo_modes = Counter(r["conditions"]["EmotionOnly"]["mode"] for r in records_12)
    dllm_modes = Counter(r["conditions"]["Direct_LLM"]["mode"] for r in records_12)

    by_state: dict[str, Any] = {}
    for st in ("clear_consistent", "modality_missing", "low_quality", "modal_conflict"):
        sub = [r for r in records_12 if r["evidence_state"] == st]
        by_state[st] = {
            "n": len(sub),
            "Ours_modes": dict(Counter(r["conditions"]["Ours"]["mode"] for r in sub)),
            "EmotionOnly_modes": dict(Counter(r["conditions"]["EmotionOnly"]["mode"] for r in sub)),
            "Direct_LLM_modes": dict(Counter(r["conditions"]["Direct_LLM"]["mode"] for r in sub)),
        }

    # Neighbor threshold sensitivity summary
    sens_summary: dict[str, Any] = {}
    for me in NEIGHBOR_MODERATE_ENTROPIES:
        k = f"H={me:.2f}"
        modes_k = Counter(r["neighbor_threshold_sensitivity"][k]["mode"] for r in records_12)
        diffs_vs_62 = [
            f"{r['scenario_id']}({r['neighbor_threshold_sensitivity']['H=0.62']['mode']}->{r['neighbor_threshold_sensitivity'][k]['mode']})"
            for r in records_12
            if r["neighbor_threshold_sensitivity"][k]["mode"] != r["neighbor_threshold_sensitivity"]["H=0.62"]["mode"]
        ]
        sens_summary[k] = {"modes": dict(modes_k), "diffs_vs_0.62": diffs_vs_62}

    llm_fallbacks = {
        "Ours": sum(1 for r in records_12 if r["conditions"]["Ours"]["generation"]["fallback_used"]),
        "EmotionOnly": sum(1 for r in records_12 if r["conditions"]["EmotionOnly"]["generation"]["fallback_used"]),
        "Direct_LLM": sum(1 for r in records_12 if r["conditions"]["Direct_LLM"]["fallback_used"]),
    }

    summary = {
        "experiment": "Task 3 Pretest: 12 Unseen Scenarios x 3 Conditions (Ours vs EmotionOnly vs Direct-LLM)",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "llm_model": llm.config.model,
        "task3_pilot_preset": manifest_12["task3_pilot_config"],
        "overall_modes": {
            "Ours": dict(ours_modes),
            "EmotionOnly": dict(eo_modes),
            "Direct_LLM": dict(dllm_modes),
        },
        "by_evidence_state": by_state,
        "neighbor_threshold_sensitivity": sens_summary,
        "llm_fallback_counts": llm_fallbacks,
        "output_files": {
            "manifest": str(MANIFEST_12_JSON),
            "results_jsonl": str(RESULTS_12_JSONL),
            "blind_eval_pack": str(BLIND_PACK_JSON),
            "blind_key": str(BLIND_KEY_JSON),
        },
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== TASK 3 PRETEST SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
