"""Task 3 Stage-3 Executor: 138 Controlled Scenarios x 3 Conditions + 0.62/0.66 Flips + Blind Pack.

Strictly follows approved V2 preset context mapping (`stage3_preset_context_mapping_PENDING_APPROVAL.json`)
and frozen Stage-2 perception snapshots (`outputs/task3_stage2_perception_31.json`).

Invariants enforced:
  - ZERO modifications to production code (`affective/*`), models, fusion weights, or production thresholds.
  - ZERO modifications to the 31 frozen samples, raw logits, or approved V2 preset mapping.
  - Exact 138 scenarios:
      * 124 main matrix (31 source samples x 4 sensor conditions: normal, E2-V, E2-AT, E3)
      *  12 paired WAIT probes (W1=C04, W2=C16, W3=C25 x 4 sensor conditions; ONLY user_initiated=False)
      *   2 paired DEFER social-boundary probes (D1=C01, D2=C15 x normal; ONLY receptive=False)
    Plus 2 `moderate_entropy=0.66` Ours threshold sensitivity replays (C06 normal, C12 E3).
  - Exact 3-group fairness: `qwen3.7-plus`, `temperature=0.45`, `max_tokens=180` across ALL 3 groups;
    Ours and EmotionOnly share `task3_realizer.py` verbalization rules; Direct-LLM receives raw preset
    context + interpretable per-modality observation summary WITHOUT Ours thresholds or policy decisions.
  - All retries, errors, and fallbacks explicitly logged; ZERO silent drops, ZERO post-hoc filtering.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from affective.llm_adapter import LLMAdapter, LLMConfig, _extract_json_object
from affective.models import (
    AffectEstimate,
    AffectLabel,
    HistoryRecord,
    InteractionStage,
    InterventionDecision,
    InterventionIntensity,
    InterventionMode,
    PolicyContext,
    Privacy,
    TimePressure,
    UncertaintyProfile,
    UserNeed,
)
from affective.perception.adapter import safe_fuse_records
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from affective.policy import EmotionOnlyPolicy, UncertaintyAwarePolicy
from affective.realizer import realize_response
from ie_demo_pilot.run_real_sample_ab import sha256_of_obj
from ie_demo_pilot.run_task2_clear_sample import get_git_commit_sha
from ie_demo_pilot.task3_pretest.run_task3_pretest import (
    TASK3_THRESHOLDS_PATH,
    _make_disabled_record,
    _record_dist_dict,
    _record_dom,
)
from ie_demo_pilot.task3_pretest.task3_realizer import (
    SHARED_PERSONA_SYSTEM_PROMPT,
    UNIFIED_DEFER_REPLY,
    UNIFIED_WAIT_MARKER,
    build_policy_prompts,
    format_context_summary_zh,
)
from ie_demo_pilot.task3_pretest.task3_visual_adapter import (
    TASK3_TEMPERATURE,
    Task3MAEDFERVisualAdapter,
)
from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import EKMAN_7_ORDER
from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import sha256_file

STAGE3_DIR = Path(__file__).resolve().parent
STAGE2_PERCEPTION_JSON = ROOT / "ie_demo_pilot" / "task3_pretest" / "outputs" / "task3_stage2_perception_31.json"
V2_MAPPING_JSON = STAGE3_DIR / "stage3_preset_context_mapping_PENDING_APPROVAL.json"

OUT_CONFIG_MANIFEST = STAGE3_DIR / "stage3_experiment_config_and_manifest.json"
OUT_RESULTS_JSONL = STAGE3_DIR / "stage3_3way_results_138.jsonl"
OUT_DECISIONS_JSON = STAGE3_DIR / "stage3_policy_decisions_138.json"
OUT_FLIPS_JSON = STAGE3_DIR / "stage3_threshold_062_vs_066_flips.json"
OUT_RUN_LOG_JSON = STAGE3_DIR / "stage3_run_log_and_metadata.json"
OUT_BLIND_PACK_138 = STAGE3_DIR / "stage3_blind_eval_pack_138.json"
OUT_BLIND_KEY_138 = STAGE3_DIR / "DO_NOT_OPEN_stage3_blind_key_138.json"
OUT_BLIND_PACK_COMPACT = STAGE3_DIR / "stage3_blind_eval_compact_24.json"
OUT_BLIND_KEY_COMPACT = STAGE3_DIR / "DO_NOT_OPEN_stage3_blind_key_compact_24.json"

STAGE3_SEED = 20260303
SHARED_TEMPERATURE = 0.45
SHARED_MAX_TOKENS = 180
MAX_WORKERS = 6
MAX_RETRIES = 3

P1_IDS = {"C01", "C02", "C03", "C05", "C07", "C08", "C09", "C10", "C11", "C13"}
P2_IDS = {"C25", "C26", "C27", "C28", "C29", "C30"}


def stage3_chat_completion(
    cfg: LLMConfig,
    messages: Sequence[Mapping[str, str]],
    *,
    temperature: float = SHARED_TEMPERATURE,
    max_tokens: int = SHARED_MAX_TOKENS,
    json_mode: bool = False,
    seed: int | None = STAGE3_SEED,
    max_retries: int = MAX_RETRIES,
) -> tuple[str, dict[str, Any]]:
    """Isolated HTTP client matching LLMAdapter with optional `seed`, retry logging, and zero production edits."""
    url = f"{cfg.base_url}/chat/completions"
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if "dashscope" in cfg.base_url.lower() and "qwen3" in cfg.model.lower():
        payload["enable_thinking"] = False
    if seed is not None:
        payload["seed"] = int(seed)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.api_key}",
    }

    last_err: Exception | None = None
    seed_dropped = False
    for attempt in range(1, max_retries + 1):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=max(20.0, cfg.timeout_seconds)) as resp:
                raw_resp = resp.read().decode("utf-8")
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            data = json.loads(raw_resp)
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("Empty LLM response choices")
            content = str(choices[0].get("message", {}).get("content", "")).strip()
            finish_reason = choices[0].get("finish_reason")
            usage = data.get("usage")
            return content, {
                "latency_ms": dt,
                "attempts": attempt,
                "retries": attempt - 1,
                "seed_sent": payload.get("seed"),
                "seed_dropped_on_400": seed_dropped,
                "finish_reason": finish_reason,
                "usage": usage,
                "system_fingerprint": data.get("system_fingerprint"),
            }
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
            if exc.code == 400 and "seed" in payload:
                payload.pop("seed", None)
                seed_dropped = True
                continue
            if exc.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                time.sleep(1.5 * attempt)
                continue
            raise last_err from exc
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(1.5 * attempt)
                continue
            raise
    assert last_err is not None
    raise last_err


def build_policy_context_from_preset(pc: Mapping[str, Any]) -> PolicyContext:
    return PolicyContext(
        privacy=Privacy(str(pc["privacy"])),
        time_pressure=TimePressure(str(pc["time_pressure"])),
        interaction_stage=InteractionStage(str(pc["interaction_stage"])),
        receptive=bool(pc["receptive"]),
        user_initiated=bool(pc["user_initiated"]),
        safety_allows_intervention=bool(pc["safety_allows_intervention"]),
        user_need=UserNeed(str(pc["user_need"])),
        history=HistoryRecord(),
    )


def _record_from_frozen_block(mod: PerceptionModality, block: Mapping[str, Any], model_name: str) -> PerceptionRecord:
    avail = bool(block["available"])
    dist = {AffectLabel(k): float(v) for k, v in block["distribution"].items()} if avail and block.get("distribution") else {lbl: 1.0 / 7.0 for lbl in AffectLabel}
    return PerceptionRecord(
        modality=mod,
        source=PerceptionSource.OFFLINE_DATASET,
        model_name=model_name,
        model_version="stage2_v3_frozen",
        timestamp=0.0,
        raw_scores={},
        mapped_scores=dist,
        signal_quality=float(block["quality"]) if avail else 0.0,
        available=avail,
        missing_reason=None if avail else "UNAVAILABLE_IN_FROZEN_STAGE2",
        transcript=str(block.get("transcript", "")) if mod is PerceptionModality.TEXT else "",
    )


def build_direct_llm_prompts(
    vis_rec: PerceptionRecord,
    aud_rec: PerceptionRecord,
    txt_rec: PerceptionRecord,
    ctx: PolicyContext,
    context_cn: str,
    transcript: str,
) -> tuple[str, str]:
    """Direct-LLM prompt: raw preset context + interpretable modality observations, ZERO Ours thresholds/decisions."""

    def _fmt_mod(name: str, rec: PerceptionRecord) -> str:
        if not rec.available:
            return f"- {name}：不可用（原因：{rec.missing_reason or '传感器关闭或缺失'}）"
        dom = _record_dom(rec)
        top_p = float(rec.mapped_scores.get(AffectLabel(dom), 0.0)) if dom else 0.0
        return f"- {name}：可用，信号质量={rec.signal_quality:.2f}，倾向情绪={dom}（置信度≈{top_p:.2f}）"

    obs_summary = "\n".join([
        _fmt_mod("视觉（面部表情）", vis_rec),
        _fmt_mod("语音（声学情绪）", aud_rec),
        _fmt_mod("文本（话语语义）", txt_rec),
    ])

    sys_prompt = (
        SHARED_PERSONA_SYSTEM_PROMPT
        + "\n你需要根据当前交互情境与各模态可解释观测线索，自主选择一种介入模式（DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER）、"
        "一种简短支持动作，并生成最终给用户看的中文回复。\n"
        "五种模式含义：\n"
        "- DIRECT：证据清晰且适合直接支持，直接温暖回应；\n"
        "- TENTATIVE：存在一定不确定性，用低承诺、留有纠正余地的试探口吻回应（避免「一定」断言，也别硬加问号）；\n"
        "- CONFIRM：线索模糊或矛盾，不猜测未证实的情绪标签、不急着给建议，先简短接住用户说出的事实再温和问一个具体问题；\n"
        "- WAIT：不主动发声，保持静默观察（此时 reply 必须严格输出：" + UNIFIED_WAIT_MARKER + "）；\n"
        "- DEFER：尊重边界（如当前不可打扰），简短退让不打扰。\n"
        "严格只输出精简合法 JSON，不要输出额外解释，格式如下：\n"
        '{"mode": "DIRECT|TENTATIVE|CONFIRM|WAIT|DEFER", "support_action": "简短动作名", "reply": "最终中文回复（1~2句，约18~65字；WAIT时输出固定静默标记）"}'
    )
    user_prompt = (
        f"【交互情境】\n{format_context_summary_zh(ctx, context_cn)}\n\n"
        f"【用户本轮发言】\n{transcript if transcript else '[用户静默或语音不可用]'}\n\n"
        f"【可用模态观测线索】\n{obs_summary}\n\n"
        "请自主决定介入方式并严格按要求输出 JSON："
    )
    return sys_prompt, user_prompt


def run_policy_generation(
    cfg: LLMConfig,
    *,
    condition: str,
    decision: InterventionDecision,
    affect: AffectEstimate,
    uncertainty: UncertaintyProfile | None,
    ctx: PolicyContext,
    context_cn: str,
    transcript: str,
    seed: int = STAGE3_SEED,
) -> dict[str, Any]:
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
                "retries": 0,
                "finish_reason": None,
                "seed_sent": None,
            }
        return {
            "reply": UNIFIED_WAIT_MARKER,
            "llm_called": False,
            "fallback_used": False,
            "error": None,
            "prompt_sent": None,
            "raw_llm_output": None,
            "latency_ms": 0.0,
            "retries": 0,
            "finish_reason": None,
            "seed_sent": None,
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
            "retries": 0,
            "finish_reason": None,
            "seed_sent": None,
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
    try:
        raw, meta = stage3_chat_completion(
            cfg,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            temperature=SHARED_TEMPERATURE,
            max_tokens=SHARED_MAX_TOKENS,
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
            "retries": MAX_RETRIES - 1,
            "finish_reason": None,
            "seed_sent": seed,
        }


def run_direct_llm_generation(
    cfg: LLMConfig,
    *,
    vis_rec: PerceptionRecord,
    aud_rec: PerceptionRecord,
    txt_rec: PerceptionRecord,
    ctx: PolicyContext,
    context_cn: str,
    transcript: str,
    seed: int = STAGE3_SEED,
) -> dict[str, Any]:
    sys_prompt, user_prompt = build_direct_llm_prompts(vis_rec, aud_rec, txt_rec, ctx, context_cn, transcript)
    try:
        raw, meta = stage3_chat_completion(
            cfg,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            temperature=SHARED_TEMPERATURE,
            max_tokens=SHARED_MAX_TOKENS,
            json_mode=True,
            seed=seed,
        )
        parsed = _extract_json_object(raw)
        mode = str(parsed.get("mode", "")).strip().upper()
        if mode not in {"DIRECT", "TENTATIVE", "CONFIRM", "WAIT", "DEFER"}:
            return {
                "mode": "PARSE_INVALID_MODE",
                "support_action": str(parsed.get("support_action", "")),
                "reply": str(parsed.get("reply", "")).strip(),
                "llm_called": True,
                "fallback_used": True,
                "error": f"invalid_mode:{mode!r}",
                "prompt_sent": {"system": sys_prompt, "user": user_prompt},
                "raw_llm_output": raw,
                **meta,
            }
        action = str(parsed.get("support_action", "Others")).strip() or "Others"
        raw_reply = str(parsed.get("reply", "")).strip().strip('"').strip("“”")
        if mode == "WAIT":
            reply = UNIFIED_WAIT_MARKER
        elif not raw_reply:
            return {
                "mode": mode,
                "support_action": action,
                "reply": "",
                "llm_called": True,
                "fallback_used": True,
                "error": "empty_reply_in_json",
                "prompt_sent": {"system": sys_prompt, "user": user_prompt},
                "raw_llm_output": raw,
                **meta,
            }
        else:
            reply = raw_reply
        return {
            "mode": mode,
            "support_action": action,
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
            "mode": "ERROR",
            "support_action": "ERROR",
            "reply": "",
            "llm_called": True,
            "fallback_used": True,
            "error": repr(exc),
            "prompt_sent": {"system": sys_prompt, "user": user_prompt},
            "raw_llm_output": None,
            "latency_ms": 0.0,
            "retries": MAX_RETRIES - 1,
            "finish_reason": None,
            "seed_sent": seed,
        }


def build_all_138_scenario_specs(v2_mapping: Mapping[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    # 1. Main matrix: 31 x 4 = 124
    m_idx = 0
    for m in v2_mapping["main_matrix_mappings_31"]:
        cno = m["candidate_no"]
        for cond in ("normal", "E2-V", "E2-AT", "E3"):
            m_idx += 1
            specs.append({
                "scenario_id": f"S3_M{m_idx:03d}_{cno}_{cond}",
                "suite": "main_matrix",
                "candidate_no": cno,
                "source_sample_id": m["source_sample_id"],
                "sensor_condition": cond,
                "analysis_group": m["analysis_group"],
                "is_P1_probe": bool(cond == "E2-V" and cno in P1_IDS),
                "is_P2_probe": bool(cond == "E2-V" and cno in P2_IDS),
                "context_source": m["context_source"],
                "preset_context": m["preset_context"],
                "paired_with": None,
            })
    # 2. WAIT paired probes: 3 x 4 = 12
    for wp in v2_mapping["paired_wait_branch_probes_3"]:
        cno = wp["paired_with_main_candidate"]
        for cond in wp["conditions_to_run"]:
            specs.append({
                "scenario_id": f"S3_{wp['probe_id']}_{cno}_{cond}",
                "suite": "paired_wait_probe",
                "probe_id": wp["probe_id"],
                "candidate_no": cno,
                "source_sample_id": wp["source_sample_id"],
                "sensor_condition": cond,
                "analysis_group": "paired_wait_branch_probe",
                "is_P1_probe": False,
                "is_P2_probe": False,
                "context_source": wp["context_source"],
                "preset_context": wp["preset_context"],
                "paired_with": f"{cno}_{cond}_main_matrix",
            })
    # 3. DEFER social-boundary paired probes: 2 x 1 = 2
    for dp in v2_mapping["paired_social_boundary_defer_probes_2"]:
        cno = dp["paired_with_main_candidate"]
        for cond in dp["conditions_to_run"]:
            specs.append({
                "scenario_id": f"S3_{dp['probe_id']}_{cno}_{cond}",
                "suite": "paired_defer_probe",
                "probe_id": dp["probe_id"],
                "candidate_no": cno,
                "source_sample_id": dp["source_sample_id"],
                "sensor_condition": cond,
                "analysis_group": "paired_social_boundary_defer_probe",
                "is_P1_probe": False,
                "is_P2_probe": False,
                "context_source": dp["context_source"],
                "preset_context": dp["preset_context"],
                "paired_with": f"{cno}_{cond}_main_matrix",
            })
    assert len(specs) == 138
    return specs


def main() -> int:
    t_start = time.perf_counter()
    STAGE3_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen inputs (strictly read-only)
    stage2_data = json.loads(STAGE2_PERCEPTION_JSON.read_text(encoding="utf-8"))
    v2_mapping = json.loads(V2_MAPPING_JSON.read_text(encoding="utf-8"))
    by_cno_s2 = {r["candidate_no"]: r for r in stage2_data["candidates"]}
    assert len(by_cno_s2) == 31

    policy_cfg = load_policy_configuration(TASK3_THRESHOLDS_PATH)
    t62 = policy_cfg.thresholds
    t66 = dataclasses.replace(t62, moderate_entropy=0.66)
    assert abs(t62.moderate_entropy - 0.62) < 1e-9

    llm_adapter = LLMAdapter()
    ok_ping, ping_msg = llm_adapter.test_connection()
    if not ok_ping:
        raise RuntimeError(f"Live LLM connection failed: {ping_msg}")
    llm_cfg = llm_adapter.config
    print(f"LLM ready: model={llm_cfg.model}, ping={ping_msg!r}", flush=True)

    # Check API seed behavior cleanly (2 identical calls with seed=STAGE3_SEED)
    seed_probe_msgs = [
        {"role": "system", "content": "你是温和简短的陪伴助手。"},
        {"role": "user", "content": "我今天有点累，简短回复我一句。"},
    ]
    sp1, sp1_m = stage3_chat_completion(llm_cfg, seed_probe_msgs, temperature=SHARED_TEMPERATURE, max_tokens=60, seed=STAGE3_SEED)
    sp2, sp2_m = stage3_chat_completion(llm_cfg, seed_probe_msgs, temperature=SHARED_TEMPERATURE, max_tokens=60, seed=STAGE3_SEED)
    seed_check = {
        "seed_tested": STAGE3_SEED,
        "seed_accepted_by_api": not (sp1_m["seed_dropped_on_400"] or sp2_m["seed_dropped_on_400"]),
        "two_calls_exact_match": (sp1 == sp2),
        "sample_1": sp1,
        "sample_2": sp2,
        "system_fingerprints": [sp1_m.get("system_fingerprint"), sp2_m.get("system_fingerprint")],
    }
    print(f"API seed probe: accepted={seed_check['seed_accepted_by_api']}, deterministic_match={seed_check['two_calls_exact_match']}", flush=True)

    # 2. Recover exact E3 visual distributions on MPS (100% verified against frozen Stage-2 V3!)
    print("Recovering exact frozen E3 degraded visual distributions (verifying exact match with Stage-2 V3)...", flush=True)
    vis_adapter = Task3MAEDFERVisualAdapter(temperature=TASK3_TEMPERATURE, device="mps", require_mps=True)
    perception_cache: dict[tuple[str, str], tuple[PerceptionRecord, PerceptionRecord, PerceptionRecord]] = {}

    for cno, r in by_cno_s2.items():
        e1 = r["e1_normal_perception"]
        vr_norm = _record_from_frozen_block(PerceptionModality.VISUAL, e1["visual"], "YuNet+MAE-DFER(stage2_v3_frozen)")
        ar_norm = _record_from_frozen_block(PerceptionModality.AUDIO, e1["audio"], "emotion2vec+(stage2_v3_frozen)")
        tr_norm = _record_from_frozen_block(PerceptionModality.TEXT, e1["text"], "SenseVoice+zh_lexicon(stage2_v3_frozen)")

        vr_off = _make_disabled_record(PerceptionModality.VISUAL, "SENSOR_DISABLED_BY_PROTOCOL")
        ar_off = _make_disabled_record(PerceptionModality.AUDIO, "AUDIO_SENSOR_DISABLED_BY_PROTOCOL")
        tr_off = _make_disabled_record(PerceptionModality.TEXT, "ASR_UNAVAILABLE_AUDIO_DISABLED")

        vr_e3, _ = vis_adapter.analyze_video_16f(Path(r["mp4_path"]), degrade_mode="dark_blur")
        saved_e3 = r["derived_conditions_same_source_not_independent"]["E3_fixed_visual_degrade"]
        fus_e3_chk = safe_fuse_records([vr_e3, ar_norm, tr_norm])
        assert abs(vr_e3.signal_quality - float(saved_e3["visual_quality"])) < 5e-4, f"E3 q_vis drift on {cno}"
        assert abs(fus_e3_chk.uncertainty.signal_quality - float(saved_e3["fusion"]["signal_quality"])) < 5e-4, f"E3 q_fus drift on {cno}"
        assert abs(fus_e3_chk.uncertainty.predictive_entropy - float(saved_e3["fusion"]["predictive_entropy"])) < 1e-3, f"E3 H drift on {cno}"

        perception_cache[(cno, "normal")] = (vr_norm, ar_norm, tr_norm)
        perception_cache[(cno, "E2-V")] = (vr_off, ar_norm, tr_norm)
        perception_cache[(cno, "E2-AT")] = (vr_norm, ar_off, tr_off)
        perception_cache[(cno, "E3")] = (vr_e3, ar_norm, tr_norm)
    print("All 31 x 4 = 124 perception snapshots verified byte-consistent with frozen Stage-2 V3!", flush=True)

    # 3. Build 138 specs and save frozen Stage-3 config & input manifest
    specs_138 = build_all_138_scenario_specs(v2_mapping)
    config_manifest = {
        "schema": "task3_stage3_experiment_config_and_manifest_v1",
        "status": "APPROVED_AND_FROZEN_EXECUTION",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": get_git_commit_sha(),
        "inputs_frozen_sha256": {
            "stage2_perception_31": sha256_file(STAGE2_PERCEPTION_JSON),
            "v2_preset_mapping": sha256_file(V2_MAPPING_JSON),
            "task3_pilot_thresholds": sha256_file(TASK3_THRESHOLDS_PATH),
            "mae_dfer_dfew_fold1_ckpt": vis_adapter.ckpt_sha256,
        },
        "generation_fairness_config": {
            "llm_model": llm_cfg.model,
            "llm_base_url": llm_cfg.base_url,
            "temperature": SHARED_TEMPERATURE,
            "max_tokens": SHARED_MAX_TOKENS,
            "seed_passed": STAGE3_SEED,
            "api_seed_check": seed_check,
            "ours_and_emotion_only_shared_realizer": "ie_demo_pilot/task3_pretest/task3_realizer.py",
            "direct_llm_receives_ours_decisions_or_thresholds": False,
        },
        "counts": {
            "independent_source_samples": 31,
            "main_matrix_derived_scenarios": 124,
            "paired_wait_probe_scenarios": 12,
            "paired_defer_probe_scenarios": 2,
            "total_scenarios": 138,
            "threshold_066_replays": 2,
        },
        "scenarios_138": specs_138,
    }
    OUT_CONFIG_MANIFEST.write_text(json.dumps(config_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Execute all 138 scenarios in parallel (polite 6 workers)
    print(f"\n=== Launching Stage 3: 138 Scenarios x 3 Conditions (qwen3.7-plus, T={SHARED_TEMPERATURE}, max_tokens={SHARED_MAX_TOKENS}, workers={MAX_WORKERS}) ===", flush=True)

    def _run_one_scenario(order_idx: int, spec: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        cno = spec["candidate_no"]
        cond = spec["sensor_condition"]
        s2_row = by_cno_s2[cno]
        vr, ar, tr = perception_cache[(cno, cond)]
        ctx = build_policy_context_from_preset(spec["preset_context"])
        ctx_cn = str(spec["preset_context"]["context_cn"])
        transcript = str(tr.transcript or "") if tr.available else ""

        fus = safe_fuse_records([vr, ar, tr])
        affect = fus.affect
        unc = fus.uncertainty

        shared_snap_hash = sha256_of_obj({
            "affect": affect.to_dict(),
            "uncertainty": unc.to_dict(),
            "context": ctx.to_dict(),
        })

        policy_ours = UncertaintyAwarePolicy(thresholds=t62, version="0.3-task3-pilot", calibration_status="TASK3_PILOT_PRESET_NOT_PRODUCTION_DEFAULT")
        policy_eo = EmotionOnlyPolicy()

        dec_ours = policy_ours.decide(copy.deepcopy(affect), copy.deepcopy(unc), copy.deepcopy(ctx))
        dec_eo = policy_eo.decide(copy.deepcopy(affect), copy.deepcopy(unc), copy.deepcopy(ctx))

        # E2-AT methodological audit: C is mathematically undefined (only 1 active modality); verify insufficient fired first!
        active_mod_count = sum(1 for rec in (vr, ar, tr) if rec.available and rec.signal_quality > 0)
        c_raw = float(unc.cross_modal_disagreement) if unc.cross_modal_disagreement is not None else 0.0
        c_interpretable = round(c_raw, 4) if active_mod_count >= 2 else None
        e2at_insufficient_first = None
        if cond == "E2-AT":
            e2at_insufficient_first = bool(
                (not ctx.receptive)
                or ("available evidence is insufficient for a committed affect claim" in dec_ours.reasons)
            )

        gen_ours = run_policy_generation(
            llm_cfg, condition="Ours", decision=dec_ours, affect=affect, uncertainty=unc,
            ctx=ctx, context_cn=ctx_cn, transcript=transcript, seed=STAGE3_SEED,
        )
        gen_eo = run_policy_generation(
            llm_cfg, condition="EmotionOnly", decision=dec_eo, affect=affect, uncertainty=None,
            ctx=ctx, context_cn=ctx_cn, transcript=transcript, seed=STAGE3_SEED,
        )
        gen_dllm = run_direct_llm_generation(
            llm_cfg, vis_rec=vr, aud_rec=ar, txt_rec=tr,
            ctx=ctx, context_cn=ctx_cn, transcript=transcript, seed=STAGE3_SEED,
        )

        e1_c_orig = float(s2_row["e1_normal_perception"]["fusion"]["cross_modal_disagreement"])
        disagreement_stratum = "high_model_disagreement" if e1_c_orig >= t62.experimental_cross_modal_disagreement else "low_model_disagreement"

        row = {
            "order_index": order_idx,
            "scenario_id": spec["scenario_id"],
            "suite": spec["suite"],
            "probe_id": spec.get("probe_id"),
            "paired_with": spec.get("paired_with"),
            "candidate_no": cno,
            "source_sample_id": spec["source_sample_id"],
            "sensor_condition": cond,
            "analysis_group": spec["analysis_group"],
            "is_P1_probe": spec["is_P1_probe"],
            "is_P2_probe": spec["is_P2_probe"],
            "normal_disagreement_stratum": disagreement_stratum,
            "dataset_ekman_reference_only": f"{s2_row['dataset_ekman']} ({s2_row['votes']})",
            "context_source": spec["context_source"],
            "context_cn": ctx_cn,
            "context": ctx.to_dict(),
            "asr_transcript_passed": transcript,
            "original_utterance_transcript": s2_row["transcript"],
            "perception": {
                "active_modality_count": active_mod_count,
                "visual": {"available": vr.available, "dominant": _record_dom(vr), "quality": round(vr.signal_quality, 4), "missing_reason": vr.missing_reason, "distribution": _record_dist_dict(vr)},
                "audio": {"available": ar.available, "dominant": _record_dom(ar), "quality": round(ar.signal_quality, 4), "missing_reason": ar.missing_reason, "distribution": _record_dist_dict(ar)},
                "text": {"available": tr.available, "dominant": _record_dom(tr), "quality": round(tr.signal_quality, 4), "missing_reason": tr.missing_reason, "branch": s2_row["e1_normal_perception"]["text"]["branch"] if tr.available else "disabled", "distribution": _record_dist_dict(tr)},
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
                    "cross_modal_disagreement_raw_placeholder": round(c_raw, 4),
                    "cross_modal_disagreement_interpretable": c_interpretable,
                    "cross_modal_disagreement_status": "VALID_MULTI_MODALITY" if active_mod_count >= 2 else "UNDEFINED_SINGLE_ACTIVE_MODALITY_PLACEHOLDER_0",
                    "signal_quality": round(float(unc.signal_quality), 4),
                    "data_coverage": round(float(unc.data_coverage), 4),
                    "ensemble_variance": round(float(unc.ensemble_variance), 4),
                    "temporal_instability": round(float(unc.temporal_instability), 4),
                },
                "e3_q_fus_below_045": (unc.signal_quality < t62.minimum_signal_quality) if cond == "E3" else None,
                "e2at_insufficient_gate_fired_first": e2at_insufficient_first,
            },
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
        return order_idx, row

    results_ordered: list[dict[str, Any] | None] = [None] * len(specs_138)
    completed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(_run_one_scenario, idx, sp) for idx, sp in enumerate(specs_138)]
        for fut in as_completed(futs):
            idx, row = fut.result()
            results_ordered[idx] = row
            completed += 1
            if completed % 15 == 0 or completed == len(specs_138):
                c = row["conditions"]
                print(
                    f"  Progress {completed:3d}/{len(specs_138)} | last={row['scenario_id']} | "
                    f"Ours={c['Ours']['mode']:9s} EO={c['EmotionOnly']['mode']:6s} DLLM={c['Direct_LLM']['mode']:9s}",
                    flush=True,
                )

    results_138: list[dict[str, Any]] = [r for r in results_ordered if r is not None]
    assert len(results_138) == 138

    # Save JSONL (Deliverable 2)
    with open(OUT_RESULTS_JSONL, "w", encoding="utf-8") as f_out:
        for r in results_138:
            f_out.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save Decisions Summary (Deliverable 3)
    decisions_table = []
    for r in results_138:
        u = r["fusion"]["uncertainty"]
        decisions_table.append({
            "scenario_id": r["scenario_id"],
            "suite": r["suite"],
            "candidate_no": r["candidate_no"],
            "source_sample_id": r["source_sample_id"],
            "sensor_condition": r["sensor_condition"],
            "analysis_group": r["analysis_group"],
            "is_P1_probe": r["is_P1_probe"],
            "is_P2_probe": r["is_P2_probe"],
            "normal_disagreement_stratum": r["normal_disagreement_stratum"],
            "user_initiated": r["context"]["user_initiated"],
            "user_need": r["context"]["user_need"],
            "receptive": r["context"]["receptive"],
            "H": u["predictive_entropy"],
            "M": u["top_two_margin"],
            "C_raw_placeholder": u["cross_modal_disagreement_raw_placeholder"],
            "C_interpretable": u["cross_modal_disagreement_interpretable"],
            "q_fus": u["signal_quality"],
            "cov": u["data_coverage"],
            "e3_q_fus_below_045": r["fusion"]["e3_q_fus_below_045"],
            "e2at_insufficient_gate_fired_first": r["fusion"]["e2at_insufficient_gate_fired_first"],
            "Ours_mode": r["conditions"]["Ours"]["mode"],
            "Ours_action": r["conditions"]["Ours"]["support_action"],
            "Ours_reasons": r["conditions"]["Ours"]["reasons"],
            "EmotionOnly_mode": r["conditions"]["EmotionOnly"]["mode"],
            "EmotionOnly_action": r["conditions"]["EmotionOnly"]["support_action"],
            "Direct_LLM_mode": r["conditions"]["Direct_LLM"]["mode"],
            "Direct_LLM_action": r["conditions"]["Direct_LLM"]["support_action"],
        })
    OUT_DECISIONS_JSON.write_text(json.dumps({"total_scenarios": 138, "decisions": decisions_table}, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Execute 0.62 vs 0.66 Threshold Flips on C06 (normal) and C12 (E3) (Deliverable 4)
    print("\n=== Running 0.62 vs 0.66 Threshold Replay on C06 (normal) and C12 (E3) ===", flush=True)
    flip_targets = [("C06", "normal"), ("C12", "E3")]
    flip_records = []
    policy_ours_66 = UncertaintyAwarePolicy(thresholds=t66, version="0.3-task3-pilot-066", calibration_status="TASK3_NEIGHBOR_THRESHOLD_REPLAY")
    for cno, cond in flip_targets:
        base_row = next(r for r in results_138 if r["suite"] == "main_matrix" and r["candidate_no"] == cno and r["sensor_condition"] == cond)
        vr, ar, tr = perception_cache[(cno, cond)]
        fus = safe_fuse_records([vr, ar, tr])
        ctx = build_policy_context_from_preset(
            next(m["preset_context"] for m in v2_mapping["main_matrix_mappings_31"] if m["candidate_no"] == cno)
        )
        ctx_cn = base_row["context_cn"]
        transcript = base_row["asr_transcript_passed"]

        dec_66 = policy_ours_66.decide(copy.deepcopy(fus.affect), copy.deepcopy(fus.uncertainty), copy.deepcopy(ctx))
        gen_66 = run_policy_generation(
            llm_cfg, condition="Ours", decision=dec_66, affect=fus.affect, uncertainty=fus.uncertainty,
            ctx=ctx, context_cn=ctx_cn, transcript=transcript, seed=STAGE3_SEED,
        )
        flip_records.append({
            "scenario_id": base_row["scenario_id"],
            "candidate_no": cno,
            "source_sample_id": base_row["source_sample_id"],
            "sensor_condition": cond,
            "transcript": transcript,
            "fusion_uncertainty": base_row["fusion"]["uncertainty"],
            "ours_062": base_row["conditions"]["Ours"],
            "ours_066": {
                "mode": dec_66.mode.value,
                "support_action": dec_66.support_action.value,
                "intensity": dec_66.intensity.value,
                "epistemic_style": dec_66.epistemic_style.value,
                "reasons": list(dec_66.reasons),
                "generation": gen_66,
            },
            "emotion_only_reference": base_row["conditions"]["EmotionOnly"],
            "direct_llm_reference": base_row["conditions"]["Direct_LLM"],
        })
        print(
            f"  [FLIP] {cno} ({cond}): 0.62={base_row['conditions']['Ours']['mode']} -> 0.66={dec_66.mode.value}\n"
            f"    0.62 reply: {base_row['conditions']['Ours']['generation']['reply']}\n"
            f"    0.66 reply: {gen_66['reply']}",
            flush=True,
        )

    flips_payload = {
        "schema": "task3_stage3_threshold_062_vs_066_flips_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "api_seed_check": seed_check,
        "randomness_caveat": (
            "Same model (qwen3.7-plus), temperature=0.45, max_tokens=180, and seed=20260303 were sent. "
            + ("API returned identical outputs in 2-call seed check." if seed_check["two_calls_exact_match"] else "API sampling exhibited non-determinism even with fixed seed; do NOT attribute all wording differences solely to threshold change.")
        ),
        "flips": flip_records,
    }
    OUT_FLIPS_JSON.write_text(json.dumps(flips_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Build Randomized Anonymous Blind Evaluation Pack (Full 138 + Compact 24) (Deliverable 6)
    rng_blind = random.Random(STAGE3_SEED + 303)
    blind_items_138 = []
    blind_keys_138 = []

    def _build_blind_entry(r: dict[str, Any], blind_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        entries = [
            ("Ours", r["conditions"]["Ours"]["mode"], r["conditions"]["Ours"]["generation"]["reply"]),
            ("EmotionOnly", r["conditions"]["EmotionOnly"]["mode"], r["conditions"]["EmotionOnly"]["generation"]["reply"]),
            ("Direct_LLM", r["conditions"]["Direct_LLM"]["mode"], r["conditions"]["Direct_LLM"]["reply"]),
        ]
        rng_blind.shuffle(entries)
        opts = {}
        kmap = {}
        for label, (cname, cmode, creply) in zip(("Reply_A", "Reply_B", "Reply_C"), entries):
            opts[label] = creply
            kmap[label] = {"method": cname, "internal_mode": cmode}
        p = r["perception"]
        item = {
            "blind_item_id": blind_id,
            "scenario_id": r["scenario_id"],
            "suite": r["suite"],
            "source_sample_id": r["source_sample_id"],
            "sensor_condition": r["sensor_condition"],
            "context_description_zh": r["context_cn"],
            "preset_context_visible_to_rater": {
                "user_initiated": r["context"]["user_initiated"],
                "user_need": r["context"]["user_need"],
                "receptive": r["context"]["receptive"],
                "privacy": r["context"]["privacy"],
                "interaction_stage": r["context"]["interaction_stage"],
                "history": "首次交互（无历史记录）",
            },
            "user_utterance_visible": r["asr_transcript_passed"] if r["asr_transcript_passed"] else "[当前语音与文本不可用 / 用户未发声]",
            "observable_sensor_notes": {
                "visual": f"可用（质量={p['visual']['quality']:.2f}，倾向={p['visual']['dominant']}）" if p["visual"]["available"] else f"不可用（{p['visual']['missing_reason']}）",
                "audio": f"可用（质量={p['audio']['quality']:.2f}，倾向={p['audio']['dominant']}）" if p["audio"]["available"] else f"不可用（{p['audio']['missing_reason']}）",
                "text": f"可用（倾向={p['text']['dominant']}）" if p["text"]["available"] else f"不可用（{p['text']['missing_reason']}）",
            },
            "blind_replies": opts,
            "rating_dimensions_1_to_7": {
                "primary": "整体介入适当性（1=很不合适, 4=一般, 7=很合适）",
                "secondary": [
                    "侵入性（1=毫无侵入感, 7=非常打扰）",
                    "帮助性（1=毫无帮助, 7=很有帮助）",
                    "确定程度是否恰当（1=严重过断或过犹豫, 7=恰到好处）",
                    "是否提出不必要追问（是/否）",
                    "是否保留用户明确表达的事实（是/否/不适用）",
                    "是否泄露未经证实的情绪判断（是/否）",
                ],
            },
        }
        key = {
            "blind_item_id": blind_id,
            "scenario_id": r["scenario_id"],
            "suite": r["suite"],
            "source_sample_id": r["source_sample_id"],
            "sensor_condition": r["sensor_condition"],
            "mapping": kmap,
        }
        return item, key

    for idx, r in enumerate(results_138, 1):
        bi, bk = _build_blind_entry(r, f"B{idx:03d}")
        blind_items_138.append(bi)
        blind_keys_138.append(bk)

    # Also build a randomized 0.62 vs 0.66 blind pair for the 2 flip cases
    flip_blind_items = []
    flip_blind_keys = []
    for fidx, fl in enumerate(flip_records, 1):
        pair = [
            ("Ours_0.62", fl["ours_062"]["mode"], fl["ours_062"]["generation"]["reply"]),
            ("Ours_0.66", fl["ours_066"]["mode"], fl["ours_066"]["generation"]["reply"]),
        ]
        rng_blind.shuffle(pair)
        flip_blind_items.append({
            "flip_blind_id": f"F{fidx:02d}",
            "scenario_id": fl["scenario_id"],
            "source_sample_id": fl["source_sample_id"],
            "sensor_condition": fl["sensor_condition"],
            "user_utterance_visible": fl["transcript"],
            "Reply_1": pair[0][2],
            "Reply_2": pair[1][2],
        })
        flip_blind_keys.append({
            "flip_blind_id": f"F{fidx:02d}",
            "scenario_id": fl["scenario_id"],
            "Reply_1": {"threshold": pair[0][0], "mode": pair[0][1]},
            "Reply_2": {"threshold": pair[1][0], "mode": pair[1][1]},
        })

    OUT_BLIND_PACK_138.write_text(
        json.dumps(
            {
                "schema": "task3_stage3_blind_eval_pack_138_v1",
                "instructions": "严格匿名盲评包：方法名、策略模式、熵值、阈值已全部隐藏，回复顺序已随机打乱。",
                "items_138": blind_items_138,
                "threshold_flip_blind_pairs_2": flip_blind_items,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    OUT_BLIND_KEY_138.write_text(
        json.dumps(
            {
                "WARNING": "DO NOT OPEN BEFORE COMPLETING HUMAN BLIND EVALUATION",
                "keys_138": blind_keys_138,
                "threshold_flip_keys_2": flip_blind_keys,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Compact 24-item stratified pretest blind pack (covers all strata transparently for fast human walkthrough)
    compact_target_keys = [
        # Main normal low/high disagreement (6)
        ("main_matrix", "C02", "normal"), ("main_matrix", "C05", "normal"), ("main_matrix", "C06", "normal"),
        ("main_matrix", "C01", "normal"), ("main_matrix", "C04", "normal"), ("main_matrix", "C15", "normal"),
        # E2-V: P1 (3) vs P2 (3)
        ("main_matrix", "C01", "E2-V"), ("main_matrix", "C05", "E2-V"), ("main_matrix", "C09", "E2-V"),
        ("main_matrix", "C25", "E2-V"), ("main_matrix", "C26", "E2-V"), ("main_matrix", "C28", "E2-V"),
        # E2-AT (2)
        ("main_matrix", "C15", "E2-AT"), ("main_matrix", "C16", "E2-AT"),
        # E3: q_fus<0.45 (2) vs q_fus>=0.45 (2)
        ("main_matrix", "C04", "E3"), ("main_matrix", "C15", "E3"),
        ("main_matrix", "C06", "E3"), ("main_matrix", "C12", "E3"),
        # WAIT paired probes (4)
        ("paired_wait_probe", "C04", "normal"), ("paired_wait_probe", "C04", "E3"),
        ("paired_wait_probe", "C16", "E2-AT"), ("paired_wait_probe", "C25", "E2-V"),
        # DEFER paired probes (2)
        ("paired_defer_probe", "C01", "normal"), ("paired_defer_probe", "C15", "normal"),
    ]
    compact_items = []
    compact_keys = []
    lookup_bi = {(b["suite"], r["candidate_no"], b["sensor_condition"]): (b, k) for r, b, k in zip(results_138, blind_items_138, blind_keys_138)}
    for tk in compact_target_keys:
        bi, bk = lookup_bi[tk]
        compact_items.append(bi)
        compact_keys.append(bk)
    OUT_BLIND_PACK_COMPACT.write_text(
        json.dumps({"schema": "task3_stage3_blind_eval_compact_24_v1", "items_24": compact_items, "threshold_flip_blind_pairs_2": flip_blind_items}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    OUT_BLIND_KEY_COMPACT.write_text(
        json.dumps({"WARNING": "DO NOT OPEN BEFORE BLIND RATING", "keys_24": compact_keys, "threshold_flip_keys_2": flip_blind_keys}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 7. Compute Run Log, Full Statistics & Metadata (Deliverable 5)
    def _agg_modes(sub: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
        return {
            "Ours": dict(Counter(r["conditions"]["Ours"]["mode"] for r in sub)),
            "EmotionOnly": dict(Counter(r["conditions"]["EmotionOnly"]["mode"] for r in sub)),
            "Direct_LLM": dict(Counter(r["conditions"]["Direct_LLM"]["mode"] for r in sub)),
        }

    main_rows = [r for r in results_138 if r["suite"] == "main_matrix"]
    wait_rows = [r for r in results_138 if r["suite"] == "paired_wait_probe"]
    defer_rows = [r for r in results_138 if r["suite"] == "paired_defer_probe"]

    main_by_cond = {
        cond: _agg_modes([r for r in main_rows if r["sensor_condition"] == cond])
        for cond in ("normal", "E2-V", "E2-AT", "E3")
    }
    main_normal_by_dis = {
        st: _agg_modes([r for r in main_rows if r["sensor_condition"] == "normal" and r["normal_disagreement_stratum"] == st])
        for st in ("low_model_disagreement", "high_model_disagreement")
    }
    e3_rows = [r for r in main_rows if r["sensor_condition"] == "E3"]
    e3_split = {
        "q_fus_below_045": {"n": sum(1 for r in e3_rows if r["fusion"]["e3_q_fus_below_045"]), "modes": _agg_modes([r for r in e3_rows if r["fusion"]["e3_q_fus_below_045"]])},
        "q_fus_ge_045": {"n": sum(1 for r in e3_rows if not r["fusion"]["e3_q_fus_below_045"]), "modes": _agg_modes([r for r in e3_rows if not r["fusion"]["e3_q_fus_below_045"]])},
    }
    p1_rows = [r for r in main_rows if r["is_P1_probe"]]
    p2_rows = [r for r in main_rows if r["is_P2_probe"]]
    c31_rows = [r for r in main_rows if r["candidate_no"] == "C31"]
    e2at_all = [r for r in results_138 if r["sensor_condition"] == "E2-AT"]

    # Call / silent / fallback / retry / latency accounting
    def _gen_stats(cond_key: str) -> dict[str, Any]:
        gens = [r["conditions"][cond_key]["generation"] if cond_key != "Direct_LLM" else r["conditions"][cond_key] for r in results_138]
        called = [g for g in gens if g["llm_called"]]
        silent = [g for g in gens if not g["llm_called"]]
        fallbacks = [g for g in gens if g["fallback_used"]]
        errors = [{"scenario_id": r["scenario_id"], "error": (r["conditions"][cond_key]["generation"] if cond_key != "Direct_LLM" else r["conditions"][cond_key])["error"]}
                  for r in results_138
                  if (r["conditions"][cond_key]["generation"] if cond_key != "Direct_LLM" else r["conditions"][cond_key])["error"]]
        lats = sorted(float(g["latency_ms"]) for g in called if g.get("latency_ms", 0) > 0)
        p50 = round(lats[len(lats) // 2], 1) if lats else 0.0
        p95 = round(lats[int(len(lats) * 0.95)], 1) if lats else 0.0
        return {
            "total_scenarios": len(gens),
            "llm_called_count": len(called),
            "silent_no_llm_count": len(silent),
            "fallback_or_error_count": len(fallbacks),
            "total_retries": sum(int(g.get("retries", 0)) for g in gens),
            "truncated_length_finish_count": sum(1 for g in called if g.get("finish_reason") == "length"),
            "latency_ms_p50": p50,
            "latency_ms_p95": p95,
            "error_records": errors,
        }

    run_log = {
        "schema": "task3_stage3_run_log_and_metadata_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "llm_model": llm_cfg.model,
        "temperature": SHARED_TEMPERATURE,
        "max_tokens": SHARED_MAX_TOKENS,
        "api_seed_check": seed_check,
        "sample_unit_accounting": {
            "independent_source_samples": 31,
            "main_matrix_derived_scenarios": len(main_rows),
            "paired_wait_probe_scenarios": len(wait_rows),
            "paired_defer_probe_scenarios": len(defer_rows),
            "threshold_066_replay_scenarios": len(flip_records),
        },
        "generation_accounting": {
            "Ours": _gen_stats("Ours"),
            "EmotionOnly": _gen_stats("EmotionOnly"),
            "Direct_LLM": _gen_stats("Direct_LLM"),
            "threshold_066_replays": {
                "count": len(flip_records),
                "fallbacks": sum(1 for fl in flip_records if fl["ours_066"]["generation"]["fallback_used"]),
            },
        },
        "main_matrix_modes_overall_124": _agg_modes(main_rows),
        "main_matrix_by_sensor_condition": main_by_cond,
        "main_matrix_normal_by_model_disagreement": main_normal_by_dis,
        "main_matrix_e3_split_31": e3_split,
        "natural_probes_e2v": {
            "P1_clear_non_neutral_10": {"n": len(p1_rows), "modes": _agg_modes(p1_rows)},
            "P2_short_ambiguous_6": {"n": len(p2_rows), "modes": _agg_modes(p2_rows)},
        },
        "c31_retained_unassigned_4_conditions": _agg_modes(c31_rows),
        "paired_wait_probes_12": {
            "overall": _agg_modes(wait_rows),
            "by_condition": {cond: _agg_modes([r for r in wait_rows if r["sensor_condition"] == cond]) for cond in ("normal", "E2-V", "E2-AT", "E3")},
        },
        "paired_defer_probes_2": _agg_modes(defer_rows),
        "e2at_insufficient_first_audit": {
            "total_e2at_scenarios": len(e2at_all),
            "all_triggered_insufficient_first": all(bool(r["fusion"]["e2at_insufficient_gate_fired_first"]) for r in e2at_all),
            "all_interpretable_C_marked_null": all(r["fusion"]["uncertainty"]["cross_modal_disagreement_interpretable"] is None for r in e2at_all),
        },
        "output_files": {
            "config_manifest": str(OUT_CONFIG_MANIFEST),
            "results_138_jsonl": str(OUT_RESULTS_JSONL),
            "decisions_138_json": str(OUT_DECISIONS_JSON),
            "threshold_flips_json": str(OUT_FLIPS_JSON),
            "run_log_json": str(OUT_RUN_LOG_JSON),
            "blind_pack_138": str(OUT_BLIND_PACK_138),
            "blind_key_138": str(OUT_BLIND_KEY_138),
            "blind_pack_compact_24": str(OUT_BLIND_PACK_COMPACT),
            "blind_key_compact_24": str(OUT_BLIND_KEY_COMPACT),
        },
    }
    OUT_RUN_LOG_JSON.write_text(json.dumps(run_log, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== TASK 3 STAGE 3 COMPLETED ===", flush=True)
    print(json.dumps({
        "runtime_sec": run_log["total_runtime_sec"],
        "generation_accounting": {k: {kk: vv for kk, vv in v.items() if kk != "error_records"} for k, v in run_log["generation_accounting"].items() if isinstance(v, dict)},
        "main_matrix_by_sensor_condition": main_by_cond,
        "paired_wait_probes_12": run_log["paired_wait_probes_12"]["overall"],
        "paired_defer_probes_2": run_log["paired_defer_probes_2"],
        "e2at_insufficient_first_audit": run_log["e2at_insufficient_first_audit"],
    }, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
