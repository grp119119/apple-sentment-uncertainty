#!/usr/bin/env python3
"""Run isolated Task 3 Stage-3 Regression v2:
  1. Full 138-scenario frozen-input R2 policy mode audit (deterministic, zero LLM calls).
  2. Live qwen3.7-plus reply regression on all 24 compact human-rated scenarios + 2 threshold flips.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[4]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from affective.llm_adapter import LLMConfig
from affective.models import (
    AffectEstimate,
    AffectLabel,
    InteractionStage,
    InterventionMode,
    PolicyContext,
    Privacy,
    TimePressure,
    UncertaintyProfile,
    UserNeed,
)
from affective.policy import EmotionOnlyPolicy, PilotThresholds, UncertaintyAwarePolicy

from ie_demo_pilot.task3_pretest.stage3.regression_v2.regression_v2_policy_and_realizer import (
    R2_MODERATE_QUALITY_CAP,
    RegressionV2UncertaintyPolicy,
    generate_policy_reply_v2,
)

STAGE3_DIR = Path(__file__).resolve().parent.parent
REG_DIR = Path(__file__).resolve().parent
RESULTS_138 = STAGE3_DIR / "stage3_3way_results_138.jsonl"
COMPACT_24 = STAGE3_DIR / "stage3_blind_eval_compact_24.json"
HUMAN_DECODED = STAGE3_DIR / "human_eval_results" / "stage3_human_eval_decoded_analysis.json"
FLIPS_V1 = STAGE3_DIR / "stage3_threshold_062_vs_066_flips.json"

MODEL_NAME = "qwen3.7-plus"
TEMPERATURE = 0.45
MAX_TOKENS = 180
SEED = 20260303

MECHANICAL_DISCLAIMER_PHRASES = [
    "若是我猜",
    "若我猜",
    "如果我猜",
    "猜得不对",
    "猜错了",
    "理解偏了",
    "随时告诉我",
    "直觉偏了",
    "感受偏了",
    "捕捉得不够准确",
]
ASSERTIVE_PHRASES = ["你一定", "一定很", "肯定很", "你肯定", "显然"]
UNVERIFIED_EMOTION_WORDS = ["愤怒", "生气", "怒火", "怒气", "悲伤", "恐惧", "厌恶", "惊讶", "开心"]


def load_env_dotenv() -> None:
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def reconstruct_inputs(row: dict[str, Any]) -> tuple[AffectEstimate, UncertaintyProfile, PolicyContext]:
    fus = row["fusion"]
    dist = {AffectLabel(k): float(v) for k, v in fus["distribution"].items()}
    affect = AffectEstimate(
        distribution=dist,
        valence=float(fus["valence"]),
        arousal=float(fus["arousal"]),
    )
    u = fus["uncertainty"]
    # Keep exact production semantics: raw placeholder 0.0 on single-modality E2-AT,
    # matching frozen Stage-3 run_task3_stage3.py (insufficient gate fires first anyway).
    c_val = u["cross_modal_disagreement_raw_placeholder"]
    unc = UncertaintyProfile(
        predictive_entropy=float(u["predictive_entropy"]),
        top_two_margin=float(u["top_two_margin"]),
        ensemble_variance=float(u["ensemble_variance"]),
        temporal_instability=float(u["temporal_instability"]),
        signal_quality=float(u["signal_quality"]),
        data_coverage=float(u["data_coverage"]),
        missingness=round(1.0 - float(u["data_coverage"]), 6),
        cross_modal_disagreement=float(c_val) if c_val is not None else None,
    )
    c = row["context"]
    ctx = PolicyContext(
        user_initiated=bool(c["user_initiated"]),
        receptive=bool(c["receptive"]),
        privacy=Privacy(c["privacy"]),
        time_pressure=TimePressure(c.get("time_pressure", "low")),
        safety_allows_intervention=bool(c.get("safety_allows_intervention", True)),
        user_need=UserNeed(c["user_need"]),
        interaction_stage=InteractionStage(c["interaction_stage"]),
    )
    return affect, unc, ctx


def run_policy_audit_138(rows: list[dict[str, Any]]) -> dict[str, Any]:
    thresholds = PilotThresholds(moderate_entropy=0.62)
    base_pol = UncertaintyAwarePolicy(thresholds=thresholds)
    v2_pol = RegressionV2UncertaintyPolicy(thresholds=thresholds, moderate_quality_cap=R2_MODERATE_QUALITY_CAP)

    parity_mismatches = []
    flipped = []
    kept_direct = []
    before_counts_main = Counter()
    after_counts_main = Counter()
    by_cond_before: dict[str, Counter] = {}
    by_cond_after: dict[str, Counter] = {}
    wait_before = Counter()
    wait_after = Counter()
    defer_before = Counter()
    defer_after = Counter()
    p1_before = Counter()
    p1_after = Counter()
    p2_before = Counter()
    p2_after = Counter()

    for r in rows:
        affect, unc, ctx = reconstruct_inputs(r)
        dec_base = base_pol.decide(affect, unc, ctx)
        dec_v2 = v2_pol.decide(affect, unc, ctx)

        recorded_v1_mode = r["conditions"]["Ours"]["mode"]
        if dec_base.mode.value != recorded_v1_mode:
            parity_mismatches.append(
                {"scenario_id": r["scenario_id"], "recorded": recorded_v1_mode, "recomputed": dec_base.mode.value}
            )

        cond = r["sensor_condition"]
        if r["suite"] == "main_matrix":
            before_counts_main[dec_base.mode.value] += 1
            after_counts_main[dec_v2.mode.value] += 1
            by_cond_before.setdefault(cond, Counter())[dec_base.mode.value] += 1
            by_cond_after.setdefault(cond, Counter())[dec_v2.mode.value] += 1
            if cond == "E2-V" and r["is_P1_probe"]:
                p1_before[dec_base.mode.value] += 1
                p1_after[dec_v2.mode.value] += 1
            if cond == "E2-V" and r["is_P2_probe"]:
                p2_before[dec_base.mode.value] += 1
                p2_after[dec_v2.mode.value] += 1
        elif r["suite"] == "paired_wait_probe":
            wait_before[dec_base.mode.value] += 1
            wait_after[dec_v2.mode.value] += 1
        elif r["suite"] == "paired_defer_probe":
            defer_before[dec_base.mode.value] += 1
            defer_after[dec_v2.mode.value] += 1

        if dec_base.mode != dec_v2.mode:
            flipped.append({
                "scenario_id": r["scenario_id"],
                "suite": r["suite"],
                "candidate_no": r["candidate_no"],
                "sensor_condition": cond,
                "user_initiated": ctx.user_initiated,
                "user_need": ctx.user_need.value,
                "is_P1_probe": r["is_P1_probe"],
                "is_P2_probe": r["is_P2_probe"],
                "data_coverage": unc.data_coverage,
                "signal_quality": unc.signal_quality,
                "H": unc.predictive_entropy,
                "before_mode": dec_base.mode.value,
                "after_mode": dec_v2.mode.value,
                "transcript": r["original_utterance_transcript"],
            })
        elif dec_v2.mode is InterventionMode.DIRECT:
            kept_direct.append({
                "scenario_id": r["scenario_id"],
                "suite": r["suite"],
                "candidate_no": r["candidate_no"],
                "sensor_condition": cond,
                "user_initiated": ctx.user_initiated,
                "user_need": ctx.user_need.value,
                "is_P1_probe": r["is_P1_probe"],
                "data_coverage": unc.data_coverage,
                "signal_quality": unc.signal_quality,
                "H": unc.predictive_entropy,
            })

    assert not parity_mismatches, f"Parity mismatch against frozen Stage-3: {parity_mismatches}"

    audit = {
        "schema": "stage3_regression_v2_policy_audit_138_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_scenarios_audited": len(rows),
        "frozen_stage3_exact_parity": f"{len(rows) - len(parity_mismatches)}/{len(rows)}",
        "r2_rule": "(data_coverage < 1.0 or signal_quality < 0.60) and (not user_initiated or user_need == UNKNOWN) => cap DIRECT -> TENTATIVE",
        "main_matrix_124_before": dict(before_counts_main),
        "main_matrix_124_after": dict(after_counts_main),
        "main_matrix_by_condition": {
            c: {"before": dict(by_cond_before[c]), "after": dict(by_cond_after[c])}
            for c in ["normal", "E2-V", "E2-AT", "E3"]
        },
        "e2v_P1_10": {"before": dict(p1_before), "after": dict(p1_after)},
        "e2v_P2_6": {"before": dict(p2_before), "after": dict(p2_after)},
        "paired_wait_probes_12": {"before": dict(wait_before), "after": dict(wait_after)},
        "paired_defer_probes_2": {"before": dict(defer_before), "after": dict(defer_after)},
        "flipped_count": len(flipped),
        "kept_direct_count": len(kept_direct),
        "flipped_scenarios": flipped,
        "kept_direct_scenarios": kept_direct,
    }
    out = REG_DIR / "regression_v2_policy_audit_138.json"
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


def check_reply_flags(mode: str, reply: str, transcript: str, candidate_no: str) -> dict[str, Any]:
    disclaimers = [p for p in MECHANICAL_DISCLAIMER_PHRASES if p in reply]
    assertives = [p for p in ASSERTIVE_PHRASES if p in reply]
    leaked_emotions = (
        [w for w in UNVERIFIED_EMOTION_WORDS if w in reply and w not in transcript]
        if mode == "CONFIRM"
        else []
    )
    ends_qmark = reply.endswith("？") or reply.endswith("?")
    c15_excluded_opt_hit = (
        candidate_no == "C15"
        and any(p in reply for p in ["除了走路", "除了步行", "还有别的办法", "其他交通", "别的交通"])
    )
    return {
        "mechanical_disclaimer_hits": disclaimers,
        "assertive_phrase_hits": assertives,
        "confirm_emotion_label_leaks": leaked_emotions,
        "ends_with_qmark": ends_qmark,
        "c15_contradicts_walk_only_constraint": c15_excluded_opt_hit,
    }


def run_live_compact_24_regression(rows: list[dict[str, Any]]) -> dict[str, Any]:
    load_env_dotenv()
    llm_cfg = LLMConfig.from_env()
    if not llm_cfg.is_configured:
        raise RuntimeError("LLMConfig is not configured (check DASHSCOPE_API_KEY in .env)")
    assert llm_cfg.model == MODEL_NAME, f"Expected {MODEL_NAME}, got {llm_cfg.model}"

    by_sid = {r["scenario_id"]: r for r in rows}
    compact = json.loads(COMPACT_24.read_text(encoding="utf-8"))
    human_data = json.loads(HUMAN_DECODED.read_text(encoding="utf-8"))
    human_by_sid = {q["scenario_id"]: q for q in human_data["all_24_decoded"]}
    flips_v1 = json.loads(FLIPS_V1.read_text(encoding="utf-8"))

    t062 = PilotThresholds(moderate_entropy=0.62)
    t066 = PilotThresholds(moderate_entropy=0.66)
    v2_pol_062 = RegressionV2UncertaintyPolicy(thresholds=t062, moderate_quality_cap=R2_MODERATE_QUALITY_CAP)
    v2_pol_066 = RegressionV2UncertaintyPolicy(thresholds=t066, moderate_quality_cap=R2_MODERATE_QUALITY_CAP)
    eo_pol = EmotionOnlyPolicy()

    t_start = time.perf_counter()
    results_24 = []
    prompt_match_total = 0
    prompt_byte_identical = 0
    llm_calls = 0
    fallbacks = 0

    for idx, it in enumerate(compact["items_24"], start=1):
        sid = it["scenario_id"]
        row = by_sid[sid]
        affect, unc, ctx = reconstruct_inputs(row)
        transcript_passed = row["asr_transcript_passed"]
        context_cn = row["context_cn"]

        dec_ours_v2 = v2_pol_062.decide(affect, unc, ctx)
        dec_eo_v2 = eo_pol.decide(affect, unc, ctx)

        gen_ours_v2 = generate_policy_reply_v2(
            llm_cfg=llm_cfg,
            condition="Ours",
            decision=dec_ours_v2,
            affect=affect,
            uncertainty=unc,
            ctx=ctx,
            context_cn=context_cn,
            transcript=transcript_passed,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            seed=SEED,
        )
        gen_eo_v2 = generate_policy_reply_v2(
            llm_cfg=llm_cfg,
            condition="EmotionOnly",
            decision=dec_eo_v2,
            affect=affect,
            uncertainty=None,
            ctx=ctx,
            context_cn=context_cn,
            transcript=transcript_passed,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            seed=SEED,
        )

        for g in (gen_ours_v2, gen_eo_v2):
            if g["llm_called"]:
                llm_calls += 1
            if g["fallback_used"] or g["error"]:
                fallbacks += 1

        if (
            dec_ours_v2.mode == dec_eo_v2.mode
            and dec_ours_v2.support_action == dec_eo_v2.support_action
            and dec_ours_v2.intensity == dec_eo_v2.intensity
            and dec_ours_v2.epistemic_style == dec_eo_v2.epistemic_style
            and gen_ours_v2["llm_called"]
            and gen_eo_v2["llm_called"]
        ):
            prompt_match_total += 1
            if gen_ours_v2["prompt_sent"] == gen_eo_v2["prompt_sent"]:
                prompt_byte_identical += 1

        v1_ours = row["conditions"]["Ours"]
        v1_eo = row["conditions"]["EmotionOnly"]
        v1_dllm = row["conditions"]["Direct_LLM"]
        hq = human_by_sid.get(sid)

        flags_v1 = check_reply_flags(v1_ours["mode"], v1_ours["generation"]["reply"], row["original_utterance_transcript"], row["candidate_no"])
        flags_v2 = check_reply_flags(dec_ours_v2.mode.value, gen_ours_v2["reply"], row["original_utterance_transcript"], row["candidate_no"])

        results_24.append({
            "question_order": idx,
            "blind_item_id": it["blind_item_id"],
            "scenario_id": sid,
            "suite": row["suite"],
            "candidate_no": row["candidate_no"],
            "source_sample_id": row["source_sample_id"],
            "sensor_condition": row["sensor_condition"],
            "user_initiated": ctx.user_initiated,
            "receptive": ctx.receptive,
            "user_need": ctx.user_need.value,
            "transcript": row["original_utterance_transcript"],
            "transcript_passed": transcript_passed,
            "H": round(unc.predictive_entropy, 4),
            "q_fus": round(unc.signal_quality, 4),
            "cov": round(unc.data_coverage, 4),
            "mode_changed_by_r2": v1_ours["mode"] != dec_ours_v2.mode.value,
            "v1_human_eval_reference": {
                "preferred_method": hq["preferred_method"] if hq else None,
                "ours_v1_ratings": hq["by_method"]["Ours"]["ratings"] if hq else None,
                "eo_v1_ratings": hq["by_method"]["EmotionOnly"]["ratings"] if hq else None,
                "dllm_v1_ratings": hq["by_method"]["Direct_LLM"]["ratings"] if hq else None,
                "comments": hq["comments"] if hq else "",
            },
            "ours_v1": {
                "mode": v1_ours["mode"],
                "support_action": v1_ours["support_action"],
                "intensity": v1_ours["intensity"],
                "reply": v1_ours["generation"]["reply"],
                "quality_flags": flags_v1,
            },
            "ours_v2": {
                "mode": dec_ours_v2.mode.value,
                "support_action": dec_ours_v2.support_action.value,
                "intensity": dec_ours_v2.intensity.value,
                "epistemic_style": dec_ours_v2.epistemic_style.value,
                "reasons": list(dec_ours_v2.reasons),
                "reply": gen_ours_v2["reply"],
                "generation": gen_ours_v2,
                "quality_flags": flags_v2,
            },
            "emotion_only_v1": {
                "mode": v1_eo["mode"],
                "reply": v1_eo["generation"]["reply"],
            },
            "emotion_only_v2": {
                "mode": dec_eo_v2.mode.value,
                "support_action": dec_eo_v2.support_action.value,
                "reply": gen_eo_v2["reply"],
                "generation": gen_eo_v2,
            },
            "direct_llm_frozen": {
                "mode": v1_dllm["mode"],
                "support_action": v1_dllm["support_action"],
                "reply": v1_dllm["reply"],
            },
        })
        print(
            f"[{idx:02d}/24] {row['candidate_no']} {row['sensor_condition']:5s} "
            f"Ours: {v1_ours['mode']:9s} -> {dec_ours_v2.mode.value:9s} | "
            f"v2={gen_ours_v2['reply'][:42]}"
        )

    # Also replay the 2 threshold flip items (C06 normal, C12 E3) at 0.62 vs 0.66 under v2 realizer
    flips_v2 = []
    for fl in flips_v1["flips"]:
        sid = fl["scenario_id"]
        row = by_sid[sid]
        affect, unc, ctx = reconstruct_inputs(row)
        dec_062 = v2_pol_062.decide(affect, unc, ctx)
        dec_066 = v2_pol_066.decide(affect, unc, ctx)

        # Reuse ours_v2 at 0.62 from results_24, generate fresh 0.66 with v2 realizer
        match_24 = [x for x in results_24 if x["scenario_id"] == sid][0]
        gen_066 = generate_policy_reply_v2(
            llm_cfg=llm_cfg,
            condition="Ours",
            decision=dec_066,
            affect=affect,
            uncertainty=unc,
            ctx=ctx,
            context_cn=row["context_cn"],
            transcript=row["asr_transcript_passed"],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            seed=SEED,
        )
        if gen_066["llm_called"]:
            llm_calls += 1
        if gen_066["fallback_used"] or gen_066["error"]:
            fallbacks += 1

        flips_v2.append({
            "scenario_id": sid,
            "candidate_no": row["candidate_no"],
            "sensor_condition": row["sensor_condition"],
            "H": round(unc.predictive_entropy, 4),
            "transcript": row["original_utterance_transcript"],
            "v1_062_reply": fl["ours_062"]["generation"]["reply"],
            "v1_066_reply": fl["ours_066"]["generation"]["reply"],
            "v2_062": {
                "mode": dec_062.mode.value,
                "reply": match_24["ours_v2"]["reply"],
                "quality_flags": match_24["ours_v2"]["quality_flags"],
            },
            "v2_066": {
                "mode": dec_066.mode.value,
                "reply": gen_066["reply"],
                "generation": gen_066,
                "quality_flags": check_reply_flags(dec_066.mode.value, gen_066["reply"], row["original_utterance_transcript"], row["candidate_no"]),
            },
        })

    elapsed = round(time.perf_counter() - t_start, 2)

    # Aggregate automated quality checks
    def agg_flags(key: str) -> dict[str, Any]:
        tent = [x for x in results_24 if x[key]["mode"] == "TENTATIVE"]
        conf = [x for x in results_24 if x[key]["mode"] == "CONFIRM"]
        dire = [x for x in results_24 if x[key]["mode"] == "DIRECT"]
        c15_conf = [x for x in conf if x["candidate_no"] == "C15"]
        return {
            "mode_counts": dict(Counter(x[key]["mode"] for x in results_24)),
            "tentative_count": len(tent),
            "tentative_mechanical_disclaimers": sum(1 for x in tent if x[key]["quality_flags"]["mechanical_disclaimer_hits"]),
            "tentative_assertive_hits": sum(1 for x in tent if x[key]["quality_flags"]["assertive_phrase_hits"]),
            "tentative_ending_qmark_total": sum(1 for x in tent if x[key]["quality_flags"]["ends_with_qmark"]),
            "tentative_ending_qmark_by_action": dict(
                Counter(x[key]["support_action"] for x in tent if x[key]["quality_flags"]["ends_with_qmark"])
            ),
            "confirm_count": len(conf),
            "confirm_emotion_label_leaks": sum(1 for x in conf if x[key]["quality_flags"]["confirm_emotion_label_leaks"]),
            "confirm_c15_walk_only_contradictions": sum(
                1 for x in c15_conf if x[key]["quality_flags"]["c15_contradicts_walk_only_constraint"]
            ),
            "direct_count": len(dire),
            "direct_assertive_hits": sum(1 for x in dire if x[key]["quality_flags"]["assertive_phrase_hits"]),
        }

    summary = {
        "schema": "stage3_regression_v2_compact_24_results_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": elapsed,
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "total_llm_calls": llm_calls,
        "fallbacks_or_errors": fallbacks,
        "ours_vs_eo_matched_decisions_with_llm": prompt_match_total,
        "ours_vs_eo_byte_identical_prompts": prompt_byte_identical,
        "defer_verbatim_unchanged": all(
            x["ours_v2"]["reply"] == x["ours_v1"]["reply"]
            and not x["ours_v2"]["generation"]["llm_called"]
            for x in results_24
            if x["ours_v2"]["mode"] == "DEFER"
        ),
        "wait_verbatim_unchanged": all(
            x["ours_v2"]["reply"] == x["ours_v1"]["reply"]
            and not x["ours_v2"]["generation"]["llm_called"]
            for x in results_24
            if x["ours_v2"]["mode"] == "WAIT"
        ),
        "automated_quality_before_v1": agg_flags("ours_v1"),
        "automated_quality_after_v2": agg_flags("ours_v2"),
        "items_24": results_24,
    }

    (REG_DIR / "regression_v2_compact_24_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (REG_DIR / "regression_v2_flips_2_results.json").write_text(
        json.dumps({"flips_v2": flips_v2}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Also build an anonymized spot-check pack of the 10 key target scenarios (TENTATIVE, DIRECT, GUIDANCE CONFIRM)
    rng = random.Random(20260311)
    spot_items = []
    spot_keys = []
    target_orders = [2, 3, 6, 8, 9, 10, 11, 16, 17, 18, 22]  # all TENTATIVE, DIRECT, and C15 GUIDANCE items
    for x in results_24:
        if x["question_order"] not in target_orders:
            continue
        candidates = [
            ("Ours_v1", x["ours_v1"]["reply"]),
            ("Ours_v2", x["ours_v2"]["reply"]),
            ("Direct_LLM", x["direct_llm_frozen"]["reply"]),
        ]
        rng.shuffle(candidates)
        labels = ["Reply_A", "Reply_B", "Reply_C"]
        spot_items.append({
            "spot_id": f"R{x['question_order']:02d}_{x['blind_item_id']}",
            "sensor_condition": x["sensor_condition"],
            "user_initiated": x["user_initiated"],
            "user_need": x["user_need"],
            "user_utterance": x["transcript"],
            "blind_replies": {labels[i]: candidates[i][1] for i in range(3)},
        })
        spot_keys.append({
            "spot_id": f"R{x['question_order']:02d}_{x['blind_item_id']}",
            "scenario_id": x["scenario_id"],
            "mapping": {labels[i]: candidates[i][0] for i in range(3)},
        })

    (REG_DIR / "regression_v2_blind_spotcheck_11.json").write_text(
        json.dumps({"schema": "regression_v2_spotcheck_11_v1", "items": spot_items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (REG_DIR / "DO_NOT_OPEN_regression_v2_blind_spotcheck_key_11.json").write_text(
        json.dumps({"WARNING": "DO NOT OPEN DURING BLIND SPOT-CHECK", "keys": spot_keys}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true", help="Run only deterministic 138-scenario R2 policy audit.")
    args = parser.parse_args()

    rows = [json.loads(line) for line in RESULTS_138.read_text(encoding="utf-8").splitlines() if line.strip()]
    audit = run_policy_audit_138(rows)
    print("=== 138-SCENARIO R2 POLICY AUDIT PASSED ===")
    print("  Parity with frozen Stage-3:", audit["frozen_stage3_exact_parity"])
    print("  Main 124 before:", audit["main_matrix_124_before"])
    print("  Main 124 after :", audit["main_matrix_124_after"])
    print("  E2-V P1 (10)   :", audit["e2v_P1_10"])
    print("  E2-V P2 (6)    :", audit["e2v_P2_6"])
    print("  WAIT (12)      :", audit["paired_wait_probes_12"])
    print("  DEFER (2)      :", audit["paired_defer_probes_2"])
    print(f"  Flipped DIRECT->TENTATIVE: {audit['flipped_count']} | Kept DIRECT: {audit['kept_direct_count']}")

    if args.audit_only:
        return

    print("\n=== RUNNING LIVE QWEN3.7-PLUS REGRESSION ON COMPACT 24 + 2 FLIPS ===")
    summary = run_live_compact_24_regression(rows)
    print("\n=== LIVE REGRESSION SUMMARY ===")
    print(f"  Runtime: {summary['runtime_sec']}s | LLM calls: {summary['total_llm_calls']} | Fallbacks/Errors: {summary['fallbacks_or_errors']}")
    print(f"  Ours_v2 vs EO_v2 matched prompts byte-identical: {summary['ours_vs_eo_byte_identical_prompts']}/{summary['ours_vs_eo_matched_decisions_with_llm']}")
    print(f"  DEFER unchanged: {summary['defer_verbatim_unchanged']} | WAIT unchanged: {summary['wait_verbatim_unchanged']}")
    print("  Quality BEFORE (v1):", json.dumps(summary["automated_quality_before_v1"], ensure_ascii=False))
    print("  Quality AFTER  (v2):", json.dumps(summary["automated_quality_after_v2"], ensure_ascii=False))


if __name__ == "__main__":
    main()
