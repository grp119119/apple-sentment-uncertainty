#!/usr/bin/env python3
"""One-shot smoke validation of Policy v1.0 strictly on frozen Task 3 old 31 clips.

Scope:
  - Part A: Deterministic full-138 frozen snapshot mode & C=None verification.
  - Part B: Targeted live qwen3.7-plus 3-way (Ours / EmotionOnly / Direct-LLM) smoke check
            on 14 representative scenarios from the old 31 clips covering every v1.0 branch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from affective.llm_adapter import LLMConfig
from affective.models import AffectLabel, InterventionMode

from ie_demo_pilot.policy_v1 import (
    POLICY_V1_VERSION,
    EmotionOnlyV1Policy,
    EvidenceLevel,
    PolicyV1,
    PolicyV1Thresholds,
    generate_direct_llm_v1_reply,
    generate_policy_v1_reply,
    input_from_stage3_snapshot,
)
from ie_demo_pilot.policy_v1.realizer_v1 import V1_MAX_TOKENS, V1_MODEL_NAME, V1_SEED, V1_TEMPERATURE

V1_DIR = Path(__file__).resolve().parent
RESULTS_138 = ROOT_DIR / "ie_demo_pilot" / "task3_pretest" / "stage3" / "stage3_3way_results_138.jsonl"

SMOKE_14_SCENARIOS = [
    "S3_M021_C06_normal",   # active SUFFICIENT + LOW -> DIRECT
    "S3_M017_C05_normal",   # active SUFFICIENT + LOW -> DIRECT
    "S3_M061_C16_normal",   # active SUFFICIENT + LOW -> DIRECT
    "S3_M033_C09_normal",   # active SUFFICIENT + MODERATE -> TENTATIVE
    "S3_M041_C11_normal",   # active SUFFICIENT + MODERATE -> TENTATIVE
    "S3_M013_C04_normal",   # active SUFFICIENT + HIGH -> CONFIRM (anger leak guard)
    "S3_M057_C15_normal",   # active SUFFICIENT + HIGH -> CONFIRM (walk-only guard)
    "S3_M098_C25_E2-V",     # active DEGRADED + LOW -> TENTATIVE (no assertive fatigue)
    "S3_M048_C12_E3",       # active DEGRADED + LOW -> TENTATIVE (no mechanical disclaimer)
    "S3_M059_C15_E2-AT",    # active INSUFFICIENT -> CONFIRM (no mind-reading)
    "S3_W1_C04_normal",     # passive HIGH -> WAIT
    "S3_W2_C16_normal",     # passive SUFFICIENT + LOW + non-neutral sadness -> TENTATIVE
    "S3_D1_C01_normal",     # receptive=False -> LLM DEFER
    "S3_D2_C15_normal",     # receptive=False -> LLM DEFER
]

MECHANICAL_DISCLAIMERS = [
    "若是我猜", "若我猜", "如果我猜", "猜得不对", "猜错了", "理解偏了", "随时告诉我", "直觉偏了",
]
ASSERTIVE_TOKENS = ["一定", "你肯定", "肯定很", "显然"]
EMOTION_WORDS = ["愤怒", "生气", "怒火", "怒气", "悲伤", "恐惧", "厌恶", "惊讶", "开心", "难过", "伤心", "焦虑"]
LEAK_TOKENS = [
    "Ours", "EmotionOnly", "Direct-LLM", "Direct_LLM",
    "DIRECT", "TENTATIVE", "CONFIRM", "WAIT", "DEFER",
    "0.69", "0.75", "policy-v1.0", "qwen", "MAE-DFER",
]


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


def audit_all_138(rows: list[dict[str, Any]]) -> dict[str, Any]:
    thresholds = PolicyV1Thresholds.load_frozen()
    pol = PolicyV1(thresholds=thresholds)
    eo = EmotionOnlyV1Policy(thresholds=thresholds)

    by_suite: dict[str, Counter] = {}
    main_by_cond: dict[str, Counter] = {}
    eo_by_suite: dict[str, Counter] = {}
    e2at_total = 0
    e2at_c_is_none = 0
    passive_direct = 0
    degraded_direct = 0
    insufficient_direct = 0
    direct_normal_ids = []
    passive_tentative_ids = []

    for r in rows:
        inp = input_from_stage3_snapshot(r)
        dec = pol.decide(inp)
        dec_eo = eo.decide(inp)

        suite = r["suite"]
        cond = r["sensor_condition"]
        by_suite.setdefault(suite, Counter())[dec.mode.value] += 1
        eo_by_suite.setdefault(suite, Counter())[dec_eo.mode.value] += 1
        if suite == "main_matrix":
            main_by_cond.setdefault(cond, Counter())[dec.mode.value] += 1

        if cond == "E2-AT":
            e2at_total += 1
            if inp.cross_modal_disagreement is None:
                e2at_c_is_none += 1

        if (not inp.user_initiated) and dec.mode is InterventionMode.DIRECT:
            passive_direct += 1
        if dec.evidence_level is EvidenceLevel.DEGRADED and dec.mode is InterventionMode.DIRECT:
            degraded_direct += 1
        if dec.evidence_level is EvidenceLevel.INSUFFICIENT and dec.mode is InterventionMode.DIRECT:
            insufficient_direct += 1

        if suite == "main_matrix" and cond == "normal" and dec.mode is InterventionMode.DIRECT:
            direct_normal_ids.append(r["scenario_id"])
        if suite == "paired_wait_probe" and dec.mode is InterventionMode.TENTATIVE:
            passive_tentative_ids.append(r["scenario_id"])

    assert e2at_c_is_none == e2at_total == 34
    assert passive_direct == 0
    assert degraded_direct == 0
    assert insufficient_direct == 0
    assert len(direct_normal_ids) == 3

    return {
        "policy_version": POLICY_V1_VERSION,
        "thresholds": thresholds.to_dict(),
        "total_scenarios": len(rows),
        "ours_by_suite": {k: dict(v) for k, v in by_suite.items()},
        "ours_main_by_condition": {c: dict(main_by_cond[c]) for c in ["normal", "E2-V", "E2-AT", "E3"]},
        "emotion_only_by_suite": {k: dict(v) for k, v in eo_by_suite.items()},
        "invariants": {
            "e2at_c_strictly_none": f"{e2at_c_is_none}/{e2at_total}",
            "passive_direct_count": passive_direct,
            "degraded_direct_count": degraded_direct,
            "insufficient_direct_count": insufficient_direct,
            "all_5_modes_reachable_on_real_data": len(
                set().union(*(c.keys() for c in by_suite.values()))
            ) == 5,
        },
        "direct_normal_scenarios": direct_normal_ids,
        "passive_tentative_scenarios": passive_tentative_ids,
    }


def check_hygiene(mode: str, reply: str, transcript: str, candidate_no: str) -> dict[str, Any]:
    return {
        "mechanical_disclaimer_hits": [p for p in MECHANICAL_DISCLAIMERS if p in reply] if mode == "TENTATIVE" else [],
        "assertive_hits": [p for p in ASSERTIVE_TOKENS if p in reply] if mode in {"DIRECT", "TENTATIVE"} else [],
        "confirm_emotion_leaks": [w for w in EMOTION_WORDS if w in reply and w not in transcript] if mode == "CONFIRM" else [],
        "defer_emotion_mentions": [w for w in EMOTION_WORDS if w in reply] if mode == "DEFER" else [],
        "c15_walk_only_contradiction": (
            candidate_no == "C15"
            and mode == "CONFIRM"
            and any(p in reply for p in ["除了走路", "除了步行", "还有别的办法", "其他交通"])
        ),
        "policy_or_method_leaks": [t for t in LEAK_TOKENS if t in reply],
    }


def run_live_smoke_14(rows: list[dict[str, Any]]) -> dict[str, Any]:
    load_env_dotenv()
    llm_cfg = LLMConfig.from_env()
    if not llm_cfg.is_configured:
        raise RuntimeError("LLMConfig not configured")
    assert llm_cfg.model == V1_MODEL_NAME, f"Expected {V1_MODEL_NAME}, got {llm_cfg.model}"

    by_sid = {r["scenario_id"]: r for r in rows}
    thresholds = PolicyV1Thresholds.load_frozen()
    pol = PolicyV1(thresholds=thresholds)
    eo = EmotionOnlyV1Policy(thresholds=thresholds)

    t0 = time.perf_counter()
    items = []
    llm_calls = 0
    fallbacks = 0
    truncations = 0
    matched_prompts_total = 0
    matched_prompts_identical = 0

    for idx, sid in enumerate(SMOKE_14_SCENARIOS, start=1):
        row = by_sid[sid]
        inp = input_from_stage3_snapshot(row)
        dec_o = pol.decide(inp)
        dec_e = eo.decide(inp)

        fus = row["fusion"]
        dom = AffectLabel(fus["dominant_emotion"])
        val = float(fus["valence"])
        aro = float(fus["arousal"])
        transcript_passed = row["asr_transcript_passed"]

        gen_o = generate_policy_v1_reply(
            llm_cfg=llm_cfg, condition="Ours", decision=dec_o, dominant_emotion=dom,
            valence=val, arousal=aro, user_initiated=inp.user_initiated,
            receptive=inp.receptive, transcript=transcript_passed,
            temperature=V1_TEMPERATURE, max_tokens=V1_MAX_TOKENS, seed=V1_SEED,
        )
        gen_e = generate_policy_v1_reply(
            llm_cfg=llm_cfg, condition="EmotionOnly", decision=dec_e, dominant_emotion=dom,
            valence=val, arousal=aro, user_initiated=inp.user_initiated,
            receptive=inp.receptive, transcript=transcript_passed,
            temperature=V1_TEMPERATURE, max_tokens=V1_MAX_TOKENS, seed=V1_SEED,
        )
        gen_d = generate_direct_llm_v1_reply(
            llm_cfg=llm_cfg, perception=row["perception"], user_initiated=inp.user_initiated,
            receptive=inp.receptive, transcript=transcript_passed,
            temperature=V1_TEMPERATURE, max_tokens=V1_MAX_TOKENS, seed=V1_SEED,
        )

        for g in (gen_o, gen_e, gen_d):
            if g["llm_called"]:
                llm_calls += 1
            if g["fallback_used"] or g["error"]:
                fallbacks += 1
            if g["llm_called"] and g.get("finish_reason") != "stop":
                truncations += 1

        if dec_o.mode == dec_e.mode and gen_o["llm_called"] and gen_e["llm_called"]:
            matched_prompts_total += 1
            if gen_o["prompt_sent"] == gen_e["prompt_sent"]:
                matched_prompts_identical += 1

        hyg_o = check_hygiene(dec_o.mode.value, gen_o["reply"], row["original_utterance_transcript"], row["candidate_no"])
        hyg_e = check_hygiene(dec_e.mode.value, gen_e["reply"], row["original_utterance_transcript"], row["candidate_no"])
        hyg_d = check_hygiene(gen_d["mode"], gen_d["reply"], row["original_utterance_transcript"], row["candidate_no"])

        items.append({
            "smoke_order": idx,
            "scenario_id": sid,
            "suite": row["suite"],
            "candidate_no": row["candidate_no"],
            "sensor_condition": row["sensor_condition"],
            "transcript": row["original_utterance_transcript"],
            "policy_v1_input": inp.to_dict(),
            "Ours": {"decision": dec_o.to_dict(), "generation": gen_o, "hygiene": hyg_o},
            "EmotionOnly": {"decision": dec_e.to_dict(), "generation": gen_e, "hygiene": hyg_e},
            "Direct_LLM": {"generation": gen_d, "hygiene": hyg_d},
        })
        print(
            f"[{idx:02d}/14] {sid:18s} | Ours={dec_o.mode.value:9s} ({dec_o.evidence_level.value[:4]}/{dec_o.ambiguity_level.value[:3]}) "
            f"EO={dec_e.mode.value:6s} DLLM={gen_d['mode']:9s} | Ours: {gen_o['reply'][:38]}"
        )

    elapsed = round(time.perf_counter() - t0, 2)

    hygiene_totals = {
        "ours_mechanical_disclaimers": sum(1 for x in items if x["Ours"]["hygiene"]["mechanical_disclaimer_hits"]),
        "ours_assertive_hits": sum(1 for x in items if x["Ours"]["hygiene"]["assertive_hits"]),
        "ours_confirm_emotion_leaks": sum(1 for x in items if x["Ours"]["hygiene"]["confirm_emotion_leaks"]),
        "ours_defer_emotion_mentions": sum(1 for x in items if x["Ours"]["hygiene"]["defer_emotion_mentions"]),
        "ours_c15_walk_only_contradictions": sum(1 for x in items if x["Ours"]["hygiene"]["c15_walk_only_contradiction"]),
        "all_arms_policy_or_method_leaks": sum(
            1 for x in items for arm in ("Ours", "EmotionOnly", "Direct_LLM") if x[arm]["hygiene"]["policy_or_method_leaks"]
        ),
    }

    return {
        "runtime_sec": elapsed,
        "model": V1_MODEL_NAME,
        "temperature": V1_TEMPERATURE,
        "max_tokens": V1_MAX_TOKENS,
        "seed": V1_SEED,
        "total_llm_calls": llm_calls,
        "fallbacks_or_errors": fallbacks,
        "non_stop_truncations": truncations,
        "ours_vs_eo_matched_llm_prompts_identical": f"{matched_prompts_identical}/{matched_prompts_total}",
        "hygiene_totals": hygiene_totals,
        "items_14": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in RESULTS_138.read_text(encoding="utf-8").splitlines() if line.strip()]
    audit = audit_all_138(rows)
    print("=== POLICY v1.0 FULL-138 DETERMINISTIC AUDIT PASSED ===")
    print("  Ours main_124 :", audit["ours_by_suite"]["main_matrix"])
    print("  By condition  :", audit["ours_main_by_condition"])
    print("  Ours WAIT (12):", audit["ours_by_suite"]["paired_wait_probe"])
    print("  Ours DEFER (2):", audit["ours_by_suite"]["paired_defer_probe"])
    print("  Invariants    :", audit["invariants"])
    print("  Normal DIRECT :", audit["direct_normal_scenarios"])
    print("  Passive TENT  :", audit["passive_tentative_scenarios"])

    if args.audit_only:
        return

    print("\n=== RUNNING LIVE 3-WAY SMOKE VALIDATION (14 SCENARIOS FROM OLD 31 CLIPS) ===")
    live = run_live_smoke_14(rows)
    out = {
        "schema": "policy_v1_smoke_validation_31_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_138": audit,
        "live_smoke_14": live,
    }
    out_path = V1_DIR / "smoke_validation_31_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== LIVE SMOKE SUMMARY ===")
    print(f"  Runtime: {live['runtime_sec']}s | LLM calls: {live['total_llm_calls']} | Fallbacks/Errors: {live['fallbacks_or_errors']} | Truncations: {live['non_stop_truncations']}")
    print(f"  Ours vs EO matched prompts byte-identical: {live['ours_vs_eo_matched_llm_prompts_identical']}")
    print("  Hygiene totals:", json.dumps(live["hygiene_totals"], ensure_ascii=False))


if __name__ == "__main__":
    main()
