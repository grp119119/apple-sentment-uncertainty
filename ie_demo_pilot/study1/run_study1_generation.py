#!/usr/bin/env python3
"""Run frozen Policy v1.0 3-way generation (Ours / EmotionOnly / Direct-LLM) on Study 1 30 clips.

Strict Frozen-Policy & Fairness Guarantees:
  - Re-verifies policy-v1.0-frozen 6-file SHA-256 checksums before execution.
  - Uses ONLY frozen `ie_demo_pilot/policy_v1/` (`PolicyV1`, `EmotionOnlyV1Policy`, `realizer_v1.py`).
  - Identical qwen3.7-plus, T=0.45, max_tokens=180 (DEFER: 60), seed=20260303 across all 3 arms.
  - Verifies 100% byte-identical prompts between Ours and EmotionOnly whenever modes match.
  - Strictly isolates DO_NOT_OPEN_study1_blind_key_30.json outside `blind_review_app/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.llm_adapter import LLMConfig
from affective.models import AffectLabel

from ie_demo_pilot.policy_v1 import (
    POLICY_V1_VERSION,
    EmotionOnlyV1Policy,
    PolicyV1,
    PolicyV1Input,
    PolicyV1Thresholds,
    generate_direct_llm_v1_reply,
    generate_policy_v1_reply,
)
from ie_demo_pilot.policy_v1.realizer_v1 import V1_MAX_TOKENS, V1_MODEL_NAME, V1_SEED, V1_TEMPERATURE
from ie_demo_pilot.study1.run_study1_perception import verify_policy_v1_freeze

STUDY1_DIR = Path(__file__).resolve().parent
PERCEPTION_JSON = STUDY1_DIR / "study1_perception_30.json"
OUT_RESULTS_JSONL = STUDY1_DIR / "study1_3way_results_30.jsonl"
OUT_SUMMARY_JSON = STUDY1_DIR / "study1_run_summary_30.json"
OUT_BLIND_PACK_JSON = STUDY1_DIR / "study1_blind_eval_pack_30.json"
OUT_BLIND_KEY_JSON = STUDY1_DIR / "DO_NOT_OPEN_study1_blind_key_30.json"

BLIND_SHUFFLE_SEED = 20261211

LEAK_TOKENS = [
    "Ours", "EmotionOnly", "Direct-LLM", "Direct_LLM",
    "DIRECT", "TENTATIVE", "CONFIRM", "WAIT", "DEFER",
    "0.69", "0.75", "policy-v1.0", "qwen", "MAE-DFER",
]


def load_env_dotenv() -> None:
    env_path = ROOT / ".env"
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


def sha256_obj(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    freeze_hashes = verify_policy_v1_freeze()
    print(f"Verified policy-v1.0-frozen SHA-256: {len(freeze_hashes)}/6 files intact.", flush=True)

    load_env_dotenv()
    llm_cfg = LLMConfig.from_env()
    if not llm_cfg.is_configured:
        raise RuntimeError("LLMConfig not configured (check DASHSCOPE_API_KEY in .env)")
    assert llm_cfg.model == V1_MODEL_NAME, f"Expected {V1_MODEL_NAME}, got {llm_cfg.model}"

    # Fast-fail preflight check (1 attempt, zero silent fallback pollution)
    from ie_demo_pilot.task3_pretest.stage3.run_task3_stage3 import stage3_chat_completion
    stage3_chat_completion(
        llm_cfg,
        [{"role": "user", "content": "回复：ok"}],
        temperature=0.0,
        max_tokens=5,
        seed=V1_SEED,
        max_retries=1,
    )

    perc_data = json.loads(PERCEPTION_JSON.read_text(encoding="utf-8"))
    scenarios = perc_data["scenarios"]
    assert len(scenarios) == 30

    thresholds = PolicyV1Thresholds.load_frozen()
    pol_ours = PolicyV1(thresholds=thresholds)
    pol_eo = EmotionOnlyV1Policy(thresholds=thresholds)

    results_rows: list[dict[str, Any]] = []
    blind_main_items: list[dict[str, Any]] = []
    blind_defer_items: list[dict[str, Any]] = []
    blind_keys: list[dict[str, Any]] = []

    rng = random.Random(BLIND_SHUFFLE_SEED)

    llm_calls = Counter()
    silent_counts = Counter()
    fallbacks = Counter()
    truncations = Counter()
    latencies: dict[str, list[float]] = {"Ours": [], "EmotionOnly": [], "Direct_LLM": []}
    matched_prompt_total = 0
    matched_prompt_identical = 0
    leak_hits_total = 0

    modes_main_28: dict[str, Counter] = {"Ours": Counter(), "EmotionOnly": Counter(), "Direct_LLM": Counter()}
    modes_by_group: dict[str, dict[str, Counter]] = {}
    modes_defer_2: dict[str, Counter] = {"Ours": Counter(), "EmotionOnly": Counter(), "Direct_LLM": Counter()}

    main_seq = 0
    defer_seq = 0

    for idx, sc in enumerate(scenarios, start=1):
        p_in = sc["policy_v1_input"]
        v1_inp = PolicyV1Input(
            has_language_channel=bool(p_in["has_language_channel"]),
            visual_available=bool(p_in["visual_available"]),
            visual_quality=p_in["visual_quality"],
            signal_quality=float(p_in["signal_quality"]),
            predictive_entropy=float(p_in["predictive_entropy"]),
            cross_modal_disagreement=p_in["cross_modal_disagreement"],
            dominant_emotion=AffectLabel(p_in["dominant_emotion"]),
            user_initiated=bool(p_in["user_initiated"]),
            receptive=bool(p_in["receptive"]),
        )

        dec_o = pol_ours.decide(v1_inp)
        dec_e = pol_eo.decide(v1_inp)

        fus = sc["fusion"]
        dom = AffectLabel(fus["dominant_emotion"])
        val = float(fus["valence"])
        aro = float(fus["arousal"])
        transcript_passed = sc["asr_transcript_passed"]

        gen_o = generate_policy_v1_reply(
            llm_cfg=llm_cfg, condition="Ours", decision=dec_o, dominant_emotion=dom,
            valence=val, arousal=aro, user_initiated=v1_inp.user_initiated,
            receptive=v1_inp.receptive, transcript=transcript_passed,
            temperature=V1_TEMPERATURE, max_tokens=V1_MAX_TOKENS, seed=V1_SEED,
        )
        gen_e = generate_policy_v1_reply(
            llm_cfg=llm_cfg, condition="EmotionOnly", decision=dec_e, dominant_emotion=dom,
            valence=val, arousal=aro, user_initiated=v1_inp.user_initiated,
            receptive=v1_inp.receptive, transcript=transcript_passed,
            temperature=V1_TEMPERATURE, max_tokens=V1_MAX_TOKENS, seed=V1_SEED,
        )
        gen_d = generate_direct_llm_v1_reply(
            llm_cfg=llm_cfg, perception=sc["perception"], user_initiated=v1_inp.user_initiated,
            receptive=v1_inp.receptive, transcript=transcript_passed,
            temperature=V1_TEMPERATURE, max_tokens=V1_MAX_TOKENS, seed=V1_SEED,
        )

        for arm, g in (("Ours", gen_o), ("EmotionOnly", gen_e), ("Direct_LLM", gen_d)):
            if g["llm_called"]:
                llm_calls[arm] += 1
                latencies[arm].append(float(g.get("latency_ms", 0.0)))
                if g.get("finish_reason") != "stop":
                    truncations[arm] += 1
            else:
                silent_counts[arm] += 1
            if g.get("fallback_used") or g.get("error"):
                fallbacks[arm] += 1
            if any(tok in g["reply"] for tok in LEAK_TOKENS):
                leak_hits_total += 1

        if dec_o.mode == dec_e.mode and gen_o["llm_called"] and gen_e["llm_called"]:
            matched_prompt_total += 1
            if gen_o["prompt_sent"] == gen_e["prompt_sent"]:
                matched_prompt_identical += 1

        grp = sc["group_code"]
        modes_by_group.setdefault(grp, {"Ours": Counter(), "EmotionOnly": Counter(), "Direct_LLM": Counter()})
        modes_by_group[grp]["Ours"][dec_o.mode.value] += 1
        modes_by_group[grp]["EmotionOnly"][dec_e.mode.value] += 1
        modes_by_group[grp]["Direct_LLM"][gen_d["mode"]] += 1

        if sc["eval_block"] == "main_28":
            modes_main_28["Ours"][dec_o.mode.value] += 1
            modes_main_28["EmotionOnly"][dec_e.mode.value] += 1
            modes_main_28["Direct_LLM"][gen_d["mode"]] += 1
            main_seq += 1
            blind_id = f"S1B{main_seq:02d}"
        else:
            modes_defer_2["Ours"][dec_o.mode.value] += 1
            modes_defer_2["EmotionOnly"][dec_e.mode.value] += 1
            modes_defer_2["Direct_LLM"][gen_d["mode"]] += 1
            defer_seq += 1
            blind_id = f"S1D{defer_seq:02d}"

        shared_sha = sha256_obj({"perception": sc["perception"], "fusion": sc["fusion"], "policy_v1_input": p_in})
        row_out = {
            "order_index": idx,
            "study1_id": sc["study1_id"],
            "blind_item_id": blind_id,
            "eval_block": sc["eval_block"],
            "group_code": grp,
            "sensor_condition": sc["sensor_condition"],
            "user_initiated": v1_inp.user_initiated,
            "receptive": v1_inp.receptive,
            "sample_id": sc["sample_id"],
            "dialogue_session_id": sc["dialogue_session_id"],
            "dataset_ekman_reference_only": sc["dataset_ekman_reference_only"],
            "annotator_votes": sc["annotator_votes"],
            "duration_sec": sc["duration_sec"],
            "mp4_path": sc["mp4_path"],
            "original_utterance_transcript": sc["asr_transcript"],
            "asr_transcript_passed": transcript_passed,
            "shared_input_sha256": shared_sha,
            "perception": sc["perception"],
            "fusion": sc["fusion"],
            "policy_v1_input": p_in,
            "conditions": {
                "Ours": {"decision": dec_o.to_dict(), "generation": gen_o},
                "EmotionOnly": {"decision": dec_e.to_dict(), "generation": gen_e},
                "Direct_LLM": {"mode": gen_d["mode"], "generation": gen_d},
            },
        }
        results_rows.append(row_out)

        # Build anonymized blind item (independent shuffle per item)
        candidates = [
            ("Ours", dec_o.mode.value, gen_o["reply"]),
            ("EmotionOnly", dec_e.mode.value, gen_e["reply"]),
            ("Direct_LLM", gen_d["mode"], gen_d["reply"]),
        ]
        rng.shuffle(candidates)
        labels = ["Reply_A", "Reply_B", "Reply_C"]

        blind_entry = {
            "blind_item_id": blind_id,
            "eval_block": sc["eval_block"],
            "source_sample_id": sc["sample_id"],
            "sensor_condition": sc["sensor_condition"],
            "user_initiated": v1_inp.user_initiated,
            "receptive": v1_inp.receptive,
            "user_utterance_visible": (
                "（当前无语音与文字输入，请仅结合下方静音画面与情境说明进行判断）"
                if sc["sensor_condition"] == "E2-AT"
                else sc["asr_transcript"]
            ),
            "blind_replies": {labels[i]: candidates[i][2] for i in range(3)},
        }
        if sc["eval_block"] == "main_28":
            blind_main_items.append(blind_entry)
        else:
            blind_defer_items.append(blind_entry)

        blind_keys.append({
            "blind_item_id": blind_id,
            "study1_id": sc["study1_id"],
            "eval_block": sc["eval_block"],
            "group_code": grp,
            "source_sample_id": sc["sample_id"],
            "sensor_condition": sc["sensor_condition"],
            "mapping": {
                labels[i]: {"method": candidates[i][0], "internal_mode": candidates[i][1]}
                for i in range(3)
            },
        })

        print(
            f"  [{idx:02d}/30] {sc['study1_id']} ({grp:22s}) | "
            f"Ours={dec_o.mode.value:9s} ({dec_o.evidence_level.value[:4]}/{dec_o.ambiguity_level.value[:3]}) "
            f"EO={dec_e.mode.value:6s} DLLM={gen_d['mode']:9s} | Ours: {gen_o['reply'][:36]}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 2)

    with OUT_RESULTS_JSONL.open("w", encoding="utf-8") as f:
        for r in results_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    blind_pack = {
        "schema": "study1_blind_eval_pack_30_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "main_28_count": len(blind_main_items),
        "defer_2_count": len(blind_defer_items),
        "main_items_28": blind_main_items,
        "defer_items_2": blind_defer_items,
    }
    blind_pack_txt = json.dumps(blind_pack, ensure_ascii=False, indent=2)
    pack_leaks = [tok for tok in LEAK_TOKENS if tok in blind_pack_txt]
    assert not pack_leaks, f"Blind pack leakage detected: {pack_leaks}"
    OUT_BLIND_PACK_JSON.write_text(blind_pack_txt, encoding="utf-8")

    blind_key_payload = {
        "WARNING": "DO NOT OPEN DURING BLIND EVALUATION. STRICTLY ISOLATED OUTSIDE blind_review_app/.",
        "schema": "study1_blind_key_30_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "keys_30": blind_keys,
    }
    OUT_BLIND_KEY_JSON.write_text(json.dumps(blind_key_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def pctl(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        k = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
        return round(s[k], 1)

    summary = {
        "schema": "study1_run_summary_30_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": elapsed,
        "policy_version": POLICY_V1_VERSION,
        "policy_v1_freeze_sha256_verified": freeze_hashes,
        "llm_config": {
            "model": V1_MODEL_NAME,
            "temperature": V1_TEMPERATURE,
            "max_tokens": V1_MAX_TOKENS,
            "defer_max_tokens": 60,
            "seed": V1_SEED,
        },
        "generation_accounting": {
            arm: {
                "llm_called": llm_calls[arm],
                "silent_no_llm": silent_counts[arm],
                "fallbacks_or_errors": fallbacks[arm],
                "truncations": truncations[arm],
                "latency_ms_p50": pctl(latencies[arm], 0.50),
                "latency_ms_p95": pctl(latencies[arm], 0.95),
            }
            for arm in ("Ours", "EmotionOnly", "Direct_LLM")
        },
        "total_llm_calls": sum(llm_calls.values()),
        "total_fallbacks_or_errors": sum(fallbacks.values()),
        "total_truncations": sum(truncations.values()),
        "ours_vs_eo_matched_llm_prompts_identical": f"{matched_prompt_identical}/{matched_prompt_total}",
        "reply_leak_hits": leak_hits_total,
        "blind_pack_leak_hits": pack_leaks,
        "modes_main_28": {k: dict(v) for k, v in modes_main_28.items()},
        "modes_defer_2_separate": {k: dict(v) for k, v in modes_defer_2.items()},
        "modes_by_group": {
            g: {arm: dict(cnt) for arm, cnt in arms.items()}
            for g, arms in modes_by_group.items()
        },
    }
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== STUDY 1 3-WAY GENERATION COMPLETE ===")
    print(f"  Runtime: {elapsed}s | Total LLM calls: {summary['total_llm_calls']} | Errors/Fallbacks: {summary['total_fallbacks_or_errors']} | Truncations: {summary['total_truncations']}")
    print(f"  Ours vs EO matched prompts byte-identical: {summary['ours_vs_eo_matched_llm_prompts_identical']}")
    print(f"  Blind pack leakage hits: {pack_leaks}")
    print("  Main 28 modes :", summary["modes_main_28"])
    print("  Defer 2 modes :", summary["modes_defer_2_separate"])
    for g, arms in summary["modes_by_group"].items():
        print(f"    {g:24s}: Ours={arms['Ours']} | EO={arms['EmotionOnly']} | DLLM={arms['Direct_LLM']}")


if __name__ == "__main__":
    main()
