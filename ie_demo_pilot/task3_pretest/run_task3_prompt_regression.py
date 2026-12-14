"""Live qwen3.7-plus Regression Check on T3_11 (CONFIRM) and T3_03 (TENTATIVE vs DIRECT).

Reuses the EXACT frozen perception/fusion/decision snapshots from
`ie_demo_pilot/task3_pretest/outputs/task3_3way_results_12.jsonl` so the ONLY variable
changed is the isolated generation layer (`task3_realizer.py`).

Saves full before/after prompts, replies, and latency stats to:
  `ie_demo_pilot/task3_pretest/outputs/task3_prompt_regression_t3_11_t3_03.json`
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.llm_adapter import LLMAdapter
from affective.models import (
    AffectEstimate,
    AffectLabel,
    EpistemicStyle,
    HistoryRecord,
    InteractionStage,
    InterventionDecision,
    InterventionIntensity,
    InterventionMode,
    PolicyContext,
    Privacy,
    SupportAction,
    TimePressure,
    UncertaintyProfile,
    UserNeed,
)
from ie_demo_pilot.task3_pretest.task3_realizer import generate_policy_reply

RESULTS_12_JSONL = Path(__file__).resolve().parent / "outputs" / "task3_3way_results_12.jsonl"
REGRESSION_OUT_JSON = Path(__file__).resolve().parent / "outputs" / "task3_prompt_regression_t3_11_t3_03.json"


def _load_row(scenario_id: str) -> dict[str, Any]:
    for line in RESULTS_12_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["scenario_id"] == scenario_id:
            return row
    raise KeyError(f"Scenario not found: {scenario_id}")


def _reconstruct_inputs(row: dict[str, Any]) -> tuple[AffectEstimate, UncertaintyProfile, PolicyContext]:
    fus = row["fusion"]
    dist = {AffectLabel(k): float(v) for k, v in fus["distribution"].items()}
    affect = AffectEstimate(
        distribution=dist,
        valence=float(fus["valence"]),
        arousal=float(fus["arousal"]),
        dominance=None,
    )
    u = fus["uncertainty"]
    unc = UncertaintyProfile(
        predictive_entropy=float(u["predictive_entropy"]),
        top_two_margin=float(u["top_two_margin"]),
        signal_quality=float(u["signal_quality"]),
        data_coverage=float(u["data_coverage"]),
        missingness=max(0.0, min(1.0, 1.0 - float(u["data_coverage"]))),
        ensemble_variance=0.0,
        temporal_instability=0.0,
        cross_modal_disagreement=float(u["cross_modal_disagreement"]) if u["cross_modal_disagreement"] is not None else None,
        reasons=("reconstructed_from_frozen_task3_v1_snapshot",),
    )
    c = row["context"]
    ctx = PolicyContext(
        privacy=Privacy(c["privacy"]),
        time_pressure=TimePressure(c["time_pressure"]),
        interaction_stage=InteractionStage(c["interaction_stage"]),
        receptive=bool(c["receptive"]),
        user_initiated=bool(c["user_initiated"]),
        safety_allows_intervention=bool(c["safety_allows_intervention"]),
        user_need=UserNeed(c["user_need"]),
        history=HistoryRecord(),
    )
    return affect, unc, ctx


def _reconstruct_decision(cond_dict: dict[str, Any], policy_name: str) -> InterventionDecision:
    return InterventionDecision(
        mode=InterventionMode(cond_dict["mode"]),
        intensity=InterventionIntensity(cond_dict["intensity"]),
        support_action=SupportAction(cond_dict["support_action"]),
        epistemic_style=EpistemicStyle(cond_dict["epistemic_style"]),
        reasons=tuple(cond_dict["reasons"]),
        policy_name=policy_name,
        policy_version="task3_regression_frozen",
        calibration_status="FROZEN_FROM_TASK3_V1",
    )


def main() -> int:
    llm = LLMAdapter()
    ok, msg = llm.test_connection()
    if not ok:
        raise RuntimeError(f"LLM unavailable: {msg}")

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "llm_model": llm.config.model,
        "source_snapshot": str(RESULTS_12_JSONL),
        "cases": {},
    }

    for sid in ("T3_11", "T3_03"):
        row = _load_row(sid)
        affect, unc, ctx = _reconstruct_inputs(row)
        dec_ours = _reconstruct_decision(row["conditions"]["Ours"], "uncertainty_aware")
        dec_eo = _reconstruct_decision(row["conditions"]["EmotionOnly"], "emotion_only")
        transcript = str(row["asr_transcript"])
        ctx_cn = str(row["context_cn"])

        # Run 2 independent live draws to check stability (not a lucky single sample)
        ours_draws = [
            generate_policy_reply(
                llm=llm,
                condition="Ours",
                decision=dec_ours,
                affect=affect,
                uncertainty=unc,
                ctx=ctx,
                context_cn=ctx_cn,
                transcript=transcript,
            )
            for _ in range(2)
        ]
        eo_draws = [
            generate_policy_reply(
                llm=llm,
                condition="EmotionOnly",
                decision=dec_eo,
                affect=affect,
                uncertainty=None,
                ctx=ctx,
                context_cn=ctx_cn,
                transcript=transcript,
            )
            for _ in range(2)
        ]

        # Programmatic checks
        checks: dict[str, Any] = {}
        if sid == "T3_11":
            prompt_text = str((ours_draws[0]["prompt_sent"] or {}).get("user", ""))
            checks["confirm_prompt_hides_anger_label"] = ("anger" not in prompt_text.lower())
            checks["ours_replies_avoid_anger_leak"] = all(
                ("愤怒" not in d["reply"] and "生气" not in d["reply"] and "恼火" not in d["reply"])
                for d in ours_draws
            )
        if sid == "T3_03":
            checks["tentative_avoids_assertive_yiding"] = all(
                ("一定" not in d["reply"] and "肯定" not in d["reply"])
                for d in ours_draws
            )
            checks["tentative_differs_from_direct_v2"] = all(
                d["reply"] != eo_draws[0]["reply"] for d in ours_draws
            )
            checks["tentative_not_forced_question_mark"] = all(
                not d["reply"].rstrip().endswith(("？", "?")) for d in ours_draws
            )

        report["cases"][sid] = {
            "evidence_state": row["evidence_state"],
            "context_cn": ctx_cn,
            "asr_transcript": transcript,
            "frozen_fusion_dominant": row["fusion"]["dominant_emotion"],
            "frozen_uncertainty": row["fusion"]["uncertainty"],
            "ours_decision": {
                "mode": dec_ours.mode.value,
                "action": dec_ours.support_action.value,
                "intensity": dec_ours.intensity.value,
            },
            "emotion_only_decision": {
                "mode": dec_eo.mode.value,
                "action": dec_eo.support_action.value,
                "intensity": dec_eo.intensity.value,
            },
            "before_v1": {
                "Ours": row["conditions"]["Ours"]["generation"]["reply"],
                "EmotionOnly": row["conditions"]["EmotionOnly"]["generation"]["reply"],
                "Direct_LLM": row["conditions"]["Direct_LLM"]["reply"],
            },
            "after_v2": {
                "Ours_draws": ours_draws,
                "EmotionOnly_draws": eo_draws,
            },
            "checks": checks,
        }

    REGRESSION_OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved regression report: {REGRESSION_OUT_JSON}\n")
    for sid, c in report["cases"].items():
        print("=" * 80)
        print(f"{sid} | {c['evidence_state']} | {c['context_cn']} | ASR={c['asr_transcript']!r} | fused_dom={c['frozen_fusion_dominant']}")
        print(f"  [Before v1 Ours ({c['ours_decision']['mode']})]        : {c['before_v1']['Ours']}")
        print(f"  [Before v1 EmotionOnly ({c['emotion_only_decision']['mode']})]: {c['before_v1']['EmotionOnly']}")
        for idx, d in enumerate(c["after_v2"]["Ours_draws"], 1):
            print(f"  [After  v2 Ours #{idx} ({c['ours_decision']['mode']})]     : {d['reply']} (fallback={d['fallback_used']})")
        for idx, d in enumerate(c["after_v2"]["EmotionOnly_draws"], 1):
            print(f"  [After  v2 EO   #{idx} ({c['emotion_only_decision']['mode']})]   : {d['reply']} (fallback={d['fallback_used']})")
        print(f"  Checks: {c['checks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
