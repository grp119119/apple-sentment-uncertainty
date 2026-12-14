"""Task 5C: Strict Single-Variable Counterfactual Isolation on 53 Locked Samples.

Separately tests (fixing all other variables):
  - CF-1 (Text-only): sharpens flat text distribution (top=0.85) OR removes text (AV-only)
  - CF-2 (Threshold-only): sweeps `moderate_entropy` (0.50 -> 0.55 / 0.60 / 0.62 / 0.65)
  - CF-3 (Visual-weight-only): scales visual `signal_quality` weight (1.0 -> 0.7 / 0.5 / 0.35)
  - CF-4 (Visual-temperature-only): smooths visual probabilities via temperature T (1.0 -> 1.3 / 1.5 / 2.0)
  - Also measures TRUE Expected Calibration Error (ECE) alongside Brier Score (never equating flatness with calibration).

Strictly read-only on production code and historical logs; writes only to
`ie_demo_pilot/task5_visual_model_comparison/outputs/task5c_counterfactual_ablation.json`.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from affective.models import AffectLabel
from affective.perception.adapter import safe_fuse_records
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from affective.policy import PilotThresholds, UncertaintyAwarePolicy
from affective.uncertainty import brier_score, expected_calibration_error
from ie_demo_pilot.run_real_sample_ab import DEFAULT_POLICY_CONFIG, build_locked_controlled_context
from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import EKMAN_7_ORDER, TASK5_OUT_DIR
from ie_demo_pilot.task5_visual_model_comparison.run_task5_comparison import DIAG_OUT_JSONL, NEW_OUT_JSONL

BLIND_35_JSON = TASK5_OUT_DIR / "task5_new_35_blind_review_analysis.json"
DIAG_D_JSONL = TASK5_OUT_DIR / "task5_group_d_ferv39k_diagnostic_18.jsonl"
NEW_D_JSONL = TASK5_OUT_DIR / "task5_group_d_ferv39k_new_35.jsonl"
OUT_JSON = TASK5_OUT_DIR / "task5c_counterfactual_ablation.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _temp_scale_dist(dist: dict[str, float], temp: float) -> dict[AffectLabel, float]:
    if abs(temp - 1.0) < 1e-9:
        return {AffectLabel(k): float(dist[k]) for k in EKMAN_7_ORDER}
    vals = np.array([max(1e-6, float(dist[k])) for k in EKMAN_7_ORDER], dtype=np.float64)
    logits = np.log(vals) / float(temp)
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    return {AffectLabel(k): float(p) for k, p in zip(EKMAN_7_ORDER, probs)}


def _sharpen_text_dist(dist: dict[str, float], target_top: float = 0.85) -> dict[AffectLabel, float]:
    dom = max(EKMAN_7_ORDER, key=lambda k: float(dist[k]))
    rem = (1.0 - target_top) / (len(EKMAN_7_ORDER) - 1)
    return {AffectLabel(k): (target_top if k == dom else rem) for k in EKMAN_7_ORDER}


def _eval_config_on_rows(
    rows: list[dict[str, Any]],
    group_key: str,
    base_thresholds: PilotThresholds,
    locked_context: Any,
    text_mode: str = "baseline",      # "baseline" | "sharp_0.85" | "drop_text"
    mod_entropy: float | None = None,
    vis_weight_scale: float = 1.0,
    vis_temp: float = 1.0,
) -> list[dict[str, Any]]:
    t = dataclasses.replace(
        base_thresholds,
        moderate_entropy=(mod_entropy if mod_entropy is not None else base_thresholds.moderate_entropy),
    )
    policy = UncertaintyAwarePolicy(thresholds=t)
    now = time.time()
    results = []

    for r in rows:
        g = r["groups"][group_key]
        sm = r["shared_multimodal"]

        vis_mapped = _temp_scale_dist(g["visual_distribution"], vis_temp)
        vis_rec = PerceptionRecord(
            modality=PerceptionModality.VISUAL,
            source=PerceptionSource.OFFLINE_DATASET,
            model_name=f"cf_{group_key}",
            model_version="1.0",
            timestamp=now,
            raw_scores={},
            mapped_scores=vis_mapped,
            signal_quality=max(0.01, float(g["visual_signal_quality"]) * vis_weight_scale),
            available=bool(g["visual_available"]),
        )
        aud_rec = PerceptionRecord(
            modality=PerceptionModality.AUDIO,
            source=PerceptionSource.OFFLINE_DATASET,
            model_name="cf_audio",
            model_version="1.0",
            timestamp=now,
            raw_scores={},
            mapped_scores={AffectLabel(k): float(sm["audio_distribution"][k]) for k in EKMAN_7_ORDER},
            signal_quality=float(sm["audio_signal_quality"]),
            available=bool(sm["audio_available"]),
        )

        recs = [vis_rec, aud_rec]
        if text_mode != "drop_text":
            txt_mapped = (
                _sharpen_text_dist(sm["text_distribution"], 0.85)
                if text_mode == "sharp_0.85"
                else {AffectLabel(k): float(sm["text_distribution"][k]) for k in EKMAN_7_ORDER}
            )
            txt_rec = PerceptionRecord(
                modality=PerceptionModality.TEXT,
                source=PerceptionSource.OFFLINE_DATASET,
                model_name="cf_text",
                model_version="1.0",
                timestamp=now,
                raw_scores={},
                mapped_scores=txt_mapped,
                signal_quality=float(sm["text_signal_quality"]),
                available=bool(sm["text_available"]),
            )
            recs.append(txt_rec)

        fus = safe_fuse_records(recs)
        dec = policy.decide(fus.affect, fus.uncertainty, locked_context)
        results.append(
            {
                "sample_id": r["sample_id"],
                "tag": r["tag"],
                "fused_dominant": fus.affect.dominant_emotion.value,
                "fused_prob": round(float(fus.affect.distribution[fus.affect.dominant_emotion]), 4),
                "H": round(float(fus.uncertainty.predictive_entropy), 4),
                "M": round(float(fus.uncertainty.top_two_margin), 4),
                "C": round(float(fus.uncertainty.cross_modal_disagreement), 4) if fus.uncertainty.cross_modal_disagreement is not None else None,
                "mode": dec.mode.value,
                "action": dec.support_action.value,
                "reasons": list(dec.reasons),
            }
        )
    return results


def _summarize_policy_split(
    eval_rows: list[dict[str, Any]],
    clear_ids: set[str],
    ambig_ids: set[str],
    gt_by_sid: dict[str, str],
) -> dict[str, Any]:
    clear_modes = Counter()
    ambig_modes = Counter()
    ambig_direct_tags = []
    clear_direct_tags = []
    fus_hit_clear = 0
    fus_hit_all = 0
    all_n = 0

    for er in eval_rows:
        sid = er["sample_id"]
        gt = gt_by_sid.get(sid)
        if gt:
            all_n += 1
            if er["fused_dominant"] == gt:
                fus_hit_all += 1
        if sid in clear_ids:
            clear_modes[er["mode"]] += 1
            if gt and er["fused_dominant"] == gt:
                fus_hit_clear += 1
            if er["mode"] == "DIRECT":
                clear_direct_tags.append(er["tag"])
        elif sid in ambig_ids:
            ambig_modes[er["mode"]] += 1
            if er["mode"] == "DIRECT":
                ambig_direct_tags.append(er["tag"])

    return {
        "clear_n": len(clear_ids),
        "clear_ours": {m: clear_modes.get(m, 0) for m in ("DIRECT", "TENTATIVE", "CONFIRM")},
        "clear_direct_tags": clear_direct_tags,
        "clear_fused_hit": f"{fus_hit_clear}/{len(clear_ids)}",
        "ambig_n": len(ambig_ids),
        "ambig_ours": {m: ambig_modes.get(m, 0) for m in ("DIRECT", "TENTATIVE", "CONFIRM")},
        "ambig_direct_leak_tags": ambig_direct_tags,
        "all_fused_hit": f"{fus_hit_all}/{all_n}",
    }


def main() -> int:
    policy_cfg = load_policy_configuration(DEFAULT_POLICY_CONFIG)
    base_thresholds = policy_cfg.thresholds
    locked_context = build_locked_controlled_context()

    diag_rows = _load_jsonl(DIAG_OUT_JSONL)
    new_rows = _load_jsonl(NEW_OUT_JSONL)
    diag_d = {r["sample_id"]: r["group_D"] for r in _load_jsonl(DIAG_D_JSONL)}
    new_d = {r["sample_id"]: r["group_D"] for r in _load_jsonl(NEW_D_JSONL)}
    for r in diag_rows:
        r["groups"]["D"] = diag_d[r["sample_id"]]
    for r in new_rows:
        r["groups"]["D"] = new_d[r["sample_id"]]

    blind35 = json.loads(BLIND_35_JSON.read_text(encoding="utf-8"))
    human35_by_sid = {r["sample_id"]: r for r in blind35["per_sample_full_table"]}

    # 1. TRUE Calibration Metrics (ECE + Brier) on new_35 vs human visual blind review
    cal_report: dict[str, Any] = {}
    gts_new35_human = [AffectLabel(human35_by_sid[r["sample_id"]]["human_vis"]) for r in new_rows]
    for g in ("A", "B", "C", "D"):
        dists = [{AffectLabel(k): float(r["groups"][g]["visual_distribution"][k]) for k in EKMAN_7_ORDER} for r in new_rows]
        accs = [int(r["groups"][g]["visual_dominant"]["emotion"] == human35_by_sid[r["sample_id"]]["human_vis"]) for r in new_rows]
        confs = [float(r["groups"][g]["visual_dominant"]["probability"]) for r in new_rows]
        cal_report[f"group_{g}"] = {
            "accuracy_vs_human35": round(float(np.mean(accs)), 4),
            "mean_confidence": round(float(np.mean(confs)), 4),
            "overconfidence_gap_conf_minus_acc": round(float(np.mean(confs) - np.mean(accs)), 4),
            "ece_10bin": round(float(expected_calibration_error(dists, gts_new35_human, bins=10)), 4),
            "brier": round(float(brier_score(dists, gts_new35_human)), 4),
        }
    for temp in (1.3, 1.5, 2.0):
        dists_ct = [_temp_scale_dist(r["groups"]["C"]["visual_distribution"], temp) for r in new_rows]
        confs_ct = [max(d.values()) for d in dists_ct]
        accs_ct = [int(max(d, key=d.get).value == human35_by_sid[r["sample_id"]]["human_vis"]) for d, r in zip(dists_ct, new_rows)]
        cal_report[f"group_C_T{temp}"] = {
            "accuracy_vs_human35": round(float(np.mean(accs_ct)), 4),
            "mean_confidence": round(float(np.mean(confs_ct)), 4),
            "overconfidence_gap_conf_minus_acc": round(float(np.mean(confs_ct) - np.mean(accs_ct)), 4),
            "ece_10bin": round(float(expected_calibration_error(dists_ct, gts_new35_human, bins=10)), 4),
            "brier": round(float(brier_score(dists_ct, gts_new35_human)), 4),
        }

    # Define clear vs credible-ambiguity splits for BOTH cohorts
    diag_s2_gt: dict[str, str] = {}
    diag_clear_ids: set[str] = set()
    diag_ambig_ids: set[str] = set()
    for r in diag_rows:
        sid = r["sample_id"]
        s2 = r["human_blind_review"]["stage2_muted_video"]
        s2_cons = s2["r1_emotion"] if (s2["r1_emotion"] == s2["r2_emotion"] and s2["r1_emotion"] != "cannot_judge") else None
        if s2_cons:
            diag_s2_gt[sid] = s2_cons
        aud = r["shared_multimodal"]["audio_dominant"]["emotion"]
        if s2_cons is not None and aud == s2_cons:
            diag_clear_ids.add(sid)
        else:
            diag_ambig_ids.add(sid)

    new_human_gt: dict[str, str] = {}
    new_clear_ids: set[str] = set()
    new_ambig_ids: set[str] = set()
    for r in new_rows:
        sid = r["sample_id"]
        h = human35_by_sid[sid]
        new_human_gt[sid] = h["human_vis"]
        aud = r["shared_multimodal"]["audio_dominant"]["emotion"]
        if h["visually_clear"] and h["human_vis"] == aud:
            new_clear_ids.add(sid)
        else:
            new_ambig_ids.add(sid)

    # 2. Exact Single-Variable Isolation on Key Case Studies (task1_pilot, new_11, rank_02, new_27, new_30, new_03)
    key_diag_tags = {"task1_pilot", "rank_02", "rank_08", "rank_15", "rank_17"}
    key_new_tags = {"new_03_joy_5of5", "new_11_anger_5of5", "new_27_disgust_5of5", "new_30_disgust_maj", "new_32_neutral_5of5"}

    single_var_experiments = [
        ("baseline", dict(text_mode="baseline", mod_entropy=0.50, vis_weight_scale=1.0, vis_temp=1.0)),
        ("CF1a_text_sharp_0.85_ONLY", dict(text_mode="sharp_0.85", mod_entropy=0.50, vis_weight_scale=1.0, vis_temp=1.0)),
        ("CF1b_drop_text_AV_ONLY", dict(text_mode="drop_text", mod_entropy=0.50, vis_weight_scale=1.0, vis_temp=1.0)),
        ("CF2a_mod_entropy_0.55_ONLY", dict(text_mode="baseline", mod_entropy=0.55, vis_weight_scale=1.0, vis_temp=1.0)),
        ("CF2b_mod_entropy_0.60_ONLY", dict(text_mode="baseline", mod_entropy=0.60, vis_weight_scale=1.0, vis_temp=1.0)),
        ("CF2c_mod_entropy_0.62_ONLY", dict(text_mode="baseline", mod_entropy=0.62, vis_weight_scale=1.0, vis_temp=1.0)),
        ("CF2d_mod_entropy_0.65_ONLY", dict(text_mode="baseline", mod_entropy=0.65, vis_weight_scale=1.0, vis_temp=1.0)),
        ("CF3a_vis_weight_0.70_ONLY", dict(text_mode="baseline", mod_entropy=0.50, vis_weight_scale=0.70, vis_temp=1.0)),
        ("CF3b_vis_weight_0.50_ONLY", dict(text_mode="baseline", mod_entropy=0.50, vis_weight_scale=0.50, vis_temp=1.0)),
        ("CF3c_vis_weight_0.35_ONLY", dict(text_mode="baseline", mod_entropy=0.50, vis_weight_scale=0.35, vis_temp=1.0)),
        ("CF4a_vis_temp_1.5_ONLY", dict(text_mode="baseline", mod_entropy=0.50, vis_weight_scale=1.0, vis_temp=1.5)),
        ("CF4b_vis_temp_2.0_ONLY", dict(text_mode="baseline", mod_entropy=0.50, vis_weight_scale=1.0, vis_temp=2.0)),
        # Clean 2-knob combinations for reference
        ("COMBO_w0.5_H0.62", dict(text_mode="baseline", mod_entropy=0.62, vis_weight_scale=0.50, vis_temp=1.0)),
        ("COMBO_T1.5_w0.5_H0.62", dict(text_mode="baseline", mod_entropy=0.62, vis_weight_scale=0.50, vis_temp=1.5)),
        ("COMBO_T1.5_H0.62", dict(text_mode="baseline", mod_entropy=0.62, vis_weight_scale=1.0, vis_temp=1.5)),
        ("COMBO_w0.5_textSharp0.85", dict(text_mode="sharp_0.85", mod_entropy=0.50, vis_weight_scale=0.50, vis_temp=1.0)),
    ]

    sweep_summary: dict[str, Any] = {"A": {}, "C": {}}
    case_traces: dict[str, dict[str, dict[str, Any]]] = {"A": {}, "C": {}}

    for g in ("A", "C"):
        for exp_name, kwargs in single_var_experiments:
            if g == "A" and kwargs["vis_temp"] != 1.0:
                continue
            d_eval = _eval_config_on_rows(diag_rows, g, base_thresholds, locked_context, **kwargs)
            n_eval = _eval_config_on_rows(new_rows, g, base_thresholds, locked_context, **kwargs)
            sweep_summary[g][exp_name] = {
                "params": kwargs,
                "diagnostic_18": _summarize_policy_split(d_eval, diag_clear_ids, diag_ambig_ids, diag_s2_gt),
                "new_35_human": _summarize_policy_split(n_eval, new_clear_ids, new_ambig_ids, new_human_gt),
            }
            for er in d_eval:
                if er["tag"] in key_diag_tags:
                    case_traces[g].setdefault(er["tag"], {})[exp_name] = {
                        "fus": er["fused_dominant"], "H": er["H"], "M": er["M"], "C": er["C"], "mode": er["mode"]
                    }
            for er in n_eval:
                if er["tag"] in key_new_tags:
                    case_traces[g].setdefault(er["tag"], {})[exp_name] = {
                        "fus": er["fused_dominant"], "H": er["H"], "M": er["M"], "C": er["C"], "mode": er["mode"]
                    }

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "true_calibration_metrics_new35_vs_human": cal_report,
        "cohort_split_sizes": {
            "diagnostic_18_clear_av_s2_aligned": len(diag_clear_ids),
            "diagnostic_18_credible_ambig": len(diag_ambig_ids),
            "new_35_clear_vis_and_av_aligned": len(new_clear_ids),
            "new_35_credible_ambig": len(new_ambig_ids),
        },
        "single_variable_and_combo_sweeps": sweep_summary,
        "key_case_single_var_traces": case_traces,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== 1. TRUE CALIBRATION (ECE + BRIER + OVERCONFIDENCE) ON NEW 35 VS HUMAN ===")
    for k, v in cal_report.items():
        print(f"  {k:14s}: acc={v['accuracy_vs_human35']:.3f} mean_conf={v['mean_confidence']:.3f} gap={v['overconfidence_gap_conf_minus_acc']:+.3f} ECE={v['ece_10bin']:.4f} Brier={v['brier']:.4f}")

    print("\n=== 2. SINGLE-VARIABLE ISOLATION ON KEY CASES (GROUP C: MAE-DFER DFEW Fold 1) ===")
    for tag in ["task1_pilot", "new_11_anger_5of5", "rank_02", "new_27_disgust_5of5", "new_30_disgust_maj", "new_03_joy_5of5"]:
        print(f"  -- {tag} --")
        for exp in ["baseline", "CF1a_text_sharp_0.85_ONLY", "CF1b_drop_text_AV_ONLY", "CF2b_mod_entropy_0.60_ONLY", "CF2c_mod_entropy_0.62_ONLY", "CF3b_vis_weight_0.50_ONLY", "CF4a_vis_temp_1.5_ONLY"]:
            tr = case_traces["C"][tag][exp]
            print(f"    {exp:28s}: fus={tr['fus']:8s} H={tr['H']:.4f} M={tr['M']:.4f} C={tr['C']:.4f} -> {tr['mode']}")

    print("\n=== 3. FULL COHORT SWEEP (CLEAR DIRECT vs AMBIG LEAK) ===")
    for g in ("A", "C"):
        print(f"\n  *** GROUP {g} ***")
        for exp, data in sweep_summary[g].items():
            d = data["diagnostic_18"]
            n = data["new_35_human"]
            print(
                f"    {exp:28s} | DIAG(clr8={d['clear_ours']['DIRECT']}D/{d['clear_ours']['TENTATIVE']}T/{d['clear_ours']['CONFIRM']}C, amb10_DIR={d['ambig_ours']['DIRECT']}, fus={d['all_fused_hit']}) "
                f"| NEW35(clr8={n['clear_ours']['DIRECT']}D/{n['clear_ours']['TENTATIVE']}T/{n['clear_ours']['CONFIRM']}C, amb27_DIR={n['ambig_ours']['DIRECT']} {n['ambig_direct_leak_tags']}, amb27_CONF={n['ambig_ours']['CONFIRM']}, fus={n['all_fused_hit']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
