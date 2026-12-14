"""Comprehensive statistical analysis for Task 5 (53-sample A/B/C comparison).

Reads the isolated Task 5 JSONL outputs and frozen metadata, computes all cohort-separated
metrics, A->B / B->C / A->C transitions, confidence/calibration differences, timing
breakdowns, and policy audit tables, and writes `outputs/task5_summary.json`.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import (
    DEFAULT_CONFIG_SNAPSHOT_PATH,
    DEFAULT_MANIFEST_PATH,
    EKMAN_7_ORDER,
    TASK5_OUT_DIR,
)
from ie_demo_pilot.task5_visual_model_comparison.run_task5_comparison import (
    DIAG_OUT_JSONL,
    NEW_OUT_JSONL,
    RUN_META_JSON,
)

SUMMARY_OUT_JSON = TASK5_OUT_DIR / "task5_summary.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean(vals: list[float]) -> float | None:
    return round(float(np.mean(vals)), 4) if vals else None


def _timing_stats(vals: list[float]) -> dict[str, float | int]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "n": len(vals),
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def _multiclass_brier(dists: list[dict[str, float]], labels: list[str]) -> float | None:
    if not dists:
        return None
    scores = []
    for dist, gt in zip(dists, labels):
        sq = 0.0
        for cls in EKMAN_7_ORDER:
            p = float(dist.get(cls, 0.0))
            y = 1.0 if cls == gt else 0.0
            sq += (p - y) ** 2
        scores.append(sq)
    return round(float(np.mean(scores)), 4)


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float | None:
    if not y_true:
        return None
    present_labels = sorted(set(y_true))
    return round(float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)), 4)


def summarize_group_on_subset(rows: list[dict[str, Any]], g: str) -> dict[str, Any]:
    n_total = len(rows)
    valid_vis_rows = [r for r in rows if r["groups"][g]["visual_available"]]
    n_vis_valid = len(valid_vis_rows)

    vis_statuses = Counter(r["groups"][g]["visual_status"] for r in rows)
    vis_preds = [r["groups"][g]["visual_dominant"]["emotion"] for r in valid_vis_rows]
    vis_gts = [r["dataset_ekman"] for r in valid_vis_rows]
    vis_dists = [r["groups"][g]["visual_distribution"] for r in valid_vis_rows]

    vis_hit = sum(1 for p, y in zip(vis_preds, vis_gts) if p == y)

    fus_preds = [r["groups"][g]["fused_dominant"]["emotion"] for r in rows]
    fus_gts = [r["dataset_ekman"] for r in rows]
    fus_dists = [r["groups"][g]["fused_distribution"] for r in rows]
    fus_hit = sum(1 for p, y in zip(fus_preds, fus_gts) if p == y)

    av_cons_rows = [
        r for r in valid_vis_rows
        if r["shared_multimodal"]["audio_available"]
        and r["shared_multimodal"]["audio_dominant"] is not None
    ]
    av_cons = sum(
        1 for r in av_cons_rows
        if r["groups"][g]["visual_dominant"]["emotion"] == r["shared_multimodal"]["audio_dominant"]["emotion"]
    )
    clarity_pass = sum(1 for r in rows if r["groups"][g]["clarity_gate"]["passed"])

    ours_modes = Counter(r["groups"][g]["ours"]["mode"] for r in rows)
    eo_modes = Counter(r["groups"][g]["emotion_only"]["mode"] for r in rows)
    ours_actions = Counter(r["groups"][g]["ours"]["support_action"] for r in rows)
    eo_actions = Counter(r["groups"][g]["emotion_only"]["support_action"] for r in rows)

    return {
        "n_total": n_total,
        "visual_valid_n": n_vis_valid,
        "visual_status_counts": dict(sorted(vis_statuses.items())),
        "visual_matches_dataset": f"{vis_hit}/{n_vis_valid}",
        "visual_matches_dataset_rate": round(vis_hit / n_vis_valid, 4) if n_vis_valid else None,
        "visual_macro_f1_vs_dataset": _macro_f1(vis_gts, vis_preds),
        "visual_brier_vs_dataset": _multiclass_brier(vis_dists, vis_gts),
        "visual_confidence_profile": {
            "mean_top1_prob": _mean([r["groups"][g]["visual_dominant"]["probability"] for r in valid_vis_rows]),
            "mean_margin": _mean([r["groups"][g]["visual_margin"] for r in valid_vis_rows]),
            "mean_norm_entropy": _mean([r["groups"][g]["visual_norm_entropy"] for r in valid_vis_rows]),
            "mean_signal_quality": _mean([r["groups"][g]["visual_signal_quality"] for r in valid_vis_rows]),
        },
        "fused_matches_dataset": f"{fus_hit}/{n_total}",
        "fused_matches_dataset_rate": round(fus_hit / n_total, 4) if n_total else None,
        "fused_macro_f1_vs_dataset": _macro_f1(fus_gts, fus_preds),
        "fused_brier_vs_dataset": _multiclass_brier(fus_dists, fus_gts),
        "av_dominant_consistent": f"{av_cons}/{len(av_cons_rows)}",
        "av_dominant_consistent_rate": round(av_cons / len(av_cons_rows), 4) if av_cons_rows else None,
        "clarity_gate_passed": f"{clarity_pass}/{n_total}",
        "fusion_uncertainty_means": {
            "mean_entropy": _mean([r["groups"][g]["uncertainty"]["predictive_entropy"] for r in rows]),
            "mean_margin": _mean([r["groups"][g]["uncertainty"]["top_two_margin"] for r in rows]),
            "mean_conflict": _mean([
                r["groups"][g]["uncertainty"]["cross_modal_disagreement"]
                for r in rows
                if r["groups"][g]["uncertainty"]["cross_modal_disagreement"] is not None
            ]),
        },
        "ours_modes": {m: ours_modes.get(m, 0) for m in ("DIRECT", "TENTATIVE", "CONFIRM")},
        "emotion_only_modes": dict(sorted(eo_modes.items())),
        "ours_support_actions": dict(sorted(ours_actions.items())),
        "emotion_only_support_actions": dict(sorted(eo_actions.items())),
        "ab_mode_divergence": f"{sum(1 for r in rows if r['groups'][g]['ab_mode_diverged'])}/{n_total}",
    }


def summarize_diagnostic_blind_review(diag_rows: list[dict[str, Any]], g: str, stage: str) -> dict[str, Any]:
    if stage == "stage1_clean17":
        sub = [r for r in diag_rows if not r["human_blind_review"]["stage1_r2_contaminated_placeholder"]]
        skey = "stage1_5frames"
        note = (
            "Stage 1 excludes B13 (rank_15, R2 pre-review placeholder; n=17). "
            + ("IMPORTANT INPUT DIFFERENCE: Group B/C saw 16 frames whereas Stage 1 human reviewers saw 5 static frames." if g in ("B", "C") else "Same 5-frame input as Stage 1 human reviewers.")
        )
    else:
        sub = list(diag_rows)
        skey = "stage2_muted_video"
        note = "Stage 2 muted video primary benchmark (full n=18, 0 contamination)."

    valid_sub = [r for r in sub if r["groups"][g]["visual_available"]]
    n = len(valid_sub)
    vis_r1 = sum(1 for r in valid_sub if r["groups"][g]["visual_dominant"]["emotion"] == r["human_blind_review"][skey]["r1_emotion"])
    vis_r2 = sum(1 for r in valid_sub if r["groups"][g]["visual_dominant"]["emotion"] == r["human_blind_review"][skey]["r2_emotion"])
    vis_both = sum(
        1 for r in valid_sub
        if r["groups"][g]["visual_dominant"]["emotion"] == r["human_blind_review"][skey]["r1_emotion"]
        and r["groups"][g]["visual_dominant"]["emotion"] == r["human_blind_review"][skey]["r2_emotion"]
    )
    vis_any = sum(
        1 for r in valid_sub
        if r["groups"][g]["visual_dominant"]["emotion"] in (
            r["human_blind_review"][skey]["r1_emotion"],
            r["human_blind_review"][skey]["r2_emotion"],
        )
    )

    consensus = [
        r for r in valid_sub
        if r["human_blind_review"][skey]["r1_emotion"] == r["human_blind_review"][skey]["r2_emotion"]
        and r["human_blind_review"][skey]["r1_emotion"] != "cannot_judge"
    ]
    vis_cons = sum(
        1 for r in consensus
        if r["groups"][g]["visual_dominant"]["emotion"] == r["human_blind_review"][skey]["r1_emotion"]
    )
    fus_cons = sum(
        1 for r in consensus
        if r["groups"][g]["fused_dominant"]["emotion"] == r["human_blind_review"][skey]["r1_emotion"]
    )
    cons_gts = [r["human_blind_review"][skey]["r1_emotion"] for r in consensus]
    cons_vis_preds = [r["groups"][g]["visual_dominant"]["emotion"] for r in consensus]
    cons_vis_dists = [r["groups"][g]["visual_distribution"] for r in consensus]

    return {
        "stage": stage,
        "note": note,
        "valid_n": n,
        "human_consensus_decisive_n": len(consensus),
        "visual_matches_r1": f"{vis_r1}/{n}",
        "visual_matches_r2": f"{vis_r2}/{n}",
        "visual_matches_both_humans": f"{vis_both}/{n}",
        "visual_matches_at_least_one_human": f"{vis_any}/{n}",
        "visual_matches_human_consensus": f"{vis_cons}/{len(consensus)}",
        "visual_matches_human_consensus_rate": round(vis_cons / len(consensus), 4) if consensus else None,
        "visual_macro_f1_on_human_consensus": _macro_f1(cons_gts, cons_vis_preds),
        "visual_brier_on_human_consensus": _multiclass_brier(cons_vis_dists, cons_gts),
        "fused_matches_human_consensus": f"{fus_cons}/{len(consensus)}",
        "fused_matches_human_consensus_rate": round(fus_cons / len(consensus), 4) if consensus else None,
    }


def _compact_case_view(r: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "sample_id": r["sample_id"],
        "tag": r["tag"],
        "blind_id": r.get("blind_id"),
        "dataset_ekman": r["dataset_ekman"],
        "agreement_tier": r["agreement_tier"],
        "annotator_vote_count": r["annotator_vote_count"],
        "audio_dominant": r["shared_multimodal"]["audio_dominant"],
        "text_dominant": r["shared_multimodal"]["text_dominant"],
        "asr_transcript": r["shared_multimodal"]["asr_transcript"],
    }
    if "human_blind_review" in r:
        h = r["human_blind_review"]
        out["human_s1"] = [
            h["stage1_5frames"]["r1_emotion"],
            h["stage1_5frames"]["r2_emotion"],
            "CONTAMINATED_R2" if h["stage1_r2_contaminated_placeholder"] else "CLEAN",
        ]
        out["human_s2"] = [
            h["stage2_muted_video"]["r1_emotion"],
            h["stage2_muted_video"]["r2_emotion"],
        ]
    for g in ("A", "B", "C"):
        gg = r["groups"][g]
        out[g] = {
            "visual": gg["visual_dominant"],
            "visual_entropy": gg["visual_norm_entropy"],
            "fused": gg["fused_dominant"],
            "H": gg["uncertainty"]["predictive_entropy"],
            "M": gg["uncertainty"]["top_two_margin"],
            "C": gg["uncertainty"]["cross_modal_disagreement"],
            "clarity_passed": gg["clarity_gate"]["passed"],
            "ours_mode": gg["ours"]["mode"],
            "ours_action": gg["ours"]["support_action"],
            "ours_reasons": gg["ours"]["reasons"],
            "eo_action": gg["emotion_only"]["support_action"],
        }
    return out


def compute_pairwise_transitions(
    rows: list[dict[str, Any]],
    g_from: str,
    g_to: str,
    reference_mode: str,
) -> dict[str, Any]:
    """Compare visual, fused, and policy changes from `g_from` to `g_to`.

    reference_mode:
      - 'dataset': reference label is `dataset_ekman`
      - 'stage2_consensus': reference label is Stage 2 consensus if decisive else None
    """
    vis_improved = []
    vis_regressed = []
    vis_changed_both_wrong = []
    vis_changed_no_ref = []
    fus_changed = []
    ours_changed = []
    eo_changed = []

    for r in rows:
        gf = r["groups"][g_from]
        gt = r["groups"][g_to]
        vf = gf["visual_dominant"]["emotion"] if gf["visual_available"] else None
        vt = gt["visual_dominant"]["emotion"] if gt["visual_available"] else None

        if reference_mode == "dataset":
            ref = r["dataset_ekman"]
        else:
            s2 = r["human_blind_review"]["stage2_muted_video"]
            ref = s2["r1_emotion"] if (s2["r1_emotion"] == s2["r2_emotion"] and s2["r1_emotion"] != "cannot_judge") else None

        if vf != vt:
            cv = _compact_case_view(r)
            cv["visual_transition"] = f"{vf} -> {vt}"
            cv["reference_label"] = ref
            if ref is None:
                vis_changed_no_ref.append(cv)
            elif vf != ref and vt == ref:
                vis_improved.append(cv)
            elif vf == ref and vt != ref:
                vis_regressed.append(cv)
            else:
                vis_changed_both_wrong.append(cv)

        ff = gf["fused_dominant"]["emotion"]
        ft = gt["fused_dominant"]["emotion"]
        if ff != ft:
            cv = _compact_case_view(r)
            cv["fused_transition"] = f"{ff} -> {ft}"
            fus_changed.append(cv)

        if (
            gf["ours"]["mode"] != gt["ours"]["mode"]
            or gf["ours"]["support_action"] != gt["ours"]["support_action"]
        ):
            cv = _compact_case_view(r)
            cv["ours_transition"] = f"{gf['ours']['mode']}/{gf['ours']['support_action']} -> {gt['ours']['mode']}/{gt['ours']['support_action']}"
            ours_changed.append(cv)

        if gf["emotion_only"]["support_action"] != gt["emotion_only"]["support_action"]:
            cv = _compact_case_view(r)
            cv["eo_transition"] = f"{gf['emotion_only']['support_action']} -> {gt['emotion_only']['support_action']}"
            eo_changed.append(cv)

    return {
        "pair": f"{g_from}->{g_to}",
        "reference_mode": reference_mode,
        "visual_improved_count": len(vis_improved),
        "visual_regressed_count": len(vis_regressed),
        "visual_changed_both_wrong_count": len(vis_changed_both_wrong),
        "visual_changed_no_ref_count": len(vis_changed_no_ref),
        "fused_changed_count": len(fus_changed),
        "ours_changed_count": len(ours_changed),
        "eo_changed_count": len(eo_changed),
        "visual_improved": vis_improved,
        "visual_regressed": vis_regressed,
        "visual_changed_both_wrong": vis_changed_both_wrong,
        "visual_changed_no_ref": vis_changed_no_ref,
        "fused_changed": fus_changed,
        "ours_changed": ours_changed,
        "eo_changed": eo_changed,
    }


def extract_diagnostic_special_subcohorts(diag_rows: list[dict[str, Any]]) -> dict[str, Any]:
    # 1. Both humans agreed even on Stage 1 (5f, clean n=17), yet Group A (HSEmotion 5f RGB) was wrong
    s1_human_agree_a_wrong = []
    # 2. Humans misjudged/disagreed on Stage 1 (5f, clean n=17) and revised to Stage 2 consensus
    s1_wrong_or_split_to_s2_consensus = []
    # 3. Known false cross-modal conflict samples (Audio == Stage 2 human consensus, yet Group A visual disagreed)
    known_false_conflict_cases = []
    # 4. Credible ambiguity cases (Stage 2 human disagreement/cannot_judge OR genuine Audio != Stage 2 human consensus)
    credible_ambiguity_cases = []

    for r in diag_rows:
        h = r["human_blind_review"]
        s1_clean = not h["stage1_r2_contaminated_placeholder"]
        s1 = h["stage1_5frames"]
        s2 = h["stage2_muted_video"]
        s1_cons = s1["r1_emotion"] if (s1_clean and s1["r1_emotion"] == s1["r2_emotion"] and s1["r1_emotion"] != "cannot_judge") else None
        s2_cons = s2["r1_emotion"] if (s2["r1_emotion"] == s2["r2_emotion"] and s2["r1_emotion"] != "cannot_judge") else None

        va = r["groups"]["A"]["visual_dominant"]["emotion"]
        aud = r["shared_multimodal"]["audio_dominant"]["emotion"] if r["shared_multimodal"]["audio_dominant"] else None

        if s1_cons is not None and va != s1_cons:
            s1_human_agree_a_wrong.append(_compact_case_view(r))

        if s1_clean and s2_cons is not None and (s1_cons is None or s1_cons != s2_cons):
            s1_wrong_or_split_to_s2_consensus.append(_compact_case_view(r))

        if s2_cons is not None and aud == s2_cons and va != s2_cons:
            known_false_conflict_cases.append(_compact_case_view(r))

        if s2_cons is None or (aud is not None and aud != s2_cons):
            cv = _compact_case_view(r)
            cv["ambiguity_evidence"] = (
                "stage2_human_disagreement_or_cannot_judge"
                if s2_cons is None
                else f"genuine_audio_vs_stage2_video_mismatch (audio={aud}, stage2_human={s2_cons})"
            )
            credible_ambiguity_cases.append(cv)

    return {
        "s1_5f_both_humans_agree_but_A_wrong": {
            "count": len(s1_human_agree_a_wrong),
            "cases": s1_human_agree_a_wrong,
        },
        "s1_5f_misjudged_or_split_then_s2_video_consensus": {
            "count": len(s1_wrong_or_split_to_s2_consensus),
            "cases": s1_wrong_or_split_to_s2_consensus,
        },
        "known_false_conflict_audio_matches_s2_consensus_but_A_wrong": {
            "count": len(known_false_conflict_cases),
            "cases": known_false_conflict_cases,
        },
        "credible_ambiguity_cases": {
            "count": len(credible_ambiguity_cases),
            "cases": credible_ambiguity_cases,
        },
    }


def summarize_timings(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "scope_note": "Offline replay latency measured on Apple Silicon Mac (not live streaming latency).",
        "n_samples": len(all_rows),
        "video_decode": _timing_stats([r["groups"]["A"]["timing_ms"]["video_decode_ms"] for r in all_rows]),
        "audio_text_shared": _timing_stats([r["shared_multimodal"]["audio_text_latency_ms"] for r in all_rows]),
    }
    for g in ("A", "B", "C"):
        out[f"group_{g}"] = {
            "yunet_detect_crop": _timing_stats([r["groups"][g]["timing_ms"]["yunet_detect_crop_ms"] for r in all_rows]),
            "preprocess": _timing_stats([r["groups"][g]["timing_ms"]["preprocess_ms"] for r in all_rows]),
            "model_forward_only": _timing_stats([r["groups"][g]["timing_ms"]["model_forward_ms"] for r in all_rows]),
            "total_offline_visual_pipeline": _timing_stats([r["groups"][g]["timing_ms"]["total_offline_visual_ms"] for r in all_rows]),
        }
    return out


def main() -> int:
    diag_rows = _load_jsonl(DIAG_OUT_JSONL)
    new_rows = _load_jsonl(NEW_OUT_JSONL)
    run_meta = json.loads(RUN_META_JSON.read_text(encoding="utf-8"))
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    cfg = json.loads(DEFAULT_CONFIG_SNAPSHOT_PATH.read_text(encoding="utf-8"))

    assert len(diag_rows) == 18 and len(new_rows) == 35

    new_high = [r for r in new_rows if r["agreement_tier"] == "high_agreement_5of5"]
    new_non_unam = [r for r in new_rows if r["agreement_tier"] == "non_unanimous_majority_3or4of5"]

    # Per-emotion breakdown on new_35
    per_emotion_new: dict[str, Any] = {}
    for emo in EKMAN_7_ORDER:
        sub = [r for r in new_rows if r["dataset_ekman"] == emo]
        per_emotion_new[emo] = {
            "n": len(sub),
            "A_vis_hit": sum(1 for r in sub if r["groups"]["A"]["visual_available"] and r["groups"]["A"]["visual_dominant"]["emotion"] == emo),
            "B_vis_hit": sum(1 for r in sub if r["groups"]["B"]["visual_available"] and r["groups"]["B"]["visual_dominant"]["emotion"] == emo),
            "C_vis_hit": sum(1 for r in sub if r["groups"]["C"]["visual_available"] and r["groups"]["C"]["visual_dominant"]["emotion"] == emo),
            "A_fus_hit": sum(1 for r in sub if r["groups"]["A"]["fused_dominant"]["emotion"] == emo),
            "B_fus_hit": sum(1 for r in sub if r["groups"]["B"]["fused_dominant"]["emotion"] == emo),
            "C_fus_hit": sum(1 for r in sub if r["groups"]["C"]["fused_dominant"]["emotion"] == emo),
            "A_ours_modes": dict(Counter(r["groups"]["A"]["ours"]["mode"] for r in sub)),
            "B_ours_modes": dict(Counter(r["groups"]["B"]["ours"]["mode"] for r in sub)),
            "C_ours_modes": dict(Counter(r["groups"]["C"]["ours"]["mode"] for r in sub)),
        }

    # On new_35, partition policy-audit buckets conservatively:
    # - Audio matches 5/5 dataset label (strong proxy for clear multimodal alignment, still pending visual blind review)
    # - Audio disagrees with dataset label OR non-unanimous 3-4/5 (credible ambiguity signal)
    new_audio_aligned_5of5 = [
        r for r in new_high
        if r["shared_multimodal"]["audio_dominant"] is not None
        and r["shared_multimodal"]["audio_dominant"]["emotion"] == r["dataset_ekman"]
    ]
    new_credible_ambig_proxy = [
        r for r in new_rows
        if (r["agreement_tier"] != "high_agreement_5of5")
        or (
            r["shared_multimodal"]["audio_dominant"] is not None
            and r["shared_multimodal"]["audio_dominant"]["emotion"] != r["dataset_ekman"]
        )
    ]

    summary = {
        "experiment": "Task 5 Offline Visual Model Comparison (HSEmotion 5f vs HSEmotion 16f vs MAE-DFER 16f)",
        "run_metadata": run_meta,
        "manifest_integrity": manifest["integrity_checks"],
        "new_35_diversity": manifest["new_stratified_35_diversity_summary"],
        "weights_sha256": {
            k: v["sha256"] for k, v in cfg["weights_and_checksums_sha256"].items()
        },
        "diagnostic_18": {
            "groups_dataset_and_policy": {g: summarize_group_on_subset(diag_rows, g) for g in ("A", "B", "C")},
            "blind_review_stage1_clean17": {g: summarize_diagnostic_blind_review(diag_rows, g, "stage1_clean17") for g in ("A", "B", "C")},
            "blind_review_stage2_full18": {g: summarize_diagnostic_blind_review(diag_rows, g, "stage2_full18") for g in ("A", "B", "C")},
            "transitions_vs_stage2_consensus": {
                "A_to_B": compute_pairwise_transitions(diag_rows, "A", "B", "stage2_consensus"),
                "B_to_C": compute_pairwise_transitions(diag_rows, "B", "C", "stage2_consensus"),
                "A_to_C": compute_pairwise_transitions(diag_rows, "A", "C", "stage2_consensus"),
            },
            "transitions_vs_dataset": {
                "A_to_B": compute_pairwise_transitions(diag_rows, "A", "B", "dataset"),
                "B_to_C": compute_pairwise_transitions(diag_rows, "B", "C", "dataset"),
                "A_to_C": compute_pairwise_transitions(diag_rows, "A", "C", "dataset"),
            },
            "special_subcohorts": extract_diagnostic_special_subcohorts(diag_rows),
            "all_18_compact": [_compact_case_view(r) for r in diag_rows],
        },
        "new_stratified_35": {
            "terminology_disclosure": "All label-match metrics on new_stratified_35 are agreement rates against EmotionTalk utterance-level dataset annotations (NOT visual-only human blind review ground truth).",
            "all_35": {g: summarize_group_on_subset(new_rows, g) for g in ("A", "B", "C")},
            "high_agreement_5of5_n21": {g: summarize_group_on_subset(new_high, g) for g in ("A", "B", "C")},
            "non_unanimous_3or4of5_n14": {g: summarize_group_on_subset(new_non_unam, g) for g in ("A", "B", "C")},
            "per_emotion_breakdown": per_emotion_new,
            "policy_audit_proxies": {
                "audio_aligned_5of5_proxy": {
                    "n": len(new_audio_aligned_5of5),
                    "note": "5/5 dataset label == audio dominant (proxy for clear alignment; lacks visual blind review -> unverified policy shifts remain pending human review).",
                    "groups": {g: summarize_group_on_subset(new_audio_aligned_5of5, g) for g in ("A", "B", "C")},
                },
                "credible_ambiguity_proxy": {
                    "n": len(new_credible_ambig_proxy),
                    "note": "3-4/5 non-unanimous annotators OR audio != dataset label.",
                    "groups": {g: summarize_group_on_subset(new_credible_ambig_proxy, g) for g in ("A", "B", "C")},
                },
            },
            "transitions_vs_dataset": {
                "A_to_B": compute_pairwise_transitions(new_rows, "A", "B", "dataset"),
                "B_to_C": compute_pairwise_transitions(new_rows, "B", "C", "dataset"),
                "A_to_C": compute_pairwise_transitions(new_rows, "A", "C", "dataset"),
            },
            "all_35_compact": [_compact_case_view(r) for r in new_rows],
        },
        "offline_timing_summary": {
            "all_53": summarize_timings(diag_rows + new_rows),
            "diagnostic_18": summarize_timings(diag_rows),
            "new_stratified_35": summarize_timings(new_rows),
        },
    }

    SUMMARY_OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Summary saved to {SUMMARY_OUT_JSON}")

    # Concise stdout highlights
    print("\n=== DIAGNOSTIC 18 HIGHLIGHTS ===")
    for g in ("A", "B", "C"):
        d = summary["diagnostic_18"]["groups_dataset_and_policy"][g]
        s1 = summary["diagnostic_18"]["blind_review_stage1_clean17"][g]
        s2 = summary["diagnostic_18"]["blind_review_stage2_full18"][g]
        print(
            f"  Group {g}: vis_ds={d['visual_matches_dataset']} | S1_cons={s1['visual_matches_human_consensus']} "
            f"| S2_cons={s2['visual_matches_human_consensus']} | fus_S2_cons={s2['fused_matches_human_consensus']} "
            f"| AV={d['av_dominant_consistent']} | clarity={d['clarity_gate_passed']} "
            f"| Ours={d['ours_modes']} | H={d['fusion_uncertainty_means']['mean_entropy']} "
            f"M={d['fusion_uncertainty_means']['mean_margin']} C={d['fusion_uncertainty_means']['mean_conflict']}"
        )

    print("\n=== NEW STRATIFIED 35 HIGHLIGHTS (Dataset Label Agreement) ===")
    for sub_name in ("all_35", "high_agreement_5of5_n21", "non_unanimous_3or4of5_n14"):
        print(f"  -- {sub_name} --")
        for g in ("A", "B", "C"):
            d = summary["new_stratified_35"][sub_name][g]
            print(
                f"    Group {g}: vis_ds={d['visual_matches_dataset']} ({d['visual_matches_dataset_rate']}) "
                f"F1={d['visual_macro_f1_vs_dataset']} Brier={d['visual_brier_vs_dataset']} "
                f"| fus_ds={d['fused_matches_dataset']} ({d['fused_matches_dataset_rate']}) "
                f"| AV={d['av_dominant_consistent']} | clarity={d['clarity_gate_passed']} "
                f"| Ours={d['ours_modes']} | vis_top1={d['visual_confidence_profile']['mean_top1_prob']} "
                f"vis_H={d['visual_confidence_profile']['mean_norm_entropy']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
