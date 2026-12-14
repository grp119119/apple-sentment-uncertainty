"""Task 4 Exploratory Human Visual Blind Review Unblinding & Diagnostic Analysis.

Read-only post-lock analysis script:
  - Does NOT modify production code (`affective/*`), thresholds, fusion weights,
    or any raw review exports / blind_review_kit / blind_id_key files.
  - Reads:
      1. Reviewer 1 formal export: `ie_demo_pilot/blind_review_app/results/real/reviewer_1/reviewer_1_blind_review_v2.{csv,json}`
      2. Reviewer 2 actual export (logged into `sim_reviewer_2` by account-code mix-up;
         explicitly audited and disclosed): `ie_demo_pilot/blind_review_app/results/simulated/sim_reviewer_2/sim_reviewer_2_blind_review_v2.{csv,json}`
      3. Blind ID mapping: `ie_demo_pilot/outputs/visual_audit/blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json`
      4. Task 4 visual audit log: `ie_demo_pilot/outputs/visual_audit/task4_visual_per_frame_audit.jsonl`
  - Computes:
      - Data provenance & contamination audit (specifically flagging R2 Stage 1 pos=2
        unmodified placeholder from pre-review C4 Chrome test, and confirming Stage 2
        primary diagnostic stage is 18/18 clean human responses).
      - Inter-rater agreement (raw agreement, cannot_judge counts, disagreements,
        descriptive Cohen's kappa) for Stage 2 (primary, 18/18) and Stage 1 (both
        clean 17/18 and full 18/18 sensitivity check).
      - Within-reviewer Stage 1 -> Stage 2 shifts (with explicit order-confound boundary).
      - Unblinded human-vs-model & human-vs-EmotionTalk diagnostic comparison across
        all 18 items and key subsets (`task2_excluded_16`, `task2_angry_8`, `task2_happy_5`,
        `task2_neutral_2`, plus `rank_17` clear control and `task1_pilot` control).
  - Writes structured JSON summary to:
      `ie_demo_pilot/outputs/visual_audit/task4_human_blind_review_analysis.json`
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_RESULTS_DIR = ROOT_DIR / "ie_demo_pilot" / "blind_review_app" / "results"
AUDIT_DIR = ROOT_DIR / "ie_demo_pilot" / "outputs" / "visual_audit"

R1_CSV = APP_RESULTS_DIR / "real" / "reviewer_1" / "reviewer_1_blind_review_v2.csv"
R1_JSON = APP_RESULTS_DIR / "real" / "reviewer_1" / "reviewer_1_blind_review_v2.json"
R2_CSV = APP_RESULTS_DIR / "simulated" / "sim_reviewer_2" / "sim_reviewer_2_blind_review_v2.csv"
R2_JSON = APP_RESULTS_DIR / "simulated" / "sim_reviewer_2" / "sim_reviewer_2_blind_review_v2.json"

BLIND_KEY_PATH = AUDIT_DIR / "blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json"
PER_FRAME_JSONL = AUDIT_DIR / "task4_visual_per_frame_audit.jsonl"
OUTPUT_JSON = AUDIT_DIR / "task4_human_blind_review_analysis.json"

BLIND_IDS = [f"B{i:02d}" for i in range(1, 19)]


def cohens_kappa(y1: list[str], y2: list[str]) -> float | None:
    assert len(y1) == len(y2)
    n = len(y1)
    if n == 0:
        return None
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    labels = set(c1.keys()) | set(c2.keys())
    pe = sum((c1[lbl] / n) * (c2[lbl] / n) for lbl in labels)
    if abs(1.0 - pe) < 1e-12:
        return None
    return round((po - pe) / (1.0 - pe), 4)


def load_csv_by_bid(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {row["blind_id"]: row for row in csv.DictReader(f)}


def verify_csv_json_parity(csv_map: dict[str, dict[str, str]], jdoc: dict[str, Any]) -> None:
    assert jdoc["schema_version"] == "task4_blind_review_v2"
    assert len(csv_map) == 18 and len(jdoc["items"]) == 18
    for item in jdoc["items"]:
        bid = item["blind_id"]
        cr = csv_map[bid]
        assert cr["emotion_from_5frames"] == item["stage1_5frames"]["emotion"]
        assert int(cr["confidence_5frames_1_to_5"]) == item["stage1_5frames"]["confidence_1_to_5"]
        assert cr["emotion_from_muted_video"] == item["stage2_muted_video"]["emotion"]
        assert int(cr["confidence_muted_video_1_to_5"]) == item["stage2_muted_video"]["confidence_1_to_5"]
        assert item["stage2_muted_video"]["playback"]["single_continuous_pass_completed"] is True
        assert item["stage2_muted_video"]["playback"]["coverage_gate_met"] is True


def compute_inter_rater(records: list[dict[str, Any]], stage_key: str) -> dict[str, Any]:
    y1 = [r[stage_key]["r1_emotion"] for r in records]
    y2 = [r[stage_key]["r2_emotion"] for r in records]
    n = len(records)
    raw_agree = sum(1 for a, b in zip(y1, y2) if a == b)
    r1_cj = [r["blind_id"] for r in records if r[stage_key]["r1_emotion"] == "cannot_judge"]
    r2_cj = [r["blind_id"] for r in records if r[stage_key]["r2_emotion"] == "cannot_judge"]
    both_cj = [r["blind_id"] for r in records if r[stage_key]["r1_emotion"] == "cannot_judge" and r[stage_key]["r2_emotion"] == "cannot_judge"]
    any_cj = sorted(set(r1_cj) | set(r2_cj))
    disagreements = [
        {
            "blind_id": r["blind_id"],
            "tag": r["tag"],
            "sample_id": r["sample_id"],
            "dataset_ekman": r["dataset_ekman"],
            "r1": r[stage_key]["r1_emotion"],
            "r2": r[stage_key]["r2_emotion"],
        }
        for r in records
        if r[stage_key]["r1_emotion"] != r[stage_key]["r2_emotion"]
    ]
    agreements = [
        {
            "blind_id": r["blind_id"],
            "tag": r["tag"],
            "sample_id": r["sample_id"],
            "dataset_ekman": r["dataset_ekman"],
            "agreed_emotion": r[stage_key]["r1_emotion"],
        }
        for r in records
        if r[stage_key]["r1_emotion"] == r[stage_key]["r2_emotion"]
    ]
    # Non-cannot_judge agreement (subset where both gave a concrete Ekman class)
    decisive = [r for r in records if r[stage_key]["r1_emotion"] != "cannot_judge" and r[stage_key]["r2_emotion"] != "cannot_judge"]
    dec_agree = sum(1 for r in decisive if r[stage_key]["r1_emotion"] == r[stage_key]["r2_emotion"])

    return {
        "n": n,
        "raw_agreement_count": raw_agree,
        "raw_agreement_rate": round(raw_agree / n, 4) if n else None,
        "r1_cannot_judge_count": len(r1_cj),
        "r1_cannot_judge_bids": r1_cj,
        "r2_cannot_judge_count": len(r2_cj),
        "r2_cannot_judge_bids": r2_cj,
        "both_cannot_judge_count": len(both_cj),
        "both_cannot_judge_bids": both_cj,
        "at_least_one_cannot_judge_count": len(any_cj),
        "at_least_one_cannot_judge_bids": any_cj,
        "disagreement_count": len(disagreements),
        "agreements": agreements,
        "disagreements": disagreements,
        "descriptive_cohens_kappa": cohens_kappa(y1, y2),
        "both_decisive_subset_n": len(decisive),
        "both_decisive_agreement_count": dec_agree,
        "both_decisive_agreement_rate": round(dec_agree / len(decisive), 4) if decisive else None,
        "r1_emotion_distribution": dict(sorted(Counter(y1).items())),
        "r2_emotion_distribution": dict(sorted(Counter(y2).items())),
        "r1_mean_confidence": round(statistics.mean(r[stage_key]["r1_confidence"] for r in records), 2) if n else None,
        "r2_mean_confidence": round(statistics.mean(r[stage_key]["r2_confidence"] for r in records), 2) if n else None,
        "r1_median_rt_ms": int(statistics.median(r[stage_key]["r1_response_time_ms"] for r in records)) if n else None,
        "r2_median_rt_ms": int(statistics.median(r[stage_key]["r2_response_time_ms"] for r in records)) if n else None,
    }


def compute_alignment_summary(records: list[dict[str, Any]], stage_key: str) -> dict[str, Any]:
    n = len(records)
    r1_hit_ds = sum(1 for r in records if r[stage_key]["r1_emotion"] == r["dataset_ekman"])
    r2_hit_ds = sum(1 for r in records if r[stage_key]["r2_emotion"] == r["dataset_ekman"])
    both_hit_ds = sum(
        1 for r in records
        if r[stage_key]["r1_emotion"] == r["dataset_ekman"] and r[stage_key]["r2_emotion"] == r["dataset_ekman"]
    )
    any_hit_ds = sum(
        1 for r in records
        if r[stage_key]["r1_emotion"] == r["dataset_ekman"] or r[stage_key]["r2_emotion"] == r["dataset_ekman"]
    )

    bgr_hit_ds = sum(1 for r in records if r["model"]["bgr_tight_visual"] == r["dataset_ekman"])
    rgb_hit_ds = sum(1 for r in records if r["model"]["rgb_tight_visual"] == r["dataset_ekman"])

    # Human agreement with visual model (regardless of dataset label)
    r1_hit_bgr = sum(1 for r in records if r[stage_key]["r1_emotion"] == r["model"]["bgr_tight_visual"])
    r2_hit_bgr = sum(1 for r in records if r[stage_key]["r2_emotion"] == r["model"]["bgr_tight_visual"])
    both_hit_bgr = sum(
        1 for r in records
        if r[stage_key]["r1_emotion"] == r["model"]["bgr_tight_visual"]
        and r[stage_key]["r2_emotion"] == r["model"]["bgr_tight_visual"]
    )

    r1_hit_rgb = sum(1 for r in records if r[stage_key]["r1_emotion"] == r["model"]["rgb_tight_visual"])
    r2_hit_rgb = sum(1 for r in records if r[stage_key]["r2_emotion"] == r["model"]["rgb_tight_visual"])
    both_hit_rgb = sum(
        1 for r in records
        if r[stage_key]["r1_emotion"] == r["model"]["rgb_tight_visual"]
        and r[stage_key]["r2_emotion"] == r["model"]["rgb_tight_visual"]
    )

    # Human unanimous consensus items (excluding both cannot_judge)
    unanimous_decisive = [
        r for r in records
        if r[stage_key]["r1_emotion"] == r[stage_key]["r2_emotion"]
        and r[stage_key]["r1_emotion"] != "cannot_judge"
    ]
    unanimous_matches_ds = [r["tag"] for r in unanimous_decisive if r[stage_key]["r1_emotion"] == r["dataset_ekman"]]
    unanimous_differs_ds = [
        {
            "tag": r["tag"],
            "blind_id": r["blind_id"],
            "sample_id": r["sample_id"],
            "human_consensus": r[stage_key]["r1_emotion"],
            "dataset_ekman": r["dataset_ekman"],
            "bgr_tight": r["model"]["bgr_tight_visual"],
            "rgb_tight": r["model"]["rgb_tight_visual"],
        }
        for r in unanimous_decisive
        if r[stage_key]["r1_emotion"] != r["dataset_ekman"]
    ]
    unanimous_matches_rgb = [r["tag"] for r in unanimous_decisive if r[stage_key]["r1_emotion"] == r["model"]["rgb_tight_visual"]]
    unanimous_rgb_misses = [
        {
            "tag": r["tag"],
            "blind_id": r["blind_id"],
            "sample_id": r["sample_id"],
            "human_consensus": r[stage_key]["r1_emotion"],
            "dataset_ekman": r["dataset_ekman"],
            "bgr_tight": r["model"]["bgr_tight_visual"],
            "rgb_tight": r["model"]["rgb_tight_visual"],
        }
        for r in unanimous_decisive
        if r[stage_key]["r1_emotion"] != r["model"]["rgb_tight_visual"]
    ]

    # Protocol Priority 1: Both humans say anger while visual model predicts non-anger (e.g., sadness/fear/surprise)
    both_anger_model_non_anger_bgr = [
        {
            "tag": r["tag"],
            "blind_id": r["blind_id"],
            "sample_id": r["sample_id"],
            "dataset_ekman": r["dataset_ekman"],
            "bgr_tight": r["model"]["bgr_tight_visual"],
            "rgb_tight": r["model"]["rgb_tight_visual"],
        }
        for r in records
        if r[stage_key]["r1_emotion"] == "anger"
        and r[stage_key]["r2_emotion"] == "anger"
        and r["model"]["bgr_tight_visual"] != "anger"
    ]
    both_anger_model_non_anger_rgb = [
        {
            "tag": r["tag"],
            "blind_id": r["blind_id"],
            "sample_id": r["sample_id"],
            "dataset_ekman": r["dataset_ekman"],
            "bgr_tight": r["model"]["bgr_tight_visual"],
            "rgb_tight": r["model"]["rgb_tight_visual"],
        }
        for r in records
        if r[stage_key]["r1_emotion"] == "anger"
        and r[stage_key]["r2_emotion"] == "anger"
        and r["model"]["rgb_tight_visual"] != "anger"
    ]

    return {
        "n": n,
        "vs_dataset_ekman": {
            "r1_hit": f"{r1_hit_ds}/{n}",
            "r2_hit": f"{r2_hit_ds}/{n}",
            "both_humans_hit": f"{both_hit_ds}/{n}",
            "at_least_one_human_hit": f"{any_hit_ds}/{n}",
            "model_bgr_tight_hit": f"{bgr_hit_ds}/{n}",
            "model_rgb_tight_hit": f"{rgb_hit_ds}/{n}",
        },
        "vs_visual_model": {
            "r1_matches_bgr_tight": f"{r1_hit_bgr}/{n}",
            "r2_matches_bgr_tight": f"{r2_hit_bgr}/{n}",
            "both_match_bgr_tight": f"{both_hit_bgr}/{n}",
            "r1_matches_rgb_tight": f"{r1_hit_rgb}/{n}",
            "r2_matches_rgb_tight": f"{r2_hit_rgb}/{n}",
            "both_match_rgb_tight": f"{both_hit_rgb}/{n}",
        },
        "human_unanimous_decisive": {
            "count": len(unanimous_decisive),
            "matches_dataset_count": len(unanimous_matches_ds),
            "matches_dataset_tags": unanimous_matches_ds,
            "differs_from_dataset": unanimous_differs_ds,
            "matches_rgb_tight_count": len(unanimous_matches_rgb),
            "matches_rgb_tight_tags": unanimous_matches_rgb,
            "rgb_tight_misses_human_consensus": unanimous_rgb_misses,
        },
        "protocol_priority1_both_anger_vs_model_non_anger": {
            "vs_bgr_tight_count": len(both_anger_model_non_anger_bgr),
            "vs_bgr_tight_cases": both_anger_model_non_anger_bgr,
            "vs_rgb_tight_count": len(both_anger_model_non_anger_rgb),
            "vs_rgb_tight_cases": both_anger_model_non_anger_rgb,
        },
    }


def main() -> int:
    r1_csv = load_csv_by_bid(R1_CSV)
    r2_csv = load_csv_by_bid(R2_CSV)
    r1_json = json.loads(R1_JSON.read_text(encoding="utf-8"))
    r2_json = json.loads(R2_JSON.read_text(encoding="utf-8"))

    verify_csv_json_parity(r1_csv, r1_json)
    verify_csv_json_parity(r2_csv, r2_json)

    r1_items = {it["blind_id"]: it for it in r1_json["items"]}
    r2_items = {it["blind_id"]: it for it in r2_json["items"]}

    key_doc = json.loads(BLIND_KEY_PATH.read_text(encoding="utf-8"))
    key_by_bid = {m["blind_id"]: m for m in key_doc["mapping"]}

    audit_by_bid: dict[str, dict[str, Any]] = {}
    with PER_FRAME_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            audit_by_bid[rec["blind_id"]] = rec

    # Identify exact R2 contaminated Stage 1 placeholder item(s)
    r2_s1_contaminated_bids: list[str] = []
    r2_s1_residual_note_reanswered_bids: list[str] = []
    for bid in BLIND_IDS:
        s1_r2 = r2_items[bid]["stage1_5frames"]
        if s1_r2["notes"] == "simB_s1_note_2" and s1_r2["revision_count"] == 0:
            r2_s1_contaminated_bids.append(bid)
        elif s1_r2["notes"] == "simB_s1_note_1" and s1_r2["revision_count"] >= 1:
            r2_s1_residual_note_reanswered_bids.append(bid)

    assert len(r2_s1_contaminated_bids) == 1, f"Expected 1 contaminated R2 Stage 1 item, got {r2_s1_contaminated_bids}"
    contaminated_bid = r2_s1_contaminated_bids[0]

    # Build unified per-sample records ordered by natural diagnostic order: Rank 1..16, Rank 17, Task 1
    def sort_key(bid: str) -> tuple[int, int]:
        m = key_by_bid[bid]
        if m["group"] == "task2_excluded":
            return (0, int(m["rank"]))
        if m["group"] == "task2_clear_control":
            return (1, int(m["rank"]))
        return (2, 0)

    ordered_bids = sorted(BLIND_IDS, key=sort_key)
    records: list[dict[str, Any]] = []
    for bid in ordered_bids:
        k = key_by_bid[bid]
        a = audit_by_bid[bid]
        i1 = r1_items[bid]
        i2 = r2_items[bid]
        s1_1, s2_1 = i1["stage1_5frames"], i1["stage2_muted_video"]
        s1_2, s2_2 = i2["stage1_5frames"], i2["stage2_muted_video"]

        bgr = a["conditions"]["bgr_tight"]
        rgb = a["conditions"]["rgb_tight"]

        records.append(
            {
                "blind_id": bid,
                "tag": k["tag"],
                "group": k["group"],
                "rank": k["rank"],
                "sample_id": k["sample_id"],
                "asr_transcript": a.get("asr_transcript", ""),
                "dataset_label": k["human_label"],
                "dataset_ekman": a["human_ekman"],
                "dataset_agreement": k["human_agreement"],
                "dataset_continuous_label": k["human_continuous_label"],
                "audio_dominant": a["audio_dominant"]["emotion"],
                "audio_prob": round(float(a["audio_dominant"]["probability"]), 4),
                "text_dominant": a["text_dominant"]["emotion"],
                "text_prob": round(float(a["text_dominant"]["probability"]), 4),
                "model": {
                    "bgr_tight_visual": bgr["visual_dominant"]["emotion"],
                    "bgr_tight_prob": round(float(bgr["visual_dominant"]["probability"]), 4),
                    "bgr_tight_fused": bgr["fused_dominant"]["emotion"],
                    "rgb_tight_visual": rgb["visual_dominant"]["emotion"],
                    "rgb_tight_prob": round(float(rgb["visual_dominant"]["probability"]), 4),
                    "rgb_tight_fused": rgb["fused_dominant"]["emotion"],
                    "rgb_frame_dominants": rgb["within_clip_visual_dynamics"]["frame_dominants"],
                    "rgb_adjacent_frame_tv_mean": rgb["within_clip_visual_dynamics"]["adjacent_frame_tv_mean"],
                    "rgb_within_clip_var": rgb["within_clip_visual_dynamics"]["within_clip_ensemble_variance"],
                    "bgr_conflict": bgr["uncertainty_production"]["cross_modal_disagreement"],
                    "rgb_conflict": rgb["uncertainty_production"]["cross_modal_disagreement"],
                },
                "stage1_r2_contaminated_placeholder": bid == contaminated_bid,
                "stage1_r2_reanswered_with_residual_note": bid in r2_s1_residual_note_reanswered_bids,
                "stage1_5frames": {
                    "r1_order": s1_1["presentation_order"],
                    "r1_emotion": s1_1["emotion"],
                    "r1_confidence": s1_1["confidence_1_to_5"],
                    "r1_notes": s1_1["notes"],
                    "r1_response_time_ms": s1_1["response_time_ms"],
                    "r2_order": s1_2["presentation_order"],
                    "r2_emotion": s1_2["emotion"],
                    "r2_confidence": s1_2["confidence_1_to_5"],
                    "r2_notes": s1_2["notes"],
                    "r2_response_time_ms": s1_2["response_time_ms"],
                    "r2_revision_count": s1_2["revision_count"],
                    "r2_submitted_at_utc": s1_2["last_submitted_at_utc"],
                    "agree": s1_1["emotion"] == s1_2["emotion"],
                },
                "stage2_muted_video": {
                    "r1_order": s2_1["presentation_order"],
                    "r1_emotion": s2_1["emotion"],
                    "r1_confidence": s2_1["confidence_1_to_5"],
                    "r1_notes": s2_1["notes"],
                    "r1_response_time_ms": s2_1["response_time_ms"],
                    "r1_play_count": s2_1["playback"]["play_count"],
                    "r1_coverage": s2_1["playback"]["watched_coverage_ratio"],
                    "r2_order": s2_2["presentation_order"],
                    "r2_emotion": s2_2["emotion"],
                    "r2_confidence": s2_2["confidence_1_to_5"],
                    "r2_notes": s2_2["notes"],
                    "r2_response_time_ms": s2_2["response_time_ms"],
                    "r2_play_count": s2_2["playback"]["play_count"],
                    "r2_coverage": s2_2["playback"]["watched_coverage_ratio"],
                    "video_duration_ms": s2_1["playback"]["server_ground_truth_duration_ms"],
                    "agree": s2_1["emotion"] == s2_2["emotion"],
                },
            }
        )

    clean_s1_records = [r for r in records if not r["stage1_r2_contaminated_placeholder"]]

    # Within-reviewer Stage 1 -> Stage 2 shift analysis
    r1_shifts = [
        {
            "tag": r["tag"],
            "blind_id": r["blind_id"],
            "dataset_ekman": r["dataset_ekman"],
            "s1": r["stage1_5frames"]["r1_emotion"],
            "s2": r["stage2_muted_video"]["r1_emotion"],
        }
        for r in records
        if r["stage1_5frames"]["r1_emotion"] != r["stage2_muted_video"]["r1_emotion"]
    ]
    r2_shifts_clean17 = [
        {
            "tag": r["tag"],
            "blind_id": r["blind_id"],
            "dataset_ekman": r["dataset_ekman"],
            "s1": r["stage1_5frames"]["r2_emotion"],
            "s2": r["stage2_muted_video"]["r2_emotion"],
        }
        for r in clean_s1_records
        if r["stage1_5frames"]["r2_emotion"] != r["stage2_muted_video"]["r2_emotion"]
    ]

    # Subsets for Stage 2 (primary) and Stage 1 (clean 17/18 + full 18/18)
    subsets = {
        "all_18": records,
        "task2_excluded_16": [r for r in records if r["group"] == "task2_excluded"],
        "task2_angry_8": [r for r in records if r["group"] == "task2_excluded" and r["dataset_ekman"] == "anger"],
        "task2_happy_5": [r for r in records if r["dataset_ekman"] == "joy"],
        "task2_neutral_2": [r for r in records if r["group"] == "task2_excluded" and r["dataset_ekman"] == "neutral"],
    }

    stage2_subsets = {
        name: {
            "inter_rater": compute_inter_rater(sub, "stage2_muted_video"),
            "alignment": compute_alignment_summary(sub, "stage2_muted_video"),
        }
        for name, sub in subsets.items()
    }

    stage1_clean_subsets = {
        name: {
            "inter_rater": compute_inter_rater([r for r in sub if not r["stage1_r2_contaminated_placeholder"]], "stage1_5frames"),
            "alignment": compute_alignment_summary([r for r in sub if not r["stage1_r2_contaminated_placeholder"]], "stage1_5frames"),
        }
        for name, sub in subsets.items()
    }
    stage1_full_all18 = {
        "inter_rater": compute_inter_rater(records, "stage1_5frames"),
        "alignment": compute_alignment_summary(records, "stage1_5frames"),
    }

    # Diagnostic categorization on Stage 2 (primary) for all 18 items
    # Classify each item transparently by what humans saw in muted video vs dataset label & rgb_tight
    diag_buckets: dict[str, list[dict[str, Any]]] = {
        "consensus_matches_dataset_and_rgb": [],
        "consensus_matches_dataset_but_rgb_wrong": [],
        "consensus_differs_from_dataset_matches_rgb": [],
        "consensus_differs_from_both_dataset_and_rgb": [],
        "inter_rater_disagreement_or_cannot_judge": [],
    }
    for r in records:
        e1 = r["stage2_muted_video"]["r1_emotion"]
        e2 = r["stage2_muted_video"]["r2_emotion"]
        ds = r["dataset_ekman"]
        rgb_e = r["model"]["rgb_tight_visual"]
        bgr_e = r["model"]["bgr_tight_visual"]
        brief = {
            "tag": r["tag"],
            "blind_id": r["blind_id"],
            "sample_id": r["sample_id"],
            "dataset_ekman": ds,
            "r1_s2": e1,
            "r2_s2": e2,
            "bgr_tight": bgr_e,
            "rgb_tight": rgb_e,
            "audio": r["audio_dominant"],
        }
        if e1 != e2 or e1 == "cannot_judge":
            diag_buckets["inter_rater_disagreement_or_cannot_judge"].append(brief)
        elif e1 == ds and e1 == rgb_e:
            diag_buckets["consensus_matches_dataset_and_rgb"].append(brief)
        elif e1 == ds and e1 != rgb_e:
            diag_buckets["consensus_matches_dataset_but_rgb_wrong"].append(brief)
        elif e1 != ds and e1 == rgb_e:
            diag_buckets["consensus_differs_from_dataset_matches_rgb"].append(brief)
        else:
            diag_buckets["consensus_differs_from_both_dataset_and_rgb"].append(brief)

    # Playback integrity check for both human sessions
    playback_audit = {}
    for label, jdoc in (("reviewer_1", r1_json), ("reviewer_2_via_sim_reviewer_2", r2_json)):
        pbs = [it["stage2_muted_video"]["playback"] for it in jdoc["items"]]
        playback_audit[label] = {
            "session_id": jdoc["session_id"],
            "reviewer_id_in_file": jdoc["reviewer_id"],
            "data_pool_in_file": jdoc["data_pool"],
            "started_at_utc": jdoc["started_at_utc"],
            "stage1_locked_at_utc": jdoc["stage1_locked_at_utc"],
            "completed_at_utc": jdoc["completed_at_utc"],
            "all_18_single_continuous_pass": all(p["single_continuous_pass_completed"] for p in pbs),
            "all_18_coverage_gate_met": all(p["coverage_gate_met"] for p in pbs),
            "min_coverage_ratio": min(p["watched_coverage_ratio"] for p in pbs),
            "max_play_count": max(p["play_count"] for p in pbs),
            "total_plays_across_18": sum(p["play_count"] for p in pbs),
            "total_seek_blocked": sum(p["seek_forward_blocked_count"] for p in pbs),
        }

    out = {
        "analysis_name": "Task 4 Exploratory Human Visual Blind Review Unblinding & Diagnostic Analysis",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": "task4_blind_review_v2",
        "methodological_boundaries": {
            "exploratory_case_scope": (
                "Exploratory diagnostic audit on 18 targeted EmotionTalk samples (16 Task 2 excluded + "
                "Rank 17 clear control + Task 1 control). Conclusions are strictly scoped to these 18 cases "
                "and not generalized as population-level FER benchmarks."
            ),
            "fixed_stage_order_boundary": (
                "Stage order was fixed (Stage 1 static 5-frame -> lock -> Stage 2 muted video). "
                "Independent per-stage random order reduces memory anchoring, but Stage 1 vs Stage 2 "
                "differences remain confounded by modality form, repeat-viewing familiarity, and fatigue."
            ),
            "primary_diagnostic_stage": "stage2_muted_video (per PROTOCOL.md Section 1)",
        },
        "data_provenance_and_audit_disclosure": {
            "reviewer_1_source": str(R1_CSV.relative_to(ROOT_DIR)),
            "reviewer_2_source": str(R2_CSV.relative_to(ROOT_DIR)),
            "two_independent_human_reviewers_confirmed_by_user": True,
            "reviewer_2_account_mixup_note": (
                "Human Reviewer 2 inadvertently logged in with `sim_reviewer_2` access code instead of `reviewer_2`. "
                "Prior to Reviewer 2's session, the Chrome C4 verification agent had submitted 2 placeholder items "
                "in `sim_reviewer_2` Stage 1 (pos=1 and pos=2 at 11:36 UTC)."
            ),
            "stage2_primary_contamination_count": 0,
            "stage1_r2_contaminated_placeholder_item": {
                "blind_id": contaminated_bid,
                "tag": key_by_bid[contaminated_bid]["tag"],
                "sample_id": key_by_bid[contaminated_bid]["sample_id"],
                "r2_stage1_order": r2_items[contaminated_bid]["stage1_5frames"]["presentation_order"],
                "r2_stage1_emotion": r2_items[contaminated_bid]["stage1_5frames"]["emotion"],
                "r2_stage1_revision_count": r2_items[contaminated_bid]["stage1_5frames"]["revision_count"],
                "r2_stage1_submitted_at_utc": r2_items[contaminated_bid]["stage1_5frames"]["last_submitted_at_utc"],
                "r2_stage1_notes": r2_items[contaminated_bid]["stage1_5frames"]["notes"],
                "handling": (
                    "Excluded from primary Stage 1 clean inter-rater stats (n=17/18); full 18/18 reported "
                    "alongside as sensitivity check. Stage 2 (primary diagnostic stage) is 100% clean (18/18)."
                ),
            },
            "stage1_r2_reanswered_with_residual_note_items": [
                {
                    "blind_id": bid,
                    "tag": key_by_bid[bid]["tag"],
                    "sample_id": key_by_bid[bid]["sample_id"],
                    "r2_stage1_order": r2_items[bid]["stage1_5frames"]["presentation_order"],
                    "r2_stage1_emotion": r2_items[bid]["stage1_5frames"]["emotion"],
                    "r2_stage1_revision_count": r2_items[bid]["stage1_5frames"]["revision_count"],
                    "r2_stage1_submitted_at_utc": r2_items[bid]["stage1_5frames"]["last_submitted_at_utc"],
                    "r2_stage1_notes": r2_items[bid]["stage1_5frames"]["notes"],
                }
                for bid in r2_s1_residual_note_reanswered_bids
            ],
            "playback_integrity_audit": playback_audit,
        },
        "stage2_primary_subsets": stage2_subsets,
        "stage1_clean17_subsets": stage1_clean_subsets,
        "stage1_full18_sensitivity": stage1_full_all18,
        "within_reviewer_stage1_to_stage2_shifts": {
            "r1_changed_count": len(r1_shifts),
            "r1_total": len(records),
            "r1_shifts": r1_shifts,
            "r2_clean17_changed_count": len(r2_shifts_clean17),
            "r2_clean17_total": len(clean_s1_records),
            "r2_clean17_shifts": r2_shifts_clean17,
        },
        "stage2_diagnostic_buckets_all18": {
            k: {"count": len(v), "cases": v} for k, v in diag_buckets.items()
        },
        "per_sample_table": records,
    }

    OUTPUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Concise console report
    print("=== DATA INTEGRITY & CONTAMINATION AUDIT ===")
    ci = out["data_provenance_and_audit_disclosure"]["stage1_r2_contaminated_placeholder_item"]
    print(f"R2 Stage 1 contaminated placeholder: {ci['blind_id']} ({ci['tag']} / {ci['sample_id']}), pos={ci['r2_stage1_order']}, emo={ci['r2_stage1_emotion']}, ts={ci['r2_stage1_submitted_at_utc']}")
    for ri in out["data_provenance_and_audit_disclosure"]["stage1_r2_reanswered_with_residual_note_items"]:
        print(f"R2 Stage 1 re-answered w/ residual note: {ri['blind_id']} ({ri['tag']} / {ri['sample_id']}), pos={ri['r2_stage1_order']}, emo={ri['r2_stage1_emotion']}, rev={ri['r2_stage1_revision_count']}, ts={ri['r2_stage1_submitted_at_utc']}")
    print("Playback audit:", json.dumps(playback_audit, ensure_ascii=False, indent=2))

    print("\n=== STAGE 2 (PRIMARY, MUTED VIDEO, n=18) ===")
    for name, block in stage2_subsets.items():
        ir = block["inter_rater"]
        al = block["alignment"]
        print(
            f"[{name}] agree={ir['raw_agreement_count']}/{ir['n']} ({ir['raw_agreement_rate']:.1%}), "
            f"cj=(R1:{ir['r1_cannot_judge_count']}, R2:{ir['r2_cannot_judge_count']}, any:{ir['at_least_one_cannot_judge_count']}), "
            f"kappa={ir['descriptive_cohens_kappa']} | "
            f"vs_ds={al['vs_dataset_ekman']} | vs_vis={al['vs_visual_model']}"
        )

    print("\n=== STAGE 1 (STATIC 5-FRAME, CLEAN n=17 vs FULL n=18) ===")
    ir17 = stage1_clean_subsets["all_18"]["inter_rater"]
    al17 = stage1_clean_subsets["all_18"]["alignment"]
    ir18 = stage1_full_all18["inter_rater"]
    al18 = stage1_full_all18["alignment"]
    print(
        f"[clean17] agree={ir17['raw_agreement_count']}/{ir17['n']} ({ir17['raw_agreement_rate']:.1%}), "
        f"cj=(R1:{ir17['r1_cannot_judge_count']}, R2:{ir17['r2_cannot_judge_count']}, any:{ir17['at_least_one_cannot_judge_count']}), "
        f"kappa={ir17['descriptive_cohens_kappa']} | vs_ds={al17['vs_dataset_ekman']}"
    )
    print(
        f"[full18 ] agree={ir18['raw_agreement_count']}/{ir18['n']} ({ir18['raw_agreement_rate']:.1%}), "
        f"cj=(R1:{ir18['r1_cannot_judge_count']}, R2:{ir18['r2_cannot_judge_count']}, any:{ir18['at_least_one_cannot_judge_count']}), "
        f"kappa={ir18['descriptive_cohens_kappa']} | vs_ds={al18['vs_dataset_ekman']}"
    )

    print("\n=== STAGE 2 DIAGNOSTIC BUCKETS (all 18) ===")
    for bname, binfo in out["stage2_diagnostic_buckets_all18"].items():
        print(f"  {bname}: {binfo['count']}")
        for c in binfo["cases"]:
            print(f"    - {c['tag']} ({c['blind_id']}, ds={c['dataset_ekman']}): R1={c['r1_s2']}, R2={c['r2_s2']} | bgr={c['bgr_tight']}, rgb={c['rgb_tight']}, audio={c['audio']}")

    print("\n=== PER-SAMPLE FULL TABLE ===")
    print(f"{'Tag':<12} {'BID':<4} {'DS':<9} {'Aud':<9} {'BGR':<9} {'RGB':<9} | {'S1_R1':<12} {'S1_R2':<12} | {'S2_R1':<12} {'S2_R2':<12} | Flag")
    for r in records:
        s1, s2, m = r["stage1_5frames"], r["stage2_muted_video"], r["model"]
        flag = "S1_R2_PLACEHOLDER" if r["stage1_r2_contaminated_placeholder"] else ("S1_R2_RESIDUAL_NOTE" if r["stage1_r2_reanswered_with_residual_note"] else "")
        print(
            f"{r['tag']:<12} {r['blind_id']:<4} {r['dataset_ekman']:<9} {r['audio_dominant']:<9} "
            f"{m['bgr_tight_visual']:<9} {m['rgb_tight_visual']:<9} | "
            f"{s1['r1_emotion']+'('+str(s1['r1_confidence'])+')':<12} {s1['r2_emotion']+'('+str(s1['r2_confidence'])+')':<12} | "
            f"{s2['r1_emotion']+'('+str(s2['r1_confidence'])+')':<12} {s2['r2_emotion']+'('+str(s2['r2_confidence'])+')':<12} | {flag}"
        )

    print(f"\nSaved JSON analysis to: {OUTPUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
