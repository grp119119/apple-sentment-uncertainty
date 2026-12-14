"""P0 BGR -> RGB Fix: 18-Sample Paired Perception, Fusion & Policy Replay Script.

Executes the exact 18 Task 4 samples (Rank 1-16 excluded + Rank 17 clear control +
Task 1 control) through the fixed production `VisualEmotionDetector.analyze_image()`
path, using the exact same 5 uniformly sampled frames, audio/text detector,
`safe_fuse_records`, `config/policy_thresholds.json`, and locked controlled context.

In a single pass per sample, both `Ours` (`UncertaintyAwarePolicy`) and
`EmotionOnly` (`EmotionOnlyPolicy`) consume the exact same frozen perception &
fusion snapshot (verified via pre/post SHA-256).

Old BGR baselines and blind-review files are strictly read-only and preserved;
all new P0 results are written strictly under `ie_demo_pilot/outputs/p0_rgb_retest/`.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from affective.perception.adapter import safe_fuse_records
from affective.perception.audio_detector import AudioEmotionDetector
from affective.perception.contracts import PerceptionSource
from affective.perception.stream_coordinator import aggregate_visual_records
from affective.perception.visual_detector import VisualEmotionDetector
from affective.policy import EmotionOnlyPolicy
from ie_demo_pilot.run_emotiontalk_sample import _top_label, sample_uniform_video_frames
from ie_demo_pilot.run_real_sample_ab import (
    DEFAULT_POLICY_CONFIG,
    build_locked_controlled_context,
    sha256_of_obj,
)
from ie_demo_pilot.run_task2_clear_sample import (
    evaluate_clarity_criteria,
    get_git_commit_sha,
)
from ie_demo_pilot.run_task2_excluded_ab import _execute_ab_pair

PILOT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = PILOT_DIR / "outputs"
AUDIT_JSONL = OUTPUTS_DIR / "visual_audit" / "task4_visual_per_frame_audit.jsonl"
BLIND_ANALYSIS_JSON = OUTPUTS_DIR / "visual_audit" / "task4_human_blind_review_analysis.json"

EXCLUDED_AB_JSONL = OUTPUTS_DIR / "task2_excluded_ab_replay.jsonl"
RANK17_AB_JSON = OUTPUTS_DIR / "real_sample_ab_G00007_02_11_002.json"
RANK17_PERC_JSON = OUTPUTS_DIR / "emotiontalk_G00007_02_11_002_log.json"
TASK1_AB_JSON = OUTPUTS_DIR / "real_sample_ab_G00001_02_01_002.json"
TASK1_PERC_JSON = OUTPUTS_DIR / "emotiontalk_G00001_02_01_002_log.json"

P0_OUT_DIR = OUTPUTS_DIR / "p0_rgb_retest"
P0_PAIRED_JSONL = P0_OUT_DIR / "p0_rgb_18_paired_replay.jsonl"
P0_SUMMARY_JSON = P0_OUT_DIR / "p0_rgb_18_summary.json"


def _normalize_policy_view(raw_cond: dict[str, Any]) -> dict[str, Any]:
    reasons = raw_cond.get("reasons")
    if reasons is None:
        reasons = raw_cond.get("reason", [])
    return {
        "policy_name": raw_cond["policy_name"],
        "policy_version": raw_cond["policy_version"],
        "calibration_status": raw_cond["calibration_status"],
        "mode": raw_cond["mode"],
        "support_action": raw_cond["support_action"],
        "intensity": raw_cond["intensity"],
        "epistemic_style": raw_cond["epistemic_style"],
        "reasons": list(reasons),
    }


def _policy_diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    fields = ("mode", "support_action", "intensity", "epistemic_style")
    changed_fields = [f for f in fields if before[f] != after[f]]
    return {
        "changed": bool(changed_fields),
        "changed_fields": changed_fields,
        "mode_changed": before["mode"] != after["mode"],
        "support_action_changed": before["support_action"] != after["support_action"],
        "intensity_changed": before["intensity"] != after["intensity"],
        "epistemic_style_changed": before["epistemic_style"] != after["epistemic_style"],
        "transition": {f: f"{before[f]} -> {after[f]}" for f in changed_fields},
    }


def _load_historical_bgr_baselines(expected_history_sha256: str) -> dict[str, dict[str, Any]]:
    """Load verified pre-fix BGR baselines for all 18 samples from preserved logs."""
    baselines: dict[str, dict[str, Any]] = {}

    # 1. Rank 1-16 from task2_excluded_ab_replay.jsonl
    for line in EXCLUDED_AB_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        assert row["status"] == "success"
        assert row["policy_config_path"].endswith("config/policy_thresholds.json")
        assert row["context_source"] == "controlled_experimental_assumption_not_from_dataset"
        assert row["input_integrity"]["shared_history_sha256"] == expected_history_sha256
        assert row["input_integrity"]["ab_input_identical"] is True

        snap = row["fusion_snapshot"]
        aff = snap["affect"]
        dom_emo = aff["dominant_emotion"]
        baselines[row["sample_id"]] = {
            "baseline_source": str(EXCLUDED_AB_JSONL.relative_to(ROOT)),
            "m4a_path": row["media_paths"]["m4a_path"],
            "visual_dominant": snap["visual_dominant"],
            "audio_dominant": snap["audio_dominant"],
            "text_dominant": snap["text_dominant"],
            "asr_transcript": snap["asr_transcript"],
            "fused_dominant": {
                "emotion": dom_emo,
                "probability": round(float(aff["distribution"][dom_emo]), 4),
            },
            "fused_distribution": {k: round(float(v), 4) for k, v in aff["distribution"].items()},
            "uncertainty": {
                "predictive_entropy": round(float(snap["uncertainty"]["predictive_entropy"]), 4),
                "top_two_margin": round(float(snap["uncertainty"]["top_two_margin"]), 4),
                "cross_modal_disagreement": round(float(snap["uncertainty"]["cross_modal_disagreement"]), 4),
                "signal_quality": round(float(snap["uncertainty"]["signal_quality"]), 4),
                "data_coverage": round(float(snap["uncertainty"]["data_coverage"]), 4),
                "ensemble_variance": round(float(snap["uncertainty"]["ensemble_variance"]), 4),
                "temporal_instability": round(float(snap["uncertainty"]["temporal_instability"]), 4),
            },
            "ours": _normalize_policy_view(row["condition_a"]),
            "emotion_only": _normalize_policy_view(row["condition_b"]),
        }

    # 2. Rank 17 & Task 1 from real_sample_ab_*.json + emotiontalk_*_log.json
    for ab_path, perc_path in ((RANK17_AB_JSON, RANK17_PERC_JSON), (TASK1_AB_JSON, TASK1_PERC_JSON)):
        ab = json.loads(ab_path.read_text(encoding="utf-8"))
        perc = json.loads(perc_path.read_text(encoding="utf-8"))
        assert ab["policy_config_path"].endswith("config/policy_thresholds.json")
        assert ab["context_source"] == "controlled_experimental_assumption_not_from_dataset"
        assert ab["condition_a"]["history_sha256"] == expected_history_sha256
        assert ab["input_integrity"]["ab_input_identical"] is True

        snap = ab["shared_state_snapshot"]
        aff = snap["affect"]
        dom_emo = aff["dominant_emotion"]
        unc = snap["uncertainty"]
        m4a_p = perc["input_files"].get("extracted_audio_m4a") or perc["input_files"].get("audio_m4a")
        baselines[ab["sample_id"]] = {
            "baseline_source": f"{ab_path.relative_to(ROOT)} + {perc_path.relative_to(ROOT)}",
            "m4a_path": m4a_p,
            "visual_dominant": perc["video_channel"]["aggregated_dominant"],
            "audio_dominant": perc["audio_channel"]["dominant_emotion"],
            "text_dominant": perc["text_channel"]["dominant_emotion"],
            "asr_transcript": perc["text_channel"]["asr_transcript"],
            "fused_dominant": {
                "emotion": dom_emo,
                "probability": round(float(aff["distribution"][dom_emo]), 4),
            },
            "fused_distribution": {k: round(float(v), 4) for k, v in aff["distribution"].items()},
            "uncertainty": {
                "predictive_entropy": round(float(unc["predictive_entropy"]), 4),
                "top_two_margin": round(float(unc["top_two_margin"]), 4),
                "cross_modal_disagreement": round(float(unc["cross_modal_disagreement"]), 4),
                "signal_quality": round(float(unc["signal_quality"]), 4),
                "data_coverage": round(float(unc["data_coverage"]), 4),
                "ensemble_variance": round(float(unc["ensemble_variance"]), 4),
                "temporal_instability": round(float(unc["temporal_instability"]), 4),
            },
            "ours": _normalize_policy_view(ab["condition_a"]),
            "emotion_only": _normalize_policy_view(ab["condition_b"]),
        }

    assert len(baselines) == 18, f"Expected 18 historical BGR baselines, got {len(baselines)}"
    return baselines


def _compute_alignment(rows: list[dict[str, Any]], cond_key: str, stage: str) -> dict[str, Any]:
    """Compare visual & fused predictions against human blind review (Stage 1 clean17 or Stage 2 full18)."""
    if stage == "stage1_clean17":
        sub = [r for r in rows if not r["human_blind_review"]["stage1_r2_contaminated_placeholder"]]
        skey = "stage1_5frames"
    else:
        sub = list(rows)
        skey = "stage2_muted_video"

    n = len(sub)
    vis_r1 = sum(1 for r in sub if r[cond_key]["visual_dominant"]["emotion"] == r["human_blind_review"][skey]["r1_emotion"])
    vis_r2 = sum(1 for r in sub if r[cond_key]["visual_dominant"]["emotion"] == r["human_blind_review"][skey]["r2_emotion"])
    vis_both = sum(
        1 for r in sub
        if r[cond_key]["visual_dominant"]["emotion"] == r["human_blind_review"][skey]["r1_emotion"]
        and r[cond_key]["visual_dominant"]["emotion"] == r["human_blind_review"][skey]["r2_emotion"]
    )
    vis_any = sum(
        1 for r in sub
        if r[cond_key]["visual_dominant"]["emotion"] in (
            r["human_blind_review"][skey]["r1_emotion"],
            r["human_blind_review"][skey]["r2_emotion"],
        )
    )

    consensus_items = [
        r for r in sub
        if r["human_blind_review"][skey]["r1_emotion"] == r["human_blind_review"][skey]["r2_emotion"]
        and r["human_blind_review"][skey]["r1_emotion"] != "cannot_judge"
    ]
    vis_hit_consensus = sum(
        1 for r in consensus_items
        if r[cond_key]["visual_dominant"]["emotion"] == r["human_blind_review"][skey]["r1_emotion"]
    )
    fused_hit_consensus = sum(
        1 for r in consensus_items
        if r[cond_key]["fused_dominant"]["emotion"] == r["human_blind_review"][skey]["r1_emotion"]
    )

    fused_r1 = sum(1 for r in sub if r[cond_key]["fused_dominant"]["emotion"] == r["human_blind_review"][skey]["r1_emotion"])
    fused_r2 = sum(1 for r in sub if r[cond_key]["fused_dominant"]["emotion"] == r["human_blind_review"][skey]["r2_emotion"])

    return {
        "n": n,
        "human_consensus_decisive_n": len(consensus_items),
        "visual_matches_r1": f"{vis_r1}/{n}",
        "visual_matches_r2": f"{vis_r2}/{n}",
        "visual_matches_both_humans": f"{vis_both}/{n}",
        "visual_matches_at_least_one_human": f"{vis_any}/{n}",
        "visual_matches_human_consensus": f"{vis_hit_consensus}/{len(consensus_items)}",
        "fused_matches_r1": f"{fused_r1}/{n}",
        "fused_matches_r2": f"{fused_r2}/{n}",
        "fused_matches_human_consensus": f"{fused_hit_consensus}/{len(consensus_items)}",
    }


def main() -> int:
    t_start = time.perf_counter()
    git_sha = get_git_commit_sha()

    policy_cfg = load_policy_configuration(DEFAULT_POLICY_CONFIG)
    thresholds = policy_cfg.thresholds
    policy_ours = policy_cfg.build_policy()
    policy_emo_only = EmotionOnlyPolicy()
    locked_context = build_locked_controlled_context()
    expected_history_sha256 = sha256_of_obj(locked_context.history.to_dict())

    bgr_baselines = _load_historical_bgr_baselines(expected_history_sha256)
    blind_doc = json.loads(BLIND_ANALYSIS_JSON.read_text(encoding="utf-8"))
    blind_by_sid = {rec["sample_id"]: rec for rec in blind_doc["per_sample_table"]}

    audit_rows = [
        json.loads(line)
        for line in AUDIT_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(audit_rows) == 18

    # Natural diagnostic order: Rank 1..16, Rank 17, Task 1
    def _order_key(rec: dict[str, Any]) -> tuple[int, int]:
        if rec["group"] == "task2_excluded":
            return (0, int(rec["rank"]))
        if rec["group"] == "task2_clear_control":
            return (1, int(rec["rank"]))
        return (2, 0)

    audit_rows.sort(key=_order_key)

    # Instantiate REAL production detectors (using the fixed VisualEmotionDetector!)
    visual_detector = VisualEmotionDetector()
    audio_detector = AudioEmotionDetector()

    P0_OUT_DIR.mkdir(parents=True, exist_ok=True)
    if P0_PAIRED_JSONL.exists():
        P0_PAIRED_JSONL.unlink()

    paired_records: list[dict[str, Any]] = []

    for audit_rec in audit_rows:
        sid = audit_rec["sample_id"]
        tag = audit_rec["tag"]
        group = audit_rec["group"]
        rank = audit_rec["rank"]
        bid = audit_rec["blind_id"]
        human_ekman = audit_rec["human_ekman"]

        bgr = bgr_baselines[sid]
        mp4_path = Path(audit_rec["mp4_path"])
        audio_path = Path(bgr["m4a_path"])
        if not mp4_path.is_file():
            raise FileNotFoundError(f"Original MP4 missing: {mp4_path}")
        if not audio_path.is_file():
            alt_m4a = Path(
                "/Users/appleg/Library/CloudStorage/OneDrive-个人/ResearchData/EmotionTalk/pilot_sample"
            ) / audio_path.name
            if alt_m4a.is_file():
                audio_path = alt_m4a
            else:
                from ie_demo_pilot.run_task2_clear_sample import extract_m4a_from_mp4
                audio_path = extract_m4a_from_mp4(mp4_path)
        if not audio_path.is_file():
            raise FileNotFoundError(f"Original M4A missing: {audio_path}")

        # 1. Sample EXACT same 5 frames and assert index identity
        sampled_frames, video_meta = sample_uniform_video_frames(mp4_path, num_frames=5)
        live_frame_indices = [int(it["frame_index"]) for it in sampled_frames]
        audit_frame_indices = [int(f["frame_index"]) for f in audit_rec["per_frame_diagnostics"]]
        assert live_frame_indices == audit_frame_indices, (
            f"Frame index mismatch on {sid}: live={live_frame_indices} vs audit={audit_frame_indices}"
        )

        # 2. Run REAL production VisualEmotionDetector.analyze_image() + AudioEmotionDetector.analyze_audio()
        audio_rec, text_rec = audio_detector.analyze_audio(
            audio_path,
            source=PerceptionSource.OFFLINE_DATASET,
            language="zh",
        )
        frame_records = [
            visual_detector.analyze_image(item["frame"], source=PerceptionSource.OFFLINE_DATASET)
            for item in sampled_frames
        ]
        visual_agg = aggregate_visual_records(
            frame_records,
            source=PerceptionSource.OFFLINE_DATASET,
        )
        assert visual_agg.available and audio_rec.available

        fusion_res = safe_fuse_records([visual_agg, audio_rec, text_rec])
        affect = fusion_res.affect
        uncertainty = fusion_res.uncertainty

        passed_rgb, excl_rgb, checks_rgb = evaluate_clarity_criteria(
            visual_agg=visual_agg,
            audio_rec=audio_rec,
            fusion_unc=uncertainty,
            thresholds=thresholds,
        )

        # 3. Run BOTH policies on the EXACT same perception & fusion snapshot (SHA-256 verified)
        integrity, res_ours, res_emo_only, ab_diverged = _execute_ab_pair(
            policy_ours, policy_emo_only, affect, uncertainty, locked_context
        )

        vis_dom_rgb = _top_label(visual_agg.mapped_scores)
        aud_dom_live = _top_label(audio_rec.mapped_scores)
        txt_dom_live = _top_label(text_rec.mapped_scores)
        fus_dom_rgb = {
            "emotion": affect.dominant_emotion.value,
            "probability": round(float(affect.distribution[affect.dominant_emotion]), 4),
        }

        bgr_audit = audit_rec["conditions"]["bgr_tight"]
        rgb_audit = audit_rec["conditions"]["rgb_tight"]

        # Verify audio/text & frame alignment against preserved BGR baseline
        audio_match = (aud_dom_live["emotion"] if aud_dom_live else None) == (bgr["audio_dominant"]["emotion"] if bgr["audio_dominant"] else None)
        text_match = (txt_dom_live["emotion"] if txt_dom_live else None) == (bgr["text_dominant"]["emotion"] if bgr["text_dominant"] else None)
        asr_match = (text_rec.transcript or "") == (bgr["asr_transcript"] or "")

        # Verify live RGB production run matches Task 4 controlled rgb_tight audit
        ent_diff_vs_audit = round(abs(float(uncertainty.predictive_entropy) - float(rgb_audit["uncertainty_production"]["predictive_entropy"])), 6)
        mar_diff_vs_audit = round(abs(float(uncertainty.top_two_margin) - float(rgb_audit["uncertainty_production"]["top_two_margin"])), 6)
        conf_diff_vs_audit = round(abs(float(uncertainty.cross_modal_disagreement or 0.0) - float(rgb_audit["uncertainty_production"]["cross_modal_disagreement"])), 6)
        vis_prob_diff_vs_audit = round(abs(float(vis_dom_rgb["probability"]) - float(rgb_audit["visual_dominant"]["probability"])), 6)
        matches_task4_rgb_audit = bool(
            vis_dom_rgb["emotion"] == rgb_audit["visual_dominant"]["emotion"]
            and fus_dom_rgb["emotion"] == rgb_audit["fused_dominant"]["emotion"]
            and ent_diff_vs_audit <= 0.0005
            and mar_diff_vs_audit <= 0.0005
            and conf_diff_vs_audit <= 0.0005
            and vis_prob_diff_vs_audit <= 0.0005
        )

        # Verify BGR baseline consistency with Task 4 bgr_tight audit
        bgr_matches_task4_audit = bool(
            bgr["visual_dominant"]["emotion"] == bgr_audit["visual_dominant"]["emotion"]
            and bgr["fused_dominant"]["emotion"] == bgr_audit["fused_dominant"]["emotion"]
            and abs(bgr["uncertainty"]["predictive_entropy"] - bgr_audit["uncertainty_production"]["predictive_entropy"]) <= 0.0005
        )

        bgr_block = {
            "baseline_source": bgr["baseline_source"],
            "visual_dominant": bgr["visual_dominant"],
            "visual_mapped_scores": bgr_audit["visual_mapped_scores"],
            "fused_dominant": bgr["fused_dominant"],
            "fused_distribution": bgr["fused_distribution"],
            "uncertainty": bgr["uncertainty"],
            "av_consistent": bgr_audit["av_consistent"],
            "passed_clarity_criteria": bgr_audit["passed_clarity_criteria"],
            "exclusion_reasons": bgr_audit["exclusion_reasons"],
            "emotion_only": bgr["emotion_only"],
            "ours": bgr["ours"],
            "ab_mode_diff": bgr["ours"]["mode"] != bgr["emotion_only"]["mode"],
        }

        rgb_ours_view = _normalize_policy_view(res_ours)
        rgb_emo_view = _normalize_policy_view(res_emo_only)
        rgb_block = {
            "perception_source": "live_production_VisualEmotionDetector.analyze_image_after_p0_rgb_fix",
            "visual_dominant": vis_dom_rgb,
            "visual_mapped_scores": {k.value: round(float(v), 4) for k, v in visual_agg.mapped_scores.items()},
            "audio_dominant": aud_dom_live,
            "text_dominant": txt_dom_live,
            "asr_transcript": text_rec.transcript,
            "fused_dominant": fus_dom_rgb,
            "fused_distribution": {k.value: round(float(v), 4) for k, v in affect.distribution.items()},
            "uncertainty": {
                "predictive_entropy": round(float(uncertainty.predictive_entropy), 4),
                "top_two_margin": round(float(uncertainty.top_two_margin), 4),
                "cross_modal_disagreement": round(float(uncertainty.cross_modal_disagreement or 0.0), 4),
                "signal_quality": round(float(uncertainty.signal_quality), 4),
                "data_coverage": round(float(uncertainty.data_coverage), 4),
                "ensemble_variance": round(float(uncertainty.ensemble_variance), 4),
                "temporal_instability": round(float(uncertainty.temporal_instability), 4),
            },
            "av_consistent": checks_rgb["av_dominant_consistent"],
            "passed_clarity_criteria": passed_rgb,
            "exclusion_reasons": excl_rgb,
            "input_integrity": integrity,
            "emotion_only": rgb_emo_view,
            "ours": rgb_ours_view,
            "ab_diverged": ab_diverged,
            "ab_mode_diff": rgb_ours_view["mode"] != rgb_emo_view["mode"],
        }

        emo_diff = _policy_diff(bgr_block["emotion_only"], rgb_block["emotion_only"])
        ours_diff = _policy_diff(bgr_block["ours"], rgb_block["ours"])

        b_rec = blind_by_sid[sid]
        paired = {
            "tag": tag,
            "group": group,
            "rank": rank,
            "blind_id": bid,
            "sample_id": sid,
            "dataset_label": audit_rec["human_label"],
            "dataset_ekman": human_ekman,
            "dataset_agreement": audit_rec["human_agreement"],
            "mp4_path": str(mp4_path),
            "audio_source": str(audio_path),
            "sampled_frame_indices": live_frame_indices,
            "pairing_verification": {
                "frame_indices_exact_match": True,
                "audio_dominant_exact_match": audio_match,
                "text_dominant_exact_match": text_match,
                "asr_transcript_exact_match": asr_match,
                "bgr_baseline_matches_task4_audit": bgr_matches_task4_audit,
                "rgb_live_matches_task4_rgb_tight_audit": matches_task4_rgb_audit,
                "rgb_live_vs_audit_diffs": {
                    "visual_prob": vis_prob_diff_vs_audit,
                    "predictive_entropy": ent_diff_vs_audit,
                    "top_two_margin": mar_diff_vs_audit,
                    "cross_modal_disagreement": conf_diff_vs_audit,
                },
            },
            "human_blind_review": {
                "stage1_r2_contaminated_placeholder": b_rec["stage1_r2_contaminated_placeholder"],
                "stage1_r2_reanswered_with_residual_note": b_rec["stage1_r2_reanswered_with_residual_note"],
                "stage1_5frames": {
                    "r1_emotion": b_rec["stage1_5frames"]["r1_emotion"],
                    "r1_confidence": b_rec["stage1_5frames"]["r1_confidence"],
                    "r2_emotion": b_rec["stage1_5frames"]["r2_emotion"],
                    "r2_confidence": b_rec["stage1_5frames"]["r2_confidence"],
                },
                "stage2_muted_video": {
                    "r1_emotion": b_rec["stage2_muted_video"]["r1_emotion"],
                    "r1_confidence": b_rec["stage2_muted_video"]["r1_confidence"],
                    "r2_emotion": b_rec["stage2_muted_video"]["r2_emotion"],
                    "r2_confidence": b_rec["stage2_muted_video"]["r2_confidence"],
                },
            },
            "bgr_baseline": bgr_block,
            "rgb_fixed": rgb_block,
            "changes": {
                "visual_dominant_changed": bgr_block["visual_dominant"]["emotion"] != rgb_block["visual_dominant"]["emotion"],
                "visual_transition": f"{bgr_block['visual_dominant']['emotion']} -> {rgb_block['visual_dominant']['emotion']}",
                "fused_dominant_changed": bgr_block["fused_dominant"]["emotion"] != rgb_block["fused_dominant"]["emotion"],
                "fused_transition": f"{bgr_block['fused_dominant']['emotion']} -> {rgb_block['fused_dominant']['emotion']}",
                "clarity_gate_changed": bgr_block["passed_clarity_criteria"] != rgb_block["passed_clarity_criteria"],
                "av_consistent_changed": bgr_block["av_consistent"] != rgb_block["av_consistent"],
                "delta_entropy": round(rgb_block["uncertainty"]["predictive_entropy"] - bgr_block["uncertainty"]["predictive_entropy"], 4),
                "delta_margin": round(rgb_block["uncertainty"]["top_two_margin"] - bgr_block["uncertainty"]["top_two_margin"], 4),
                "delta_conflict": round(rgb_block["uncertainty"]["cross_modal_disagreement"] - bgr_block["uncertainty"]["cross_modal_disagreement"], 4),
                "emotion_only": emo_diff,
                "ours": ours_diff,
                "any_policy_changed": emo_diff["changed"] or ours_diff["changed"],
            },
        }
        paired_records.append(paired)
        with P0_PAIRED_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(paired, ensure_ascii=False) + "\n")

        print(
            f"[{tag:<11}] {sid} (ds={human_ekman:<8}) | "
            f"Vis: {bgr_block['visual_dominant']['emotion']}({bgr_block['visual_dominant']['probability']:.2f}) -> "
            f"{rgb_block['visual_dominant']['emotion']}({rgb_block['visual_dominant']['probability']:.2f}) | "
            f"Fus: {bgr_block['fused_dominant']['emotion']}({bgr_block['fused_dominant']['probability']:.2f}) -> "
            f"{rgb_block['fused_dominant']['emotion']}({rgb_block['fused_dominant']['probability']:.2f}) | "
            f"EO: {bgr_block['emotion_only']['mode']}/{bgr_block['emotion_only']['support_action']} -> "
            f"{rgb_block['emotion_only']['mode']}/{rgb_block['emotion_only']['support_action']} | "
            f"Ours: {bgr_block['ours']['mode']}/{bgr_block['ours']['support_action']} -> "
            f"{rgb_block['ours']['mode']}/{rgb_block['ours']['support_action']} | "
            f"audit_rgb_ok={matches_task4_rgb_audit}",
            flush=True,
        )

    # Aggregate summary
    def _summarize_subset(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        out_sub: dict[str, Any] = {"n": n}
        for cname in ("bgr_baseline", "rgb_fixed"):
            out_sub[cname] = {
                "visual_hit_dataset": f"{sum(1 for r in sub if r[cname]['visual_dominant']['emotion'] == r['dataset_ekman'])}/{n}",
                "fused_hit_dataset": f"{sum(1 for r in sub if r[cname]['fused_dominant']['emotion'] == r['dataset_ekman'])}/{n}",
                "av_consistent": f"{sum(1 for r in sub if r[cname]['av_consistent'])}/{n}",
                "passed_clarity_criteria": f"{sum(1 for r in sub if r[cname]['passed_clarity_criteria'])}/{n}",
                "mean_entropy": round(statistics.mean(r[cname]["uncertainty"]["predictive_entropy"] for r in sub), 4),
                "mean_margin": round(statistics.mean(r[cname]["uncertainty"]["top_two_margin"] for r in sub), 4),
                "mean_conflict": round(statistics.mean(r[cname]["uncertainty"]["cross_modal_disagreement"] for r in sub), 4),
                "ours_modes": {
                    m: sum(1 for r in sub if r[cname]["ours"]["mode"] == m)
                    for m in sorted({r[cname]["ours"]["mode"] for r in sub})
                },
                "emotion_only_modes": {
                    m: sum(1 for r in sub if r[cname]["emotion_only"]["mode"] == m)
                    for m in sorted({r[cname]["emotion_only"]["mode"] for r in sub})
                },
                "ab_mode_divergence": f"{sum(1 for r in sub if r[cname]['ab_mode_diff'])}/{n}",
            }
        return out_sub

    visual_changed = [
        {
            "tag": r["tag"],
            "blind_id": r["blind_id"],
            "sample_id": r["sample_id"],
            "dataset_ekman": r["dataset_ekman"],
            "human_s1": (r["human_blind_review"]["stage1_5frames"]["r1_emotion"], r["human_blind_review"]["stage1_5frames"]["r2_emotion"], "CONTAMINATED_R2" if r["human_blind_review"]["stage1_r2_contaminated_placeholder"] else "CLEAN"),
            "human_s2": (r["human_blind_review"]["stage2_muted_video"]["r1_emotion"], r["human_blind_review"]["stage2_muted_video"]["r2_emotion"]),
            "visual_transition": r["changes"]["visual_transition"],
            "bgr_prob": r["bgr_baseline"]["visual_dominant"]["probability"],
            "rgb_prob": r["rgb_fixed"]["visual_dominant"]["probability"],
            "fused_transition": r["changes"]["fused_transition"],
            "emotion_only_changed": r["changes"]["emotion_only"]["changed"],
            "ours_changed": r["changes"]["ours"]["changed"],
        }
        for r in paired_records
        if r["changes"]["visual_dominant_changed"]
    ]
    fused_changed = [
        {
            "tag": r["tag"],
            "blind_id": r["blind_id"],
            "sample_id": r["sample_id"],
            "dataset_ekman": r["dataset_ekman"],
            "human_s2": (r["human_blind_review"]["stage2_muted_video"]["r1_emotion"], r["human_blind_review"]["stage2_muted_video"]["r2_emotion"]),
            "visual_transition": r["changes"]["visual_transition"],
            "fused_transition": r["changes"]["fused_transition"],
            "bgr_fused_prob": r["bgr_baseline"]["fused_dominant"]["probability"],
            "rgb_fused_prob": r["rgb_fixed"]["fused_dominant"]["probability"],
            "emotion_only_diff": r["changes"]["emotion_only"],
            "ours_diff": r["changes"]["ours"],
        }
        for r in paired_records
        if r["changes"]["fused_dominant_changed"]
    ]
    policy_changed = [
        {
            "tag": r["tag"],
            "blind_id": r["blind_id"],
            "sample_id": r["sample_id"],
            "dataset_ekman": r["dataset_ekman"],
            "human_s2": (r["human_blind_review"]["stage2_muted_video"]["r1_emotion"], r["human_blind_review"]["stage2_muted_video"]["r2_emotion"]),
            "visual_transition": r["changes"]["visual_transition"],
            "fused_transition": r["changes"]["fused_transition"],
            "emotion_only_diff": r["changes"]["emotion_only"],
            "ours_diff": r["changes"]["ours"],
        }
        for r in paired_records
        if r["changes"]["any_policy_changed"]
    ]

    subsets = {
        "all_18": paired_records,
        "task2_excluded_16": [r for r in paired_records if r["group"] == "task2_excluded"],
        "task2_angry_8": [r for r in paired_records if r["group"] == "task2_excluded" and r["dataset_ekman"] == "anger"],
        "task2_happy_5": [r for r in paired_records if r["dataset_ekman"] == "joy"],
        "task2_neutral_2": [r for r in paired_records if r["group"] == "task2_excluded" and r["dataset_ekman"] == "neutral"],
    }

    summary = {
        "experiment": "P0 BGR->RGB Fix 18-Sample Paired Retest",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "git_commit_sha": git_sha,
        "policy_config_path": str(DEFAULT_POLICY_CONFIG.relative_to(ROOT)),
        "context_source": "controlled_experimental_assumption_not_from_dataset",
        "locked_history_sha256": expected_history_sha256,
        "verification_checks": {
            "all_18_frame_indices_exact_match": all(r["pairing_verification"]["frame_indices_exact_match"] for r in paired_records),
            "all_18_audio_dominant_exact_match": all(r["pairing_verification"]["audio_dominant_exact_match"] for r in paired_records),
            "all_18_text_dominant_exact_match": all(r["pairing_verification"]["text_dominant_exact_match"] for r in paired_records),
            "all_18_asr_transcript_exact_match": all(r["pairing_verification"]["asr_transcript_exact_match"] for r in paired_records),
            "all_18_bgr_baseline_matches_task4_audit": all(r["pairing_verification"]["bgr_baseline_matches_task4_audit"] for r in paired_records),
            "all_18_rgb_live_matches_task4_rgb_tight_audit": all(r["pairing_verification"]["rgb_live_matches_task4_rgb_tight_audit"] for r in paired_records),
            "all_18_ab_input_identical": all(r["rgb_fixed"]["input_integrity"]["ab_input_identical"] for r in paired_records),
            "all_18_input_unmutated": all(not r["rgb_fixed"]["input_integrity"]["input_mutated"] for r in paired_records),
        },
        "change_lists": {
            "visual_dominant_changed_count": len(visual_changed),
            "visual_dominant_changed": visual_changed,
            "fused_dominant_changed_count": len(fused_changed),
            "fused_dominant_changed": fused_changed,
            "any_policy_changed_count": len(policy_changed),
            "any_policy_changed": policy_changed,
        },
        "subsets": {name: _summarize_subset(sub) for name, sub in subsets.items()},
        "human_blind_review_alignment": {
            "stage1_5frames_clean17_excluding_B13": {
                "bgr_baseline": _compute_alignment(paired_records, "bgr_baseline", "stage1_clean17"),
                "rgb_fixed": _compute_alignment(paired_records, "rgb_fixed", "stage1_clean17"),
            },
            "stage2_muted_video_full18": {
                "bgr_baseline": _compute_alignment(paired_records, "bgr_baseline", "stage2_full18"),
                "rgb_fixed": _compute_alignment(paired_records, "rgb_fixed", "stage2_full18"),
            },
        },
        "output_files": {
            "paired_jsonl": str(P0_PAIRED_JSONL.relative_to(ROOT)),
            "summary_json": str(P0_SUMMARY_JSON.relative_to(ROOT)),
        },
    }

    P0_SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== P0 VERIFICATION CHECKS ===")
    print(json.dumps(summary["verification_checks"], indent=2))
    print("\n=== CHANGE SUMMARY ===")
    print("Visual changed:", len(visual_changed), [x["tag"] + ":" + x["visual_transition"] for x in visual_changed])
    print("Fused changed:", len(fused_changed), [x["tag"] + ":" + x["fused_transition"] for x in fused_changed])
    print("Policy changed:", len(policy_changed), [(x["tag"], x["emotion_only_diff"]["transition"], x["ours_diff"]["transition"]) for x in policy_changed])
    print("\n=== HUMAN BLIND REVIEW ALIGNMENT ===")
    print(json.dumps(summary["human_blind_review_alignment"], indent=2))
    print("\n=== SUBSET SUMMARY (all_18 & task2_excluded_16 & task2_angry_8) ===")
    for k in ("all_18", "task2_excluded_16", "task2_angry_8"):
        print(k, json.dumps(summary["subsets"][k], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
