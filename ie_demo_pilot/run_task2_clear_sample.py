"""Task 2: Sequential Low-Uncertainty Real-Sample Screening & Paired Policy A/B.

Protocol (locked):
  1. Scan all JSON annotations in ~/datasets/EmotionTalk/json_index/Multimodal/json/
     (all 7 emotion classes including neutral) to find every 5/5 unanimous sample.
  2. Deterministically sort by sample_id, then shuffle with fixed seed=42.
  3. Save the full candidate list + git commit SHA + seed + config.
  4. Iterate in exact seed=42 order without skipping neutral or cherry-picking:
     - Extract ONLY that single candidate's MP4 from Multimodal.tar (tar never modified).
     - Extract M4A via macOS avconvert, run AudioEmotionDetector + 5-frame VisualEmotionDetector
       + aggregate_visual_records(source=OFFLINE_DATASET) + safe_fuse_records.
     - Check all locked clarity criteria using existing config/policy_thresholds.json
       (no new thresholds).
     - Record EVERY attempted sample (passed or excluded + exact exclusion reasons + metrics).
  5. Stop IMMEDIATELY on the first passing sample and execute Real-sample Paired
     Policy Comparison (A=UncertaintyAwarePolicy vs B=EmotionOnlyPolicy) directly
     on its frozen perception log via `run_real_sample_ab`.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from affective.models import AffectLabel
from affective.perception.adapter import safe_fuse_records
from affective.perception.audio_detector import AudioEmotionDetector
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from affective.perception.stream_coordinator import aggregate_visual_records
from affective.perception.visual_detector import VisualEmotionDetector
from ie_demo_pilot.run_emotiontalk_sample import _top_label, sample_uniform_video_frames
from ie_demo_pilot.run_real_sample_ab import DEFAULT_POLICY_CONFIG, run_real_sample_ab


DEFAULT_TAR_PATH = Path(
    "/Users/appleg/Library/CloudStorage/OneDrive-个人/ResearchData/EmotionTalk/raw/Multimodal.tar"
)
DEFAULT_JSON_INDEX_DIR = Path("~/datasets/EmotionTalk/json_index").expanduser()
DEFAULT_EXTRACT_DIR = Path("~/datasets/EmotionTalk/task2_extracted").expanduser()
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def get_git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unavailable"


def scan_unanimous_candidates(
    json_index_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    json_root = json_index_dir / "Multimodal" / "json"
    if not json_root.exists():
        raise FileNotFoundError(f"JSON index root not found: {json_root}")

    json_files = sorted(json_root.rglob("*.json"))
    unanimous: list[dict[str, Any]] = []
    class_counter: Counter[str] = Counter()
    malformed_count = 0

    for jp in json_files:
        try:
            raw = json.loads(jp.read_text(encoding="utf-8"))
            ann_map = raw.get("data")
            if not isinstance(ann_map, dict) or len(ann_map) != 5:
                continue
            emotions = [
                str(v.get("emotion", "")).strip().lower()
                for v in ann_map.values()
                if isinstance(v, dict)
            ]
            if len(emotions) != 5 or any(not e for e in emotions):
                continue
            if len(set(emotions)) == 1:
                emo = emotions[0]
                rel_json = jp.relative_to(json_index_dir).as_posix()
                file_name = str(raw.get("file_name") or "").strip()
                if file_name:
                    mp4_member = f"Multimodal/mp4/{file_name}"
                else:
                    mp4_member = rel_json.replace("Multimodal/json/", "Multimodal/mp4/").replace(".json", ".mp4")
                sample_id = jp.stem
                unanimous.append(
                    {
                        "sample_id": sample_id,
                        "unanimous_emotion": emo,
                        "emotion_result": raw.get("emotion_result"),
                        "continuous_label_result": raw.get("Continuous label_result"),
                        "speaker_id": raw.get("speaker_id"),
                        "json_rel_path": rel_json,
                        "mp4_tar_member": mp4_member,
                        "annotators": ann_map,
                    }
                )
                class_counter[emo] += 1
        except Exception:
            malformed_count += 1

    # Deterministic base sort before seeded shuffle
    unanimous.sort(key=lambda item: item["sample_id"])
    rng = random.Random(seed)
    rng.shuffle(unanimous)
    for rank, item in enumerate(unanimous, start=1):
        item["rank"] = rank

    return {
        "protocol": "Task 2 Unanimous 5/5 Candidate Index (All 7 Emotions Including Neutral)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": get_git_commit_sha(),
        "random_seed": seed,
        "include_neutral": True,
        "json_index_dir": str(json_index_dir),
        "total_json_scanned": len(json_files),
        "malformed_json_count": malformed_count,
        "unanimous_candidate_count": len(unanimous),
        "unanimous_class_distribution": dict(sorted(class_counter.items())),
        "candidates": unanimous,
    }


def extract_mp4_from_tar(tar_path: Path, mp4_member: str, extract_dir: Path) -> Path:
    target = extract_dir / mp4_member
    if target.exists() and target.stat().st_size > 0:
        return target
    extract_dir.mkdir(parents=True, exist_ok=True)
    # macOS bsdtar -q (--fast-read) exits immediately once the single member is extracted
    subprocess.run(
        ["tar", "-qxf", str(tar_path), "-C", str(extract_dir), mp4_member],
        check=True,
    )
    if not target.exists():
        raise FileNotFoundError(f"Tar extraction did not produce expected file: {target}")
    return target


def extract_m4a_from_mp4(mp4_path: Path) -> Path:
    m4a_path = mp4_path.with_suffix(".m4a")
    if m4a_path.exists() and m4a_path.stat().st_size > 0:
        return m4a_path
    subprocess.run(
        [
            "avconvert",
            "-s",
            str(mp4_path),
            "-o",
            str(m4a_path),
            "-p",
            "PresetAppleM4A",
            "--replace",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if not m4a_path.exists():
        raise RuntimeError(f"avconvert failed to create M4A: {m4a_path}")
    return m4a_path


def evaluate_clarity_criteria(
    visual_agg: PerceptionRecord,
    audio_rec: PerceptionRecord,
    fusion_unc: Any,
    thresholds: Any,
) -> tuple[bool, list[str], dict[str, bool]]:
    vis_dom = _top_label(visual_agg.mapped_scores)
    aud_dom = _top_label(audio_rec.mapped_scores)

    checks = {
        "visual_valid": bool(visual_agg.available and visual_agg.signal_quality > 0.0 and vis_dom is not None),
        "audio_valid": bool(audio_rec.available and audio_rec.signal_quality > 0.0 and aud_dom is not None),
        "av_dominant_consistent": bool(
            vis_dom is not None and aud_dom is not None and vis_dom["emotion"] == aud_dom["emotion"]
        ),
        "cross_modal_conflict_below_threshold": bool(
            fusion_unc.cross_modal_disagreement is not None
            and fusion_unc.cross_modal_disagreement < thresholds.experimental_cross_modal_disagreement
        ),
        "top_two_margin_above_threshold": bool(
            fusion_unc.top_two_margin > thresholds.moderate_margin
        ),
        "predictive_entropy_below_threshold": bool(
            fusion_unc.predictive_entropy < thresholds.moderate_entropy
        ),
        "signal_quality_sufficient": bool(
            fusion_unc.signal_quality >= thresholds.minimum_signal_quality
        ),
        "data_coverage_sufficient": bool(
            fusion_unc.data_coverage >= thresholds.minimum_data_coverage
        ),
        "ensemble_variance_below_threshold": bool(
            fusion_unc.ensemble_variance < thresholds.high_ensemble_variance
        ),
        "temporal_instability_below_threshold": bool(
            fusion_unc.temporal_instability < thresholds.high_temporal_instability
        ),
    }

    reasons: list[str] = []
    if not checks["visual_valid"]:
        reasons.append(f"visual_invalid ({visual_agg.missing_reason or 'unavailable'})")
    if not checks["audio_valid"]:
        reasons.append(f"audio_invalid ({audio_rec.missing_reason or 'unavailable'})")
    if checks["visual_valid"] and checks["audio_valid"] and not checks["av_dominant_consistent"]:
        reasons.append(f"av_mismatch (visual={vis_dom['emotion']}, audio={aud_dom['emotion']})")
    if not checks["cross_modal_conflict_below_threshold"]:
        reasons.append(
            f"cross_modal_disagreement={fusion_unc.cross_modal_disagreement} >= {thresholds.experimental_cross_modal_disagreement}"
        )
    if not checks["top_two_margin_above_threshold"]:
        reasons.append(
            f"top_two_margin={fusion_unc.top_two_margin:.4f} <= {thresholds.moderate_margin}"
        )
    if not checks["predictive_entropy_below_threshold"]:
        reasons.append(
            f"predictive_entropy={fusion_unc.predictive_entropy:.4f} >= {thresholds.moderate_entropy}"
        )
    if not checks["signal_quality_sufficient"]:
        reasons.append(
            f"signal_quality={fusion_unc.signal_quality:.4f} < {thresholds.minimum_signal_quality}"
        )
    if not checks["data_coverage_sufficient"]:
        reasons.append(
            f"data_coverage={fusion_unc.data_coverage:.4f} < {thresholds.minimum_data_coverage}"
        )
    if not checks["ensemble_variance_below_threshold"]:
        reasons.append(
            f"ensemble_variance={fusion_unc.ensemble_variance:.4f} >= {thresholds.high_ensemble_variance}"
        )
    if not checks["temporal_instability_below_threshold"]:
        reasons.append(
            f"temporal_instability={fusion_unc.temporal_instability:.4f} >= {thresholds.high_temporal_instability}"
        )

    return all(checks.values()), reasons, checks


def run_task2(
    tar_path: Path = DEFAULT_TAR_PATH,
    json_index_dir: Path = DEFAULT_JSON_INDEX_DIR,
    extract_dir: Path = DEFAULT_EXTRACT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    policy_config_path: Path = DEFAULT_POLICY_CONFIG,
    seed: int = 42,
    num_frames: int = 5,
    max_attempts: int = 30,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    git_sha = get_git_commit_sha()
    policy_cfg = load_policy_configuration(policy_config_path)
    thresholds = policy_cfg.thresholds

    # 1. Build and save complete 5/5 unanimous candidate index with seed=42
    candidate_index = scan_unanimous_candidates(json_index_dir=json_index_dir, seed=seed)
    candidates_path = output_dir / f"task2_unanimous_candidates_seed{seed}.json"
    candidates_path.write_text(json.dumps(candidate_index, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[Task 2] Scanned {candidate_index['total_json_scanned']} JSONs -> "
        f"{candidate_index['unanimous_candidate_count']} unanimous (5/5) candidates. "
        f"Class distribution: {candidate_index['unanimous_class_distribution']}",
        flush=True,
    )

    # 2. Initialize detectors once (no model changes)
    audio_detector = AudioEmotionDetector()
    visual_detector = VisualEmotionDetector()

    screening_log_path = output_dir / "task2_screening_log.jsonl"
    if screening_log_path.exists():
        screening_log_path.unlink()

    attempts: list[dict[str, Any]] = []
    selected_sample: dict[str, Any] | None = None
    selected_full_log_path: Path | None = None
    ab_result: dict[str, Any] | None = None
    ab_output_path: Path | None = None

    for cand in candidate_index["candidates"][:max_attempts]:
        rank = cand["rank"]
        sample_id = cand["sample_id"]
        json_path = json_index_dir / cand["json_rel_path"]
        mp4_member = cand["mp4_tar_member"]

        attempt_start = time.perf_counter()
        started_utc = datetime.now(timezone.utc).isoformat()
        errors: list[dict[str, str]] = []

        mp4_path: Path | None = None
        m4a_path: Path | None = None
        video_meta: dict[str, Any] = {}
        frame_logs: list[dict[str, Any]] = []
        frame_records: list[PerceptionRecord] = []

        # Extract MP4 + M4A
        extract_start = time.perf_counter()
        try:
            mp4_path = extract_mp4_from_tar(tar_path, mp4_member, extract_dir)
            m4a_path = extract_m4a_from_mp4(mp4_path)
        except Exception as exc:
            errors.append({"stage": "media_extract", "error": f"{type(exc).__name__}: {exc}"})
        extract_ms = (time.perf_counter() - extract_start) * 1000.0

        # Audio + ASR
        audio_start = time.perf_counter()
        if m4a_path is not None:
            try:
                audio_rec, text_rec = audio_detector.analyze_audio(
                    m4a_path,
                    source=PerceptionSource.OFFLINE_DATASET,
                    language="zh",
                )
            except Exception as exc:
                errors.append({"stage": "audio", "error": f"{type(exc).__name__}: {exc}"})
                now = time.time()
                audio_rec = PerceptionRecord(
                    modality=PerceptionModality.AUDIO,
                    source=PerceptionSource.OFFLINE_DATASET,
                    model_name="iic/emotion2vec_plus_base",
                    model_version="plus_base",
                    timestamp=now,
                    raw_scores={},
                    mapped_scores={},
                    signal_quality=0.0,
                    available=False,
                    missing_reason=f"AUDIO_EXCEPTION: {type(exc).__name__}: {exc}",
                )
                text_rec = PerceptionRecord(
                    modality=PerceptionModality.TEXT,
                    source=PerceptionSource.ASR,
                    model_name="iic/SenseVoiceSmall+zh_lexicon_v1",
                    model_version="small",
                    timestamp=now,
                    raw_scores={},
                    mapped_scores={},
                    signal_quality=0.0,
                    available=False,
                    missing_reason=f"AUDIO_EXCEPTION: {type(exc).__name__}: {exc}",
                    transcript="",
                )
        else:
            now = time.time()
            audio_rec = PerceptionRecord(
                modality=PerceptionModality.AUDIO,
                source=PerceptionSource.OFFLINE_DATASET,
                model_name="iic/emotion2vec_plus_base",
                model_version="plus_base",
                timestamp=now,
                raw_scores={},
                mapped_scores={},
                signal_quality=0.0,
                available=False,
                missing_reason="MEDIA_EXTRACT_FAILED",
            )
            text_rec = PerceptionRecord(
                modality=PerceptionModality.TEXT,
                source=PerceptionSource.ASR,
                model_name="iic/SenseVoiceSmall+zh_lexicon_v1",
                model_version="small",
                timestamp=now,
                raw_scores={},
                mapped_scores={},
                signal_quality=0.0,
                available=False,
                missing_reason="MEDIA_EXTRACT_FAILED",
                transcript="",
            )
        audio_ms = (time.perf_counter() - audio_start) * 1000.0

        # Video 5 frames + aggregate
        video_start = time.perf_counter()
        if mp4_path is not None:
            try:
                sampled_frames, video_meta = sample_uniform_video_frames(mp4_path, num_frames=num_frames)
                for item in sampled_frames:
                    rec = visual_detector.analyze_image(
                        item["frame"],
                        source=PerceptionSource.OFFLINE_DATASET,
                    )
                    frame_records.append(rec)
                    frame_logs.append(
                        {
                            "sample_index": item["sample_index"],
                            "frame_index": item["frame_index"],
                            "timestamp_sec": item["timestamp_sec"],
                            "source": rec.source.value,
                            "available": rec.available,
                            "missing_reason": rec.missing_reason,
                            "signal_quality": round(rec.signal_quality, 4),
                            "latency_ms": round(rec.latency_ms, 2),
                            "dominant_emotion": _top_label(rec.mapped_scores),
                            "mapped_scores": {k.value: round(v, 4) for k, v in rec.mapped_scores.items()},
                            "raw_scores": {k: round(float(v), 4) for k, v in rec.raw_scores.items()},
                        }
                    )
                visual_agg = aggregate_visual_records(
                    frame_records,
                    source=PerceptionSource.OFFLINE_DATASET,
                )
            except Exception as exc:
                errors.append({"stage": "video", "error": f"{type(exc).__name__}: {exc}"})
                visual_agg = PerceptionRecord(
                    modality=PerceptionModality.VISUAL,
                    source=PerceptionSource.OFFLINE_DATASET,
                    model_name="yunet+hsemotion_windowed",
                    model_version="1.0",
                    timestamp=time.time(),
                    raw_scores={"valid_frames": 0.0},
                    mapped_scores={},
                    signal_quality=0.0,
                    available=False,
                    missing_reason=f"VIDEO_EXCEPTION: {type(exc).__name__}: {exc}",
                )
        else:
            visual_agg = PerceptionRecord(
                modality=PerceptionModality.VISUAL,
                source=PerceptionSource.OFFLINE_DATASET,
                model_name="yunet+hsemotion_windowed",
                model_version="1.0",
                timestamp=time.time(),
                raw_scores={"valid_frames": 0.0},
                mapped_scores={},
                signal_quality=0.0,
                available=False,
                missing_reason="MEDIA_EXTRACT_FAILED",
            )
        video_ms = (time.perf_counter() - video_start) * 1000.0

        # Fusion
        fusion_start = time.perf_counter()
        fusion_res = safe_fuse_records([visual_agg, audio_rec, text_rec])
        fusion_ms = (time.perf_counter() - fusion_start) * 1000.0
        inference_finished_utc = datetime.now(timezone.utc).isoformat()
        total_ms = (time.perf_counter() - attempt_start) * 1000.0

        passed, exclusion_reasons, checks = evaluate_clarity_criteria(
            visual_agg=visual_agg,
            audio_rec=audio_rec,
            fusion_unc=fusion_res.uncertainty,
            thresholds=thresholds,
        )

        vis_dom = _top_label(visual_agg.mapped_scores)
        aud_dom = _top_label(audio_rec.mapped_scores)
        txt_dom = _top_label(text_rec.mapped_scores)
        fused_dom = {
            "emotion": fusion_res.affect.dominant_emotion.value,
            "probability": round(float(fusion_res.affect.distribution[fusion_res.affect.dominant_emotion]), 4),
        }

        attempt_record = {
            "rank": rank,
            "sample_id": sample_id,
            "human_unanimous_emotion": cand["unanimous_emotion"],
            "human_continuous_label": cand["continuous_label_result"],
            "mp4_tar_member": mp4_member,
            "passed_clarity_criteria": passed,
            "exclusion_reasons": exclusion_reasons,
            "criteria_checks": checks,
            "asr_transcript": text_rec.transcript,
            "visual_dominant": vis_dom,
            "audio_dominant": aud_dom,
            "text_dominant": txt_dom,
            "fused_dominant": fused_dom,
            "valence": round(fusion_res.affect.valence, 4),
            "arousal": round(fusion_res.affect.arousal, 4),
            "signal_qualities": {
                "visual_aggregated": round(visual_agg.signal_quality, 4),
                "audio": round(audio_rec.signal_quality, 4),
                "text": round(text_rec.signal_quality, 4),
                "fused_overall": round(fusion_res.uncertainty.signal_quality, 4),
            },
            "uncertainty": {
                "predictive_entropy": round(fusion_res.uncertainty.predictive_entropy, 4),
                "top_two_margin": round(fusion_res.uncertainty.top_two_margin, 4),
                "cross_modal_disagreement": (
                    round(fusion_res.uncertainty.cross_modal_disagreement, 4)
                    if fusion_res.uncertainty.cross_modal_disagreement is not None
                    else None
                ),
                "data_coverage": round(fusion_res.uncertainty.data_coverage, 4),
                "signal_quality": round(fusion_res.uncertainty.signal_quality, 4),
                "ensemble_variance": round(fusion_res.uncertainty.ensemble_variance, 4),
                "temporal_instability": round(fusion_res.uncertainty.temporal_instability, 4),
            },
            "runtime_ms": {
                "extract_ms": round(extract_ms, 2),
                "audio_and_asr_ms": round(audio_ms, 2),
                "video_5frames_and_agg_ms": round(video_ms, 2),
                "fusion_ms": round(fusion_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            "errors": errors,
        }
        attempts.append(attempt_record)
        with screening_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(attempt_record, ensure_ascii=False) + "\n")

        status_tag = "PASS" if passed else "EXCLUDED"
        print(
            f"[Rank {rank:02d}] {sample_id} (human={cand['unanimous_emotion']}) -> {status_tag} | "
            f"vis={vis_dom['emotion'] if vis_dom else 'N/A'} aud={aud_dom['emotion'] if aud_dom else 'N/A'} "
            f"ent={fusion_res.uncertainty.predictive_entropy:.4f} "
            f"margin={fusion_res.uncertainty.top_two_margin:.4f} "
            f"conflict={fusion_res.uncertainty.cross_modal_disagreement:.4f} | "
            f"reasons={exclusion_reasons}",
            flush=True,
        )

        if passed:
            selected_sample = attempt_record
            raw_annotation = json.loads(json_path.read_text(encoding="utf-8"))
            selected_full_log_path = output_dir / f"emotiontalk_{sample_id}_log.json"
            full_log = {
                "experiment_id": "iedenmo_emotiontalk_task2_clear_sample_v1",
                "sample_id": sample_id,
                "task2_candidate_rank": rank,
                "random_seed": seed,
                "git_commit_sha": git_sha,
                "started_utc": started_utc,
                "inference_finished_utc": inference_finished_utc,
                "input_files": {
                    "source_tar": str(tar_path),
                    "mp4_tar_member": mp4_member,
                    "extracted_video_mp4": str(mp4_path),
                    "extracted_audio_m4a": str(m4a_path),
                    "annotation_json_post_hoc_only": str(json_path),
                },
                "runtime_ms": attempt_record["runtime_ms"],
                "video_channel": {
                    "metadata": video_meta,
                    "sampled_timestamps_sec": [f["timestamp_sec"] for f in frame_logs],
                    "valid_frame_count": sum(1 for r in frame_records if r.available),
                    "total_sampled_frames": len(frame_logs),
                    "per_frame_results": frame_logs,
                    "aggregated_record": visual_agg.to_dict(),
                    "aggregated_dominant": vis_dom,
                },
                "audio_channel": {
                    "record": audio_rec.to_dict(),
                    "dominant_emotion": aud_dom,
                },
                "text_channel": {
                    "record": text_rec.to_dict(),
                    "asr_transcript": text_rec.transcript,
                    "dominant_emotion": txt_dom,
                },
                "signal_qualities": attempt_record["signal_qualities"],
                "fusion_output": {
                    "affect_estimate": fusion_res.affect.to_dict(),
                    "uncertainty_profile": fusion_res.uncertainty.to_dict(),
                    "fusion_notes": list(fusion_res.notes),
                },
                "anomalies_and_missing_reasons": errors,
                "post_hoc_annotation_comparison": {
                    "annotation_used_as_model_input": False,
                    "annotation_loaded_after_inference_utc": datetime.now(timezone.utc).isoformat(),
                    "predicted_summary": {
                        "visual_dominant": vis_dom,
                        "audio_dominant": aud_dom,
                        "text_dominant": txt_dom,
                        "fused_dominant": fused_dom,
                        "asr_transcript": text_rec.transcript,
                    },
                    "raw_human_annotation": raw_annotation,
                },
            }
            selected_full_log_path.write_text(
                json.dumps(full_log, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # Immediately run Real-sample Paired Policy Comparison on the frozen log (zero re-inference)
            ab_output_path = output_dir / f"real_sample_ab_{sample_id}.json"
            ab_result = run_real_sample_ab(
                log_path=selected_full_log_path,
                policy_config_path=policy_config_path,
                output_path=ab_output_path,
            )
            break

    summary = {
        "experiment_name": "Task 2 Low-Uncertainty Real-Sample Screening & Paired Policy Comparison",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": git_sha,
        "random_seed": seed,
        "include_neutral": True,
        "source_tar_path": str(tar_path),
        "json_index_dir": str(json_index_dir),
        "policy_config_path": str(policy_config_path),
        "policy_version": policy_cfg.policy_version,
        "calibration_status": policy_cfg.calibration_status,
        "thresholds_used_for_screening": {
            "minimum_signal_quality": thresholds.minimum_signal_quality,
            "minimum_data_coverage": thresholds.minimum_data_coverage,
            "moderate_entropy_lt": thresholds.moderate_entropy,
            "moderate_margin_gt": thresholds.moderate_margin,
            "cross_modal_disagreement_lt": thresholds.experimental_cross_modal_disagreement,
            "high_ensemble_variance_lt": thresholds.high_ensemble_variance,
            "high_temporal_instability_lt": thresholds.high_temporal_instability,
        },
        "total_json_scanned": candidate_index["total_json_scanned"],
        "unanimous_candidate_count": candidate_index["unanimous_candidate_count"],
        "unanimous_class_distribution": candidate_index["unanimous_class_distribution"],
        "attempts_executed": len(attempts),
        "max_attempts_cap": max_attempts,
        "found_clear_sample": selected_sample is not None,
        "selected_sample_id": selected_sample["sample_id"] if selected_sample else None,
        "selected_sample_rank": selected_sample["rank"] if selected_sample else None,
        "selected_full_log_path": str(selected_full_log_path) if selected_full_log_path else None,
        "ab_output_path": str(ab_output_path) if ab_output_path else None,
        "ab_comparison": (
            {
                "shared_input_sha256": ab_result["input_integrity"]["shared_input_sha256"],
                "ab_input_identical": ab_result["input_integrity"]["ab_input_identical"],
                "condition_a": ab_result["condition_a"],
                "condition_b": ab_result["condition_b"],
                "differences": ab_result["differences"],
            }
            if ab_result
            else None
        ),
        "all_attempts": attempts,
    }
    summary_path = output_dir / "task2_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 2 sequential clear-sample screening and A/B test.")
    parser.add_argument("--tar", type=Path, default=DEFAULT_TAR_PATH)
    parser.add_argument("--json-index", type=Path, default=DEFAULT_JSON_INDEX_DIR)
    parser.add_argument("--extract-dir", type=Path, default=DEFAULT_EXTRACT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int, default=30)
    args = parser.parse_args()

    run_task2(
        tar_path=args.tar,
        json_index_dir=args.json_index,
        extract_dir=args.extract_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        max_attempts=args.max_attempts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
