"""Task 5 Group D: MAE-DFER Official FERV39k Checkpoint (MPS fp32) 53-Sample Replay
& 4-Way Comparison (A: HSE 5f | B: HSE 16f | C: MAE-DFER DFEW Fold 1 | D: MAE-DFER FERV39k).

Strict parity guarantees:
  - Uses the EXACT locked 53-sample manifest (`task5_manifest_53.json`) and locked 16 frame indices.
  - Verifies 53/53 cryptographic `shared_16f_crops_sha256` match against Groups B and C
    (identical YuNet face crops).
  - Reuses the EXACT frozen Audio & Text `PerceptionRecord` distributions from Groups A/B/C
    (verified 53/53 by reproducing Group C's exact fused_dominant and Ours/EmotionOnly decisions).
  - Uses the EXACT same `signal_quality`, `safe_fuse_records`, `config/policy_thresholds.json`,
    and locked controlled context (`history_sha256`).
  - Evaluates all 4 groups side-by-side against:
      1. Cohort 1 (`diagnostic_18`): Stage 1 (n=17 excl B13) & Stage 2 (n=18) 2-reviewer blind review
      2. Cohort 2 (`new_stratified_35`): Locked 1-reviewer muted-video blind review (n=35)
         + EmotionTalk utterance-level dataset annotations (n=35)
  - Also records an exploratory post-hoc Temperature Scaling diagnostic (T=1.5, 2.0) on Group D
    logits (clearly separated from raw Group D primary results).
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.config import load_policy_configuration
from affective.models import AffectLabel
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from affective.perception.visual_detector import VisualEmotionDetector
from affective.policy import EmotionOnlyPolicy
from ie_demo_pilot.run_real_sample_ab import (
    DEFAULT_POLICY_CONFIG,
    build_locked_controlled_context,
    sha256_of_obj,
)
from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import (
    DEFAULT_CONFIG_SNAPSHOT_PATH,
    DEFAULT_MANIFEST_PATH,
    EKMAN_7_ORDER,
    TASK5_OUT_DIR,
)
from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import (
    MAE_DFER_7_MAP,
    MAE_DFER_CLASSES,
    MAEDFERPredictor,
    fill_missing_face_crops_nearest,
    sha256_file,
)
from ie_demo_pilot.task5_visual_model_comparison.run_task5_comparison import (
    DIAG_OUT_JSONL,
    NEW_OUT_JSONL,
    decode_all_video_frames,
    detect_largest_face_yunet,
    hash_face_crops,
    run_group_fusion_and_policy,
)

DEFAULT_FERV39K_CKPT = Path(
    "/Users/appleg/.gemini/antigravity/brain/db74da2c-78c9-42d5-bac4-614933a5fa33/scratch/mae_dfer_ckpts/ferv39k.pth"
)
BLIND_35_JSON = TASK5_OUT_DIR / "task5_new_35_blind_review_analysis.json"
DIAG_D_JSONL = TASK5_OUT_DIR / "task5_group_d_ferv39k_diagnostic_18.jsonl"
NEW_D_JSONL = TASK5_OUT_DIR / "task5_group_d_ferv39k_new_35.jsonl"
SUMMARY_4WAY_JSON = TASK5_OUT_DIR / "task5_4way_comparison_summary.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _reconstruct_modality_record(
    modality: PerceptionModality,
    available: bool,
    signal_quality: float,
    dist: dict[str, float] | None,
    transcript: str = "",
) -> PerceptionRecord:
    if not available or not dist:
        return PerceptionRecord(
            modality=modality,
            source=PerceptionSource.OFFLINE_DATASET,
            model_name="frozen_task5_shared",
            model_version="1.0",
            timestamp=time.time(),
            raw_scores={},
            mapped_scores={lbl: 1.0 / 7.0 for lbl in AffectLabel},
            signal_quality=0.0,
            available=False,
            transcript=transcript,
        )
    mapped = {AffectLabel(k): float(dist[k]) for k in EKMAN_7_ORDER}
    return PerceptionRecord(
        modality=modality,
        source=PerceptionSource.OFFLINE_DATASET,
        model_name="frozen_task5_shared",
        model_version="1.0",
        timestamp=time.time(),
        raw_scores={},
        mapped_scores=mapped,
        signal_quality=float(signal_quality),
        available=True,
        transcript=transcript,
    )


def _multiclass_brier(dists: list[dict[str, float]], labels: list[str]) -> float | None:
    if not dists:
        return None
    return round(
        float(
            np.mean([
                sum((float(d.get(cls, 0.0)) - (1.0 if cls == gt else 0.0)) ** 2 for cls in EKMAN_7_ORDER)
                for d, gt in zip(dists, labels)
            ])
        ),
        4,
    )


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float | None:
    if not y_true:
        return None
    present = sorted(set(y_true))
    return round(float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4)


def _eval_4way_subset(records: list[dict[str, Any]], label_fn) -> dict[str, Any]:
    labeled = [(r, label_fn(r)) for r in records]
    labeled = [(r, y) for r, y in labeled if y in EKMAN_7_ORDER]
    n = len(labeled)
    out: dict[str, Any] = {"n": n}
    for g in ("A", "B", "C", "D"):
        vis_preds = [r["groups"][g]["visual_dominant"]["emotion"] for r, _ in labeled]
        fus_preds = [r["groups"][g]["fused_dominant"]["emotion"] for r, _ in labeled]
        gts = [y for _, y in labeled]
        vis_dists = [r["groups"][g]["visual_distribution"] for r, _ in labeled]
        fus_dists = [r["groups"][g]["fused_distribution"] for r, _ in labeled]
        vis_hit = sum(1 for p, y in zip(vis_preds, gts) if p == y)
        fus_hit = sum(1 for p, y in zip(fus_preds, gts) if p == y)
        modes = Counter(r["groups"][g]["ours"]["mode"] for r, _ in labeled)
        av_cons = sum(
            1 for r, _ in labeled
            if r["groups"][g]["visual_dominant"]["emotion"] == r["shared_multimodal"]["audio_dominant"]["emotion"]
        )
        out[g] = {
            "visual_hit": f"{vis_hit}/{n}",
            "visual_rate": round(vis_hit / n, 4) if n else None,
            "visual_macro_f1": _macro_f1(gts, vis_preds),
            "visual_brier": _multiclass_brier(vis_dists, gts),
            "visual_mean_top1": round(float(np.mean([r["groups"][g]["visual_dominant"]["probability"] for r, _ in labeled])), 4) if n else None,
            "visual_mean_entropy": round(float(np.mean([r["groups"][g]["visual_norm_entropy"] for r, _ in labeled])), 4) if n else None,
            "fused_hit": f"{fus_hit}/{n}",
            "fused_rate": round(fus_hit / n, 4) if n else None,
            "fused_brier": _multiclass_brier(fus_dists, gts),
            "av_consistent": f"{av_cons}/{n}",
            "ours_modes": {m: modes.get(m, 0) for m in ("DIRECT", "TENTATIVE", "CONFIRM")},
            "mean_H": round(float(np.mean([r["groups"][g]["uncertainty"]["predictive_entropy"] for r, _ in labeled])), 4) if n else None,
            "mean_M": round(float(np.mean([r["groups"][g]["uncertainty"]["top_two_margin"] for r, _ in labeled])), 4) if n else None,
            "mean_C": round(float(np.mean([r["groups"][g]["uncertainty"]["cross_modal_disagreement"] for r, _ in labeled if r["groups"][g]["uncertainty"]["cross_modal_disagreement"] is not None])), 4) if n else None,
        }
    return out


def _eval_temp_scaling_on_d(
    new_rows_with_d: list[dict[str, Any]],
    human_by_sid: dict[str, dict[str, Any]],
    policy_ours: Any,
    policy_emo_only: EmotionOnlyPolicy,
    thresholds: Any,
    locked_context: Any,
) -> dict[str, Any]:
    """Exploratory post-hoc temperature scaling sensitivity on Group D logits (n=35 human blind review)."""
    out: dict[str, Any] = {}
    for temp in (1.0, 1.5, 2.0, 2.5):
        dists_all, gts_all = [], []
        clear_modes, ambig_modes = Counter(), Counter()
        new27_mode = None
        for r in new_rows_with_d:
            sid = r["sample_id"]
            h = human_by_sid[sid]
            logits = torch.tensor(r["group_d_raw_logits"], dtype=torch.float32) / float(temp)
            probs = F.softmax(logits, dim=-1).numpy()
            mapped = {MAE_DFER_7_MAP[c]: float(probs[i]) for i, c in enumerate(MAE_DFER_CLASSES)}
            dist_str = {lbl.value: float(v) for lbl, v in mapped.items()}
            dists_all.append(dist_str)
            gts_all.append(h["human_visual_emotion"])

            sm = r["shared_multimodal"]
            audio_rec = _reconstruct_modality_record(
                PerceptionModality.AUDIO, sm["audio_available"], sm["audio_signal_quality"], sm["audio_distribution"]
            )
            text_rec = _reconstruct_modality_record(
                PerceptionModality.TEXT, sm["text_available"], sm["text_signal_quality"], sm["text_distribution"], sm["asr_transcript"]
            )
            vis_rec = PerceptionRecord(
                modality=PerceptionModality.VISUAL,
                source=PerceptionSource.OFFLINE_DATASET,
                model_name="YuNet+MAE-DFER",
                model_version=f"ferv39k_T{temp}",
                timestamp=time.time(),
                raw_scores={},
                mapped_scores=mapped,
                signal_quality=r["groups"]["D"]["visual_signal_quality"],
                available=True,
            )
            res_t = run_group_fusion_and_policy(
                f"D_T{temp}", vis_rec, audio_rec, text_rec,
                policy_ours, policy_emo_only, thresholds, locked_context,
                "ok", None, {}, {},
            )
            mode = res_t["ours"]["mode"]
            if h["visually_clear_by_human"] and h["audio_matches_human_vis"]:
                clear_modes[mode] += 1
            else:
                ambig_modes[mode] += 1
            if r["tag"] == "new_27_disgust_5of5":
                new27_mode = f"{res_t['visual_dominant']['emotion']}({res_t['visual_dominant']['probability']:.2f})->{mode}"

        out[f"T={temp}"] = {
            "visual_brier_vs_human_all35": _multiclass_brier(dists_all, gts_all),
            "clear_av_aligned_n8_ours": {m: clear_modes.get(m, 0) for m in ("DIRECT", "TENTATIVE", "CONFIRM")},
            "credible_ambig_n27_ours": {m: ambig_modes.get(m, 0) for m in ("DIRECT", "TENTATIVE", "CONFIRM")},
            "new_27_disgust_5of5": new27_mode,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 5 Group D (MAE-DFER FERV39k) and 4-way comparison")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_FERV39K_CKPT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    ckpt_sha = sha256_file(args.ckpt)
    ckpt_mb = round(args.ckpt.stat().st_size / (1024 * 1024), 2)
    print(f"FERV39k checkpoint: {args.ckpt} ({ckpt_mb} MB, sha256={ckpt_sha})")

    policy_cfg = load_policy_configuration(DEFAULT_POLICY_CONFIG)
    thresholds = policy_cfg.thresholds
    policy_ours = policy_cfg.build_policy()
    policy_emo_only = EmotionOnlyPolicy()
    locked_context = build_locked_controlled_context()

    visual_detector = VisualEmotionDetector()
    mae_ferv = MAEDFERPredictor(ckpt_path=args.ckpt, device="mps", require_mps=True)
    mae_ferv.warmup(steps=2)
    print(f"MAE-DFER (FERV39k) strict=True loaded on {mae_ferv.device_str} fp32 "
          f"({mae_ferv.total_params/1e6:.2f}M params, {mae_ferv.state_dict_tensor_count} tensors, load={mae_ferv.load_time_ms} ms).")

    diag_abc = _load_jsonl(DIAG_OUT_JSONL)
    new_abc = _load_jsonl(NEW_OUT_JSONL)
    assert len(diag_abc) == 18 and len(new_abc) == 35

    def _run_cohort(abc_rows: list[dict[str, Any]], out_jsonl: Path, label: str) -> list[dict[str, Any]]:
        print(f"\n=== Running Group D (FERV39k) on {label} ({len(abc_rows)} samples) ===")
        combined: list[dict[str, Any]] = []
        parity_ok = 0
        crops_ok = 0
        fwd_times: list[float] = []
        tot_times: list[float] = []

        with open(out_jsonl, "w", encoding="utf-8") as f_out:
            for i, row in enumerate(abc_rows, start=1):
                mp4_path = Path(row["mp4_path"])
                idx_16 = list(row["video_meta"]["frame_indices_16"])
                all_frames, decode_ms = decode_all_video_frames(mp4_path)
                frames_16 = [all_frames[idx] for idx in idx_16]

                t_y0 = time.perf_counter()
                dets_16 = [detect_largest_face_yunet(visual_detector.detector, fr) for fr in frames_16]
                yunet_ms = (time.perf_counter() - t_y0) * 1000.0

                crops_sha = hash_face_crops(dets_16)
                assert crops_sha == row["shared_16f_crops_sha256"], (
                    f"16f crop SHA mismatch on {row['sample_id']}: {crops_sha} vs {row['shared_16f_crops_sha256']}"
                )
                crops_ok += 1

                # Reconstruct exact frozen audio & text records and verify Group C parity
                sm = row["shared_multimodal"]
                audio_rec = _reconstruct_modality_record(
                    PerceptionModality.AUDIO, sm["audio_available"], sm["audio_signal_quality"], sm["audio_distribution"]
                )
                text_rec = _reconstruct_modality_record(
                    PerceptionModality.TEXT, sm["text_available"], sm["text_signal_quality"], sm["text_distribution"], sm["asr_transcript"]
                )
                gc_old = row["groups"]["C"]
                vis_c_re = _reconstruct_modality_record(
                    PerceptionModality.VISUAL, gc_old["visual_available"], gc_old["visual_signal_quality"], gc_old["visual_distribution"]
                )
                gc_check = run_group_fusion_and_policy(
                    "C_parity", vis_c_re, audio_rec, text_rec,
                    policy_ours, policy_emo_only, thresholds, locked_context,
                    "ok", None, {}, {},
                )
                assert gc_check["fused_dominant"]["emotion"] == gc_old["fused_dominant"]["emotion"]
                assert gc_check["ours"]["mode"] == gc_old["ours"]["mode"]
                assert gc_check["ours"]["support_action"] == gc_old["ours"]["support_action"]
                assert gc_check["emotion_only"]["support_action"] == gc_old["emotion_only"]["support_action"]
                parity_ok += 1

                valid_confs = [float(d["confidence"]) for d in dets_16 if d["detected"]]
                crops_or_none = [d["crop_bgr"] if d["detected"] else None for d in dets_16]
                filled_crops, miss_slots, fill_map = fill_missing_face_crops_nearest(crops_or_none)

                d_status = "ok"
                d_error = None
                d_prep_ms = 0.0
                d_fwd_ms = 0.0
                d_logits: list[float] = []

                if filled_crops is None:
                    d_status = "no_face"
                    vis_d = PerceptionRecord(
                        modality=PerceptionModality.VISUAL,
                        source=PerceptionSource.OFFLINE_DATASET,
                        model_name="YuNet+MAE-DFER",
                        model_version="ferv39k_mps_fp32",
                        timestamp=time.time(),
                        raw_scores={},
                        mapped_scores={lbl: 1.0 / 7.0 for lbl in AffectLabel},
                        signal_quality=0.0,
                        available=False,
                        missing_reason="NO_FACE_IN_16_FRAMES",
                    )
                else:
                    try:
                        pred_d = mae_ferv.predict_from_bgr_crops(filled_crops)
                        d_prep_ms = float(pred_d["preprocess_ms"])
                        d_fwd_ms = float(pred_d["model_forward_ms"])
                        d_logits = pred_d["logits"]
                        weights_16 = [max(0.05, min(1.0, max(0.0, c))) for c in valid_confs]
                        avg_sq = float(sum(weights_16) / len(weights_16))
                        vis_d = PerceptionRecord(
                            modality=PerceptionModality.VISUAL,
                            source=PerceptionSource.OFFLINE_DATASET,
                            model_name="YuNet+MAE-DFER",
                            model_version="ferv39k_mps_fp32",
                            timestamp=time.time(),
                            raw_scores=pred_d["raw_scores"],
                            mapped_scores=pred_d["mapped_scores"],
                            signal_quality=avg_sq,
                            available=True,
                            latency_ms=d_prep_ms + d_fwd_ms,
                        )
                    except Exception as e:
                        d_status = "model_error"
                        d_error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
                        vis_d = PerceptionRecord(
                            modality=PerceptionModality.VISUAL,
                            source=PerceptionSource.OFFLINE_DATASET,
                            model_name="YuNet+MAE-DFER",
                            model_version="ferv39k_mps_fp32",
                            timestamp=time.time(),
                            raw_scores={},
                            mapped_scores={lbl: 1.0 / 7.0 for lbl in AffectLabel},
                            signal_quality=0.0,
                            available=False,
                            missing_reason="MAE_DFER_FERV39K_ERROR",
                        )

                timing_d = {
                    "video_decode_ms": round(decode_ms, 3),
                    "yunet_detect_crop_ms": round(yunet_ms, 3),
                    "preprocess_ms": round(d_prep_ms, 3),
                    "model_forward_ms": round(d_fwd_ms, 3),
                    "total_offline_visual_ms": round(decode_ms + yunet_ms + d_prep_ms + d_fwd_ms, 3),
                }
                fwd_times.append(d_fwd_ms)
                tot_times.append(timing_d["total_offline_visual_ms"])

                res_d = run_group_fusion_and_policy(
                    group_name="D_mae_dfer_ferv39k_16f",
                    visual_rec=vis_d,
                    audio_rec=audio_rec,
                    text_rec=text_rec,
                    policy_ours=policy_ours,
                    policy_emo_only=policy_emo_only,
                    thresholds=thresholds,
                    locked_context=locked_context,
                    visual_status=d_status,
                    visual_error=d_error,
                    timing=timing_d,
                    extra_visual_meta={
                        "frame_indices": idx_16,
                        "valid_face_frames": len(valid_confs),
                        "total_frames": 16,
                        "missing_face_slots": miss_slots,
                        "missing_face_fill_map": {str(k): v for k, v in fill_map.items()},
                        "shared_16f_crops_sha256": crops_sha,
                    },
                )

                new_row = dict(row)
                new_row["groups"] = dict(row["groups"])
                new_row["groups"]["D"] = res_d
                new_row["group_d_raw_logits"] = d_logits
                combined.append(new_row)

                d_only_record = {
                    "sample_id": row["sample_id"],
                    "tag": row["tag"],
                    "blind_id": row.get("blind_id"),
                    "shared_16f_crops_sha256": crops_sha,
                    "group_d_raw_logits": d_logits,
                    "group_D": res_d,
                }
                f_out.write(json.dumps(d_only_record, ensure_ascii=False) + "\n")
                print(
                    f"  [{i:02d}/{len(abc_rows)}] {row['tag']:22s} | "
                    f"C={gc_old['visual_dominant']['emotion']:8s}({gc_old['visual_dominant']['probability']:.2f},{gc_old['ours']['mode'][:4]}) "
                    f"D={res_d['visual_dominant']['emotion']:8s}({res_d['visual_dominant']['probability']:.2f},{res_d['ours']['mode'][:4]})",
                    flush=True,
                )

        print(f"  Verified {label}: crops_sha256_exact={crops_ok}/{len(abc_rows)}, frozen_audio_text_parity={parity_ok}/{len(abc_rows)}")
        return combined

    diag_4 = _run_cohort(diag_abc, DIAG_D_JSONL, "diagnostic_18")
    new_4 = _run_cohort(new_abc, NEW_D_JSONL, "new_stratified_35")

    # Load locked 35-sample human blind review
    blind35 = json.loads(BLIND_35_JSON.read_text(encoding="utf-8"))
    human35_by_sid = {r["sample_id"]: r for r in blind35["per_sample_full_table"]}
    for r in new_4:
        h = human35_by_sid[r["sample_id"]]
        r["human_blind_35"] = {
            "human_visual_emotion": h["human_vis"],
            "clarity": h["clarity"],
            "visually_clear_by_human": bool(h["visually_clear"]),
            "audio_matches_human_vis": h["human_vis"] == r["shared_multimodal"]["audio_dominant"]["emotion"],
            "tags": h["tags"],
            "notes": h["notes"],
        }

    # Diagnostic 18 consensus helpers
    def _s1_cons(r: dict[str, Any]) -> str | None:
        h = r["human_blind_review"]
        if h["stage1_r2_contaminated_placeholder"]:
            return None
        s1 = h["stage1_5frames"]
        return s1["r1_emotion"] if (s1["r1_emotion"] == s1["r2_emotion"] and s1["r1_emotion"] != "cannot_judge") else None

    def _s2_cons(r: dict[str, Any]) -> str | None:
        s2 = r["human_blind_review"]["stage2_muted_video"]
        return s2["r1_emotion"] if (s2["r1_emotion"] == s2["r2_emotion"] and s2["r1_emotion"] != "cannot_judge") else None

    # Diagnostic 18 known false-conflict (5) and credible ambiguity (10)
    diag_known_fc = [
        r for r in diag_4
        if _s2_cons(r) is not None
        and r["shared_multimodal"]["audio_dominant"]["emotion"] == _s2_cons(r)
        and r["groups"]["A"]["visual_dominant"]["emotion"] != _s2_cons(r)
    ]
    diag_cred_ambig = [
        r for r in diag_4
        if _s2_cons(r) is None or r["shared_multimodal"]["audio_dominant"]["emotion"] != _s2_cons(r)
    ]

    # New 35 human-blind subsets
    new_vis_clear = [r for r in new_4 if r["human_blind_35"]["visually_clear_by_human"]]
    new_vis_ambig = [r for r in new_4 if not r["human_blind_35"]["visually_clear_by_human"]]
    new_clear_av = [r for r in new_4 if r["human_blind_35"]["visually_clear_by_human"] and r["human_blind_35"]["audio_matches_human_vis"]]
    new_cred_ambig = [r for r in new_4 if (not r["human_blind_35"]["visually_clear_by_human"]) or (not r["human_blind_35"]["audio_matches_human_vis"])]

    # Anger FP & DIRECT audit for Group D on new_35
    d_anger_fp = [
        {
            "tag": r["tag"],
            "blind_id": human35_by_sid[r["sample_id"]]["blind_id"],
            "dataset": r["dataset_ekman"],
            "human": r["human_blind_35"]["human_visual_emotion"],
            "clarity": r["human_blind_35"]["clarity"],
            "aud": r["shared_multimodal"]["audio_dominant"]["emotion"],
            "D_vis": r["groups"]["D"]["visual_dominant"],
            "D_ours": r["groups"]["D"]["ours"]["mode"],
        }
        for r in new_4
        if r["groups"]["D"]["visual_dominant"]["emotion"] == "anger"
        and r["human_blind_35"]["human_visual_emotion"] != "anger"
    ]
    d_direct_new35 = [
        {
            "tag": r["tag"],
            "blind_id": human35_by_sid[r["sample_id"]]["blind_id"],
            "dataset": r["dataset_ekman"],
            "human": r["human_blind_35"]["human_visual_emotion"],
            "clarity": r["human_blind_35"]["clarity"],
            "aud": r["shared_multimodal"]["audio_dominant"]["emotion"],
            "txt": r["shared_multimodal"]["text_dominant"]["emotion"],
            "D_vis": r["groups"]["D"]["visual_dominant"],
            "D_fus": r["groups"]["D"]["fused_dominant"],
            "D_HMC": [
                r["groups"]["D"]["uncertainty"]["predictive_entropy"],
                r["groups"]["D"]["uncertainty"]["top_two_margin"],
                r["groups"]["D"]["uncertainty"]["cross_modal_disagreement"],
            ],
            "D_action": r["groups"]["D"]["ours"]["support_action"],
        }
        for r in new_4
        if r["groups"]["D"]["ours"]["mode"] == "DIRECT"
    ]

    # Timing summary for Group D across all 53
    all_53 = diag_4 + new_4
    d_fwd_all = [r["groups"]["D"]["timing_ms"]["model_forward_ms"] for r in all_53]
    d_tot_all = [r["groups"]["D"]["timing_ms"]["total_offline_visual_ms"] for r in all_53]

    # Post-hoc temperature scaling diagnostic on Group D
    human35_diag_map = {r["sample_id"]: r["human_blind_35"] for r in new_4}
    temp_diag_d = _eval_temp_scaling_on_d(new_4, human35_diag_map, policy_ours, policy_emo_only, thresholds, locked_context)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "ferv39k_checkpoint": {
            "path": str(args.ckpt),
            "official_source": "sunlicai/MAE-DFER FERV39k Reproduced single-split Google Drive ID 1vq9WxuV229spEX7JQCMTluLXvvefLRzq",
            "size_mb": ckpt_mb,
            "sha256": ckpt_sha,
            "strict_load": True,
            "device": mae_ferv.device_str,
            "dtype": "fp32",
            "load_time_ms": mae_ferv.load_time_ms,
        },
        "group_d_offline_timing_all53": {
            "model_forward_p50_ms": round(float(np.percentile(d_fwd_all, 50)), 2),
            "model_forward_p95_ms": round(float(np.percentile(d_fwd_all, 95)), 2),
            "total_offline_visual_p50_ms": round(float(np.percentile(d_tot_all, 50)), 2),
            "total_offline_visual_p95_ms": round(float(np.percentile(d_tot_all, 95)), 2),
        },
        "diagnostic_18": {
            "vs_dataset_all18": _eval_4way_subset(diag_4, lambda r: r["dataset_ekman"]),
            "vs_stage1_clean_consensus_n12": _eval_4way_subset(diag_4, _s1_cons),
            "vs_stage2_video_consensus_n13": _eval_4way_subset(diag_4, _s2_cons),
            "known_false_conflict_n5": _eval_4way_subset(diag_known_fc, _s2_cons),
            "credible_ambiguity_n10": {
                g: dict(Counter(r["groups"][g]["ours"]["mode"] for r in diag_cred_ambig))
                for g in ("A", "B", "C", "D")
            },
            "visual_pred_dist": {
                g: dict(Counter(r["groups"][g]["visual_dominant"]["emotion"] for r in diag_4).most_common())
                for g in ("A", "B", "C", "D")
            },
        },
        "new_stratified_35": {
            "vs_human_visual_all35": _eval_4way_subset(new_4, lambda r: r["human_blind_35"]["human_visual_emotion"]),
            "vs_human_visual_clear_n24": _eval_4way_subset(new_vis_clear, lambda r: r["human_blind_35"]["human_visual_emotion"]),
            "vs_human_visual_ambig_n11": _eval_4way_subset(new_vis_ambig, lambda r: r["human_blind_35"]["human_visual_emotion"]),
            "vs_human_clear_av_aligned_n8": _eval_4way_subset(new_clear_av, lambda r: r["human_blind_35"]["human_visual_emotion"]),
            "vs_human_credible_ambig_n27": _eval_4way_subset(new_cred_ambig, lambda r: r["human_blind_35"]["human_visual_emotion"]),
            "vs_dataset_all35": _eval_4way_subset(new_4, lambda r: r["dataset_ekman"]),
            "visual_pred_dist": {
                g: dict(Counter(r["groups"][g]["visual_dominant"]["emotion"] for r in new_4).most_common())
                for g in ("A", "B", "C", "D")
            },
            "group_d_anger_fp_vs_human": {
                "total_D_predicted_anger": sum(1 for r in new_4 if r["groups"]["D"]["visual_dominant"]["emotion"] == "anger"),
                "human_agreed_anger": sum(1 for r in new_4 if r["groups"]["D"]["visual_dominant"]["emotion"] == "anger" and r["human_blind_35"]["human_visual_emotion"] == "anger"),
                "false_positive_count": len(d_anger_fp),
                "cases": d_anger_fp,
            },
            "group_d_direct_cases": d_direct_new35,
            "group_d_exploratory_temp_scaling": temp_diag_d,
        },
    }

    SUMMARY_4WAY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved 4-way comparison summary to {SUMMARY_4WAY_JSON}")

    print("\n=== 4-WAY DIAGNOSTIC 18 SUMMARY ===")
    for sub in ("vs_stage2_video_consensus_n13", "vs_dataset_all18", "known_false_conflict_n5"):
        print(f"-- {sub} --")
        for g in ("A", "B", "C", "D"):
            d = summary["diagnostic_18"][sub][g]
            print(f"  {g}: vis={d['visual_hit']}({d['visual_rate']}) F1={d['visual_macro_f1']} Brier={d['visual_brier']} | fus={d['fused_hit']} | AV={d['av_consistent']} | Ours={d['ours_modes']}")
    print("  credible_ambiguity_n10 Ours:", summary["diagnostic_18"]["credible_ambiguity_n10"])
    print("  diag_18 pred dist D:", summary["diagnostic_18"]["visual_pred_dist"]["D"])

    print("\n=== 4-WAY NEW 35 SUMMARY (VS LOCKED HUMAN BLIND REVIEW) ===")
    for sub in ("vs_human_visual_all35", "vs_human_visual_clear_n24", "vs_human_clear_av_aligned_n8", "vs_human_credible_ambig_n27", "vs_dataset_all35"):
        print(f"-- {sub} --")
        for g in ("A", "B", "C", "D"):
            d = summary["new_stratified_35"][sub][g]
            print(f"  {g}: vis={d['visual_hit']}({d['visual_rate']}) F1={d['visual_macro_f1']} Brier={d['visual_brier']} top1={d['visual_mean_top1']} | fus={d['fused_hit']} | AV={d['av_consistent']} | Ours={d['ours_modes']}")

    print("\n=== NEW 35 VISUAL PRED DIST (C vs D vs HUMAN) ===")
    print("  Human:", dict(Counter(r["human_blind_35"]["human_visual_emotion"] for r in new_4).most_common()))
    for g in ("A", "B", "C", "D"):
        print(f"  {g}:    ", summary["new_stratified_35"]["visual_pred_dist"][g])

    print("\n=== GROUP D ANGER FP & DIRECT AUDIT ===")
    print("  D anger FP:", json.dumps({k: v for k, v in summary["new_stratified_35"]["group_d_anger_fp_vs_human"].items() if k != "cases"}))
    print("  D DIRECT cases:", json.dumps(d_direct_new35, indent=2, ensure_ascii=False))
    print("\n=== GROUP D EXPLORATORY TEMP SCALING ===")
    print(json.dumps(temp_diag_d, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
