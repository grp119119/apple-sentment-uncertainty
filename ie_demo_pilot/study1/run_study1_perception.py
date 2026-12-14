#!/usr/bin/env python3
"""Run FROZEN Stage-2-equivalent multimodal perception on all 30 locked Study 1 clips.

Strict Frozen-Stack & Anti-Peeking Guarantees:
  - Verifies policy-v1.0-frozen 6-file SHA-256 integrity before execution.
  - Uses the EXACT frozen perception stack from Task 3:
      * YuNet + MAE-DFER DFEW Fold 1 (16 frames, MPS fp32, T=1.5; raw logits preserved)
      * AudioEmotionDetector (SenseVoiceSmall + emotion2vec+ + unchanged Chinese text lexicon)
      * E3 fixed visual degradation via `degrade_mode="dark_blur"`
      * E2-V disables visual; E2-AT disables audio & text (single-modality C strictly None)
  - ZERO LLM calls; saves frozen perception snapshots to `study1_perception_30.json`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.models import AffectLabel
from affective.perception.adapter import safe_fuse_records
from affective.perception.audio_detector import AudioEmotionDetector
from affective.perception.contracts import PerceptionModality, PerceptionRecord, PerceptionSource
from ie_demo_pilot.policy_v1 import PolicyV1Input
from ie_demo_pilot.task3_pretest.run_task3_pretest import (
    _make_disabled_record,
    _record_dist_dict,
    _record_dom,
)
from ie_demo_pilot.task3_pretest.run_task3_stage2_perception import _text_branch
from ie_demo_pilot.task3_pretest.task3_visual_adapter import (
    TASK3_TEMPERATURE,
    Task3MAEDFERVisualAdapter,
)
from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import EKMAN_7_ORDER

STUDY1_DIR = Path(__file__).resolve().parent
MANIFEST_JSON = STUDY1_DIR / "study1_frozen_manifest_30.json"
OUT_PERCEPTION_JSON = STUDY1_DIR / "study1_perception_30.json"
FREEZE_MANIFEST = ROOT / "ie_demo_pilot" / "policy_v1" / "FREEZE_MANIFEST.json"


def verify_policy_v1_freeze() -> dict[str, str]:
    fm = json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    v1_dir = FREEZE_MANIFEST.parent
    verified = {}
    for fname, meta in fm["frozen_file_checksums"].items():
        actual = hashlib.sha256((v1_dir / fname).read_bytes()).hexdigest()
        if actual != meta["sha256"]:
            raise RuntimeError(f"POLICY FREEZE VIOLATION: {fname} modified!")
        verified[fname] = actual
    return verified


def record_to_dict(rec: PerceptionRecord, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "available": bool(rec.available),
        "dominant": _record_dom(rec),
        "quality": round(float(rec.signal_quality), 4) if rec.available else 0.0,
        "missing_reason": getattr(rec, "missing_reason", None),
        "distribution": _record_dist_dict(rec) if rec.available else {},
    }
    if extra:
        out.update(extra)
    return out


def main() -> None:
    t0 = time.perf_counter()
    freeze_hashes = verify_policy_v1_freeze()
    print(f"Verified policy-v1.0-frozen integrity: {len(freeze_hashes)}/6 files SHA-256 matched.", flush=True)

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    scenarios = manifest["scenarios"]
    assert len(scenarios) == 30

    vis_adapter = Task3MAEDFERVisualAdapter(temperature=TASK3_TEMPERATURE, device="mps", require_mps=True)
    aud_detector = AudioEmotionDetector()
    print(
        f"Running frozen Study 1 perception on 30 independent clips "
        f"(MAE-DFER DFEW Fold 1, MPS fp32, T={TASK3_TEMPERATURE})...",
        flush=True,
    )

    vr_off = _make_disabled_record(PerceptionModality.VISUAL, "SENSOR_DISABLED_BY_PROTOCOL")
    ar_off = _make_disabled_record(PerceptionModality.AUDIO, "AUDIO_SENSOR_DISABLED_BY_PROTOCOL")
    tr_off = _make_disabled_record(PerceptionModality.TEXT, "ASR_UNAVAILABLE_AUDIO_DISABLED")

    records_out: list[dict[str, Any]] = []
    for idx, sc in enumerate(scenarios, start=1):
        mp4 = Path(sc["mp4_path"])
        wav = mp4.with_suffix(".wav")
        audio_in = wav if wav.exists() else mp4.with_suffix(".m4a")
        cond = sc["sensor_condition"]

        # Visual channel according to assigned Study 1 condition
        if cond == "E2-V":
            vr = vr_off
            vmeta: dict[str, Any] = {"degrade_mode": "disabled_e2v"}
        elif cond == "E3":
            vr, vmeta = vis_adapter.analyze_video_16f(mp4, degrade_mode="dark_blur")
        else:
            vr, vmeta = vis_adapter.analyze_video_16f(mp4, degrade_mode=None)

        # Audio & text channels according to assigned Study 1 condition
        if cond == "E2-AT":
            ar, tr = ar_off, tr_off
            transcript_passed = ""
        else:
            ar, tr = aud_detector.analyze_audio(audio_in, source=PerceptionSource.OFFLINE_DATASET, language="zh")
            transcript_passed = str(getattr(tr, "transcript", "") or sc["asr_transcript"]).strip()

        fus = safe_fuse_records([vr, ar, tr])
        a = fus.affect
        u = fus.uncertainty

        active_cat_count = sum(
            1 for r in (vr, ar, tr) if r.available and r.signal_quality > 0.0 and _record_dist_dict(r)
        )
        c_raw = float(u.cross_modal_disagreement) if u.cross_modal_disagreement is not None else 0.0
        c_interp = round(c_raw, 4) if active_cat_count >= 2 else None

        vis_avail = bool(vr.available and vr.signal_quality > 0.0)
        vis_q = round(float(vr.signal_quality), 4) if vis_avail else None
        has_lang = bool((ar.available and ar.signal_quality > 0.0) or (tr.available and tr.signal_quality > 0.0))

        # Validate PolicyV1Input contract immediately (enforces C=None on E2-AT!)
        v1_inp = PolicyV1Input(
            has_language_channel=has_lang,
            visual_available=vis_avail,
            visual_quality=vis_q,
            signal_quality=round(float(u.signal_quality), 4),
            predictive_entropy=round(float(u.predictive_entropy), 4),
            cross_modal_disagreement=c_interp,
            dominant_emotion=a.dominant_emotion,
            user_initiated=bool(sc["user_initiated"]),
            receptive=bool(sc["receptive"]),
        )

        perception_obj = {
            "visual": record_to_dict(
                vr,
                {
                    "valid_face_frames": vmeta.get("valid_face_frames"),
                    "raw_logits": vmeta.get("raw_logits"),
                    "degrade_mode": "dark_blur" if cond == "E3" else ("disabled" if cond == "E2-V" else None),
                },
            ),
            "audio": record_to_dict(ar),
            "text": record_to_dict(
                tr,
                {
                    "branch": _text_branch(tr),
                    "transcript": transcript_passed,
                },
            ),
        }

        fusion_obj = {
            "dominant_emotion": a.dominant_emotion.value,
            "dominant_prob": round(float(a.distribution[a.dominant_emotion]), 4),
            "valence": round(float(a.valence), 4),
            "arousal": round(float(a.arousal), 4),
            "distribution": {k: round(float(a.distribution[AffectLabel(k)]), 4) for k in EKMAN_7_ORDER},
            "uncertainty": {
                "predictive_entropy": round(float(u.predictive_entropy), 4),
                "top_two_margin": round(float(u.top_two_margin), 4),
                "signal_quality": round(float(u.signal_quality), 4),
                "data_coverage": round(float(u.data_coverage), 4),
                "cross_modal_disagreement_raw_placeholder": round(c_raw, 4),
                "cross_modal_disagreement_interpretable": c_interp,
                "active_categorical_modalities": active_cat_count,
            },
        }

        rec = {
            **sc,
            "asr_transcript_passed": transcript_passed,
            "perception": perception_obj,
            "fusion": fusion_obj,
            "policy_v1_input": v1_inp.to_dict(),
        }
        records_out.append(rec)
        c_str = "None" if c_interp is None else f"{c_interp:.3f}"
        print(
            f"  [{idx:02d}/30] {sc['study1_id']} ({sc['group_code']:22s} {cond:5s}) "
            f"V={str(_record_dom(vr)):7s}({perception_obj['visual']['quality']:.2f}) "
            f"A={str(_record_dom(ar)):7s} T={str(_record_dom(tr)):7s} | "
            f"dom={a.dominant_emotion.value:7s} H={u.predictive_entropy:.3f} C={c_str} q={u.signal_quality:.3f}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "schema": "study1_frozen_perception_30_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": elapsed,
        "policy_v1_freeze_verified": freeze_hashes,
        "perception_config": {
            "visual_model": "MAE-DFER DFEW Fold 1 (16f YuNet tight crop, MPS fp32)",
            "visual_temperature": TASK3_TEMPERATURE,
            "e3_degrade_mode": "dark_blur",
            "audio_model": "SenseVoiceSmall + emotion2vec+ (unchanged)",
            "text_model": "Chinese rule lexicon (unchanged)",
            "fusion": "affective.perception.adapter.safe_fuse_records (unchanged)",
        },
        "total_scenarios": len(records_out),
        "e2at_c_strictly_none_count": sum(
            1 for r in records_out if r["sensor_condition"] == "E2-AT" and r["policy_v1_input"]["cross_modal_disagreement"] is None
        ),
        "scenarios": records_out,
    }
    OUT_PERCEPTION_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE Study 1 frozen perception in {elapsed}s -> {OUT_PERCEPTION_JSON}")


if __name__ == "__main__":
    main()
