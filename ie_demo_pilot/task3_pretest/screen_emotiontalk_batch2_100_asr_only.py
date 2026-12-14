"""Stage-1 Batch-2 (+100) Pure ASR-Only Objective Screening on Unseen EmotionTalk Pool.

STRICT ANTI-CHERRY-PICKING & STOP-POINT GUARANTEE:
  - Draws 100 brand-new unseen EmotionTalk clips (seed=20260304), strictly disjoint at BOTH
    `sample_id` AND `dialogue_session_id` level from ALL 53 Task 5 samples AND ALL 54 Batch-1 samples.
  - Runs ONLY SenseVoiceSmall ASR + audio duration/RMS check + locked Stage-1 text rules.
  - ZERO visual model calls, ZERO audio SER calls, ZERO policy/LLM calls!
  - Stops cleanly after exporting the merged 154-clip candidate review pack for human approval.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.perception.audio_detector import AudioEmotionDetector, clean_sensevoice_output
from ie_demo_pilot.run_task2_clear_sample import (
    DEFAULT_JSON_INDEX_DIR,
    DEFAULT_TAR_PATH,
    extract_m4a_from_mp4,
)
from ie_demo_pilot.task3_pretest.run_task3_pretest import load_excluded_task5_ids
from ie_demo_pilot.task3_pretest.screen_emotiontalk_asr_only import (
    OUT_JSON as BATCH1_54_JSON,
    classify_utterance_stage1,
)
from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import (
    EKMAN_7_ORDER,
    EMOTIONTALK_TO_EKMAN,
)

BATCH2_SEED = 20260304
BATCH2_EXTRACT_DIR = Path("~/datasets/EmotionTalk/task3_pretest_extracted_batch2").expanduser()
OUT_MERGED_154_JSON = Path(__file__).resolve().parent / "outputs" / "emotiontalk_154_asr_only_screening.json"


def load_all_excluded_ids() -> tuple[set[str], set[str]]:
    excl_sids, excl_dlgs = load_excluded_task5_ids()
    b1 = json.loads(BATCH1_54_JSON.read_text(encoding="utf-8"))
    for r in b1["all_54_audit_log"]:
        excl_sids.add(r["sample_id"])
        excl_dlgs.add(r["dialogue_session_id"])
    assert len(excl_sids) == 53 + 54, f"Expected 107 excluded samples, got {len(excl_sids)}"
    return excl_sids, excl_dlgs


def sample_batch2_100(
    json_index_dir: Path,
    excl_sids: set[str],
    excl_dlgs: set[str],
    seed: int = BATCH2_SEED,
    n_5of5: int = 60,
    n_maj: int = 40,
) -> list[dict[str, Any]]:
    json_root = json_index_dir / "Multimodal" / "json"
    json_files = sorted(json_root.rglob("*.json"))

    pool_5: list[dict[str, Any]] = []
    pool_maj: list[dict[str, Any]] = []
    for jp in json_files:
        sid = jp.stem
        parts = sid.split("_")
        dlg = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else sid
        if sid in excl_sids or dlg in excl_dlgs:
            continue
        try:
            raw = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        ann = raw.get("data")
        if not isinstance(ann, dict) or len(ann) != 5:
            continue
        emos = [str(v.get("emotion", "")).strip().lower() for v in ann.values() if isinstance(v, dict)]
        if len(emos) != 5 or any(not e for e in emos):
            continue
        cnt = Counter(emos)
        top_two = cnt.most_common(2)
        win_raw, win_votes = top_two[0]
        run_votes = top_two[1][1] if len(top_two) > 1 else 0
        if win_votes < 3 or win_votes == run_votes or win_raw not in EMOTIONTALK_TO_EKMAN:
            continue

        rel_json = jp.relative_to(json_index_dir).as_posix()
        file_name = str(raw.get("file_name") or "").strip()
        mp4_member = (
            f"Multimodal/mp4/{file_name}"
            if file_name
            else rel_json.replace("Multimodal/json/", "Multimodal/mp4/").replace(".json", ".mp4")
        )
        item = {
            "sample_id": sid,
            "dialogue_session_id": dlg,
            "speaker_key": f"{parts[0]}_{parts[2]}" if len(parts) >= 3 else sid,
            "dataset_ekman": EMOTIONTALK_TO_EKMAN[win_raw],
            "votes": f"{win_votes}/5",
            "mp4_tar_member": mp4_member,
        }
        if win_votes == 5:
            pool_5.append(item)
        else:
            pool_maj.append(item)

    rng = random.Random(seed)
    pool_5.sort(key=lambda x: x["sample_id"])
    pool_maj.sort(key=lambda x: x["sample_id"])
    rng.shuffle(pool_5)
    rng.shuffle(pool_maj)

    used_dlgs: set[str] = set()
    picked: list[dict[str, Any]] = []

    # Round-robin across 7 emotions for 60 unanimous clips
    by_emo_5: dict[str, list[dict[str, Any]]] = {e: [] for e in EKMAN_7_ORDER}
    for c in pool_5:
        by_emo_5[c["dataset_ekman"]].append(c)
    idx_5 = {e: 0 for e in EKMAN_7_ORDER}
    while len(picked) < n_5of5:
        progressed = False
        for e in EKMAN_7_ORDER:
            if len(picked) >= n_5of5:
                break
            lst = by_emo_5[e]
            while idx_5[e] < len(lst):
                cand = lst[idx_5[e]]
                idx_5[e] += 1
                if cand["dialogue_session_id"] not in used_dlgs:
                    used_dlgs.add(cand["dialogue_session_id"])
                    picked.append(cand)
                    progressed = True
                    break
        if not progressed:
            break

    # Round-robin across 7 emotions for 40 majority (3-4/5) clips
    by_emo_m: dict[str, list[dict[str, Any]]] = {e: [] for e in EKMAN_7_ORDER}
    for c in pool_maj:
        by_emo_m[c["dataset_ekman"]].append(c)
    idx_m = {e: 0 for e in EKMAN_7_ORDER}
    target_total = n_5of5 + n_maj
    while len(picked) < target_total:
        progressed = False
        for e in EKMAN_7_ORDER:
            if len(picked) >= target_total:
                break
            lst = by_emo_m[e]
            while idx_m[e] < len(lst):
                cand = lst[idx_m[e]]
                idx_m[e] += 1
                if cand["dialogue_session_id"] not in used_dlgs:
                    used_dlgs.add(cand["dialogue_session_id"])
                    picked.append(cand)
                    progressed = True
                    break
        if not progressed:
            break

    assert len(picked) == target_total, f"Expected {target_total} clips, got {len(picked)}"
    assert len({c["sample_id"] for c in picked}) == target_total
    assert len({c["dialogue_session_id"] for c in picked}) == target_total
    assert {c["sample_id"] for c in picked}.isdisjoint(excl_sids)
    assert {c["dialogue_session_id"] for c in picked}.isdisjoint(excl_dlgs)
    return picked


def main() -> int:
    t0 = time.perf_counter()
    excl_sids, excl_dlgs = load_all_excluded_ids()
    batch2 = sample_batch2_100(DEFAULT_JSON_INDEX_DIR, excl_sids, excl_dlgs, seed=BATCH2_SEED)
    print(f"Selected 100 strictly disjoint Batch-2 EmotionTalk clips (seed={BATCH2_SEED}).", flush=True)

    BATCH2_EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    missing = [
        c["mp4_tar_member"]
        for c in batch2
        if not ((BATCH2_EXTRACT_DIR / c["mp4_tar_member"]).exists() and (BATCH2_EXTRACT_DIR / c["mp4_tar_member"]).stat().st_size > 0)
    ]
    if missing:
        print(f"Batch-extracting {len(missing)} MP4s from Multimodal.tar in one pass...", flush=True)
        subprocess.run(["tar", "-xf", str(DEFAULT_TAR_PATH), "-C", str(BATCH2_EXTRACT_DIR), *missing], check=True)

    det = AudioEmotionDetector()
    asr = det._ensure_asr_model()

    batch2_screened: list[dict[str, Any]] = []
    for i, c in enumerate(batch2):
        mp4 = BATCH2_EXTRACT_DIR / c["mp4_tar_member"]
        m4a = extract_m4a_from_mp4(mp4)
        wav = mp4.with_suffix(".wav")
        if not wav.exists():
            subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(m4a), str(wav)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        dur, rms, is_silent = det._inspect_audio(str(wav))
        res = asr.generate(input=str(wav), language="zh", use_itn=True)
        raw_txt = res[0].get("text", "") if res else ""
        clean_txt = clean_sensevoice_output(raw_txt)
        row = {
            "batch": "batch2_100",
            "idx": 54 + i,
            "sample_id": c["sample_id"],
            "dialogue_session_id": c["dialogue_session_id"],
            "speaker_key": c["speaker_key"],
            "dataset_ekman": c["dataset_ekman"],
            "votes": c["votes"],
            "duration_sec": round(dur, 2),
            "rms": round(rms, 4),
            "is_silent": is_silent,
            "transcript": clean_txt,
            "mp4_path": str(mp4),
        }
        verdict = classify_utterance_stage1(row)
        row["stage1_decision"] = verdict["decision"]
        row["stage1_reason"] = verdict["reason"]
        row["candidate_slots"] = verdict["candidate_slots"]
        batch2_screened.append(row)
        if verdict["decision"] == "include":
            print(
                f"  [INC {54 + i:03d}] {row['sample_id']} ({row['dataset_ekman']:8s} {row['votes']}) "
                f"{row['duration_sec']:4.1f}s slots={row['candidate_slots']} | {clean_txt}",
                flush=True,
            )

    # Merge Batch 1 (54) + Batch 2 (100) = 154 total audited clips
    b1_data = json.loads(BATCH1_54_JSON.read_text(encoding="utf-8"))
    b1_rows = [{**r, "batch": "batch1_54"} for r in b1_data["all_54_audit_log"]]
    all_154 = b1_rows + batch2_screened

    # Verify strict 154 uniqueness & disjointness from Task 5
    t5_sids, t5_dlgs = load_excluded_task5_ids()
    sids_154 = {r["sample_id"] for r in all_154}
    dlgs_154 = {r["dialogue_session_id"] for r in all_154}
    assert len(sids_154) == 154 and len(dlgs_154) == 154
    assert sids_154.isdisjoint(t5_sids) and dlgs_154.isdisjoint(t5_dlgs)

    inc_154 = [r for r in all_154 if r["stage1_decision"] == "include"]
    inc_b2 = [r for r in batch2_screened if r["stage1_decision"] == "include"]

    slot_counts_154 = Counter(sl for r in inc_154 for sl in r["candidate_slots"])
    slot_counts_b2 = Counter(sl for r in inc_b2 for sl in r["candidate_slots"])
    reason_counts_154 = Counter(f"{r['stage1_decision']}:{r['stage1_reason']}" for r in all_154)

    payload = {
        "schema": "task3_stage1_asr_only_screening_154_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "seeds": {"batch1_54": 20260303, "batch2_100": BATCH2_SEED},
        "strict_disjoint_from_task5_53_samples_and_dialogues": True,
        "zero_peeking_guarantee": "Pure SenseVoiceSmall ASR + duration/silence + locked objective text rules ONLY. ZERO visual, ZERO SER, ZERO policy, ZERO LLM calls.",
        "summary_154": {
            "total_screened": len(all_154),
            "included_count": len(inc_154),
            "excluded_count": len(all_154) - len(inc_154),
            "yield_rate": round(len(inc_154) / len(all_154), 4),
            "slot_candidate_counts": dict(slot_counts_154),
            "decision_reason_breakdown": dict(reason_counts_154),
        },
        "summary_batch2_100": {
            "total_screened": len(batch2_screened),
            "included_count": len(inc_b2),
            "yield_rate": round(len(inc_b2) / len(batch2_screened), 4),
            "slot_candidate_counts": dict(slot_counts_b2),
        },
        "included_candidates_154": inc_154,
        "all_154_audit_log": all_154,
    }
    OUT_MERGED_154_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== MERGED 154-CLIP STAGE-1 ASR-ONLY SUMMARY ===", flush=True)
    print(json.dumps(payload["summary_154"], indent=2, ensure_ascii=False), flush=True)
    print(f"Saved: {OUT_MERGED_154_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
