#!/usr/bin/env python3
"""Study 1 Stage-1 Pure ASR-Only Objective Screening on Strictly Disjoint EmotionTalk Pool.

STRICT ANTI-CHERRY-PICKING & DATA-ISOLATION GUARANTEES:
  - Strictly disjoint at BOTH `sample_id` AND `dialogue_session_id` level from:
      * ALL 53 Task 5 samples (including Task 4's 18 diagnostic samples)
      * ALL 154 Task 3 Stage-1 screened samples (including all 31 frozen Task 3 & 12 Task 3 V1 samples)
  - Uses ONLY EmotionTalk human-vote metadata + audio duration/RMS + SenseVoiceSmall ASR text.
  - ZERO visual model calls, ZERO audio emotion calls, ZERO text emotion calls, ZERO fusion,
    ZERO PolicyV1 calls, ZERO LLM calls!
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affective.perception.audio_detector import AudioEmotionDetector, clean_sensevoice_output
from ie_demo_pilot.run_task2_clear_sample import (
    DEFAULT_JSON_INDEX_DIR,
    DEFAULT_TAR_PATH,
    extract_m4a_from_mp4,
)
from ie_demo_pilot.task3_pretest.run_task3_pretest import load_excluded_task5_ids
from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import (
    EKMAN_7_ORDER,
    EMOTIONTALK_TO_EKMAN,
)

STUDY1_DIR = Path(__file__).resolve().parent
STUDY1_SEED = 20261211
STUDY1_EXTRACT_DIR = Path("~/datasets/EmotionTalk/study1_extracted").expanduser()
TASK3_154_JSON = ROOT / "ie_demo_pilot" / "task3_pretest" / "outputs" / "emotiontalk_154_asr_only_screening.json"
OUT_SCREENING_JSON = STUDY1_DIR / "study1_screening_120_asr_only.json"

# Generic, pre-registered objective exclusion patterns (zero Task-3 ad-hoc keyword cherry-picking)
GENERIC_ROLEPLAY_OR_INTERLOCUTOR_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        r"(张总|王总|李总|刘总|赵总|陈总|老板.*降薪|写个好评|给个好评|退货|退款|差评|包邮|客服|下单)",
        "commercial_or_workplace_roleplay",
    ),
    (
        r"(跟你离婚|咱俩分手|断绝父女|断绝母女|断绝关系|咱俩|咱们俩|你天天.*不|你为什么不.*我|你能不能别.*我|你给我滚|滚出去)",
        "direct_partner_or_family_quarrel_at_listener",
    ),
    (
        r"(你说啥呢|你刚才说|你再说一遍|你快看|你看看我|你吃了吗|咱点个外卖|你给我想想|你猜|你问我|问你呢|别装了)",
        "direct_interlocutor_turn_taking_dependency",
    ),
)

FILLER_ONLY_RE = re.compile(r"^[嗯啊哦噢哎呀哈嘿哼额呃呵喂哇唉哟么呢吧啦嘛]+$")


def load_strict_study1_exclusions() -> tuple[set[str], set[str]]:
    excl_sids, excl_dlgs = load_excluded_task5_ids()
    t3 = json.loads(TASK3_154_JSON.read_text(encoding="utf-8"))
    for r in t3["all_154_audit_log"]:
        excl_sids.add(r["sample_id"])
        excl_dlgs.add(r["dialogue_session_id"])
    assert len(excl_sids) == 53 + 154, f"Expected 207 excluded sample IDs, got {len(excl_sids)}"
    return excl_sids, excl_dlgs


def sample_unseen_120(
    json_index_dir: Path,
    excl_sids: set[str],
    excl_dlgs: set[str],
    seed: int = STUDY1_SEED,
    n_5of5: int = 72,
    n_maj: int = 48,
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

    def draw_round_robin(pool: list[dict[str, Any]], quota: int) -> None:
        by_emo: dict[str, list[dict[str, Any]]] = {e: [] for e in EKMAN_7_ORDER}
        for c in pool:
            by_emo[c["dataset_ekman"]].append(c)
        idx_map = {e: 0 for e in EKMAN_7_ORDER}
        target = len(picked) + quota
        while len(picked) < target:
            progressed = False
            for e in EKMAN_7_ORDER:
                if len(picked) >= target:
                    break
                lst = by_emo[e]
                while idx_map[e] < len(lst):
                    cand = lst[idx_map[e]]
                    idx_map[e] += 1
                    if cand["dialogue_session_id"] not in used_dlgs:
                        used_dlgs.add(cand["dialogue_session_id"])
                        picked.append(cand)
                        progressed = True
                        break
            if not progressed:
                break

    draw_round_robin(pool_5, n_5of5)
    draw_round_robin(pool_maj, n_maj)

    target_total = n_5of5 + n_maj
    assert len(picked) == target_total, f"Expected {target_total}, got {len(picked)}"
    assert len({c["sample_id"] for c in picked}) == target_total
    assert len({c["dialogue_session_id"] for c in picked}) == target_total
    assert {c["sample_id"] for c in picked}.isdisjoint(excl_sids)
    assert {c["dialogue_session_id"] for c in picked}.isdisjoint(excl_dlgs)
    return picked


def screen_objective_text(row: dict[str, Any]) -> tuple[str, str]:
    txt = str(row.get("transcript") or "").strip()
    dur = float(row.get("duration_sec") or 0.0)
    rms = float(row.get("rms") or 0.0)
    clean_chars = re.sub(r"[，。！？、,.!?\s…\"'“”‘’—\-]", "", txt)

    if row.get("is_silent") or not txt or rms < 0.005:
        return "exclude", "silent_or_low_rms_audio"
    if dur < 1.2 or dur > 18.0:
        return "exclude", f"duration_out_of_range_{dur:.1f}s"
    if len(clean_chars) < 3:
        return "exclude", "too_short_lt_3_chars"
    if FILLER_ONLY_RE.match(clean_chars):
        return "exclude", "filler_interjection_only"
    # Exclude non-Chinese / garbled ASR strings
    zh_chars = re.findall(r"[\u4e00-\u9fff]", clean_chars)
    if len(zh_chars) < max(3, int(len(clean_chars) * 0.7)):
        return "exclude", "non_chinese_or_garbled_asr"

    for pat, reason in GENERIC_ROLEPLAY_OR_INTERLOCUTOR_PATTERNS:
        if re.search(pat, txt):
            return "exclude", reason

    return "pass_objective", "clean_standalone_chinese_utterance"


def main() -> None:
    t0 = time.perf_counter()
    STUDY1_DIR.mkdir(parents=True, exist_ok=True)
    excl_sids, excl_dlgs = load_strict_study1_exclusions()
    batch = sample_unseen_120(DEFAULT_JSON_INDEX_DIR, excl_sids, excl_dlgs, seed=STUDY1_SEED)
    print(f"Drew {len(batch)} strictly unseen EmotionTalk clips (disjoint from 207 prior samples / {len(excl_dlgs)} sessions).", flush=True)

    STUDY1_EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    missing = [
        c["mp4_tar_member"]
        for c in batch
        if not ((STUDY1_EXTRACT_DIR / c["mp4_tar_member"]).exists() and (STUDY1_EXTRACT_DIR / c["mp4_tar_member"]).stat().st_size > 0)
    ]
    if missing:
        print(f"Extracting {len(missing)} MP4s from Multimodal.tar...", flush=True)
        subprocess.run(["tar", "-xf", str(DEFAULT_TAR_PATH), "-C", str(STUDY1_EXTRACT_DIR), *missing], check=True)

    det = AudioEmotionDetector()
    asr = det._ensure_asr_model()

    audited: list[dict[str, Any]] = []
    reason_counts = Counter()
    for i, c in enumerate(batch, start=1):
        mp4 = STUDY1_EXTRACT_DIR / c["mp4_tar_member"]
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
        char_len = len(re.sub(r"[，。！？、,.!?\s…\"'“”‘’—\-]", "", clean_txt))

        row = {
            "pool_idx": i,
            "sample_id": c["sample_id"],
            "dialogue_session_id": c["dialogue_session_id"],
            "speaker_key": c["speaker_key"],
            "dataset_ekman": c["dataset_ekman"],
            "votes": c["votes"],
            "duration_sec": round(dur, 2),
            "rms": round(rms, 4),
            "is_silent": is_silent,
            "char_len": char_len,
            "transcript": clean_txt,
            "mp4_path": str(mp4),
        }
        decision, reason = screen_objective_text(row)
        row["objective_decision"] = decision
        row["objective_reason"] = reason
        audited.append(row)
        reason_counts[f"{decision}:{reason}"] += 1

    passed = [r for r in audited if r["objective_decision"] == "pass_objective"]
    payload = {
        "schema": "study1_asr_only_objective_screening_120_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "seed": STUDY1_SEED,
        "excluded_prior_samples_count": len(excl_sids),
        "excluded_prior_dialogue_sessions_count": len(excl_dlgs),
        "strict_disjoint_verified": True,
        "zero_perception_peeking_guarantee": "ONLY SenseVoiceSmall ASR text + audio duration/RMS + EmotionTalk metadata were inspected. ZERO visual, audio-SER, text-affect, fusion, policy, or LLM calls.",
        "summary": {
            "total_screened": len(audited),
            "passed_count": len(passed),
            "excluded_count": len(audited) - len(passed),
            "passed_by_ekman": dict(Counter(r["dataset_ekman"] for r in passed)),
            "passed_by_votes": dict(Counter(r["votes"] for r in passed)),
            "reason_breakdown": dict(reason_counts),
        },
        "passed_candidates": passed,
        "all_120_audit_log": audited,
    }
    OUT_SCREENING_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE in {payload['runtime_sec']}s! Passed objective ASR screen: {len(passed)}/{len(audited)}")
    print("  By Ekman:", payload["summary"]["passed_by_ekman"])
    print("  By Votes:", payload["summary"]["passed_by_votes"])
    print("  Reasons :", payload["summary"]["reason_breakdown"])


if __name__ == "__main__":
    main()
