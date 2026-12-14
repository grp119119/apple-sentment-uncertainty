"""Build isolated Task 5 35-sample muted-video blind review kit (N01-N35).

Reads ONLY `outputs/task5_manifest_53.json` (`new_stratified_35`), strips audio tracks
using native H.264 (`avc1`) video-only encoding, assigns deterministic shuffled blind IDs
`N01..N35`, and separates public blind metadata from the private unblinding key.

ZERO model predictions or dataset labels are written to any public file.
"""

from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ie_demo_pilot.diagnose_task2_visual import _write_muted_mp4
from ie_demo_pilot.task5_visual_model_comparison.build_task5_manifest import DEFAULT_MANIFEST_PATH

BLIND_DIR = Path(__file__).resolve().parent
VIDEOS_DIR = BLIND_DIR / "muted_videos_blind"
PUBLIC_MANIFEST_PATH = BLIND_DIR / "blind_manifest_public.json"
PRIVATE_KEY_PATH = BLIND_DIR / "DO_NOT_OPEN_BEFORE_REVIEW_blind_key_35.json"

BLIND_SEED = 20260535


def main() -> int:
    t0 = time.perf_counter()
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    new_35 = list(manifest["new_stratified_35"])
    assert len(new_35) == 35, f"Expected 35 new samples, got {len(new_35)}"

    order = list(range(len(new_35)))
    rng = random.Random(BLIND_SEED)
    rng.shuffle(order)

    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    public_items: list[dict[str, Any]] = []
    private_key_items: list[dict[str, Any]] = []

    for pos, src_idx in enumerate(order, start=1):
        bid = f"N{pos:02d}"
        entry = new_35[src_idx]
        src_mp4 = Path(entry["mp4_path"])
        if not src_mp4.is_file():
            raise FileNotFoundError(f"Source MP4 missing: {src_mp4}")

        dst_mp4 = VIDEOS_DIR / f"{bid}.mp4"
        enc_meta = _write_muted_mp4(src_mp4, dst_mp4)
        duration_ms = int(round((enc_meta["frames_written"] / max(enc_meta["fps"], 1e-6)) * 1000.0))

        public_items.append(
            {
                "blind_id": bid,
                "video_rel_path": f"muted_videos_blind/{bid}.mp4",
                "duration_ms": duration_ms,
                "fps": enc_meta["fps"],
                "frames_written": enc_meta["frames_written"],
                "width": enc_meta["width"],
                "height": enc_meta["height"],
                "codec": enc_meta["codec"],
                "size_bytes": enc_meta["size_bytes"],
                "has_audio_track": False,
            }
        )
        private_key_items.append(
            {
                "blind_id": bid,
                "sample_id": entry["sample_id"],
                "tag": entry["tag"],
                "order_in_manifest": entry["order_in_cohort"],
                "dataset_raw_label": entry["dataset_raw_label"],
                "dataset_ekman": entry["dataset_ekman"],
                "agreement_tier": entry["agreement_tier"],
                "annotator_vote_count": entry["annotator_vote_count"],
                "annotator_vote_breakdown": entry["annotator_vote_breakdown"],
                "dialogue_session_id": entry["dialogue_session_id"],
                "speaker_key": entry["speaker_key"],
            }
        )
        print(f"  [{pos:02d}/35] {bid}.mp4 ({enc_meta['codec']}, {enc_meta['frames_written']}f, {duration_ms}ms)", flush=True)

    public_doc = {
        "schema_version": "task5_blind_review_35_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_items": len(public_items),
        "review_mode": "muted_video_only",
        "items": public_items,
    }
    private_doc = {
        "WARNING": "DO NOT OPEN BEFORE HUMAN BLIND REVIEW COMPLETES",
        "schema_version": "task5_blind_review_35_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "blind_seed": BLIND_SEED,
        "total_items": len(private_key_items),
        "mapping": private_key_items,
    }

    PUBLIC_MANIFEST_PATH.write_text(json.dumps(public_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    PRIVATE_KEY_PATH.write_text(json.dumps(private_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    dt = round(time.perf_counter() - t0, 2)
    print(f"\nGenerated 35 blinded muted MP4 videos in {dt}s.")
    print(f"  Public manifest: {PUBLIC_MANIFEST_PATH}")
    print(f"  Private key (DO NOT OPEN): {PRIVATE_KEY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
