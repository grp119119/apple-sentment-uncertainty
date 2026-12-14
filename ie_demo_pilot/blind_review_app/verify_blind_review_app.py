"""Automated Acceptance, Security, and 2-Reviewer Full Simulation Suite for Task 4 Blind Review App.

Verifies:
  1. Access-code authentication & cross-reviewer isolation (no guessable IDs, no reviewer listing).
  2. Media whitelist & path traversal / arbitrary file / key-file blocking.
  3. Blinding integrity (no `blind_id` / sample_id / model label leaked; 40px image header cropped).
  4. Independent random stage orders & exact order preservation across mid-stage resume.
  5. Enum validation, high-confidence `cannot_judge`, in-stage edits, and retry idempotency.
  6. Strict Stage 1 lock enforcement (server blocks Stage 1 reads/edits and blocks Stage 2 pre-lock).
  7. Stage 2 HTTP Range (206) support & anti-seek / drag-bypass / duration-forgery rejection.
  8. Full 2-reviewer simulation written STRICTLY under `results/simulated/` (never `results/real/`).
  9. Versioned CSV/JSON export (`task4_blind_review_v2`) consistency & empty legacy columns.
 10. Independent third-party recomputation from exported CSVs alone (raw agreement, `cannot_judge`,
     specific disagreements, and descriptive Cohen's kappa).
"""

from __future__ import annotations

import csv
import hashlib
import http.client
import json
import re
import shutil
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ie_demo_pilot.blind_review_app.server import (
    BLIND_IDS,
    KIT_DIR,
    RESULTS_DIR,
    SCHEMA_VERSION,
    TOKENS_DIR,
    create_server,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_plain_codes(handout_path: Path) -> dict[str, str]:
    codes: dict[str, str] = {}
    for line in handout_path.read_text(encoding="utf-8").splitlines():
        m = re.search(r"\(([a-z0-9_]+)\):\s*([a-z0-9-]+)", line)
        if m:
            codes[m.group(1)] = m.group(2)
    return codes


def _raw_http_request(
    host: str,
    port: int,
    method: str,
    raw_target: str,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.request(method, raw_target, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, data
    finally:
        conn.close()


def _json_req(
    host: str,
    port: int,
    method: str,
    path: str,
    token: str | None = None,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Review-Token"] = token
    raw_body = json.dumps(payload).encode("utf-8") if payload is not None else None
    status, _, data = _raw_http_request(host, port, method, path, headers=headers, body=raw_body)
    parsed = json.loads(data.decode("utf-8")) if data else {}
    return status, parsed


def _cohens_kappa(y1: list[str], y2: list[str]) -> float | None:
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


def run_acceptance_suite() -> dict[str, Any]:
    started = datetime.now(timezone.utc).isoformat()
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        status_s = "PASS" if passed else "FAIL"
        print(f"[{status_s}] {name}: {detail}")
        if not passed:
            raise AssertionError(f"Acceptance check failed: {name} -> {detail}")

    # Snapshot original blind_review_kit hashes before anything runs
    orig_kit_hashes = {
        p.name: _sha256_file(p)
        for p in sorted((KIT_DIR / "contact_sheets_blind").glob("B*.jpg"))
    }
    key_file = KIT_DIR.parent / "blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json"
    orig_key_hash = _sha256_file(key_file)

    # Clean ONLY results/simulated before simulation; verify results/real untouched
    sim_root = RESULTS_DIR / "simulated"
    real_root = RESULTS_DIR / "real"
    if sim_root.exists():
        shutil.rmtree(sim_root)
    sim_root.mkdir(parents=True, exist_ok=True)
    real_before = sorted(p.relative_to(real_root).as_posix() for p in real_root.rglob("*")) if real_root.exists() else []

    # Start live HTTP server on ephemeral 127.0.0.1 port
    server, store = create_server(host="127.0.0.1", port=0)
    host, port = server.server_address
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # 1. Health & registry check
        st, body = _json_req(host, port, "GET", "/api/health")
        record(
            "server_health_and_whitelist_count",
            st == 200 and body.get("registered_media_count") == 36 and body.get("schema_version") == SCHEMA_VERSION,
            f"status={st}, registered_media={body.get('registered_media_count')}, schema={body.get('schema_version')}",
        )

        # Verify access_registry.json stores hashes only (no plaintext access codes)
        handout = TOKENS_DIR / "PRIVATE_REVIEWER_CODES.txt"
        plain_codes = _parse_plain_codes(handout)
        reg_raw = (TOKENS_DIR / "access_registry.json").read_text(encoding="utf-8")
        no_plain_in_reg = all(code not in reg_raw for code in plain_codes.values()) and len(plain_codes) == 4
        record(
            "random_access_codes_hashed_in_registry",
            no_plain_in_reg,
            f"4 distinct accounts generated; plaintext absent from access_registry.json={no_plain_in_reg}",
        )

        sim1_code = plain_codes["sim_reviewer_1"]
        sim2_code = plain_codes["sim_reviewer_2"]

        # 2. Auth & Guessable ID Rejection
        for bad_code in ("", "R1", "R2", "reviewer_1", "sim_reviewer_1", "admin"):
            st_bad, _ = _json_req(host, port, "POST", "/api/auth", payload={"access_code": bad_code})
            assert st_bad == 401, f"Expected 401 for {bad_code!r}, got {st_bad}"
        st_unauth, _ = _json_req(host, port, "GET", "/api/session")
        st_list, _ = _json_req(host, port, "GET", "/api/reviewers", token=sim1_code)
        record(
            "auth_rejects_guessable_ids_and_no_listing",
            st_unauth == 401 and st_list == 403,
            f"guessable IDs all 401; unauth /api/session={st_unauth}; /api/reviewers={st_list}",
        )

        # 3. Path traversal & arbitrary file / key-file blocking
        attack_targets = [
            "/blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json",
            "/../outputs/visual_audit/blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json",
            "/static/../tokens/access_registry.json",
            "/static/../tokens/PRIVATE_REVIEWER_CODES.txt",
            "/static/%2e%2e/server.py",
            "/static/%252e%252e/server.py",
            "/api/media/stage1/../../blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json",
            "/api/media/stage1/B01",
            "/api/media/stage1/0",
            "/api/media/stage1/19",
            "/tokens/access_registry.json",
            "/results/real/reviewer_1/session_state.json",
            "/results/simulated/sim_reviewer_1/session_state.json",
            "/contact_sheets_annotated/rank_01_G00004_65_05_009.jpg",
        ]
        blocked_results = []
        for target in attack_targets:
            code_st, _, raw_resp = _raw_http_request(
                host,
                port,
                "GET",
                target,
                headers={"X-Review-Token": sim1_code},
            )
            assert code_st in (403, 404), f"Attack target {target} returned {code_st}"
            assert b"G0000" not in raw_resp and b"access_code_sha256" not in raw_resp
            blocked_results.append(f"{target}->{code_st}")
        record(
            "path_traversal_and_arbitrary_file_blocked",
            len(blocked_results) == len(attack_targets),
            f"all {len(blocked_results)} traversal/key/unregistered requests blocked (403/404)",
        )

        # 4. Login sim_reviewer_1 & verify zero blind_id leak + 40px header stripped on image
        st, auth1 = _json_req(host, port, "POST", "/api/auth", payload={"access_code": sim1_code})
        assert st == 200 and auth1["ok"]
        auth1_str = json.dumps(auth1, ensure_ascii=False)
        no_bid_leak = not re.search(r"\bB(0[1-9]|1[0-8])\b", auth1_str) and "G0000" not in auth1_str
        record(
            "client_payload_blinding_no_id_leak",
            no_bid_leak and auth1["session"]["current_stage"] == "stage1",
            f"no B01..B18 or G0000 in /api/auth response; pool={auth1['session']['data_pool']}",
        )

        # Verify Stage 1 image served cleanly & cropped from 554px to 514px (top 40px header removed)
        st_img, hdr_img, img_bytes = _raw_http_request(
            host, port, "GET", f"/api/media/stage1/1?token={sim1_code}"
        )
        decoded_img = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        record(
            "stage1_image_header_cropped_in_memory",
            st_img == 200
            and decoded_img is not None
            and decoded_img.shape == (514, 1350, 3)
            and "no-store" in hdr_img.get("cache-control", ""),
            f"status={st_img}, shape={decoded_img.shape if decoded_img is not None else None}, cache-control={hdr_img.get('cache-control')}",
        )

        # Verify Stage 2 media & submit blocked BEFORE Stage 1 lock
        st_s2_pre_media, _, _ = _raw_http_request(
            host, port, "GET", f"/api/media/stage2/1?token={sim1_code}"
        )
        st_s2_pre_sub, err_s2_pre = _json_req(
            host,
            port,
            "POST",
            "/api/stage2/submit",
            token=sim1_code,
            payload={"position": 1, "emotion": "joy", "confidence": 4, "notes": ""},
        )
        record(
            "stage2_blocked_before_stage1_lock",
            st_s2_pre_media == 403 and st_s2_pre_sub == 403 and err_s2_pre.get("error") == "STAGE1_NOT_LOCKED",
            f"pre-lock media={st_s2_pre_media}, submit={st_s2_pre_sub} ({err_s2_pre.get('error')})",
        )

        # 5. Enum validation & high-confidence cannot_judge + retry idempotency + in-stage edit
        st_bad_emo, _ = _json_req(
            host, port, "POST", "/api/stage1/submit", token=sim1_code,
            payload={"position": 1, "emotion": "开心", "confidence": 3},
        )
        st_bad_conf, _ = _json_req(
            host, port, "POST", "/api/stage1/submit", token=sim1_code,
            payload={"position": 1, "emotion": "joy", "confidence": 6},
        )
        st_hc_cj, resp_cj = _json_req(
            host, port, "POST", "/api/stage1/submit", token=sim1_code,
            payload={
                "position": 1,
                "emotion": "cannot_judge",
                "confidence": 5,
                "notes": "高信心无法判断测试",
                "response_time_ms": 2100,
                "client_submission_id": "sim1-s1-p1-v1",
            },
        )
        # Retry with exact same client_submission_id (idempotent)
        st_retry, resp_retry = _json_req(
            host, port, "POST", "/api/stage1/submit", token=sim1_code,
            payload={
                "position": 1,
                "emotion": "cannot_judge",
                "confidence": 5,
                "notes": "高信心无法判断测试",
                "response_time_ms": 2100,
                "client_submission_id": "sim1-s1-p1-v1",
            },
        )
        record(
            "enum_validation_high_conf_cannot_judge_and_idempotency",
            st_bad_emo == 400
            and st_bad_conf == 400
            and st_hc_cj == 200
            and st_retry == 200
            and resp_retry.get("idempotent_replay") is True,
            f"bad_emo={st_bad_emo}, bad_conf={st_bad_conf}, high_conf_cannot_judge={st_hc_cj}, retry_idempotent={resp_retry.get('idempotent_replay')}",
        )

        # Load server-side state snapshot to inspect simulated orders & build deterministic test labels
        sim1_state_path = sim_root / "sim_reviewer_1" / "session_state.json"
        s1_state_before = json.loads(sim1_state_path.read_text(encoding="utf-8"))
        order1_initial = list(s1_state_before["stage1_order"])
        order2_initial = list(s1_state_before["stage2_order"])

        # Deterministic ground-truth answers keyed by blind_id for BOTH simulated reviewers
        # Designed to include exact agreements, disagreements, and cannot_judge cases!
        sim_truth: dict[str, dict[str, dict[str, Any]]] = {
            "sim_reviewer_1": {},
            "sim_reviewer_2": {},
        }
        s1_pattern_r1 = [
            "sadness", "surprise", "joy", "anger", "joy", "cannot_judge",
            "joy", "cannot_judge", "sadness", "disgust", "sadness", "sadness",
            "cannot_judge", "joy", "neutral", "surprise", "joy", "neutral",
        ]
        s2_pattern_r1 = [
            "anger", "anger", "joy", "anger", "joy", "anger",
            "joy", "anger", "sadness", "surprise", "sadness", "cannot_judge",
            "anger", "joy", "neutral", "neutral", "joy", "neutral",
        ]
        s1_pattern_r2 = [
            "sadness", "cannot_judge", "joy", "anger", "joy", "sadness",
            "joy", "fear", "sadness", "cannot_judge", "sadness", "sadness",
            "fear", "joy", "neutral", "surprise", "joy", "cannot_judge",
        ]
        s2_pattern_r2 = [
            "anger", "anger", "joy", "anger", "joy", "anger",
            "joy", "cannot_judge", "sadness", "surprise", "sadness", "anger",
            "anger", "joy", "neutral", "surprise", "joy", "neutral",
        ]
        for idx, bid in enumerate(BLIND_IDS):
            sim_truth["sim_reviewer_1"][bid] = {
                "s1_emotion": s1_pattern_r1[idx],
                "s1_conf": 5 if s1_pattern_r1[idx] == "cannot_judge" else ((idx % 5) + 1),
                "s1_notes": f"sim1静态备注_{idx + 1}" if idx % 3 == 0 else "",
                "s2_emotion": s2_pattern_r1[idx],
                "s2_conf": 4 if s2_pattern_r1[idx] == "cannot_judge" else (((idx + 2) % 5) + 1),
                "s2_notes": f"sim1视频备注_{idx + 1}" if idx % 4 == 0 else "",
            }
            sim_truth["sim_reviewer_2"][bid] = {
                "s1_emotion": s1_pattern_r2[idx],
                "s1_conf": 4 if s1_pattern_r2[idx] == "cannot_judge" else (((idx + 1) % 5) + 1),
                "s1_notes": f"sim2静态备注_{idx + 1}" if idx % 5 == 0 else "",
                "s2_emotion": s2_pattern_r2[idx],
                "s2_conf": 5 if s2_pattern_r2[idx] == "cannot_judge" else (((idx + 3) % 5) + 1),
                "s2_notes": f"sim2视频备注_{idx + 1}" if idx % 3 == 1 else "",
            }

        # Submit Stage 1 items 1..7 for sim_reviewer_1 (including editing pos 1 from earlier test)
        for pos in range(1, 8):
            bid = order1_initial[pos - 1]
            t = sim_truth["sim_reviewer_1"][bid]
            st_sub, _ = _json_req(
                host, port, "POST", "/api/stage1/submit", token=sim1_code,
                payload={
                    "position": pos,
                    "emotion": t["s1_emotion"],
                    "confidence": t["s1_conf"],
                    "notes": t["s1_notes"],
                    "response_time_ms": 1500 + pos * 100,
                    "client_submission_id": f"sim1-s1-p{pos}-final",
                },
            )
            assert st_sub == 200

        # Simulate mid-Stage-1 refresh / resume
        st_res, res1 = _json_req(host, port, "GET", "/api/session", token=sim1_code)
        s1_state_after_resume = json.loads(sim1_state_path.read_text(encoding="utf-8"))
        record(
            "stage1_resume_preserves_order_and_progress",
            st_res == 200
            and res1["session"]["stage1_completed_count"] == 7
            and res1["session"]["next_position"] == 8
            and s1_state_after_resume["stage1_order"] == order1_initial
            and s1_state_after_resume["stage2_order"] == order2_initial
            and order1_initial != order2_initial,
            f"completed=7, next_pos={res1['session']['next_position']}, stage1_order!=stage2_order={order1_initial != order2_initial}, order preserved=True",
        )

        # Submit items 8..17 and verify early lock is rejected
        for pos in range(8, 18):
            bid = order1_initial[pos - 1]
            t = sim_truth["sim_reviewer_1"][bid]
            st_sub, _ = _json_req(
                host, port, "POST", "/api/stage1/submit", token=sim1_code,
                payload={
                    "position": pos,
                    "emotion": t["s1_emotion"],
                    "confidence": t["s1_conf"],
                    "notes": t["s1_notes"],
                    "response_time_ms": 1500 + pos * 100,
                    "client_submission_id": f"sim1-s1-p{pos}-final",
                },
            )
            assert st_sub == 200

        st_early_lock, early_lock_body = _json_req(host, port, "POST", "/api/stage1/lock", token=sim1_code, payload={})
        record(
            "stage1_lock_rejected_when_incomplete",
            st_early_lock == 400 and early_lock_body.get("missing_positions") == [18],
            f"status={st_early_lock}, missing={early_lock_body.get('missing_positions')}",
        )

        # Submit pos 18, lock Stage 1, and verify permanent lock enforcement
        bid18 = order1_initial[17]
        t18 = sim_truth["sim_reviewer_1"][bid18]
        st_sub18, _ = _json_req(
            host, port, "POST", "/api/stage1/submit", token=sim1_code,
            payload={
                "position": 18,
                "emotion": t18["s1_emotion"],
                "confidence": t18["s1_conf"],
                "notes": t18["s1_notes"],
                "response_time_ms": 3300,
                "client_submission_id": "sim1-s1-p18-final",
            },
        )
        assert st_sub18 == 200
        st_lock, lock_body = _json_req(host, port, "POST", "/api/stage1/lock", token=sim1_code, payload={})
        st_lock_again, lock_again_body = _json_req(host, port, "POST", "/api/stage1/lock", token=sim1_code, payload={})
        st_s1_media_post, _, _ = _raw_http_request(host, port, "GET", f"/api/media/stage1/1?token={sim1_code}")
        st_s1_edit_post, err_s1_edit = _json_req(
            host, port, "POST", "/api/stage1/submit", token=sim1_code,
            payload={"position": 1, "emotion": "joy", "confidence": 3},
        )
        record(
            "stage1_lock_irreversible_and_no_stage1_echo",
            st_lock == 200
            and lock_body["session"]["stage1_locked"] is True
            and lock_body["session"]["stage1_answers"] is None
            and st_lock_again == 200
            and lock_again_body.get("already_locked") is True
            and st_s1_media_post == 403
            and st_s1_edit_post == 409
            and err_s1_edit.get("error") == "STAGE1_LOCKED",
            f"locked=True, stage1_answers=None, media_after_lock={st_s1_media_post}, edit_after_lock={st_s1_edit_post}",
        )

        # 6. Stage 2 HTTP Range (206) support & Anti-Seek / Drag / Forgery Rejection
        st_rng, hdr_rng, rng_bytes = _raw_http_request(
            host,
            port,
            "GET",
            f"/api/media/stage2/1?token={sim1_code}",
            headers={"Range": "bytes=0-1023"},
        )
        record(
            "stage2_video_http_range_206_support",
            st_rng == 206
            and len(rng_bytes) == 1024
            and hdr_rng.get("accept-ranges") == "bytes"
            and hdr_rng.get("content-range", "").startswith("bytes 0-1023/"),
            f"status={st_rng}, len={len(rng_bytes)}, content-range={hdr_rng.get('content-range')}",
        )

        pos1_s2_bid = order2_initial[0]
        true_dur_ms = store.video_durations_ms[pos1_s2_bid]

        # Test 5 bypass attacks against Stage 2 single-continuous-pass + coverage-gate verification
        bypass_cases = [
            (
                "incomplete_flag",
                {
                    "single_continuous_pass_completed": False,
                    "completed_full_play": False,
                    "play_count": 1,
                    "ended_count": 0,
                    "watched_coverage_ratio": 0.5,
                    "video_duration_ms": true_dur_ms,
                    "single_pass_elapsed_ms": true_dur_ms,
                    "actual_play_elapsed_ms": true_dur_ms,
                    "seek_forward_blocked_count": 0,
                },
            ),
            (
                "drag_to_end_low_coverage",
                {
                    "single_continuous_pass_completed": True,
                    "completed_full_play": True,
                    "play_count": 1,
                    "ended_count": 1,
                    "watched_coverage_ratio": 0.90,  # Below 0.95 coverage gate
                    "video_duration_ms": true_dur_ms,
                    "single_pass_elapsed_ms": true_dur_ms,
                    "actual_play_elapsed_ms": true_dur_ms,
                    "seek_forward_blocked_count": 2,
                },
            ),
            (
                "no_continuous_pass_flag",
                {
                    "single_continuous_pass_completed": False,
                    "completed_full_play": True,
                    "play_count": 2,
                    "ended_count": 1,
                    "watched_coverage_ratio": 1.0,
                    "video_duration_ms": true_dur_ms,
                    "single_pass_elapsed_ms": true_dur_ms,
                    "actual_play_elapsed_ms": true_dur_ms * 2,
                    "seek_forward_blocked_count": 1,
                },
            ),
            (
                "fast_forward_below_timing_tolerance",
                {
                    "single_continuous_pass_completed": True,
                    "completed_full_play": True,
                    "play_count": 1,
                    "ended_count": 1,
                    "watched_coverage_ratio": 0.99,
                    "video_duration_ms": true_dur_ms,
                    "single_pass_elapsed_ms": max(100, true_dur_ms - 600),
                    "actual_play_elapsed_ms": true_dur_ms,
                    "seek_forward_blocked_count": 0,
                },
            ),
            (
                "forged_short_duration",
                {
                    "single_continuous_pass_completed": True,
                    "completed_full_play": True,
                    "play_count": 1,
                    "ended_count": 1,
                    "watched_coverage_ratio": 1.0,
                    "video_duration_ms": 100,
                    "single_pass_elapsed_ms": 500,
                    "actual_play_elapsed_ms": 500,
                    "seek_forward_blocked_count": 0,
                },
            ),
        ]
        for label, bad_pb in bypass_cases:
            st_bp, err_bp = _json_req(
                host, port, "POST", "/api/stage2/submit", token=sim1_code,
                payload={
                    "position": 1,
                    "emotion": "joy",
                    "confidence": 3,
                    "notes": "",
                    "response_time_ms": 2000,
                    "playback": bad_pb,
                },
            )
            assert st_bp == 400 and err_bp.get("error") == "PLAYBACK_INCOMPLETE", (
                f"Bypass {label} should have failed with 400 PLAYBACK_INCOMPLETE, got {st_bp} {err_bp}"
            )
        record(
            "stage2_playback_anti_seek_and_forgery_rejected",
            True,
            f"all {len(bypass_cases)} bypass attacks rejected with 400 PLAYBACK_INCOMPLETE",
        )

        # Complete Stage 2 for sim_reviewer_1 (with replay count=2, blocked seek=1, mid-stage resume, retry idempotency)
        for pos in range(1, 19):
            bid = order2_initial[pos - 1]
            dur = store.video_durations_ms[bid]
            t = sim_truth["sim_reviewer_1"][bid]
            play_cnt = 2 if pos % 3 == 0 else 1
            pb_ok = {
                "single_continuous_pass_completed": True,
                "completed_full_play": True,
                "play_count": play_cnt,
                "ended_count": play_cnt,
                "watched_coverage_ratio": 0.995,
                "video_duration_ms": dur,
                "single_pass_elapsed_ms": dur,
                "actual_play_elapsed_ms": int(dur * play_cnt + 120),
                "seek_forward_blocked_count": 1 if pos == 1 else 0,
            }
            payload_s2 = {
                "position": pos,
                "emotion": t["s2_emotion"],
                "confidence": t["s2_conf"],
                "notes": t["s2_notes"],
                "response_time_ms": dur + 1800,
                "client_submission_id": f"sim1-s2-p{pos}-v1",
                "playback": pb_ok,
            }
            st_s2, r_s2 = _json_req(host, port, "POST", "/api/stage2/submit", token=sim1_code, payload=payload_s2)
            assert st_s2 == 200 and r_s2["ok"]
            if pos == 1:
                # Test Stage 2 submit retry idempotency
                st_s2_rep, r_s2_rep = _json_req(
                    host, port, "POST", "/api/stage2/submit", token=sim1_code, payload=payload_s2
                )
                assert st_s2_rep == 200 and r_s2_rep.get("idempotent_replay") is True
            if pos == 9:
                # Test Stage 2 mid-stage resume
                st_s2_mid, r_s2_mid = _json_req(host, port, "GET", "/api/session", token=sim1_code)
                assert st_s2_mid == 200 and r_s2_mid["session"]["stage2_completed_count"] == 9
                assert r_s2_mid["session"]["next_position"] == 10

        st_fin1, fin1 = _json_req(host, port, "POST", "/api/stage2/finalize", token=sim1_code, payload={})
        st_post_fin_edit, _ = _json_req(
            host, port, "POST", "/api/stage2/submit", token=sim1_code,
            payload={"position": 1, "emotion": "joy", "confidence": 3, "playback": {}},
        )
        st_post_fin_media, _, _ = _raw_http_request(host, port, "GET", f"/api/media/stage2/1?token={sim1_code}")
        record(
            "sim_reviewer_1_full_cycle_and_post_finalize_lock",
            st_fin1 == 200
            and fin1["session"]["stage2_completed"] is True
            and st_post_fin_edit == 409
            and st_post_fin_media == 403,
            f"finalized=True, exports={fin1['session']['exported_filenames']}, post_edit={st_post_fin_edit}, post_media={st_post_fin_media}",
        )

        # 7. Independent sim_reviewer_2 full cycle (verifying total isolation from sim_reviewer_1)
        st_a2, a2 = _json_req(host, port, "POST", "/api/auth", payload={"access_code": sim2_code})
        assert st_a2 == 200 and a2["session"]["stage1_completed_count"] == 0 and a2["session"]["stage1_locked"] is False
        sim2_state_path = sim_root / "sim_reviewer_2" / "session_state.json"
        s2_init = json.loads(sim2_state_path.read_text(encoding="utf-8"))
        r2_o1, r2_o2 = s2_init["stage1_order"], s2_init["stage2_order"]
        assert r2_o1 != r2_o2 and r2_o1 != order1_initial

        for pos in range(1, 19):
            bid = r2_o1[pos - 1]
            t = sim_truth["sim_reviewer_2"][bid]
            st_s, _ = _json_req(
                host, port, "POST", "/api/stage1/submit", token=sim2_code,
                payload={
                    "position": pos,
                    "emotion": t["s1_emotion"],
                    "confidence": t["s1_conf"],
                    "notes": t["s1_notes"],
                    "response_time_ms": 1400 + pos * 80,
                    "client_submission_id": f"sim2-s1-p{pos}",
                },
            )
            assert st_s == 200
        st_l2, _ = _json_req(host, port, "POST", "/api/stage1/lock", token=sim2_code, payload={})
        assert st_l2 == 200

        for pos in range(1, 19):
            bid = r2_o2[pos - 1]
            dur = store.video_durations_ms[bid]
            t = sim_truth["sim_reviewer_2"][bid]
            st_s, _ = _json_req(
                host, port, "POST", "/api/stage2/submit", token=sim2_code,
                payload={
                    "position": pos,
                    "emotion": t["s2_emotion"],
                    "confidence": t["s2_conf"],
                    "notes": t["s2_notes"],
                    "response_time_ms": dur + 1200,
                    "client_submission_id": f"sim2-s2-p{pos}",
                    "playback": {
                        "single_continuous_pass_completed": True,
                        "completed_full_play": True,
                        "play_count": 1,
                        "ended_count": 1,
                        "watched_coverage_ratio": 1.0,
                        "video_duration_ms": dur,
                        "single_pass_elapsed_ms": dur + 20,
                        "actual_play_elapsed_ms": dur + 60,
                        "seek_forward_blocked_count": 0,
                    },
                },
            )
            assert st_s == 200
        st_fin2, fin2 = _json_req(host, port, "POST", "/api/stage2/finalize", token=sim2_code, payload={})
        assert st_fin2 == 200 and fin2["session"]["stage2_completed"] is True
        record(
            "sim_reviewer_2_isolated_full_cycle",
            True,
            f"independent orders confirmed (r2_o1!=r1_o1 and r2_o1!=r2_o2); exports={fin2['session']['exported_filenames']}",
        )

        # 8. Verify real vs simulated directory separation & kit file immutability
        real_after = sorted(p.relative_to(real_root).as_posix() for p in real_root.rglob("*")) if real_root.exists() else []
        kit_after = {
            p.name: _sha256_file(p)
            for p in sorted((KIT_DIR / "contact_sheets_blind").glob("B*.jpg"))
        }
        key_after = _sha256_file(key_file)
        record(
            "data_pool_isolation_and_kit_immutability",
            real_before == real_after == [] and orig_kit_hashes == kit_after and orig_key_hash == key_after,
            f"results/real untouched (entries={len(real_after)}), all 18 original blind images & key SHA-256 unchanged",
        )

        # 9. Verify Versioned CSV & JSON Export Schema Consistency & Empty Legacy Columns
        for rid in ("sim_reviewer_1", "sim_reviewer_2"):
            csv_p = sim_root / rid / f"{rid}_blind_review_v2.csv"
            json_p = sim_root / rid / f"{rid}_blind_review_v2.json"
            with csv_p.open("r", encoding="utf-8-sig", newline="") as cf:
                csv_rows = list(csv.DictReader(cf))
            jdoc = json.loads(json_p.read_text(encoding="utf-8"))
            assert len(csv_rows) == 18 and len(jdoc["items"]) == 18
            assert jdoc["schema_version"] == SCHEMA_VERSION
            for crow, jitem in zip(csv_rows, jdoc["items"]):
                assert crow["schema_version"] == SCHEMA_VERSION
                assert crow["blind_id"] == jitem["blind_id"]
                assert crow["data_pool"] == "simulated"
                # Legacy columns MUST be strictly empty
                for legacy_col in ("target_face_ok", "visual_quality_issue", "confidence_1_to_5", "notes"):
                    assert crow[legacy_col] == "", f"Legacy col {legacy_col} not empty: {crow[legacy_col]!r}"
                assert crow["emotion_from_5frames"] == jitem["stage1_5frames"]["emotion"]
                assert int(crow["confidence_5frames_1_to_5"]) == jitem["stage1_5frames"]["confidence_1_to_5"]
                assert crow["notes_5frames"] == jitem["stage1_5frames"]["notes"]
                assert crow["emotion_from_muted_video"] == jitem["stage2_muted_video"]["emotion"]
                assert int(crow["confidence_muted_video_1_to_5"]) == jitem["stage2_muted_video"]["confidence_1_to_5"]
                assert crow["notes_muted_video"] == jitem["stage2_muted_video"]["notes"]
                assert crow["stage2_single_continuous_pass_completed"] == "True"
                assert crow["stage2_coverage_gate_met"] == "True"
        record(
            "versioned_csv_json_parity_and_empty_legacy_columns",
            True,
            "18/18 rows match 100% between CSV and JSON for both simulated reviewers; all 4 legacy columns strictly empty",
        )

        # 10. Independent Third-Party Recomputation from Exported CSVs ONLY
        def read_csv_by_bid(path: Path) -> dict[str, dict[str, str]]:
            with path.open("r", encoding="utf-8-sig", newline="") as cf:
                return {row["blind_id"]: row for row in csv.DictReader(cf)}

        c1 = read_csv_by_bid(sim_root / "sim_reviewer_1" / "sim_reviewer_1_blind_review_v2.csv")
        c2 = read_csv_by_bid(sim_root / "sim_reviewer_2" / "sim_reviewer_2_blind_review_v2.csv")

        def recompute_stage(col: str) -> dict[str, Any]:
            y1 = [c1[b][col] for b in BLIND_IDS]
            y2 = [c2[b][col] for b in BLIND_IDS]
            raw_agree = sum(1 for a, b in zip(y1, y2) if a == b)
            r1_cj = [b for b in BLIND_IDS if c1[b][col] == "cannot_judge"]
            r2_cj = [b for b in BLIND_IDS if c2[b][col] == "cannot_judge"]
            any_cj = sorted(set(r1_cj) | set(r2_cj))
            disagreements = [
                {"blind_id": b, "r1": c1[b][col], "r2": c2[b][col]}
                for b in BLIND_IDS
                if c1[b][col] != c2[b][col]
            ]
            return {
                "n": len(BLIND_IDS),
                "raw_agreement_count": raw_agree,
                "raw_agreement_rate": round(raw_agree / len(BLIND_IDS), 4),
                "r1_cannot_judge_count": len(r1_cj),
                "r2_cannot_judge_count": len(r2_cj),
                "at_least_one_cannot_judge_count": len(any_cj),
                "disagreement_count": len(disagreements),
                "disagreements": disagreements,
                "descriptive_cohens_kappa": _cohens_kappa(y1, y2),
            }

        recomp_s1 = recompute_stage("emotion_from_5frames")
        recomp_s2 = recompute_stage("emotion_from_muted_video")

        # Cross-verify against known injected ground truth
        exp_s1_agree = sum(1 for a, b in zip(s1_pattern_r1, s1_pattern_r2) if a == b)
        exp_s2_agree = sum(1 for a, b in zip(s2_pattern_r1, s2_pattern_r2) if a == b)
        recomp_ok = (
            recomp_s1["raw_agreement_count"] == exp_s1_agree
            and recomp_s2["raw_agreement_count"] == exp_s2_agree
            and recomp_s1["r1_cannot_judge_count"] == s1_pattern_r1.count("cannot_judge")
            and recomp_s2["r2_cannot_judge_count"] == s2_pattern_r2.count("cannot_judge")
        )
        record(
            "independent_recomputation_from_exported_csvs",
            recomp_ok,
            (
                f"Stage1 agree={recomp_s1['raw_agreement_count']}/18 (kappa={recomp_s1['descriptive_cohens_kappa']}), "
                f"Stage2 agree={recomp_s2['raw_agreement_count']}/18 (kappa={recomp_s2['descriptive_cohens_kappa']}); "
                f"100% matches injected simulation truth"
            ),
        )

        report = {
            "verification_name": "Task 4 Blind Review App Automated Acceptance & Simulation Suite",
            "schema_version": SCHEMA_VERSION,
            "started_at_utc": started,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "all_passed": all(c["passed"] for c in checks),
            "passed_count": sum(1 for c in checks if c["passed"]),
            "total_checks": len(checks),
            "checks": checks,
            "simulated_recomputation_summary": {
                "stage1_5frames": recomp_s1,
                "stage2_muted_video": recomp_s2,
            },
            "exported_sample_files": {
                "sim_reviewer_1_csv": "ie_demo_pilot/blind_review_app/results/simulated/sim_reviewer_1/sim_reviewer_1_blind_review_v2.csv",
                "sim_reviewer_1_json": "ie_demo_pilot/blind_review_app/results/simulated/sim_reviewer_1/sim_reviewer_1_blind_review_v2.json",
                "sim_reviewer_2_csv": "ie_demo_pilot/blind_review_app/results/simulated/sim_reviewer_2/sim_reviewer_2_blind_review_v2.csv",
                "sim_reviewer_2_json": "ie_demo_pilot/blind_review_app/results/simulated/sim_reviewer_2/sim_reviewer_2_blind_review_v2.json",
            },
        }
        log_path = sim_root / "acceptance_verification_log.json"
        log_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    res = run_acceptance_suite()
    print(f"\nALL PASSED: {res['all_passed']} ({res['passed_count']}/{res['total_checks']})")
    raise SystemExit(0 if res["all_passed"] else 1)
