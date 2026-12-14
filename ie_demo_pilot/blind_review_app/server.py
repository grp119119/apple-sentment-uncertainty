"""Task 4 Exploratory Human Visual Blind Review Local Web Server.

Strict boundaries:
  - Self-contained under `ie_demo_pilot/blind_review_app/`.
  - Does NOT modify perception, policy, thresholds, or existing logs.
  - NEVER reads or exposes `blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json`
    or any model predictions / raw human annotations.
  - Pre-registers ONLY the 36 blind media files (18 contact sheets + 18 muted videos);
    rejects all unregistered/traversal paths.
  - Default bind strictly restricted to `127.0.0.1:8765`.
  - Per-reviewer high-entropy random access codes with isolated session storage
    (`results/real/<reviewer_id>/` vs `results/simulated/<reviewer_id>/`).
  - Server-side enforcement of Stage 1 lock, independent per-stage random order,
    strict Stage 2 anti-seek full playback verification, idempotent retries,
    and versioned CSV/JSON export (`schema_version = task4_blind_review_v2`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import cv2

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent.parent
KIT_DIR = ROOT_DIR / "ie_demo_pilot" / "outputs" / "visual_audit" / "blind_review_kit"
STATIC_DIR = APP_DIR / "static"
TOKENS_DIR = APP_DIR / "tokens"
RESULTS_DIR = APP_DIR / "results"

SCHEMA_VERSION = "task4_blind_review_v2"
APP_VERSION = "1.0.0"

BLIND_IDS: tuple[str, ...] = tuple(f"B{i:02d}" for i in range(1, 19))
TOTAL_ITEMS = len(BLIND_IDS)

# Header height drawn by diagnose_task2_visual.py on blind contact sheets (40px dark bar with "Blind Sample ID: Bxx")
BLIND_SHEET_HEADER_CROP_PX = 40

EMOTION_OPTIONS: tuple[tuple[str, str], ...] = (
    ("joy", "开心"),
    ("sadness", "悲伤"),
    ("anger", "愤怒"),
    ("fear", "恐惧"),
    ("surprise", "惊讶"),
    ("disgust", "厌恶"),
    ("neutral", "中性"),
    ("cannot_judge", "无法判断"),
)
ALLOWED_EMOTIONS: dict[str, str] = dict(EMOTION_OPTIONS)

# Playback verification constants: single continuous pass + explicit timing tolerance + coverage gate
MIN_WATCHED_COVERAGE_THRESHOLD = 0.95
TIMING_TOLERANCE_RATIO = 0.08
TIMING_TOLERANCE_MIN_MS = 150
TIMING_TOLERANCE_MAX_MS = 300
MIN_SINGLE_PASS_FLOOR_MS = 450
DURATION_TOLERANCE_RATIO = 0.15


def compute_timing_tolerance_ms(duration_ms: int) -> int:
    """Explicit allowed browser timing jitter tolerance for a single continuous pass."""
    return min(TIMING_TOLERANCE_MAX_MS, max(TIMING_TOLERANCE_MIN_MS, int(round(duration_ms * TIMING_TOLERANCE_RATIO))))

STATIC_WHITELIST: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/static/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

DEFAULT_ACCOUNTS: tuple[tuple[str, str, str, str], ...] = (
    ("reviewer_1", "real", "正式评审 1", "r1"),
    ("reviewer_2", "real", "正式评审 2", "r2"),
    ("sim_reviewer_1", "simulated", "模拟验收评审 1", "sim1"),
    ("sim_reviewer_2", "simulated", "模拟验收评审 2", "sim2"),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT_DIR),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unavailable"


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text to path via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _generate_access_code(prefix: str) -> str:
    """Generate a high-entropy yet human-typeable random access code."""
    alphabet = "23456789abcdefghjkmnpqrstuvwxyz"
    part1 = "".join(secrets.choice(alphabet) for _ in range(4))
    part2 = "".join(secrets.choice(alphabet) for _ in range(4))
    part3 = "".join(secrets.choice(alphabet) for _ in range(4))
    return f"{prefix}-{part1}-{part2}-{part3}"


def ensure_access_registry(tokens_dir: Path = TOKENS_DIR) -> tuple[dict[str, Any], dict[str, str] | None]:
    """Ensure access_registry.json exists with random codes; never overwrite existing real codes."""
    tokens_dir.mkdir(parents=True, exist_ok=True)
    reg_path = tokens_dir / "access_registry.json"
    handout_path = tokens_dir / "PRIVATE_REVIEWER_CODES.txt"

    if reg_path.exists():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        return reg, None

    accounts: list[dict[str, Any]] = []
    plain_codes: dict[str, str] = {}
    for reviewer_id, pool, label, prefix in DEFAULT_ACCOUNTS:
        code = _generate_access_code(prefix)
        plain_codes[reviewer_id] = code
        accounts.append(
            {
                "reviewer_id": reviewer_id,
                "pool": pool,
                "display_label": label,
                "access_code_sha256": sha256_text(code),
                "created_at_utc": utc_now_iso(),
            }
        )

    reg = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": utc_now_iso(),
        "note": "Server-side auth registry only. NEVER expose via HTTP.",
        "accounts": accounts,
    }
    atomic_write_json(reg_path, reg)
    try:
        os.chmod(reg_path, 0o600)
    except OSError:
        pass

    lines = [
        "# Task 4 人工视觉盲审访问码（仅限研究负责人保管，请分别发给对应评审）",
        f"# 生成时间 (UTC): {reg['generated_at_utc']}",
        "",
        "## 正式评审账号（数据落盘至 results/real/）",
        f"  正式评审 1 (reviewer_1): {plain_codes['reviewer_1']}",
        f"  正式评审 2 (reviewer_2): {plain_codes['reviewer_2']}",
        "",
        "## 模拟验收账号（数据落盘至 results/simulated/，与正式数据完全隔离）",
        f"  模拟验收评审 1 (sim_reviewer_1): {plain_codes['sim_reviewer_1']}",
        f"  模拟验收评审 2 (sim_reviewer_2): {plain_codes['sim_reviewer_2']}",
        "",
        "提示：两位正式评审在同一台 Mac 上依次评测时，前一位完成后请点击页面右上角「退出当前评审账号」，",
        "再由下一位输入自己的独立访问码进入。切勿提前打开 blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json。",
    ]
    atomic_write_text(handout_path, "\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.chmod(handout_path, 0o600)
    except OSError:
        pass

    return reg, plain_codes


class BlindReviewStore:
    """Thread-safe pre-registered media store, access authenticator, and session manager."""

    def __init__(
        self,
        kit_dir: Path = KIT_DIR,
        tokens_dir: Path = TOKENS_DIR,
        results_dir: Path = RESULTS_DIR,
        static_dir: Path = STATIC_DIR,
    ) -> None:
        self.kit_dir = kit_dir.resolve()
        self.tokens_dir = tokens_dir.resolve()
        self.results_dir = results_dir.resolve()
        self.static_dir = static_dir.resolve()
        self.git_commit_sha = get_git_commit_sha()

        (self.results_dir / "real").mkdir(parents=True, exist_ok=True)
        (self.results_dir / "simulated").mkdir(parents=True, exist_ok=True)

        self.registry, self.initial_plain_codes = ensure_access_registry(self.tokens_dir)
        self._locks_guard = threading.Lock()
        self._reviewer_locks: dict[str, threading.Lock] = {}

        # Pre-register STRICTLY the 36 blind assets (18 cropped images + 18 muted videos)
        self.images_jpeg_bytes: dict[str, bytes] = {}
        self.video_paths: dict[str, Path] = {}
        self.video_durations_ms: dict[str, int] = {}
        self._load_preregistered_media()

    def _load_preregistered_media(self) -> None:
        sheets_dir = self.kit_dir / "contact_sheets_blind"
        videos_dir = self.kit_dir / "muted_videos_blind"

        for bid in BLIND_IDS:
            img_path = (sheets_dir / f"{bid}.jpg").resolve()
            vid_path = (videos_dir / f"{bid}.mp4").resolve()
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing blind contact sheet: {img_path}")
            if not vid_path.is_file():
                raise FileNotFoundError(f"Missing blind muted video: {vid_path}")

            # Dynamically crop off the top 40px header banner containing "Blind Sample ID: Bxx"
            # without modifying the original contact_sheets_blind/Bxx.jpg file on disk.
            img = cv2.imread(str(img_path))
            if img is None or img.shape[0] <= BLIND_SHEET_HEADER_CROP_PX + 20:
                raise RuntimeError(f"Invalid blind contact sheet image: {img_path}")
            cropped = img[BLIND_SHEET_HEADER_CROP_PX:, :]
            ok, buf = cv2.imencode(".jpg", cropped, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                raise RuntimeError(f"Failed to encode cropped contact sheet: {img_path}")
            self.images_jpeg_bytes[bid] = buf.tobytes()

            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to inspect blind muted video: {vid_path}")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            cap.release()
            if fps <= 0.0 or frames <= 0.0:
                raise RuntimeError(f"Invalid video duration metadata: {vid_path}")
            self.video_paths[bid] = vid_path
            self.video_durations_ms[bid] = int(round((frames / fps) * 1000.0))

    def _get_lock(self, reviewer_id: str) -> threading.Lock:
        with self._locks_guard:
            if reviewer_id not in self._reviewer_locks:
                self._reviewer_locks[reviewer_id] = threading.Lock()
            return self._reviewer_locks[reviewer_id]

    def authenticate(self, access_code: str) -> dict[str, Any] | None:
        if not isinstance(access_code, str):
            return None
        cleaned = access_code.strip()
        if not cleaned or len(cleaned) > 128:
            return None
        candidate_hash = sha256_text(cleaned)
        matched: dict[str, Any] | None = None
        for acct in self.registry.get("accounts", []):
            if hmac.compare_digest(candidate_hash, str(acct.get("access_code_sha256", ""))):
                matched = acct
        return matched

    def _reviewer_dir(self, account: dict[str, Any]) -> Path:
        pool = account["pool"]
        if pool not in {"real", "simulated"}:
            raise ValueError(f"Invalid pool: {pool}")
        rid = account["reviewer_id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{2,48}", rid):
            raise ValueError(f"Invalid reviewer_id: {rid}")
        return self.results_dir / pool / rid

    def _state_path(self, account: dict[str, Any]) -> Path:
        return self._reviewer_dir(account) / "session_state.json"

    @staticmethod
    def _generate_independent_orders() -> tuple[list[str], list[str]]:
        rng = secrets.SystemRandom()
        order1 = list(BLIND_IDS)
        rng.shuffle(order1)
        order2 = list(BLIND_IDS)
        for _ in range(16):
            rng.shuffle(order2)
            if order2 != order1:
                break
        return order1, order2

    def load_or_create_session(self, account: dict[str, Any]) -> dict[str, Any]:
        rid = account["reviewer_id"]
        with self._get_lock(rid):
            sp = self._state_path(account)
            if sp.exists():
                return json.loads(sp.read_text(encoding="utf-8"))

            stage1_order, stage2_order = self._generate_independent_orders()
            state = {
                "schema_version": SCHEMA_VERSION,
                "app_version": APP_VERSION,
                "git_commit_sha": self.git_commit_sha,
                "session_id": f"sess_{secrets.token_hex(8)}",
                "reviewer_id": rid,
                "display_label": account["display_label"],
                "data_pool": account["pool"],
                "frame_alignment_note": (
                    "Stage 1 5-frame contact sheets use the exact same 5 uniformly sampled "
                    "frames (sample_uniform_video_frames, num_frames=5) fed into HSEmotion in Task 4."
                ),
                "order_interpretation_boundary": (
                    "Stage order is fixed (Stage 1 static 5-frame -> lock -> Stage 2 muted video). "
                    "Independent per-stage shuffling reduces memory anchoring but cannot isolate "
                    "modality form from repeat-viewing familiarity or fatigue."
                ),
                "playback_verification_boundary": (
                    "Server validates browser-reported playback telemetry (cross-checked against "
                    "server-measured video duration) to verify a single continuous pass to ended "
                    "within explicit timing tolerance (150-300ms) and >=95% playback coverage gate. "
                    "It cannot prevent local browser script tampering or verify continuous reviewer gaze."
                ),
                "recomputation_scope_boundary": (
                    "Blind review exports alone are sufficient to independently recompute inter-rater "
                    "raw agreement, cannot_judge counts, inter-rater disagreements, and descriptive kappa. "
                    "Recomputing human-vs-model divergence additionally requires separate post-lock release "
                    "of blind_id_key, model output logs, and exact git/model run versions."
                ),
                "started_at_utc": utc_now_iso(),
                "stage1_order": stage1_order,
                "stage2_order": stage2_order,
                "stage1_locked": False,
                "stage1_locked_at_utc": None,
                "stage2_completed": False,
                "completed_at_utc": None,
                "stage1_responses": {},
                "stage2_responses": {},
                "exported_files": None,
            }
            atomic_write_json(sp, state)
            return state

    def sanitize_session_for_client(self, state: dict[str, Any]) -> dict[str, Any]:
        """Build client payload strictly hiding `blind_id`, stage orders, and locked Stage 1 answers."""
        s1_locked = bool(state["stage1_locked"])
        s2_done = bool(state["stage2_completed"])

        s1_by_pos: dict[str, dict[str, Any]] = {}
        s1_answered_positions: list[int] = []
        for pos_idx, bid in enumerate(state["stage1_order"], start=1):
            resp = state["stage1_responses"].get(bid)
            if resp is not None:
                s1_answered_positions.append(pos_idx)
                # Once Stage 1 is locked, NEVER echo Stage 1 answers back to the frontend!
                if not s1_locked:
                    s1_by_pos[str(pos_idx)] = {
                        "emotion": resp["emotion"],
                        "confidence": resp["confidence"],
                        "notes": resp["notes"],
                        "submitted_at_utc": resp["last_submitted_at_utc"],
                    }

        s2_by_pos: dict[str, dict[str, Any]] = {}
        s2_answered_positions: list[int] = []
        if s1_locked:
            for pos_idx, bid in enumerate(state["stage2_order"], start=1):
                resp = state["stage2_responses"].get(bid)
                if resp is not None:
                    s2_answered_positions.append(pos_idx)
                    if not s2_done:
                        s2_by_pos[str(pos_idx)] = {
                            "emotion": resp["emotion"],
                            "confidence": resp["confidence"],
                            "notes": resp["notes"],
                            "play_count": resp["playback"]["play_count"],
                            "submitted_at_utc": resp["last_submitted_at_utc"],
                        }

        if not s1_locked:
            current_stage = "stage1"
            answered_set = set(s1_answered_positions)
            next_pos = next((p for p in range(1, TOTAL_ITEMS + 1) if p not in answered_set), TOTAL_ITEMS)
        elif not s2_done:
            current_stage = "stage2"
            answered_set = set(s2_answered_positions)
            next_pos = next((p for p in range(1, TOTAL_ITEMS + 1) if p not in answered_set), TOTAL_ITEMS)
        else:
            current_stage = "completed"
            next_pos = TOTAL_ITEMS

        return {
            "schema_version": state["schema_version"],
            "session_id": state["session_id"],
            "display_label": state["display_label"],
            "data_pool": state["data_pool"],
            "total_items": TOTAL_ITEMS,
            "current_stage": current_stage,
            "next_position": next_pos,
            "stage1_locked": s1_locked,
            "stage1_locked_at_utc": state["stage1_locked_at_utc"],
            "stage1_completed_count": len(s1_answered_positions),
            "stage1_answered_positions": s1_answered_positions,
            "stage1_answers": None if s1_locked else s1_by_pos,
            "stage2_completed": s2_done,
            "completed_at_utc": state["completed_at_utc"],
            "stage2_completed_count": len(s2_answered_positions),
            "stage2_answered_positions": s2_answered_positions,
            "stage2_answers": s2_by_pos if (s1_locked and not s2_done) else None,
            "playback_rules": {
                "min_watched_coverage_threshold": MIN_WATCHED_COVERAGE_THRESHOLD,
                "timing_tolerance_ratio": TIMING_TOLERANCE_RATIO,
                "timing_tolerance_min_ms": TIMING_TOLERANCE_MIN_MS,
                "timing_tolerance_max_ms": TIMING_TOLERANCE_MAX_MS,
                "min_single_pass_floor_ms": MIN_SINGLE_PASS_FLOOR_MS,
            },
            "emotion_options": [
                {"code": code, "label": label} for code, label in EMOTION_OPTIONS
            ],
            "exported_filenames": (
                list(state["exported_files"].values()) if isinstance(state.get("exported_files"), dict) else None
            ),
        }

    def resolve_media(
        self,
        account: dict[str, Any],
        stage: str,
        position: int,
    ) -> tuple[str, Any] | tuple[int, str]:
        """Resolve pre-registered media strictly via server-side (stage, position) mapping."""
        if not (1 <= position <= TOTAL_ITEMS):
            return (HTTPStatus.NOT_FOUND, "INVALID_ITEM_POSITION")

        state = self.load_or_create_session(account)
        if stage == "stage1":
            if state["stage1_locked"]:
                return (HTTPStatus.FORBIDDEN, "STAGE1_LOCKED")
            bid = state["stage1_order"][position - 1]
            return ("image/jpeg", self.images_jpeg_bytes[bid])

        if stage == "stage2":
            if not state["stage1_locked"]:
                return (HTTPStatus.FORBIDDEN, "STAGE1_NOT_LOCKED")
            if state["stage2_completed"]:
                return (HTTPStatus.FORBIDDEN, "STAGE2_COMPLETED")
            bid = state["stage2_order"][position - 1]
            return ("video/mp4", self.video_paths[bid])

        return (HTTPStatus.NOT_FOUND, "INVALID_STAGE")

    @staticmethod
    def _validate_common_fields(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        pos = payload.get("position")
        if not isinstance(pos, int) or isinstance(pos, bool) or not (1 <= pos <= TOTAL_ITEMS):
            return None, "position must be an integer between 1 and 18"

        emotion = payload.get("emotion")
        if not isinstance(emotion, str) or emotion not in ALLOWED_EMOTIONS:
            return None, f"emotion must be one of {list(ALLOWED_EMOTIONS.keys())}"

        confidence = payload.get("confidence")
        if not isinstance(confidence, int) or isinstance(confidence, bool) or not (1 <= confidence <= 5):
            return None, "confidence must be an integer between 1 and 5"

        notes = payload.get("notes", "")
        if notes is None:
            notes = ""
        if not isinstance(notes, str):
            return None, "notes must be a string"
        notes = notes.strip()
        if len(notes) > 1000:
            return None, "notes length cannot exceed 1000 characters"

        rt = payload.get("response_time_ms", 0)
        if not isinstance(rt, (int, float)) or isinstance(rt, bool) or rt < 0:
            return None, "response_time_ms must be a non-negative number"

        sub_id = payload.get("client_submission_id")
        if sub_id is not None and (not isinstance(sub_id, str) or not sub_id.strip() or len(sub_id) > 128):
            return None, "client_submission_id must be a non-empty string up to 128 chars"

        return {
            "position": pos,
            "emotion": emotion,
            "emotion_label_zh": ALLOWED_EMOTIONS[emotion],
            "confidence": confidence,
            "notes": notes,
            "response_time_ms": int(round(float(rt))),
            "client_submission_id": sub_id.strip() if isinstance(sub_id, str) else None,
        }, None

    def submit_stage1(self, account: dict[str, Any], payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        clean, err = self._validate_common_fields(payload)
        if err or clean is None:
            return HTTPStatus.BAD_REQUEST, {"error": "VALIDATION_ERROR", "detail": err}

        rid = account["reviewer_id"]
        with self._get_lock(rid):
            sp = self._state_path(account)
            state = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
            if state is None:
                return HTTPStatus.BAD_REQUEST, {"error": "SESSION_NOT_INITIALIZED"}
            if state["stage1_locked"]:
                return HTTPStatus.CONFLICT, {"error": "STAGE1_LOCKED", "detail": "Stage 1 is permanently locked"}

            pos = clean["position"]
            bid = state["stage1_order"][pos - 1]
            existing = state["stage1_responses"].get(bid)
            now = utc_now_iso()

            if (
                existing is not None
                and clean["client_submission_id"] is not None
                and existing.get("last_client_submission_id") == clean["client_submission_id"]
            ):
                return HTTPStatus.OK, {
                    "ok": True,
                    "idempotent_replay": True,
                    "session": self.sanitize_session_for_client(state),
                }

            rev_count = (int(existing.get("revision_count", 0)) + 1) if existing is not None else 0
            first_ts = existing["first_submitted_at_utc"] if existing is not None else now
            state["stage1_responses"][bid] = {
                "blind_id": bid,
                "presentation_order": pos,
                "emotion": clean["emotion"],
                "emotion_label_zh": clean["emotion_label_zh"],
                "confidence": clean["confidence"],
                "notes": clean["notes"],
                "response_time_ms": clean["response_time_ms"],
                "revision_count": rev_count,
                "first_submitted_at_utc": first_ts,
                "last_submitted_at_utc": now,
                "last_client_submission_id": clean["client_submission_id"],
            }
            atomic_write_json(sp, state)
            return HTTPStatus.OK, {
                "ok": True,
                "idempotent_replay": False,
                "session": self.sanitize_session_for_client(state),
            }

    def lock_stage1(self, account: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        rid = account["reviewer_id"]
        with self._get_lock(rid):
            sp = self._state_path(account)
            if not sp.exists():
                return HTTPStatus.BAD_REQUEST, {"error": "SESSION_NOT_INITIALIZED"}
            state = json.loads(sp.read_text(encoding="utf-8"))
            if state["stage1_locked"]:
                return HTTPStatus.OK, {
                    "ok": True,
                    "already_locked": True,
                    "session": self.sanitize_session_for_client(state),
                }

            missing = [
                pos
                for pos, bid in enumerate(state["stage1_order"], start=1)
                if bid not in state["stage1_responses"]
            ]
            if missing:
                return HTTPStatus.BAD_REQUEST, {
                    "error": "STAGE1_INCOMPLETE",
                    "missing_positions": missing,
                    "detail": f"Stage 1 requires all {TOTAL_ITEMS} items before locking",
                }

            state["stage1_locked"] = True
            state["stage1_locked_at_utc"] = utc_now_iso()
            atomic_write_json(sp, state)
            return HTTPStatus.OK, {
                "ok": True,
                "already_locked": False,
                "session": self.sanitize_session_for_client(state),
            }

    def _validate_playback(self, bid: str, playback: Any) -> tuple[dict[str, Any] | None, str | None]:
        """Validate browser-reported telemetry for a single continuous pass to ended + coverage gate."""
        if not isinstance(playback, dict):
            return None, "playback telemetry object is required"

        if playback.get("single_continuous_pass_completed") is not True:
            return None, "single_continuous_pass_completed must be true"
        if playback.get("completed_full_play") is not True:
            return None, "completed_full_play must be true"

        play_count = playback.get("play_count")
        ended_count = playback.get("ended_count")
        seek_blocked = playback.get("seek_forward_blocked_count", 0)
        for name, val, min_v in (
            ("play_count", play_count, 1),
            ("ended_count", ended_count, 1),
            ("seek_forward_blocked_count", seek_blocked, 0),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val < min_v:
                return None, f"{name} must be an integer >= {min_v}"

        cov = playback.get("watched_coverage_ratio")
        if not isinstance(cov, (int, float)) or isinstance(cov, bool) or not (0.0 <= float(cov) <= 1.05):
            return None, "watched_coverage_ratio must be a float in [0, 1]"
        cov_f = min(1.0, float(cov))
        if cov_f < MIN_WATCHED_COVERAGE_THRESHOLD:
            return (
                None,
                f"watched_coverage_ratio={cov_f:.3f} is below playback coverage gate {MIN_WATCHED_COVERAGE_THRESHOLD:.2f}",
            )

        dur_ms = playback.get("video_duration_ms")
        total_elapsed_ms = playback.get("actual_play_elapsed_ms")
        single_pass_ms = playback.get("single_pass_elapsed_ms")
        for fname, fval in (
            ("video_duration_ms", dur_ms),
            ("actual_play_elapsed_ms", total_elapsed_ms),
            ("single_pass_elapsed_ms", single_pass_ms),
        ):
            if not isinstance(fval, (int, float)) or isinstance(fval, bool) or fval <= 0:
                return None, f"{fname} must be > 0"

        true_dur_ms = self.video_durations_ms[bid]
        dur_int = int(round(float(dur_ms)))
        total_elapsed_int = int(round(float(total_elapsed_ms)))
        single_pass_int = int(round(float(single_pass_ms)))

        # Verify reported duration matches server ground truth within tolerance
        low_dur = int(true_dur_ms * (1.0 - DURATION_TOLERANCE_RATIO))
        high_dur = int(true_dur_ms * (1.0 + DURATION_TOLERANCE_RATIO)) + 150
        if not (low_dur <= dur_int <= high_dur):
            return (
                None,
                f"reported video_duration_ms={dur_int} deviates from server duration={true_dur_ms}",
            )

        tol_ms = compute_timing_tolerance_ms(true_dur_ms)
        min_pass_ms = max(MIN_SINGLE_PASS_FLOOR_MS, true_dur_ms - tol_ms)
        if single_pass_int < min_pass_ms:
            return (
                None,
                (
                    f"single_pass_elapsed_ms={single_pass_int} is below required {min_pass_ms}ms "
                    f"(server_duration={true_dur_ms}ms, explicit_timing_tolerance={tol_ms}ms)"
                ),
            )
        if total_elapsed_int < single_pass_int:
            return None, "actual_play_elapsed_ms cannot be smaller than single_pass_elapsed_ms"

        return {
            "telemetry_source": "browser_reported_verified_against_server_duration",
            "single_continuous_pass_completed": True,
            "completed_full_play": True,
            "coverage_gate_met": True,
            "coverage_gate_threshold": MIN_WATCHED_COVERAGE_THRESHOLD,
            "timing_tolerance_ms": tol_ms,
            "play_count": play_count,
            "ended_count": ended_count,
            "watched_coverage_ratio": round(cov_f, 4),
            "video_duration_ms": dur_int,
            "server_ground_truth_duration_ms": true_dur_ms,
            "single_pass_elapsed_ms": single_pass_int,
            "actual_play_elapsed_ms": total_elapsed_int,
            "seek_forward_blocked_count": seek_blocked,
        }, None

    def submit_stage2(self, account: dict[str, Any], payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        clean, err = self._validate_common_fields(payload)
        if err or clean is None:
            return HTTPStatus.BAD_REQUEST, {"error": "VALIDATION_ERROR", "detail": err}

        rid = account["reviewer_id"]
        with self._get_lock(rid):
            sp = self._state_path(account)
            if not sp.exists():
                return HTTPStatus.BAD_REQUEST, {"error": "SESSION_NOT_INITIALIZED"}
            state = json.loads(sp.read_text(encoding="utf-8"))
            if not state["stage1_locked"]:
                return HTTPStatus.FORBIDDEN, {"error": "STAGE1_NOT_LOCKED", "detail": "Lock Stage 1 first"}
            if state["stage2_completed"]:
                return HTTPStatus.CONFLICT, {"error": "STAGE2_COMPLETED", "detail": "Review already finalized"}

            pos = clean["position"]
            bid = state["stage2_order"][pos - 1]
            existing = state["stage2_responses"].get(bid)

            if (
                existing is not None
                and clean["client_submission_id"] is not None
                and existing.get("last_client_submission_id") == clean["client_submission_id"]
            ):
                return HTTPStatus.OK, {
                    "ok": True,
                    "idempotent_replay": True,
                    "session": self.sanitize_session_for_client(state),
                }

            pb_clean, pb_err = self._validate_playback(bid, payload.get("playback"))
            if pb_err or pb_clean is None:
                return HTTPStatus.BAD_REQUEST, {"error": "PLAYBACK_INCOMPLETE", "detail": pb_err}

            now = utc_now_iso()
            rev_count = (int(existing.get("revision_count", 0)) + 1) if existing is not None else 0
            first_ts = existing["first_submitted_at_utc"] if existing is not None else now
            state["stage2_responses"][bid] = {
                "blind_id": bid,
                "presentation_order": pos,
                "emotion": clean["emotion"],
                "emotion_label_zh": clean["emotion_label_zh"],
                "confidence": clean["confidence"],
                "notes": clean["notes"],
                "response_time_ms": clean["response_time_ms"],
                "playback": pb_clean,
                "revision_count": rev_count,
                "first_submitted_at_utc": first_ts,
                "last_submitted_at_utc": now,
                "last_client_submission_id": clean["client_submission_id"],
            }
            atomic_write_json(sp, state)
            return HTTPStatus.OK, {
                "ok": True,
                "idempotent_replay": False,
                "session": self.sanitize_session_for_client(state),
            }

    def finalize_stage2(self, account: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        rid = account["reviewer_id"]
        with self._get_lock(rid):
            sp = self._state_path(account)
            if not sp.exists():
                return HTTPStatus.BAD_REQUEST, {"error": "SESSION_NOT_INITIALIZED"}
            state = json.loads(sp.read_text(encoding="utf-8"))
            if not state["stage1_locked"]:
                return HTTPStatus.FORBIDDEN, {"error": "STAGE1_NOT_LOCKED"}
            if state["stage2_completed"]:
                return HTTPStatus.OK, {
                    "ok": True,
                    "already_completed": True,
                    "session": self.sanitize_session_for_client(state),
                }

            missing = [
                pos
                for pos, bid in enumerate(state["stage2_order"], start=1)
                if bid not in state["stage2_responses"]
            ]
            if missing:
                return HTTPStatus.BAD_REQUEST, {
                    "error": "STAGE2_INCOMPLETE",
                    "missing_positions": missing,
                    "detail": f"Stage 2 requires all {TOTAL_ITEMS} items before finalizing",
                }

            state["stage2_completed"] = True
            state["completed_at_utc"] = utc_now_iso()

            rdir = self._reviewer_dir(account)
            csv_name = f"{rid}_blind_review_v2.csv"
            json_name = f"{rid}_blind_review_v2.json"
            self._write_versioned_exports(state, rdir / csv_name, rdir / json_name)

            state["exported_files"] = {"csv": csv_name, "json": json_name}
            atomic_write_json(sp, state)
            return HTTPStatus.OK, {
                "ok": True,
                "already_completed": False,
                "session": self.sanitize_session_for_client(state),
            }

    def _write_versioned_exports(self, state: dict[str, Any], csv_path: Path, json_path: Path) -> None:
        rid = state["reviewer_id"]
        pool = state["data_pool"]

        csv_headers = [
            "schema_version",
            "reviewer_id",
            "data_pool",
            "blind_id",
            "contact_sheet_file",
            "muted_video_file",
            "target_face_ok",
            "visual_quality_issue",
            "emotion_from_5frames",
            "confidence_5frames_1_to_5",
            "notes_5frames",
            "stage1_presentation_order",
            "stage1_response_time_ms",
            "stage1_revision_count",
            "stage1_submitted_at_utc",
            "emotion_from_muted_video",
            "confidence_muted_video_1_to_5",
            "notes_muted_video",
            "stage2_presentation_order",
            "stage2_response_time_ms",
            "stage2_revision_count",
            "stage2_video_duration_ms",
            "stage2_server_ground_truth_duration_ms",
            "stage2_play_count",
            "stage2_ended_count",
            "stage2_watched_coverage_ratio",
            "stage2_single_pass_elapsed_ms",
            "stage2_timing_tolerance_ms",
            "stage2_actual_play_elapsed_ms",
            "stage2_seek_forward_blocked_count",
            "stage2_single_continuous_pass_completed",
            "stage2_coverage_gate_met",
            "stage2_submitted_at_utc",
            "confidence_1_to_5",
            "notes",
        ]

        import io

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(csv_headers)

        items_json: list[dict[str, Any]] = []
        for bid in BLIND_IDS:
            s1 = state["stage1_responses"][bid]
            s2 = state["stage2_responses"][bid]
            pb = s2["playback"]

            writer.writerow(
                [
                    SCHEMA_VERSION,
                    rid,
                    pool,
                    bid,
                    f"contact_sheets_blind/{bid}.jpg",
                    f"muted_videos_blind/{bid}.mp4",
                    "",  # legacy compatibility column intentionally left empty
                    "",  # legacy compatibility column intentionally left empty
                    s1["emotion"],
                    s1["confidence"],
                    s1["notes"],
                    s1["presentation_order"],
                    s1["response_time_ms"],
                    s1["revision_count"],
                    s1["last_submitted_at_utc"],
                    s2["emotion"],
                    s2["confidence"],
                    s2["notes"],
                    s2["presentation_order"],
                    s2["response_time_ms"],
                    s2["revision_count"],
                    pb["video_duration_ms"],
                    pb["server_ground_truth_duration_ms"],
                    pb["play_count"],
                    pb["ended_count"],
                    pb["watched_coverage_ratio"],
                    pb["single_pass_elapsed_ms"],
                    pb["timing_tolerance_ms"],
                    pb["actual_play_elapsed_ms"],
                    pb["seek_forward_blocked_count"],
                    pb["single_continuous_pass_completed"],
                    pb["coverage_gate_met"],
                    s2["last_submitted_at_utc"],
                    "",  # legacy single-column compatibility intentionally left empty
                    "",  # legacy single-column compatibility intentionally left empty
                ]
            )

            items_json.append(
                {
                    "blind_id": bid,
                    "contact_sheet_file": f"contact_sheets_blind/{bid}.jpg",
                    "muted_video_file": f"muted_videos_blind/{bid}.mp4",
                    "stage1_5frames": {
                        "presentation_order": s1["presentation_order"],
                        "emotion": s1["emotion"],
                        "emotion_label_zh": s1["emotion_label_zh"],
                        "confidence_1_to_5": s1["confidence"],
                        "notes": s1["notes"],
                        "response_time_ms": s1["response_time_ms"],
                        "revision_count": s1["revision_count"],
                        "first_submitted_at_utc": s1["first_submitted_at_utc"],
                        "last_submitted_at_utc": s1["last_submitted_at_utc"],
                    },
                    "stage2_muted_video": {
                        "presentation_order": s2["presentation_order"],
                        "emotion": s2["emotion"],
                        "emotion_label_zh": s2["emotion_label_zh"],
                        "confidence_1_to_5": s2["confidence"],
                        "notes": s2["notes"],
                        "response_time_ms": s2["response_time_ms"],
                        "revision_count": s2["revision_count"],
                        "first_submitted_at_utc": s2["first_submitted_at_utc"],
                        "last_submitted_at_utc": s2["last_submitted_at_utc"],
                        "playback": pb,
                    },
                }
            )

        atomic_write_text(csv_path, buf.getvalue(), encoding="utf-8-sig")

        export_doc = {
            "schema_version": SCHEMA_VERSION,
            "app_version": state["app_version"],
            "git_commit_sha": state["git_commit_sha"],
            "session_id": state["session_id"],
            "reviewer_id": rid,
            "data_pool": pool,
            "total_items": TOTAL_ITEMS,
            "started_at_utc": state["started_at_utc"],
            "stage1_locked": state["stage1_locked"],
            "stage1_locked_at_utc": state["stage1_locked_at_utc"],
            "stage2_completed": state["stage2_completed"],
            "completed_at_utc": state["completed_at_utc"],
            "stage1_order": state["stage1_order"],
            "stage2_order": state["stage2_order"],
            "frame_alignment_note": state["frame_alignment_note"],
            "order_interpretation_boundary": state["order_interpretation_boundary"],
            "playback_verification_boundary": state["playback_verification_boundary"],
            "recomputation_scope_boundary": state.get("recomputation_scope_boundary"),
            "legacy_empty_csv_columns": [
                "target_face_ok",
                "visual_quality_issue",
                "confidence_1_to_5",
                "notes",
            ],
            "items": items_json,
        }
        atomic_write_json(json_path, export_doc)


def make_handler(store: BlindReviewStore) -> type[BaseHTTPRequestHandler]:
    class BlindReviewRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep server stdout concise and avoid printing access codes in query strings
            raw = format % args
            sanitized = re.sub(r"token=[^&\s\"]+", "token=REDACTED", raw)
            sys.stderr.write(f"[blind_review] {self.address_string()} - {sanitized}\n")

        def _send_common_security_headers(self) -> None:
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_common_security_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self._send_common_security_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None, "Invalid Content-Length"
            if length < 0 or length > 65536:
                return None, "Body size out of bounds"
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
            except Exception:
                return None, "Malformed JSON body"
            if not isinstance(obj, dict):
                return None, "JSON body must be an object"
            return obj, None

        def _extract_token(self, allow_query: bool = False) -> str | None:
            header_tok = self.headers.get("X-Review-Token")
            if header_tok:
                return header_tok.strip()
            if allow_query:
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                toks = qs.get("token")
                if toks:
                    return toks[0].strip()
            return None

        def _require_account(self, allow_query: bool = False) -> dict[str, Any] | None:
            tok = self._extract_token(allow_query=allow_query)
            if not tok:
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "AUTH_REQUIRED"})
                return None
            acct = store.authenticate(tok)
            if acct is None:
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "INVALID_ACCESS_CODE"})
                return None
            return acct

        @staticmethod
        def _has_suspicious_path(raw_path: str) -> bool:
            decoded_once = unquote(raw_path)
            decoded_twice = unquote(decoded_once)
            for candidate in (raw_path, decoded_once, decoded_twice):
                if ".." in candidate or "\\" in candidate or "\x00" in candidate:
                    return True
            return False

        def _serve_video_with_range(self, file_path: Path, head_only: bool = False) -> None:
            file_size = file_path.stat().st_size
            range_header = self.headers.get("Range")
            if range_header:
                m = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
                if not m:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self._send_common_security_headers()
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start_s, end_s = m.group(1), m.group(2)
                if start_s == "" and end_s == "":
                    start, end = 0, file_size - 1
                elif start_s == "":
                    suffix = int(end_s)
                    start = max(0, file_size - suffix)
                    end = file_size - 1
                else:
                    start = int(start_s)
                    end = int(end_s) if end_s else file_size - 1
                if start >= file_size or end < start:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self._send_common_security_headers()
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, file_size - 1)
                chunk_len = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self._send_common_security_headers()
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(chunk_len))
                self.end_headers()
                if head_only:
                    return
                with file_path.open("rb") as f:
                    f.seek(start)
                    remaining = chunk_len
                    while remaining > 0:
                        chunk = f.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                return

            self.send_response(HTTPStatus.OK)
            self._send_common_security_headers()
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(file_size))
            self.end_headers()
            if head_only:
                return
            with file_path.open("rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)

        def do_HEAD(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if self._has_suspicious_path(parsed.path):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "PATH_FORBIDDEN"})
                return
            m = re.fullmatch(r"/api/media/(stage1|stage2)/(\d{1,2})", parsed.path)
            if m:
                acct = self._require_account(allow_query=True)
                if acct is None:
                    return
                res = store.resolve_media(acct, m.group(1), int(m.group(2)))
                if isinstance(res[0], int):
                    self._send_json(res[0], {"error": res[1]})
                    return
                ctype, payload = res
                if ctype == "video/mp4":
                    self._serve_video_with_range(payload, head_only=True)
                    return
                self.send_response(HTTPStatus.OK)
                self._send_common_security_headers()
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND"})

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if self._has_suspicious_path(path):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "PATH_FORBIDDEN"})
                return

            # 1. Strictly whitelisted UI static files
            if path in STATIC_WHITELIST:
                fname, ctype = STATIC_WHITELIST[path]
                fpath = store.static_dir / fname
                if not fpath.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "STATIC_NOT_FOUND"})
                    return
                self._send_bytes(HTTPStatus.OK, ctype, fpath.read_bytes())
                return

            # 2. Health check (no sensitive data)
            if path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "schema_version": SCHEMA_VERSION,
                        "registered_media_count": len(store.images_jpeg_bytes) + len(store.video_paths),
                    },
                )
                return

            # 3. Current reviewer session state
            if path == "/api/session":
                acct = self._require_account(allow_query=False)
                if acct is None:
                    return
                state = store.load_or_create_session(acct)
                self._send_json(HTTPStatus.OK, {"ok": True, "session": store.sanitize_session_for_client(state)})
                return

            # 4. Pre-registered media endpoint ONLY via (stage, position 1..18)
            m = re.fullmatch(r"/api/media/(stage1|stage2)/(\d{1,2})", path)
            if m:
                acct = self._require_account(allow_query=True)
                if acct is None:
                    return
                stage, pos = m.group(1), int(m.group(2))
                res = store.resolve_media(acct, stage, pos)
                if isinstance(res[0], int):
                    self._send_json(res[0], {"error": res[1]})
                    return
                ctype, payload = res
                if ctype == "image/jpeg":
                    self._send_bytes(HTTPStatus.OK, ctype, payload)
                else:
                    self._serve_video_with_range(payload, head_only=False)
                return

            # Everything else explicitly rejected (no directory listing, no arbitrary file access)
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "ENDPOINT_OR_FILE_NOT_REGISTERED"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if self._has_suspicious_path(path):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "PATH_FORBIDDEN"})
                return

            if path == "/api/auth":
                body, err = self._read_json_body()
                if err or body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": err})
                    return
                acct = store.authenticate(body.get("access_code", ""))
                if acct is None:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "INVALID_ACCESS_CODE"})
                    return
                state = store.load_or_create_session(acct)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "session": store.sanitize_session_for_client(state),
                    },
                )
                return

            if path == "/api/stage1/submit":
                acct = self._require_account(allow_query=False)
                if acct is None:
                    return
                body, err = self._read_json_body()
                if err or body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": err})
                    return
                code, resp = store.submit_stage1(acct, body)
                self._send_json(code, resp)
                return

            if path == "/api/stage1/lock":
                acct = self._require_account(allow_query=False)
                if acct is None:
                    return
                _, err = self._read_json_body()
                if err:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": err})
                    return
                code, resp = store.lock_stage1(acct)
                self._send_json(code, resp)
                return

            if path == "/api/stage2/submit":
                acct = self._require_account(allow_query=False)
                if acct is None:
                    return
                body, err = self._read_json_body()
                if err or body is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": err})
                    return
                code, resp = store.submit_stage2(acct, body)
                self._send_json(code, resp)
                return

            if path == "/api/stage2/finalize":
                acct = self._require_account(allow_query=False)
                if acct is None:
                    return
                _, err = self._read_json_body()
                if err:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": err})
                    return
                code, resp = store.finalize_stage2(acct)
                self._send_json(code, resp)
                return

            self._send_json(HTTPStatus.FORBIDDEN, {"error": "ENDPOINT_NOT_REGISTERED"})

    return BlindReviewRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    store: BlindReviewStore | None = None,
) -> tuple[ThreadingHTTPServer, BlindReviewStore]:
    st = store or BlindReviewStore()
    server = ThreadingHTTPServer((host, port), make_handler(st))
    server.daemon_threads = True
    return server, st


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Task 4 local blind review server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default strictly 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
    parser.add_argument(
        "--reset-simulated",
        action="store_true",
        help="Clear ONLY results/simulated/ before starting (never touches results/real/)",
    )
    args = parser.parse_args()

    if args.reset_simulated:
        sim_dir = RESULTS_DIR / "simulated"
        if sim_dir.exists():
            shutil.rmtree(sim_dir)
        sim_dir.mkdir(parents=True, exist_ok=True)

    server, store = create_server(host=args.host, port=args.port)
    print(f"[blind_review] Serving on http://{args.host}:{args.port} (schema={SCHEMA_VERSION})")
    print(f"[blind_review] Registered media: {len(store.images_jpeg_bytes)} sheets + {len(store.video_paths)} muted videos")
    print(f"[blind_review] Access codes stored privately in: {store.tokens_dir / 'PRIVATE_REVIEWER_CODES.txt'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[blind_review] Shutting down cleanly.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
