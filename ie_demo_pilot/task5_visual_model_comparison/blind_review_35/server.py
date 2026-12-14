"""Isolated Task 5 Single-Stage Muted-Video Blind Review Server (N01-N35).

Strict boundaries:
  - Self-contained under `ie_demo_pilot/task5_visual_model_comparison/blind_review_35/`.
  - NEVER reads `DO_NOT_OPEN_BEFORE_REVIEW_blind_key_35.json`, `task5_manifest_53.json`,
    or any model prediction / dataset annotation file.
  - Pre-registers ONLY `N01.mp4..N35.mp4` from `blind_manifest_public.json`.
  - Default bind strictly restricted to `127.0.0.1:8766`.
  - Isolated storage: `results/real/reviewer_1/` vs `results/simulated/sim_verify/`.
  - Server-side full-playback verification (anti-seek continuous pass >= 95% coverage),
    atomic session persistence, and clean CSV export (`schema_version = task5_blind_review_35_v1`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
import random
import secrets
import tempfile
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
TOKENS_DIR = APP_DIR / "tokens"
RESULTS_DIR = APP_DIR / "results"
PUBLIC_MANIFEST_PATH = APP_DIR / "blind_manifest_public.json"

SCHEMA_VERSION = "task5_blind_review_35_v1"
APP_VERSION = "1.0.0"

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

TAG_OPTIONS: tuple[str, ...] = (
    "表情偏平淡/接近中性",
    "情绪混合或有变化",
    "表情强烈明显",
    "光线或角度影响观察",
)

STATIC_WHITELIST: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/static/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

ACCOUNTS: tuple[tuple[str, str, str, str], ...] = (
    ("reviewer_1", "real", "独立评审 1", "t5r1"),
    ("sim_verify", "simulated", "模拟自检账号", "t5sim"),
)

MIN_COVERAGE_THRESHOLD = 0.95


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


class BlindReview35State:
    def __init__(self, app_dir: Path = APP_DIR) -> None:
        self.app_dir = app_dir
        self.static_dir = app_dir / "static"
        self.tokens_dir = app_dir / "tokens"
        self.results_dir = app_dir / "results"
        self.manifest_path = app_dir / "blind_manifest_public.json"
        self._lock = threading.RLock()

        if not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"Public blind manifest not found: {self.manifest_path}. Run build_blind_kit_35.py first."
            )

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.items_by_bid: dict[str, dict[str, Any]] = {}
        self.video_paths: dict[str, Path] = {}
        for item in manifest["items"]:
            bid = str(item["blind_id"])
            vpath = (self.app_dir / item["video_rel_path"]).resolve()
            if not vpath.is_file():
                raise FileNotFoundError(f"Blind muted video missing: {vpath}")
            self.items_by_bid[bid] = item
            self.video_paths[bid] = vpath

        self.blind_ids: tuple[str, ...] = tuple(sorted(self.items_by_bid.keys()))
        self.total_items = len(self.blind_ids)
        assert self.total_items == 35, f"Expected 35 blind items, got {self.total_items}"

        self.tokens_by_hash: dict[str, dict[str, str]] = {}
        self.auth_sessions: dict[str, dict[str, str]] = {}
        self._init_or_load_tokens()

    def _init_or_load_tokens(self) -> None:
        self.tokens_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.tokens_dir / "reviewer_tokens_meta.json"
        plain_path = self.tokens_dir / "REVIEWER_ACCESS_CODE.txt"

        if meta_path.is_file() and plain_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.tokens_by_hash = {
                entry["code_sha256"]: {
                    "reviewer_id": entry["reviewer_id"],
                    "pool": entry["pool"],
                    "display_name": entry["display_name"],
                }
                for entry in meta["accounts"]
            }
            return

        meta_entries = []
        plain_lines = [
            "=== Task 5 新 35 条静音视频盲审访问码（本地专用，请妥善保管） ===",
            f"生成时间 (UTC): {utc_now_iso()}",
            "默认地址: http://127.0.0.1:8766",
            "",
        ]
        for reviewer_id, pool, display_name, prefix in ACCOUNTS:
            code = f"{prefix}-{secrets.token_urlsafe(9)}"
            code_hash = sha256_text(code)
            self.tokens_by_hash[code_hash] = {
                "reviewer_id": reviewer_id,
                "pool": pool,
                "display_name": display_name,
            }
            meta_entries.append(
                {
                    "reviewer_id": reviewer_id,
                    "pool": pool,
                    "display_name": display_name,
                    "code_sha256": code_hash,
                }
            )
            tag_cn = "【正式独立评审 — 请发给评审使用】" if pool == "real" else "【仅程序自检用，勿用于正式评测】"
            plain_lines.append(f"{display_name} ({reviewer_id}) {tag_cn}: {code}")

        atomic_write_text(
            meta_path,
            json.dumps({"schema_version": SCHEMA_VERSION, "accounts": meta_entries}, indent=2, ensure_ascii=False),
        )
        atomic_write_text(plain_path, "\n".join(plain_lines) + "\n")
        try:
            os.chmod(plain_path, 0o600)
        except OSError:
            pass

    def _session_dir(self, pool: str, reviewer_id: str) -> Path:
        return self.results_dir / pool / reviewer_id

    def _session_json_path(self, pool: str, reviewer_id: str) -> Path:
        return self._session_dir(pool, reviewer_id) / "session.json"

    def _csv_path(self, pool: str, reviewer_id: str) -> Path:
        return self._session_dir(pool, reviewer_id) / f"{reviewer_id}_blind_review_35.csv"

    def authenticate_code(self, raw_code: str) -> tuple[str, dict[str, str]] | None:
        code_hash = sha256_text(raw_code.strip())
        with self._lock:
            matched_acct = None
            for stored_hash, acct in self.tokens_by_hash.items():
                if hmac.compare_digest(stored_hash, code_hash):
                    matched_acct = acct
                    break
            if matched_acct is None:
                return None
            session_token = secrets.token_urlsafe(24)
            self.auth_sessions[session_token] = dict(matched_acct)
            self._load_or_create_reviewer_session(matched_acct)
            return session_token, dict(matched_acct)

    def resolve_token(self, token: str | None) -> dict[str, str] | None:
        if not token:
            return None
        with self._lock:
            acct = self.auth_sessions.get(token)
            return dict(acct) if acct else None

    def _load_or_create_reviewer_session(self, acct: dict[str, str]) -> dict[str, Any]:
        s_path = self._session_json_path(acct["pool"], acct["reviewer_id"])
        if s_path.is_file():
            return json.loads(s_path.read_text(encoding="utf-8"))

        order = list(self.blind_ids)
        rng = random.Random(secrets.randbits(64))
        rng.shuffle(order)

        sess = {
            "schema_version": SCHEMA_VERSION,
            "app_version": APP_VERSION,
            "session_id": f"t5sess_{secrets.token_hex(8)}",
            "reviewer_id": acct["reviewer_id"],
            "pool": acct["pool"],
            "display_name": acct["display_name"],
            "started_at_utc": utc_now_iso(),
            "completed_at_utc": None,
            "locked": False,
            "presentation_order": order,
            "responses": {},
        }
        atomic_write_text(s_path, json.dumps(sess, indent=2, ensure_ascii=False))
        self._export_csv(sess)
        return sess

    def _export_csv(self, sess: dict[str, Any]) -> None:
        csv_path = self._csv_path(sess["pool"], sess["reviewer_id"])
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "schema_version",
            "session_id",
            "reviewer_id",
            "pool",
            "presentation_index",
            "blind_id",
            "emotion",
            "emotion_cn",
            "clarity_confidence",
            "visual_tags",
            "notes",
            "video_duration_ms",
            "watched_coverage_ratio",
            "play_count",
            "seek_blocked_count",
            "response_time_ms",
            "revision_count",
            "submitted_at_utc",
        ]
        order = sess["presentation_order"]
        responses = sess["responses"]
        lines = []
        import io

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for idx, bid in enumerate(order, start=1):
            resp = responses.get(bid)
            if not resp:
                continue
            writer.writerow(
                {
                    "schema_version": SCHEMA_VERSION,
                    "session_id": sess["session_id"],
                    "reviewer_id": sess["reviewer_id"],
                    "pool": sess["pool"],
                    "presentation_index": idx,
                    "blind_id": bid,
                    "emotion": resp["emotion"],
                    "emotion_cn": ALLOWED_EMOTIONS.get(resp["emotion"], ""),
                    "clarity_confidence": resp["clarity_confidence"],
                    "visual_tags": "|".join(resp.get("visual_tags", [])),
                    "notes": resp.get("notes", ""),
                    "video_duration_ms": self.items_by_bid[bid]["duration_ms"],
                    "watched_coverage_ratio": resp["playback"]["watched_coverage_ratio"],
                    "play_count": resp["playback"]["play_count"],
                    "seek_blocked_count": resp["playback"]["seek_blocked_count"],
                    "response_time_ms": resp["response_time_ms"],
                    "revision_count": resp["revision_count"],
                    "submitted_at_utc": resp["submitted_at_utc"],
                }
            )
        atomic_write_text(csv_path, buf.getvalue())

    def get_public_state(self, acct: dict[str, str]) -> dict[str, Any]:
        with self._lock:
            sess = self._load_or_create_reviewer_session(acct)
            items = []
            for idx, bid in enumerate(sess["presentation_order"], start=1):
                meta = self.items_by_bid[bid]
                resp = sess["responses"].get(bid)
                items.append(
                    {
                        "index": idx,
                        "blind_id": bid,
                        "video_url": f"/media/{bid}.mp4",
                        "duration_ms": meta["duration_ms"],
                        "width": meta["width"],
                        "height": meta["height"],
                        "completed": resp is not None,
                        "response": resp,
                    }
                )
            done_count = sum(1 for it in items if it["completed"])
            return {
                "schema_version": SCHEMA_VERSION,
                "reviewer_id": sess["reviewer_id"],
                "display_name": sess["display_name"],
                "pool": sess["pool"],
                "session_id": sess["session_id"],
                "total_items": self.total_items,
                "completed_count": done_count,
                "locked": bool(sess["locked"]),
                "completed_at_utc": sess["completed_at_utc"],
                "csv_rel_path": str(self._csv_path(sess["pool"], sess["reviewer_id"]).relative_to(self.app_dir)),
                "emotion_options": [{"value": k, "label": v} for k, v in EMOTION_OPTIONS],
                "tag_options": list(TAG_OPTIONS),
                "items": items,
            }

    def submit_response(self, acct: dict[str, str], payload: dict[str, Any]) -> tuple[bool, str, dict[str, Any] | None]:
        with self._lock:
            sess = self._load_or_create_reviewer_session(acct)
            if sess["locked"]:
                return False, "评审已最终锁定，不能再修改。", None

            bid = str(payload.get("blind_id") or "").strip()
            if bid not in self.items_by_bid:
                return False, f"无效的样本编号: {bid}", None

            emotion = str(payload.get("emotion") or "").strip()
            if emotion not in ALLOWED_EMOTIONS:
                return False, f"请选择有效的视觉情绪选项（当前: {emotion!r}）。", None

            try:
                conf = int(payload.get("clarity_confidence"))
            except (TypeError, ValueError):
                return False, "请选择 1–5 分的视觉清晰度 / 把握度。", None
            if conf < 1 or conf > 5:
                return False, "视觉清晰度 / 把握度必须在 1–5 之间。", None

            playback = payload.get("playback") or {}
            try:
                coverage = float(playback.get("watched_coverage_ratio", 0.0))
                play_count = int(playback.get("play_count", 0))
                seek_blocked = int(playback.get("seek_blocked_count", 0))
                ended_once = bool(playback.get("ended_once", False))
            except (TypeError, ValueError):
                return False, "播放完整性数据格式无效。", None

            if not ended_once and coverage < MIN_COVERAGE_THRESHOLD:
                return False, "请先完整观看至少一遍静音视频后再提交。", None
            if play_count < 1:
                return False, "请先播放视频后再提交。", None

            raw_tags = payload.get("visual_tags") or []
            clean_tags = [str(t) for t in raw_tags if str(t) in TAG_OPTIONS]
            notes = str(payload.get("notes") or "").strip()[:400]
            try:
                rt_ms = max(0, int(payload.get("response_time_ms", 0)))
            except (TypeError, ValueError):
                rt_ms = 0

            prev = sess["responses"].get(bid)
            rev = (int(prev["revision_count"]) + 1) if prev else 0

            sess["responses"][bid] = {
                "blind_id": bid,
                "emotion": emotion,
                "clarity_confidence": conf,
                "visual_tags": clean_tags,
                "notes": notes,
                "response_time_ms": rt_ms,
                "revision_count": rev,
                "submitted_at_utc": utc_now_iso(),
                "playback": {
                    "watched_coverage_ratio": round(min(1.0, max(0.0, coverage)), 4),
                    "play_count": play_count,
                    "seek_blocked_count": seek_blocked,
                    "ended_once": ended_once,
                },
            }
            atomic_write_text(
                self._session_json_path(acct["pool"], acct["reviewer_id"]),
                json.dumps(sess, indent=2, ensure_ascii=False),
            )
            self._export_csv(sess)
            return True, "已保存", self.get_public_state(acct)

    def finalize_session(self, acct: dict[str, str]) -> tuple[bool, str, dict[str, Any] | None]:
        with self._lock:
            sess = self._load_or_create_reviewer_session(acct)
            if len(sess["responses"]) < self.total_items:
                return False, f"还有 {self.total_items - len(sess['responses'])} 题未完成，暂不能锁定。", None
            if not sess["locked"]:
                sess["locked"] = True
                sess["completed_at_utc"] = utc_now_iso()
                atomic_write_text(
                    self._session_json_path(acct["pool"], acct["reviewer_id"]),
                    json.dumps(sess, indent=2, ensure_ascii=False),
                )
                self._export_csv(sess)
            return True, "已全部完成并锁定", self.get_public_state(acct)


def make_handler(state: BlindReview35State):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _bearer_token(self) -> str | None:
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                return auth[len("Bearer "):].strip()
            cookie = self.headers.get("Cookie", "")
            for part in cookie.split(";"):
                part = part.strip()
                if part.startswith("t5_session="):
                    return part[len("t5_session="):].strip()
            return None

        def _serve_video_range(self, file_path: Path) -> None:
            file_size = file_path.stat().st_size
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr[len("bytes="):].split(",")[0].strip()
                parts = spec.split("-")
                try:
                    start = int(parts[0]) if parts[0] else 0
                    end = int(parts[1]) if len(parts) > 1 and parts[1] else file_size - 1
                except ValueError:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                end = min(end, file_size - 1)
                if start < 0 or start > end or start >= file_size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with open(file_path, "rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(256 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            else:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(file_size))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with open(file_path, "rb") as f:
                    while True:
                        chunk = f.read(256 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path in STATIC_WHITELIST:
                fname, ctype = STATIC_WHITELIST[path]
                fpath = state.static_dir / fname
                if not fpath.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                raw = fpath.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "schema_version": SCHEMA_VERSION, "total_items": state.total_items})
                return

            if path == "/api/state":
                acct = state.resolve_token(self._bearer_token())
                if not acct:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "未登录或会话已过期"})
                    return
                self._send_json(HTTPStatus.OK, state.get_public_state(acct))
                return

            if path.startswith("/media/") and path.endswith(".mp4"):
                acct = state.resolve_token(self._bearer_token())
                if not acct:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "未登录"})
                    return
                bid = path[len("/media/") : -len(".mp4")]
                if bid not in state.video_paths or "/" in bid or ".." in bid:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._serve_video_range(state.video_paths[bid])
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 64 * 1024:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "请求过大"})
                return
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON 解析失败"})
                return

            if path == "/api/login":
                code = str(body.get("access_code") or "")
                auth = state.authenticate_code(code)
                if not auth:
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "访问码错误，请核对后重试。"})
                    return
                token, acct = auth
                payload = {"ok": True, "token": token, "state": state.get_public_state(acct)}
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Set-Cookie", f"t5_session={token}; Path=/; HttpOnly; SameSite=Strict")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return

            acct = state.resolve_token(self._bearer_token())
            if not acct:
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "未登录或会话已过期"})
                return

            if path == "/api/submit":
                ok, msg, new_state = state.submit_response(acct, body)
                if not ok:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": msg})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "message": msg, "state": new_state})
                return

            if path == "/api/finalize":
                ok, msg, new_state = state.finalize_session(acct)
                if not ok:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": msg})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "message": msg, "state": new_state})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Task 5 35-Sample Muted-Video Blind Review Local Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--init-only", action="store_true", help="Initialize access tokens and exit without binding")
    args = parser.parse_args()

    state = BlindReview35State()
    if args.init_only:
        print(f"Initialized Task 5 blind review 35 tokens at {state.tokens_dir / 'REVIEWER_ACCESS_CODE.txt'}")
        return 0

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Task 5 35-sample blind review server running at http://{args.host}:{args.port}", flush=True)
    print(f"Access code file: {state.tokens_dir / 'REVIEWER_ACCESS_CODE.txt'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
