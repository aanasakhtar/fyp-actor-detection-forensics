"""
Optional password login for the prototype server.

Set FYP_ACCESS_PASSWORD (at least 12 characters) before starting the server and every
/api/... route, every /media/... file (reference photos, evidence frames) and the
FastAPI docs then need a signed session token. The page files themselves (index.html,
app.js, styles.css) stay public: they hold no data.

Why a token and not a cookie: the GitHub Pages copy of the front end runs on another
site, where browsers increasingly block third-party cookies. The front end keeps the
token in sessionStorage (this tab only) and sends it as `Authorization: Bearer ...`.
<img> and <video> elements cannot send headers, so for GET requests to media paths the
same token is also accepted as an `access` query parameter.

Tokens are stateless: an HMAC over an expiry time, keyed from the password and a random
secret kept in FYP_DATA_DIR. Changing the password, or deleting that secret file, signs
everyone out. Nothing about the password is stored on disk.

With FYP_ACCESS_PASSWORD unset the server behaves as before (no login), which is fine on
127.0.0.1 but not behind a public tunnel such as Tailscale Funnel.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from collections import deque
from typing import Optional

from . import settings

MIN_PASSWORD_LENGTH = 12
SESSION_HOURS = float(os.environ.get("FYP_SESSION_HOURS", "12"))
# Failed sign-ins are limited for the whole server, because behind a tunnel every
# visitor reaches uvicorn from 127.0.0.1 and per-address limits would mean nothing.
MAX_FAILURES = 10
FAILURE_WINDOW_SEC = 300

_PASSWORD = os.environ.get("FYP_ACCESS_PASSWORD", "")
ENABLED = bool(_PASSWORD)

if ENABLED and len(_PASSWORD) < MIN_PASSWORD_LENGTH:
    raise RuntimeError(f"FYP_ACCESS_PASSWORD must be at least {MIN_PASSWORD_LENGTH} characters long.")

_MEDIA_GET = re.compile(r"^/(media/.+|api/videos/\d+/media)$")
_failures: deque = deque()
_lock = threading.Lock()
_key: Optional[bytes] = None


def _signing_key() -> bytes:
    global _key
    if _key is None:
        path = settings.DATA_DIR / ".session_secret"
        settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(secrets.token_bytes(32))
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        _key = hmac.new(path.read_bytes(), _PASSWORD.encode("utf-8"), hashlib.sha256).digest()
    return _key


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")


def issue_token(now: Optional[float] = None) -> dict:
    exp = int((now or time.time()) + SESSION_HOURS * 3600)
    body = f"v1.{exp}"
    sig = _b64(hmac.new(_signing_key(), body.encode("ascii"), hashlib.sha256).digest())
    return {"token": f"{body}.{sig}", "expires_at": exp}


def token_valid(token: Optional[str], now: Optional[float] = None) -> bool:
    if not token:
        return False
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != "v1" or not parts[1].isdigit():
        return False
    body = f"{parts[0]}.{parts[1]}"
    expected = _b64(hmac.new(_signing_key(), body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(expected, parts[2]):
        return False
    return int(parts[1]) > (now or time.time())


class TooManyAttempts(Exception):
    pass


def check_password(candidate: str) -> bool:
    """Constant-time comparison with a server-wide limit on failed attempts."""
    with _lock:
        cutoff = time.time() - FAILURE_WINDOW_SEC
        while _failures and _failures[0] < cutoff:
            _failures.popleft()
        if len(_failures) >= MAX_FAILURES:
            raise TooManyAttempts()
    ok = hmac.compare_digest(hashlib.sha256(candidate.encode("utf-8")).digest(),
                             hashlib.sha256(_PASSWORD.encode("utf-8")).digest())
    if not ok:
        with _lock:
            _failures.append(time.time())
        time.sleep(0.5)  # slows guessing a little more
    return ok


def is_protected(path: str) -> bool:
    if path.startswith("/api/auth/") or path.startswith("/api/worker/"):
        return False  # /api/worker/ checks its own worker token (remote_worker.py)
    return path.startswith("/api/") or path.startswith("/media/") or path in ("/docs", "/redoc", "/openapi.json") \
        or path.startswith("/docs/")


def request_token(method: str, path: str, headers, query) -> Optional[str]:
    h = headers.get("authorization", "")
    if h.lower().startswith("bearer "):
        return h[7:].strip()
    # Query tokens only for files the browser loads through <img>/<video>, never for API calls.
    if method in ("GET", "HEAD") and _MEDIA_GET.match(path):
        return query.get("access")
    return None
