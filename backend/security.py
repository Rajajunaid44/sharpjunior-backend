"""Login check + daily limits for the endpoints that cost money or CPU.

Counters are in memory: one worker, reset on restart.
"""
import os
import time

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse

SUPABASE_URL = (os.getenv("SUPABASE_URL") or "https://odlccjunyyrwjlsxdwwu.supabase.co").strip().rstrip("/")
# Publishable key public hoti hai (frontend mein bhi yehi hai)
SUPABASE_PUBLIC_KEY = os.getenv("SUPABASE_PUBLISHABLE_KEY") or "sb_publishable_bEu26VGjxGqMoTKiSLdbPg_gUvakx3w"

VIDEO_PATHS = {"/api/brainbox/generate", "/api/falah/generate", "/api/tasktown/video",
               "/api/tasks/video", "/api/powerup/video"}
VOICE_PATHS = {"/api/tts/speak", "/api/narrator/generate", "/api/narrator/alish"}


def _limit(name, default):
    return int(os.getenv(name, str(default)))


LIMITS = {
    ("video", "user"): _limit("DAILY_VIDEO_LIMIT", 20),
    ("video", "guest"): _limit("GUEST_VIDEO_LIMIT", 2),
    ("voice", "user"): _limit("DAILY_VOICE_LIMIT", 300),
    ("voice", "guest"): _limit("GUEST_VOICE_LIMIT", 30),
}
GUEST_TOTAL_VIDEOS = _limit("GUEST_TOTAL_VIDEOS", 20)  # saare guests mila kar, rozana

_tokens: dict[str, tuple[str, float]] = {}
_used: dict[tuple, int] = {}
_day = ""


async def _user_id(token: str) -> str | None:
    hit = _tokens.get(token)
    if hit and hit[1] > time.time():
        return hit[0]
    async with httpx.AsyncClient(timeout=10) as client:
        res = await client.get(f"{SUPABASE_URL}/auth/v1/user",
                               headers={"apikey": SUPABASE_PUBLIC_KEY, "Authorization": f"Bearer {token}"})
    if res.status_code != 200:
        if res.status_code >= 500:
            raise RuntimeError("auth server error")
        return None
    uid = res.json().get("id")
    if uid:
        if len(_tokens) > 5000:
            _tokens.clear()
        _tokens[token] = (uid, time.time() + 300)
    return uid


def _take(kind: str, role: str, who: str) -> bool:
    global _day
    today = time.strftime("%Y-%m-%d", time.gmtime(time.time() + 5 * 3600))  # Pakistan din
    if today != _day:
        _day = today
        _used.clear()
    key = (kind, role, who)
    if _used.get(key, 0) >= LIMITS[(kind, role)]:
        return False
    if kind == "video" and role == "guest":
        if _used.get("guest_videos", 0) >= GUEST_TOTAL_VIDEOS:
            return False
        _used["guest_videos"] = _used.get("guest_videos", 0) + 1
    _used[key] = _used.get(key, 0) + 1
    return True


def _deny(status: int, message: str):
    return JSONResponse({"detail": message}, status_code=status)


async def guard(request: Request, call_next):
    path = request.url.path.rstrip("/")
    kind = "video" if path in VIDEO_PATHS else "voice" if path in VOICE_PATHS else None
    if request.method != "POST" or kind is None:
        return await call_next(request)

    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        try:
            who = await _user_id(auth[7:].strip())
        except Exception:
            return _deny(503, "Could not check your login. Try again.")
        if not who:
            return _deny(401, "Please log in again.")
        role = "user"
    else:
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        who = request.headers.get("cf-connecting-ip") or forwarded or (request.client.host if request.client else "?")
        role = "guest"

    if not _take(kind, role, who):
        return _deny(429, "Daily limit reached. Please try again tomorrow." if role == "user"
                     else "Guest limit reached. Please sign up to continue.")
    return await call_next(request)
