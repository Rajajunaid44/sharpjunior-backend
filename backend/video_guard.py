from pathlib import Path
from typing import Any, Awaitable, Callable

from config import VIDEO_DIR


def video_is_alive(url: Any) -> bool:
    u = str(url or "").strip()
    if not u:
        return False
    if u.startswith(("http://", "https://")):
        return True  # cloud URL: browser side check hota hai
    name = Path(u.split("?")[0]).name
    if not name:
        return False
    f = Path(VIDEO_DIR) / name
    return f.is_file() and f.stat().st_size > 1024


async def run_with_guard(fn: Callable[..., Awaitable[dict]], **kwargs: Any) -> dict:
    res = await fn(**kwargs)
    if isinstance(res, dict) and not kwargs.get("regenerate"):
        url = res.get("videoUrl") or res.get("video_url")
        if not video_is_alive(url):
            print(f"[VIDEO GUARD] cached file missing ({url}) -> regenerating once")
            res = await fn(**{**kwargs, "regenerate": True})
    return res