"""Video queue: ek waqt mein chand videos, baqi line mein, aur same video do dafa nahi banti."""
import asyncio
import json
import os

from fastapi import HTTPException

VIDEO_CONCURRENCY = int(os.getenv("VIDEO_CONCURRENCY", "2"))
MAX_VIDEO_QUEUE = int(os.getenv("MAX_VIDEO_QUEUE", "20"))

_slots = asyncio.Semaphore(VIDEO_CONCURRENCY)
_running: dict[str, asyncio.Task] = {}


async def run_job(fn, **kwargs) -> dict:
    key = f"{fn.__name__}:{json.dumps(kwargs, sort_keys=True, default=str)}"
    task = _running.get(key)
    if task is None:
        if len(_running) >= MAX_VIDEO_QUEUE:
            raise HTTPException(status_code=429, detail="Server is busy. Please try again in a few minutes.")

        async def work():
            async with _slots:
                # Alag thread aur event loop: video banate waqt baqi users ki requests nahi rukti
                return await asyncio.to_thread(lambda: asyncio.run(fn(**kwargs)))

        task = asyncio.create_task(work())
        _running[key] = task
        task.add_done_callback(lambda _t: _running.pop(key, None))
    # User page band kare to bhi video ban kar cache ho jaye
    return await asyncio.shield(task)
