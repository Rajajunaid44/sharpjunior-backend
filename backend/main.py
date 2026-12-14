import asyncio
import mimetypes
import os
import traceback
import uuid
from pathlib import Path
import edge_tts
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from config import STATIC_DIR, VIDEO_DIR, PASS_THRESHOLD
from powerup_router import router as powerup_router
import alish_tts
from urdu_vits_service import synthesize_urdu_vits_to_file
from video_engine import create_falah_video, create_story_video, create_task_video
from video_guard import run_with_guard
from security import guard

app = FastAPI(title="Sharp Junior AI Backend", docs_url=None, redoc_url=None, openapi_url=None)

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if o.strip()
]

app.middleware("http")(guard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static/videos", StaticFiles(directory=str(VIDEO_DIR)), name="static-videos")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(powerup_router)
app.include_router(alish_tts.router)


class StoryRequest(BaseModel):
    topic: str
    language: str = "ur"
    gender: str = "female"
    regenerate: bool = False
    force_new: bool = False


class FalahVideoRequest(BaseModel):
    topic: str
    category: str = "worship"
    language: str = "en"
    gender: str = "male"
    regenerate: bool = False
    force_new: bool = False


class TaskVideoRequest(BaseModel):
    topic: str = ""
    title: str = ""
    taskTitle: str = ""
    description: str = ""
    language: str = "en"
    gender: str = "female"
    regenerate: bool = False
    force_new: bool = False


class TtsSpeakRequest(BaseModel):
    text: str
    language: str = "en"
    gender: str = "female"


class NarratorGenerateRequest(BaseModel):
    text: str
    engine: str = "custom"
    voice: str = ""
    noise_scale: float = 0.12
    noise_scale_w: float = 0.5
    length_scale: float = 1.0
    denoise: bool = True


@app.get("/api/health")
def health():
    return {"status": "ok", "threshold": PASS_THRESHOLD}


@app.get("/voices")
async def list_voices():
    return await edge_tts.list_voices()


async def _speak_urdu(text: str, gender: str):
    if gender == "male":
        try:
            name = await run_in_threadpool(alish_tts.synthesize, text, 0.12, 0.5, 1.0, True)
            return FileResponse(
                path=str(Path(alish_tts.OUT_DIR) / name),
                media_type="audio/wav",
                filename="speech.wav",
            )
        except Exception:
            traceback.print_exc()
    try:
        filename, _ = await run_in_threadpool(
            synthesize_urdu_vits_to_file,
            text=text,
            noise_scale=0.12,
            noise_scale_w=0.5,
            length_scale=1.0,
            denoise=True,
        )
        path = Path(VIDEO_DIR) / filename
        return FileResponse(
            path=str(path),
            media_type=mimetypes.guess_type(str(path))[0] or "audio/wav",
            filename=filename,
        )
    except Exception:
        traceback.print_exc()
    return None


@app.post("/api/tts/speak")
async def tts_speak(req: TtsSpeakRequest):
    try:
        clean_text = str(req.text or "").strip()
        if not clean_text:
            raise HTTPException(status_code=400, detail="text is required")
        lang_key = "ur" if req.language == "ur" else "en"
        gender_key = "male" if str(req.gender or "").lower() == "male" else "female"
        if lang_key == "ur":
            urdu_response = await _speak_urdu(clean_text, gender_key)
            if urdu_response is not None:
                return urdu_response
        voice = {
            "ur": {"male": "ur-PK-AsadNeural", "female": "ur-PK-UzmaNeural"},
            "en": {"male": "en-US-GuyNeural", "female": "en-US-AriaNeural"},
        }[lang_key][gender_key]

        out_path = VIDEO_DIR / f"card_tts_{uuid.uuid4().hex[:10]}.mp3"
        communicate = edge_tts.Communicate(text=clean_text, voice=voice, rate="-2%")
        await communicate.save(str(out_path))
        return FileResponse(path=str(out_path), media_type="audio/mpeg", filename="speech.mp3")
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/narrator/generate")
async def narrator_generate(req: NarratorGenerateRequest):
    try:
        clean_text = str(req.text or "").strip()
        if not clean_text:
            raise HTTPException(status_code=400, detail="text is required")

        if req.engine == "custom":
            filename, ipa = await run_in_threadpool(
                synthesize_urdu_vits_to_file,
                text=clean_text,
                noise_scale=req.noise_scale,
                noise_scale_w=req.noise_scale_w,
                length_scale=req.length_scale,
                denoise=req.denoise,
            )
            return {
                "ok": True,
                "url": f"/static/videos/{filename}",
                "ipa": ipa,
            }

        voice = req.voice or "en-US-AriaNeural"
        out_name = f"narrator_edge_{uuid.uuid4().hex[:10]}.mp3"
        out_path = VIDEO_DIR / out_name
        communicate = edge_tts.Communicate(text=clean_text, voice=voice)
        await communicate.save(str(out_path))
        return {
            "ok": True,
            "url": f"/static/videos/{out_name}",
        }
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/brainbox/generate")
async def brainbox_generate(req: StoryRequest):
    try:
        return await run_with_guard(
            create_story_video,
            topic=req.topic,
            language=req.language,
            gender=req.gender,
            regenerate=bool(req.regenerate or req.force_new),
        )
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/falah/generate")
async def falah_generate(req: FalahVideoRequest):
    try:
        return await run_with_guard(
            create_falah_video,
            topic=req.topic,
            category=req.category,
            language=req.language,
            gender=req.gender,
            regenerate=bool(req.regenerate or req.force_new),
        )
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/tasktown/video")
@app.post("/api/tasks/video")
async def tasktown_video(req: TaskVideoRequest):
    try:
        resolved_topic = (req.topic or req.description or req.title or req.taskTitle or "Daily Task").strip()
        resolved_title = (req.title or req.taskTitle or "").strip()
        return await run_with_guard(
            create_task_video,
            topic=resolved_topic,
            task_title=resolved_title,
            language=req.language,
            gender=req.gender,
            regenerate=bool(req.regenerate or req.force_new),
        )
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=(os.name == "nt"))