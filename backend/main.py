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
import parent_service as store
from powerup_router import router as powerup_router
import alish_tts
from urdu_vits_service import synthesize_urdu_vits_to_file
from video_engine import create_falah_video, create_story_video, create_task_video
from video_guard import run_with_guard

app = FastAPI(title="Sharp Junior AI Backend")

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if o.strip()
]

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


class BrainBoxEvalRequest(BaseModel):
    storyId: str = ""
    categoryId: str = ""
    topic: str
    nextTopic: str | None = None
    score: int
    total: int
    seconds: int = 0
    threshold: float = PASS_THRESHOLD


class StarsRequest(BaseModel):
    amount: int
    reason: str = ""


class ActivityRequest(BaseModel):
    module: str
    topicId: str
    topicTitle: str
    right: int
    total: int
    seconds: int = 0
    replay: bool = False


class OtpSendRequest(BaseModel):
    email: str


class OtpVerifyRequest(BaseModel):
    email: str
    code: str


class PinRequest(BaseModel):
    pin: str


class ApprovalSettingRequest(BaseModel):
    requireApproval: bool


class TaskSubmitRequest(BaseModel):
    taskId: str
    title: str
    reward: int
    seconds: int = 0


class TaskDecideRequest(BaseModel):
    id: str
    approve: bool


@app.get("/api/health")
def health():
    return {"status": "ok", "threshold": PASS_THRESHOLD}


@app.get("/voices")
async def list_voices():
    return await edge_tts.list_voices()


@app.get("/api/profile")
def profile():
    return store.get_profile()


@app.post("/api/stars")
def add_stars(req: StarsRequest):
    total = store.add_stars(req.amount)
    return {"stars": total}


@app.post("/api/activity")
def log_activity(req: ActivityRequest):
    return store.log_activity(req.model_dump())


@app.get("/api/activity")
def get_activity():
    return store.get_activity()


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
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/brainbox/evaluate")
def brainbox_evaluate(req: BrainBoxEvalRequest):
    total = max(req.total, 1)
    accuracy = req.score / total
    passed = accuracy >= req.threshold

    stars_earned = req.score * 5 if passed else req.score * 2
    total_stars = store.add_stars(stars_earned)

    unlocked_list = []
    if passed and req.categoryId and req.nextTopic:
        unlocked_list = store.unlock_topic(req.categoryId, req.nextTopic)

    store.log_activity({
        "module": "brainbox",
        "topicId": req.topic,
        "topicTitle": req.topic,
        "right": req.score,
        "total": total,
        "seconds": req.seconds,
        "replay": False,
    })

    return {
        "passed": passed,
        "accuracy": round(accuracy * 100, 1),
        "thresholdPercent": round(req.threshold * 100, 1),
        "starsEarned": stars_earned,
        "totalStars": total_stars,
        "unlockedNext": passed and bool(req.nextTopic),
        "nextTopic": req.nextTopic if passed else None,
        "unlockedTopics": unlocked_list,
    }


@app.post("/api/parent/send-otp")
def parent_send_otp(req: OtpSendRequest):
    try:
        return store.send_parent_otp(req.email)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/parent/verify-otp")
def parent_verify_otp(req: OtpVerifyRequest):
    ok = store.verify_parent_otp(req.email, req.code)
    return {"verified": ok, "settings": store.get_parent_settings()}


@app.get("/api/parent/settings")
def parent_settings():
    return store.get_parent_settings()


@app.post("/api/parent/pin")
def parent_set_pin(req: PinRequest):
    return {"ok": store.set_parent_pin(req.pin)}


@app.post("/api/parent/verify-pin")
def parent_verify_pin(req: PinRequest):
    return {"ok": store.verify_pin(req.pin) if hasattr(store, "verify_pin") else store.verify_parent_pin(req.pin)}


@app.post("/api/parent/approval-setting")
def parent_approval_setting(req: ApprovalSettingRequest):
    return store.set_require_approval(req.requireApproval)


@app.get("/api/tasks/submissions")
def task_submissions(status: str | None = None, day: str | None = None):
    return store.list_submissions(status_filter=status, day_filter=day)


@app.post("/api/tasks/submit")
def task_submit(req: TaskSubmitRequest):
    return store.submit_task(req.model_dump())


@app.post("/api/tasks/decide")
def task_decide(req: TaskDecideRequest):
    updated = store.decide_task(req.id, req.approve)
    if not updated:
        raise HTTPException(status_code=404, detail="Submission not found")
    return updated


if __name__ == "__main__":
    import uvicorn
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=(os.name == "nt"))