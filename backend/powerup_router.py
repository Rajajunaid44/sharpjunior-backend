from datetime import datetime, timezone
import asyncio
import importlib
import time
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from video_guard import video_is_alive

router = APIRouter(prefix="/api/powerup", tags=["powerup"])


def _build_levels() -> list[dict]:
    specs = [
        (1, "Level 1", "Ages 7-8", "Basics", 15, [
            ("jumping_jacks", "Jumping Jacks", "Sports", "Jump out wide and bring feet back smoothly.",
             "What do your feet do when arms go up?", ["Jump out wide", "Stay still", "Sit down"], 0,
             "How should you land after jumping?", ["Softly on toes", "Hard on heels", "On elbows"], 0),
            ("high_knees", "High Knees", "Football", "Lift knees steadily with swinging arms.",
             "Where do knees lift in high knees?", ["Toward waist", "Backward only", "Nowhere"], 0,
             "What helps keep balance?", ["Swinging arms", "Closing eyes", "Lying flat"], 0),
            ("frog_jumps", "Frog Jumps", "Athletics", "Bend knees low and hop forward.",
             "How do you start a frog jump?", ["Bend down low", "Jump into a wall", "Stand still"], 0,
             "Which part helps you hop?", ["Your legs", "Your ears", "Your wrists"], 0),
        ]),
        (2, "Level 2", "Ages 7-8", "Balance", 15, [
            ("side_shuffles", "Side Shuffles", "Court Sports", "Stay low and step side to side.",
             "How do you stand in side shuffles?", ["Low and steady", "Stiff and tall", "Lying down"], 0,
             "Which way do you move?", ["Side to side", "Straight up", "Backward only"], 0),
            ("plank_hold", "Plank Hold", "Core", "Keep body straight and breathe calmly.",
             "How should your body stay in a plank?", ["Straight and steady", "Curled up", "Twisted"], 0,
             "What should you do while holding?", ["Breathe calmly", "Hold breath", "Hop around"], 0),
            ("toe_taps", "Line Toe Taps", "Agility", "Tap toes lightly in front of a line.",
             "How should toe taps feel?", ["Light and quick", "Heavy and slow", "One foot only"], 0,
             "What do toe taps practice?", ["Quick footwork", "Sitting still", "Throwing far"], 0),
        ]),
        (3, "Level 3", "Ages 8-9", "Footwork", 20, [
            ("ladder_steps", "Quick Steps", "Football", "Take fast, light steps one by one.",
             "How should each step be?", ["Light and quick", "Big and heavy", "Skipping rope"], 0,
             "What helps speed up steps?", ["Light rhythm", "Heavy heels", "Looking down only"], 0),
            ("bear_crawl", "Bear Crawl", "Strength", "Move hands and feet smoothly on the floor.",
             "Which parts touch the ground?", ["Hands and feet", "Elbows and knees", "Back only"], 0,
             "How should movement stay?", ["Smooth and steady", "Rushed and crooked", "Standing tall"], 0),
            ("hop_scotch", "Single Hop", "Athletics", "Hop on one foot and land lightly.",
             "How do you hop in single hop?", ["On one foot", "Sitting down", "On both knees"], 0,
             "What matters most on landing?", ["Soft balance", "Loud stomp", "Falling back"], 0),
        ]),
        (4, "Level 4", "Ages 8-9", "Coordination", 20, [
            ("cross_touch", "Cross Touches", "Fitness", "Touch opposite hand to knee or foot.",
             "Which hand touches the knee?", ["Opposite hand", "Same side hand", "Both elbows"], 0,
             "What does this build?", ["Coordination", "Sleepiness", "Standing still"], 0),
            ("crab_walk", "Crab Walk", "Core & Arms", "Lift hips slightly and walk forward.",
             "How do you walk in crab walk?", ["Hands and feet up", "On your back", "Kneeling only"], 0,
             "What keeps you steady?", ["Even pace", "Dropping hips", "Twisting fast"], 0),
            ("skater_hops", "Side Hops", "Speed", "Leap lightly from left to right.",
             "How do you move in side hops?", ["Side to side", "Straight up", "In a circle"], 0,
             "How should each hop land?", ["Balanced and light", "Off balance", "Sitting"], 0),
        ]),
        (5, "Level 5", "Ages 9-10", "Rhythm", 25, [
            ("rhythm_jacks", "Rhythm Jacks", "Endurance", "Keep a steady beat with arms and feet.",
             "What sets the pace in rhythm jacks?", ["A steady beat", "Random stops", "Lying flat"], 0,
             "Why keep a steady beat?", ["Smooth stamina", "Getting dizzy", "Stopping early"], 0),
            ("squat_reach", "Squat and Reach", "Mobility", "Lower into a squat and reach up tall.",
             "What happens when you stand up?", ["Reach up tall", "Curl down", "Lie back"], 0,
             "How should the squat move?", ["Controlled and smooth", "Bouncing hard", "Twisting knees"], 0),
            ("pass_weave", "Ball Weave", "Basketball", "Move the ball cleanly around your waist.",
             "Where does the ball move?", ["Around the waist", "Behind the head", "Under the floor"], 0,
             "What helps control the ball?", ["Soft hands", "Throwing hard", "Closing eyes"], 0),
        ]),
        (6, "Level 6", "Ages 10-11", "Agility", 25, [
            ("shuttle_turn", "Quick Turn", "Field Sports", "Run a short distance, touch, and turn.",
             "What happens at the end of the run?", ["Touch and turn", "Lie down", "Walk off"], 0,
             "How do you turn fast?", ["Lower center and pivot", "Stiff legs", "Jump backward"], 0),
            ("mountain_step", "Mountain Steps", "Core", "Bring knees forward in a steady plank.",
             "Where do knees move?", ["Toward the chest", "Straight up", "Sideways out"], 0,
             "How should shoulders stay?", ["Over wrists", "Far back", "Shrugged to ears"], 0),
            ("dribble_weave", "Dribble Weave", "Basketball", "Control a bounce while moving in a zig-zag.",
             "How do you move while dribbling?", ["In a zig-zag", "Standing frozen", "Throwing high"], 0,
             "What keeps the bounce steady?", ["Fingertip control", "Slapping hard", "Looking away"], 0),
        ]),
        (7, "Level 7", "Ages 11-12", "Stamina", 30, [
            ("tempo_knees", "Tempo Knees", "Running", "Hold a strong knee drive for each set.",
             "What makes tempo knees distinct?", ["Steady set pace", "Slow walking", "Sitting rest"], 0,
             "How should breathing stay?", ["Even and calm", "Held tight", "Panting rushed"], 0),
            ("side_plank", "Side Hold", "Balance", "Hold a straight side line with control.",
             "How should the body align?", ["In a straight line", "Hips sagging", "Rolled forward"], 0,
             "What helps hold the position?", ["Core control", "Wiggling fast", "Looking up high"], 0),
            ("reaction_tap", "Quick Reaction", "Reflexes", "React fast to a clear signal.",
             "When should you move?", ["Right on the cue", "Before the cue", "Minutes later"], 0,
             "What does reaction work train?", ["Quick response", "Slow walking", "Sitting"], 0),
        ]),
        (8, "Level 8", "Ages 12-13", "Control", 30, [
            ("low_shuffle", "Low Shuffle", "Defense", "Stay low through a longer side shuffle.",
             "Why stay low during shuffles?", ["Better balance", "Higher jump", "Slower turn"], 0,
             "Should feet cross over?", ["Keep feet apart", "Cross and trip", "Hop on one"], 0),
            ("reverse_lunge", "Step Back Lunge", "Legs", "Step one foot back with steady balance.",
             "Which way does the foot step?", ["Straight back", "Sideways high", "In a loop"], 0,
             "How should the front knee track?", ["Aligned forward", "Caving inward", "Locked rigid"], 0),
            ("combo_footwork", "Footwork Combo", "Sports", "Link two clean foot moves together.",
             "What makes a combo smooth?", ["Clean link between moves", "Rushing sloppy steps", "Stopping in between"], 0,
             "Why practice combinations?", ["Game readiness", "Guessing", "Sitting"], 0),
        ]),
        (9, "Level 9", "Ages 13-14", "Endurance", 35, [
            ("endurance_jacks", "Endurance Jacks", "Fitness", "Maintain clean form through a longer round.",
             "What matters most in longer rounds?", ["Clean form and pace", "Sloppy rushing", "Holding breath"], 0,
             "How should arms finish each rep?", ["Full smooth reach", "Halfway jerky", "Dropping down"], 0),
            ("plank_reach", "Plank Tap", "Stability", "Tap forward with one hand without swaying.",
             "What should hips do during the tap?", ["Stay steady and level", "Swing side to side", "Drop to floor"], 0,
             "What is tested in plank tap?", ["Core stability", "Running speed", "Jumping height"], 0),
            ("agility_circuit", "Agility Circuit", "Athletics", "Switch smoothly between three quick drills.",
             "How do you move between drills?", ["Smoothly with focus", "Randomly skipping", "Lying down"], 0,
             "What keeps performance steady?", ["Controlled breathing", "Rushing wildly", "Giving up"], 0),
        ]),
        (10, "Level 10", "Ages 13-14", "Mastery", 40, [
            ("master_sprint", "Controlled Sprint", "Track", "Build speed smoothly and slow down safely.",
             "How should a controlled sprint finish?", ["Slow down safely", "Stop on a dime", "Fall forward"], 0,
             "How do you build speed?", ["Smooth stride drive", "Tight shoulders", "Tiny shuffles"], 0),
            ("core_combo", "Core Sequence", "Conditioning", "Link two core moves with steady control.",
             "What keeps a sequence clean?", ["Steady control", "Rushed guessing", "Skipping steps"], 0,
             "What helps finish strong?", ["Calm breathing", "Holding breath", "Slouching"], 0),
            ("all_round_test", "Full Routine", "All Sports", "Combine footwork, balance, and focus cleanly.",
             "What makes a full routine strong?", ["Balance and focus", "Rushing careless moves", "Skipping questions"], 0,
             "Why review each step?", ["Clear understanding", "Guessing fast", "Ignoring form"], 0),
        ]),
    ]

    levels = []
    for lvl_num, name, age_band, focus, base_stars, items in specs:
        activities = []
        for idx, (aid, title, sport, tip, q1, opts1, ans1, q2, opts2, ans2) in enumerate(items, start=1):
            activities.append({
                "id": aid,
                "title": title,
                "sport": sport,
                "code": f"L{lvl_num}-{idx}",
                "ageBand": age_band,
                "focus": focus,
                "pumpTitle": title,
                "pumpTip": tip,
                "videoUrl": "",
                "pumpSeconds": 6,
                "activitySeconds": 10 + lvl_num * 2,
                "rewardStars": base_stars + (idx - 1) * 5,
                "questions": [
                    {"q": q1, "options": opts1, "correctIndex": ans1},
                    {"q": q2, "options": opts2, "correctIndex": ans2},
                ],
            })
        levels.append({
            "level": lvl_num,
            "name": f"{name} ({age_band})",
            "ageBand": age_band,
            "focus": focus,
            "activities": activities,
        })
    return levels


POWERUP_LEVELS = _build_levels()

_ACTIVITY_INDEX: dict[str, tuple[int, dict]] = {}
for lvl in POWERUP_LEVELS:
    for act in lvl["activities"]:
        _ACTIVITY_INDEX[act["id"]] = (lvl["level"], act)

_SESSIONS: dict[str, dict] = {}
_COMPLETED_IDS: set[str] = set()
_UNLOCKED_LEVEL = 1


def _load_video_engine_module():
    candidates = [
        "video_engine",
        "services.video_engine",
        "gemini",
        "services.gemini",
    ]
    for mod_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "create_task_video"):
                return mod
        except Exception:
            continue
    return None


async def _run_attached_video_engine(
    topic: str,
    task_title: str,
    language: str,
    gender: str,
    regenerate: bool,
) -> dict:
    mod = _load_video_engine_module()
    if mod is None:
        raise RuntimeError("Attached video engine module not found")

    fn = getattr(mod, "create_task_video")
    if asyncio.iscoroutinefunction(fn):
        res = await fn(
            topic=topic,
            task_title=task_title,
            language=language,
            gender=gender,
            regenerate=regenerate,
        )
    else:
        res = await asyncio.to_thread(
            fn,
            topic=topic,
            task_title=task_title,
            language=language,
            gender=gender,
            regenerate=regenerate,
        )

    if not isinstance(res, dict):
        raise RuntimeError("Video engine returned invalid payload")

    # cache se purana URL aaya magar .mp4 disk par nahi -> ek baar regenerate
    if not regenerate and not video_is_alive(res.get("videoUrl") or res.get("video_url")):
        print("[POWERUP] cached video file missing -> regenerating once")
        return await _run_attached_video_engine(topic, task_title, language, gender, True)
    return res


class StartSessionRequest(BaseModel):
    activityId: str = Field(..., min_length=1)


class CompleteActivityRequest(BaseModel):
    sessionId: str = Field(..., min_length=1)
    activityId: str = Field(..., min_length=1)
    answers: list[int] = Field(default_factory=list)


class GeneratePowerupVideoRequest(BaseModel):
    activityId: str = Field(..., min_length=1)
    language: str = Field(default="en")
    gender: str = Field(default="female")
    forceNew: bool = Field(default=False)
    regenerate: bool = Field(default=False)


def _compute_unlocked_level() -> int:
    highest = 1
    for lvl in POWERUP_LEVELS:
        if all(a["id"] in _COMPLETED_IDS for a in lvl["activities"]):
            highest = max(highest, min(len(POWERUP_LEVELS), lvl["level"] + 1))
    return highest


@router.get("/catalog")
def get_catalog():
    return {
        "levels": POWERUP_LEVELS,
        "unlockedLevel": max(_UNLOCKED_LEVEL, _compute_unlocked_level()),
        "completedIds": sorted(_COMPLETED_IDS),
    }


@router.post("/video")
async def generate_powerup_video(req: GeneratePowerupVideoRequest):
    found = _ACTIVITY_INDEX.get(req.activityId)
    if not found:
        raise HTTPException(status_code=404, detail="Activity not found")

    lvl_num, act = found
    lang_key = "ur" if req.language == "ur" else "en"
    gender_key = req.gender.lower() if req.gender.lower() in ("male", "female") else "female"
    should_regen = bool(req.forceNew or req.regenerate)
    topic_prompt = (
        f"Level {lvl_num} ({act['ageBand']}, {act['focus']}) - {act['title']}: {act['pumpTip']}"
    )

    try:
        engine_res = await _run_attached_video_engine(
            topic=topic_prompt,
            task_title=act["title"],
            language=lang_key,
            gender=gender_key,
            regenerate=should_regen,
        )
        url = engine_res.get("videoUrl") or engine_res.get("video_url") or ""
        return {
            "videoUrl": url,
            "title": engine_res.get("title") or act["title"],
            "transcript": engine_res.get("transcript") or "",
            "quiz": engine_res.get("quiz") or [],
            "cached": bool(engine_res.get("cached", False)),
            "source": "attached_video_engine",
        }
    except Exception as exc:
        print(f"[POWERUP VIDEO ENGINE ERROR] {exc}")
        return {
            "videoUrl": act.get("videoUrl") or "",
            "title": act["title"],
            "error": str(exc)[:180],
            "source": "fallback",
        }


@router.post("/start")
def start_activity(req: StartSessionRequest):
    found = _ACTIVITY_INDEX.get(req.activityId)
    if not found:
        raise HTTPException(status_code=404, detail="Activity not found")

    lvl_num, act = found
    current_unlocked = max(_UNLOCKED_LEVEL, _compute_unlocked_level())
    if lvl_num > current_unlocked:
        raise HTTPException(status_code=403, detail="Level is locked")

    now_ts = time.monotonic()
    session_id = f"pu_{int(now_ts * 1000)}_{req.activityId}"
    min_total_sec = act["pumpSeconds"]

    _SESSIONS[session_id] = {
        "activityId": req.activityId,
        "startedAt": now_ts,
        "minTotalSec": min_total_sec,
        "completed": False,
    }

    return {
        "sessionId": session_id,
        "activityId": req.activityId,
        "pumpSeconds": act["pumpSeconds"],
        "minTotalSec": min_total_sec,
        "startedAtIso": datetime.now(timezone.utc).isoformat(),
    }


@router.post("/complete")
def complete_activity(req: CompleteActivityRequest):
    session = _SESSIONS.get(req.sessionId)
    if not session or session["activityId"] != req.activityId:
        raise HTTPException(status_code=400, detail="Invalid or expired session")

    if session["completed"]:
        raise HTTPException(status_code=400, detail="Session already claimed")

    found = _ACTIVITY_INDEX.get(req.activityId)
    if not found:
        raise HTTPException(status_code=404, detail="Activity not found")

    _, act = found
    questions = act["questions"]
    if len(req.answers) != len(questions):
        raise HTTPException(status_code=400, detail="Answer all questions")

    for idx, q in enumerate(questions):
        if int(req.answers[idx]) != int(q["correctIndex"]):
            raise HTTPException(status_code=400, detail="One or more answers are incorrect")

    session["completed"] = True
    _COMPLETED_IDS.add(req.activityId)
    global _UNLOCKED_LEVEL
    _UNLOCKED_LEVEL = max(_UNLOCKED_LEVEL, _compute_unlocked_level())

    return {
        "ok": True,
        "activityId": req.activityId,
        "starsEarned": act["rewardStars"],
        "unlockedLevel": _UNLOCKED_LEVEL,
        "completedIds": sorted(_COMPLETED_IDS),
    }