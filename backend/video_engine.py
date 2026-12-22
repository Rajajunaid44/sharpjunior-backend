import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import uuid
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from pydantic import BaseModel
from google import genai
from google.genai import types
import edge_tts
import httpx
import imageio_ffmpeg


TOGETHER_API_KEY = ""
TOGETHER_IMAGE_MODELS = [
    "black-forest-labs/FLUX.2-pro",
    "black-forest-labs/FLUX.2-dev",
    "stabilityai/stable-diffusion-xl-base-1.0",
    "ByteDance/Seedream-5.0-lite",
]
TOGETHER_IMAGE_MODEL = TOGETHER_IMAGE_MODELS[0]
TOGETHER_IMAGE_SIZES = [
    (1024, 1024),
    (1280, 768),
    (1344, 768),
]
# ==============================================================================


def _load_env_files() -> None:
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for env_path in candidates:
        if env_path.exists():
            try:
                for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    key = k.strip()
                    val = v.strip().strip('"').strip("'")
                    if key and val and key not in os.environ:
                        os.environ[key] = val
            except Exception as exc:
                print(f"[ENV READ ERR] {env_path}: {exc}")


_load_env_files()

from config import STATIC_DIR, VIDEO_DIR, PASS_THRESHOLD
from database import get_cached_video, save_cached_video, upload_video_to_cloud
from urdu_vits_service import synthesize_urdu_vits_to_file
try:
    import alish_tts
except Exception as _alish_exc:
    alish_tts = None
    print(f"[ALISH TTS UNAVAILABLE] {_alish_exc!r}")

os.makedirs(VIDEO_DIR, exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
HF_TOKEN = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_TOKEN") or "").strip()
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()

GROQ_API_KEYS = [
    k.strip()
    for k in (os.environ.get("GROQ_API_KEYS") or os.environ.get("GROQ_API_KEY") or "").split(",")
    if k.strip()
]


def _get_together_key() -> str:
    return (TOGETHER_API_KEY or os.environ.get("TOGETHER_API_KEY") or "").strip()


def _get_together_models() -> list[str]:
    models: list[str] = []
    for m in [TOGETHER_IMAGE_MODEL, *TOGETHER_IMAGE_MODELS]:
        cleaned = (m or "").strip()
        if cleaned and cleaned not in models:
            models.append(cleaned)
    return models


print(
    f"[ENV STATUS] TOGETHER={bool(_get_together_key())} models={_get_together_models()} | "
    f"GROQ={len(GROQ_API_KEYS)} | GEMINI={bool(GEMINI_API_KEY)} | HF={bool(HF_TOKEN)}"
)

client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(timeout=20_000)
) if GEMINI_API_KEY else None

GROQ_FALLBACK_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemma-4-26b-a4b-it",
]

HF_IMAGE_MODELS = [
    "black-forest-labs/FLUX.1-schnell",
    "stabilityai/sdxl-turbo",
    "segmind/SSD-1B",
]

VOICES = {
    "ur": {
        "male": "ur-PK-AsadNeural",
        "female": "ur-PK-UzmaNeural",
    },
    "en": {
        "male": "en-US-GuyNeural",
        "female": "en-US-AriaNeural",
    }
}

EMOTION_PROSODY = {
    "curious": {"rate": "+1%", "pitch": "+0Hz"},
    "shocked": {"rate": "+2%", "pitch": "+0Hz"},
    "clever": {"rate": "+1%", "pitch": "+0Hz"},
    "action": {"rate": "+2%", "pitch": "+0Hz"},
    "excited": {"rate": "+1%", "pitch": "+0Hz"},
}

SHORTS_BEATS = [
    ("curious", "warm opening: introduce the main child character, exact outfit, and cozy sunlit setting"),
    ("shocked", "emotional turning point: a genuine dilemma or test of honesty/kindness in the same setting"),
    ("clever", "thoughtful pause: the same child reflects with gentle wisdom and finds a sincere way forward"),
    ("action", "heartfelt action: the same child takes a caring, honest, or brave step that helps others"),
    ("excited", "warm resolution: genuine relief, gratitude, and joyful connection with others"),
    ("excited", "memorable closing: peaceful, uplifting ending keeping the same character and warm light"),
]

CAMERA_STYLES = [
    "smooth_zoom_in",
    "smooth_pan_right",
    "smooth_pan_left",
    "smooth_zoom_out",
    "gentle_drift",
    "smooth_zoom_in",
]

XFADE_TRANSITIONS = [
    "dissolve",
    "smoothleft",
    "dissolve",
    "smoothright",
    "fade",
]

SCENE_COUNT = 6


class StoryScene(BaseModel):
    narration: str
    scene_action: str
    emotion: str = "excited"


class StoryResponse(BaseModel):
    title: str
    main_character_appearance: str
    scenes: list[StoryScene]


class QuizQuestion(BaseModel):
    q: str
    options: list[str]
    answer: int


class QuizResponse(BaseModel):
    quiz: list[QuizQuestion]


def clean_markdown(text: str) -> str:
    text = re.sub(r'[*#_~`>-]', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def _normalize_emotion(raw_emotion: str, idx: int) -> str:
    val = (raw_emotion or "").strip().lower()
    if val in EMOTION_PROSODY:
        return val
    return SHORTS_BEATS[min(idx, len(SHORTS_BEATS) - 1)][0]


def _is_valid_urdu_narration(text: str) -> bool:
    t = clean_markdown(text or "")
    urdu_words = [w for w in t.split() if re.search(r"[\u0600-\u06FF]", w)]
    if len(urdu_words) < 8:
        return False
    if t.endswith(("...", "…", "—", "-")):
        return False
    return True


def _repair_json_quotes(raw_json: str) -> str:
    out: list[str] = []
    in_string = False
    escaped = False
    n = len(raw_json)

    for i, ch in enumerate(raw_json):
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\":
            out.append(ch)
            escaped = True
            continue
        if ch == '"':
            if not in_string:
                in_string = True
                out.append(ch)
            else:
                j = i + 1
                while j < n and raw_json[j] in " \t\r\n":
                    j += 1
                next_ch = raw_json[j] if j < n else ""
                if next_ch in (",", "}", "]", ":") or next_ch == "":
                    in_string = False
                    out.append(ch)
                else:
                    out.append('\\"')
        else:
            out.append(ch)

    return "".join(out)


def _extract_json_object(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in model output")
    candidate = match.group(0)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        repaired = _repair_json_quotes(candidate)
        return json.loads(repaired)


def _shuffle_quiz_items(items: list[QuizQuestion]) -> list[QuizQuestion]:
    shuffled_list: list[QuizQuestion] = []
    for item in items:
        opts = [str(o).strip() for o in (item.options or []) if str(o).strip()]
        if len(opts) < 2:
            opts = ["Yes", "No", "Maybe"]
        safe_idx = item.answer if 0 <= item.answer < len(opts) else 0
        correct_val = opts[safe_idx]
        pool = list(opts)
        random.shuffle(pool)
        shuffled_list.append(
            QuizQuestion(
                q=item.q.strip(),
                options=pool,
                answer=pool.index(correct_val),
            )
        )
    return shuffled_list


def _build_fallback_story(topic: str, language: str, variation: str = "") -> StoryResponse:
    tag = f" ({variation[:4]})" if variation else ""
    char_lock = (
        "9-year-old South Asian boy with messy dark hair, big expressive eyes, "
        "wearing a mustard-yellow tunic shirt and dark olive trousers, consistent warm 3D Pixar-inspired style"
    )
    if language == "ur":
        scenes = [
            StoryScene(
                narration=f"آج کی کہانی {topic}{tag} ایک ایسے بچے کی ہے جس کا دل بہت نرم تھا۔",
                scene_action="same boy standing in a warm sunlit neighborhood lane beside a wooden shop, looking gently ahead",
                emotion="curious",
            ),
            StoryScene(
                narration="اچانک ایک ایسا وقت آیا جب سب کے چہروں پر خاموشی اور فکر چھا گئی۔",
                scene_action="same boy in the same neighborhood lane pausing with wide sincere eyes as an unexpected test unfolds",
                emotion="shocked",
            ),
            StoryScene(
                narration="اس نے دل سے سوچا کہ بات بڑھانے کے بجائے پیار اور سچائی سے حل نکالا جائے۔",
                scene_action="same boy sitting on a wooden bench in warm golden light with a gentle thoughtful smile",
                emotion="clever",
            ),
            StoryScene(
                narration="بغیر کسی دکھاوے کے اس نے اپنا ہاتھ بڑھایا اور دوسروں کا بوجھ ہلکا کیا۔",
                scene_action="same boy offering a helping hand with genuine warmth and care in the same sunlit setting",
                emotion="action",
            ),
            StoryScene(
                narration="دیکھتے ہی دیکھتے اداسی دور ہوئی اور ہر طرف اپنائیت اور مسکراہٹ پھیل گئی۔",
                scene_action="same boy smiling warmly with happy neighbors in soft golden afternoon light",
                emotion="excited",
            ),
            StoryScene(
                narration=f"یہی {topic} کی اصل بات ہے جو دل کو چھو لیتی ہے اور ہمیشہ یاد رہتی ہے۔",
                scene_action="same boy standing peacefully in glowing sunset light with a calm, proud, gentle smile",
                emotion="excited",
            ),
        ]
        return StoryResponse(title=topic, main_character_appearance=char_lock, scenes=scenes)

    scenes = [
        StoryScene(
            narration=f"Today's story of {topic}{tag} follows a child with a tender, observant heart.",
            scene_action="same boy standing in a warm sunlit neighborhood lane beside a wooden shop, looking gently ahead",
            emotion="curious",
        ),
        StoryScene(
            narration="Soon a tender moment of worry arrived and made everyone pause and feel.",
            scene_action="same boy in the same neighborhood lane pausing with sincere eyes as an unexpected moment unfolds",
            emotion="shocked",
        ),
        StoryScene(
            narration="Instead of reacting harshly, a quiet and caring thought brought clarity.",
            scene_action="same boy sitting on a wooden bench in warm golden light with a gentle thoughtful expression",
            emotion="clever",
        ),
        StoryScene(
            narration="With genuine care and courage, they stepped forward to help in a real way.",
            scene_action="same boy offering a helping hand with genuine warmth and care in the same sunlit setting",
            emotion="action",
        ),
        StoryScene(
            narration="Little by little, tension melted away and warm smiles filled the space.",
            scene_action="same boy smiling warmly with happy neighbors in soft golden afternoon light",
            emotion="excited",
        ),
        StoryScene(
            narration=f"That is the quiet magic of {topic}, a feeling children carry in their hearts.",
            scene_action="same boy standing peacefully in glowing sunset light with a calm, proud, gentle smile",
            emotion="excited",
        ),
    ]
    return StoryResponse(title=topic, main_character_appearance=char_lock, scenes=scenes)


def _build_fallback_quiz(title: str, language: str) -> list[QuizQuestion]:
    if language == "ur":
        raw = [
            QuizQuestion(
                q=f"'{title}' کی کہانی نے دل کو کیوں چھوا؟",
                options=["کیونکہ اس میں سچائی، ہمدردی اور اپنائیت تھی", "کیونکہ اس میں جھگڑا بڑھایا گیا", "کیونکہ کسی کی مدد نہ کی گئی"],
                answer=0,
            ),
            QuizQuestion(
                q="مشکل لمحے میں سب سے اچھا قدم کیا تھا؟",
                options=["نرمی اور سمجھداری سے حل نکالنا", "غصے میں آ جانا", "بے پرواہ ہو جانا"],
                answer=0,
            ),
            QuizQuestion(
                q="مدد اور اچھے رویے کا کیا اثر ہوا؟",
                options=["خوشی اور اپنائیت کا ماحول بنا", "سب ناراض ہو گئے", "کچھ فرق نہ پڑا"],
                answer=0,
            ),
            QuizQuestion(
                q="اس کہانی سے ہمیں کیا پیغام ملتا ہے؟",
                options=["دل سے دوسروں کا خیال رکھنا اور سچ بولنا", "اپنی ہی بات پر اڑے رہنا", "دوسروں کو نظر انداز کرنا"],
                answer=0,
            ),
        ]
        return _shuffle_quiz_items(raw)

    raw = [
        QuizQuestion(
            q=f"What made '{title}' feel touching and meaningful?",
            options=["Care, honesty, and genuine warmth", "Creating arguments", "Ignoring others"],
            answer=0,
        ),
        QuizQuestion(
            q="What was the most thoughtful choice in a tough moment?",
            options=["Responding with kindness and clear thinking", "Losing temper", "Walking away uncaringly"],
            answer=0,
        ),
        QuizQuestion(
            q="What changed after a caring step was taken?",
            options=["Warmth and happiness grew around everyone", "People grew upset", "Nothing changed"],
            answer=0,
        ),
        QuizQuestion(
            q="What feeling does this story leave behind?",
            options=["Caring for others sincerely matters", "Being stubborn helps", "Keeping distance is best"],
            answer=0,
        ),
    ]
    return _shuffle_quiz_items(raw)


def _call_groq_json(prompt: str, schema_cls, schema_hint: str, temperature: float):
    if not GROQ_API_KEYS:
        return None

    full_prompt = (
        f"{prompt}\n\n"
        f"Return ONLY valid JSON matching this exact structure without markdown or extra text:\n{schema_hint}"
    )

    for idx, api_key in enumerate(GROQ_API_KEYS, 1):
        for model_name in GROQ_FALLBACK_MODELS:
            try:
                with httpx.Client(timeout=14.0) as http_client:
                    resp = http_client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": model_name,
                            "messages": [{"role": "user", "content": full_prompt}],
                            "temperature": temperature,
                            "response_format": {"type": "json_object"},
                        },
                    )
                    if resp.status_code == 200:
                        content = resp.json()["choices"][0]["message"]["content"]
                        data = _extract_json_object(content)
                        print(f"[GROQ OK] model={model_name} key#{idx}")
                        return schema_cls(**data)
                    print(f"[GROQ ERR] model={model_name} key#{idx} status={resp.status_code}")
            except Exception as exc:
                print(f"[GROQ EXC] model={model_name} key#{idx}: {exc}")

    return None


def _call_openai_compat_json(url: str, api_key: str, model: str, prompt: str, schema_cls, schema_hint: str, temperature: float):
    if not api_key:
        return None
    full_prompt = (
        f"{prompt}\n\n"
        f"Return ONLY valid JSON matching this exact structure without markdown or extra text:\n{schema_hint}"
    )
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        with httpx.Client(timeout=12.0) as http_client:
            resp = http_client.post(
                url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": full_prompt}],
                    "temperature": temperature,
                },
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"]
                data = _extract_json_object(content)
                return schema_cls(**data)
    except Exception as exc:
        print(f"[ALT LLM ERR] {model}: {exc}")
    return None


def _call_gemini_json(prompt: str, schema_cls, schema_hint: str, temperature: float, max_tokens: int):
    if not client:
        return None
    last_err = ""
    for model_name in FALLBACK_MODELS[:2]:
        is_gemma = "gemma" in model_name.lower()
        try:
            if is_gemma:
                full_prompt = (
                    f"{prompt}\n\n"
                    f"Return ONLY valid JSON matching this exact structure without markdown:\n{schema_hint}"
                )
                res = client.models.generate_content(
                    model=model_name,
                    contents=full_prompt,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=max(max_tokens, 1600),
                    ),
                )
                if not res.text:
                    raise ValueError("Empty response from Gemma")
                data = _extract_json_object(res.text)
            else:
                cfg = {
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                    "response_mime_type": "application/json",
                    "response_schema": schema_cls,
                }
                if "3.8-flash" in model_name:
                    cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

                res = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**cfg),
                )
                if not res.text:
                    raise ValueError(f"Empty response from {model_name}")
                data = json.loads(res.text)

            print(f"[GEMINI OK] model={model_name}")
            return schema_cls(**data)
        except Exception as e:
            last_err = f"{model_name}: {e}"
            print(f"[GEMINI FALLBACK] {last_err}")
    return None


def _call_llm_json(prompt: str, schema_cls, schema_hint: str, temperature: float, max_tokens: int, lang_key: str = "en", variation: str = ""):
    if lang_key == "ur":
        gem_res = _call_gemini_json(prompt, schema_cls, schema_hint, temperature, max_tokens)
        if gem_res:
            return gem_res
        groq_res = _call_groq_json(prompt, schema_cls, schema_hint, temperature)
        if groq_res:
            return groq_res
    else:
        groq_res = _call_groq_json(prompt, schema_cls, schema_hint, temperature)
        if groq_res:
            return groq_res
        gem_res = _call_gemini_json(prompt, schema_cls, schema_hint, temperature, max_tokens)
        if gem_res:
            return gem_res

    alt = _call_openai_compat_json(
        "https://openrouter.ai/api/v1/chat/completions",
        OPENROUTER_API_KEY,
        "google/gemini-2.0-flash-exp:free",
        prompt,
        schema_cls,
        schema_hint,
        temperature,
    )
    if alt:
        return alt

    if schema_cls is StoryResponse:
        topic_match = re.search(r"Topic/Idea:\s*(.+)", prompt)
        topic_val = topic_match.group(1).strip() if topic_match else "Heartfelt Story"
        print(f"[SAFE FALLBACK] Using dynamic story builder ({lang_key})")
        return _build_fallback_story(topic_val, lang_key, variation=variation)

    if schema_cls is QuizResponse:
        title_match = re.search(r"Title:\s*(.+)", prompt)
        title_val = title_match.group(1).strip() if title_match else "Story"
        print(f"[SAFE FALLBACK] Using dynamic quiz builder ({lang_key})")
        return QuizResponse(quiz=_build_fallback_quiz(title_val, lang_key))

    raise RuntimeError("Story/quiz generation failed")


LESSON_MARK = "||POINTS||"


def _split_lesson_topic(raw: str) -> tuple[str, list[str]]:
    """Frontend 'Title: blurb ||POINTS|| p1 ## p2 ## p3' bhejta hai. Title aur lesson points alag karo."""
    raw = (raw or "").strip()
    if LESSON_MARK not in raw:
        return raw, []
    head, tail = raw.split(LESSON_MARK, 1)
    points = [p.strip() for p in tail.split("##") if p.strip()]
    return head.strip(), points[:10]


def _build_task_lesson_prompt(head: str, points: list[str], lang_key: str, seed_line: str) -> str:
    numbered = "\n".join(f"  {i+1}. {p}" for i, p in enumerate(points))
    if lang_key == "ur":
        return (
            "تم بچوں کے لیے روزمرہ کام سکھانے والی ویڈیو کا اسکرپٹ لکھ رہے ہو۔ یہ کوئی خیالی کہانی یا اخلاقی کشمکش والا قصہ نہیں، "
            "بلکہ نیچے دیے گئے کام کو قدم بہ قدم کرنے کا سیدھا طریقہ ہے۔\n"
            "سخت زبان کا اصول: title اور تمام narration صرف سادہ، مکمل اور فطری اردو میں ہوں، انگریزی الفاظ نہ ہوں۔\n\n"
            f"کام: {head}\n"
            f"مراحل (صرف یہی مراحل استعمال کرو، یہی ترتیب رکھو، اپنی طرف سے نیا مرحلہ نہ گھڑو):\n{numbered}\n\n"
            "1. title: کام کے مطابق سادہ اردو عنوان۔\n"
            "2. main_character_appearance: انگریزی میں ایک بچے مددگار کا مستقل حلیہ (عمر، بال، آنکھیں، لباس کے رنگ)۔\n"
            f"3. scenes: بالکل {SCENE_COUNT} مناظر۔ پہلا منظر: دوستانہ تعارف جس میں کام کا نام اور اس کا فائدہ آئے۔ درمیانے مناظر: ہر مرحلہ ترتیب سے دکھاؤ اور بتاؤ (ضرورت ہو تو مراحل ملا لو یا بانٹ لو، مگر کوئی مرحلہ چھوٹے نہیں)۔ آخری منظر: مختصر خلاصہ اور حوصلہ افزائی۔\n"
            "ہر منظر میں narration (10–18 مکمل اردو الفاظ)، scene_action (انگریزی؛ وہی بچہ وہی مرحلہ گھر یا اسکول کے حقیقی ماحول میں کرتا دکھائی دے) اور emotion (curious, shocked, clever, action, excited) ہو۔\n\n"
            f"Topic/Idea: {head}{seed_line}"
        )
    return (
        "You are writing a clear, friendly step-by-step video script for children that directly TEACHES how to do an everyday task. "
        "This is NOT a made-up story or a moral-dilemma tale.\n"
        "STRICT LANGUAGE RULE: title and every narration 100% in warm, simple ENGLISH.\n\n"
        f"Task: {head}\n"
        f"Steps (use ONLY these steps, keep this order, do not invent new steps):\n{numbered}\n\n"
        "1. title: short, friendly English title for the task.\n"
        "2. main_character_appearance: fixed English description of one child helper (age, hair, eyes, clothing colors).\n"
        f"3. scenes: exactly {SCENE_COUNT} scenes. Scene 1: warm intro that names the task and why it helps. Middle scenes: show and explain every step in order "
        "(merge or split steps as needed, but never skip one). Last scene: quick recap and a cheerful encouraging ending.\n"
        "Each scene needs narration (11-18 natural English words), scene_action (English; the same child clearly doing exactly that step in a realistic, "
        "safe home or school setting) and emotion (curious, shocked, clever, action, excited).\n\n"
        f"Topic/Idea: {head}{seed_line}"
    )


def _build_lesson_prompt(head: str, points: list[str], lang_key: str, seed_line: str, kind: str = "islamic") -> str:
    if kind == "task":
        return _build_task_lesson_prompt(head, points, lang_key, seed_line)
    numbered = "\n".join(f"  {i+1}. {p}" for i, p in enumerate(points))
    if lang_key == "ur":
        return (
            "تم بچوں کے لیے مستند اسلامی تعلیمی ویڈیو کا اسکرپٹ لکھ رہے ہو۔ یہ کوئی خیالی کہانی یا اخلاقی کشمکش والا قصہ نہیں، "
            "بلکہ نیچے دیے گئے موضوع کا سیدھا اور درست سبق ہے۔\n"
            "سخت زبان کا اصول: title اور تمام narration صرف سادہ، مکمل اور فطری اردو میں ہوں، انگریزی الفاظ نہ ہوں۔\n\n"
            f"موضوع: {head}\n"
            f"سبق کے نکات (صرف انہی حقائق کو استعمال کرو، ترتیب یہی رہے، اپنی طرف سے نئی بات نہ گھڑو):\n{numbered}\n\n"
            f"1. title: موضوع کے مطابق سادہ اردو عنوان۔\n"
            "2. main_character_appearance: انگریزی میں ایک مسلمان بچے (سیکھنے والے) کا مستقل حلیہ۔\n"
            f"3. scenes: بالکل {SCENE_COUNT} مناظر۔ پہلا منظر: دوستانہ تعارف جس میں موضوع کا نام آئے۔ درمیانے مناظر: تمام نکات ترتیب سے سکھاؤ (ضرورت ہو تو نکات ملا لو یا بانٹ لو، مگر کوئی نکتہ چھوٹے نہیں)۔ آخری منظر: مختصر خلاصہ اور حوصلہ افزا اختتام۔\n"
            "ہر منظر میں narration (10–18 مکمل اردو الفاظ)، scene_action (انگریزی، وہی منظر دکھائے جو narration کہہ رہی ہے) اور emotion (curious, shocked, clever, action, excited) ہو۔\n"
            "تصویری اصول: انبیاء یا صحابہ کی تصویر ہرگز نہ ہو؛ صرف مساجد، اسلامی فنِ تعمیر، قدرتی مناظر، کتابیں اور سیکھتے ہوئے مسلمان بچے دکھاؤ۔\n\n"
            f"Topic/Idea: {head}{seed_line}"
        )
    return (
        "You are writing an accurate Islamic educational video script for children. This is NOT a made-up story or a "
        "moral-dilemma tale: it must directly TEACH the topic below.\n"
        "STRICT LANGUAGE RULE: title and every narration 100% in warm, simple ENGLISH.\n\n"
        f"Topic: {head}\n"
        f"Lesson points (use ONLY these facts, keep this order, do not invent new facts):\n{numbered}\n\n"
        "1. title: short, friendly English title matching the topic.\n"
        "2. main_character_appearance: fixed English description of one Muslim child learner (age, hair, eyes, clothing colors).\n"
        f"3. scenes: exactly {SCENE_COUNT} scenes. Scene 1: warm intro that names the topic. Middle scenes: teach every lesson point in order "
        "(merge or split points as needed, but never skip one). Last scene: quick recap and an encouraging ending.\n"
        "Each scene needs narration (11-18 natural English words), scene_action (English; must visually show what the narration says) "
        "and emotion (curious, shocked, clever, action, excited).\n"
        "Visual rule: never depict Prophets or companions; show only mosques, Islamic architecture, nature, books and Muslim children learning.\n\n"
        f"Topic/Idea: {head}{seed_line}"
    )


def _build_lesson_fallback(head: str, points: list[str], lang_key: str, kind: str = "islamic") -> StoryResponse:
    """LLM poori tarah fail ho to bhi script topic ke asal points se bane, generic kahani se nahi."""
    char = (
        "9-year-old Muslim child with short dark hair, big friendly eyes, wearing a cream kurta and olive vest, "
        "consistent warm 3D Pixar-inspired style"
    )
    pts = list(points)
    if len(pts) > SCENE_COUNT - 2:
        keep = SCENE_COUNT - 3
        pts = pts[:keep] + [" ".join(pts[keep:])]
    if lang_key == "ur":
        intro, outro = f"آج ہم سیکھیں گے: {head.split('(')[0].strip().rstrip('۔')}۔", "ماشاءاللہ! آج کا سبق یاد رکھنا اور دوسروں کو بھی بتانا۔"
    else:
        intro, outro = f"Today we are learning about {head.split(':')[0].strip().rstrip('.')}.", "Great job! Remember today's lesson and share it with others."
    lines = [intro] + pts + [outro]
    while len(lines) < SCENE_COUNT:
        lines.insert(-1, lines[-2])
    lines = lines[:SCENE_COUNT]
    if kind == "task":
        char = (
            "8-year-old child with short dark hair, big friendly eyes, wearing a sky-blue t-shirt and gray shorts, "
            "consistent warm 3D Pixar-inspired style"
        )
        if lang_key == "ur":
            intro, outro = f"آج ہم سیکھیں گے: {head.split(':')[0].strip()}۔", "شاباش! اب روز یہ مراحل خود کر کے دیکھو۔"
        else:
            intro, outro = f"Let's learn how to do this task: {head.split(':')[0].strip()}.", "Well done! Now try these steps yourself every day."
        lines[0], lines[-1] = intro, outro
        actions = [
            "same child standing in a bright tidy home room, smiling and ready to start the task",
            "same child carefully doing the first step of the task in a bright home room",
            "same child carefully doing the next step of the task, focused and calm",
            "same child carefully doing the following step of the task with a small smile",
            "same child finishing the last step of the task, proud and happy",
            "same child giving a thumbs up in a clean bright home room",
        ]
        emotions = ["curious", "clever", "clever", "action", "excited", "excited"]
        return StoryResponse(
            title=head.split(":")[0].strip() or head,
            main_character_appearance=char,
            scenes=[StoryScene(narration=lines[i], scene_action=actions[i], emotion=emotions[i]) for i in range(SCENE_COUNT)],
        )
    actions = [
        "same Muslim child sitting in a sunlit mosque courtyard with an open book, calm and curious",
        "same child learning in a peaceful mosque hall with warm light and Islamic arches",
        "same child reading a book beside a quiet garden with gentle sunlight",
        "same child standing in a beautiful mosque entrance, thoughtful and happy",
        "same child with other Muslim children learning together on a soft prayer rug",
        "same child smiling under a warm sunset sky beside a mosque dome",
    ]
    emotions = ["curious", "clever", "clever", "action", "excited", "excited"]
    return StoryResponse(
        title=head.split(":")[0].strip() or head,
        main_character_appearance=char,
        scenes=[StoryScene(narration=lines[i], scene_action=actions[i], emotion=emotions[i]) for i in range(SCENE_COUNT)],
    )


def generate_story_scenes(topic: str, language: str = "en", fresh_seed: str = "", outline: list[str] | None = None, outline_kind: str = "islamic") -> StoryResponse:
    lang_key = "ur" if language == "ur" else "en"
    seed_line = f"\nFresh Seed (make a completely fresh, touching angle): {fresh_seed}" if fresh_seed else ""
    if outline:
        lesson_prompt = _build_lesson_prompt(topic, outline, lang_key, seed_line, outline_kind)
        lesson_schema = '{"title": "string", "main_character_appearance": "string", "scenes": [{"narration": "string", "scene_action": "string", "emotion": "excited"}]}'
        parsed = _call_llm_json(lesson_prompt, StoryResponse, lesson_schema, temperature=0.45, max_tokens=1800, lang_key=lang_key, variation=fresh_seed)
        generic = _build_fallback_story(topic, lang_key, fresh_seed)
        if parsed.scenes and parsed.scenes[0].scene_action == generic.scenes[0].scene_action:
            print("[LESSON FALLBACK] LLM fail hua, topic ke asal points se script bani")
            parsed = _build_lesson_fallback(topic, outline, lang_key, outline_kind)
        fb = _build_lesson_fallback(topic, outline, lang_key, outline_kind)
        parsed.scenes = parsed.scenes[:SCENE_COUNT]
        while len(parsed.scenes) < SCENE_COUNT:
            parsed.scenes.append(fb.scenes[len(parsed.scenes)])
        for idx, sc in enumerate(parsed.scenes):
            sc.emotion = _normalize_emotion(sc.emotion, idx)
            if lang_key == "ur" and not _is_valid_urdu_narration(sc.narration):
                sc.narration = fb.scenes[idx].narration
        return parsed
    beats_text = "\n".join(f"  Beat {i+1}: {desc}" for i, (_, desc) in enumerate(SHORTS_BEATS))

    if lang_key == "ur":
        prompt = (
            "تم بچوں کے لیے دل کو چھونے والی، صاف، مکمل اور فطری اردو کہانی لکھنے والے ہو۔ "
            "سخت زبان کا اصول: title اور تمام scenes کی narration صرف سادہ، روزمرہ اور مکمل اردو جملوں میں ہو؛ کوئی لفظ نہ کھاؤ، جملہ ادھورا نہ چھوڑو اور انگریزی الفاظ نہ لکھو۔\n"
            "کہانی بچوں کے دل کے قریب ہو—جذبات، سچا احساس، ہمدردی، اور پیارا اختتام ہو۔\n\n"
            f"Emotional flow:\n{beats_text}\n\n"
            "1. title: دلکش اور سادہ اردو عنوان۔\n"
            "2. main_character_appearance: انگریزی میں ایک ہی مرکزی کردار کا مکمل اور مستقل حلیہ (عمر، بال، آنکھیں، لباس اور رنگ) لکھو تاکہ تمام مناظر میں ایک جیسا نظر آئے۔\n"
            f"3. scenes: {SCENE_COUNT} مناظر؛ ہر منظر میں narration (10–15 مکمل فطری اردو الفاظ کا جملہ)، scene_action (انگریزی میں اسی کردار اور ماحول کے تسلسل کے ساتھ دل کو چھونے والا منظر)، اور emotion (curious, shocked, clever, action, excited) ہو۔\n\n"
            f"Topic/Idea: {topic}{seed_line}"
        )
    else:
        prompt = (
            "STRICT LANGUAGE RULE: Write title and every scene narration 100% in warm, touching, natural ENGLISH for children.\n"
            "Create a cohesive story with genuine emotional depth, strong visual continuity, and a memorable ending.\n\n"
            f"Emotional flow:\n{beats_text}\n\n"
            "1. title: Warm, engaging English title.\n"
            "2. main_character_appearance: Detailed, fixed character description in English (age, hair, eyes, exact clothing colors) kept consistent across all scenes.\n"
            f"3. scenes: {SCENE_COUNT} scenes; each scene must have narration (11–15 natural English words), scene_action in English maintaining visual continuity with the character and setting, and emotion (curious, shocked, clever, action, excited).\n\n"
            f"Topic/Idea: {topic}{seed_line}"
        )

    schema_hint = '{"title": "string", "main_character_appearance": "string", "scenes": [{"narration": "string", "scene_action": "string", "emotion": "excited"}]}'
    temp = 0.85 if fresh_seed else 0.78
    parsed = _call_llm_json(prompt, StoryResponse, schema_hint, temperature=temp, max_tokens=1600, lang_key=lang_key, variation=fresh_seed)
    parsed.scenes = parsed.scenes[:SCENE_COUNT]
    fallback = _build_fallback_story(topic, lang_key, fresh_seed)
    while len(parsed.scenes) < SCENE_COUNT:
        parsed.scenes.append(fallback.scenes[len(parsed.scenes) % len(fallback.scenes)])

    for idx, sc in enumerate(parsed.scenes):
        sc.emotion = _normalize_emotion(sc.emotion, idx)
        if lang_key == "ur" and not _is_valid_urdu_narration(sc.narration):
            sc.narration = fallback.scenes[idx % len(fallback.scenes)].narration

    return parsed


def generate_quiz_from_transcript(title: str, transcript: str, language: str = "en") -> list[QuizQuestion]:
    lang_key = "ur" if language == "ur" else "en"
    if lang_key == "ur":
        prompt = (
            "سخت زبان کا اصول: تمام سوالات (q) اور آپشنز (options) لازماً صرف اردو میں ہوں۔\n"
            "نیچے دی گئی کہانی کے متن کی بنیاد پر پورے 4 کثیر الانتخابی سوالات (MCQs) بناؤ۔\n"
            "ہر سوال کے 3 آپشنز ہوں اور answer میں درست آپشن کا انڈیکس (0، 1، یا 2) ہو۔\n\n"
            f"Title: {title}\n"
            f"Story Transcript:\n{transcript}"
        )
    else:
        prompt = (
            "STRICT LANGUAGE RULE: Write ALL questions (q) and all options (options) 100% in ENGLISH.\n"
            "Generate exactly 4 multiple-choice questions based on the story transcript below.\n"
            "Each question must have 3 options and 'answer' must be the 0-based index (0, 1, or 2) of the correct option.\n\n"
            f"Title: {title}\n"
            f"Story Transcript:\n{transcript}"
        )

    schema_hint = '{"quiz": [{"q": "string", "options": ["opt0", "opt1", "opt2"], "answer": 0}]}'
    parsed = _call_llm_json(prompt, QuizResponse, schema_hint, temperature=0.35, max_tokens=850, lang_key=lang_key)
    return _shuffle_quiz_items(parsed.quiz[:4])


def _probe_audio_duration(ffmpeg_exe: str, audio_path: str) -> float:
    probe = subprocess.run(
        [ffmpeg_exe, "-i", audio_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore"
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", probe.stderr)
    if match:
        hrs, mins, secs = map(float, match.groups())
        return max(hrs * 3600 + mins * 60 + secs, 0.4)
    return 0.0


async def _synth_emotion_line(
    line_text: str,
    voice: str,
    emotion: str,
    out_mp3: str,
    ffmpeg_exe: str,
) -> float:
    prosody = EMOTION_PROSODY.get(emotion, EMOTION_PROSODY["excited"])
    call_variants = [
        {"rate": prosody["rate"], "pitch": prosody["pitch"]},
        {"rate": prosody["rate"]},
        {},
    ]
    ok = False
    for params in call_variants:
        try:
            communicate = edge_tts.Communicate(
                text=line_text,
                voice=voice,
                **params,
            )
            await asyncio.wait_for(communicate.save(out_mp3), timeout=10.0)
            if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 400:
                ok = True
                break
        except Exception as exc:
            print(f"[EMOTION TTS FALLBACK] ({emotion}, params={params}): {exc}")
            await asyncio.sleep(0.25)

    if not ok:
        est_dur = max(len(line_text.split()) * 0.42, 4.0)
        subprocess.run(
            [
                ffmpeg_exe, "-y",
                "-f", "lavfi",
                "-i", "anullsrc=r=24000:cl=mono",
                "-t", f"{est_dur:.2f}",
                "-c:a", "libmp3lame",
                "-b:a", "128k",
                out_mp3,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return est_dur

    dur = _probe_audio_duration(ffmpeg_exe, out_mp3)
    return dur if dur > 0.3 else max(len(line_text.split()) * 0.42, 4.0)


async def generate_full_natural_audio(
    narrations: list[str],
    voice: str,
    out_mp3: str,
    language: str = "en",
    emotions: list[str] | None = None,
    gender: str = "female",
) -> tuple[list[float], float]:
    cleaned_scenes = [clean_markdown(s) for s in narrations]
    ending = "۔" if language == "ur" else "."
    formatted_lines = [
        s if s.endswith(("۔", ".", "!", "؟", "?")) else s + ending
        for s in cleaned_scenes
    ]
    emo_list = [
        _normalize_emotion(emotions[i] if emotions and i < len(emotions) else "", i)
        for i in range(len(formatted_lines))
    ]
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    if language == "ur":
        urdu_engines = ["alish", "humnava"] if (gender == "male" and alish_tts is not None) else ["humnava"]
        for urdu_engine in urdu_engines:
            try:
                part_paths: list[str] = []
                durations: list[float] = []
                for idx, line in enumerate(formatted_lines):
                    vits_media_path = None
                    for attempt in range(2):
                        try:
                            if urdu_engine == "alish":
                                alish_name = await asyncio.wait_for(
                                    asyncio.to_thread(
                                        alish_tts.synthesize,
                                        line,
                                        0.12,
                                        0.5,
                                        1.0,
                                        True,
                                    ),
                                    timeout=60.0,
                                )
                                vits_media_path = str(Path(alish_tts.OUT_DIR) / alish_name)
                            else:
                                vits_name, _ = await asyncio.wait_for(
                                    asyncio.to_thread(
                                        synthesize_urdu_vits_to_file,
                                        text=line,
                                        noise_scale=0.35,
                                        noise_scale_w=0.65,
                                        length_scale=1.18,
                                        denoise=True,
                                    ),
                                    timeout=25.0,
                                )
                                vits_media_path = str(Path(VIDEO_DIR) / vits_name)
                            break
                        except Exception:
                            if attempt == 0:
                                await asyncio.sleep(3.5)
                            else:
                                raise
                    part_mp3 = f"{out_mp3}.ur_part_{idx}.mp3"
                    conv = subprocess.run(
                        [ffmpeg_exe, "-y", "-i", vits_media_path, "-c:a", "libmp3lame", "-b:a", "160k", part_mp3],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    if os.path.exists(vits_media_path):
                        try:
                            os.remove(vits_media_path)
                        except OSError:
                            pass
                    if conv.returncode != 0 or not os.path.exists(part_mp3) or os.path.getsize(part_mp3) < 400:
                        raise RuntimeError(f"URDU {urdu_engine.upper()} audio conversion failed on scene {idx + 1}")
                    dur = _probe_audio_duration(ffmpeg_exe, part_mp3)
                    durations.append(dur if dur > 0.3 else max(len(line.split()) * 0.42, 4.0))
                    part_paths.append(part_mp3)

                list_file = f"{out_mp3}.ur.concat.txt"
                with open(list_file, "w", encoding="utf-8") as f:
                    for p in part_paths:
                        safe_p = os.path.abspath(p).replace("\\", "/")
                        f.write(f"file '{safe_p}'\n")
                subprocess.run(
                    [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c:a", "libmp3lame", "-b:a", "160k", out_mp3],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for p in part_paths + [list_file]:
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
                total_dur = _probe_audio_duration(ffmpeg_exe, out_mp3)
                if total_dur <= 0:
                    total_dur = max(sum(durations), 28.0)
                print(f"[URDU {urdu_engine.upper()} AUDIO OK] Synthesized Urdu video narration via {urdu_engine}")
                return durations, total_dur
            except Exception as exc:
                print(f"[URDU {urdu_engine.upper()} FALLBACK] {str(exc)[:140]}")

    part_paths = []
    durations = []

    for idx, (line, emo) in enumerate(zip(formatted_lines, emo_list)):
        part_file = f"{out_mp3}.part_{idx}.mp3"
        dur = await _synth_emotion_line(line, voice, emo, part_file, ffmpeg_exe)
        part_paths.append(part_file)
        durations.append(dur)
        await asyncio.sleep(0.25)

    list_file = f"{out_mp3}.concat.txt"
    with open(list_file, "w", encoding="utf-8") as f:
        for p in part_paths:
            safe_p = os.path.abspath(p).replace("\\", "/")
            f.write(f"file '{safe_p}'\n")

    subprocess.run(
        [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c:a", "libmp3lame", "-b:a", "160k", out_mp3],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    for p in part_paths + [list_file]:
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass

    total_dur = _probe_audio_duration(ffmpeg_exe, out_mp3)
    if total_dur <= 0:
        total_dur = max(sum(durations), 28.0)
    return durations, total_dur


def _is_valid_image_bytes(img_bytes: bytes) -> bool:
    if not img_bytes or len(img_bytes) < 2500:
        return False
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            im.verify()
        with Image.open(io.BytesIO(img_bytes)) as im2:
            w, h = im2.size
            return w >= 256 and h >= 256
    except Exception:
        return False


def _save_polished_jpeg(img_bytes: bytes, output_path: str) -> bool:
    if not _is_valid_image_bytes(img_bytes):
        return False
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            rgb = im.convert("RGB")
            if rgb.width < 1280 or rgb.height < 720:
                rgb = rgb.resize((1280, 720), Image.Resampling.LANCZOS)
            rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=112, threshold=3))
            rgb.save(output_path, "JPEG", quality=94, optimize=True)
        return os.path.exists(output_path) and os.path.getsize(output_path) > 2500
    except Exception:
        return False


def _render_fallback_card(
    idx: int,
    output_path: str,
    scene_action: str = "",
    emotion: str = "excited",
) -> None:
    palettes = [
        ((253, 224, 171), (244, 162, 97), (42, 111, 151), (56, 124, 68)),
        ((219, 238, 252), (166, 214, 242), (31, 111, 90), (74, 139, 68)),
        ((254, 215, 195), (249, 168, 128), (153, 52, 74), (92, 118, 64)),
        ((224, 242, 233), (168, 218, 196), (30, 64, 175), (46, 125, 80)),
        ((252, 232, 189), (242, 192, 120), (146, 64, 14), (82, 128, 62)),
        ((232, 226, 250), (195, 184, 238), (88, 28, 135), (60, 126, 84)),
    ]
    sky_top, sky_bot, accent, ground = palettes[(idx - 1) % len(palettes)]
    w, h = 1280, 720
    img = Image.new("RGB", (w, h), sky_bot)
    draw = ImageDraw.Draw(img)

    for y in range(460):
        t = y / 460.0
        r = int(sky_top[0] * (1 - t) + sky_bot[0] * t)
        g = int(sky_top[1] * (1 - t) + sky_bot[1] * t)
        b = int(sky_top[2] * (1 - t) + sky_bot[2] * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    sun_x, sun_y = 1040 if idx % 2 == 0 else 240, 135
    for rad, alpha_mix in [(130, 0.16), (92, 0.28), (58, 0.65)]:
        sr = int(255 * alpha_mix + sky_top[0] * (1 - alpha_mix))
        sg = int(236 * alpha_mix + sky_top[1] * (1 - alpha_mix))
        sb = int(179 * alpha_mix + sky_top[2] * (1 - alpha_mix))
        draw.ellipse([sun_x - rad, sun_y - rad, sun_x + rad, sun_y + rad], fill=(sr, sg, sb))

    hill_pts = [(0, 420)]
    for x in range(0, w + 40, 40):
        hy = 345 - int(32 * math.sin((x + idx * 90) * 0.008) + 16 * math.cos(x * 0.015))
        hill_pts.append((x, hy))
    hill_pts.extend([(w, 470), (0, 470)])
    draw.polygon(hill_pts, fill=(ground[0] + 22, ground[1] + 24, ground[2] + 20))

    draw.rectangle([0, 445, w, h], fill=ground)
    draw.line([(0, 445), (w, 445)], fill=(ground[0] - 18, ground[1] - 18, ground[2] - 12), width=3)

    bx = 140 if idx % 2 == 1 else 840
    draw.rectangle([bx, 255, bx + 280, 450], fill=(247, 236, 214), outline=(110, 82, 58), width=3)
    draw.polygon([(bx - 18, 255), (bx + 140, 185), (bx + 298, 255)], fill=accent)
    draw.rectangle([bx + 35, 295, bx + 110, 365], fill=(185, 224, 242), outline=(110, 82, 58), width=2)
    draw.rectangle([bx + 165, 295, bx + 245, 450], fill=(138, 92, 58), outline=(92, 58, 34), width=2)

    cx, cy = 640, 465
    draw.ellipse([cx - 85, cy + 72, cx + 85, cy + 105], fill=(ground[0] - 28, ground[1] - 28, ground[2] - 22))
    draw.rounded_rectangle([cx - 48, cy - 35, cx + 48, cy + 78], radius=22, fill=accent, outline=(45, 42, 38), width=3)
    draw.line([(cx - 46, cy - 12), (cx - 92, cy + 28)], fill=accent, width=16)
    draw.line([(cx + 46, cy - 12), (cx + 92, cy + 24)], fill=accent, width=16)
    skin = (242, 198, 166)
    draw.ellipse([cx - 46, cy - 128, cx + 46, cy - 36], fill=skin, outline=(45, 42, 38), width=3)
    draw.chord([cx - 48, cy - 134, cx + 48, cy - 72], start=180, end=360, fill=(38, 30, 26))

    emo = (emotion or "excited").lower()
    draw.ellipse([cx - 20, cy - 90, cx - 10, cy - 80], fill=(32, 28, 26))
    draw.ellipse([cx + 10, cy - 90, cx + 20, cy - 80], fill=(32, 28, 26))
    if emo == "shocked":
        draw.ellipse([cx - 8, cy - 66, cx + 8, cy - 50], fill=(150, 45, 45))
    elif emo == "curious":
        draw.arc([cx - 14, cy - 68, cx + 12, cy - 54], start=15, end=155, fill=(32, 28, 26), width=3)
    else:
        draw.arc([cx - 18, cy - 74, cx + 18, cy - 52], start=10, end=170, fill=(32, 28, 26), width=3)

    draw.rounded_rectangle([80, 618, 1200, 682], radius=16, fill=(24, 28, 36))
    summary = re.sub(r"\s+", " ", (scene_action or "")).strip()
    if len(summary) > 105:
        summary = summary[:102].rstrip() + "..."
    draw.text((106, 642), f"Scene {idx}/{SCENE_COUNT} · {summary}", fill=(248, 250, 252))

    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
    img.save(output_path, "JPEG", quality=92, optimize=True)


async def _fetch_together_image(http_client: httpx.AsyncClient, prompt: str, idx: int, output_path: str) -> bool:
    api_key = _get_together_key()
    if not api_key:
        return False

    for model_name in _get_together_models():
        for w, h in TOGETHER_IMAGE_SIZES:
            for attempt in range(2):
                try:
                    resp = await http_client.post(
                        "https://api.together.xyz/v1/images/generations",
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": model_name,
                            "prompt": prompt,
                            "width": w,
                            "height": h,
                            "response_format": "b64_json",
                        },
                        timeout=30.0,
                    )
                    if resp.status_code == 429 and attempt == 0:
                        await asyncio.sleep(3.5)
                        continue
                    if resp.status_code == 400 and "pixel" in resp.text.lower():
                        print(f"[TOGETHER SIZE SKIP] Scene {idx} model={model_name} {w}x{h}")
                        break
                    if resp.status_code != 200:
                        print(f"[TOGETHER IMAGE SKIP] Scene {idx} model={model_name} status={resp.status_code} body={resp.text[:120]}")
                        w = None
                        break
                    data = resp.json()
                    items = data.get("data") or []
                    if not items:
                        w = None
                        break
                    b64_json = items[0].get("b64_json")
                    if b64_json and _save_polished_jpeg(base64.b64decode(b64_json), output_path):
                        print(f"[TOGETHER IMAGE OK] Scene {idx} ({model_name} {w}x{h})")
                        return True
                    img_url = items[0].get("url")
                    if img_url:
                        img_resp = await http_client.get(img_url, timeout=15.0)
                        if img_resp.status_code == 200 and _save_polished_jpeg(img_resp.content, output_path):
                            print(f"[TOGETHER IMAGE OK] Scene {idx} ({model_name} {w}x{h})")
                            return True
                    w = None
                    break
                except Exception as exc:
                    print(f"[TOGETHER IMAGE EXC] Scene {idx} model={model_name}: {str(exc)[:100]}")
                    w = None
                    break
            if w is None:
                break
        await asyncio.sleep(0.4)
    return False


_CARD_RUNS: set[str] = set()  # jin videos mein fallback card laga, unhein cache nahi karna


async def _fetch_cloudflare_image(http_client: httpx.AsyncClient, prompt: str, idx: int, output_path: str) -> bool:
    account_id = os.environ.get("CF_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CF_API_TOKEN", "").strip()
    if not account_id or not api_token:
        print("[CF IMAGE] CF_ACCOUNT_ID ya CF_API_TOKEN set nahi")
        return False
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    for attempt in range(3):
        try:
            resp = await http_client.post(
                url,
                headers={"Authorization": f"Bearer {api_token}"},
                json={"prompt": prompt[:2048], "steps": 4},
                timeout=60.0,
            )
            if resp.status_code == 429 and attempt < 2:
                await asyncio.sleep(3.0 * (attempt + 1))
                continue
            if resp.status_code != 200:
                print(f"[CF IMAGE SKIP] Scene {idx} status={resp.status_code} body={resp.text[:200]}")
                return False
            b64 = (resp.json().get("result") or {}).get("image")
            if not b64:
                print(f"[CF IMAGE SKIP] Scene {idx} response mein image nahi")
                return False
            # model square image deta hai: stretch ke bajaye 16:9 crop
            with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
                framed = ImageOps.fit(im.convert("RGB"), (1280, 720), Image.Resampling.LANCZOS)
                framed.save(output_path, "JPEG", quality=94, optimize=True)
            print(f"[CF IMAGE OK] Scene {idx}")
            return True
        except Exception as exc:
            print(f"[CF IMAGE EXC] Scene {idx}: {str(exc)[:150]}")
            return False
    return False


async def generate_scene_image(
    semaphore: asyncio.Semaphore,
    character_desc: str,
    scene_action: str,
    idx: int,
    run_id: str,
    emotion: str = "excited",
) -> str:
    safe_char = re.sub(r"[^a-zA-Z0-9 ,.-]", "", character_desc)[:180].strip()
    safe_action = re.sub(r"[^a-zA-Z0-9 ,.-]", "", scene_action)[:200].strip()
    full_prompt = (
        f"3D animated children's movie still, {safe_action}, exact same character design: {safe_char}, "
        f"expressive {emotion} emotion, warm golden lighting, cohesive film color grading, "
        f"crisp focus, cinematic composition, no text, no watermark"
    )
    output_path = str(VIDEO_DIR / f"temp_{run_id}_scene_{idx}.jpg")

    async with httpx.AsyncClient(timeout=30.0) as http_client:
        async with semaphore:
            if await _fetch_cloudflare_image(http_client, full_prompt, idx, output_path):
                return output_path

        if _get_together_key():
            async with semaphore:
                if await _fetch_together_image(http_client, full_prompt, idx, output_path):
                    return output_path

        hf_tok = (os.environ.get("HF_TOKEN") or HF_TOKEN or "").strip()
        if hf_tok:
            async with semaphore:
                for hf_model in HF_IMAGE_MODELS:
                    try:
                        hf_url = f"https://router.huggingface.co/hf-inference/models/{hf_model}"
                        hf_resp = await http_client.post(
                            hf_url,
                            headers={"Authorization": f"Bearer {hf_tok}"},
                            json={"inputs": full_prompt},
                            timeout=14.0,
                        )
                        ctype = hf_resp.headers.get("content-type", "")
                        if hf_resp.status_code == 200 and "image" in ctype and _save_polished_jpeg(hf_resp.content, output_path):
                            print(f"[HF IMAGE OK] Scene {idx} ({hf_model})")
                            return output_path
                    except Exception as hf_exc:
                        print(f"[HF IMAGE SKIP] Scene {idx} ({hf_model}): {str(hf_exc)[:65]}")

    _render_fallback_card(idx, output_path, scene_action=safe_action, emotion=emotion)
    _CARD_RUNS.add(run_id)
    print(f"[SAFE NATURAL CARD] Scene {idx} rendered")
    return output_path


def _camera_filter(style: str, dur: float) -> str:
    d = max(dur, 1.5)
    polish = "eq=contrast=1.07:saturation=1.08:brightness=0.01"
    if style == "smooth_pan_right":
        return (
            f"scale=1536:864:force_original_aspect_ratio=increase,"
            f"crop=1280:720:x='(256*(0.5-0.5*cos(PI*min(t,{d:.2f})/{d:.2f})))':y='(ih-720)/2',{polish},fps=24"
        )
    if style == "smooth_pan_left":
        return (
            f"scale=1536:864:force_original_aspect_ratio=increase,"
            f"crop=1280:720:x='(256*(0.5+0.5*cos(PI*min(t,{d:.2f})/{d:.2f})))':y='(ih-720)/2',{polish},fps=24"
        )
    if style == "smooth_zoom_out":
        return (
            f"scale=1472:828:force_original_aspect_ratio=increase,"
            f"crop=1472:828:(iw-1472)/2:(ih-828)/2,"
            f"scale=w='1280+(192*(0.5+0.5*cos(PI*min(t,{d:.2f})/{d:.2f})))':h=-2:eval=frame,"
            f"crop=1280:720:x='(iw-1280)/2':y='(ih-720)/2',{polish},fps=24"
        )
    if style == "gentle_drift":
        return (
            f"scale=1440:840:force_original_aspect_ratio=increase,"
            f"crop=1280:720:x='(iw-1280)/2+(70*sin(PI*min(t,{d:.2f})/{d:.2f}))':y='(120*(0.5+0.5*cos(PI*min(t,{d:.2f})/{d:.2f})))',{polish},fps=24"
        )
    return (
        f"scale=1472:828:force_original_aspect_ratio=increase,"
        f"crop=1472:828:(iw-1472)/2:(ih-828)/2,"
        f"scale=w='1472-(192*(0.5-0.5*cos(PI*min(t,{d:.2f})/{d:.2f})))':h=-2:eval=frame,"
        f"crop=1280:720:x='(iw-1280)/2':y='(ih-720)/2',{polish},fps=24"
    )


def _encode_single_clip(args: tuple) -> str:
    ffmpeg_exe, img, dur, idx, run_id, style = args
    clip_path = str(VIDEO_DIR / f"temp_{run_id}_clip_{idx}.mp4")
    target_dur = max(dur, 4.5)
    total_frames = max(int(target_dur * 24), 108)
    vf_filter = _camera_filter(style, target_dur)

    cmd = [
        ffmpeg_exe, "-y",
        "-loop", "1",
        "-t", f"{target_dur:.2f}",
        "-i", img,
        "-vf", vf_filter,
        "-frames:v", str(total_frames),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        clip_path
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg clip failed: {res.stderr[-200:]}")
    return clip_path


def _concat_clips_fast(ffmpeg_exe: str, clip_paths: list[str], run_id: str) -> str:
    concat_file = str(VIDEO_DIR / f"temp_{run_id}_clips.txt")
    with open(concat_file, "w", encoding="utf-8") as f:
        for clip in clip_paths:
            safe_path = os.path.abspath(clip).replace("\\", "/")
            f.write(f"file '{safe_path}'\n")
    concat_out = str(VIDEO_DIR / f"temp_{run_id}_concat.mp4")
    subprocess.run(
        [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", concat_file, "-c", "copy", concat_out],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    if os.path.exists(concat_file):
        os.remove(concat_file)
    return concat_out


def _concat_smooth_frames(ffmpeg_exe: str, clip_paths: list[str], durations: list[float], run_id: str) -> str:
    if len(clip_paths) == 1:
        return clip_paths[0]

    trans_dur = 0.25
    padded_durs = [max(d, 4.5) + trans_dur for d in durations]
    xfade_out = str(VIDEO_DIR / f"temp_{run_id}_xfade.mp4")

    inputs = []
    for c in clip_paths:
        inputs.extend(["-i", c])

    parts = []
    prev_label = "[0:v]"
    accumulated = 0.0
    for i in range(1, len(clip_paths)):
        accumulated += padded_durs[i - 1]
        offset = max(0.2, accumulated - (i * trans_dur))
        tr = XFADE_TRANSITIONS[(i - 1) % len(XFADE_TRANSITIONS)]
        out_label = f"[v{i}]" if i < len(clip_paths) - 1 else "[vout]"
        parts.append(
            f"{prev_label}[{i}:v]xfade=transition={tr}:duration={trans_dur:.2f}:offset={offset:.2f}{out_label}"
        )
        prev_label = out_label

    cmd = [
        ffmpeg_exe, "-y",
        *inputs,
        "-filter_complex", ";".join(parts),
        "-map", "[vout]",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        xfade_out,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=22)
        if res.returncode == 0 and os.path.exists(xfade_out) and os.path.getsize(xfade_out) > 2000:
            return xfade_out
    except subprocess.TimeoutExpired:
        print("[FFMPEG XFADE TIMEOUT] Switching to fast concat")

    return _concat_clips_fast(ffmpeg_exe, clip_paths, run_id)


def _ensure_valid_mp4_fallback(
    ffmpeg_exe: str,
    image_paths: list[str],
    durations: list[float],
    full_audio_mp3: str,
    output_mp4: str,
    run_id: str,
) -> str:
    valid_imgs = [p for p in image_paths if p and os.path.exists(p) and os.path.getsize(p) > 1000]
    if not valid_imgs:
        fallback_img = str(VIDEO_DIR / f"temp_{run_id}_emergency.jpg")
        _render_fallback_card(1, fallback_img, scene_action="heartfelt children story scene", emotion="excited")
        valid_imgs = [fallback_img]

    durs = [max(d, 4.0) for d in durations[:len(valid_imgs)]]
    while len(durs) < len(valid_imgs):
        durs.append(4.5)

    list_txt = str(VIDEO_DIR / f"temp_{run_id}_emergency_imgs.txt")
    with open(list_txt, "w", encoding="utf-8") as f:
        for img_p, d in zip(valid_imgs, durs):
            safe_p = os.path.abspath(img_p).replace("\\", "/")
            f.write(f"file '{safe_p}'\n")
            f.write(f"duration {d:.2f}\n")
        safe_last = os.path.abspath(valid_imgs[-1]).replace("\\", "/")
        f.write(f"file '{safe_last}'\n")

    has_audio = bool(full_audio_mp3 and os.path.exists(full_audio_mp3) and os.path.getsize(full_audio_mp3) > 400)
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "concat", "-safe", "0", "-i", list_txt,
    ]
    if has_audio:
        cmd.extend(["-i", full_audio_mp3])
    cmd.extend([
        "-vf", "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
        "-r", "24",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
    ])
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])

    cmd.append(output_mp4)
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=25)

    if os.path.exists(list_txt):
        try:
            os.remove(list_txt)
        except OSError:
            pass

    if not os.path.exists(output_mp4) or os.path.getsize(output_mp4) < 5000:
        raise RuntimeError("Emergency MP4 fallback failed to produce a valid video file")
    print(f"[SAFE MP4 FALLBACK] Built valid MP4 -> {output_mp4}")
    return output_mp4


def build_synced_mp4(
    image_paths: list[str],
    durations: list[float],
    full_audio_mp3: str,
    output_mp4: str,
    run_id: str
) -> str:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    trans_dur = 0.25
    tasks = [
        (ffmpeg_exe, img, max(dur, 4.5) + trans_dur, i + 1, run_id, CAMERA_STYLES[i % len(CAMERA_STYLES)])
        for i, (img, dur) in enumerate(zip(image_paths, durations))
    ]

    clip_paths: list[str] = []
    visual_track = ""
    try:
        with ThreadPoolExecutor(max_workers=min(len(tasks), 6)) as pool:
            clip_paths = list(pool.map(_encode_single_clip, tasks))

        visual_track = _concat_smooth_frames(ffmpeg_exe, clip_paths, durations, run_id)

        merge_cmd = [
            ffmpeg_exe, "-y",
            "-i", visual_track,
            "-i", full_audio_mp3,
            "-filter_complex", "[1:a]apad=pad_dur=0.25[aout]",
            "-map", "0:v",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            output_mp4
        ]
        merge_res = subprocess.run(merge_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=16)
        if merge_res.returncode != 0 or not os.path.exists(output_mp4) or os.path.getsize(output_mp4) < 5000:
            _ensure_valid_mp4_fallback(ffmpeg_exe, image_paths, durations, full_audio_mp3, output_mp4, run_id)
    except Exception as exc:
        print(f"[VIDEO BUILD FALLBACK] {str(exc)[:140]}")
        _ensure_valid_mp4_fallback(ffmpeg_exe, image_paths, durations, full_audio_mp3, output_mp4, run_id)
    finally:
        unique_temps = set(image_paths) | set(clip_paths) | ({visual_track} if visual_track else set()) | {full_audio_mp3}
        for temp in unique_temps:
            if temp and temp != output_mp4 and os.path.exists(temp):
                try:
                    os.remove(temp)
                except OSError:
                    pass

    return output_mp4


def _remote_video_alive(url: str) -> bool:
    try:
        with httpx.Client(timeout=6.0, follow_redirects=True) as c:
            r = c.head(url)
            if r.status_code == 405:
                r = c.get(url, headers={"Range": "bytes=0-1"})
            return r.status_code in (200, 206)
    except Exception:
        return True  # network hiccup: cache ko ghalat dead na samjho


def _check_db_video(module: str, topic: str, language: str, gender: str) -> dict | None:
    cached = get_cached_video(module, topic, language, gender)
    if not cached:
        return None
    url = cached.get("videoUrl", "")
    if url.startswith("http://") or url.startswith("https://"):
        if not _remote_video_alive(url):
            print(f"[CACHE STALE] cloud file missing, regenerate hoga: {url}")
            return None
        cached["passThreshold"] = PASS_THRESHOLD
        if cached.get("quiz"):
            cached["quiz"] = _shuffle_quiz_items(
                [QuizQuestion(**q) if isinstance(q, dict) else q for q in cached["quiz"]]
            )
        return cached
    rel = url.lstrip("/")
    if rel.startswith("static/"):
        file_path = STATIC_DIR / rel[len("static/"):]
        if file_path.exists() and file_path.stat().st_size > 5000:
            cached["passThreshold"] = PASS_THRESHOLD
            if cached.get("quiz"):
                cached["quiz"] = _shuffle_quiz_items(
                    [QuizQuestion(**q) if isinstance(q, dict) else q for q in cached["quiz"]]
                )
            return cached
    return None


async def _resolve_video_url(output_mp4: str, video_filename: str) -> str:
    """Cloud upload ka poora intezar karta hai (pehle 10s timeout tha, jis se upload thread peeche
    chalta rehta tha, local file delete ho jati thi aur DB mein local URL 404 ho jata tha)."""
    local_url = f"/static/videos/{video_filename}"
    try:
        cloud_url = await asyncio.wait_for(
            asyncio.to_thread(upload_video_to_cloud, output_mp4, video_filename),
            timeout=240.0,
        )
        if cloud_url and cloud_url.startswith(("http://", "https://")):
            try:
                if os.path.exists(output_mp4):
                    os.remove(output_mp4)
            except OSError:
                pass
            return cloud_url
        print(f"[CLOUD UPLOAD FALLBACK] upload nahi hui, local file use hogi: {video_filename}")
    except Exception as exc:
        print(f"[CLOUD UPLOAD FALLBACK] {exc!r}")
    return local_url


async def _render_story_pipeline(
    topic_prompt: str,
    lang_key: str,
    gender_key: str,
    prefix: str,
    include_pages: bool,
    fresh_seed: str = "",
    outline: list[str] | None = None,
    outline_kind: str = "islamic",
) -> dict:
    run_id = uuid.uuid4().hex[:10]
    voice = VOICES[lang_key][gender_key]

    story_obj = await asyncio.to_thread(generate_story_scenes, topic_prompt, lang_key, fresh_seed, outline, outline_kind)
    narrations = [s.narration for s in story_obj.scenes]
    emotions = [_normalize_emotion(s.emotion, i) for i, s in enumerate(story_obj.scenes)]
    transcript = "\n".join(narrations)

    temp_audio = str(VIDEO_DIR / f"temp_{run_id}_narration.mp3")
    video_filename = f"{prefix}_{run_id}.mp4"
    output_mp4 = str(VIDEO_DIR / video_filename)
    semaphore = asyncio.Semaphore(1)

    tts_task = asyncio.create_task(
        generate_full_natural_audio(narrations, voice, temp_audio, lang_key, emotions=emotions, gender=gender_key)
    )
    img_tasks = [
        asyncio.create_task(
            generate_scene_image(
                semaphore,
                story_obj.main_character_appearance,
                scene.scene_action,
                i + 1,
                run_id,
                emotion=emotions[i],
            )
        )
        for i, scene in enumerate(story_obj.scenes)
    ]
    quiz_task = asyncio.to_thread(generate_quiz_from_transcript, story_obj.title, transcript, lang_key)

    (durations, _), scene_images, quiz_items = await asyncio.gather(
        tts_task,
        asyncio.gather(*img_tasks),
        quiz_task
    )

    await asyncio.to_thread(build_synced_mp4, scene_images, durations, temp_audio, output_mp4, run_id)
    final_video_url = await _resolve_video_url(output_mp4, video_filename)

    return {
        "storyId": run_id,
        "title": story_obj.title,
        "language": lang_key,
        "videoUrl": final_video_url,
        "transcript": transcript,
        "passThreshold": PASS_THRESHOLD,
        "pages": [{"emoji": "📖", "text": s.narration} for s in story_obj.scenes] if include_pages else [],
        "quiz": [q.model_dump() for q in quiz_items],
        "cached": False,
    }


async def create_story_video(topic: str, language: str = "en", gender: str = "female", regenerate: bool = False) -> dict:
    lang_key = "ur" if language == "ur" else "en"
    gender_key = gender.lower() if gender.lower() in ("male", "female") else "female"

    if not regenerate:
        existing = _check_db_video("brainbox", topic, lang_key, gender_key)
        if existing:
            print(f"[CACHE HIT] Serving saved video for: {topic}")
            return existing

    fresh_seed = uuid.uuid4().hex[:8] if regenerate else ""
    print(f"[BRAINBOX] Creating {'new ' if regenerate else ''}story: {topic} ({lang_key})")
    result = await _render_story_pipeline(topic, lang_key, gender_key, "story", include_pages=True, fresh_seed=fresh_seed)
    if result["storyId"] not in _CARD_RUNS:
        save_cached_video("brainbox", topic, lang_key, gender_key, result)
    print(f"[BRAINBOX] Ready -> {result['videoUrl']}")
    return result


async def create_falah_video(topic: str, category: str = "worship", language: str = "en", gender: str = "male", regenerate: bool = False) -> dict:
    lang_key = "ur" if language == "ur" else "en"
    gender_key = gender.lower() if gender.lower() in ("male", "female") else "male"

    head, points = _split_lesson_topic(topic)
    # lesson mode ka alag cache key: purani generic-kahani wali cached videos dobara serve na hon
    cache_topic = f"{head} [lesson]" if points else head

    if not regenerate:
        existing = _check_db_video("falah", cache_topic, lang_key, gender_key)
        if existing:
            print(f"[CACHE HIT] Serving saved Falah video for: {cache_topic}")
            return existing

    if points:
        prompt_topic = head
    elif lang_key == "ur":
        prompt_topic = (
            f"اسلامی بچوں کی سبق آموز کہانی ({category}): {head}۔ "
            "نوٹ: انبیاء کرام یا صحابہ کی تصویر کشی ہرگز نہ کی جائے، منظر کشی میں صرف مساجد، قدرتی مناظر، اسلامی فنِ تعمیر اور سیکھتے ہوئے بچے دکھائے جائیں۔"
        )
    else:
        prompt_topic = (
            f"Islamic children's educational story ({category}): {head}. "
            "Important visual rule: never depict Prophets or companions; scene_action must only show peaceful mosques, Islamic architecture, nature, books, or Muslim children learning."
        )

    fresh_seed = uuid.uuid4().hex[:8] if regenerate else ""
    print(f"[FALAH] Creating {'new ' if regenerate else ''}{'lesson' if points else 'story'}: {head} ({lang_key}, {len(points)} points)")
    result = await _render_story_pipeline(
        prompt_topic, lang_key, gender_key, "falah", include_pages=False, fresh_seed=fresh_seed, outline=points or None
    )
    if result["storyId"] not in _CARD_RUNS:
        save_cached_video("falah", cache_topic, lang_key, gender_key, result)
    print(f"[FALAH] Ready -> {result['videoUrl']}")
    return result


async def create_task_video(topic: str, task_title: str = "", language: str = "en", gender: str = "female", regenerate: bool = False) -> dict:
    lang_key = "ur" if language == "ur" else "en"
    gender_key = gender.lower() if gender.lower() in ("male", "female") else "female"

    head, points = _split_lesson_topic(topic)
    if points:
        # Task Town lesson mode: steps ko hi script banao; alag cache key taake purani generic videos serve na hon
        cache_topic = f"{task_title or head} [lesson]"
    else:
        cache_topic = f"{task_title} - {topic}".strip(" -") if task_title else topic

    if not regenerate:
        existing = _check_db_video("tasktown", cache_topic, lang_key, gender_key)
        if existing:
            print(f"[CACHE HIT] Serving saved Task Town video for: {cache_topic}")
            return existing

    if points:
        task_prompt = head
    elif lang_key == "ur":
        task_prompt = (
            f"بچوں کے عملی کام اور ٹاسک گائیڈ ({task_title or 'عملی سرگرمی'}): {topic}۔ "
            "بچوں کو آسان، دلچسپ اور قدم بہ قدم رہنمائی کے ساتھ سمجھاؤ۔"
        )
    else:
        task_prompt = (
            f"Practical kids activity and task guide ({task_title or 'Hands-on Task'}): {topic}. "
            "Guide children step by step in an engaging, clear, and age-appropriate way."
        )

    fresh_seed = uuid.uuid4().hex[:8] if regenerate else ""
    print(f"[TASKTOWN] Creating {'new ' if regenerate else ''}{'lesson' if points else 'guide'} video: {cache_topic} ({lang_key}, {len(points)} steps)")
    result = await _render_story_pipeline(
        task_prompt, lang_key, gender_key, "task", include_pages=True, fresh_seed=fresh_seed,
        outline=points or None, outline_kind="task",
    )
    if result["storyId"] not in _CARD_RUNS:
        save_cached_video("tasktown", cache_topic, lang_key, gender_key, result)
    print(f"[TASKTOWN] Ready -> {result['videoUrl']}")
    return result