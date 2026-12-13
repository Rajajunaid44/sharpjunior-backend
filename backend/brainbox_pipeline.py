import asyncio
import base64
import json
import os
import random
import subprocess
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Optional
from PIL import Image, ImageDraw
import requests

from config import STATIC_DIR, VIDEO_DIR, PASS_THRESHOLD
from database import get_cached_video, save_cached_video, upload_video_to_cloud
from video_engine import (
    VOICES,
    generate_full_natural_audio,
    generate_quiz_from_transcript,
    generate_story_scenes,
)


def make_safe_card(
    scene_index: int,
    title: str = "Story Scene",
    caption: str = "",
    size: tuple[int, int] = (1280, 720),
) -> bytes:
    w, h = size
    palettes = [
        ((29, 78, 216), (96, 165, 250), (254, 240, 138)),
        ((15, 118, 110), (45, 212, 191), (255, 255, 255)),
        ((180, 83, 9), (251, 191, 36), (255, 251, 235)),
        ((109, 40, 217), (192, 132, 252), (255, 255, 255)),
    ]
    c1, c2, accent = palettes[scene_index % len(palettes)]
    img = Image.new("RGB", (w, h), c1)
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(h - 1, 1)
        r = int(c1[0] * (1 - t) + c2[0] * t)
        g = int(c1[1] * (1 - t) + c2[1] * t)
        b = int(c1[2] * (1 - t) + c2[2] * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b))
    draw.ellipse([w - 280, -90, w + 90, 280], fill=accent)
    draw.rounded_rectangle([64, 64, w - 64, h - 64], radius=32, outline=accent, width=4)
    draw.text((104, 118), f"Scene {scene_index + 1}", fill=accent)
    draw.text((104, 172), title[:75], fill=(255, 255, 255))
    if caption:
        draw.text((104, 240), caption[:95], fill=(241, 245, 249))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def normalize_to_jpeg(raw_bytes: bytes, size: tuple[int, int] = (1280, 720)) -> bytes:
    img = Image.open(BytesIO(raw_bytes)).convert("RGB")
    img = img.resize(size, Image.Resampling.LANCZOS)
    out = BytesIO()
    img.save(out, format="JPEG", quality=92, optimize=True)
    return out.getvalue()


def generate_cf_image(
    prompt: str,
    account_id: str,
    api_token: str,
    model: str = "@cf/black-forest-labs/flux-1-schnell",
    max_retries: int = 4,
    base_delay: float = 2.5,
) -> bytes:
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload = {"prompt": prompt, "steps": 4}

    for attempt in range(max_retries + 1):
        resp = requests.post(url, headers=headers, json=payload, timeout=75)
        if resp.status_code == 200:
            ctype = resp.headers.get("Content-Type", "")
            if "image" in ctype:
                return normalize_to_jpeg(resp.content)
            data = resp.json()
            b64 = data.get("result", {}).get("image")
            if b64:
                return normalize_to_jpeg(base64.b64decode(b64))
            raise RuntimeError("Cloudflare 200 without image payload")

        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                wait_s = float(retry_after) + random.uniform(0.3, 1.0)
            else:
                wait_s = (base_delay * (2 ** attempt)) + random.uniform(0.4, 1.5)
            print(f"[CF IMAGE 429] attempt={attempt + 1}/{max_retries + 1} sleep={wait_s:.2f}s")
            if attempt < max_retries:
                time.sleep(wait_s)
                continue

        raise RuntimeError(f"Cloudflare image failed status={resp.status_code}: {resp.text[:200]}")

    raise RuntimeError("Cloudflare retries exhausted")


def generate_hf_image(
    prompt: str,
    hf_token: str,
    model: str = "black-forest-labs/FLUX.1-schnell",
    timeout: float = 45.0,
) -> bytes:
    url = f"https://router.huggingface.co/hf-inference/models/{model}"
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json",
    }
    resp = requests.post(url, headers=headers, json={"inputs": prompt}, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"HF failed status={resp.status_code}: {resp.text[:200]}")
    if "image" not in resp.headers.get("Content-Type", ""):
        raise RuntimeError("HF returned non-image response")
    return normalize_to_jpeg(resp.content)


def generate_scene_image_files(
    scenes: list[dict[str, str]],
    char_appearance: str,
    title: str,
    run_id: str,
    scene_gap_seconds: float = 1.6,
    cf_enabled: bool = True,
    hf_enabled: bool = False,
) -> list[str]:
    Path(VIDEO_DIR).mkdir(parents=True, exist_ok=True)
    cf_account = os.getenv("CF_ACCOUNT_ID", "").strip()
    cf_token = os.getenv("CF_API_TOKEN", "").strip()
    hf_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_TOKEN") or "").strip()
    image_paths: list[str] = []

    for idx, scene in enumerate(scenes):
        if idx > 0 and scene_gap_seconds > 0:
            time.sleep(scene_gap_seconds)

        action = scene.get("scene_action") or scene.get("image_prompt") or f"{title} scene {idx + 1}"
        emotion = scene.get("emotion") or "excited"
        caption = scene.get("narration") or ""
        prompt = (
            f"creative kids short-video frame, {char_appearance}, {action}, "
            f"expressive {emotion} mood, lively framing, no text, no captions, no watermark"
        )
        img_bytes: Optional[bytes] = None

        if cf_enabled and cf_account and cf_token:
            try:
                img_bytes = generate_cf_image(prompt=prompt, account_id=cf_account, api_token=cf_token)
            except Exception as exc:
                print(f"[CF IMAGE ERR] Scene {idx + 1}: {exc}")

        if img_bytes is None and hf_enabled and hf_token:
            try:
                img_bytes = generate_hf_image(prompt=prompt, hf_token=hf_token)
            except Exception as exc:
                print(f"[HF IMAGE EXC] Scene {idx + 1}: {exc}")

        if img_bytes is None:
            img_bytes = make_safe_card(scene_index=idx, title=title, caption=caption)
            print(f"[SAFE FALLBACK] Generated lively card for scene {idx + 1}")

        out_path = str(Path(VIDEO_DIR) / f"temp_{run_id}_scene_{idx + 1}.jpg")
        Path(out_path).write_bytes(img_bytes)
        image_paths.append(out_path)

    return image_paths


def render_video_with_audio(
    image_paths: list[str],
    durations: list[float],
    audio_mp3: str,
    output_mp4: str,
    fps: int = 24,
) -> str:
    Path(output_mp4).parent.mkdir(parents=True, exist_ok=True)
    concat_txt = Path(output_mp4).with_suffix(".concat.txt")
    lines = []
    for idx, img_p in enumerate(image_paths):
        dur = max(durations[idx] if idx < len(durations) else 3.0, 1.0)
        lines.append(f"file '{Path(img_p).resolve().as_posix()}'")
        lines.append(f"duration {dur:.2f}")
    if image_paths:
        lines.append(f"file '{Path(image_paths[-1]).resolve().as_posix()}'")
    concat_txt.write_text("\n".join(lines), encoding="utf-8")

    silent_mp4 = str(Path(output_mp4).with_suffix(".silent.mp4"))
    cmd_video = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_txt),
        "-vf",
        f"scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,fps={fps},format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        silent_mp4,
    ]
    proc_v = subprocess.run(cmd_video, capture_output=True, text=True)
    if proc_v.returncode != 0:
        raise RuntimeError(f"FFmpeg video build failed: {proc_v.stderr[-300:]}")

    if os.path.exists(audio_mp3) and os.path.getsize(audio_mp3) > 200:
        cmd_mux = [
            "ffmpeg",
            "-y",
            "-i",
            silent_mp4,
            "-i",
            audio_mp3,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-shortest",
            output_mp4,
        ]
        proc_m = subprocess.run(cmd_mux, capture_output=True, text=True)
        if proc_m.returncode == 0 and os.path.exists(output_mp4):
            for temp_f in [silent_mp4, str(concat_txt), *image_paths, audio_mp3]:
                if temp_f and os.path.exists(temp_f):
                    try:
                        os.remove(temp_f)
                    except OSError:
                        pass
            return output_mp4

    os.replace(silent_mp4, output_mp4)
    for temp_f in [str(concat_txt), *image_paths, audio_mp3]:
        if temp_f and os.path.exists(temp_f):
            try:
                os.remove(temp_f)
            except OSError:
                pass
    return output_mp4


async def run_brainbox_pipeline_async(
    topic: str,
    language: str = "ur",
    gender: str = "female",
    regenerate: bool = False,
    module: str = "brainbox",
    prefix: str = "story",
    include_pages: bool = True,
    cf_enabled: bool = True,
    hf_enabled: bool = False,
) -> dict[str, Any]:
    lang_key = "ur" if language == "ur" else "en"
    gender_key = gender.lower() if gender.lower() in ("male", "female") else "female"

    if not regenerate:
        cached = get_cached_video(module, topic, lang_key, gender_key)
        if cached:
            cached["passThreshold"] = PASS_THRESHOLD
            cached["cached"] = True
            return cached

    run_id = f"{int(time.time())}_{random.randint(1000, 9999)}"
    fresh_seed = run_id if regenerate else ""
    story_obj = await asyncio.to_thread(generate_story_scenes, topic, lang_key, fresh_seed)

    scene_dicts = [
        {
            "narration": s.narration,
            "scene_action": s.scene_action,
            "emotion": s.emotion,
        }
        for s in story_obj.scenes
    ]
    narrations = [d["narration"] for d in scene_dicts]
    emotions = [d["emotion"] for d in scene_dicts]
    transcript = "\n".join(narrations)

    audio_mp3 = str(Path(VIDEO_DIR) / f"temp_{run_id}_audio.mp3")
    video_filename = f"{prefix}_{run_id}.mp4"
    output_mp4 = str(Path(VIDEO_DIR) / video_filename)
    voice = VOICES[lang_key][gender_key]

    tts_task = asyncio.create_task(
        generate_full_natural_audio(narrations, voice, audio_mp3, lang_key, emotions=emotions)
    )
    img_task = asyncio.to_thread(
        generate_scene_image_files,
        scene_dicts,
        story_obj.main_character_appearance,
        story_obj.title,
        run_id,
        1.6,
        cf_enabled,
        hf_enabled,
    )
    quiz_task = asyncio.to_thread(generate_quiz_from_transcript, story_obj.title, transcript, lang_key)

    (durations, _), image_paths, quiz_items = await asyncio.gather(tts_task, img_task, quiz_task)
    await asyncio.to_thread(render_video_with_audio, image_paths, durations, audio_mp3, output_mp4)

    video_url = f"/static/videos/{video_filename}"
    try:
        cloud_url = upload_video_to_cloud(output_mp4, video_filename)
        if cloud_url:
            video_url = cloud_url
    except Exception as exc:
        print(f"[CLOUD UPLOAD SKIP] {exc}")

    result = {
        "storyId": run_id,
        "title": story_obj.title,
        "language": lang_key,
        "videoUrl": video_url,
        "transcript": transcript,
        "passThreshold": PASS_THRESHOLD,
        "pages": [{"emoji": "", "text": s.narration} for s in story_obj.scenes] if include_pages else [],
        "quiz": [q.model_dump() for q in quiz_items],
        "cached": False,
    }
    save_cached_video(module, topic, lang_key, gender_key, result)
    return result


def run_brainbox_pipeline(
    topic: str,
    language: str = "ur",
    gender: str = "female",
    regenerate: bool = False,
    module: str = "brainbox",
    prefix: str = "story",
    include_pages: bool = True,
    cf_enabled: bool = True,
    hf_enabled: bool = False,
) -> dict[str, Any]:
    return asyncio.run(
        run_brainbox_pipeline_async(
            topic=topic,
            language=language,
            gender=gender,
            regenerate=regenerate,
            module=module,
            prefix=prefix,
            include_pages=include_pages,
            cf_enabled=cf_enabled,
            hf_enabled=hf_enabled,
        )
    )


if __name__ == "__main__":
    out = run_brainbox_pipeline(topic="ایماندار دکاندار", language="ur", regenerate=True)
    print(json.dumps(out, ensure_ascii=False, indent=2))