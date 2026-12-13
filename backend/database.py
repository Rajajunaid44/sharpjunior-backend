from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import httpx
from config import SUPABASE_URL, SUPABASE_KEY, SUPABASE_BUCKET

DATA_DIR = Path(os.getenv("DATA_DIR") or Path(__file__).resolve().parent)
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "sharp_junior.db"
USE_SUPABASE = bool(SUPABASE_URL and SUPABASE_KEY)

DEFAULT_UNLOCKED_BRAINBOX = {
    "kind": ["The sharing tree", "بانٹنے والا درخت"],
    "honest": ["The honest shopkeeper", "ایماندار دکاندار"],
    "brave": ["Standing up to a bully", "دھونس کے سامنے ڈٹ جانا"],
    "discover": ["Why is the sky blue?", "آسمان نیلا کیوں ہے؟"],
    "health": ["Staying safe online", "انٹرنیٹ پر محفوظ رہنا"],
    "nature": ["Save every drop of water", "پانی کا ہر قطرہ بچاؤ"],
}

DEFAULT_UNLOCKED_FALAH = ["pillars", "surahs", "elephant", "iman"]


def _sb_headers(prefer: str | None = None, content_type: str = "application/json") -> dict:
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": content_type,
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db() -> None:
    if USE_SUPABASE:
        try:
            with httpx.Client(timeout=15.0) as client:
                res = client.get(
                    f"{SUPABASE_URL}/rest/v1/app_state?id=eq.1&select=id",
                    headers=_sb_headers(),
                )
                if res.status_code == 200 and not res.json():
                    client.post(
                        f"{SUPABASE_URL}/rest/v1/app_state",
                        headers=_sb_headers("return=minimal"),
                        json={
                            "id": 1,
                            "name": "Junior Learner",
                            "stars": 25,
                            "parent_email": "",
                            "parent_verified": False,
                            "pin_hash": None,
                            "require_approval": True,
                            "unlocked_brainbox": DEFAULT_UNLOCKED_BRAINBOX,
                            "unlocked_falah": DEFAULT_UNLOCKED_FALAH,
                        },
                    )
            return
        except Exception as exc:
            print(f"[SUPABASE INIT WARNING] {exc}")

    with _conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS videos_cache (
                cache_key TEXT PRIMARY KEY,
                module TEXT NOT NULL,
                topic TEXT NOT NULL,
                language TEXT NOT NULL,
                gender TEXT NOT NULL,
                story_id TEXT NOT NULL,
                title TEXT NOT NULL,
                video_url TEXT NOT NULL,
                transcript TEXT NOT NULL,
                pages_json TEXT NOT NULL,
                quiz_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS app_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                name TEXT NOT NULL,
                stars INTEGER NOT NULL,
                parent_email TEXT NOT NULL,
                parent_verified INTEGER NOT NULL,
                pin_hash TEXT,
                require_approval INTEGER NOT NULL,
                unlocked_brainbox_json TEXT NOT NULL,
                unlocked_falah_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS submissions (
                id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                title TEXT NOT NULL,
                reward INTEGER NOT NULL,
                seconds INTEGER NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS activity_log (
                id TEXT PRIMARY KEY,
                module TEXT NOT NULL,
                topic_id TEXT NOT NULL,
                topic_title TEXT NOT NULL,
                right_count INTEGER NOT NULL,
                total_count INTEGER NOT NULL,
                seconds INTEGER NOT NULL,
                replay INTEGER NOT NULL,
                at TEXT NOT NULL
            );
            """
        )
        cur = conn.execute("SELECT id FROM app_state WHERE id = 1").fetchone()
        if not cur:
            conn.execute(
                """
                INSERT INTO app_state (
                    id, name, stars, parent_email, parent_verified,
                    pin_hash, require_approval, unlocked_brainbox_json, unlocked_falah_json
                ) VALUES (1, ?, ?, '', 0, NULL, 1, ?, ?)
                """,
                (
                    "Junior Learner",
                    25,
                    json.dumps(DEFAULT_UNLOCKED_BRAINBOX, ensure_ascii=False),
                    json.dumps(DEFAULT_UNLOCKED_FALAH, ensure_ascii=False),
                ),
            )


def upload_video_to_cloud(local_mp4_path: str, filename: str) -> str:
    """Upload mp4 to Supabase Storage. Returns public URL on success, else local /static URL.
    NOTE: local file ko yahan delete nahi karte; caller upload confirm hone ke baad delete karta hai."""
    local_url = f"/static/videos/{filename}"
    if not os.path.exists(local_mp4_path) or not USE_SUPABASE:
        return local_url

    upload_url = f"{SUPABASE_URL}/storage/v1/object/{SUPABASE_BUCKET}/{filename}"
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "video/mp4",
        "x-upsert": "true",
    }
    last_err = ""
    for attempt in (1, 2):
        try:
            with open(local_mp4_path, "rb") as f:
                video_bytes = f.read()
            with httpx.Client(timeout=httpx.Timeout(180.0, connect=15.0)) as client:
                resp = client.post(upload_url, headers=headers, content=video_bytes)
            if resp.status_code in (200, 201):
                public = f"{SUPABASE_URL}/storage/v1/object/public/{SUPABASE_BUCKET}/{filename}"
                print(f"[SUPABASE STORAGE OK] {filename} ({len(video_bytes)//1024} KB)")
                return public
            last_err = f"{resp.status_code}: {resp.text[:200]}"
            print(f"[SUPABASE STORAGE ERROR] attempt {attempt} -> {last_err}")
            if resp.status_code in (400, 401, 403, 404):
                break  # bucket missing / key galat: retry se fayda nahi
        except Exception as exc:
            last_err = repr(exc)
            print(f"[SUPABASE STORAGE EXC] attempt {attempt} -> {last_err}")
    return local_url


def make_video_key(module: str, topic: str, language: str, gender: str) -> str:
    return f"{module.strip().lower()}|{topic.strip().lower()}|{language.strip().lower()}|{gender.strip().lower()}"


def get_cached_video(module: str, topic: str, language: str, gender: str) -> dict | None:
    key = make_video_key(module, topic, language, gender)

    if USE_SUPABASE:
        try:
            with httpx.Client(timeout=15.0) as client:
                res = client.get(
                    f"{SUPABASE_URL}/rest/v1/videos_cache",
                    params={"cache_key": f"eq.{key}", "select": "*"},
                    headers=_sb_headers(),
                )
                if res.status_code == 200 and res.json():
                    row = res.json()[0]
                    return {
                        "storyId": row["story_id"],
                        "title": row["title"],
                        "language": row["language"],
                        "videoUrl": row["video_url"],
                        "transcript": row["transcript"],
                        "pages": row.get("pages") or [],
                        "quiz": row.get("quiz") or [],
                        "cached": True,
                    }
        except Exception as exc:
            print(f"[SUPABASE CACHE READ EXC] {exc}")
        return None

    with _conn() as conn:
        row = conn.execute("SELECT * FROM videos_cache WHERE cache_key = ?", (key,)).fetchone()
    if not row:
        return None
    return {
        "storyId": row["story_id"],
        "title": row["title"],
        "language": row["language"],
        "videoUrl": row["video_url"],
        "transcript": row["transcript"],
        "pages": json.loads(row["pages_json"]),
        "quiz": json.loads(row["quiz_json"]),
        "cached": True,
    }


def save_cached_video(module: str, topic: str, language: str, gender: str, payload: dict) -> None:
    key = make_video_key(module, topic, language, gender)
    now = datetime.now(timezone.utc).isoformat()

    if USE_SUPABASE:
        try:
            with httpx.Client(timeout=15.0) as client:
                res = client.post(
                    f"{SUPABASE_URL}/rest/v1/videos_cache?on_conflict=cache_key",
                    headers=_sb_headers("resolution=merge-duplicates,return=minimal"),
                    json={
                        "cache_key": key,
                        "module": module,
                        "topic": topic,
                        "language": language,
                        "gender": gender,
                        "story_id": payload["storyId"],
                        "title": payload["title"],
                        "video_url": payload["videoUrl"],
                        "transcript": payload["transcript"],
                        "pages": payload.get("pages", []),
                        "quiz": payload.get("quiz", []),
                        "created_at": now,
                    },
                )
                if res.status_code not in (200, 201, 204):
                    print(f"[SUPABASE CACHE SAVE ERROR] {res.status_code}: {res.text[:250]}")
                else:
                    print(f"[SUPABASE CACHE SAVED] key={key} storyId={payload['storyId']}")
        except Exception as exc:
            print(f"[SUPABASE CACHE SAVE EXC] {exc}")
        return

    try:
        with _conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO videos_cache (
                    cache_key, module, topic, language, gender,
                    story_id, title, video_url, transcript, pages_json, quiz_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    module,
                    topic,
                    language,
                    gender,
                    payload["storyId"],
                    payload["title"],
                    payload["videoUrl"],
                    payload["transcript"],
                    json.dumps(payload.get("pages", []), ensure_ascii=False),
                    json.dumps(payload.get("quiz", []), ensure_ascii=False),
                    now,
                ),
            )
        print(f"[SQLITE CACHE SAVED] key={key} storyId={payload['storyId']}")
    except Exception as exc:
        print(f"[SQLITE CACHE SAVE EXC] {exc}")


def read_state() -> dict:
    if USE_SUPABASE:
        try:
            with httpx.Client(timeout=15.0) as client:
                res = client.get(
                    f"{SUPABASE_URL}/rest/v1/app_state?id=eq.1&select=*",
                    headers=_sb_headers(),
                )
                if res.status_code == 200 and res.json():
                    row = res.json()[0]
                    return {
                        "name": row.get("name", "Junior Learner"),
                        "stars": row.get("stars", 25),
                        "parentEmail": row.get("parent_email", ""),
                        "parentVerified": bool(row.get("parent_verified", False)),
                        "pinHash": row.get("pin_hash"),
                        "requireApproval": bool(row.get("require_approval", True)),
                        "unlockedTopics": row.get("unlocked_brainbox") or DEFAULT_UNLOCKED_BRAINBOX,
                        "unlockedFalahTopics": row.get("unlocked_falah") or DEFAULT_UNLOCKED_FALAH,
                    }
        except Exception as exc:
            print(f"[SUPABASE STATE READ EXC] {exc}")

    with _conn() as conn:
        row = conn.execute("SELECT * FROM app_state WHERE id = 1").fetchone()
    return {
        "name": row["name"],
        "stars": row["stars"],
        "parentEmail": row["parent_email"],
        "parentVerified": bool(row["parent_verified"]),
        "pinHash": row["pin_hash"],
        "requireApproval": bool(row["require_approval"]),
        "unlockedTopics": json.loads(row["unlocked_brainbox_json"]),
        "unlockedFalahTopics": json.loads(row["unlocked_falah_json"]),
    }


def update_state(**fields) -> None:
    if USE_SUPABASE:
        mapping = {
            "stars": "stars",
            "parentEmail": "parent_email",
            "parentVerified": "parent_verified",
            "pinHash": "pin_hash",
            "requireApproval": "require_approval",
            "unlockedTopics": "unlocked_brainbox",
            "unlockedFalahTopics": "unlocked_falah",
        }
        body = {mapping[k]: v for k, v in fields.items() if k in mapping}
        if not body:
            return
        try:
            with httpx.Client(timeout=15.0) as client:
                res = client.patch(
                    f"{SUPABASE_URL}/rest/v1/app_state?id=eq.1",
                    headers=_sb_headers("return=minimal"),
                    json=body,
                )
                if res.status_code not in (200, 201, 204):
                    print(f"[SUPABASE STATE UPDATE ERROR] {res.status_code}: {res.text[:200]}")
        except Exception as exc:
            print(f"[SUPABASE STATE UPDATE EXC] {exc}")
        return

    mapping = {
        "stars": "stars",
        "parentEmail": "parent_email",
        "parentVerified": "parent_verified",
        "pinHash": "pin_hash",
        "requireApproval": "require_approval",
        "unlockedTopics": "unlocked_brainbox_json",
        "unlockedFalahTopics": "unlocked_falah_json",
    }
    sets = []
    vals = []
    for k, v in fields.items():
        col = mapping.get(k)
        if not col:
            continue
        if isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False)
        elif isinstance(v, bool):
            v = int(v)
        sets.append(f"{col} = ?")
        vals.append(v)
    if not sets:
        return
    with _conn() as conn:
        conn.execute(f"UPDATE app_state SET {', '.join(sets)} WHERE id = 1", vals)


def insert_activity_row(record: dict) -> None:
    if USE_SUPABASE:
        try:
            with httpx.Client(timeout=15.0) as client:
                client.post(
                    f"{SUPABASE_URL}/rest/v1/activity_log",
                    headers=_sb_headers("return=minimal"),
                    json={
                        "id": record["id"],
                        "module": record["module"],
                        "topic_id": str(record["topicId"]),
                        "topic_title": str(record["topicTitle"]),
                        "right_count": int(record["right"]),
                        "total_count": int(record["total"]),
                        "seconds": int(record["seconds"]),
                        "replay": bool(record["replay"]),
                        "at": record["at"],
                    },
                )
        except Exception as exc:
            print(f"[SUPABASE ACTIVITY INSERT EXC] {exc}")
        return

    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO activity_log (id, module, topic_id, topic_title, right_count, total_count, seconds, replay, at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["id"],
                record["module"],
                str(record["topicId"]),
                str(record["topicTitle"]),
                int(record["right"]),
                int(record["total"]),
                int(record["seconds"]),
                int(bool(record["replay"])),
                record["at"],
            ),
        )


def fetch_activity_rows() -> list[dict]:
    if USE_SUPABASE:
        try:
            with httpx.Client(timeout=15.0) as client:
                res = client.get(
                    f"{SUPABASE_URL}/rest/v1/activity_log?select=*&order=at.desc&limit=500",
                    headers=_sb_headers(),
                )
                if res.status_code == 200:
                    return [
                        {
                            "id": r["id"],
                            "module": r["module"],
                            "topicId": r["topic_id"],
                            "topicTitle": r["topic_title"],
                            "right": r["right_count"],
                            "total": r["total_count"],
                            "seconds": r["seconds"],
                            "replay": bool(r["replay"]),
                            "at": r["at"],
                        }
                        for r in res.json()
                    ]
        except Exception as exc:
            print(f"[SUPABASE ACTIVITY FETCH EXC] {exc}")
        return []

    with _conn() as conn:
        rows = conn.execute("SELECT * FROM activity_log ORDER BY at DESC LIMIT 500").fetchall()
    return [
        {
            "id": r["id"],
            "module": r["module"],
            "topicId": r["topic_id"],
            "topicTitle": r["topic_title"],
            "right": r["right_count"],
            "total": r["total_count"],
            "seconds": r["seconds"],
            "replay": bool(r["replay"]),
            "at": r["at"],
        }
        for r in rows
    ]


def insert_submission_row(sub: dict) -> None:
    if USE_SUPABASE:
        try:
            with httpx.Client(timeout=15.0) as client:
                client.post(
                    f"{SUPABASE_URL}/rest/v1/submissions",
                    headers=_sb_headers("return=minimal"),
                    json={
                        "id": sub["id"],
                        "task_id": sub["taskId"],
                        "title": sub["title"],
                        "reward": int(sub["reward"]),
                        "seconds": int(sub["seconds"]),
                        "status": sub["status"],
                        "created_at": sub["createdAt"],
                    },
                )
        except Exception as exc:
            print(f"[SUPABASE SUBMISSION INSERT EXC] {exc}")
        return

    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO submissions (id, task_id, title, reward, seconds, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sub["id"],
                sub["taskId"],
                sub["title"],
                int(sub["reward"]),
                int(sub["seconds"]),
                sub["status"],
                sub["createdAt"],
            ),
        )


def fetch_submission_rows() -> list[dict]:
    if USE_SUPABASE:
        try:
            with httpx.Client(timeout=15.0) as client:
                res = client.get(
                    f"{SUPABASE_URL}/rest/v1/submissions?select=*&order=created_at.desc&limit=300",
                    headers=_sb_headers(),
                )
                if res.status_code == 200:
                    return [
                        {
                            "id": r["id"],
                            "taskId": r["task_id"],
                            "title": r["title"],
                            "reward": r["reward"],
                            "seconds": r["seconds"],
                            "status": r["status"],
                            "createdAt": r["created_at"],
                        }
                        for r in res.json()
                    ]
        except Exception as exc:
            print(f"[SUPABASE SUBMISSION FETCH EXC] {exc}")
        return []

    with _conn() as conn:
        rows = conn.execute("SELECT * FROM submissions ORDER BY created_at DESC LIMIT 300").fetchall()
    return [
        {
            "id": r["id"],
            "taskId": r["task_id"],
            "title": r["title"],
            "reward": r["reward"],
            "seconds": r["seconds"],
            "status": r["status"],
            "createdAt": r["created_at"],
        }
        for r in rows
    ]


def update_submission_decision(sub_id: str, new_status: str) -> dict | None:
    if USE_SUPABASE:
        try:
            with httpx.Client(timeout=15.0) as client:
                res = client.patch(
                    f"{SUPABASE_URL}/rest/v1/submissions?id=eq.{sub_id}&status=eq.pending",
                    headers=_sb_headers("return=representation"),
                    json={"status": new_status},
                )
                if res.status_code == 200 and res.json():
                    r = res.json()[0]
                    return {
                        "id": r["id"],
                        "taskId": r["task_id"],
                        "title": r["title"],
                        "reward": r["reward"],
                        "seconds": r["seconds"],
                        "status": r["status"],
                        "createdAt": r["created_at"],
                    }
        except Exception as exc:
            print(f"[SUPABASE SUBMISSION UPDATE EXC] {exc}")
        return None

    with _conn() as conn:
        row = conn.execute("SELECT * FROM submissions WHERE id = ? AND status = 'pending'", (sub_id,)).fetchone()
        if not row:
            return None
        conn.execute("UPDATE submissions SET status = ? WHERE id = ?", (new_status, sub_id))

    return {
        "id": row["id"],
        "taskId": row["task_id"],
        "title": row["title"],
        "reward": row["reward"],
        "seconds": row["seconds"],
        "status": new_status,
        "createdAt": row["created_at"],
    }


init_db()