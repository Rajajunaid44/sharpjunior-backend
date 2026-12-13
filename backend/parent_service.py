from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import json
import os
from pathlib import Path
import random
import smtplib
import httpx


def _load_env_if_present() -> None:
    for env_path in (
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ):
        if env_path.exists():
            try:
                for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    key = k.strip()
                    val = v.strip().strip('"').strip("'")
                    if key and val:
                        os.environ[key] = val
            except Exception:
                pass


_load_env_if_present()

_DATA_DIR = Path(os.environ.get("DATA_DIR") or Path(__file__).resolve().parent)
_DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE = _DATA_DIR / "parent_store.json"

DEFAULT_STATE = {
    "stars": 0,
    "parentEmail": "",
    "parentVerified": False,
    "pinHash": "",
    "requireApproval": True,
    "otp": None,
    "unlockedTopics": {},
    "activity": [],
    "submissions": [],
}


def _load_state() -> dict:
    if not DATA_FILE.exists():
        return json.loads(json.dumps(DEFAULT_STATE))
    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        merged = json.loads(json.dumps(DEFAULT_STATE))
        merged.update(data if isinstance(data, dict) else {})
        return merged
    except Exception:
        return json.loads(json.dumps(DEFAULT_STATE))


def _save_state(state: dict) -> None:
    DATA_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _is_valid_email(email: str) -> bool:
    clean = str(email or "").strip().lower()
    if "@" not in clean or " " in clean:
        return False
    local, domain = clean.rsplit("@", 1)
    if not local or "." not in domain:
        return False
    tld = domain.rsplit(".", 1)[-1]
    return len(tld) >= 2


def _deliver_otp_email(to_email: str, code: str) -> tuple[bool, str]:
    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    resend_from = os.environ.get("RESEND_FROM", "onboarding@resend.dev").strip()
    if resend_key:
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(
                    "https://api.resend.com/emails",
                    headers={
                        "Authorization": f"Bearer {resend_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "from": resend_from,
                        "to": [to_email],
                        "subject": "Sharp Junior Parent Verification Code",
                        "text": f"Your Sharp Junior parent verification OTP is: {code}\nValid for 10 minutes.",
                    },
                )
            if resp.status_code in (200, 201):
                return True, "email"
            return False, f"Resend error ({resp.status_code}): {resp.text[:120]}"
        except Exception as exc:
            return False, f"Resend exception: {exc}"

    smtp_host = os.environ.get("SMTP_HOST", "").strip()
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))
    smtp_user = (os.environ.get("SMTP_USER") or os.environ.get("SMTP_EMAIL") or "").strip()
    smtp_pass = (os.environ.get("SMTP_PASS") or os.environ.get("SMTP_PASSWORD") or "").strip()
    smtp_from = (os.environ.get("SMTP_FROM") or smtp_user).strip()

    if smtp_host and smtp_user and smtp_pass:
        msg = EmailMessage()
        msg["Subject"] = "Sharp Junior Parent Verification Code"
        msg["From"] = smtp_from or smtp_user
        msg["To"] = to_email
        msg.set_content(f"Your Sharp Junior parent verification OTP is: {code}\nValid for 10 minutes.")
        try:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
                server.starttls()
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
            return True, "smtp"
        except Exception as exc:
            return False, f"SMTP error: {exc}"

    return False, "No email provider configured (set SMTP_HOST, SMTP_EMAIL, SMTP_PASSWORD or RESEND_API_KEY in .env)"


def get_profile() -> dict:
    st = _load_state()
    return {
        "stars": st["stars"],
        "parentEmail": st["parentEmail"],
        "parentVerified": st["parentVerified"],
        "unlockedTopics": st["unlockedTopics"],
    }


def add_stars(amount: int) -> int:
    st = _load_state()
    if not st.get("parentVerified") or not _is_valid_email(st.get("parentEmail", "")):
        return int(st.get("stars", 0))
    st["stars"] = max(0, int(st.get("stars", 0)) + int(amount))
    _save_state(st)
    return st["stars"]


def log_activity(entry: dict) -> dict:
    st = _load_state()
    row = {**entry, "at": entry.get("at") or datetime.now(timezone.utc).isoformat()}
    st["activity"] = [row, *st.get("activity", [])][:500]
    _save_state(st)
    return row


def get_activity() -> list:
    return _load_state().get("activity", [])


def unlock_topic(category_id: str, next_topic: str) -> list:
    st = _load_state()
    unlocked = st.setdefault("unlockedTopics", {})
    cat_list = unlocked.setdefault(category_id, [])
    if next_topic not in cat_list:
        cat_list.append(next_topic)
    _save_state(st)
    return cat_list


def send_parent_otp(email: str) -> dict:
    clean_email = str(email or "").strip().lower()
    if not _is_valid_email(clean_email):
        raise ValueError("Valid email address is required")

    code = f"{random.randint(100000, 999999)}"
    expires_at = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()

    st = _load_state()
    st["otp"] = {"email": clean_email, "code": code, "expiresAt": expires_at}
    _save_state(st)

    sent, info = _deliver_otp_email(clean_email, code)
    print(f"[PARENT OTP] email={clean_email} code={code} sent={sent} ({info})")
    if not sent:
        raise RuntimeError(info)

    return {"sent": True, "channel": info, "message": f"OTP sent to {clean_email}"}


def verify_parent_otp(email: str, code: str) -> bool:
    clean_email = str(email or "").strip().lower()
    clean_code = str(code or "").strip()
    if not _is_valid_email(clean_email):
        return False

    st = _load_state()
    otp_rec = st.get("otp")
    if not otp_rec:
        return False
    if otp_rec.get("email") != clean_email or otp_rec.get("code") != clean_code:
        return False
    try:
        exp = datetime.fromisoformat(otp_rec["expiresAt"])
        if datetime.now(timezone.utc) > exp:
            return False
    except Exception:
        return False

    st["parentEmail"] = clean_email
    st["parentVerified"] = True
    st["otp"] = None

    # Jab email verify ho jaye to agar requireApproval False ho to pehle se pending tasks approve kar ke stars de dein
    if not bool(st.get("requireApproval", True)):
        awarded = 0
        for r in st.get("submissions", []):
            if r.get("status") == "pending":
                r["status"] = "approved"
                r["decidedAt"] = datetime.now(timezone.utc).isoformat()
                awarded += int(r.get("reward") or 0)
        if awarded > 0:
            st["stars"] = int(st.get("stars", 0)) + awarded

    _save_state(st)
    return True


def get_parent_settings() -> dict:
    st = _load_state()
    email_verified = bool(st.get("parentVerified", False)) and _is_valid_email(st.get("parentEmail", ""))
    return {
        "hasPin": bool(st.get("pinHash")),
        "requireApproval": bool(st.get("requireApproval", True)),
        "parentEmail": st.get("parentEmail", ""),
        "parentVerified": email_verified,
    }


def set_parent_pin(pin: str) -> bool:
    clean_pin = str(pin or "").strip()
    if not (clean_pin.isdigit() and len(clean_pin) == 4):
        return False
    st = _load_state()
    st["pinHash"] = clean_pin
    _save_state(st)
    return True


def verify_parent_pin(pin: str) -> bool:
    st = _load_state()
    return bool(st.get("pinHash")) and st.get("pinHash") == str(pin or "").strip()


def set_require_approval(value: bool) -> dict:
    st = _load_state()
    st["requireApproval"] = bool(value)
    _save_state(st)
    return get_parent_settings()


def list_submissions(status_filter: str | None = None, day_filter: str | None = None) -> list:
    st = _load_state()
    wanted_day = datetime.now().date().isoformat() if day_filter == "today" else day_filter
    rows = st.get("submissions", [])
    return [
        r for r in rows
        if (not status_filter or r.get("status") == status_filter)
        and (not wanted_day or r.get("day") == wanted_day)
    ]


def submit_task(payload: dict) -> dict:
    st = _load_state()
    day = datetime.now().date().isoformat()
    task_id = str(payload.get("taskId") or "")
    existing = next(
        (r for r in st.get("submissions", []) if r.get("taskId") == task_id and r.get("day") == day and r.get("status") != "rejected"),
        None,
    )
    if existing:
        return {**existing, "duplicate": True}

    email_verified = bool(st.get("parentVerified", False)) and _is_valid_email(st.get("parentEmail", ""))
    require_appr = bool(st.get("requireApproval", True))
    auto_approve = email_verified and (not require_appr)

    sub = {
        "id": f"sub_{random.randint(100000, 999999)}",
        "taskId": task_id,
        "title": payload.get("title") or task_id,
        "reward": int(payload.get("reward") or 10),
        "seconds": int(payload.get("seconds") or 0),
        "day": day,
        "status": "approved" if auto_approve else "pending",
        "emailVerified": email_verified,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "decidedAt": datetime.now(timezone.utc).isoformat() if auto_approve else None,
    }
    st["submissions"] = [sub, *st.get("submissions", [])][:300]
    if sub["status"] == "approved":
        st["stars"] = int(st.get("stars", 0)) + sub["reward"]
        sub["totalStars"] = st["stars"]
    _save_state(st)
    return sub


def decide_task(sub_id: str, approve: bool) -> dict | None:
    st = _load_state()
    email_verified = bool(st.get("parentVerified", False)) and _is_valid_email(st.get("parentEmail", ""))
    for r in st.get("submissions", []):
        if r.get("id") == sub_id and r.get("status") == "pending":
            if approve and not email_verified:
                return {**r, "blocked": "parent_email_not_verified"}
            r["status"] = "approved" if approve else "rejected"
            r["decidedAt"] = datetime.now(timezone.utc).isoformat()
            if approve:
                st["stars"] = int(st.get("stars", 0)) + int(r.get("reward") or 0)
                r["totalStars"] = st["stars"]
            _save_state(st)
            return r
    return None