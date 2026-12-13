import re
import os
import csv
import math
import random
import argparse
import functools
import unicodedata
from dataclasses import dataclass
from typing import Optional, Tuple

try:
    from phonemizer.backend import EspeakBackend
    from phonemizer.separator import Separator
    _PHONEMIZER_AVAILABLE = True
except ImportError:
    _PHONEMIZER_AVAILABLE = False
    EspeakBackend = None
    Separator = None

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import soundfile as sf
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import weight_norm, remove_weight_norm, spectral_norm
from torch.amp import autocast, GradScaler
from scipy.signal import butter, sosfiltfilt

LRELU_SLOPE = 0.1


def read_metadata_csv(metadata_path):
    rows = []
    with open(metadata_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rid = (r.get("id") or "").strip()
            text = (r.get("text") or "").strip()
            if not rid or not text:
                continue
            rows.append({"id": rid, "text": text})
    return rows


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


def sequence_mask(lengths, max_length=None):
    if max_length is None:
        max_length = lengths.max()
    x = torch.arange(max_length, dtype=lengths.dtype, device=lengths.device)
    return x.unsqueeze(0) < lengths.unsqueeze(1)


def convert_pad_shape(pad_shape):
    l = pad_shape[::-1]
    return [item for sublist in l for item in sublist]


def generate_path(duration, mask):
    b, _, t_y, t_x = mask.shape
    cum_duration = torch.cumsum(duration, -1)
    cum_duration_flat = cum_duration.view(b * t_x)
    path = sequence_mask(cum_duration_flat, t_y).to(mask.dtype)
    path = path.view(b, t_x, t_y)
    path = path - F.pad(path, convert_pad_shape([[0, 0], [1, 0], [0, 0]]))[:, :-1]
    path = path.unsqueeze(1).transpose(2, 3) * mask
    return path


def rand_slice_segments(x, x_lengths, segment_size):
    b, d, t = x.size()
    ids_str_max = (x_lengths - segment_size).clamp(min=0)
    ids_str = (torch.rand([b], device=x.device) * (ids_str_max + 1)).long()
    ret = torch.zeros(b, d, segment_size, device=x.device, dtype=x.dtype)
    for i in range(b):
        idx_str = ids_str[i]
        idx_end = idx_str + segment_size
        seg = x[i, :, idx_str:idx_end]
        ret[i, :, : seg.size(-1)] = seg
    return ret, ids_str


def slice_segments(x, ids_str, segment_size):
    b, d, t = x.size()
    ret = torch.zeros(b, d, segment_size, device=x.device, dtype=x.dtype)
    for i in range(b):
        idx_str = ids_str[i]
        idx_end = idx_str + segment_size
        seg = x[i, :, idx_str:idx_end]
        ret[i, :, : seg.size(-1)] = seg
    return ret


LOGS_CLAMP_MIN = -6.0
LOGS_CLAMP_MAX = 6.0


def kl_divergence(m_p, logs_p, m_q, logs_q, z_p, logs_q_full, z_mask):
    logs_p = torch.clamp(logs_p, LOGS_CLAMP_MIN, LOGS_CLAMP_MAX)
    logs_q_full = torch.clamp(logs_q_full, LOGS_CLAMP_MIN, LOGS_CLAMP_MAX)
    kl = logs_p - logs_q_full - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    kl = torch.sum(kl * z_mask)
    l = kl / torch.sum(z_mask)
    return l


class LayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


class Flip(nn.Module):
    def forward(self, x, *args, reverse=False, **kwargs):
        x = torch.flip(x, [1])
        if not reverse:
            logdet = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
            return x, logdet
        return x


URDU_BASE_LETTERS = [
    "ء", "آ", "أ", "ؤ", "ا", "ب", "پ", "ت", "ٹ", "ث", "ج", "چ", "ح", "خ",
    "د", "ڈ", "ذ", "ر", "ڑ", "ز", "ژ", "س", "ش", "ص", "ض", "ط", "ظ",
    "ع", "غ", "ف", "ق", "ک", "گ", "ل", "م", "ن", "ں", "و", "ہ", "ھ",
    "ء", "ی", "ئ", "ے", "ۂ", "ۓ", "ة",
]

URDU_DIACRITICS = [
    "\u064B", "\u064C", "\u064D", "\u064E", "\u064F", "\u0650",
    "\u0651", "\u0652", "\u0653", "\u0654", "\u0655", "\u0670",
]

URDU_PUNCT = [" ", "،", "۔", "؟", "!", "٫", "-", ":", "؛", "'", '"']

NORMALIZE_MAP = {
    "ي": "ی", "ك": "ک", "ۀ": "ۂ", "ﺁ": "آ", "ٱ": "ا",
    "ھ": "ھ", "\u200c": " ", "\u200d": "", "\u200e": "", "\u200f": "",
}

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>", "<blank>"]

_DIACRITIC_SET = set(URDU_DIACRITICS)
_BASE_LETTER_SET = set(URDU_BASE_LETTERS)

_INDIC_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

_URDU_DIGIT_WORD = ["صفر", "ایک", "دو", "تین", "چار", "پانچ", "چھ", "سات", "آٹھ", "نو"]

_URDU_CARDINAL_0_99 = [
    'صفر', 'ایک', 'دو', 'تین', 'چار', 'پانچ', 'چھ', 'سات', 'آٹھ', 'نو',
    'دس', 'گیارہ', 'بارہ', 'تیرہ', 'چودہ', 'پندرہ', 'سولہ', 'سترہ', 'اٹھارہ', 'انیس',
    'بیس', 'اکیس', 'بائیس', 'تیئیس', 'چوبیس', 'پچیس', 'چھبیس', 'ستائیس', 'اٹھائیس', 'انتیس',
    'تیس', 'اکتیس', 'بتیس', 'تینتیس', 'چونتیس', 'پینتیس', 'چھتیس', 'سینتیس', 'اڑتیس', 'انتالیس',
    'چالیس', 'اکتالیس', 'بیالیس', 'تینتالیس', 'چوالیس', 'پینتالیس', 'چھیالیس', 'سینتالیس', 'اڑتالیس', 'انچاس',
    'پچاس', 'اکاون', 'باون', 'تریپن', 'چون', 'پچپن', 'چھپن', 'ستاون', 'اٹھاون', 'انسٹھ',
    'ساٹھ', 'اکسٹھ', 'باسٹھ', 'تریسٹھ', 'چونسٹھ', 'پینسٹھ', 'چھیاسٹھ', 'سڑسٹھ', 'اڑسٹھ', 'انہتر',
    'ستر', 'اکہتر', 'بہتر', 'تہتر', 'چوہتر', 'پچھتر', 'چھہتر', 'ستتر', 'اٹھہتر', 'اناسی',
    'اسی', 'اکاسی', 'بیاسی', 'تراسی', 'چوراسی', 'پچاسی', 'چھیاسی', 'ستاسی', 'اٹھاسی', 'نواسی',
    'نوے', 'اکانوے', 'بانوے', 'ترانوے', 'چورانوے', 'پچانوے', 'چھیانوے', 'ستانوے', 'اٹھانوے', 'ننانوے',
]
assert len(_URDU_CARDINAL_0_99) == 100


def _urdu_digit_by_digit(digit_str):
    return " ".join(_URDU_DIGIT_WORD[int(d)] for d in digit_str)


def _urdu_cardinal(n):
    if n < 0:
        return "منفی " + _urdu_cardinal(-n)
    if n < 100:
        return _URDU_CARDINAL_0_99[n]
    if n < 1000:
        h, rem = divmod(n, 100)
        s = _URDU_CARDINAL_0_99[h] + " سو"
        return s + (" " + _urdu_cardinal(rem) if rem else "")
    if n < 100_000:
        th, rem = divmod(n, 1000)
        s = _urdu_cardinal(th) + " ہزار"
        return s + (" " + _urdu_cardinal(rem) if rem else "")
    if n < 10_000_000:
        lk, rem = divmod(n, 100_000)
        s = _urdu_cardinal(lk) + " لاکھ"
        return s + (" " + _urdu_cardinal(rem) if rem else "")
    cr, rem = divmod(n, 10_000_000)
    s = _urdu_cardinal(cr) + " کروڑ"
    return s + (" " + _urdu_cardinal(rem) if rem else "")


_CARDINAL_AFTER_WORDS = (
    "بجے", "منٹ", "فیصد", "گھنٹوں", "گھنٹے", "گھنٹہ", "دنوں", "دن",
    "سالوں", "سال", "ہفتوں", "ہفتے", "روپے", "کلومیٹر", "کلو", "گرام",
    "لیٹر", "مہینوں", "مہینے", "سیکنڈ",
)
_IDENTIFIER_BEFORE_WORDS = ("نمبر",)

_cardinal_ctx_re = re.compile(
    r"(?<!\d)(\d{1,9})(?=\s*(?:" + "|".join(map(re.escape, _CARDINAL_AFTER_WORDS)) + r"))"
)
_identifier_ctx_re = re.compile(
    r"(?:" + "|".join(map(re.escape, _IDENTIFIER_BEFORE_WORDS)) + r")\s*(\d{1,15})"
)

_phone_like_re = re.compile(r"(?<!\w)((?:\d{1,10}-)+\d{1,10})(?!\w)")
_bare_long_id_re = re.compile(r"(?<!\w)(\d{3,15})(?!\w)")
_bare_small_re = re.compile(r"(?<!\w)(\d{1,2})(?!\w)")

_thousands_sep_re = re.compile(r"(?<!\w)\d{1,3}(?:,\d{2,3})+(?!\w)")


def _collapse_thousands_sep(m):
    digits = m.group(0).replace(",", "")
    return _urdu_cardinal(int(digits))


_decimal_re = re.compile(r"(?<!\w)(\d+)\.(\d+)(?!\w)")


def _replace_decimal(m):
    whole = _urdu_cardinal(int(m.group(1)))
    frac = _urdu_digit_by_digit(m.group(2))
    return f"{whole} اعشاریہ {frac}"


_decimal_percent_re = re.compile(r"(?<!\w)(\d+)\.(\d+)\s*%")


def _replace_decimal_percent(m):
    whole = _urdu_cardinal(int(m.group(1)))
    frac = _urdu_digit_by_digit(m.group(2))
    return f"{whole} اعشاریہ {frac} فیصد"


_percent_prefix_re = re.compile(r"%\s*(\d+)")
_percent_suffix_re = re.compile(r"(\d+)\s*%")

_plus_digits_re = re.compile(r"(?<!\w)\+(?=\d)")

_time_re = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)(\s*بجے)?")


def _replace_time(m):
    h = _urdu_cardinal(int(m.group(1)))
    mm_raw = m.group(2)
    mm = _urdu_cardinal(int(mm_raw)) if mm_raw != "00" else "صفر صفر"
    return f"{h} بج کر {mm} منٹ"


def _replace_cardinal_ctx(m):
    return _urdu_cardinal(int(m.group(1)))


def _replace_identifier_ctx(m):
    digits = m.group(1)
    return "نمبر " + _urdu_digit_by_digit(digits)


def _replace_phone_like(m):
    digits = m.group(1).replace("-", "")
    return _urdu_digit_by_digit(digits)


def _replace_bare_long_id(m):
    return _urdu_digit_by_digit(m.group(1))


def _replace_bare_small(m):
    return _urdu_cardinal(int(m.group(1)))


_LETTER_NAME_UR = {
    "A": "اے", "B": "بی", "C": "سی", "D": "ڈی", "E": "ای", "F": "ایف", "G": "جی",
    "H": "ایچ", "I": "آئی", "J": "جے", "K": "کے", "L": "ایل", "M": "ایم", "N": "این",
    "O": "او", "P": "پی", "Q": "کیو", "R": "آر", "S": "ایس", "T": "ٹی", "U": "یو",
    "V": "وی", "W": "ڈبلیو", "X": "ایکس", "Y": "وائی", "Z": "زیڈ",
}

_SECTOR_USE_ENGLISH_DIGIT = True
_ENGLISH_DIGIT_UR_SPELLING = {
    0: "زیرو", 1: "ون", 2: "ٹو", 3: "تھری", 4: "فور", 5: "فائیو", 6: "سکس",
    7: "سیون", 8: "ایٹ", 9: "نائن", 10: "ٹین", 11: "الیون", 12: "ٹویلو",
    13: "تھرٹین", 14: "فورٹین", 15: "فِفٹین", 16: "سِکسٹین", 17: "سیونٹین",
    18: "ایٹین", 19: "نائنٹین", 20: "ٹوئنٹی",
}

_sector_code_re = re.compile(r"(?<!\w)([A-Za-z]{1,3})-(\d{1,2})(?!\w|-\d)")


def _replace_sector_code(m):
    letters, num = m.group(1).upper(), int(m.group(2))
    letter_part = " ".join(_LETTER_NAME_UR.get(ch, ch) for ch in letters)
    if _SECTOR_USE_ENGLISH_DIGIT and num in _ENGLISH_DIGIT_UR_SPELLING:
        num_part = _ENGLISH_DIGIT_UR_SPELLING[num]
    else:
        num_part = _urdu_cardinal(num)
    return f"{letter_part} {num_part}"


_generic_code_re = re.compile(r"(?<!\w)([A-Za-z]{1,4})-(\d{3,})(?!\w)")


def _replace_generic_code(m):
    letters, digits = m.group(1).upper(), m.group(2)
    letter_part = " ".join(_LETTER_NAME_UR.get(ch, ch) for ch in letters)
    digit_part = _urdu_digit_by_digit(digits)
    return f"{letter_part} {digit_part}"


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

_URDU_EMAIL_LOOSE_RE = re.compile(
    r"([A-Za-z0-9._%+\-\u0600-\u06FF]+)\s*@\s*([A-Za-z0-9.\-\u0600-\u06FF]+)"
)

_DOMAIN_WORD_MAP = {
    "gmail": "جی میل", "yahoo": "یاہو", "hotmail": "ہاٹ میل",
    "outlook": "آؤٹ لک", "msn": "ایم ایس این", "icloud": "آئی کلاؤڈ",
    "بینک": "بینک", "com": "کام",
}
_TLD_WORD_MAP = {
    "com": "کام", "pk": "پی کے", "net": "نیٹ", "org": "آرگ",
}

_COMMON_LOANWORD_MAP = {
    "email": "ای میل", "e-mail": "ای میل", "phone": "فون",
    "sim": "سم", "wifi": "وائی فائی", "wi-fi": "وائی فائی",
    "online": "آن لائن", "app": "ایپ", "sms": "ایس ایم ایس",
    "number": "نمبر", "account": "اکاؤنٹ", "transaction": "ٹرانزیکشن",
    "verification": "ویریفیکیشن", "verify": "ویریفائی", "sentence": "سینٹینس",
    "test": "ٹیسٹ", "check": "چیک", "model": "ماڈل", "otp": "او ٹی پی",
    "pin": "پن", "code": "کوڈ", "cnic": "سی این آئی سی", "id": "آئی ڈی",
    "card": "کارڈ", "atm": "اے ٹی ایم", "bank": "بینک", "branch": "برانچ",
    "helpline": "ہیلپ لائن", "support": "سپورٹ", "customer": "کسٹمر",
    "service": "سروس", "balance": "بیلنس", "amount": "اماؤنٹ",
    "payment": "پیمنٹ", "transfer": "ٹرانسفر", "receipt": "رسید",
    "confirm": "کنفرم", "confirmed": "کنفرمڈ", "block": "بلاک",
    "blocked": "بلاکڈ", "unblock": "ان بلاک", "link": "لنک",
    "click": "کلک", "website": "ویب سائٹ", "password": "پاس ورڈ",
    "username": "یوزر نیم", "login": "لاگ ان", "logout": "لاگ آؤٹ",
    "update": "اپڈیٹ", "updated": "اپڈیٹڈ", "call": "کال",
    "message": "میسج", "team": "ٹیم", "manager": "منیجر",
    "office": "آفس", "meeting": "میٹنگ", "order": "آرڈر",
    "delivery": "ڈیلیوری", "address": "ایڈریس", "location": "لوکیشن",
    "date": "ڈیٹ", "time": "ٹائم", "schedule": "شیڈول",
    "booking": "بکنگ", "ticket": "ٹکٹ", "invoice": "انوائس",
    "discount": "ڈسکاؤنٹ", "offer": "آفر", "product": "پروڈکٹ",
    "internet": "انٹرنیٹ", "data": "ڈیٹا", "network": "نیٹ ورک",
    "signal": "سگنل", "download": "ڈاؤن لوڈ", "upload": "اپ لوڈ",
    "video": "ویڈیو", "photo": "فوٹو", "picture": "پکچر",
    "file": "فائل", "document": "ڈاکومنٹ", "form": "فارم",
    "process": "پراسیس", "processing": "پراسیسنگ", "complete": "کمپلیٹ",
    "completed": "کمپلیٹڈ", "successful": "سکسیس فل", "success": "سکسیس",
    "failed": "فیل", "error": "ایرر", "issue": "ایشو",
    "problem": "پرابلم", "solution": "سلوشن", "immediately": "امیڈیٹلی",
    "urgent": "اردجنٹ", "important": "امپورٹنٹ", "please": "پلیز",
    "thank": "تھینک", "thanks": "تھینکس", "welcome": "ویلکم",
    "sorry": "سوری", "ok": "اوکے", "okay": "اوکے", "yes": "یس",
    "system": "سسٹم", "server": "سرور", "application": "ایپلیکیشن",
    "sector": "سیکٹر", "manager": "منیجر", "staff": "سٹاف",
}


def _spell_latin_word(word):
    return " ".join(_LETTER_NAME_UR.get(ch.upper(), ch) for ch in word if ch.isalnum())


def _urdu_localpart(local):
    pieces = re.split(r"([._\-]|\d+)", local)
    out = []
    for p in pieces:
        if not p:
            continue
        if p in (".", "_", "-"):
            out.append({".": "ڈاٹ", "_": "انڈر سکور", "-": "ڈیش"}[p])
        elif p.isdigit():
            out.append(_urdu_digit_by_digit(p))
        else:
            key = p.lower()
            if key in _COMMON_LOANWORD_MAP:
                out.append(_COMMON_LOANWORD_MAP[key])
            elif key in _ROMAN_NAME_MAP:
                out.append(_ROMAN_NAME_MAP[key])
            else:
                out.append(_spell_latin_word(p))
    return " ".join(out)


def _urdu_domain_word(part):
    key = part.strip().lower()
    if not key:
        return ""
    if key in _DOMAIN_WORD_MAP:
        return _DOMAIN_WORD_MAP[key]
    if key in _TLD_WORD_MAP:
        return _TLD_WORD_MAP[key]
    if re.fullmatch(r"[\u0600-\u06FF\s]+", part.strip()):
        return part.strip()
    if key in _COMMON_LOANWORD_MAP:
        return _COMMON_LOANWORD_MAP[key]
    return _spell_latin_word(part)


def _replace_email(m):
    addr = m.group(0)
    local, domain = addr.split("@", 1)
    local_spoken = _urdu_localpart(local)
    domain_parts = [p for p in domain.split(".") if p]
    domain_spoken = " ڈاٹ ".join(_urdu_domain_word(p) for p in domain_parts)
    return f"{local_spoken} ایٹ {domain_spoken}"


def _replace_urdu_loose_email(m):
    local_raw, domain_raw = m.group(1), m.group(2)
    local_spoken = _urdu_localpart(local_raw)
    domain_parts = [p for p in re.split(r"[.\s]+", domain_raw.strip()) if p]
    domain_spoken = " ڈاٹ ".join(_urdu_domain_word(p) for p in domain_parts)
    return f"{local_spoken} ایٹ {domain_spoken}"


_HONORIFIC_MAP = {
    "dr": "ڈاکٹر",
    "mr": "مسٹر",
    "mrs": "مسز",
    "prof": "پروفیسر",
    "eng": "انجینئر",
    "engineer": "انجینئر",
}

_AMBIGUOUS_HONORIFIC_MAP = {
    "ms": "مِس",
    "er": "انجینئر",
}

_ROMAN_NAME_MAP = {
    "ali": "علی", "usman": "عثمان", "zoya": "زویا", "fatima": "فاطمہ",
    "ahmed": "احمد", "ahmad": "احمد", "hassan": "حسن", "hussain": "حسین",
    "bilal": "بلال", "usama": "اسامہ", "osama": "اسامہ", "sara": "سارہ",
    "sarah": "سارہ", "ayesha": "عائشہ", "aisha": "عائشہ", "hamza": "حمزہ",
    "zainab": "زینب", "maryam": "مریم", "khadija": "خدیجہ", "omar": "عمر",
    "umar": "عمر", "abdullah": "عبداللہ", "imran": "عمران", "tariq": "طارق",
    "kashif": "کاشف", "waqas": "وقاص", "saad": "سعد", "asad": "اسد",
    "noman": "نعمان", "farhan": "فرحان", "adeel": "عدیل", "salman": "سلمان",
    "junaid": "جنید", "rashid": "راشد", "shahzad": "شہزاد", "naveed": "نوید",
    "asif": "آصف", "kamran": "کامران", "faisal": "فیصل", "rizwan": "رضوان",
    "khan": "خان", "malik": "ملک", "shaikh": "شیخ", "sheikh": "شیخ",
}

_HONORIFIC_BASE = sorted(_HONORIFIC_MAP.keys(), key=len, reverse=True)
_honorific_re = re.compile(
    r"\b(" + "|".join(map(re.escape, _HONORIFIC_BASE)) + r")\.?",
    re.IGNORECASE,
)

_AMBIGUOUS_HONORIFIC_BASE = sorted(_AMBIGUOUS_HONORIFIC_MAP.keys(), key=len, reverse=True)
_ambig_honorific_re = re.compile(
    r"\b(" + "|".join(map(re.escape, _AMBIGUOUS_HONORIFIC_BASE)) + r")\.",
    re.IGNORECASE,
)


def _replace_honorific(m):
    return _HONORIFIC_MAP[m.group(1).lower()]


def _replace_ambig_honorific(m):
    return _AMBIGUOUS_HONORIFIC_MAP[m.group(1).lower()]


_latin_word_re = re.compile(r"[A-Za-z]+")


def _replace_latin_word(m):
    word = m.group(0)
    key = word.lower()
    if key in _COMMON_LOANWORD_MAP:
        return _COMMON_LOANWORD_MAP[key]
    if key in _ROMAN_NAME_MAP:
        return _ROMAN_NAME_MAP[key]
    if len(word) <= 3 and word.isupper():
        return _spell_latin_word(word)
    return word


_mixed_alnum_re = re.compile(
    r"(?<![A-Za-z0-9._-])(?=[A-Za-z0-9._-]*[A-Za-z])(?=[A-Za-z0-9._-]*\d)"
    r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*(?![A-Za-z0-9._-])"
)


def _replace_mixed_alnum(m):
    return _urdu_localpart(m.group(0))


def normalize_text(text: str) -> str:
    if not text:
        return text

    text = text.translate(_INDIC_DIGIT_TRANS)
    text = _plus_digits_re.sub("", text)

    text = _EMAIL_RE.sub(_replace_email, text)
    if "@" in text:
        text = _URDU_EMAIL_LOOSE_RE.sub(_replace_urdu_loose_email, text)
    if "@" in text:
        text = text.replace("@", " ایٹ ")

    text = _honorific_re.sub(_replace_honorific, text)
    text = _ambig_honorific_re.sub(_replace_ambig_honorific, text)

    text = _time_re.sub(_replace_time, text)
    text = _decimal_percent_re.sub(_replace_decimal_percent, text)
    text = _thousands_sep_re.sub(_collapse_thousands_sep, text)
    text = _decimal_re.sub(_replace_decimal, text)
    text = _percent_prefix_re.sub(r"\1 فیصد", text)
    text = _percent_suffix_re.sub(r"\1 فیصد", text)

    text = _phone_like_re.sub(_replace_phone_like, text)
    text = _sector_code_re.sub(_replace_sector_code, text)
    text = _generic_code_re.sub(_replace_generic_code, text)
    text = _mixed_alnum_re.sub(_replace_mixed_alnum, text)

    text = _latin_word_re.sub(_replace_latin_word, text)

    text = _identifier_ctx_re.sub(_replace_identifier_ctx, text)
    text = _cardinal_ctx_re.sub(_replace_cardinal_ctx, text)

    text = _bare_long_id_re.sub(_replace_bare_long_id, text)
    text = _bare_small_re.sub(_replace_bare_small, text)

    text = re.sub(r"\s+", " ", text).strip()
    return text


class UrduTokenizer:
    def __init__(self):
        symbols = list(SPECIAL_TOKENS)
        symbols += URDU_BASE_LETTERS
        symbols += URDU_DIACRITICS
        symbols += URDU_PUNCT
        seen = []
        for s in symbols:
            if s not in seen:
                seen.append(s)
        self.symbols = seen
        self.sym2id = {s: i for i, s in enumerate(self.symbols)}
        self.id2sym = {i: s for i, s in enumerate(self.symbols)}
        self.pad_id = self.sym2id["<pad>"]
        self.bos_id = self.sym2id["<bos>"]
        self.eos_id = self.sym2id["<eos>"]
        self.unk_id = self.sym2id["<unk>"]
        self.blank_id = self.sym2id["<blank>"]
        self.diacritic_ids = set(self.sym2id[d] for d in URDU_DIACRITICS if d in self.sym2id)
        self._norm_re = re.compile("|".join(re.escape(k) for k in NORMALIZE_MAP.keys()))

    def normalize(self, text):
        text = self._norm_re.sub(lambda m: NORMALIZE_MAP[m.group(0)], text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def encode(self, text, add_bos_eos=True):
        text = self.normalize(text)
        ids = []
        for ch in text:
            if ch in self.sym2id:
                ids.append(self.sym2id[ch])
            else:
                ids.append(self.unk_id)
        if add_bos_eos:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            s = self.id2sym.get(int(i), "")
            if s in SPECIAL_TOKENS:
                continue
            out.append(s)
        return "".join(out)

    def vocab_size(self):
        return len(self.symbols)


def has_diacritics(text):
    return any(ch in URDU_DIACRITICS for ch in text)


class UrduGraphemeTokenizer:
    def __init__(self, symbols=None):
        base_symbols = list(SPECIAL_TOKENS) + list(URDU_PUNCT)
        base_symbols += URDU_BASE_LETTERS
        if symbols is None:
            symbols = base_symbols
        else:
            merged = list(symbols)
            for s in base_symbols:
                if s not in merged:
                    merged.append(s)
            symbols = merged

        seen = []
        for s in symbols:
            if s not in seen:
                seen.append(s)
        self.symbols = seen
        self.sym2id = {s: i for i, s in enumerate(self.symbols)}
        self.id2sym = {i: s for i, s in enumerate(self.symbols)}

        self.pad_id = self.sym2id["<pad>"]
        self.bos_id = self.sym2id["<bos>"]
        self.eos_id = self.sym2id["<eos>"]
        self.unk_id = self.sym2id["<unk>"]
        self.blank_id = self.sym2id["<blank>"]
        self.diacritic_ids = set()

        self._norm_re = re.compile("|".join(re.escape(k) for k in NORMALIZE_MAP.keys()))

    @classmethod
    def build_from_metadata(cls, metadata_path, min_count=1):
        counts = {}
        for row in read_metadata_csv(metadata_path):
            text = cls._normalize_static(row["text"])
            for cluster in cls._clusterize(text):
                counts[cluster] = counts.get(cluster, 0) + 1

        clusters = [c for c, n in counts.items() if n >= min_count]
        clusters = [c for c in clusters if c not in _BASE_LETTER_SET and c not in URDU_PUNCT]
        clusters.sort(key=lambda c: -counts[c])

        symbols = list(SPECIAL_TOKENS) + list(URDU_PUNCT) + list(URDU_BASE_LETTERS) + clusters
        print(f"[UrduGraphemeTokenizer] Built vocab from '{metadata_path}': "
              f"{len(URDU_BASE_LETTERS)} base letters + {len(clusters)} composite "
              f"grapheme clusters = {len(set(symbols))} total symbols.")
        return cls(symbols=symbols)

    @classmethod
    def from_symbols(cls, symbols):
        return cls(symbols=symbols)

    @staticmethod
    def _normalize_static(text):
        norm_re = re.compile("|".join(re.escape(k) for k in NORMALIZE_MAP.keys()))
        text = norm_re.sub(lambda m: NORMALIZE_MAP[m.group(0)], text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def _clusterize(text):
        clusters = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch in _DIACRITIC_SET:
                i += 1
                continue
            j = i + 1
            while j < n and text[j] in _DIACRITIC_SET:
                j += 1
            clusters.append(text[i:j])
            i = j
        return clusters

    def normalize(self, text):
        text = self._norm_re.sub(lambda m: NORMALIZE_MAP[m.group(0)], text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def encode(self, text, add_bos_eos=True):
        text = self.normalize(text)
        ids = []
        for cluster in self._clusterize(text):
            if cluster in self.sym2id:
                ids.append(self.sym2id[cluster])
            else:
                base = cluster[0]
                if base in self.sym2id:
                    ids.append(self.sym2id[base])
                else:
                    ids.append(self.unk_id)
        if add_bos_eos:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            s = self.id2sym.get(int(i), "")
            if s in SPECIAL_TOKENS:
                continue
            out.append(s)
        return "".join(out)

    def vocab_size(self):
        return len(self.symbols)


URDU_IPA_PUNCT = [" ", "،", "۔", "؟", "!", "-", ":", "؛", "'", '"', ",", ".", "—"]


def _is_combining_mark(ch):
    return unicodedata.combining(ch) != 0


class IPATokenizer:
    def __init__(self, symbols=None):
        base_symbols = list(SPECIAL_TOKENS) + list(URDU_IPA_PUNCT)
        if symbols is None:
            symbols = base_symbols
        else:
            merged = list(symbols)
            for s in base_symbols:
                if s not in merged:
                    merged.append(s)
            symbols = merged

        seen = []
        for s in symbols:
            if s not in seen:
                seen.append(s)
        self.symbols = seen
        self.sym2id = {s: i for i, s in enumerate(self.symbols)}
        self.id2sym = {i: s for i, s in enumerate(self.symbols)}
        self.pad_id = self.sym2id["<pad>"]
        self.bos_id = self.sym2id["<bos>"]
        self.eos_id = self.sym2id["<eos>"]
        self.unk_id = self.sym2id["<unk>"]
        self.blank_id = self.sym2id["<blank>"]
        self.diacritic_ids = set()

    @staticmethod
    def _clusterize(text):
        clusters = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch in URDU_IPA_PUNCT:
                clusters.append(ch)
                i += 1
                continue
            j = i + 1
            while j < n and _is_combining_mark(text[j]):
                j += 1
            clusters.append(text[i:j])
            i = j
        return clusters

    @classmethod
    def build_from_metadata(cls, metadata_path, min_count=1):
        counts = {}
        for row in read_metadata_csv(metadata_path):
            text = re.sub(r"\s+", " ", row["text"]).strip()
            for cluster in cls._clusterize(text):
                counts[cluster] = counts.get(cluster, 0) + 1

        clusters = [c for c, n in counts.items() if n >= min_count]
        clusters = [c for c in clusters if c not in URDU_IPA_PUNCT]
        clusters.sort(key=lambda c: -counts[c])

        symbols = list(SPECIAL_TOKENS) + list(URDU_IPA_PUNCT) + clusters
        print(f"[IPATokenizer] Built vocab from '{metadata_path}': "
              f"{len(clusters)} phoneme clusters = {len(set(symbols))} total symbols.")
        return cls(symbols=symbols)

    @classmethod
    def from_symbols(cls, symbols):
        return cls(symbols=symbols)

    def normalize(self, text):
        return re.sub(r"\s+", " ", text).strip()

    def encode(self, text, add_bos_eos=True):
        text = self.normalize(text)
        ids = []
        for cluster in self._clusterize(text):
            if cluster in self.sym2id:
                ids.append(self.sym2id[cluster])
            else:
                base = cluster[0]
                if base in self.sym2id:
                    ids.append(self.sym2id[base])
                else:
                    ids.append(self.unk_id)
        if add_bos_eos:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            s = self.id2sym.get(int(i), "")
            if s in SPECIAL_TOKENS:
                continue
            out.append(s)
        return "".join(out)

    def vocab_size(self):
        return len(self.symbols)


class EspeakUrduG2P:
    _backend = None

    def __init__(self, language="ur", with_stress=False, preserve_punctuation=True):
        if not _PHONEMIZER_AVAILABLE:
            raise ImportError(
                "phonemizer is not installed.\n"
                "Run:  pip install phonemizer\n"
                "You also need the espeak-ng binary/library installed on your system "
                "(https://github.com/espeak-ng/espeak-ng/releases). On Windows, if "
                "phonemizer can't find it, set:\n"
                '  $env:PHONEMIZER_ESPEAK_LIBRARY = "C:\\Program Files\\eSpeak NG\\libespeak-ng.dll"'
            )
        if EspeakUrduG2P._backend is None:
            EspeakUrduG2P._backend = EspeakBackend(
                language=language,
                preserve_punctuation=preserve_punctuation,
                with_stress=with_stress,
                language_switch="remove-flags",
            )
        self.backend = EspeakUrduG2P._backend
        self.separator = Separator(phone="", word=" ", syllable="")

    def __call__(self, text):
        out = self.backend.phonemize([text], separator=self.separator, strip=True)
        return out[0] if out else ""


class EspeakEnglishG2P:
    _backend = None

    def __init__(self, language="en-us", with_stress=False, preserve_punctuation=True):
        if not _PHONEMIZER_AVAILABLE:
            raise ImportError(
                "phonemizer is not installed.\n"
                "Run:  pip install phonemizer\n"
                "You also need the espeak-ng binary/library installed on your system "
                "(https://github.com/espeak-ng/espeak-ng/releases)."
            )
        if EspeakEnglishG2P._backend is None:
            EspeakEnglishG2P._backend = EspeakBackend(
                language=language,
                preserve_punctuation=preserve_punctuation,
                with_stress=with_stress,
                language_switch="remove-flags",
            )
        self.backend = EspeakEnglishG2P._backend
        self.separator = Separator(phone="", word=" ", syllable="")

    def __call__(self, text):
        out = self.backend.phonemize([text], separator=self.separator, strip=True)
        return out[0] if out else ""


_URDU_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+"
)

_LATIN_SPAN_RE = re.compile(r"[A-Za-z]+")


_IPA_PHRASE_EXCEPTIONS = {

    "اَسّلامُ عَلَیْکُم": "əsːəlaːmʊ aleːkʊm",
    "اسلام علیکم": "əsːəlaːmʊ aleːkʊm",
    "اَلسّلامُ عَلَیْکُم": "əsːəlaːmʊ aleːkʊm",
    "السلام علیکم": "əsːəlaːmʊ aleːkʊm",
    "وَعَلَیْکُم السَّلام": "ˋaaleːkʊm əsːəlaːm",
    "وعلیکم السلام": "ˋaaleːkʊm əsːəlaːm",
    "ان شاء اللہ": "ɪnʃaːallaːh",
    "ماشاء اللہ": "maːʃaːallaːh",
    "جزاک اللہ": "ɟəzaːkallaːh",
    "سبحان اللہ": "sʊbhaːnallaːh",
    "الحمد للہ": "alhamdʊlɪllaːh",
    "اللہ حافظ": "allaːh haːfɪz",
}


def urdu_text_to_ipa(text, g2p, g2p_en=None):
    text = normalize_text(text)
    if g2p_en is None:
        g2p_en = EspeakEnglishG2P()
    spans = []
    for m in _URDU_RE.finditer(text):
        spans.append((m.start(), m.end(), "ur"))
    for m in _LATIN_SPAN_RE.finditer(text):
        spans.append((m.start(), m.end(), "en"))
    spans.sort(key=lambda s: s[0])

    spans, phrase_map = _merge_phrase_spans(text, spans)

    result = []
    last = 0
    for start, end, kind in spans:
        if start < last:
            continue
        if start > last:
            result.append(text[last:start])
        chunk = text[start:end]
        if (start, end) in phrase_map:
            ipa_str = phrase_map[(start, end)]
        else:
            try:
                ipa_str = g2p(chunk) if kind == "ur" else g2p_en(chunk)
            except Exception:
                ipa_str = chunk
        result.append(ipa_str)
        last = end
    if last < len(text):
        result.append(text[last:])
    return "".join(result)


def _merge_phrase_spans(text, spans):
    phrase_word_lists = sorted(
        ((phrase.split(" "), ipa) for phrase, ipa in _IPA_PHRASE_EXCEPTIONS.items()),
        key=lambda kv: -len(kv[0]),
    )
    strip_chars = "،,۔؟!.:؛ "
    new_spans = []
    phrase_map = {}
    i = 0
    n = len(spans)
    while i < n:
        start, end, kind = spans[i]
        matched = False
        if kind == "ur":
            for words, ipa in phrase_word_lists:
                w = len(words)
                if i + w > n:
                    continue
                window = spans[i:i + w]
                if any(k != "ur" for _, _, k in window):
                    continue
                ok = True
                for (cs, ce, ck), expected in zip(window, words):
                    actual = text[cs:ce].strip(strip_chars)
                    if actual != expected:
                        ok = False
                        break
                if ok:
                    merged_start = window[0][0]
                    merged_end = window[-1][1]
                    last_chunk = text[window[-1][0]:window[-1][1]]
                    stripped = last_chunk.rstrip(strip_chars)
                    suffix = last_chunk[len(stripped):]
                    phrase_map[(merged_start, merged_end)] = ipa + suffix
                    new_spans.append((merged_start, merged_end, "ur"))
                    i += w
                    matched = True
                    break
        if not matched:
            new_spans.append((start, end, kind))
            i += 1
    return new_spans, phrase_map



def preprocess_csv_with_g2p(input_csv, output_csv):
    g2p = EspeakUrduG2P()
    g2p_en = EspeakEnglishG2P()
    rows = read_metadata_csv(input_csv)
    print(f"[preprocess] {len(rows)} entries converting to IPA via espeak-ng (ur + en-us)")

    out_rows = []
    errors = 0
    for row in tqdm(rows, desc="G2P"):
        try:
            ipa_text = urdu_text_to_ipa(row["text"], g2p, g2p_en)
        except Exception:
            ipa_text = row["text"]
            errors += 1
        out_rows.append({"id": row["id"], "text": ipa_text})

    with open(output_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "text"])
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"[preprocess] Done. {errors}/{len(rows)} G2P errors.")
    print(f"[preprocess] Output written to: {output_csv}")


class ConvolutionModule(nn.Module):
    def __init__(self, channels, kernel_size=31, dropout=0.1):
        super().__init__()
        self.layer_norm = LayerNorm(channels)
        self.pointwise_conv1 = nn.Conv1d(channels, 2 * channels, 1)
        self.depthwise_conv = nn.Conv1d(
            channels, channels, kernel_size, padding=(kernel_size - 1) // 2, groups=channels
        )
        self.batch_norm = LayerNorm(channels)
        self.pointwise_conv2 = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, x_mask):
        x = self.layer_norm(x)
        x = x * x_mask
        x = self.pointwise_conv1(x)
        x = F.glu(x, dim=1)
        x = self.depthwise_conv(x * x_mask)
        x = self.batch_norm(x)
        x = x * torch.sigmoid(x)
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        return x * x_mask


class FeedForwardModule(nn.Module):
    def __init__(self, channels, hidden_channels, dropout=0.1):
        super().__init__()
        self.layer_norm = LayerNorm(channels)
        self.linear1 = nn.Conv1d(channels, hidden_channels, 1)
        self.linear2 = nn.Conv1d(hidden_channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, x_mask):
        x = self.layer_norm(x)
        x = self.linear1(x * x_mask)
        x = x * torch.sigmoid(1.702 * x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x * x_mask


class RelPositionMultiHeadAttention(nn.Module):
    def __init__(self, channels, n_heads, dropout=0.1, window_size=4):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.n_heads = n_heads
        self.k_channels = channels // n_heads
        self.window_size = window_size
        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)
        if window_size is not None:
            rel_stddev = self.k_channels ** -0.5
            self.emb_rel_k = nn.Parameter(
                torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev
            )
            self.emb_rel_v = nn.Parameter(
                torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev
            )
        nn.init.xavier_uniform_(self.conv_q.weight)
        nn.init.xavier_uniform_(self.conv_k.weight)
        nn.init.xavier_uniform_(self.conv_v.weight)

    def forward(self, x, attn_mask=None):
        q = self.conv_q(x)
        k = self.conv_k(x)
        v = self.conv_v(x)
        b, c, t = q.size()
        q = q.view(b, self.n_heads, self.k_channels, t).transpose(2, 3)
        k = k.view(b, self.n_heads, self.k_channels, t).transpose(2, 3)
        v = v.view(b, self.n_heads, self.k_channels, t).transpose(2, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.k_channels)
        if self.window_size is not None:
            rel_k = self._get_relative_embeddings(self.emb_rel_k, t)
            rel_logits = torch.matmul(q, rel_k.unsqueeze(0).transpose(-2, -1))
            scores_local = self._relative_position_to_absolute(rel_logits) / math.sqrt(self.k_channels)
            scores = scores + scores_local
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, -1e4)
        p_attn = F.softmax(scores, dim=-1)
        p_attn = self.dropout(p_attn)
        output = torch.matmul(p_attn, v)
        if self.window_size is not None:
            rel_weights = self._absolute_position_to_relative(p_attn)
            rel_v = self._get_relative_embeddings(self.emb_rel_v, t)
            output = output + torch.matmul(rel_weights, rel_v.unsqueeze(0))
        output = output.transpose(2, 3).contiguous().view(b, c, t)
        return self.conv_o(output)

    def _get_relative_embeddings(self, rel_emb, length):
        pad_len = max(length - (self.window_size + 1), 0)
        slice_start = max((self.window_size + 1) - length, 0)
        padded = F.pad(rel_emb, convert_pad_shape([[0, 0], [pad_len, pad_len], [0, 0]]))
        return padded[:, slice_start: slice_start + 2 * length - 1]

    def _relative_position_to_absolute(self, x):
        b, h, l, m = x.size()
        x = F.pad(x, convert_pad_shape([[0, 0], [0, 0], [0, 0], [0, 1]]))
        x_flat = x.view(b, h, l * 2 * l)
        x_flat = F.pad(x_flat, convert_pad_shape([[0, 0], [0, 0], [0, l - 1]]))
        x_final = x_flat.view(b, h, l + 1, 2 * l - 1)[:, :, :l, l - 1:]
        return x_final

    def _absolute_position_to_relative(self, x):
        b, h, l, _ = x.size()
        x = F.pad(x, convert_pad_shape([[0, 0], [0, 0], [0, 0], [0, l - 1]]))
        x_flat = x.view(b, h, l * (2 * l - 1))
        x_flat = F.pad(x_flat, convert_pad_shape([[0, 0], [0, 0], [l, 0]]))
        x_final = x_flat.view(b, h, l, 2 * l)[:, :, :, 1:]
        return x_final


class ConformerBlock(nn.Module):
    def __init__(self, channels, ffn_channels, n_heads, kernel_size=31, dropout=0.1, window_size=4):
        super().__init__()
        self.ffn1 = FeedForwardModule(channels, ffn_channels, dropout)
        self.self_attn_norm = LayerNorm(channels)
        self.self_attn = RelPositionMultiHeadAttention(channels, n_heads, dropout, window_size)
        self.attn_dropout = nn.Dropout(dropout)
        self.conv_module = ConvolutionModule(channels, kernel_size, dropout)
        self.ffn2 = FeedForwardModule(channels, ffn_channels, dropout)
        self.final_norm = LayerNorm(channels)

    def forward(self, x, x_mask):
        x = x + 0.5 * self.ffn1(x, x_mask)
        residual = x
        x_norm = self.self_attn_norm(x) * x_mask
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x_attn = self.self_attn(x_norm, attn_mask)
        x = residual + self.attn_dropout(x_attn)
        x = x + self.conv_module(x, x_mask)
        x = x + 0.5 * self.ffn2(x, x_mask)
        x = self.final_norm(x) * x_mask
        return x


class ConformerTextEncoder(nn.Module):
    def __init__(self, n_vocab, out_channels, hidden_channels, ffn_channels,
                 n_heads=8, n_layers=8, kernel_size=31, dropout=0.1, window_size=6):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.emb = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.emb.weight, 0.0, hidden_channels ** -0.5)
        self.blocks = nn.ModuleList([
            ConformerBlock(hidden_channels, ffn_channels, n_heads, kernel_size, dropout, window_size)
            for _ in range(n_layers)
        ])
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths):
        x = self.emb(x) * math.sqrt(self.hidden_channels)
        x = x.transpose(1, -1)
        x_mask = sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        for block in self.blocks:
            x = block(x, x_mask)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, stats.size(1) // 2, dim=1)
        logs = torch.clamp(logs, LOGS_CLAMP_MIN, LOGS_CLAMP_MAX)
        return x, m, logs, x_mask


def maximum_path(neg_x_ent, mask):
    device = neg_x_ent.device
    dtype = neg_x_ent.dtype
    neg_x_ent = neg_x_ent.detach().cpu().numpy().astype(np.float32)
    path = np.zeros(neg_x_ent.shape, dtype=np.int32)
    t_t_max = mask.sum(1)[:, 0].detach().cpu().numpy().astype(np.int32)
    t_s_max = mask.sum(2)[:, 0].detach().cpu().numpy().astype(np.int32)
    for b in range(neg_x_ent.shape[0]):
        ty = t_t_max[b]
        tx = t_s_max[b]
        _maximum_path_single(path[b], neg_x_ent[b], ty, tx)
    return torch.from_numpy(path).to(device=device, dtype=dtype)


def _maximum_path_single(path, value, t_y, t_x, max_neg_val=-1e9):
    index = t_x - 1
    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            if x == y:
                v_cur = max_neg_val
            else:
                v_cur = value[y - 1, x]
            if x == 0:
                v_prev = 0.0 if y == 0 else max_neg_val
            else:
                v_prev = value[y - 1, x - 1]
            value[y, x] += max(v_prev, v_cur)
    for y in range(t_y - 1, -1, -1):
        path[y, index] = 1
        if index != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
            index -= 1


class WN(nn.Module):
    def __init__(self, hidden_channels, kernel_size, dilation_rate, n_layers,
                 gin_channels=0, p_dropout=0.0):
        super().__init__()
        assert kernel_size % 2 == 1
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.drop = nn.Dropout(p_dropout)

        if gin_channels != 0:
            self.cond_layer = weight_norm(
                nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1), name="weight"
            )

        for i in range(n_layers):
            dilation = dilation_rate ** i
            padding = int((kernel_size * dilation - dilation) / 2)
            in_layer = weight_norm(
                nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size,
                          dilation=dilation, padding=padding), name="weight"
            )
            self.in_layers.append(in_layer)
            res_skip_channels = 2 * hidden_channels if i < n_layers - 1 else hidden_channels
            res_skip_layer = weight_norm(nn.Conv1d(hidden_channels, res_skip_channels, 1), name="weight")
            self.res_skip_layers.append(res_skip_layer)

    def forward(self, x, x_mask, g=None):
        output = torch.zeros_like(x)
        n_channels_tensor = torch.IntTensor([self.hidden_channels])
        if g is not None:
            g = self.cond_layer(g)
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g is not None:
                cond_offset = i * 2 * self.hidden_channels
                g_l = g[:, cond_offset: cond_offset + 2 * self.hidden_channels, :]
            else:
                g_l = torch.zeros_like(x_in)
            acts = fused_add_tanh_sigmoid_multiply(x_in, g_l, n_channels_tensor)
            acts = self.drop(acts)
            res_skip_acts = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                res_acts = res_skip_acts[:, : self.hidden_channels, :]
                x = (x + res_acts) * x_mask
                output = output + res_skip_acts[:, self.hidden_channels:, :]
            else:
                output = output + res_skip_acts
        return output * x_mask

    def remove_weight_norm(self):
        if self.gin_channels != 0:
            remove_weight_norm(self.cond_layer)
        for l in self.in_layers:
            remove_weight_norm(l)
        for l in self.res_skip_layers:
            remove_weight_norm(l)


def fused_add_tanh_sigmoid_multiply(input_a, input_b, n_channels):
    n_channels_int = n_channels[0]
    in_act = input_a + input_b
    t_act = torch.tanh(in_act[:, :n_channels_int, :])
    s_act = torch.sigmoid(in_act[:, n_channels_int:, :])
    return t_act * s_act


class ResidualCouplingLayer(nn.Module):
    def __init__(self, channels, hidden_channels, kernel_size, dilation_rate,
                 n_layers, gin_channels=0, mean_only=False):
        super().__init__()
        assert channels % 2 == 0
        self.half_channels = channels // 2
        self.mean_only = mean_only
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = WN(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
        self.post = nn.Conv1d(hidden_channels, self.half_channels * (2 - mean_only), 1)
        self.post.weight.data.zero_()
        self.post.bias.data.zero_()

    def forward(self, x, x_mask, g=None, reverse=False):
        x0, x1 = torch.split(x, [self.half_channels] * 2, 1)
        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask, g=g)
        stats = self.post(h) * x_mask
        if not self.mean_only:
            m, logs = torch.split(stats, [self.half_channels] * 2, 1)
        else:
            m = stats
            logs = torch.zeros_like(m)
        if not reverse:
            x1 = m + x1 * torch.exp(logs) * x_mask
            x = torch.cat([x0, x1], 1)
            logdet = torch.sum(logs, [1, 2])
            return x, logdet
        else:
            x1 = (x1 - m) * torch.exp(-logs) * x_mask
            x = torch.cat([x0, x1], 1)
            return x


class ResidualCouplingBlock(nn.Module):
    def __init__(self, channels, hidden_channels, kernel_size, dilation_rate,
                 n_layers, n_flows=4, gin_channels=0):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(
                ResidualCouplingLayer(channels, hidden_channels, kernel_size, dilation_rate,
                                       n_layers, gin_channels=gin_channels, mean_only=True)
            )
            self.flows.append(Flip())

    def forward(self, x, x_mask, g=None, reverse=False):
        if not reverse:
            for flow in self.flows:
                x, _ = flow(x, x_mask, g=g, reverse=reverse)
        else:
            for flow in reversed(self.flows):
                x = flow(x, x_mask, g=g, reverse=reverse)
        return x


class PosteriorEncoder(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels, kernel_size,
                 dilation_rate, n_layers, gin_channels=0):
        super().__init__()
        self.out_channels = out_channels
        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.enc = WN(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, g=None):
        x_mask = sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        h = self.pre(x) * x_mask
        h = self.enc(h, x_mask, g=g)
        stats = self.proj(h) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        logs = torch.clamp(logs, LOGS_CLAMP_MIN, LOGS_CLAMP_MAX)
        z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
        return z, m, logs, x_mask


class DDSConv(nn.Module):
    def __init__(self, channels, kernel_size, n_layers, p_dropout=0.0):
        super().__init__()
        self.n_layers = n_layers
        self.drop = nn.Dropout(p_dropout)
        self.convs_sep = nn.ModuleList()
        self.convs_1x1 = nn.ModuleList()
        self.norms_1 = nn.ModuleList()
        self.norms_2 = nn.ModuleList()
        for i in range(n_layers):
            dilation = kernel_size ** i
            padding = (kernel_size * dilation - dilation) // 2
            self.convs_sep.append(
                nn.Conv1d(channels, channels, kernel_size, groups=channels, dilation=dilation, padding=padding)
            )
            self.convs_1x1.append(nn.Conv1d(channels, channels, 1))
            self.norms_1.append(LayerNorm(channels))
            self.norms_2.append(LayerNorm(channels))

    def forward(self, x, x_mask, g=None):
        if g is not None:
            x = x + g
        for i in range(self.n_layers):
            y = self.convs_sep[i](x * x_mask)
            y = self.norms_1[i](y)
            y = F.gelu(y)
            y = self.convs_1x1[i](y)
            y = self.norms_2[i](y)
            y = F.gelu(y)
            y = self.drop(y)
            x = x + y
        return x * x_mask


class ElementwiseAffine(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.m = nn.Parameter(torch.zeros(channels, 1))
        self.logs = nn.Parameter(torch.zeros(channels, 1))

    def forward(self, x, x_mask, reverse=False, **kwargs):
        if not reverse:
            y = self.m + torch.exp(self.logs) * x
            y = y * x_mask
            logdet = torch.sum(self.logs * x_mask, [1, 2])
            return y, logdet
        else:
            x = (x - self.m) * torch.exp(-self.logs) * x_mask
            return x


class ConvFlow(nn.Module):
    def __init__(self, in_channels, filter_channels, kernel_size, n_layers,
                 num_bins=10, tail_bound=5.0):
        super().__init__()
        self.num_bins = num_bins
        self.tail_bound = tail_bound
        self.half_channels = in_channels // 2
        self.pre = nn.Conv1d(self.half_channels, filter_channels, 1)
        self.convs = DDSConv(filter_channels, kernel_size, n_layers, p_dropout=0.0)
        self.proj = nn.Conv1d(filter_channels, self.half_channels * (num_bins * 3 - 1), 1)
        self.proj.weight.data.zero_()
        self.proj.bias.data.zero_()

    def forward(self, x, x_mask, g=None, reverse=False):
        x0, x1 = torch.split(x, [self.half_channels] * 2, 1)
        h = self.pre(x0)
        h = self.convs(h, x_mask, g=g)
        h = self.proj(h) * x_mask
        b, c, t = x0.shape
        h = h.reshape(b, c, -1, t).permute(0, 1, 3, 2)
        unnorm_w = h[..., : self.num_bins] / math.sqrt(self.half_channels)
        unnorm_h = h[..., self.num_bins: 2 * self.num_bins] / math.sqrt(self.half_channels)
        unnorm_d = h[..., 2 * self.num_bins:]
        x1_out, logabsdet = piecewise_rational_quadratic_transform(
            x1, unnorm_w, unnorm_h, unnorm_d, inverse=reverse,
            tails="linear", tail_bound=self.tail_bound,
        )
        x = torch.cat([x0, x1_out], 1) * x_mask
        logdet = torch.sum(logabsdet * x_mask, [1, 2])
        if not reverse:
            return x, logdet
        else:
            return x


DEFAULT_MIN_BIN_WIDTH = 1e-3
DEFAULT_MIN_BIN_HEIGHT = 1e-3
DEFAULT_MIN_DERIVATIVE = 1e-3


def piecewise_rational_quadratic_transform(inputs, unnormalized_widths, unnormalized_heights,
                                            unnormalized_derivatives, inverse=False,
                                            tails=None, tail_bound=1.0,
                                            min_bin_width=DEFAULT_MIN_BIN_WIDTH,
                                            min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
                                            min_derivative=DEFAULT_MIN_DERIVATIVE):
    if tails is None:
        spline_fn = rational_quadratic_spline
        spline_kwargs = {}
    else:
        spline_fn = unconstrained_rational_quadratic_spline
        spline_kwargs = {"tails": tails, "tail_bound": tail_bound}
    outputs, logabsdet = spline_fn(
        inputs=inputs, unnormalized_widths=unnormalized_widths,
        unnormalized_heights=unnormalized_heights,
        unnormalized_derivatives=unnormalized_derivatives,
        inverse=inverse, min_bin_width=min_bin_width,
        min_bin_height=min_bin_height, min_derivative=min_derivative, **spline_kwargs
    )
    return outputs, logabsdet


def unconstrained_rational_quadratic_spline(inputs, unnormalized_widths, unnormalized_heights,
                                             unnormalized_derivatives, inverse=False,
                                             tails="linear", tail_bound=1.0,
                                             min_bin_width=DEFAULT_MIN_BIN_WIDTH,
                                             min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
                                             min_derivative=DEFAULT_MIN_DERIVATIVE):
    inside_interval_mask = (inputs >= -tail_bound) & (inputs <= tail_bound)
    outside_interval_mask = ~inside_interval_mask
    outputs = torch.zeros_like(inputs)
    logabsdet = torch.zeros_like(inputs)
    unnormalized_derivatives = F.pad(unnormalized_derivatives, [1, 1])
    constant = np.log(np.exp(1 - min_derivative) - 1)
    unnormalized_derivatives[..., 0] = constant
    unnormalized_derivatives[..., -1] = constant
    outputs[outside_interval_mask] = inputs[outside_interval_mask]
    logabsdet[outside_interval_mask] = 0
    if inside_interval_mask.any():
        out_i, logabsdet_i = rational_quadratic_spline(
            inputs=inputs[inside_interval_mask],
            unnormalized_widths=unnormalized_widths[inside_interval_mask, :],
            unnormalized_heights=unnormalized_heights[inside_interval_mask, :],
            unnormalized_derivatives=unnormalized_derivatives[inside_interval_mask, :],
            inverse=inverse, left=-tail_bound, right=tail_bound,
            bottom=-tail_bound, top=tail_bound,
            min_bin_width=min_bin_width, min_bin_height=min_bin_height,
            min_derivative=min_derivative,
        )
        outputs[inside_interval_mask] = out_i
        logabsdet[inside_interval_mask] = logabsdet_i
    return outputs, logabsdet


def rational_quadratic_spline(inputs, unnormalized_widths, unnormalized_heights,
                               unnormalized_derivatives, inverse=False, left=0.0,
                               right=1.0, bottom=0.0, top=1.0,
                               min_bin_width=DEFAULT_MIN_BIN_WIDTH,
                               min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
                               min_derivative=DEFAULT_MIN_DERIVATIVE):
    num_bins = unnormalized_widths.shape[-1]
    widths = F.softmax(unnormalized_widths, dim=-1)
    widths = min_bin_width + (1 - min_bin_width * num_bins) * widths
    cumwidths = torch.cumsum(widths, dim=-1)
    cumwidths = F.pad(cumwidths, pad=(1, 0), mode="constant", value=0.0)
    cumwidths = (right - left) * cumwidths + left
    cumwidths[..., 0] = left
    cumwidths[..., -1] = right
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    derivatives = min_derivative + F.softplus(unnormalized_derivatives)

    heights = F.softmax(unnormalized_heights, dim=-1)
    heights = min_bin_height + (1 - min_bin_height * num_bins) * heights
    cumheights = torch.cumsum(heights, dim=-1)
    cumheights = F.pad(cumheights, pad=(1, 0), mode="constant", value=0.0)
    cumheights = (top - bottom) * cumheights + bottom
    cumheights[..., 0] = bottom
    cumheights[..., -1] = top
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    if inverse:
        bin_idx = _searchsorted(cumheights, inputs)[..., None]
    else:
        bin_idx = _searchsorted(cumwidths, inputs)[..., None]

    input_cumwidths = cumwidths.gather(-1, bin_idx)[..., 0]
    input_bin_widths = widths.gather(-1, bin_idx)[..., 0]
    input_cumheights = cumheights.gather(-1, bin_idx)[..., 0]
    delta = heights / widths
    input_delta = delta.gather(-1, bin_idx)[..., 0]
    input_derivatives = derivatives.gather(-1, bin_idx)[..., 0]
    input_derivatives_plus_one = derivatives[..., 1:].gather(-1, bin_idx)[..., 0]
    input_heights = heights.gather(-1, bin_idx)[..., 0]

    if inverse:
        a = (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        ) + input_heights * (input_delta - input_derivatives)
        b = input_heights * input_derivatives - (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        )
        c = -input_delta * (inputs - input_cumheights)
        discriminant = b.pow(2) - 4 * a * c
        discriminant = torch.clamp(discriminant, min=0)
        root = (2 * c) / (-b - torch.sqrt(discriminant))
        outputs = root * input_bin_widths + input_cumwidths
        theta_one_minus_theta = root * (1 - root)
        denominator = input_delta + (
            (input_derivatives + input_derivatives_plus_one - 2 * input_delta) * theta_one_minus_theta
        )
        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_plus_one * root.pow(2)
            + 2 * input_delta * theta_one_minus_theta
            + input_derivatives * (1 - root).pow(2)
        )
        logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)
        return outputs, -logabsdet
    else:
        theta = (inputs - input_cumwidths) / input_bin_widths
        theta_one_minus_theta = theta * (1 - theta)
        numerator = input_heights * (input_delta * theta.pow(2) + input_derivatives * theta_one_minus_theta)
        denominator = input_delta + (
            (input_derivatives + input_derivatives_plus_one - 2 * input_delta) * theta_one_minus_theta
        )
        outputs = input_cumheights + numerator / denominator
        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_plus_one * theta.pow(2)
            + 2 * input_delta * theta_one_minus_theta
            + input_derivatives * (1 - theta).pow(2)
        )
        logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)
        return outputs, logabsdet


def _searchsorted(bin_locations, inputs, eps=1e-6):
    bin_locations[..., -1] += eps
    return torch.sum(inputs[..., None] >= bin_locations, dim=-1) - 1


class StochasticDurationPredictor(nn.Module):
    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout,
                 n_flows=4, gin_channels=0):
        super().__init__()
        filter_channels = in_channels
        self.log_flow = Log()
        self.flows = nn.ModuleList()
        self.flows.append(ElementwiseAffine(2))
        for _ in range(n_flows):
            self.flows.append(ConvFlow(2, filter_channels, kernel_size, n_layers=3))
            self.flows.append(Flip())

        self.post_pre = nn.Conv1d(1, filter_channels, 1)
        self.post_proj = nn.Conv1d(filter_channels, filter_channels, 1)
        self.post_convs = DDSConv(filter_channels, kernel_size, n_layers=3, p_dropout=p_dropout)
        self.post_flows = nn.ModuleList()
        self.post_flows.append(ElementwiseAffine(2))
        for _ in range(4):
            self.post_flows.append(ConvFlow(2, filter_channels, kernel_size, n_layers=3))
            self.post_flows.append(Flip())

        self.pre = nn.Conv1d(in_channels, filter_channels, 1)
        self.proj = nn.Conv1d(filter_channels, filter_channels, 1)
        self.convs = DDSConv(filter_channels, kernel_size, n_layers=3, p_dropout=p_dropout)
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, filter_channels, 1)

    def forward(self, x, x_mask, w=None, g=None, reverse=False, noise_scale=1.0):
        x = torch.detach(x)
        x = self.pre(x)
        if g is not None:
            g = torch.detach(g)
            x = x + self.cond(g)
        x = self.convs(x, x_mask)
        x = self.proj(x) * x_mask

        if not reverse:
            flows = self.flows
            assert w is not None
            logdet_tot_q = 0
            h_w = self.post_pre(w)
            h_w = self.post_convs(h_w, x_mask)
            h_w = self.post_proj(h_w) * x_mask
            e_q = torch.randn(w.size(0), 2, w.size(2), device=x.device, dtype=x.dtype) * x_mask
            z_q = e_q
            for flow in self.post_flows:
                z_q, logdet_q = flow(z_q, x_mask, g=(x + h_w))
                logdet_tot_q += logdet_q
            z_u, z1 = torch.split(z_q, [1, 1], 1)
            u = torch.sigmoid(z_u) * x_mask
            z0 = (w - u) * x_mask
            logdet_tot_q += torch.sum((F.logsigmoid(z_u) + F.logsigmoid(-z_u)) * x_mask, [1, 2])
            logq = torch.sum(-0.5 * (math.log(2 * math.pi) + (e_q ** 2)) * x_mask, [1, 2]) - logdet_tot_q

            logdet_tot = 0
            z0, logdet = self.log_flow(z0, x_mask)
            logdet_tot += logdet
            z = torch.cat([z0, z1], 1)
            for flow in flows:
                z, logdet = flow(z, x_mask, g=x, reverse=reverse)
                logdet_tot = logdet_tot + logdet
            nll = torch.sum(0.5 * (math.log(2 * math.pi) + (z ** 2)) * x_mask, [1, 2]) - logdet_tot
            return nll + logq
        else:
            flows = list(reversed(self.flows))
            flows = flows[:-2] + [flows[-1]]
            z = torch.randn(x.size(0), 2, x.size(2), device=x.device, dtype=x.dtype) * noise_scale
            for flow in flows:
                z = flow(z, x_mask, g=x, reverse=reverse)
            z0, z1 = torch.split(z, [1, 1], 1)
            logw = z0
            return logw


class Log(nn.Module):
    def forward(self, x, x_mask, reverse=False, **kwargs):
        if not reverse:
            y = torch.log(torch.clamp_min(x, 1e-5)) * x_mask
            logdet = torch.sum(-y, [1, 2])
            return y, logdet
        else:
            x = torch.exp(x) * x_mask
            return x


class DurationPredictor(nn.Module):
    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, gin_channels=0):
        super().__init__()
        self.drop = nn.Dropout(p_dropout)
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_1 = LayerNorm(filter_channels)
        self.conv_2 = nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_2 = LayerNorm(filter_channels)
        self.proj = nn.Conv1d(filter_channels, 1, 1)
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, in_channels, 1)

    def forward(self, x, x_mask, g=None):
        x = torch.detach(x)
        if g is not None:
            g = torch.detach(g)
            x = x + self.cond(g)
        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = self.norm_1(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        x = torch.relu(x)
        x = self.norm_2(x)
        x = self.drop(x)
        x = self.proj(x * x_mask)
        return x * x_mask


class ResBlock1(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d,
                                   padding=get_padding(kernel_size, d)))
            for d in dilation
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1,
                                   padding=get_padding(kernel_size, 1)))
            for _ in dilation
        ])

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self):
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)


class ResBlock2(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3)):
        super().__init__()
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d,
                                   padding=get_padding(kernel_size, d)))
            for d in dilation
        ])

    def forward(self, x):
        for c in self.convs:
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c(xt)
            x = xt + x
        return x

    def remove_weight_norm(self):
        for l in self.convs:
            remove_weight_norm(l)


class HiFiGANGenerator(nn.Module):
    def __init__(self, initial_channel, resblock_kernel_sizes=(3, 7, 11),
                 resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
                 upsample_rates=(8, 8, 2, 2), upsample_initial_channel=512,
                 upsample_kernel_sizes=(16, 16, 4, 4), gin_channels=0):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(weight_norm(
                nn.ConvTranspose1d(upsample_initial_channel // (2 ** i),
                                    upsample_initial_channel // (2 ** (i + 1)),
                                    k, u, padding=(k - u) // 2)
            ))
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock1(ch, k, d))
        self.conv_post = nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    def forward(self, x, g=None):
        x = self.conv_pre(x)
        if g is not None:
            x = x + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                rb = self.resblocks[i * self.num_kernels + j](x)
                xs = rb if xs is None else xs + rb
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x

    def remove_weight_norm(self):
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()


class DiscriminatorP(nn.Module):
    def __init__(self, period, kernel_size=5, stride=3, use_spectral_norm=False):
        super().__init__()
        self.period = period
        norm_f = weight_norm if not use_spectral_norm else spectral_norm
        self.convs = nn.ModuleList([
            norm_f(nn.Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size, 1), 0))),
            norm_f(nn.Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size, 1), 0))),
            norm_f(nn.Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size, 1), 0))),
            norm_f(nn.Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size, 1), 0))),
            norm_f(nn.Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(get_padding(kernel_size, 1), 0))),
        ])
        self.conv_post = norm_f(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)
        for l in self.convs:
            x = l(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class DiscriminatorS(nn.Module):
    def __init__(self, use_spectral_norm=False):
        super().__init__()
        norm_f = weight_norm if not use_spectral_norm else spectral_norm
        self.convs = nn.ModuleList([
            norm_f(nn.Conv1d(1, 16, 15, 1, padding=7)),
            norm_f(nn.Conv1d(16, 64, 41, 4, groups=4, padding=20)),
            norm_f(nn.Conv1d(64, 256, 41, 16, groups=16, padding=20)),
            norm_f(nn.Conv1d(256, 1024, 41, 16, groups=64, padding=20)),
            norm_f(nn.Conv1d(1024, 1024, 41, 4, groups=256, padding=20)),
            norm_f(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
        ])
        self.conv_post = norm_f(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        fmap = []
        for l in self.convs:
            x = l(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, use_spectral_norm=False, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        discs = [DiscriminatorS(use_spectral_norm=use_spectral_norm)]
        discs += [DiscriminatorP(p, use_spectral_norm=use_spectral_norm) for p in periods]
        self.discriminators = nn.ModuleList(discs)

    def forward(self, y, y_hat):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class SynthesizerTrn(nn.Module):
    def __init__(self, n_vocab, spec_channels, segment_size, inter_channels=192,
                 hidden_channels=192, ffn_channels=768, n_heads=8, n_enc_layers=8,
                 kernel_size=3, p_dropout=0.1, window_size=6,
                 resblock_kernel_sizes=(3, 7, 11),
                 resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
                 upsample_rates=(8, 8, 2, 2), upsample_initial_channel=512,
                 upsample_kernel_sizes=(16, 16, 4, 4), n_speakers=0, gin_channels=0,
                 use_sdp=True):
        super().__init__()
        self.n_vocab = n_vocab
        self.spec_channels = spec_channels
        self.inter_channels = inter_channels
        self.segment_size = segment_size
        self.n_speakers = n_speakers
        self.gin_channels = gin_channels
        self.use_sdp = use_sdp

        self.enc_p = ConformerTextEncoder(
            n_vocab, inter_channels, hidden_channels, ffn_channels,
            n_heads=n_heads, n_layers=n_enc_layers, kernel_size=31, dropout=p_dropout,
            window_size=window_size,
        )
        self.dec = HiFiGANGenerator(
            inter_channels, resblock_kernel_sizes, resblock_dilation_sizes,
            upsample_rates, upsample_initial_channel, upsample_kernel_sizes,
            gin_channels=gin_channels
        )
        self.enc_q = PosteriorEncoder(
            spec_channels, inter_channels, hidden_channels, 5, 1, 16, gin_channels=gin_channels
        )
        self.flow = ResidualCouplingBlock(
            inter_channels, hidden_channels, 5, 1, 4, gin_channels=gin_channels
        )
        if use_sdp:
            self.dp = StochasticDurationPredictor(inter_channels, 192, 3, 0.5, 4, gin_channels=gin_channels)
        else:
            self.dp = DurationPredictor(inter_channels, 256, 3, 0.5, gin_channels=gin_channels)

        if n_speakers > 1:
            self.emb_g = nn.Embedding(n_speakers, gin_channels)

    def forward(self, x, x_lengths, y, y_lengths, sid=None):
        x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths)
        if self.n_speakers > 1:
            g = self.emb_g(sid).unsqueeze(-1)
        else:
            g = None
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)
        z_p = self.flow(z, y_mask, g=g)

        with torch.no_grad():
            m_p_f = m_p.float()
            logs_p_f = logs_p.float()
            z_p_f = z_p.float()
            s_p_sq_r = torch.exp(-2 * logs_p_f)
            neg_cent1 = torch.sum(-0.5 * math.log(2 * math.pi) - logs_p_f, [1], keepdim=True)
            neg_cent2 = torch.matmul(-0.5 * (z_p_f ** 2).transpose(1, 2), s_p_sq_r)
            neg_cent3 = torch.matmul(z_p_f.transpose(1, 2), (m_p_f * s_p_sq_r))
            neg_cent4 = torch.sum(-0.5 * (m_p_f ** 2) * s_p_sq_r, [1], keepdim=True)
            neg_cent = neg_cent1 + neg_cent2 + neg_cent3 + neg_cent4
            neg_cent = torch.nan_to_num(neg_cent, nan=-1e4, posinf=1e4, neginf=-1e4)
            attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
            attn = maximum_path(neg_cent, attn_mask.squeeze(1)).unsqueeze(1).detach()

        w = attn.sum(2)
        if self.use_sdp:
            l_length = self.dp(x, x_mask, w, g=g)
            l_length = l_length / torch.sum(x_mask)
        else:
            logw_ = torch.log(w + 1e-6) * x_mask
            logw = self.dp(x, x_mask, g=g)
            l_length = torch.sum((logw - logw_) ** 2, [1, 2]) / torch.sum(x_mask)

        attn2 = attn.squeeze(1)
        m_p = torch.matmul(attn2, m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn2, logs_p.transpose(1, 2)).transpose(1, 2)

        z_slice, ids_slice = rand_slice_segments(z, y_lengths, self.segment_size)
        o = self.dec(z_slice, g=g)
        return (o, l_length, attn, ids_slice, x_mask, y_mask,
                (z, z_p, m_p, logs_p, m_q, logs_q))

    @torch.no_grad()
    def infer(self, x, x_lengths, sid=None, noise_scale=0.667, length_scale=1.0,
              noise_scale_w=0.8, max_len=None):
        x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths)
        if self.n_speakers > 1:
            g = self.emb_g(sid).unsqueeze(-1)
        else:
            g = None

        if self.use_sdp:
            logw = self.dp(x, x_mask, g=g, reverse=True, noise_scale=noise_scale_w)
        else:
            logw = self.dp(x, x_mask, g=g)
        logw = torch.nan_to_num(logw, nan=0.0, posinf=4.0, neginf=-4.0)
        w = torch.exp(logw) * x_mask * length_scale
        w_ceil = torch.ceil(w)
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_mask = sequence_mask(y_lengths, None).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
        attn = generate_path(w_ceil, attn_mask)

        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
        z = self.flow(z_p, y_mask, g=g, reverse=True)
        o = self.dec((z * y_mask)[:, :, :max_len], g=g)
        return o, attn, y_mask, (z, z_p, m_p, logs_p)

    @torch.no_grad()
    def infer_streaming(self, x, x_lengths, chunk_size=60, overlap=12, sid=None,
                         noise_scale=0.667, length_scale=1.0, noise_scale_w=0.8):
        x_enc, m_p, logs_p, x_mask = self.enc_p(x, x_lengths)
        if self.n_speakers > 1:
            g = self.emb_g(sid).unsqueeze(-1)
        else:
            g = None
        if self.use_sdp:
            logw = self.dp(x_enc, x_mask, g=g, reverse=True, noise_scale=noise_scale_w)
        else:
            logw = self.dp(x_enc, x_mask, g=g)
        logw = torch.nan_to_num(logw, nan=0.0, posinf=4.0, neginf=-4.0)
        w = torch.exp(logw) * x_mask * length_scale
        w_ceil = torch.ceil(w)
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_mask = sequence_mask(y_lengths, None).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
        attn = generate_path(w_ceil, attn_mask)

        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)
        z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
        z = self.flow(z_p, y_mask, g=g, reverse=True)

        hop = self._infer_hop_length()
        total_len = z.size(2)

        if total_len <= chunk_size:
            audio = self.dec(z, g=g)
            return audio, attn, y_mask

        starts = list(range(0, total_len, chunk_size))
        chunks = []
        for pos in starts:
            end = min(pos + chunk_size, total_len)
            ctx_start = max(0, pos - overlap)
            ctx_end = min(total_len, end + overlap)
            z_chunk = z[:, :, ctx_start:ctx_end]
            o_chunk = self.dec(z_chunk, g=g)
            chunks.append({
                "audio": o_chunk,
                "abs_start": ctx_start * hop,
                "abs_end": ctx_start * hop + o_chunk.size(2),
            })

        out = chunks[0]["audio"]
        out_abs_start = chunks[0]["abs_start"]
        for i in range(1, len(chunks)):
            cur = chunks[i]
            prev_abs_end = out_abs_start + out.size(2)
            ov_start = max(out_abs_start, cur["abs_start"])
            ov_end = min(prev_abs_end, cur["abs_end"])
            xfade = max(0, ov_end - ov_start)

            if xfade <= 0:
                out = torch.cat([out, cur["audio"]], dim=2)
                continue

            prev_head_len = ov_start - out_abs_start
            prev_head = out[:, :, :prev_head_len]
            prev_tail = out[:, :, prev_head_len: prev_head_len + xfade]

            cur_head_offset = ov_start - cur["abs_start"]
            cur_head = cur["audio"][:, :, cur_head_offset: cur_head_offset + xfade]
            cur_tail = cur["audio"][:, :, cur_head_offset + xfade:]

            fade_out = torch.linspace(1.0, 0.0, xfade, device=out.device, dtype=out.dtype)
            fade_in = torch.linspace(0.0, 1.0, xfade, device=out.device, dtype=out.dtype)
            blended = prev_tail * fade_out + cur_head * fade_in

            out = torch.cat([prev_head, blended, cur_tail], dim=2)
            out_abs_start = out_abs_start

        return out, attn, y_mask

    def _infer_hop_length(self):
        prod = 1
        for u in [8, 8, 2, 2]:
            prod *= u
        return prod

    def remove_weight_norm(self):
        self.dec.remove_weight_norm()
        for flow in self.flow.flows:
            if hasattr(flow, "enc"):
                flow.enc.remove_weight_norm()


def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            rl = rl.float().detach()
            gl = gl.float()
            loss += torch.mean(torch.abs(rl - gl))
    return loss * 2


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        dr = dr.float()
        dg = dg.float()
        r_loss = torch.mean((1 - dr) ** 2)
        g_loss = torch.mean(dg ** 2)
        loss += r_loss + g_loss
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())
    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    loss = 0
    gen_losses = []
    for dg in disc_outputs:
        dg = dg.float()
        l = torch.mean((1 - dg) ** 2)
        gen_losses.append(l)
        loss += l
    return loss, gen_losses


def mel_spectrogram_loss(y_mel, y_hat_mel):
    return F.l1_loss(y_mel, y_hat_mel)


class MelSpectrogramExtractor(nn.Module):
    def __init__(self, sample_rate=22050, n_fft=1024, hop_length=256, win_length=1024,
                 n_mels=80, f_min=0.0, f_max=11000.0):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length,
            win_length=win_length, n_mels=n_mels, f_min=f_min, f_max=f_max,
            power=1.0, center=False, pad=(n_fft - hop_length) // 2,
        )

    def forward(self, wav):
        mel = self.mel(wav)
        mel = torch.log(torch.clamp(mel, min=1e-5))
        return mel


class LinearSpectrogramExtractor(nn.Module):
    def __init__(self, n_fft=1024, hop_length=256, win_length=1024):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length))

    def forward(self, wav):
        pad = (self.n_fft - self.hop_length) // 2
        wav = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec = torch.stft(
            wav, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length,
            window=self.window, center=False, pad_mode="reflect",
            normalized=False, onesided=True, return_complex=True,
        )
        spec = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
        return spec


class UrduTTSDataset(Dataset):
    def __init__(self, metadata_path, wavs_dir, tokenizer, sample_rate=22050,
                 n_fft=1024, hop_length=256, win_length=1024, min_text_len=1, max_text_len=600):
        self.wavs_dir = wavs_dir
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.spec_extractor = LinearSpectrogramExtractor(n_fft, hop_length, win_length)
        self.items = []
        skipped_missing = 0

        for row in read_metadata_csv(metadata_path):
            audio_name = f"{row['id']}.wav"
            check_path = audio_name if os.path.isabs(audio_name) else os.path.join(wavs_dir, audio_name)
            if not os.path.isfile(check_path):
                skipped_missing += 1
                continue
            ids = tokenizer.encode(row["text"])
            if len(ids) < min_text_len or len(ids) > max_text_len:
                continue
            self.items.append((audio_name, ids))

        if skipped_missing > 0:
            print(f"[UrduTTSDataset] Warning: skipped {skipped_missing} entries with missing wav files.")
        print(f"[UrduTTSDataset] Loaded {len(self.items)} usable entries.")

    def __len__(self):
        return len(self.items)

    def _load_wav(self, wav_name):
        path = wav_name if os.path.isabs(wav_name) else os.path.join(self.wavs_dir, wav_name)
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T)
        if wav.size(0) > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        return wav

    def __getitem__(self, idx):
        wav_name, ids = self.items[idx]
        wav = self._load_wav(wav_name)
        spec = self.spec_extractor(wav).squeeze(0)
        text = torch.LongTensor(ids)
        return text, spec, wav.squeeze(0)


def collate_fn(batch, pad_id=0):
    batch = sorted(batch, key=lambda x: x[1].size(1), reverse=True)
    text_lengths = torch.LongTensor([b[0].size(0) for b in batch])
    spec_lengths = torch.LongTensor([b[1].size(1) for b in batch])
    wav_lengths = torch.LongTensor([b[2].size(0) for b in batch])

    max_text_len = text_lengths.max().item()
    max_spec_len = spec_lengths.max().item()
    max_wav_len = wav_lengths.max().item()
    spec_ch = batch[0][1].size(0)

    text_padded = torch.full((len(batch), max_text_len), pad_id, dtype=torch.long)
    spec_padded = torch.zeros(len(batch), spec_ch, max_spec_len)
    wav_padded = torch.zeros(len(batch), max_wav_len)

    for i, (text, spec, wav) in enumerate(batch):
        text_padded[i, : text.size(0)] = text
        spec_padded[i, :, : spec.size(1)] = spec
        wav_padded[i, : wav.size(0)] = wav

    return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths


def build_dataloader(metadata_path, wavs_dir, tokenizer, batch_size=16, num_workers=4,
                      sample_rate=22050, n_fft=1024, hop_length=256, win_length=1024, shuffle=True):
    dataset = UrduTTSDataset(metadata_path, wavs_dir, tokenizer, sample_rate, n_fft, hop_length, win_length)
    collate = functools.partial(collate_fn, pad_id=tokenizer.pad_id)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        collate_fn=collate,
        drop_last=True, pin_memory=True,
    )
    return dataset, loader


@dataclass
class TrainConfig:
    metadata_path: str = "dataset/metadata_ipa.csv"
    wavs_dir: str = "dataset/wav"
    out_dir: str = "vitsiboy_checkpoints"
    sample_rate: int = 24000
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 12000.0
    segment_size: int = 8192
    batch_size: int = 16
    num_workers: int = 0
    epochs: int = 500
    lr: float = 2e-4
    betas: Tuple[float, float] = (0.8, 0.99)
    eps: float = 1e-9
    lr_decay: float = 0.999875
    c_mel: float = 70.0
    c_kl: float = 1.0
    kl_warmup_steps: int = 0
    health_every: int = 2000
    grad_clip: float = 5.0
    c_fm: float = 1.5
    ema_decay: float = 0.999
    log_every: int = 50
    save_every: int = 1000
    best_min_gap: int = 200
    fp16: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer_mode: str = "ipa"


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.device = next(model.parameters()).device
        self.shadow = {k: v.detach().clone().to(self.device) for k, v in model.state_dict().items()}

    def update(self, model):
        with torch.no_grad():
            msd = model.state_dict()
            for k in self.shadow:
                v = msd[k].detach()
                if v.device != self.shadow[k].device:
                    v = v.to(self.shadow[k].device)
                if self.shadow[k].dtype.is_floating_point:
                    self.shadow[k].mul_(self.decay).add_(v, alpha=1 - self.decay)
                else:
                    self.shadow[k] = v.clone()

    def state_dict(self):
        return self.shadow

    def load_state_dict_lenient(self, state_dict, tag="ema"):
        kept, skipped = 0, []
        for k, v in state_dict.items():
            if k in self.shadow and self.shadow[k].shape == v.shape:
                self.shadow[k] = v.clone().to(self.device)
                kept += 1
            else:
                skipped.append(k)
        if skipped:
            preview = ", ".join(skipped[:8]) + (" ..." if len(skipped) > 8 else "")
            print(f"[EMA:{tag}] kept {kept} tensors from checkpoint, "
                  f"re-initialized {len(skipped)} incompatible ones: {preview}")

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)


def load_state_dict_lenient(model, ckpt_state_dict, tag="model"):
    model_state = model.state_dict()
    to_load = {}
    skipped = []
    for k, v in ckpt_state_dict.items():
        if k in model_state and model_state[k].shape == v.shape:
            to_load[k] = v
        else:
            skipped.append(k)
    missing_new = [k for k in model_state.keys() if k not in ckpt_state_dict]
    model_state.update(to_load)
    model.load_state_dict(model_state)
    print(f"[load_state_dict_lenient:{tag}] loaded {len(to_load)}/{len(model_state)} tensors from checkpoint.")
    if skipped:
        preview = ", ".join(skipped[:8]) + (" ..." if len(skipped) > 8 else "")
        print(f"[load_state_dict_lenient:{tag}] skipped {len(skipped)} shape-mismatched tensors: {preview}")
    if missing_new:
        preview = ", ".join(missing_new[:8]) + (" ..." if len(missing_new) > 8 else "")
        print(f"[load_state_dict_lenient:{tag}] {len(missing_new)} tensors had no counterpart in checkpoint: {preview}")
    return skipped


def save_checkpoint(path, model_g, model_d, optim_g, optim_d, step, epoch,
                     scheduler_g=None, scheduler_d=None, ema_g=None,
                     tokenizer_symbols=None, tokenizer_mode="ipa"):
    payload = {
        "model_g": model_g.state_dict(),
        "model_d": model_d.state_dict(),
        "optim_g": optim_g.state_dict(),
        "optim_d": optim_d.state_dict(),
        "step": step,
        "epoch": epoch,
        "tokenizer_mode": tokenizer_mode,
    }
    if scheduler_g is not None:
        payload["scheduler_g"] = scheduler_g.state_dict()
    if scheduler_d is not None:
        payload["scheduler_d"] = scheduler_d.state_dict()
    if ema_g is not None:
        payload["model_g_ema"] = ema_g.state_dict()
    if tokenizer_symbols is not None:
        payload["tokenizer_symbols"] = list(tokenizer_symbols)

    tmp_path = path + ".tmp"
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
        return True
    except Exception as e:
        print(f"[save_checkpoint] WARNING: failed to save checkpoint to '{path}': {e}")
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return False


def reset_mismatched_optimizer_state(optimizer, tag="optim"):
    reset_count = 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            state = optimizer.state.get(p, None)
            if not state:
                continue
            bad = False
            for key in ("exp_avg", "exp_avg_sq"):
                if key in state and state[key].shape != p.shape:
                    bad = True
                    break
            if bad:
                optimizer.state[p] = {}
                reset_count += 1
    if reset_count:
        print(f"[load_checkpoint:{tag}] Reset optimizer state for {reset_count} parameter(s) with shape-mismatched Adam buffers.")
    else:
        print(f"[load_checkpoint:{tag}] No shape-mismatched optimizer state found.")


def load_checkpoint(path, model_g, model_d, optim_g=None, optim_d=None, ema_g=None,
                     scheduler_g=None, scheduler_d=None, force_lr=None):
    ckpt = torch.load(path, map_location="cpu")
    load_state_dict_lenient(model_g, ckpt["model_g"], tag="model_g")
    load_state_dict_lenient(model_d, ckpt["model_d"], tag="model_d")

    if optim_g is not None and "optim_g" in ckpt:
        try:
            optim_g.load_state_dict(ckpt["optim_g"])
        except Exception as e:
            print(f"[load_checkpoint] Could not restore optim_g state ({e})")
        reset_mismatched_optimizer_state(optim_g, tag="optim_g")
    if optim_d is not None and "optim_d" in ckpt:
        try:
            optim_d.load_state_dict(ckpt["optim_d"])
        except Exception as e:
            print(f"[load_checkpoint] Could not restore optim_d state ({e})")
        reset_mismatched_optimizer_state(optim_d, tag="optim_d")

    if force_lr is not None:
        if optim_g is not None:
            for pg in optim_g.param_groups:
                pg["lr"] = force_lr
                if "initial_lr" in pg:
                    pg["initial_lr"] = force_lr
        if optim_d is not None:
            for pg in optim_d.param_groups:
                pg["lr"] = force_lr
                if "initial_lr" in pg:
                    pg["initial_lr"] = force_lr
        print(f"[load_checkpoint] Forced optimizer LR to {force_lr} (overriding checkpoint/scheduler LR).")

    if scheduler_g is not None and "scheduler_g" in ckpt:
        try:
            scheduler_g.load_state_dict(ckpt["scheduler_g"])
            if force_lr is not None:
                scheduler_g.base_lrs = [force_lr for _ in scheduler_g.base_lrs]
            print("[load_checkpoint] Restored scheduler_g state from checkpoint.")
        except Exception as e:
            print(f"[load_checkpoint] Could not restore scheduler_g state ({e})")
    if scheduler_d is not None and "scheduler_d" in ckpt:
        try:
            scheduler_d.load_state_dict(ckpt["scheduler_d"])
            if force_lr is not None:
                scheduler_d.base_lrs = [force_lr for _ in scheduler_d.base_lrs]
            print("[load_checkpoint] Restored scheduler_d state from checkpoint.")
        except Exception as e:
            print(f"[load_checkpoint] Could not restore scheduler_d state ({e})")

    if ema_g is not None:
        if "model_g_ema" in ckpt:
            ema_g.load_state_dict_lenient(ckpt["model_g_ema"], tag="model_g_ema")
        else:
            ema_g.load_state_dict_lenient(ckpt["model_g"], tag="model_g_ema(fallback)")

    tokenizer_symbols = ckpt.get("tokenizer_symbols", None)
    tokenizer_mode = ckpt.get("tokenizer_mode", "ipa")
    return ckpt.get("step", 0), ckpt.get("epoch", 0), tokenizer_symbols, tokenizer_mode


def snapshot_bn_buffers(model):
    return {
        name: buf.detach().clone()
        for name, buf in model.named_buffers()
        if "running_mean" in name or "running_var" in name or "num_batches_tracked" in name
    }


def restore_bn_buffers(model, snapshot):
    buffers = dict(model.named_buffers())
    for name, val in snapshot.items():
        buffers[name].copy_(val)



@torch.no_grad()
def encoder_health(net_g, items, device, n_items=64):
    """Text encoder sehatmand hai ya nahi: alag tokens ke output ek dusre se kitne alag hain.
    ratio = between-token std / within-token std.  Collapse ho to ratio < 1 rehta hai."""
    was_training = net_g.training
    net_g.eval()
    per = {}
    for _, ids in items[:n_items]:
        x = torch.LongTensor(ids).unsqueeze(0).to(device)
        xl = torch.LongTensor([len(ids)]).to(device)
        _, m, _, _ = net_g.enc_p(x, xl)
        for i, t in enumerate(ids):
            per.setdefault(t, []).append(m[0, :, i].float().cpu())
    net_g.train(was_training)
    ok = [torch.stack(v) for v in per.values() if len(v) >= 5]
    if len(ok) < 5:
        return None
    within = torch.stack([v.std(0).mean() for v in ok]).mean().item()
    between = torch.stack([v.mean(0) for v in ok]).std(0).mean().item()
    return between, within, between / max(within, 1e-8)


def train(cfg: TrainConfig, resume_path: Optional[str] = None):
    os.makedirs(cfg.out_dir, exist_ok=True)
    print(f"[train] Using metadata_path: {os.path.abspath(cfg.metadata_path)}")
    print(f"[train] Using wavs_dir: {os.path.abspath(cfg.wavs_dir)}")
    if not os.path.isfile(cfg.metadata_path):
        raise FileNotFoundError(
            f"metadata_path '{cfg.metadata_path}' does not exist."
        )

    ckpt_symbols = None
    ckpt_tok_mode_peek = None
    if resume_path is not None and os.path.exists(resume_path):
        _peek = torch.load(resume_path, map_location="cpu")
        ckpt_symbols = _peek.get("tokenizer_symbols", None)
        ckpt_tok_mode_peek = _peek.get("tokenizer_mode", None)
        del _peek

    if cfg.tokenizer_mode == "ipa":
        if ckpt_symbols is not None and ckpt_tok_mode_peek == "ipa":
            tokenizer = IPATokenizer.from_symbols(ckpt_symbols)
            print(f"[train] Resuming: reusing tokenizer vocab embedded in checkpoint "
                  f"'{resume_path}' ({tokenizer.vocab_size()} symbols) instead of "
                  f"rebuilding from metadata -- enc_p.emb.weight will stay fully aligned, "
                  f"no re-init.")
        else:
            print("[train] Using IPATokenizer (phoneme-level, espeak-ng pre-processed).")
            tokenizer = IPATokenizer.build_from_metadata(cfg.metadata_path)
    else:
        if ckpt_symbols is not None and ckpt_tok_mode_peek == "grapheme":
            tokenizer = UrduGraphemeTokenizer.from_symbols(ckpt_symbols)
            print(f"[train] Resuming: reusing tokenizer vocab embedded in checkpoint "
                  f"'{resume_path}' ({tokenizer.vocab_size()} symbols) instead of "
                  f"rebuilding from metadata -- enc_p.emb.weight will stay fully aligned, "
                  f"no re-init.")
        else:
            print("[train] Using UrduGraphemeTokenizer (character / grapheme-cluster).")
            tokenizer = UrduGraphemeTokenizer.build_from_metadata(cfg.metadata_path)

    dataset, loader = build_dataloader(
        cfg.metadata_path, cfg.wavs_dir, tokenizer, batch_size=cfg.batch_size,
        num_workers=cfg.num_workers, sample_rate=cfg.sample_rate, n_fft=cfg.n_fft,
        hop_length=cfg.hop_length, win_length=cfg.win_length,
    )
    device = torch.device(cfg.device)

    spec_channels = cfg.n_fft // 2 + 1
    net_g = SynthesizerTrn(
        n_vocab=tokenizer.vocab_size(), spec_channels=spec_channels,
        segment_size=cfg.segment_size // cfg.hop_length,
    ).to(device)
    net_d = MultiPeriodDiscriminator().to(device)

    optim_g = torch.optim.AdamW(net_g.parameters(), lr=cfg.lr, betas=cfg.betas, eps=cfg.eps)
    optim_d = torch.optim.AdamW(net_d.parameters(), lr=cfg.lr, betas=cfg.betas, eps=cfg.eps)

    mel_extractor = MelSpectrogramExtractor(
        cfg.sample_rate, cfg.n_fft, cfg.hop_length, cfg.win_length, cfg.n_mels, cfg.f_min, cfg.f_max
    ).to(device)

    scaler_g = GradScaler(device.type, enabled=cfg.fp16)
    scaler_d = GradScaler(device.type, enabled=cfg.fp16)
    ema_g = EMA(net_g, decay=cfg.ema_decay)

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=cfg.lr_decay)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=cfg.lr_decay)

    step = 0
    start_epoch = 0
    step_at_resume = 0
    best_loss = float("inf")
    last_best_step = -10**9
    if resume_path is not None and os.path.exists(resume_path):
        step, start_epoch, ckpt_symbols, ckpt_tok_mode = load_checkpoint(
            resume_path, net_g, net_d, optim_g, optim_d, ema_g=ema_g,
            scheduler_g=scheduler_g, scheduler_d=scheduler_d, force_lr=cfg.lr,
        )
        step_at_resume = step
        if ckpt_tok_mode != cfg.tokenizer_mode:
            print(f"[train] WARNING: checkpoint tokenizer_mode '{ckpt_tok_mode}' "
                  f"differs from current '{cfg.tokenizer_mode}'.")
        elif ckpt_symbols is not None and hasattr(tokenizer, 'symbols') \
                and ckpt_symbols != tokenizer.symbols:
            print("[train] NOTE: checkpoint tokenizer vocab differs from freshly built vocab.")

        print(f"Resumed from {resume_path} at step {step}, epoch {start_epoch}, lr set to {cfg.lr}")
    elif resume_path is not None:
        print(f"[warning] resume checkpoint '{resume_path}' not found — starting training from scratch.")

    net_g.train()
    net_d.train()

    for epoch in range(start_epoch, cfg.epochs):
        pbar = tqdm(loader, desc=f"epoch {epoch}", unit="batch")
        for batch in pbar:
            text, text_lengths, spec, spec_lengths, wav, wav_lengths = batch
            text = text.to(device, non_blocking=True)
            text_lengths = text_lengths.to(device, non_blocking=True)
            spec = spec.to(device, non_blocking=True)
            spec_lengths = spec_lengths.to(device, non_blocking=True)
            wav = wav.to(device, non_blocking=True).unsqueeze(1)

            if not torch.isfinite(spec).all() or not torch.isfinite(wav).all():
                pbar.write(f"[train] non-finite input data at step {step}, skipping batch entirely")
                step += 1
                continue

            bn_snapshot = snapshot_bn_buffers(net_g)

            with autocast(device.type, enabled=cfg.fp16):
                (y_hat, l_length, attn, ids_slice, x_mask, y_mask,
                 (z, z_p, m_p, logs_p, m_q, logs_q)) = net_g(text, text_lengths, spec, spec_lengths)

                mel = mel_extractor(wav.squeeze(1))
                y_mel = slice_segments(mel, ids_slice, cfg.segment_size // cfg.hop_length)
                y_hat_mel = mel_extractor(y_hat.squeeze(1))
                y = slice_segments(wav, ids_slice * cfg.hop_length, cfg.segment_size)

                y_d_hat_r, y_d_hat_g, _, _ = net_d(y, y_hat.detach())
                loss_disc, _, _ = discriminator_loss(y_d_hat_r, y_d_hat_g)

            if not torch.isfinite(loss_disc):
                pbar.write(f"[train] non-finite loss_disc at step {step}, skipping this step and restoring BatchNorm buffers")
                restore_bn_buffers(net_g, bn_snapshot)
                optim_d.zero_grad()
                optim_g.zero_grad()
                step += 1
                continue

            optim_d.zero_grad()
            scaler_d.scale(loss_disc).backward()
            scaler_d.unscale_(optim_d)
            torch.nn.utils.clip_grad_norm_(net_d.parameters(), cfg.grad_clip)
            scaler_d.step(optim_d)
            scaler_d.update()

            with autocast(device.type, enabled=cfg.fp16):
                y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y, y_hat)
                loss_dur = torch.sum(l_length.float())
                loss_mel = mel_spectrogram_loss(y_mel, y_hat_mel) * cfg.c_mel
                steps_since_resume = step - step_at_resume
                kl_scale = min(1.0, step / max(1, cfg.kl_warmup_steps)) if cfg.kl_warmup_steps > 0 else 1.0
                loss_kl = kl_divergence(m_p, logs_p, m_q, logs_q, z_p, logs_q, y_mask) * cfg.c_kl * kl_scale
                loss_fm = feature_loss(fmap_r, fmap_g) * cfg.c_fm
                loss_gen, _ = generator_loss(y_d_hat_g)
                loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl + loss_dur
            if not torch.isfinite(loss_gen_all):
                pbar.write(f"[train] non-finite loss_gen_all at step {step}, skipping this step and restoring BatchNorm buffers")
                restore_bn_buffers(net_g, bn_snapshot)
                optim_g.zero_grad()
                step += 1
                continue

            optim_g.zero_grad()
            scaler_g.scale(loss_gen_all).backward()
            scaler_g.unscale_(optim_g)
            torch.nn.utils.clip_grad_norm_(net_g.parameters(), cfg.grad_clip)
            scaler_g.step(optim_g)
            scaler_g.update()
            ema_g.update(net_g)

            pbar.set_postfix({
                "d": f"{loss_disc.item():.3f}",
                "g": f"{loss_gen.item():.3f}",
                "mel": f"{loss_mel.item():.3f}",
                "kl": f"{loss_kl.item():.3f}",
                "dur": f"{loss_dur.item():.3f}",
            })

            if step % cfg.log_every == 0:
                pbar.write(
                    f"epoch {epoch} step {step} | "
                    f"loss_disc {loss_disc.item():.4f} loss_gen {loss_gen.item():.4f} "
                    f"loss_mel {loss_mel.item():.4f} loss_kl {loss_kl.item():.4f} "
                    f"loss_dur {loss_dur.item():.4f} loss_fm {loss_fm.item():.4f}"
                )

            current_mel_loss = loss_mel.item()
            if False and current_mel_loss < best_loss and (step - last_best_step) >= cfg.best_min_gap:
                best_loss = current_mel_loss
                last_best_step = step
                best_path = os.path.join(cfg.out_dir, "vitsiboy_best.pt")
                saved_ok = save_checkpoint(best_path, net_g, net_d, optim_g, optim_d, step, epoch,
                                            scheduler_g=scheduler_g, scheduler_d=scheduler_d, ema_g=ema_g,
                                            tokenizer_symbols=tokenizer.symbols,
                                            tokenizer_mode=cfg.tokenizer_mode)
                if saved_ok:
                    pbar.write(f"New best (mel_loss={best_loss:.4f}) saved: {best_path}")

            if step % cfg.save_every == 0 and step > 0:
                ckpt_path = os.path.join(cfg.out_dir, f"vitsiboy_ckpt_{step}.pt")
                saved_ok = save_checkpoint(ckpt_path, net_g, net_d, optim_g, optim_d, step, epoch,
                                            scheduler_g=scheduler_g, scheduler_d=scheduler_d, ema_g=ema_g,
                                            tokenizer_symbols=tokenizer.symbols,
                                            tokenizer_mode=cfg.tokenizer_mode)
                if saved_ok:
                    pbar.write(f"Saved checkpoint: {ckpt_path}")

            if cfg.health_every > 0 and step % cfg.health_every == 0 and step > 0:
                h = encoder_health(net_g, dataset.items, device)
                if h is not None:
                    pbar.write(f"[health] step {step} | text-encoder between={h[0]:.4f} within={h[1]:.4f} ratio={h[2]:.2f}")
                    if step >= 10000 and h[2] < 1.0:
                        pbar.write("[health] WARNING: ratio < 1.0 -- text encoder shayad text ko ignore kar raha hai. Training rok kar dekhein.")

            step += 1

        scheduler_g.step()
        scheduler_d.step()

    final_path = os.path.join(cfg.out_dir, "vitsiboy_final.pt")
    final_saved_ok = save_checkpoint(final_path, net_g, net_d, optim_g, optim_d, step, cfg.epochs,
                                      scheduler_g=scheduler_g, scheduler_d=scheduler_d, ema_g=ema_g,
                                      tokenizer_symbols=tokenizer.symbols,
                                      tokenizer_mode=cfg.tokenizer_mode)
    if final_saved_ok:
        print(f"Training complete. Final checkpoint: {final_path}")
    else:
        print("Training complete, but the final checkpoint FAILED to save.")


def denoise_audio(audio_np, sr, n_fft=1024, hop_length=256, win_length=1024,
                   noise_ms=300, reduction=4.0, floor_ratio=0.015,
                   time_smooth=5, freq_smooth=3,
                   apply_highpass=True, highpass_cutoff=80.0,
                   apply_gate=True, gate_threshold_db=-45.0, gate_floor=0.1):
    if audio_np is None or len(audio_np) < win_length * 2:
        return audio_np

    audio = np.asarray(audio_np, dtype=np.float32)

    if apply_highpass:
        sos = butter(4, highpass_cutoff, btype="highpass", fs=sr, output="sos")
        audio = sosfiltfilt(sos, audio).astype(np.float32)

    audio_t = torch.from_numpy(audio.copy()).float()
    window = torch.hann_window(win_length)
    spec = torch.stft(audio_t, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                       window=window, return_complex=True, center=True)
    mag = spec.abs()
    phase = torch.angle(spec)

    frame_energy = mag.mean(dim=0)
    n_noise_frames = max(4, int(noise_ms / 1000 * sr / hop_length))
    n_noise_frames = min(n_noise_frames, max(1, mag.shape[1] // 3))
    noise_idx = torch.argsort(frame_energy)[:n_noise_frames]
    noise_profile = mag[:, noise_idx].median(dim=1, keepdim=True).values

    mask = (mag - reduction * noise_profile) / (mag + 1e-8)
    mask = torch.clamp(mask, min=floor_ratio, max=1.0)

    if time_smooth > 1 or freq_smooth > 1:
        mask = F.avg_pool2d(
            mask.unsqueeze(0).unsqueeze(0),
            kernel_size=(freq_smooth, time_smooth),
            stride=1,
            padding=(freq_smooth // 2, time_smooth // 2),
        ).squeeze(0).squeeze(0)
        mask = mask[: mag.shape[0], : mag.shape[1]]

    mag_clean = mag * mask

    if apply_gate:
        frame_db = 20 * torch.log10(mag_clean.mean(dim=0).clamp_min(1e-8))
        gate_mask = (frame_db > gate_threshold_db).float()
        gate_mask = F.avg_pool1d(
            gate_mask.unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2
        ).squeeze(0).squeeze(0)
        gate_mask = gate_mask.clamp(gate_floor, 1.0)
        mag_clean = mag_clean * gate_mask.unsqueeze(0)

    spec_clean = mag_clean * torch.exp(1j * phase)
    out = torch.istft(spec_clean, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                       window=window, length=audio_t.shape[-1], center=True)
    return out.numpy()


def split_sentences(text):
    parts = re.split(r"([۔؟!])", text)
    sentences = []
    buf = ""
    for part in parts:
        buf += part
        if part in "۔؟!":
            s = buf.strip()
            if s:
                sentences.append((s, part))
            buf = ""
    tail = buf.strip()
    if tail:
        sentences.append((tail, ""))
    return sentences


def _pause_duration_ms(end_mark, base_ms):
    mult = {"۔": 1.0, "؟": 1.15, "!": 1.05, "": 0.8}.get(end_mark, 1.0)
    jitter = 1.0 + random.uniform(-0.15, 0.15)
    return max(60, base_ms * mult * jitter)


def synthesize(text, checkpoint_path, out_path="output.wav", sample_rate=22050,
               n_fft=1024, hop_length=256, streaming=True, device=None,
               noise_scale=0.12, length_scale=1.0, noise_scale_w=0.5,
               chunked=True, silence_ms=160, denoise=True,
               denoise_reduction=4.0, denoise_floor=0.015,
               metadata_path_for_vocab=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if text is None or not text.strip():
        print("[synthesize] Warning: empty text provided — writing 0.5s of silence instead of running the model.")
        silence = np.zeros(int(sample_rate * 0.5), dtype=np.float32)
        sf.write(out_path, silence, sample_rate)
        return out_path

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"checkpoint_path '{checkpoint_path}' does not exist."
        )

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    tokenizer_mode = ckpt.get("tokenizer_mode", "ipa")

    if tokenizer_mode == "ipa":
        if "tokenizer_symbols" not in ckpt:
            raise ValueError(
                "Checkpoint has tokenizer_mode='ipa' but no embedded tokenizer_symbols — "
                "cannot rebuild vocab safely at inference time."
            )
        tokenizer = IPATokenizer.from_symbols(ckpt["tokenizer_symbols"])
        _g2p_engine = EspeakUrduG2P()
        _g2p_en_engine = EspeakEnglishG2P()
        print("[synthesize] IPA tokenizer loaded. espeak-ng backend ready.")
    else:
        _g2p_engine = None
        _g2p_en_engine = None
        if "tokenizer_symbols" in ckpt:
            tokenizer = UrduGraphemeTokenizer.from_symbols(ckpt["tokenizer_symbols"])
        elif metadata_path_for_vocab is not None:
            print(f"[synthesize] Rebuilding grapheme vocab from '{metadata_path_for_vocab}'.")
            tokenizer = UrduGraphemeTokenizer.build_from_metadata(metadata_path_for_vocab)
        else:
            print("[synthesize] WARNING: no embedded vocab — falling back to legacy per-character UrduTokenizer.")
            tokenizer = UrduTokenizer()

    spec_channels = n_fft // 2 + 1
    net_g = SynthesizerTrn(
        n_vocab=tokenizer.vocab_size(), spec_channels=spec_channels, segment_size=32
    ).to(device)

    if "model_g_ema" in ckpt:
        load_state_dict_lenient(net_g, ckpt["model_g_ema"], tag="model_g_ema")
        print("Using EMA generator weights for inference.")
    else:
        load_state_dict_lenient(net_g, ckpt["model_g"], tag="model_g")
    net_g.eval()
    net_g.remove_weight_norm()

    def synth_one(t):
        if tokenizer_mode == "ipa" and _g2p_engine is not None:
            t = urdu_text_to_ipa(t, _g2p_engine, _g2p_en_engine)
        ids = tokenizer.encode(t)
        x = torch.LongTensor(ids).unsqueeze(0).to(device)
        x_lengths = torch.LongTensor([len(ids)]).to(device)
        with torch.no_grad():
            if streaming:
                audio, _, _ = net_g.infer_streaming(
                    x, x_lengths, noise_scale=noise_scale, length_scale=length_scale,
                    noise_scale_w=noise_scale_w,
                )
            else:
                audio, _, _, _ = net_g.infer(
                    x, x_lengths, noise_scale=noise_scale, length_scale=length_scale,
                    noise_scale_w=noise_scale_w,
                )
        return audio.squeeze().cpu().numpy()

    if chunked:
        sentences = split_sentences(text)
        if not sentences:
            sentences = [(text, "")]
        pieces = []
        for i, (s, end_mark) in enumerate(sentences):
            piece = synth_one(s)
            fade = min(int(sample_rate * 0.01), len(piece) // 4)
            if fade > 0:
                piece = piece.copy()
                piece[-fade:] *= np.linspace(1.0, 0.0, fade)
            pieces.append(piece)
            if i < len(sentences) - 1:
                dur_ms = _pause_duration_ms(end_mark, silence_ms)
                pieces.append(np.zeros(int(sample_rate * dur_ms / 1000), dtype=np.float32))
        audio = np.concatenate(pieces)
    else:
        audio = synth_one(text)

    if denoise:
        audio = denoise_audio(
            audio, sample_rate, n_fft=n_fft, hop_length=hop_length,
            reduction=denoise_reduction, floor_ratio=denoise_floor,
        )

    sf.write(out_path, audio, sample_rate)
    print(f"Saved audio to {out_path}")
    return out_path


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Urdu VITS-style TTS")
    sub = parser.add_subparsers(dest="command", required=True)

    prep_p = sub.add_parser("preprocess")
    prep_p.add_argument("--metadata_path", type=str, required=True)
    prep_p.add_argument("--output_csv", type=str, required=True)

    train_p = sub.add_parser("train")
    train_p.add_argument("--metadata_path", type=str, default="dataset/metadata_ipa.csv")
    train_p.add_argument("--wavs_dir", type=str, default="dataset/wav")
    train_p.add_argument("--out_dir", type=str, default="vitsiboy_checkpoints")
    train_p.add_argument("--batch_size", type=int, default=16)
    train_p.add_argument("--epochs", type=int, default=500)
    train_p.add_argument("--lr", type=float, default=2e-4)
    train_p.add_argument("--resume", type=str, default=None)
    train_p.add_argument("--fp16", action="store_true", default=True)
    train_p.add_argument("--no_fp16", action="store_true", default=False)
    train_p.add_argument("--num_workers", type=int, default=0)
    train_p.add_argument("--c_mel", type=float, default=70.0)
    train_p.add_argument("--c_fm", type=float, default=1.5)
    train_p.add_argument("--ema_decay", type=float, default=0.999)
    train_p.add_argument("--save_every", type=int, default=1000)
    train_p.add_argument("--best_min_gap", type=int, default=200)
    train_p.add_argument("--log_every", type=int, default=50)
    train_p.add_argument("--kl_warmup_steps", type=int, default=0)
    train_p.add_argument("--health_every", type=int, default=2000)
    train_p.add_argument("--grad_clip", type=float, default=5.0)
    train_p.add_argument("--tokenizer_mode", choices=["grapheme", "ipa"], default="ipa")

    infer_p = sub.add_parser("infer")
    infer_p.add_argument("--text", type=str, required=True)
    infer_p.add_argument("--checkpoint", type=str, required=True)
    infer_p.add_argument("--out", type=str, default="output.wav")
    infer_p.add_argument("--metadata_path_for_vocab", type=str, default=None)
    infer_p.add_argument("--noise_scale", type=float, default=0.12)
    infer_p.add_argument("--noise_scale_w", type=float, default=0.5)
    infer_p.add_argument("--length_scale", type=float, default=1.0)
    infer_p.add_argument("--no_denoise", action="store_true", default=False)
    infer_p.add_argument("--sample_rate", type=int, default=22050)

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.command == "preprocess":
        preprocess_csv_with_g2p(args.metadata_path, args.output_csv)

    elif args.command == "train":
        cfg = TrainConfig(
            metadata_path=args.metadata_path, wavs_dir=args.wavs_dir, out_dir=args.out_dir,
            batch_size=args.batch_size, epochs=args.epochs, lr=args.lr, fp16=(args.fp16 and not args.no_fp16),
            num_workers=args.num_workers, c_mel=args.c_mel, c_fm=args.c_fm,
            ema_decay=args.ema_decay,
            save_every=args.save_every, best_min_gap=args.best_min_gap, log_every=args.log_every,
            kl_warmup_steps=args.kl_warmup_steps,
            health_every=args.health_every,
            grad_clip=args.grad_clip,
            tokenizer_mode=args.tokenizer_mode,
        )
        train(cfg, resume_path=args.resume)

    elif args.command == "infer":
        synthesize(
            args.text, args.checkpoint, out_path=args.out,
            noise_scale=args.noise_scale, noise_scale_w=args.noise_scale_w,
            length_scale=args.length_scale, denoise=not args.no_denoise,
            sample_rate=args.sample_rate,
            metadata_path_for_vocab=args.metadata_path_for_vocab,
        )


if __name__ == "__main__":
    main()