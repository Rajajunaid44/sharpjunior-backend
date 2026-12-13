import logging
import os
import re
import sys
import threading
import time
import uuid

import numpy as np
import requests
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import urdu_vits24k_v2 as V

log = logging.getLogger("alish_tts")

CKPT_PATH = os.environ.get("ALISH_CKPT") or os.path.join(HERE, "models", "vitsiboy_ckpt_460000.pt")
G2P_URL = os.environ.get("G2P_URL", "").strip()
G2P_KEY = os.environ.get("G2P_KEY", "").strip()
OUT_DIR = os.environ.get("ALISH_OUT_DIR", os.path.join(HERE, "alish_out"))

SAMPLE_RATE = 24000
SILENCE_MS = 160
MAX_CHARS = 1000
KEEP_SECONDS = 3600


class AlishError(Exception):
    pass


def _chunk_text(text, limit=1800):
    chunks, buf = [], ""
    for sent, _ in V.split_sentences(text):
        if buf and len(buf) + 1 + len(sent) > limit:
            chunks.append(buf)
            buf = sent
        else:
            buf = (buf + " " + sent) if buf else sent
    if buf:
        chunks.append(buf)
    return chunks or [text]


def _fetch_ipa(text, retries=3):
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(
                G2P_URL.rstrip("/") + "/v1/g2p",
                headers={"Authorization": "Bearer " + G2P_KEY},
                json={"text": text},
                timeout=120,
            )
        except requests.exceptions.RequestException as e:
            last = str(e)
            log.warning("G2P try %d/%d failed: %s", attempt, retries, last)
            time.sleep(5)
            continue
        r.encoding = "utf-8"
        if r.status_code == 200:
            return r.json()["ipa"]
        if r.status_code == 429:
            last = "rate limit"
            log.warning("G2P rate limit, retrying")
            time.sleep(10)
            continue
        raise AlishError(f"G2P API error {r.status_code}")
    raise AlishError(f"G2P API not reachable: {last}")


_model_lock = threading.Lock()
_net_g = None
_tok = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model():
    if not os.path.isfile(CKPT_PATH):
        raise AlishError(f"Alish checkpoint not found: {CKPT_PATH}")
    try:
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(CKPT_PATH, map_location="cpu")

    mode = ckpt.get("tokenizer_mode", "ipa")
    symbols = ckpt.get("tokenizer_symbols")
    if mode != "ipa":
        raise AlishError("This checkpoint was not trained on IPA.")
    if symbols is None:
        raise AlishError("Checkpoint has no tokenizer_symbols.")

    tok = V.IPATokenizer.from_symbols(symbols)

    emb = ckpt["model_g"].get("enc_p.emb.weight")
    if emb is not None and emb.shape[0] != tok.vocab_size():
        log.warning("vocab size %d but checkpoint embedding %d", tok.vocab_size(), emb.shape[0])

    net_g = V.SynthesizerTrn(
        n_vocab=tok.vocab_size(), spec_channels=1024 // 2 + 1, segment_size=32
    ).to(_device)

    if "model_g_ema" in ckpt:
        V.load_state_dict_lenient(net_g, ckpt["model_g_ema"], tag="model_g_ema")
    else:
        V.load_state_dict_lenient(net_g, ckpt["model_g"], tag="model_g")
    net_g.eval()
    net_g.remove_weight_norm()
    log.info("Alish model loaded on %s (step=%s)", _device, ckpt.get("step"))
    return net_g, tok


def _ensure_model():
    global _net_g, _tok
    if _net_g is None:
        _net_g, _tok = _load_model()
    return _net_g, _tok


def is_loaded():
    return _net_g is not None


def _warn_unknown(tok, ipa):
    unknown = {}
    for cl in tok._clusterize(tok.normalize(ipa)):
        if cl not in tok.sym2id and cl[0] not in tok.sym2id:
            unknown[cl] = unknown.get(cl, 0) + 1
    if unknown:
        log.warning("IPA symbols missing from vocab: %s", unknown)


@torch.no_grad()
def _synth_ipa(net_g, tok, ipa, noise_scale, noise_scale_w, length_scale):
    ids = tok.encode(ipa)
    x = torch.LongTensor(ids).unsqueeze(0).to(_device)
    xl = torch.LongTensor([len(ids)]).to(_device)
    audio, _, _, _ = net_g.infer(
        x, xl, noise_scale=noise_scale, length_scale=length_scale, noise_scale_w=noise_scale_w
    )
    return audio.squeeze().cpu().numpy().astype(np.float32)


def _cleanup_old_files():
    now = time.time()
    try:
        for name in os.listdir(OUT_DIR):
            path = os.path.join(OUT_DIR, name)
            if name.endswith(".wav") and now - os.path.getmtime(path) > KEEP_SECONDS:
                os.remove(path)
    except Exception:
        pass


def synthesize(text, noise_scale=0.12, noise_scale_w=0.5, length_scale=1.0, denoise=True):
    text = (text or "").strip()
    if not text:
        raise AlishError("Text is empty.")
    if len(text) > MAX_CHARS:
        raise AlishError(f"Text cannot be longer than {MAX_CHARS} characters.")

    ipa = " ".join(_fetch_ipa(c) for c in _chunk_text(text))

    with _model_lock:
        net_g, tok = _ensure_model()
        _warn_unknown(tok, ipa)
        sentences = V.split_sentences(ipa) or [(ipa, "")]
        pieces = []
        for i, (s, mark) in enumerate(sentences):
            piece = _synth_ipa(net_g, tok, s, noise_scale, noise_scale_w, length_scale)
            fade = min(int(SAMPLE_RATE * 0.01), len(piece) // 4)
            if fade > 0:
                piece = piece.copy()
                piece[-fade:] *= np.linspace(1.0, 0.0, fade)
            pieces.append(piece)
            if i < len(sentences) - 1:
                ms = V._pause_duration_ms(mark, SILENCE_MS)
                pieces.append(np.zeros(int(SAMPLE_RATE * ms / 1000), dtype=np.float32))
        audio = np.concatenate(pieces)

    if denoise:
        audio = V.denoise_audio(
            audio, SAMPLE_RATE, n_fft=1024, hop_length=256, reduction=4.0, floor_ratio=0.015
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    _cleanup_old_files()
    name = uuid.uuid4().hex + ".wav"
    sf.write(os.path.join(OUT_DIR, name), audio, SAMPLE_RATE)
    return name


try:
    from fastapi import APIRouter, HTTPException
    from fastapi.responses import FileResponse
    from pydantic import BaseModel, Field
except ImportError:
    router = None
else:
    router = APIRouter(prefix="/api/narrator/alish", tags=["alish-tts"])

    class AlishRequest(BaseModel):
        text: str = Field(..., min_length=1, max_length=MAX_CHARS)
        noise_scale: float = Field(0.12, ge=0.0, le=1.0)
        noise_scale_w: float = Field(0.5, ge=0.0, le=1.0)
        length_scale: float = Field(1.0, ge=0.5, le=2.0)
        denoise: bool = True

    @router.post("")
    def generate(req: AlishRequest):
        try:
            name = synthesize(
                req.text, req.noise_scale, req.noise_scale_w, req.length_scale, req.denoise
            )
        except AlishError as e:
            return {"ok": False, "error": str(e)}
        except Exception:
            log.exception("Alish synthesis failed")
            return {"ok": False, "error": "Audio generation failed."}
        return {"ok": True, "url": f"/api/narrator/alish/audio/{name}"}

    @router.get("/audio/{name}")
    def get_audio(name: str):
        if not re.fullmatch(r"[0-9a-f]{32}\.wav", name):
            raise HTTPException(status_code=404)
        path = os.path.join(OUT_DIR, name)
        if not os.path.isfile(path):
            raise HTTPException(status_code=404)
        return FileResponse(path, media_type="audio/wav")

    @router.get("/health")
    def health():
        return {
            "ok": True,
            "model_loaded": is_loaded(),
            "device": str(_device),
            "checkpoint_found": os.path.isfile(CKPT_PATH),
        }

    if os.environ.get("ALISH_PRELOAD") == "1":
        try:
            with _model_lock:
                _ensure_model()
        except Exception:
            log.exception("Alish preload failed")