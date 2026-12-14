import os
import threading
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import urdu_vits24k as V
from config import VIDEO_DIR

DEFAULT_G2P_URL = os.environ.get("G2P_URL", "").strip()
DEFAULT_G2P_KEY = os.environ.get("G2P_KEY", "").strip()
DEFAULT_CKPT = (os.environ.get("URDU_VITS_CHECKPOINT") or str(HERE / "models" / "vitsiboy_ckpt_339000.pt")).strip()
DEFAULT_METADATA = os.environ.get("URDU_VITS_METADATA", "").strip() or None

_MODEL_CACHE: dict[tuple[str, bool, str], tuple[torch.nn.Module, object, torch.device]] = {}


def _chunk_text(text: str, limit: int = 1800) -> list[str]:
    chunks: list[str] = []
    buf = ""
    for sent, _ in V.split_sentences(text):
        if buf and len(buf) + 1 + len(sent) > limit:
            chunks.append(buf)
            buf = sent
        else:
            buf = f"{buf} {sent}".strip() if buf else sent
    if buf:
        chunks.append(buf)
    return chunks or [text]


def _fetch_ipa(text: str, g2p_url: str, g2p_key: str, retries: int = 3) -> str:
    if not g2p_url:
        raise RuntimeError("G2P_URL is not configured")
    last_err: Optional[str] = None
    headers = {"Authorization": f"Bearer {g2p_key}"} if g2p_key else {}

    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(
                f"{g2p_url.rstrip('/')}/v1/g2p",
                headers=headers,
                json={"text": text},
                timeout=120,
            )
        except requests.exceptions.RequestException as exc:
            last_err = str(exc)
            time.sleep(2.0 * attempt)
            continue

        resp.encoding = "utf-8"
        if resp.status_code == 200:
            data = resp.json()
            ipa = data.get("ipa")
            if ipa:
                return ipa
            raise RuntimeError("G2P response missing 'ipa' field")
        if resp.status_code == 429:
            last_err = f"429 {resp.text}"
            time.sleep(3.0 * attempt)
            continue
        raise RuntimeError(f"G2P API error {resp.status_code}: {resp.text}")

    raise RuntimeError(f"G2P API failed after {retries} attempts: {last_err}")


def _load_cached_vits(
    ckpt_path: str,
    use_ema: bool = True,
    metadata_for_vocab: Optional[str] = None,
) -> tuple[torch.nn.Module, object, torch.device]:
    cache_key = (ckpt_path, use_ema, metadata_for_vocab or "")
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")

    mode = ckpt.get("tokenizer_mode", "ipa")
    if mode != "ipa":
        raise ValueError("Checkpoint tokenizer_mode is not 'ipa'")

    symbols = ckpt.get("tokenizer_symbols")
    if symbols is not None:
        tok = V.IPATokenizer.from_symbols(symbols)
        tok.symbols = list(symbols)
        tok.sym2id = {s: i for i, s in enumerate(tok.symbols)}
        tok.id2sym = {i: s for i, s in enumerate(tok.symbols)}
        tok.pad_id = tok.sym2id["<pad>"]
        tok.bos_id = tok.sym2id["<bos>"]
        tok.eos_id = tok.sym2id["<eos>"]
        tok.unk_id = tok.sym2id["<unk>"]
        tok.blank_id = tok.sym2id["<blank>"]
    elif metadata_for_vocab:
        tok = V.IPATokenizer.build_from_metadata(metadata_for_vocab)
    else:
        raise ValueError("Checkpoint missing tokenizer_symbols and no metadata provided")

    net_g = V.SynthesizerTrn(
        n_vocab=tok.vocab_size(),
        spec_channels=1024 // 2 + 1,
        segment_size=32,
    ).to(device)

    if use_ema and "model_g_ema" in ckpt:
        V.load_state_dict_lenient(net_g, ckpt["model_g_ema"], tag="model_g_ema")
    else:
        V.load_state_dict_lenient(net_g, ckpt["model_g"], tag="model_g")

    net_g.eval()
    net_g.remove_weight_norm()

    _MODEL_CACHE[cache_key] = (net_g, tok, device)
    return net_g, tok, device


@torch.no_grad()
def _synth_ipa_line(
    net_g: torch.nn.Module,
    tok: object,
    ipa: str,
    device: torch.device,
    noise_scale: float,
    noise_scale_w: float,
    length_scale: float,
    streaming: bool,
) -> np.ndarray:
    ids = tok.encode(ipa)
    x = torch.LongTensor(ids).unsqueeze(0).to(device)
    xl = torch.LongTensor([len(ids)]).to(device)
    if streaming:
        audio, _, _ = net_g.infer_streaming(
            x, xl, noise_scale=noise_scale, length_scale=length_scale, noise_scale_w=noise_scale_w
        )
    else:
        audio, _, _, _ = net_g.infer(
            x, xl, noise_scale=noise_scale, length_scale=length_scale, noise_scale_w=noise_scale_w
        )
    return audio.squeeze().cpu().numpy().astype(np.float32)


_infer_lock = threading.Lock()


def synthesize_urdu_vits_to_file(
    text: str,
    checkpoint_path: Optional[str] = None,
    g2p_url: Optional[str] = None,
    g2p_key: Optional[str] = None,
    sample_rate: int = 24000,
    noise_scale: float = 0.12,
    noise_scale_w: float = 0.5,
    length_scale: float = 1.0,
    silence_ms: float = 160.0,
    denoise: bool = True,
    use_ema: bool = True,
    streaming: bool = False,
) -> tuple[str, str]:
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Text is empty")

    ckpt_file = (checkpoint_path or DEFAULT_CKPT).strip()
    url = (g2p_url or DEFAULT_G2P_URL).strip()
    key = (g2p_key or DEFAULT_G2P_KEY).strip()

    ipa_parts = [_fetch_ipa(chunk, url, key) for chunk in _chunk_text(clean_text)]
    ipa = " ".join(ipa_parts).strip()

    with _infer_lock:  # CPU par ek waqt mein ek awaz
        net_g, tok, device = _load_cached_vits(
            ckpt_path=ckpt_file,
            use_ema=use_ema,
            metadata_for_vocab=DEFAULT_METADATA,
        )

        sentences = V.split_sentences(ipa) or [(ipa, "")]
        pieces: list[np.ndarray] = []

        for i, (sent_ipa, mark) in enumerate(sentences):
            piece = _synth_ipa_line(
                net_g=net_g,
                tok=tok,
                ipa=sent_ipa,
                device=device,
                noise_scale=noise_scale,
                noise_scale_w=noise_scale_w,
                length_scale=length_scale,
                streaming=streaming,
            )
            fade = min(int(sample_rate * 0.01), len(piece) // 4)
            if fade > 0:
                piece = piece.copy()
                piece[-fade:] *= np.linspace(1.0, 0.0, fade)
            pieces.append(piece)
            if i < len(sentences) - 1:
                pause_ms = V._pause_duration_ms(mark, silence_ms)
                pieces.append(np.zeros(int(sample_rate * pause_ms / 1000), dtype=np.float32))

    audio = np.concatenate(pieces) if pieces else np.zeros(sample_rate, dtype=np.float32)
    if denoise:
        audio = V.denoise_audio(
            audio,
            sample_rate,
            n_fft=1024,
            hop_length=256,
            reduction=4.0,
            floor_ratio=0.015,
        )

    Path(VIDEO_DIR).mkdir(parents=True, exist_ok=True)
    filename = f"urdu_vits_{uuid.uuid4().hex[:10]}.wav"
    out_path = Path(VIDEO_DIR) / filename
    sf.write(str(out_path), audio, sample_rate)
    return filename, ipa