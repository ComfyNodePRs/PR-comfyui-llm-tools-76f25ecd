"""
RVC (Retrieval-based Voice Conversion) server routes.

Scans models/TTS/RVC/ for .pth files and exposes:
  GET  /rvc/models          - list available RVC models
  POST /rvc/convert         - convert WAV bytes through an RVC model

The convert endpoint is called internally by kokoro_tts_server when an
RVC voice is selected — it is not expected to be called directly by the
frontend.

Requires:  pip install rvc-python
Optional:  .index files alongside .pth files improve voice similarity.

RVC models (.pth) go in:  ComfyUI/models/TTS/RVC/
Index files (.index) can sit alongside their .pth or in the same folder.
"""

import io
import os
import struct
import tempfile
import threading
import time

import folder_paths
import numpy as np
from aiohttp import web
from server import PromptServer

# ── paths ─────────────────────────────────────────────────────────────────────

RVC_DIR = os.path.join(folder_paths.models_dir, "TTS", "RVC")
os.makedirs(RVC_DIR, exist_ok=True)

routes = PromptServer.instance.routes

# ── RVC availability ──────────────────────────────────────────────────────────

_rvc_available = False
try:
    from rvc_python.infer import RVCInference as _RVCInference
    _rvc_available = True
except ImportError:
    pass

# ── model cache ───────────────────────────────────────────────────────────────

_rvc_lock   = threading.Lock()
_rvc_engine = None          # RVCInference instance
_rvc_loaded = None          # currently-loaded model stem


def _scan_models():
    """Return sorted list of .pth stems found in RVC_DIR (recursive)."""
    stems = []
    for root, _dirs, files in os.walk(RVC_DIR):
        for f in files:
            if f.lower().endswith(".pth"):
                stem = os.path.splitext(f)[0]
                stems.append(stem)
    return sorted(stems)


def _find_pth(stem):
    """Locate the .pth file for a given stem."""
    for root, _dirs, files in os.walk(RVC_DIR):
        for f in files:
            if f.lower().endswith(".pth") and os.path.splitext(f)[0] == stem:
                return os.path.join(root, f)
    return None


def _find_index(stem):
    """Locate a matching .index file for a given stem (same dir as .pth)."""
    pth = _find_pth(stem)
    if pth is None:
        return ""
    folder = os.path.dirname(pth)
    # exact name match first
    candidate = os.path.join(folder, stem + ".index")
    if os.path.exists(candidate):
        return candidate
    # any .index in the same folder
    for f in os.listdir(folder):
        if f.lower().endswith(".index"):
            return os.path.join(folder, f)
    return ""


def _get_engine(stem):
    """Load (or reuse) an RVCInference for the given model stem."""
    global _rvc_engine, _rvc_loaded
    if _rvc_loaded == stem and _rvc_engine is not None:
        return _rvc_engine

    pth   = _find_pth(stem)
    index = _find_index(stem)
    if pth is None:
        raise FileNotFoundError(f"RVC model not found: {stem}")

    if _rvc_engine is None:
        _rvc_engine = _RVCInference(device="cuda:0" if _cuda_available() else "cpu")

    print(f"[RVC] Loading {stem}  index={bool(index)}")
    _rvc_engine.load_model(pth, index_path=index)
    _rvc_loaded = stem
    return _rvc_engine


def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


# ── WAV helpers ───────────────────────────────────────────────────────────────

def _wav_bytes_to_numpy(wav_bytes: bytes):
    """Read a 16-bit PCM WAV blob into (float32 array, sample_rate)."""
    buf = io.BytesIO(wav_bytes)
    # skip RIFF/WAVE/fmt  chunk to get sample_rate and PCM data
    buf.seek(24)
    sample_rate = struct.unpack("<I", buf.read(4))[0]
    buf.seek(44)  # skip to data chunk
    data = np.frombuffer(buf.read(), dtype=np.int16).astype(np.float32) / 32768.0
    return data, sample_rate


def _numpy_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Write a float32 numpy array as 16-bit PCM WAV bytes."""
    audio_int16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    data_bytes   = audio_int16.tobytes()
    data_size    = len(data_bytes)
    byte_rate    = sample_rate * 2
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + data_size))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<I", 16))
    buf.write(struct.pack("<H", 1))          # PCM
    buf.write(struct.pack("<H", 1))          # mono
    buf.write(struct.pack("<I", sample_rate))
    buf.write(struct.pack("<I", byte_rate))
    buf.write(struct.pack("<H", 2))          # block align
    buf.write(struct.pack("<H", 16))         # bits per sample
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    buf.write(data_bytes)
    return buf.getvalue()


# ── core conversion (called by kokoro_tts_server) ─────────────────────────────

def convert_with_rvc(wav_bytes: bytes, model_stem: str,
                     f0_up_key: int = 0,
                     index_rate: float = 0.75,
                     protect: float = 0.33) -> bytes:
    """
    Run RVC voice conversion on WAV bytes.
    Returns converted WAV bytes.

    Args:
        wav_bytes:   Input audio as 16-bit PCM WAV bytes.
        model_stem:  Filename stem of the .pth model (no extension).
        f0_up_key:   Pitch shift in semitones (default 0).
        index_rate:  How much to use the .index for retrieval (0–1).
        protect:     Protect voiceless consonants (0–0.5).
    """
    if not _rvc_available:
        raise RuntimeError(
            "rvc-python is not installed. "
            "Run: pip install rvc-python"
        )

    with _rvc_lock:
        engine = _get_engine(model_stem)
        engine.set_params(
            f0up_key=f0_up_key,
            index_rate=index_rate,
            protect=protect,
            f0method="rmvpe",
        )

        # rvc-python is file-based — use named temp files
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fin:
            fin.write(wav_bytes)
            in_path = fin.name

        out_path = in_path.replace(".wav", "_rvc.wav")
        t0 = time.perf_counter()
        try:
            engine.infer_file(in_path, out_path)
            elapsed = time.perf_counter() - t0
            print(f"[RVC] Converted in {elapsed:.2f}s  model={model_stem}")
            with open(out_path, "rb") as f:
                return f.read()
        finally:
            for p in (in_path, out_path):
                try:
                    os.unlink(p)
                except OSError:
                    pass


# ── API routes ────────────────────────────────────────────────────────────────

@routes.get("/rvc/models")
async def rvc_models(request):
    """Return list of available RVC model stems."""
    return web.json_response({
        "available": _rvc_available,
        "models": _scan_models(),
        "rvc_dir": RVC_DIR,
    })
