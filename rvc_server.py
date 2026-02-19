"""
RVC (Retrieval-based Voice Conversion) server routes.

Scans models/TTS/RVC/ for .pth files and exposes:
  GET  /rvc/models          — list available RVC model stems
  POST /rvc/convert         — convert WAV bytes through an RVC model (internal)

The /rvc/convert endpoint is called internally by kokoro_tts_server when an
RVC voice is selected — it is not expected to be called directly by the
frontend.

RVC models (.pth) go in:  ComfyUI/models/TTS/RVC/
Index files (.index) can sit alongside their .pth or in the same folder.

No external rvc-python package required — uses the vendored rvc/ subpackage.
"""

import os

import folder_paths
from aiohttp import web
from server import PromptServer

# ── paths ─────────────────────────────────────────────────────────────────────

RVC_DIR = os.path.join(folder_paths.models_dir, "TTS", "RVC")
os.makedirs(RVC_DIR, exist_ok=True)

routes = PromptServer.instance.routes

# ── RVC availability ──────────────────────────────────────────────────────────

_rvc_available = False
try:
    # Try to import the vendored subpackage.
    # Graceful degradation: if torch/transformers aren't installed yet,
    # _rvc_available stays False and all calls fall back silently.
    from .rvc.pipeline import convert_wav as _convert_wav
    _rvc_available = True
    print("[RVC] Vendored RVC subpackage loaded.")
except Exception as _rvc_err:
    print(f"[RVC] Vendored subpackage not available: {_rvc_err}")

# ── model scanning helpers ────────────────────────────────────────────────────

def _scan_models():
    """Return sorted list of .pth stems found in RVC_DIR (recursive)."""
    stems = []
    for root, _dirs, files in os.walk(RVC_DIR):
        for f in files:
            if f.lower().endswith(".pth"):
                stems.append(os.path.splitext(f)[0])
    return sorted(stems)


def _find_pth(stem: str):
    """Locate the .pth file for a given stem."""
    for root, _dirs, files in os.walk(RVC_DIR):
        for f in files:
            if f.lower().endswith(".pth") and os.path.splitext(f)[0] == stem:
                return os.path.join(root, f)
    return None


def _find_index(stem: str) -> str:
    """
    Locate a .index file that matches the given stem.
    Looks for <stem>.index in the same folder as the .pth; falls back to any
    .index in that folder.
    """
    pth = _find_pth(stem)
    if pth is None:
        return ""
    folder = os.path.dirname(pth)
    candidate = os.path.join(folder, stem + ".index")
    if os.path.exists(candidate):
        return candidate
    for f in os.listdir(folder):
        if f.lower().endswith(".index"):
            return os.path.join(folder, f)
    return ""


# ── core conversion (called by kokoro_tts_server) ─────────────────────────────

def convert_with_rvc(wav_bytes: bytes, model_stem: str,
                     f0_up_key: int = 0,
                     index_rate: float = 0.75,
                     protect: float = 0.33) -> bytes:
    """
    Run RVC voice conversion on WAV bytes.
    Returns converted WAV bytes (16-bit PCM).

    Args:
        wav_bytes:   Input audio as 16-bit PCM WAV bytes.
        model_stem:  Filename stem of the .pth model (no extension).
        f0_up_key:   Pitch shift in semitones (default 0).
        index_rate:  How much to use the .index for retrieval (0-1).
        protect:     Protect voiceless consonants (0-0.5).
    """
    if not _rvc_available:
        raise RuntimeError(
            "[RVC] Vendored rvc/ subpackage is not available. "
            "Ensure torch, transformers, safetensors, soundfile, and "
            "faiss-cpu are installed."
        )

    pth = _find_pth(model_stem)
    if pth is None:
        raise FileNotFoundError(
            f"[RVC] Model not found: {model_stem!r} (searched {RVC_DIR})"
        )
    index = _find_index(model_stem)

    return _convert_wav(
        wav_bytes,
        model_path=pth,
        index_path=index or None,
        f0_up_key=f0_up_key,
        f0_method="rmvpe",
        index_rate=index_rate,
        protect=protect,
    )


# ── API routes ────────────────────────────────────────────────────────────────

@routes.get("/rvc/models")
async def rvc_models(request):
    """Return list of available RVC model stems."""
    return web.json_response({
        "available": _rvc_available,
        "models":    _scan_models(),
        "rvc_dir":   RVC_DIR,
    })
