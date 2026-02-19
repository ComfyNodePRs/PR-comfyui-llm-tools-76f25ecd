"""
Server-side API routes for Kokoro TTS in the LLM Chat widget.

Endpoints:
  POST /kokoro_tts/speak   - Generate audio from text, return WAV
                             Optional field: rvc_model (stem of .pth in models/TTS/RVC/)
                             Optional field: rvc_pitch (semitones, default 0)
  POST /kokoro_tts/unload  - Unload the Kokoro model to free memory
  GET  /kokoro_tts/voices  - List available Kokoro voices + RVC models
"""

import io
import time
import threading

from aiohttp import web
from server import PromptServer

from .kokoro_tts_node import get_kokoro, unload_kokoro, VOICES, LANGUAGES

routes = PromptServer.instance.routes

_tts_lock = threading.Lock()


@routes.get("/kokoro_tts/voices")
async def kokoro_voices(request):
    """Return available Kokoro voices, languages, and RVC models."""
    # Import here so RVC scan happens at request time, not module load
    rvc_models = []
    try:
        from .rvc_server import _scan_models
        rvc_models = _scan_models()
    except Exception:
        pass

    return web.json_response({
        "voices": VOICES,
        "languages": {k: v for k, v in LANGUAGES.items()},
        "rvc_models": rvc_models,
    })


@routes.post("/kokoro_tts/speak")
async def kokoro_speak(request):
    """
    Generate speech from text, return as WAV audio.

    Request JSON:
      text:      string  (required)
      voice:     string  (default "af_heart")
      language:  string  (default "en-us")
      speed:     float   (default 1.0)
      rvc_model: string  (optional — stem of .pth file in models/TTS/RVC/)
      rvc_pitch: int     (optional — semitone shift, default 0)
    """
    import asyncio

    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    text = data.get("text", "").strip()
    if not text:
        return web.json_response({"error": "No text provided"}, status=400)

    voice     = data.get("voice", "af_heart")
    lang_code = data.get("language", "en-us")
    speed     = float(data.get("speed", 1.0))
    rvc_model = data.get("rvc_model", "").strip()   # "" → no RVC
    rvc_pitch = int(data.get("rvc_pitch", 0))

    loop = asyncio.get_event_loop()

    def _generate():
        with _tts_lock:
            kokoro = get_kokoro()
            t0 = time.perf_counter()
            audio, sample_rate = kokoro.create(
                text, voice=voice, speed=speed, lang=lang_code,
            )
            elapsed = time.perf_counter() - t0
            print(
                f"[Kokoro-TTS] {elapsed:.1f}s | "
                f"{len(audio)/sample_rate:.1f}s audio | "
                f"voice={voice}"
            )
            return audio, sample_rate

    try:
        audio, sample_rate = await loop.run_in_executor(None, _generate)
    except Exception as e:
        print(f"[Kokoro-TTS] Error: {e}")
        return web.json_response({"error": str(e)}, status=500)

    # Encode Kokoro output as WAV
    import numpy as np
    buf = io.BytesIO()
    _write_wav(buf, audio, sample_rate)
    wav_bytes = buf.getvalue()

    # ── Optional RVC post-processing ──────────────────────────────────────
    if rvc_model:
        def _rvc_convert():
            from .rvc_server import convert_with_rvc
            return convert_with_rvc(wav_bytes, rvc_model, f0_up_key=rvc_pitch)

        try:
            wav_bytes = await loop.run_in_executor(None, _rvc_convert)
        except RuntimeError as e:
            # rvc-python not installed — return Kokoro audio with a header warning
            print(f"[RVC] Skipped: {e}")
        except Exception as e:
            print(f"[RVC] Conversion failed: {e}")
            return web.json_response({"error": f"RVC error: {e}"}, status=500)

    return web.Response(
        body=wav_bytes,
        content_type="audio/wav",
        headers={"Content-Length": str(len(wav_bytes))},
    )


@routes.post("/kokoro_tts/unload")
async def kokoro_unload(request):
    """Unload the Kokoro model to free memory."""
    unload_kokoro()
    return web.json_response({"status": "unloaded"})


# ── WAV encoder (avoids soundfile dependency) ─────────────────────────────────

def _write_wav(f, audio, sample_rate):
    """Write a float32 numpy array as 16-bit PCM WAV."""
    import struct
    import numpy as np

    # Convert float [-1, 1] to int16
    audio_int16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    data_bytes = audio_int16.tobytes()
    num_channels = 1
    bits_per_sample = 16

    # WAV header
    data_size  = len(data_bytes)
    byte_rate  = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8

    f.write(b"RIFF")
    f.write(struct.pack("<I", 36 + data_size))
    f.write(b"WAVE")
    f.write(b"fmt ")
    f.write(struct.pack("<I", 16))
    f.write(struct.pack("<H", 1))                   # PCM format
    f.write(struct.pack("<H", num_channels))
    f.write(struct.pack("<I", sample_rate))
    f.write(struct.pack("<I", byte_rate))
    f.write(struct.pack("<H", block_align))
    f.write(struct.pack("<H", bits_per_sample))
    f.write(b"data")
    f.write(struct.pack("<I", data_size))
    f.write(data_bytes)
