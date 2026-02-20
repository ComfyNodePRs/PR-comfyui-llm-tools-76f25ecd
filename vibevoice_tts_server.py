"""
Server-side API routes for VibeVoice TTS in the LLM Chat widget.

VibeVoice requires transformers ~4.51, but ComfyUI ships transformers 5.x.
Instead of patching, we run VibeVoice in a subprocess with its own
transformers 4.51.3 (installed in vv_deps/).  This file manages the
subprocess lifecycle and proxies HTTP requests to it.

The frontend sees the same endpoints and response formats — zero changes
needed in llm_chat_widget.js.

Endpoints:
  POST /vibevoice_tts/speak   - Generate audio from text, return WAV
  POST /vibevoice_tts/unload  - Unload the model to free memory
  GET  /vibevoice_tts/voices  - Returns available models / capabilities
"""

import os
import sys
import json
import time
import atexit
import base64
import asyncio
import logging
import threading
import subprocess
import urllib.request
import urllib.error
from pathlib import Path

from aiohttp import web
from server import PromptServer

log = logging.getLogger("VibeVoice-TTS")

routes = PromptServer.instance.routes

# ── Paths ────────────────────────────────────────────────────────────────────

_THIS_DIR    = Path(__file__).resolve().parent
DEPS_DIR     = _THIS_DIR / "vv_deps"
WORKER_SCRIPT = _THIS_DIR / "vibevoice_subprocess.py"

_MODELS_DIR_NAMES = ["TTS/vibevoice", "TTS/VibeVoice", "vibevoice", "VibeVoice"]


def _get_cache_dir() -> Path:
    """Cache dir for VibeVoice model downloads (ComfyUI/models/TTS/VibeVoice/)."""
    try:
        import folder_paths
        base = Path(folder_paths.base_path) / "models" / "TTS" / "VibeVoice"
    except Exception:
        base = _THIS_DIR / "models" / "VibeVoice"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _find_voice_dirs() -> list[str]:
    """Return voice directory paths for the subprocess."""
    dirs = []
    d1 = _THIS_DIR / "voices" / "streaming_model"
    if d1.is_dir():
        dirs.append(str(d1))
    try:
        import vibevoice
        pkg_dir = Path(vibevoice.__file__).resolve().parent / "voices" / "streaming_model"
        if pkg_dir.is_dir() and str(pkg_dir) not in dirs:
            dirs.append(str(pkg_dir))
    except Exception:
        pass
    return dirs


# ── Subprocess management ────────────────────────────────────────────────────

_subprocess_proc = None      # subprocess.Popen object
_subprocess_port = None      # int
_subprocess_url  = None      # "http://127.0.0.1:<port>"
_subprocess_lock = threading.Lock()


def _ensure_deps_installed() -> bool:
    """Install transformers 4.51.3 + friends into vv_deps/ if not present."""
    marker = DEPS_DIR / ".installed"
    if marker.exists():
        return True

    DEPS_DIR.mkdir(exist_ok=True)
    python = sys.executable

    packages = [
        "transformers==4.51.3",
        "accelerate==1.6.0",
        "tokenizers==0.21.0",
        "huggingface-hub==0.30.2",
    ]

    ok = True
    for pkg in packages:
        log.info(f"Installing {pkg} into vv_deps/...")
        result = subprocess.run(
            [python, "-m", "pip", "install", "--target", str(DEPS_DIR), pkg, "--no-deps"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            log.error(f"Failed to install {pkg}: {result.stderr[:500]}")
            ok = False

    if ok:
        marker.write_text(" ".join(packages))
        log.info("vv_deps installed successfully")
    return ok


def _start_subprocess() -> int:
    """Launch the VibeVoice worker subprocess. Returns port number."""
    global _subprocess_proc, _subprocess_port, _subprocess_url

    if not WORKER_SCRIPT.exists():
        raise RuntimeError(f"Worker script not found: {WORKER_SCRIPT}")

    if not _ensure_deps_installed():
        raise RuntimeError("Failed to install VibeVoice dependencies into vv_deps/")

    cache_dir = str(_get_cache_dir())
    voice_dirs = _find_voice_dirs()

    cmd = [
        sys.executable,
        str(WORKER_SCRIPT),
        "--deps-dir", str(DEPS_DIR),
        "--cache-dir", cache_dir,
    ]
    for vd in voice_dirs:
        cmd.extend(["--voices-dir", vd])

    log.info(f"Starting VV worker subprocess...")
    _subprocess_proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,  # line-buffered
    )

    # Start a thread to relay subprocess stderr to our log
    def _relay_stderr():
        try:
            for line in _subprocess_proc.stderr:
                line = line.rstrip()
                if line:
                    log.info(f"[worker] {line}")
        except Exception:
            pass

    stderr_thread = threading.Thread(target=_relay_stderr, daemon=True)
    stderr_thread.start()

    # Read stdout until we get the port announcement
    deadline = time.time() + 60  # 60s timeout (first load may download model)
    while time.time() < deadline:
        if _subprocess_proc.poll() is not None:
            rc = _subprocess_proc.returncode
            raise RuntimeError(
                f"VV worker died immediately (rc={rc}). "
                f"Check ComfyUI console for [worker] error messages."
            )
        line = _subprocess_proc.stdout.readline()
        if not line:
            continue
        line = line.strip()
        if line.startswith("VIBEVOICE_PORT="):
            _subprocess_port = int(line.split("=", 1)[1])
            _subprocess_url = f"http://127.0.0.1:{_subprocess_port}"
            log.info(f"VV worker ready on port {_subprocess_port}")
            return _subprocess_port

    # Timeout — kill and raise
    _subprocess_proc.kill()
    raise RuntimeError("VV worker did not announce port within 60s")


def _ensure_subprocess():
    """Ensure subprocess is running. Start if dead. Thread-safe."""
    global _subprocess_proc
    with _subprocess_lock:
        if _subprocess_proc is not None and _subprocess_proc.poll() is None:
            return  # still running
        if _subprocess_proc is not None:
            log.warning("VV worker died — restarting...")
        _start_subprocess()


def _kill_subprocess():
    """Kill the subprocess if running."""
    global _subprocess_proc, _subprocess_port, _subprocess_url
    with _subprocess_lock:
        if _subprocess_proc is not None:
            log.info("Stopping VV worker...")
            _subprocess_proc.terminate()
            try:
                _subprocess_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _subprocess_proc.kill()
            _subprocess_proc = None
            _subprocess_port = None
            _subprocess_url = None


def unload_vibevoice():
    """Unload model in subprocess or kill subprocess entirely."""
    try:
        _proxy_json_post("/unload", {}, timeout=10)
    except Exception:
        pass


# Register cleanup on exit
atexit.register(_kill_subprocess)


# ── HTTP proxy helpers ───────────────────────────────────────────────────────

def _proxy_json_post(path: str, data: dict, timeout: int = 120) -> tuple:
    """POST JSON to subprocess. Returns (status, body_bytes, content_type)."""
    _ensure_subprocess()
    body = json.dumps(data).encode()
    req = urllib.request.Request(
        f"{_subprocess_url}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("Content-Type", "")
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
        # Subprocess may have died — restart and retry once
        log.warning("Connection to VV worker failed — restarting...")
        _kill_subprocess()
        _ensure_subprocess()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read(), resp.headers.get("Content-Type", "")
        except Exception as e2:
            raise RuntimeError(f"VV worker unreachable after restart: {e2}")


def _proxy_get(path: str, timeout: int = 10) -> tuple:
    """GET from subprocess. Returns (status, body_bytes, content_type)."""
    _ensure_subprocess()
    req = urllib.request.Request(f"{_subprocess_url}{path}", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("Content-Type", "")


# ── HTTP endpoints (same signatures as before) ──────────────────────────────

@routes.get("/vibevoice_tts/voices")
async def vibevoice_voices(request):
    """Return available VibeVoice models + voices + RVC models."""
    loop = asyncio.get_event_loop()
    try:
        status, body, _ = await loop.run_in_executor(
            None, lambda: _proxy_get("/voices", timeout=15)
        )
        data = json.loads(body)
    except Exception as e:
        log.warning(f"Failed to get voices from worker: {e}")
        data = {"models": [], "current_model": None, "voices": []}

    # Augment with RVC models (RVC runs in main process)
    data["rvc_models"] = _get_rvc_models()
    return web.json_response(data)


@routes.post("/vibevoice_tts/speak")
async def vibevoice_speak(request):
    """Generate speech from text using VibeVoice (via subprocess)."""

    # Parse request (supports both JSON and multipart for voice reference)
    voice_ref_bytes = None
    if request.content_type and "multipart" in request.content_type:
        try:
            reader = await request.multipart()
            data = {}
            async for field in reader:
                if field.name == "voice_ref":
                    voice_ref_bytes = await field.read()
                else:
                    data[field.name] = (await field.read()).decode()
        except Exception as e:
            return web.json_response({"error": f"Multipart parse error: {e}"}, status=400)
    else:
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON"}, status=400)

    text = data.get("text", "").strip()
    if not text:
        return web.json_response({"error": "No text provided"}, status=400)

    model_name      = data.get("model", "vibevoice-1.5B")
    voice_name      = data.get("voice", "en-Carter_man")
    cfg_scale       = float(data.get("cfg_scale", 1.5))
    seed            = int(data.get("seed", 42))
    inference_steps = int(data.get("inference_steps", 10))
    rvc_model       = data.get("rvc_model", "").strip()
    rvc_pitch       = int(data.get("rvc_pitch", 0))

    # Build request for subprocess
    speak_data = {
        "text":            text,
        "model":           model_name,
        "voice":           voice_name,
        "cfg_scale":       cfg_scale,
        "seed":            seed,
        "inference_steps": inference_steps,
    }

    # Include voice reference as base64 if provided
    if voice_ref_bytes:
        speak_data["voice_ref_b64"] = base64.b64encode(voice_ref_bytes).decode()

    # Forward to subprocess
    loop = asyncio.get_event_loop()
    try:
        status, body, content_type = await loop.run_in_executor(
            None, lambda: _proxy_json_post("/speak", speak_data, timeout=120)
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return web.json_response({"error": f"VV worker error: {e}"}, status=500)

    if status != 200:
        try:
            err = json.loads(body)
            return web.json_response(err, status=status)
        except Exception:
            return web.json_response(
                {"error": body.decode(errors="replace")[:500]}, status=status
            )

    wav_bytes = body

    # ── Optional RVC post-processing (runs in main process) ──────────────
    if rvc_model:
        def _rvc_convert():
            from .rvc_server import convert_with_rvc
            return convert_with_rvc(wav_bytes, rvc_model, f0_up_key=rvc_pitch)

        try:
            wav_bytes = await loop.run_in_executor(None, _rvc_convert)
        except RuntimeError as e:
            print(f"[RVC] Skipped: {e}")
        except Exception as e:
            print(f"[RVC] Conversion failed: {e}")
            return web.json_response({"error": f"RVC error: {e}"}, status=500)

    return web.Response(
        body=wav_bytes,
        content_type="audio/wav",
        headers={"Content-Length": str(len(wav_bytes))},
    )


@routes.post("/vibevoice_tts/speak-stream")
async def vibevoice_speak_stream(request):
    """Stream audio chunks as they're generated (no RVC support in streaming mode)."""

    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    text = data.get("text", "").strip()
    if not text:
        return web.json_response({"error": "No text provided"}, status=400)

    speak_data = {
        "text":            text,
        "model":           data.get("model", "vibevoice-1.5B"),
        "voice":           data.get("voice", "en-Carter_man"),
        "cfg_scale":       float(data.get("cfg_scale", 1.5)),
        "seed":            int(data.get("seed", 42)),
        "inference_steps": int(data.get("inference_steps", 10)),
    }

    # Voice reference as base64
    if data.get("voice_ref_b64"):
        speak_data["voice_ref_b64"] = data["voice_ref_b64"]

    loop = asyncio.get_event_loop()

    # Open streaming connection to subprocess
    def _open_stream():
        _ensure_subprocess()
        body = json.dumps(speak_data).encode()
        req = urllib.request.Request(
            f"{_subprocess_url}/speak-stream",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=300)

    try:
        resp = await loop.run_in_executor(None, _open_stream)
    except Exception as e:
        # Retry once after restart
        _kill_subprocess()
        try:
            resp = await loop.run_in_executor(None, _open_stream)
        except Exception as e2:
            return web.json_response({"error": f"VV worker error: {e2}"}, status=500)

    sample_rate = resp.headers.get("X-Sample-Rate", "24000")

    # Create streaming response
    stream_resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "application/octet-stream",
            "X-Sample-Rate": sample_rate,
            "Transfer-Encoding": "chunked",
            "Cache-Control": "no-cache",
        },
    )
    await stream_resp.prepare(request)

    # Stream chunks from subprocess to client
    def _read_chunk():
        """Read one chunk from the subprocess chunked response."""
        try:
            data = resp.read(8192)  # Read in reasonable-sized blocks
            return data
        except Exception:
            return b""

    try:
        while True:
            chunk = await loop.run_in_executor(None, _read_chunk)
            if not chunk:
                break
            await stream_resp.write(chunk)
    except Exception as e:
        log.warning(f"Streaming error: {e}")
    finally:
        try:
            resp.close()
        except Exception:
            pass

    await stream_resp.write_eof()
    return stream_resp


@routes.post("/vibevoice_tts/unload")
async def vibevoice_unload(request):
    """Unload the VibeVoice model to free GPU memory."""
    loop = asyncio.get_event_loop()
    try:
        await loop.run_in_executor(None, unload_vibevoice)
    except Exception:
        pass
    return web.json_response({"status": "unloaded"})


# ── Helpers ──────────────────────────────────────────────────────────────────

def _get_rvc_models() -> list:
    try:
        from .rvc_server import _scan_models
        return _scan_models()
    except Exception:
        return []
