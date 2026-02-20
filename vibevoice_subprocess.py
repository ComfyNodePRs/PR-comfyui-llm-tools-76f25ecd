#!/usr/bin/env python
"""
VibeVoice TTS subprocess worker.

Runs in a separate process from ComfyUI with transformers 4.51.3 (prepended
via --deps-dir).  Exposes a lightweight HTTP server for TTS generation.

Usage (called by vibevoice_tts_server.py automatically):
    python vibevoice_subprocess.py --deps-dir <path> --cache-dir <path> \
           [--voices-dir <path>]

On startup it prints "VIBEVOICE_PORT=<port>" to stdout so the parent process
knows where to send requests.

Endpoints
---------
GET  /health   -> {"status": "ok"}
POST /speak    -> WAV bytes  (JSON body: text, model, cfg_scale, seed, ...)
POST /unload   -> {"status": "unloaded"}
GET  /voices   -> {"models": [...], "current_model": ..., "voices": [...]}
"""

from __future__ import annotations

# ── sys.path manipulation (MUST happen before any transformers import) ────────
import sys
import os
import argparse

def _setup_deps():
    """Parse --deps-dir and prepend it to sys.path."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--deps-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--voices-dir", action="append", default=[])
    args, _ = parser.parse_known_args()

    deps = os.path.abspath(args.deps_dir)
    sys.path.insert(0, deps)

    return args

_cli_args = _setup_deps()

# ── Now safe to import transformers / accelerate (from vv_deps) ──────────────
import json
import io
import gc
import time
import struct
import base64
import threading
import logging
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import torch
import numpy as np

log = logging.getLogger("VV-Worker")
logging.basicConfig(
    level=logging.INFO,
    format="[VV-Worker] %(message)s",
)

# Verify we got the right transformers version
import transformers
_tv = transformers.__version__
if not _tv.startswith("4."):
    log.error(f"Expected transformers 4.x, got {_tv} — deps-dir may not be first on sys.path")
    sys.exit(1)
log.info(f"transformers {_tv} | torch {torch.__version__} | Python {sys.version.split()[0]}")

# ── Globals ──────────────────────────────────────────────────────────────────
_vv_lock  = threading.Lock()
_vv_model = None
_vv_proc  = None
_vv_name  = None
_vv_arch  = None

CACHE_DIR  = _cli_args.cache_dir
VOICE_DIRS = _cli_args.voices_dir

# ── Model registry ───────────────────────────────────────────────────────────
VIBEVOICE_MODELS = {
    "vibevoice-realtime-0.5B": {
        "repo":        "microsoft/VibeVoice-Realtime-0.5B",
        "description": "Microsoft VibeVoice Realtime 0.5B — single speaker",
        "size":        "2.0GB",
        "speakers":    1,
        "arch":        "streaming",
    },
    "vibevoice-1.5B": {
        "repo":        "microsoft/VibeVoice-1.5B",
        "description": "Microsoft VibeVoice 1.5B — multi-speaker voice cloning",
        "size":        "5.4GB",
        "speakers":    4,
        "arch":        "standard",
    },
}

_MODELS_DIR_NAMES = ["TTS/vibevoice", "TTS/VibeVoice", "vibevoice", "VibeVoice"]


# ── Path helpers ─────────────────────────────────────────────────────────────

def _get_cache_dir() -> Path:
    d = Path(CACHE_DIR)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _find_voice_dirs() -> list[Path]:
    dirs = []
    for d in VOICE_DIRS:
        p = Path(d)
        if p.is_dir():
            dirs.append(p)
    # Also check inside the vibevoice package
    try:
        import vibevoice
        pkg_dir = Path(vibevoice.__file__).resolve().parent / "voices" / "streaming_model"
        if pkg_dir.is_dir() and pkg_dir not in dirs:
            dirs.append(pkg_dir)
    except Exception:
        pass
    return dirs


def _list_voices() -> dict[str, Path]:
    voices = {}
    for d in _find_voice_dirs():
        for pt in sorted(d.glob("*.pt")):
            name = pt.stem
            if name not in voices:
                voices[name] = pt
    return voices


def _safe_exists(p: Path) -> bool:
    """Check if path exists, handling broken Windows symlinks (WinError 1463)."""
    try:
        return p.exists()
    except OSError:
        return False


def _safe_is_dir(p: Path) -> bool:
    """Check if path is a directory, handling broken Windows symlinks."""
    try:
        return p.is_dir()
    except OSError:
        return False


def _find_local_model(model_name: str) -> str | None:
    """Search for a local model directory."""
    cache_dir = _get_cache_dir()
    # Check HF cache structure
    info = VIBEVOICE_MODELS.get(model_name, {})
    repo = info.get("repo", "")
    if repo:
        hf_dir_name = "models--" + repo.replace("/", "--")
        snapshots_dir = cache_dir / hf_dir_name / "snapshots"
        if _safe_is_dir(snapshots_dir):
            snaps = []
            for p in snapshots_dir.iterdir():
                try:
                    snaps.append((p, p.stat().st_mtime))
                except OSError:
                    snaps.append((p, 0))
            snaps.sort(key=lambda x: x[1], reverse=True)
            for snap, _ in snaps:
                if _safe_is_dir(snap) and _safe_exists(snap / "config.json"):
                    return str(snap)
    # Check standard model dir names
    try:
        base = cache_dir.parent.parent  # models/
        for sub in _MODELS_DIR_NAMES:
            d = base / sub / model_name
            if _safe_is_dir(d) and _safe_exists(d / "config.json"):
                return str(d)
    except Exception:
        pass
    return None


def _resolve_model_path(model_name: str) -> str:
    local = _find_local_model(model_name)
    if local:
        return local
    info = VIBEVOICE_MODELS.get(model_name)
    if info:
        return info["repo"]
    return model_name


def _is_repo_cached(repo_id: str) -> bool:
    hf_dir_name = "models--" + repo_id.replace("/", "--")
    snapshots_dir = _get_cache_dir() / hf_dir_name / "snapshots"
    if not _safe_is_dir(snapshots_dir):
        return False
    for snap in snapshots_dir.iterdir():
        if _safe_is_dir(snap) and (
            _safe_exists(snap / "config.json") or
            _safe_exists(snap / "tokenizer.json")
        ):
            return True
    return False


def _scan_local_models() -> list[str]:
    found = []
    try:
        base = _get_cache_dir().parent.parent  # models/
        for sub in _MODELS_DIR_NAMES:
            d = base / sub
            if _safe_is_dir(d):
                for child in d.iterdir():
                    if _safe_is_dir(child) and _safe_exists(child / "config.json"):
                        found.append(child.name)
    except Exception:
        pass
    return found


# ── Processor monkey-patch: remove "Speaker N:" from token stream ────────────

def _patch_processor_no_speaker_prefix(proc):
    """Monkey-patch _process_single() to encode text WITHOUT 'Speaker N:' prefix.

    The stock VibeVoice processor builds the token sequence as:
        <system prompt> <voice tokens> Text input:\n Speaker 0: hello\n Speech output:\n <speech_start>
    The model reads "Speaker 0:" aloud. This patch replaces the text input section
    with just the raw text (no speaker label), so the model only speaks the content.
    """
    import re as _re

    def _patched_process_single(text, voice_samples=None):
        # Strip Speaker prefix if present, otherwise use text as-is
        if isinstance(text, str):
            match = _re.match(r'^Speaker\s+(\d+)\s*:\s*(.*)$', text.strip(), _re.IGNORECASE)
            if match:
                actual_text = ' ' + match.group(2).strip()
            else:
                actual_text = ' ' + text.strip()
        else:
            actual_text = ' ' + str(text).strip()

        # Build token sequence matching processor's format but WITHOUT "Speaker N:"
        system_tokens = proc.tokenizer.encode(proc.system_prompt)

        # Process voice samples
        if voice_samples:
            voice_tokens, voice_speech_inputs, voice_speech_masks = proc._create_voice_prompt(
                voice_samples[:1])
        else:
            voice_tokens, voice_speech_inputs, voice_speech_masks = [], [], []

        full_tokens = system_tokens + voice_tokens
        speech_input_mask = [False] * len(system_tokens) + voice_speech_masks

        # Text input section — just the text, no "Speaker N:" prefix
        text_header = proc.tokenizer.encode(' Text input:\n', add_special_tokens=False)
        text_body = proc.tokenizer.encode(f"{actual_text}\n", add_special_tokens=False)
        full_tokens += text_header + text_body
        speech_input_mask += [False] * (len(text_header) + len(text_body))

        # Speech output section
        speech_header = proc.tokenizer.encode(' Speech output:\n', add_special_tokens=False)
        full_tokens += speech_header + [proc.tokenizer.speech_start_id]
        speech_input_mask += [False] * (len(speech_header) + 1)

        return {
            "input_ids": full_tokens,
            "speech_inputs": voice_speech_inputs if voice_speech_inputs else None,
            "speech_input_mask": speech_input_mask,
            "parsed_script": [(0, actual_text)],
            "all_speakers": [0],
        }

    proc._process_single = _patched_process_single
    log.info("[patch] Processor _process_single patched — no 'Speaker N:' in token stream")


# ── Model load / unload ──────────────────────────────────────────────────────

def _load_model(model_name: str = "vibevoice-1.5B"):
    """Load VibeVoice model and processor.  Must be called inside _vv_lock."""
    global _vv_model, _vv_proc, _vv_name, _vv_arch

    if _vv_model is not None and _vv_name == model_name:
        return

    if _vv_model is not None:
        _unload_model()

    model_path = _resolve_model_path(model_name)
    log.info(f"Loading model: {model_name} from {model_path}")
    t0 = time.perf_counter()

    model_info = VIBEVOICE_MODELS.get(model_name, {})
    arch = model_info.get("arch", "standard")

    if arch == "streaming":
        from vibevoice.modular.modeling_vibevoice_streaming_inference import (
            VibeVoiceStreamingForConditionalGenerationInference as ModelClass,
        )
    else:
        from vibevoice.modular.modeling_vibevoice_inference import (
            VibeVoiceForConditionalGenerationInference as ModelClass,
        )

    # Check CUDA availability and compatibility
    cuda_ok = False
    if torch.cuda.is_available():
        try:
            # Test that CUDA actually works (catches sm_xx capability mismatches)
            _test = torch.zeros(1, device="cuda")
            del _test
            cuda_ok = True
        except Exception as e:
            log.warning(f"CUDA available but not functional, falling back to CPU: {e}")

    dtype = (torch.bfloat16 if cuda_ok and torch.cuda.is_bf16_supported()
             else torch.float16 if cuda_ok
             else torch.float32)

    cache_dir = str(_get_cache_dir())
    target_device = "cuda" if cuda_ok else "cpu"

    # With transformers 4.51.3, the kwarg is always torch_dtype
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": dtype,
        "cache_dir": cache_dir,
        "device_map": target_device,
    }

    # Use local_files_only if already cached
    repo = model_info.get("repo", "")
    is_local = os.path.isdir(model_path)
    if is_local or (repo and _is_repo_cached(repo)):
        model_kwargs["local_files_only"] = True
        log.info("Using cached model (no network)")

    _vv_model = ModelClass.from_pretrained(model_path, **model_kwargs)
    _vv_model.eval()

    # Load processor
    proc_kwargs = {"trust_remote_code": True, "cache_dir": cache_dir}

    # Determine Qwen tokenizer repo for cache check
    if arch == "streaming":
        qwen_repo = "Qwen/Qwen2.5-0.5B"
    elif "7b" in model_name.lower():
        qwen_repo = "Qwen/Qwen2.5-7B"
    else:
        qwen_repo = "Qwen/Qwen2.5-1.5B"

    if _is_repo_cached(qwen_repo):
        proc_kwargs["local_files_only"] = True

    if arch == "streaming":
        from vibevoice.processor.vibevoice_streaming_processor import VibeVoiceStreamingProcessor
        try:
            _vv_proc = VibeVoiceStreamingProcessor.from_pretrained(model_path, **proc_kwargs)
        except Exception:
            fb = {k: v for k, v in proc_kwargs.items() if k != "local_files_only"}
            _vv_proc = VibeVoiceStreamingProcessor.from_pretrained(
                VIBEVOICE_MODELS.get(model_name, {}).get("repo", model_path), **fb)
    else:
        from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
        try:
            _vv_proc = VibeVoiceProcessor.from_pretrained(model_path, **proc_kwargs)
        except Exception:
            fb = {k: v for k, v in proc_kwargs.items() if k != "local_files_only"}
            _vv_proc = VibeVoiceProcessor.from_pretrained(
                VIBEVOICE_MODELS.get(model_name, {}).get("repo", model_path), **fb)

    _vv_name = model_name
    _vv_arch = arch

    # ── Monkey-patch processor to NOT include "Speaker N:" in token stream ──
    # The stock VibeVoice processor encodes "Speaker 0: <text>" into the token
    # sequence, and the model reads it aloud ("speaker zero ..."). We patch
    # _process_single() to encode just the text without the speaker prefix.
    if arch != "streaming" and hasattr(_vv_proc, '_process_single'):
        _patch_processor_no_speaker_prefix(_vv_proc)

    log.info(f"Loaded in {time.perf_counter() - t0:.1f}s (arch={arch})")


def _unload_model():
    global _vv_model, _vv_proc, _vv_name, _vv_arch
    if _vv_model is not None:
        try:
            _vv_model.cpu()
        except Exception:
            pass
        del _vv_model
        _vv_model = None
    if _vv_proc is not None:
        del _vv_proc
        _vv_proc = None
    _vv_name = None
    _vv_arch = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── Inference ────────────────────────────────────────────────────────────────

def generate_speech(text: str,
                    model_name: str = "vibevoice-1.5B",
                    voice: str = "en-Carter_man",
                    voice_ref: bytes | None = None,
                    cfg_scale: float = 1.5,
                    seed: int = 42,
                    inference_steps: int = 10) -> tuple[bytes, int]:
    with _vv_lock:
        _load_model(model_name)
        device = next(_vv_model.parameters()).device

        try:
            _vv_model.set_ddpm_inference_steps(num_steps=inference_steps)
        except Exception:
            pass

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        if _vv_arch == "streaming":
            return _generate_streaming(text, voice, cfg_scale, device)
        else:
            return _generate_standard(text, voice_ref, cfg_scale, device)


def _create_synthetic_voice_sample(speaker_idx: int = 0) -> np.ndarray:
    """Synthetic voice sample fallback when no reference audio provided."""
    sample_rate = 24000
    duration = 1.0
    samples = int(sample_rate * duration)
    t = np.linspace(0, duration, samples, False)

    base_frequencies = [120, 180, 140, 200]
    base_freq = base_frequencies[speaker_idx % len(base_frequencies)]
    formant1 = 800 + speaker_idx * 100
    formant2 = 1200 + speaker_idx * 150

    voice_sample = (
        0.6  * np.sin(2 * np.pi * base_freq * t) +
        0.25 * np.sin(2 * np.pi * base_freq * 2 * t) +
        0.15 * np.sin(2 * np.pi * base_freq * 3 * t) +
        0.1  * np.sin(2 * np.pi * formant1 * t) * np.exp(-t * 2) +
        0.05 * np.sin(2 * np.pi * formant2 * t) * np.exp(-t * 3) +
        0.02 * np.random.normal(0, 1, len(t))
    )

    vibrato_freq = 4 + speaker_idx * 0.3
    envelope = np.exp(-t * 0.3) * (1 + 0.1 * np.sin(2 * np.pi * vibrato_freq * t))
    voice_sample *= envelope * 0.08
    return voice_sample.astype(np.float32)


def _generate_streaming(text: str, voice: str, cfg_scale: float, device):
    """Generate speech using the streaming Realtime-0.5B model."""
    import copy

    voices = _list_voices()
    if voice not in voices:
        voice = next(iter(voices)) if voices else None
        if voice is None:
            raise RuntimeError("No voice .pt files found")

    voice_path = voices[voice]
    log.info(f"Using voice: {voice} from {voice_path}")
    all_prefilled_outputs = torch.load(voice_path, map_location=device, weights_only=False)

    if not text.strip().lower().startswith("speaker"):
        script_text = f"Speaker 1: {text}"
    else:
        script_text = text

    inputs = _vv_proc.process_input_with_cached_prompt(
        text=script_text,
        cached_prompt=all_prefilled_outputs,
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )

    for k, v in inputs.items():
        if torch.is_tensor(v):
            inputs[k] = v.to(device)

    generation_kwargs = {
        "tokenizer":    _vv_proc.tokenizer,
        "cfg_scale":    cfg_scale,
        "generation_config": {"do_sample": False},
        "all_prefilled_outputs": copy.deepcopy(all_prefilled_outputs),
        "max_new_tokens": None,
        "verbose": True,
    }

    with torch.no_grad():
        output = _vv_model.generate(**inputs, **generation_kwargs)

    if hasattr(output, 'speech_outputs') and output.speech_outputs and output.speech_outputs[0] is not None:
        audio_tensor = output.speech_outputs[0]
    else:
        raise RuntimeError("VibeVoice generate returned no speech outputs")

    sample_rate = 24000
    return _write_wav_bytes(audio_tensor, sample_rate), sample_rate


def _generate_standard(text: str, voice_ref: bytes | None, cfg_scale: float, device):
    """Generate speech using the standard 1.5B/7B model."""

    # Ensure bos_token_id is set
    if hasattr(_vv_model, 'generation_config'):
        if not hasattr(_vv_model.generation_config, 'bos_token_id') or _vv_model.generation_config.bos_token_id is None:
            _vv_model.generation_config.bos_token_id = 151643
    if hasattr(_vv_model, 'config'):
        if not hasattr(_vv_model.config, 'bos_token_id') or _vv_model.config.bos_token_id is None:
            _vv_model.config.bos_token_id = 151643

    # Prepare voice sample
    voice_np = None
    if voice_ref:
        try:
            import soundfile as sf
            buf = io.BytesIO(voice_ref)
            audio, sr = sf.read(buf, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != 24000:
                from scipy.signal import resample_poly
                from math import gcd
                g = gcd(24000, sr)
                audio = resample_poly(audio, 24000 // g, sr // g).astype(np.float32)
            rms = np.sqrt(np.mean(audio ** 2))
            if rms > 1e-6:
                audio = audio * (10 ** (-25 / 20) / rms)
            max_val = np.abs(audio).max()
            if max_val > 1.0:
                audio = audio / (max_val + 1e-6)
            voice_np = audio.astype(np.float32)
        except Exception as e:
            log.warning(f"Failed to process voice reference: {e}")

    if voice_np is None:
        voice_np = _create_synthetic_voice_sample(0)

    # Pass plain text — our patched _process_single() handles it without
    # adding "Speaker N:" prefix to the token stream.
    inputs = _vv_proc(
        [text],
        voice_samples=[[voice_np]],
        return_tensors="pt",
        return_attention_mask=True,
    )

    # Validate inputs
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            if torch.any(torch.isnan(value)) or torch.any(torch.isinf(value)):
                raise ValueError(f"Invalid NaN/Inf values in input tensor: {key}")

    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    generation_kwargs = {
        "tokenizer":    _vv_proc.tokenizer,
        "cfg_scale":    cfg_scale,
        "do_sample":    False,
        "bos_token_id": 151643,
        "eos_token_id": _vv_proc.tokenizer.eos_token_id,
        "pad_token_id": _vv_proc.tokenizer.eos_token_id,
    }

    with torch.no_grad():
        output = _vv_model.generate(**inputs, **generation_kwargs)

    if hasattr(output, 'speech_outputs') and output.speech_outputs and output.speech_outputs[0] is not None:
        audio_tensor = output.speech_outputs[0]
    else:
        raise RuntimeError("VibeVoice generate returned no speech outputs")

    sample_rate = 24000
    return _write_wav_bytes(audio_tensor, sample_rate), sample_rate


# ── WAV encoder ──────────────────────────────────────────────────────────────

def _write_wav_bytes(audio, sample_rate: int) -> bytes:
    if isinstance(audio, torch.Tensor):
        audio_np = audio.float().detach().cpu().numpy()
    else:
        audio_np = np.asarray(audio, dtype=np.float32)
    audio_np = audio_np.squeeze()

    try:
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, audio_np, sample_rate, format="WAV", subtype="FLOAT")
        return buf.getvalue()
    except ImportError:
        pass

    # Fallback: 16-bit PCM
    audio_int16 = np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)
    data = audio_int16.tobytes()
    num_ch, bps = 1, 16
    byte_rate   = sample_rate * num_ch * bps // 8
    block_align = num_ch * bps // 8
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(data)))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<I", 16))
    buf.write(struct.pack("<HH", 1, num_ch))
    buf.write(struct.pack("<II", sample_rate, byte_rate))
    buf.write(struct.pack("<HH", block_align, bps))
    buf.write(b"data")
    buf.write(struct.pack("<I", len(data)))
    buf.write(data)
    return buf.getvalue()


# ── HTTP server ──────────────────────────────────────────────────────────────

class VVRequestHandler(BaseHTTPRequestHandler):
    """Lightweight HTTP handler for VibeVoice TTS requests."""

    def do_GET(self):
        if self.path == "/health":
            self._json_response({"status": "ok"})
        elif self.path == "/voices":
            self._handle_voices()
        else:
            self._json_response({"error": "not found"}, 404)

    def do_POST(self):
        if self.path == "/speak":
            self._handle_speak()
        elif self.path == "/speak-stream":
            self._handle_speak_stream()
        elif self.path == "/unload":
            self._handle_unload()
        else:
            self._json_response({"error": "not found"}, 404)

    def _handle_speak(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            data = json.loads(body)

            text            = data.get("text", "").strip()
            model_name      = data.get("model", "vibevoice-1.5B")
            voice_name      = data.get("voice", "en-Carter_man")
            cfg_scale       = float(data.get("cfg_scale", 1.5))
            seed            = int(data.get("seed", 42))
            inference_steps = int(data.get("inference_steps", 10))

            # Decode voice reference if provided as base64
            voice_ref = None
            if data.get("voice_ref_b64"):
                voice_ref = base64.b64decode(data["voice_ref_b64"])

            if not text:
                self._json_response({"error": "No text provided"}, 400)
                return

            t0 = time.perf_counter()
            wav_bytes, sr = generate_speech(
                text,
                model_name=model_name,
                voice=voice_name,
                voice_ref=voice_ref,
                cfg_scale=cfg_scale,
                seed=seed,
                inference_steps=inference_steps,
            )
            elapsed = time.perf_counter() - t0
            log.info(f"{elapsed:.1f}s | model={model_name} | {len(text)} chars")

            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)

        except Exception as e:
            import traceback
            traceback.print_exc()
            self._json_response({"error": str(e)}, 500)

    def _handle_speak_stream(self):
        """Stream audio chunks as raw float32 PCM as they're generated."""
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            data = json.loads(body)

            text            = data.get("text", "").strip()
            model_name      = data.get("model", "vibevoice-1.5B")
            voice_name      = data.get("voice", "en-Carter_man")
            cfg_scale       = float(data.get("cfg_scale", 1.5))
            seed            = int(data.get("seed", 42))
            inference_steps = int(data.get("inference_steps", 10))

            voice_ref = None
            if data.get("voice_ref_b64"):
                voice_ref = base64.b64decode(data["voice_ref_b64"])

            if not text:
                self._json_response({"error": "No text provided"}, 400)
                return

            from vibevoice.modular.streamer import AudioStreamer
            import threading

            streamer = AudioStreamer(batch_size=1, stop_signal=None, timeout=120)
            gen_error = [None]

            def _run_generate():
                try:
                    with _vv_lock:
                        _load_model(model_name)
                        device = next(_vv_model.parameters()).device
                        try:
                            _vv_model.set_ddpm_inference_steps(num_steps=inference_steps)
                        except Exception:
                            pass
                        torch.manual_seed(seed)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed(seed)

                        if _vv_arch == "streaming":
                            # Streaming model — use voice .pt and audio_streamer
                            import copy
                            voices = _list_voices()
                            voice = voice_name
                            if voice not in voices:
                                voice = next(iter(voices)) if voices else None
                                if voice is None:
                                    raise RuntimeError("No voice .pt files found")
                            voice_path = voices[voice]
                            all_prefilled = torch.load(voice_path, map_location=device, weights_only=False)

                            if not text.strip().lower().startswith("speaker"):
                                script_text = f"Speaker 1: {text}"
                            else:
                                script_text = text

                            inputs = _vv_proc.process_input_with_cached_prompt(
                                text=script_text,
                                cached_prompt=all_prefilled,
                                padding=True,
                                return_tensors="pt",
                                return_attention_mask=True,
                            )
                            for k, v in inputs.items():
                                if torch.is_tensor(v):
                                    inputs[k] = v.to(device)

                            gen_kwargs = {
                                "tokenizer":    _vv_proc.tokenizer,
                                "cfg_scale":    cfg_scale,
                                "generation_config": {"do_sample": False},
                                "all_prefilled_outputs": copy.deepcopy(all_prefilled),
                                "max_new_tokens": None,
                                "verbose": False,
                                "audio_streamer": streamer,
                            }
                            with torch.no_grad():
                                _vv_model.generate(**inputs, **gen_kwargs)
                        else:
                            # Standard model — use voice reference and audio_streamer
                            voice_np = None
                            if voice_ref:
                                try:
                                    import soundfile as sf
                                    buf = io.BytesIO(voice_ref)
                                    audio, sr = sf.read(buf, dtype="float32")
                                    if audio.ndim > 1:
                                        audio = audio.mean(axis=1)
                                    if sr != 24000:
                                        from scipy.signal import resample_poly
                                        from math import gcd
                                        g = gcd(24000, sr)
                                        audio = resample_poly(audio, 24000 // g, sr // g).astype(np.float32)
                                    rms = np.sqrt(np.mean(audio ** 2))
                                    if rms > 1e-6:
                                        audio = audio / rms * 0.1
                                    max_val = np.abs(audio).max()
                                    if max_val > 1.0:
                                        audio = audio / (max_val + 1e-6)
                                    voice_np = audio.astype(np.float32)
                                except Exception as e:
                                    log.warning(f"Failed to process voice ref: {e}")
                            if voice_np is None:
                                voice_np = _create_synthetic_voice_sample(0)

                            if hasattr(_vv_model, 'generation_config'):
                                if not hasattr(_vv_model.generation_config, 'bos_token_id') or _vv_model.generation_config.bos_token_id is None:
                                    _vv_model.generation_config.bos_token_id = 151643
                            if hasattr(_vv_model, 'config'):
                                if not hasattr(_vv_model.config, 'bos_token_id') or _vv_model.config.bos_token_id is None:
                                    _vv_model.config.bos_token_id = 151643

                            inputs = _vv_proc(
                                [text],
                                voice_samples=[[voice_np]],
                                return_tensors="pt",
                                return_attention_mask=True,
                            )
                            for key, value in inputs.items():
                                if isinstance(value, torch.Tensor):
                                    inputs[key] = value.to(device)

                            gen_kwargs = {
                                "tokenizer":    _vv_proc.tokenizer,
                                "cfg_scale":    cfg_scale,
                                "generation_config": {"bos_token_id": 151643, "do_sample": False},
                                "verbose": False,
                                "audio_streamer": streamer,
                            }
                            with torch.no_grad():
                                _vv_model.generate(**inputs, **gen_kwargs)
                except Exception as e:
                    gen_error[0] = e
                    import traceback
                    traceback.print_exc()
                finally:
                    # Ensure streamer ends so consumer unblocks
                    try:
                        streamer.end()
                    except Exception:
                        pass

            # Start generation in background thread
            thread = threading.Thread(target=_run_generate, daemon=True)
            thread.start()

            # Send chunked streaming response
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("X-Sample-Rate", "24000")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            t0 = time.perf_counter()
            chunk_count = 0

            # Iterate audio chunks from streamer
            for chunk in streamer.get_stream(0):
                pcm_bytes = chunk.float().numpy().tobytes()
                # Write HTTP chunked encoding: hex length + CRLF + data + CRLF
                self.wfile.write(f"{len(pcm_bytes):x}\r\n".encode())
                self.wfile.write(pcm_bytes)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                chunk_count += 1

            # Terminal chunk
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

            thread.join(timeout=10)
            elapsed = time.perf_counter() - t0
            log.info(f"Streamed {chunk_count} chunks in {elapsed:.1f}s | model={model_name}")

            if gen_error[0]:
                log.error(f"Generation error: {gen_error[0]}")

        except Exception as e:
            import traceback
            traceback.print_exc()
            try:
                self._json_response({"error": str(e)}, 500)
            except Exception:
                pass  # Headers may already be sent

    def _handle_unload(self):
        with _vv_lock:
            _unload_model()
        self._json_response({"status": "unloaded"})

    def _handle_voices(self):
        local = _scan_local_models()
        models_info = []
        seen = set()
        for name, info in VIBEVOICE_MODELS.items():
            entry = {
                "name":        name,
                "description": info["description"],
                "size":        info["size"],
                "speakers":    info["speakers"],
                "local":       name in local or bool(_find_local_model(name)),
            }
            models_info.append(entry)
            seen.add(name)
        for lname in local:
            if lname not in seen:
                models_info.append({
                    "name":        lname,
                    "description": "Local VibeVoice model",
                    "size":        "unknown",
                    "speakers":    1,
                    "local":       True,
                })
        voices_list = sorted(_list_voices().keys())
        self._json_response({
            "models":        models_info,
            "current_model": _vv_name,
            "voices":        voices_list,
        })

    def _json_response(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        """Route HTTP server logs through our logger."""
        log.debug(format % args)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    server = HTTPServer(("127.0.0.1", 0), VVRequestHandler)
    port = server.server_address[1]

    # Signal port to parent process (format is exact — parent parses this)
    print(f"VIBEVOICE_PORT={port}", flush=True)
    log.info(f"Listening on 127.0.0.1:{port}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Shutting down")
        server.shutdown()


if __name__ == "__main__":
    main()
