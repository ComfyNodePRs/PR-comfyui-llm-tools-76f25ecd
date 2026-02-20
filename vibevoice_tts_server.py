"""
Server-side API routes for VibeVoice TTS in the LLM Chat widget.

VibeVoice is Microsoft's LLM-based real-time TTS system (Qwen2.5 backbone +
diffusion head). The 0.5B realtime model is single-speaker; the 1.5B and 7B
models support voice cloning from a reference audio.

Install:
    git clone https://github.com/microsoft/VibeVoice.git
    cd VibeVoice && pip install -e .[streamingtts]

Model is loaded lazily on first request and cached between calls.

Endpoints:
  POST /vibevoice_tts/speak   - Generate audio from text, return WAV
  POST /vibevoice_tts/unload  - Unload the model to free memory
  GET  /vibevoice_tts/voices  - Returns available models / capabilities
"""

import io
import os
import gc
import time
import struct
import threading
import logging
from pathlib import Path

from aiohttp import web
from server import PromptServer

log = logging.getLogger("VibeVoice-TTS")

_VIBEVOICE_INSTALL_URL = "git+https://github.com/FushionHub/VibeVoice.git"

routes = PromptServer.instance.routes

_vv_lock   = threading.Lock()
_vv_model  = None
_vv_proc   = None
_vv_name   = None   # currently loaded model name
_vv_arch   = None   # "streaming" or "standard"

# ── Voice cache directory (for streaming model .pt files) ──────────────────────
_VOICE_DIR = Path(__file__).parent / "voices" / "streaming_model"
# Fallback: also check in the installed vibevoice package
_VOICE_DIR_PKG = Path(__file__).resolve().parents[0]  # this file's dir

# ── Model registry ─────────────────────────────────────────────────────────────
# We default to the 1.5B standard model — it's more stable with transformers 5.x
# and well-tested. The 0.5B streaming model is kept as an option.
VIBEVOICE_MODELS = {
    "vibevoice-realtime-0.5B": {
        "repo":        "microsoft/VibeVoice-Realtime-0.5B",
        "description": "Microsoft VibeVoice Realtime 0.5B — single speaker, ~200ms latency",
        "size":        "2.0GB",
        "speakers":    1,
        "arch":        "streaming",   # uses VibeVoiceStreaming* classes
    },
    "vibevoice-1.5B": {
        "repo":        "microsoft/VibeVoice-1.5B",
        "description": "Microsoft VibeVoice 1.5B — multi-speaker voice cloning",
        "size":        "5.4GB",
        "speakers":    4,
        "arch":        "standard",    # uses VibeVoice* classes
    },
}

_MODELS_DIR_NAMES = ["TTS/vibevoice", "TTS/VibeVoice", "vibevoice", "VibeVoice"]


def _get_cache_dir() -> Path:
    """Return the local cache directory for VibeVoice model downloads.

    Uses ComfyUI/models/TTS/VibeVoice/ so that HuggingFace downloads are
    stored alongside other ComfyUI models instead of in the system-wide
    ~/.cache/huggingface directory.
    """
    try:
        import folder_paths
        base = Path(folder_paths.base_path) / "models" / "TTS" / "VibeVoice"
    except Exception:
        base = Path(__file__).resolve().parent / "models" / "VibeVoice"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _find_voice_dirs() -> list[Path]:
    """Return directories that may contain voice .pt files."""
    dirs = []
    # 1. Alongside this file
    d1 = Path(__file__).parent / "voices" / "streaming_model"
    if d1.is_dir():
        dirs.append(d1)
    # 2. Inside installed vibevoice package
    try:
        import vibevoice
        pkg_dir = Path(vibevoice.__file__).resolve().parent / "voices" / "streaming_model"
        if pkg_dir.is_dir() and pkg_dir not in dirs:
            dirs.append(pkg_dir)
    except Exception:
        pass
    return dirs


def _list_voices() -> dict[str, Path]:
    """Return {voice_name: path} for available .pt voice files."""
    voices = {}
    for d in _find_voice_dirs():
        for pt in sorted(d.glob("*.pt")):
            name = pt.stem  # e.g. "en-Carter_man"
            if name not in voices:
                voices[name] = pt
    return voices


def _find_local_model(model_name: str) -> str | None:
    """Search ComfyUI model directories for a local copy of the model."""
    try:
        import folder_paths
        search_dirs = folder_paths.get_folder_paths("checkpoints") + \
                      folder_paths.get_folder_paths("diffusers")
    except Exception:
        search_dirs = []

    # Also check the standard ComfyUI models/ tree
    try:
        base = Path(folder_paths.base_path) / "models"
        for sub in _MODELS_DIR_NAMES:
            d = base / sub / model_name
            if d.is_dir() and (d / "config.json").exists():
                return str(d)
    except Exception:
        pass

    for d in search_dirs:
        candidate = Path(d) / model_name
        if candidate.is_dir() and (candidate / "config.json").exists():
            return str(candidate)

    # Also check inside our HuggingFace cache_dir for the HF cache structure
    # HF stores as: cache_dir/models--org--name/snapshots/<hash>/
    try:
        cache_dir = _get_cache_dir()
        info = VIBEVOICE_MODELS.get(model_name, {})
        repo = info.get("repo", "")
        if repo:
            hf_dir_name = "models--" + repo.replace("/", "--")
            snapshots_dir = cache_dir / hf_dir_name / "snapshots"
            if snapshots_dir.is_dir():
                # Pick the latest snapshot (most recently modified)
                snaps = sorted(snapshots_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
                for snap in snaps:
                    if snap.is_dir() and (snap / "config.json").exists():
                        return str(snap)
    except Exception:
        pass

    return None


def _scan_local_models() -> list[str]:
    """Return list of locally installed VibeVoice model names."""
    found = []
    try:
        import folder_paths
        base = Path(folder_paths.base_path) / "models"
        for sub in _MODELS_DIR_NAMES:
            d = base / sub
            if d.is_dir():
                for child in d.iterdir():
                    if child.is_dir() and (child / "config.json").exists():
                        found.append(child.name)
    except Exception:
        pass
    return found


def _resolve_model_path(model_name: str) -> str:
    """Return local path or HuggingFace repo ID for the given model name."""
    local = _find_local_model(model_name)
    if local:
        return local
    info = VIBEVOICE_MODELS.get(model_name)
    if info:
        return info["repo"]
    # Treat as a raw HF repo ID
    return model_name


def _is_repo_cached(repo_id: str, cache_dir: str) -> bool:
    """Check if a HuggingFace repo is already downloaded in our cache directory.

    Looks for the HF hub cache structure:
        cache_dir/models--org--name/snapshots/<hash>/config.json
    OR for the Qwen tokenizer:
        cache_dir/models--org--name/snapshots/<hash>/tokenizer.json
    """
    hf_dir_name = "models--" + repo_id.replace("/", "--")
    snapshots_dir = Path(cache_dir) / hf_dir_name / "snapshots"
    if not snapshots_dir.is_dir():
        return False
    for snap in snapshots_dir.iterdir():
        if snap.is_dir() and (
            (snap / "config.json").exists() or
            (snap / "tokenizer.json").exists()
        ):
            return True
    return False


# ── Compatibility patches for newer transformers versions ──────────────────────

def _apply_transformers_patches():
    """
    Apply compatibility patches for VibeVoice with transformers 5.x.

    Based on TTS-Audio-Suite's transformers_compatibility.py approach.
    Safe to call multiple times — each patch is guarded by a sentinel flag.

    Patches applied:
      1. VibeVoiceConfig.num_hidden_layers — adds missing attribute from decoder_config
      2. DynamicCache .key_cache/.value_cache — adds compatibility properties so
         VibeVoice's old-style cache access (.key_cache[i], .value_cache[i]) works
         with transformers 5.x's new DynamicCache that uses .layers[i].keys/.values
    """
    try:
        import transformers  # noqa: F401

        # Patch 1: num_hidden_layers missing from VibeVoiceConfig
        # (transformers 4.51.3+ DynamicCache init requires decoder_config.num_hidden_layers)
        try:
            from vibevoice.modular.modular_vibevoice_config import VibeVoiceConfig
            if not hasattr(VibeVoiceConfig, "_patched_num_hidden_layers"):
                _orig_init = VibeVoiceConfig.__init__
                def _patched_init(self, *args, **kwargs):
                    _orig_init(self, *args, **kwargs)
                    if not hasattr(self, "num_hidden_layers"):
                        dc = getattr(self, "decoder_config", None)
                        if dc:
                            self.num_hidden_layers = getattr(dc, "num_hidden_layers", 24)
                VibeVoiceConfig.__init__ = _patched_init
                VibeVoiceConfig._patched_num_hidden_layers = True
                log.info("[patch] VibeVoiceConfig.num_hidden_layers — OK")
        except Exception as e:
            log.debug(f"[patch] VibeVoiceConfig.num_hidden_layers — skipped: {e}")

        # Patch 2: DynamicCache .key_cache / .value_cache compatibility properties
        # Transformers 5.x stores cache in .layers[i].keys/.values instead of
        # .key_cache[i]/.value_cache[i].  VibeVoice's generate() code uses the old
        # format.  Rather than patching every access site in VibeVoice, we add
        # .key_cache and .value_cache as property getters on DynamicCache itself,
        # so any code using the old API continues to work transparently.
        # (From TTS-Audio-Suite's patch_dynamic_cache_key_value_cache)
        try:
            from transformers.cache_utils import DynamicCache
            if not hasattr(DynamicCache, "_vibevoice_cache_patched"):
                original_cache_init = DynamicCache.__init__

                def _patched_cache_init(self, *args, **kwargs):
                    if not hasattr(self, '_key_cache'):
                        self._key_cache = []
                    if not hasattr(self, '_value_cache'):
                        self._value_cache = []
                    try:
                        original_cache_init(self, *args, **kwargs)
                    except AttributeError as e:
                        if "property" in str(e) and "no setter" in str(e):
                            pass  # expected — the new properties handle it
                        else:
                            raise

                def _key_cache_getter(self):
                    if hasattr(self, '_key_cache') and self._key_cache:
                        return self._key_cache
                    # Fall through to .layers for transformers 5.x
                    if hasattr(self, 'layers') and self.layers:
                        return [layer.keys for layer in self.layers]
                    return []

                def _key_cache_setter(self, value):
                    self._key_cache = value

                def _value_cache_getter(self):
                    if hasattr(self, '_value_cache') and self._value_cache:
                        return self._value_cache
                    if hasattr(self, 'layers') and self.layers:
                        return [layer.values for layer in self.layers]
                    return []

                def _value_cache_setter(self, value):
                    self._value_cache = value

                DynamicCache.__init__ = _patched_cache_init
                DynamicCache.key_cache = property(_key_cache_getter, _key_cache_setter)
                DynamicCache.value_cache = property(_value_cache_getter, _value_cache_setter)
                DynamicCache._vibevoice_cache_patched = True
                log.info("[patch] DynamicCache .key_cache/.value_cache properties — OK")
        except Exception as e:
            log.debug(f"[patch] DynamicCache properties — skipped: {e}")

    except ImportError:
        pass


# ── Model load / unload ────────────────────────────────────────────────────────

def _load_model(model_name: str = "vibevoice-1.5B"):
    """Load VibeVoice model and processor. Must be called inside _vv_lock."""
    global _vv_model, _vv_proc, _vv_name, _vv_arch

    if _vv_model is not None and _vv_name == model_name:
        return  # already loaded

    # Unload previous model first
    if _vv_model is not None:
        _unload_model()

    _apply_transformers_patches()

    import torch

    model_path = _resolve_model_path(model_name)
    log.info(f"Loading VibeVoice model: {model_name} from {model_path}")
    t0 = time.perf_counter()

    # Determine architecture: streaming (Realtime-0.5B) vs standard (1.5B, 7B)
    model_info = VIBEVOICE_MODELS.get(model_name, {})
    arch = model_info.get("arch", "standard")     # default to standard (1.5B/7B)

    if arch == "streaming":
        from vibevoice.modular.modeling_vibevoice_streaming_inference import (
            VibeVoiceStreamingForConditionalGenerationInference as ModelClass,
        )
    else:
        from vibevoice.modular.modeling_vibevoice_inference import (
            VibeVoiceForConditionalGenerationInference as ModelClass,
        )

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() \
            else torch.float16 if torch.cuda.is_available() \
            else torch.float32

    # Detect whether from_pretrained accepts `dtype` (new) or `torch_dtype` (old).
    # Version checks are unreliable, so just inspect the actual signature.
    import inspect as _insp
    _fp_sig = _insp.signature(ModelClass.from_pretrained)
    dtype_kwarg = "dtype" if "dtype" in _fp_sig.parameters else "torch_dtype"

    cache_dir = str(_get_cache_dir())

    # ── Determine if we can skip network calls ─────────────────────────
    # If the model repo is already cached locally, use local_files_only=True
    # to avoid HuggingFace doing HTTP HEAD requests on every restart.
    repo_id = model_info.get("repo", "")
    is_local_path = os.path.isdir(model_path)  # True if _find_local_model found it
    model_cached = is_local_path or (repo_id and _is_repo_cached(repo_id, cache_dir))
    # Also check if the Qwen tokenizer is cached (needed by the processor).
    # Streaming 0.5B uses Qwen2.5-0.5B; standard 1.5B/7B uses Qwen2.5-1.5B/7B.
    if arch == "streaming":
        qwen_repo = "Qwen/Qwen2.5-0.5B"
    elif "7b" in model_name.lower():
        qwen_repo = "Qwen/Qwen2.5-7B"
    else:
        qwen_repo = "Qwen/Qwen2.5-1.5B"
    qwen_cached = _is_repo_cached(qwen_repo, cache_dir)

    if model_cached:
        log.info("Model cache found — loading locally (no network)")
    else:
        log.info("Model not cached — will download from HuggingFace")

    # ── Use device_map for fast loading (TTS-Audio-Suite pattern) ────
    # device_map lets transformers use meta-init + direct-to-device weight
    # loading, avoiding the slow CPU-allocate → load → .cuda() round-trip.
    target_device = "cuda" if torch.cuda.is_available() else "cpu"

    model_kwargs = {
        "trust_remote_code": True,
        dtype_kwarg: dtype,
        "cache_dir": cache_dir,
        "device_map": target_device,
    }
    if model_cached and not is_local_path:
        model_kwargs["local_files_only"] = True

    # Suppress the per-weight tqdm progress bar that floods the console
    # (thousands of "Loading weights: Materializing param=..." lines).
    import logging as _logging
    _hf_logger = _logging.getLogger("transformers.modeling_utils")
    _prev_level = _hf_logger.level
    _hf_logger.setLevel(_logging.WARNING)
    # Monkey-patch tqdm to disable progress bars during weight loading
    try:
        import tqdm as _tqdm_mod
        _orig_tqdm = _tqdm_mod.tqdm
        _tqdm_mod.tqdm = lambda *a, **kw: (kw.update({"disable": True}), _orig_tqdm(*a, **kw))[1]
        # Also patch tqdm.auto which transformers often imports
        try:
            import tqdm.auto as _tqdm_auto
            _orig_tqdm_auto = _tqdm_auto.tqdm
            _tqdm_auto.tqdm = lambda *a, **kw: (kw.update({"disable": True}), _orig_tqdm_auto(*a, **kw))[1]
        except Exception:
            _orig_tqdm_auto = None
    except ImportError:
        _orig_tqdm = None
        _orig_tqdm_auto = None
    try:
        _vv_model = ModelClass.from_pretrained(
            model_path, **model_kwargs
        )
    finally:
        _hf_logger.setLevel(_prev_level)
        if _orig_tqdm is not None:
            import tqdm as _tqdm_mod
            _tqdm_mod.tqdm = _orig_tqdm
        if _orig_tqdm_auto is not None:
            import tqdm.auto as _tqdm_auto
            _tqdm_auto.tqdm = _orig_tqdm_auto
    _vv_model.eval()

    # Load processor — streaming uses VibeVoiceStreamingProcessor
    proc_kwargs = {
        "trust_remote_code": True,
        "cache_dir": cache_dir,
    }
    if qwen_cached:
        proc_kwargs["local_files_only"] = True

    if arch == "streaming":
        from vibevoice.processor.vibevoice_streaming_processor import VibeVoiceStreamingProcessor
        try:
            _vv_proc = VibeVoiceStreamingProcessor.from_pretrained(
                model_path, **proc_kwargs)
        except Exception:
            # Fallback: try repo ID without local_files_only (will download)
            fallback_kwargs = {k: v for k, v in proc_kwargs.items() if k != "local_files_only"}
            _vv_proc = VibeVoiceStreamingProcessor.from_pretrained(
                VIBEVOICE_MODELS.get(model_name, {}).get("repo", model_path),
                **fallback_kwargs,
            )
    else:
        from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
        try:
            _vv_proc = VibeVoiceProcessor.from_pretrained(
                model_path, **proc_kwargs)
        except Exception:
            fallback_kwargs = {k: v for k, v in proc_kwargs.items() if k != "local_files_only"}
            _vv_proc = VibeVoiceProcessor.from_pretrained(
                VIBEVOICE_MODELS.get(model_name, {}).get("repo", model_path),
                **fallback_kwargs,
            )

    _vv_name = model_name
    _vv_arch = arch
    elapsed = time.perf_counter() - t0
    log.info(f"VibeVoice loaded in {elapsed:.1f}s (arch={arch})")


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
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def unload_vibevoice():
    with _vv_lock:
        _unload_model()


# ── Inference ──────────────────────────────────────────────────────────────────

def generate_speech(text: str,
                    model_name: str = "vibevoice-1.5B",
                    voice: str = "en-Carter_man",
                    voice_ref: bytes | None = None,
                    cfg_scale: float = 1.5,
                    seed: int = 42,
                    inference_steps: int = 10) -> tuple[bytes, int]:
    """
    Generate speech for `text` using VibeVoice.

    Returns (wav_bytes, sample_rate).

    voice: name of a .pt voice file for the streaming model (e.g. "en-Carter_man").
    voice_ref: raw WAV bytes of a reference speaker audio for voice cloning
               (only meaningful on 1.5B / 7B models; ignored for 0.5B realtime).
    """
    import torch
    import numpy as np
    import copy

    with _vv_lock:
        _load_model(model_name)
        device = next(_vv_model.parameters()).device

        # Set diffusion steps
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


def _migrate_dynamic_cache(obj):
    """
    Recursively migrate old-format DynamicCache objects to transformers 5.0 format.

    Old DynamicCache (transformers <5.0) stored:
      - self.key_cache: list[torch.Tensor]  (one per layer)
      - self.value_cache: list[torch.Tensor]  (one per layer)

    New DynamicCache (transformers ≥5.0) stores:
      - self.layers: list[DynamicLayer]  (each layer has .keys and .values)

    The .pt voice files were saved with the old format, so torch.load()
    deserializes them into DynamicCache instances that have key_cache/value_cache
    attributes but are missing .layers. We convert in-place.
    """
    from transformers.cache_utils import DynamicCache

    if isinstance(obj, DynamicCache):
        # Already has layers → new format, nothing to do
        if hasattr(obj, 'layers') and obj.layers is not None and len(getattr(obj, 'layers', [])) > 0:
            return obj
        # Old format → convert
        # NOTE: Since we patch DynamicCache.key_cache as a property (see
        # _apply_transformers_patches), we must read from __dict__ directly to
        # find the old-format list attributes that torch.load() deserialized.
        # The property getter would return [] because .layers is empty/missing.
        _dict = getattr(obj, '__dict__', {})
        key_cache = _dict.get('key_cache', None) or _dict.get('_key_cache', None)
        value_cache = _dict.get('value_cache', None) or _dict.get('_value_cache', None)
        from transformers.cache_utils import DynamicLayer
        if key_cache is not None and value_cache is not None and len(key_cache) > 0:
            layers = []
            for k, v in zip(key_cache, value_cache):
                layer = DynamicLayer()
                layer.keys = k
                layer.values = v
                layer.is_initialized = True
                layers.append(layer)
            obj.layers = layers
            obj.layer_class_to_replicate = None
            obj.offloading = False
            # Clean up old instance attributes from __dict__ (the class-level
            # property means we can't use `del obj.key_cache` directly).
            for attr in ('key_cache', 'value_cache', '_key_cache', '_value_cache'):
                if attr in _dict:
                    del _dict[attr]
            log.info(f"  Migrated DynamicCache: {len(layers)} layers")
        elif not hasattr(obj, 'layers'):
            # Empty cache — just initialize with the new structure
            obj.layers = []
            obj.layer_class_to_replicate = DynamicLayer
            obj.offloading = False
        return obj

    # Recurse into dicts
    if isinstance(obj, dict):
        for k in obj:
            obj[k] = _migrate_dynamic_cache(obj[k])
        return obj

    # Recurse into lists/tuples
    if isinstance(obj, (list, tuple)):
        converted = [_migrate_dynamic_cache(item) for item in obj]
        return type(obj)(converted) if isinstance(obj, tuple) else converted

    # Recurse into dataclass-like objects (ModelOutput, etc.) that have __dict__
    if hasattr(obj, '__dict__') and not isinstance(obj, type):
        for attr_name, attr_val in list(obj.__dict__.items()):
            if attr_name.startswith('_'):
                continue
            try:
                setattr(obj, attr_name, _migrate_dynamic_cache(attr_val))
            except Exception:
                pass
        return obj

    return obj


def _generate_streaming(text: str, voice: str, cfg_scale: float, device) -> tuple[bytes, int]:
    """Generate speech using the streaming Realtime-0.5B model."""
    import torch
    import copy

    # Load cached voice prompt
    voices = _list_voices()
    if voice not in voices:
        # Default fallback
        voice = next(iter(voices)) if voices else None
        if voice is None:
            raise RuntimeError("No voice .pt files found. Install voices to voices/streaming_model/")

    voice_path = voices[voice]
    log.info(f"Using voice: {voice} from {voice_path}")
    all_prefilled_outputs = torch.load(voice_path, map_location=device, weights_only=False)

    # Migrate old-format DynamicCache objects (from transformers <5.0) to new format
    all_prefilled_outputs = _migrate_dynamic_cache(all_prefilled_outputs)

    # Prepare text — streaming processor expects plain text (one line per speaker)
    # Wrap with Speaker 0: prefix for single-speaker usage
    if not text.strip().lower().startswith("speaker"):
        script_text = f"Speaker 0: {text}"
    else:
        script_text = text

    inputs = _vv_proc.process_input_with_cached_prompt(
        text=script_text,
        cached_prompt=all_prefilled_outputs,
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )

    # Move tensors to device
    for k, v in inputs.items():
        if torch.is_tensor(v):
            inputs[k] = v.to(device)

    generation_kwargs = {
        "tokenizer":    _vv_proc.tokenizer,
        "cfg_scale":    cfg_scale,
        "generation_config": {"do_sample": False},
        "all_prefilled_outputs": copy.deepcopy(all_prefilled_outputs),
        "max_new_tokens": None,     # Let the model compute its own limit
        "verbose": True,
    }

    with torch.no_grad():
        output = _vv_model.generate(**inputs, **generation_kwargs)

    # speech_outputs is a list — one element per batch sample (batch_size=1).
    # Each element is already the full concatenated audio for that sample.
    # Reference: outputs.speech_outputs[0] (NOT torch.cat across samples)
    if hasattr(output, 'speech_outputs') and output.speech_outputs and output.speech_outputs[0] is not None:
        audio_tensor = output.speech_outputs[0]
    else:
        raise RuntimeError("VibeVoice generate returned no speech outputs")

    sample_rate = 24000
    wav_bytes = _write_wav_bytes(audio_tensor, sample_rate)
    return wav_bytes, sample_rate


def _create_synthetic_voice_sample(speaker_idx: int = 0) -> "np.ndarray":
    """Create a synthetic voice sample for when no real voice reference is provided.

    The 1.5B/7B models *require* speech_tensors — they crash on None.
    This generates a short voice-like waveform (matching TTS-Audio-Suite's
    approach) so the model has something to condition on.
    """
    import numpy as np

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


def _generate_standard(text: str, voice_ref: bytes | None, cfg_scale: float, device) -> tuple[bytes, int]:
    """Generate speech using the standard (non-streaming) 1.5B/7B model.

    Follows TTS-Audio-Suite's proven pattern:
      - Always provides a voice sample (synthetic fallback if none given)
      - Sets bos_token_id on generation_config
      - Passes do_sample=False for deterministic output
      - Validates inputs before sending to GPU
    """
    import torch
    import numpy as np

    # Ensure bos_token_id is set on generation_config (TTS-Audio-Suite pattern)
    if hasattr(_vv_model, 'generation_config'):
        if not hasattr(_vv_model.generation_config, 'bos_token_id') or _vv_model.generation_config.bos_token_id is None:
            _vv_model.generation_config.bos_token_id = 151643
    if hasattr(_vv_model, 'config'):
        if not hasattr(_vv_model.config, 'bos_token_id') or _vv_model.config.bos_token_id is None:
            _vv_model.config.bos_token_id = 151643

    # ── Prepare voice sample ──────────────────────────────────────────
    # The 1.5B/7B model REQUIRES speech_tensors (crashes on None).
    # If no voice reference bytes are provided, use a synthetic sample.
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
            # Normalize to -25 dB FS (matching TTS-Audio-Suite / official demo)
            rms = np.sqrt(np.mean(audio ** 2))
            if rms > 1e-6:
                audio = audio * (10 ** (-25 / 20) / rms)
            max_val = np.abs(audio).max()
            if max_val > 1.0:
                audio = audio / (max_val + 1e-6)
            voice_np = audio.astype(np.float32)
        except Exception as e:
            log.warning(f"Failed to process voice reference: {e}")

    # Fallback: synthetic voice sample so speech_tensors is never None
    if voice_np is None:
        voice_np = _create_synthetic_voice_sample(0)

    # ── Format text ───────────────────────────────────────────────────
    if not text.strip().lower().startswith("speaker"):
        script_text = f"Speaker 0: {text}"
    else:
        script_text = text

    # ── Run processor (always with a voice sample) ────────────────────
    inputs = _vv_proc(
        [script_text],
        voice_samples=[[voice_np]],
        return_tensors="pt",
        return_attention_mask=True,
    )

    # Validate inputs (TTS-Audio-Suite pattern)
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            if torch.any(torch.isnan(value)) or torch.any(torch.isinf(value)):
                raise ValueError(f"Invalid NaN/Inf values in input tensor: {key}")

    # Move to device
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    # ── Generate ──────────────────────────────────────────────────────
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

    # speech_outputs[0] is the full audio for batch sample 0
    if hasattr(output, 'speech_outputs') and output.speech_outputs and output.speech_outputs[0] is not None:
        audio_tensor = output.speech_outputs[0]
    else:
        raise RuntimeError("VibeVoice generate returned no speech outputs")

    sample_rate = 24000
    wav_bytes = _write_wav_bytes(audio_tensor, sample_rate)
    return wav_bytes, sample_rate


# ── WAV encoder ────────────────────────────────────────────────────────────────

def _write_wav_bytes(audio, sample_rate: int) -> bytes:
    """Encode audio tensor/array as WAV bytes using soundfile (float32).

    The reference VibeVoice demo uses ``processor.save_audio()`` which calls
    ``soundfile.write`` with float32 data.  We replicate that here so the
    audio encoding is identical to the official demo.  Falls back to manual
    16-bit PCM if soundfile is not available.

    *audio* can be a ``torch.Tensor`` or ``numpy.ndarray``.
    """
    import numpy as np
    import torch as _torch

    # Convert to float32 numpy, squeeze batch/channel dims
    if isinstance(audio, _torch.Tensor):
        audio_np = audio.float().detach().cpu().numpy()
    else:
        audio_np = np.asarray(audio, dtype=np.float32)
    audio_np = audio_np.squeeze()

    # Use soundfile for high-fidelity float32 WAV (matches reference demo)
    try:
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, audio_np, sample_rate, format="WAV", subtype="FLOAT")
        return buf.getvalue()
    except ImportError:
        pass

    # Fallback: manual 16-bit PCM WAV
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


# ── HTTP endpoints ─────────────────────────────────────────────────────────────

@routes.get("/vibevoice_tts/voices")
async def vibevoice_voices(request):
    """Return available VibeVoice models (local installs + known remote models)."""
    local = _scan_local_models()
    models_info = []
    # Include known models (mark whether local copy exists)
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
    # Also include any locally installed models not in our registry
    for lname in local:
        if lname not in seen:
            models_info.append({
                "name":        lname,
                "description": "Local VibeVoice model",
                "size":        "unknown",
                "speakers":    1,
                "local":       True,
            })
    # List available voice .pt files for the streaming model
    voices_list = sorted(_list_voices().keys())

    return web.json_response({
        "models":         models_info,
        "current_model":  _vv_name,
        "voices":         voices_list,
        "rvc_models":     _get_rvc_models(),
    })


@routes.post("/vibevoice_tts/speak")
async def vibevoice_speak(request):
    """
    Generate speech from text using VibeVoice.

    Request JSON:
      text:             string   (required)
      model:            string   (default "vibevoice-1.5B")
      cfg_scale:        float    (default 1.5)
      seed:             int      (default 42)
      inference_steps:  int      (default 10)
      rvc_model:        string   (optional — RVC post-processing)
      rvc_pitch:        int      (optional — semitone shift, default 0)

    Multipart with voice_ref audio file is also accepted for voice cloning.
    """
    import asyncio

    # Support both JSON and multipart (for voice reference upload)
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

    loop = asyncio.get_event_loop()

    def _generate():
        t0 = time.perf_counter()
        wav_bytes, sr = generate_speech(
            text,
            model_name=model_name,
            voice=voice_name,
            voice_ref=voice_ref_bytes,
            cfg_scale=cfg_scale,
            seed=seed,
            inference_steps=inference_steps,
        )
        elapsed = time.perf_counter() - t0
        print(
            f"[VibeVoice-TTS] {elapsed:.1f}s | "
            f"model={model_name} | "
            f"{len(text)} chars"
        )
        return wav_bytes

    try:
        wav_bytes = await loop.run_in_executor(None, _generate)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return web.json_response({"error": str(e)}, status=500)

    # ── Optional RVC post-processing ──────────────────────────────────────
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


@routes.post("/vibevoice_tts/unload")
async def vibevoice_unload(request):
    """Unload the VibeVoice model to free GPU memory."""
    unload_vibevoice()
    return web.json_response({"status": "unloaded"})


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_rvc_models() -> list:
    try:
        from .rvc_server import _scan_models
        return _scan_models()
    except Exception:
        return []
