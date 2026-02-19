"""
Kokoro TTS node – text-to-speech using Kokoro-82M via ONNX Runtime.

Models are auto-downloaded on first use:
  - kokoro-v1.0.onnx  (~310 MB)
  - voices-v1.0.bin   (~voice embeddings)

Output is ComfyUI AUDIO format: {"waveform": tensor, "sample_rate": int}
"""

import os
import io
import gc

import numpy as np
import torch
import folder_paths

# ── Model / voice download URLs ──────────────────────────────────────────────

MODEL_URL = "https://github.com/taylorchu/kokoro-onnx/releases/download/v0.4.3/kokoro-v1.0.onnx"
MODEL_FILENAME = "kokoro-v1.0.onnx"
VOICES_FILENAME = "voices-v1.0.bin"

# Register a TTS folder under models/
TTS_DIR = os.path.join(folder_paths.models_dir, "TTS")
os.makedirs(TTS_DIR, exist_ok=True)

# ── Voice and language definitions ────────────────────────────────────────────

VOICES = [
    # American English Female
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica",
    "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    # American English Male
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
    "am_michael", "am_onyx", "am_puck", "am_santa",
    # British English Female
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    # British English Male
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
    # Japanese Female/Male
    "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo",
    # Chinese Female/Male
    "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi",
    "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang",
    # Spanish
    "ef_dora", "em_alex", "em_santa",
    # French
    "ff_siwis",
    # Hindi
    "hf_alpha", "hf_beta", "hm_omega", "hm_psi",
    # Italian
    "if_sara", "im_nicola",
    # Portuguese
    "pf_dora", "pm_alex", "pm_santa",
]

LANGUAGES = {
    "English (American)": "en-us",
    "English (British)": "en-gb",
    "French": "fr-fr",
    "Japanese": "ja",
    "Hindi": "hi",
    "Mandarin Chinese": "cmn",
    "Spanish": "es",
    "Brazilian Portuguese": "pt-br",
    "Italian": "it",
}

LANGUAGE_NAMES = list(LANGUAGES.keys())

# ── Download helpers ──────────────────────────────────────────────────────────


def _download_file(url, filename, dest_dir):
    """Download a file with progress bar."""
    import requests
    from tqdm import tqdm

    filepath = os.path.join(dest_dir, filename)
    if os.path.exists(filepath):
        return filepath

    print(f"[Kokoro-TTS] Downloading {filename}...")
    os.makedirs(dest_dir, exist_ok=True)

    with requests.get(url, stream=True, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with tqdm(total=total, unit="B", unit_scale=True, desc=filename) as pbar:
            with open(filepath, "wb") as f:
                for chunk in r.iter_content(4096):
                    f.write(chunk)
                    pbar.update(len(chunk))

    print(f"[Kokoro-TTS] Saved {filename} ({os.path.getsize(filepath) / 1e6:.1f} MB)")
    return filepath


def _download_voices(dest_dir):
    """Download individual voice .pt files from HuggingFace and bundle into .bin."""
    import requests

    filepath = os.path.join(dest_dir, VOICES_FILENAME)
    if os.path.exists(filepath):
        return filepath

    print(f"[Kokoro-TTS] Downloading {len(VOICES)} voice embeddings...")
    pattern = "https://huggingface.co/hexgrad/Kokoro-82M/resolve/main/voices/{name}.pt"
    voices = {}
    for name in VOICES:
        url = pattern.format(name=name)
        try:
            r = requests.get(url)
            r.raise_for_status()
            data = torch.load(io.BytesIO(r.content), weights_only=True).numpy()
            voices[name] = data
            print(f"  {name}")
        except Exception as e:
            print(f"  {name} - FAILED: {e}")

    with open(filepath, "wb") as f:
        np.savez(f, **voices)

    print(f"[Kokoro-TTS] Saved {VOICES_FILENAME} with {len(voices)} voices")
    return filepath


def _ensure_model_files():
    """Make sure model and voice files exist. Download if needed."""
    model_path = _download_file(MODEL_URL, MODEL_FILENAME, TTS_DIR)
    voices_path = _download_voices(TTS_DIR)
    return model_path, voices_path


# ── Cached Kokoro instance ────────────────────────────────────────────────────

_kokoro_instance = None


def get_kokoro():
    """Get or create the cached Kokoro ONNX instance."""
    global _kokoro_instance
    if _kokoro_instance is not None:
        return _kokoro_instance

    from kokoro_onnx import Kokoro

    model_path, voices_path = _ensure_model_files()
    print(f"[Kokoro-TTS] Loading model...")
    _kokoro_instance = Kokoro(model_path, voices_path)
    print(f"[Kokoro-TTS] Model loaded. Available voices: {len(_kokoro_instance.get_voices())}")
    return _kokoro_instance


def unload_kokoro():
    """Release the Kokoro instance."""
    global _kokoro_instance
    if _kokoro_instance is not None:
        del _kokoro_instance
        _kokoro_instance = None
        gc.collect()
        gc.collect()
        print("[Kokoro-TTS] Model unloaded")


# ── ComfyUI Nodes ────────────────────────────────────────────────────────────


class KokoroTTSNode:
    """Generate speech audio from text using Kokoro TTS."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {
                    "multiline": True,
                    "default": "Hello, I am a text to speech model.",
                    "tooltip": "Text to convert to speech",
                }),
                "voice": (VOICES, {
                    "default": "af_heart",
                    "tooltip": "Voice to use (af=American Female, am=American Male, bf=British Female, etc.)",
                }),
                "language": (LANGUAGE_NAMES, {
                    "default": "English (American)",
                    "tooltip": "Language for text processing",
                }),
                "speed": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.25,
                    "max": 4.0,
                    "step": 0.05,
                    "tooltip": "Speech speed multiplier",
                }),
                "keep_model_loaded": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep Kokoro model in memory between runs",
                }),
            },
            "optional": {
                "text_input": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Optional text input from another node (overrides text field)",
                }),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "LLM"

    def generate(self, text, voice, language, speed, keep_model_loaded, text_input=None):
        # Use connected text input if provided
        actual_text = text_input if text_input else text
        if not actual_text.strip():
            raise ValueError("No text provided for TTS generation")

        kokoro = get_kokoro()
        lang_code = LANGUAGES[language]

        print(f"[Kokoro-TTS] Generating: voice={voice}, lang={lang_code}, speed={speed}, len={len(actual_text)}")

        import time
        start = time.perf_counter()
        audio, sample_rate = kokoro.create(
            actual_text,
            voice=voice,
            speed=speed,
            lang=lang_code,
        )
        elapsed = time.perf_counter() - start

        print(f"[Kokoro-TTS] Generated {len(audio)/sample_rate:.1f}s audio in {elapsed:.1f}s")

        # Convert to ComfyUI AUDIO format: {waveform: [batch, channels, samples], sample_rate: int}
        audio_tensor = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0).float()

        if not keep_model_loaded:
            unload_kokoro()

        return ({"waveform": audio_tensor, "sample_rate": sample_rate},)


# ── Node registration ────────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "KokoroTTSNode": KokoroTTSNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KokoroTTSNode": "Kokoro TTS",
}
