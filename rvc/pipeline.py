"""
RVC voice-conversion pipeline — no fairseq dependency.

Public API:
    get_vc(model_path, index_path, config, device) -> dict
    vc_single(*, wav_bytes, model_stem, f0_up_key, ...) -> bytes  (WAV)
    convert_wav(wav_bytes, model_stem, f0_up_key, ...) -> bytes   (WAV, convenience)

Adapted from https://github.com/diodiogod/TTS-Audio-Suite (MIT License)
"""

from __future__ import annotations

import gc
import io
import os
import struct
import sys
import threading
import time
from typing import Optional

import numpy as np
import scipy.signal as signal
import torch
import torch.nn.functional as F

from .config import Config
from .pitch_extraction import FeatureExtractor, _change_rms, _load_index

# ── audio resampling (no librosa / no numba) ──────────────────────────────────

def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample using scipy.signal.resample_poly (no numba dependency)."""
    if orig_sr == target_sr:
        return audio
    from math import gcd
    g = gcd(orig_sr, target_sr)
    return signal.resample_poly(audio, target_sr // g, orig_sr // g)


# ── butter high-pass (removes DC / very low rumble) ───────────────────────────
_BH, _AH = signal.butter(N=5, Wn=48, btype="high", fs=16000)

MAX_INT16 = 32768


# ── HuBERT / content-vec loader ───────────────────────────────────────────────

_hubert_cache: dict = {}
_hubert_lock = threading.Lock()


def _load_hubert(model_path: str, config: Config):
    """Load content-vec / HuBERT checkpoint — cached by path."""
    with _hubert_lock:
        if model_path in _hubert_cache:
            return _hubert_cache[model_path]

    print(f"[RVC] Loading HuBERT: {os.path.basename(model_path)}")

    if model_path.endswith(".safetensors"):
        from .infer_pack.loaders import HubertModelWithFinalProj
        model = HubertModelWithFinalProj.from_safetensors(model_path, device=config.device)
    else:
        # .pt checkpoint — try direct load, else convert
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        if hasattr(ckpt, "eval"):
            model = ckpt.to(config.device)
        elif isinstance(ckpt, dict):
            from .infer_pack.loaders import HubertModelWithFinalProj
            from transformers import HubertConfig
            # Attempt to reconstruct from state-dict
            # First try to find a companion config.json
            cfg_path = os.path.join(os.path.dirname(model_path), "config.json")
            if os.path.exists(cfg_path):
                cfg = HubertConfig.from_pretrained(cfg_path)
            else:
                cfg = HubertConfig()          # Default 768-dim base config
            model = HubertModelWithFinalProj(cfg)
            model.load_state_dict(ckpt, strict=False)
            model.eval()
            model = model.to(config.device)
        else:
            raise ValueError(f"Unrecognised HuBERT checkpoint format: {model_path}")

    model.eval()
    with _hubert_lock:
        _hubert_cache[model_path] = model
    return model


def _find_hubert(models_dir: str) -> str:
    """
    Find the best available HuBERT / content-vec model.
    Preference: content-vec-best.safetensors > any .safetensors/.pt in TTS/RVC.
    Downloads content-vec-best on first use if nothing is found.
    """
    preferred = [
        os.path.join(models_dir, "TTS", "RVC", "content-vec-best.safetensors"),
        os.path.join(models_dir, "TTS", "hubert", "content-vec-best.safetensors"),
        os.path.join(models_dir, "TTS", "content-vec-best.safetensors"),
        os.path.join(models_dir, "content-vec-best.safetensors"),
    ]
    for p in preferred:
        if os.path.exists(p):
            return p

    # Walk models/TTS/RVC for any .safetensors or .pt that looks like HuBERT
    rvc_dir = os.path.join(models_dir, "TTS", "RVC")
    if os.path.exists(rvc_dir):
        for f in os.listdir(rvc_dir):
            if f.endswith((".safetensors", ".pt")) and "rvc" not in f.lower():
                return os.path.join(rvc_dir, f)

    # Auto-download content-vec-best.safetensors
    dest = preferred[0]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = ("https://huggingface.co/SayanoAI/RVC-models/resolve/main/"
           "content-vec-best.safetensors")
    print(f"[RVC] Downloading content-vec-best.safetensors → {dest}")
    try:
        import requests
        r = requests.get(url, stream=True, timeout=60)
        r.raise_for_status()
        tmp = dest + ".download"
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(65536):
                fh.write(chunk)
        os.rename(tmp, dest)
        print("[RVC] Download complete.")
        return dest
    except Exception as e:
        raise RuntimeError(
            f"[RVC] Could not find or download HuBERT model.\n"
            f"Please place content-vec-best.safetensors in {rvc_dir}"
        ) from e


# ── Synthesiser loader ─────────────────────────────────────────────────────────

def _build_net_g(cpt: dict, config: Config, device):
    """Instantiate the VITS synthesiser matching the checkpoint."""
    if_f0 = cpt.get("f0", 1)
    version = cpt.get("version", "v1")

    if version == "v1":
        if if_f0:
            from .infer_pack.models import SynthesizerTrnMs256NSFsid as Synth
        else:
            from .infer_pack.models import SynthesizerTrnMs256NSFsid_nono as Synth
    elif version == "v2":
        if if_f0:
            from .infer_pack.models import SynthesizerTrnMs768NSFsid as Synth
        else:
            from .infer_pack.models import SynthesizerTrnMs768NSFsid_nono as Synth
    else:
        raise ValueError(f"Unknown RVC version in checkpoint: {version!r}")

    cfg = list(cpt["config"])
    cfg[-3] = cpt["weight"]["emb_g.weight"].shape[0]   # n_spk

    if if_f0:
        net_g = Synth(*cfg, is_half=config.is_half)
    else:
        net_g = Synth(*cfg)

    del net_g.enc_q
    result = net_g.load_state_dict(cpt["weight"], strict=False)
    if result.unexpected_keys:
        print(f"[RVC] Unexpected keys (ignored): {result.unexpected_keys[:5]}")
    size_mismatches = [k for k in result.missing_keys
                       if "enc_q" not in k]  # enc_q deleted intentionally
    # Also check for weights that loaded but with wrong shape — these show up as
    # unexpected (already-filtered) or we can cross-check directly.
    # Re-examine: load_state_dict strict=False skips shape mismatches silently.
    # We detect them by comparing loaded weight shapes against checkpoint shapes.
    bad = []
    model_sd = net_g.state_dict()
    for k, v in cpt["weight"].items():
        if k in model_sd and model_sd[k].shape != v.shape:
            bad.append(f"  {k}: ckpt={list(v.shape)} model={list(model_sd[k].shape)}")
    if bad:
        raise RuntimeError(
            f"[RVC] Architecture mismatch loading {os.path.basename(str(cpt.get('info','model')))}.\n"
            + "\n".join(bad[:6])
            + ("\n  ... and more" if len(bad) > 6 else "")
            + "\nThis usually means window_size or n_layers is wrong in the model definition."
        )
    net_g.eval().to(device)
    if config.is_half:
        net_g = net_g.half()
    else:
        net_g = net_g.float()
    return net_g


# ── VC class ──────────────────────────────────────────────────────────────────

class VC(FeatureExtractor):
    """Extends FeatureExtractor with the actual HuBERT + VITS conversion step."""

    def _vc_segment(self, hubert_model, net_g, sid, audio0,
                    pitch, pitchf, index, big_npy, index_rate,
                    version, protect):
        """Convert one padded audio segment through HuBERT → VITS."""
        feats = torch.from_numpy(audio0)
        if self.is_half:
            feats = feats.half()
        else:
            feats = feats.float()
        if feats.dim() == 2:
            feats = feats.mean(-1)
        assert feats.dim() == 1
        feats = feats.view(1, -1)
        padding_mask = torch.zeros(feats.shape, dtype=torch.bool, device=self.device)

        feats = hubert_model.extract_features(
            source=feats.to(self.device),
            padding_mask=padding_mask,
            output_layer=9 if version == "v1" else 12,
            version=version,
        )

        feats0 = None
        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = feats.clone()

        # FAISS retrieval
        if index is not None and big_npy is not None and index_rate > 0:
            npy = feats[0].cpu().numpy()
            if self.is_half:
                npy = npy.astype("float32")
            try:
                score, ix = index.search(npy, k=8)
                weight = np.square(1 / score)
                weight /= weight.sum(axis=1, keepdims=True)
                npy = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
                if self.is_half:
                    npy = npy.astype("float16")
                feats = (
                    torch.from_numpy(npy).unsqueeze(0).to(self.device) * index_rate
                    + (1 - index_rate) * feats
                )
            except Exception as e:
                print(f"[RVC] FAISS retrieval failed: {e}")

        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)

        if feats0 is not None:
            feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)

        p_len = min(audio0.shape[0] // self.window, feats.shape[1])

        if pitch is not None and pitchf is not None:
            pitch = pitch[:, :p_len]
            pitchf = pitchf[:, :p_len]
            if feats0 is not None:
                pitchff = pitchf.clone()
                pitchff[pitchf > 0] = 1
                pitchff[pitchf < 1] = protect
                pitchff = pitchff.unsqueeze(-1)
                feats = feats * pitchff + feats0 * (1 - pitchff)
                feats = feats.to(feats0.dtype)

        p_len_t = torch.tensor([p_len], device=self.device).long()
        # Cast all float inputs to match model dtype (half or float)
        target_dtype = torch.float16 if self.is_half else torch.float32
        feats = feats.to(target_dtype)
        if pitch is not None:
            pitchf = pitchf.to(target_dtype)
        with torch.no_grad():
            if pitch is not None and pitchf is not None:
                audio1 = (
                    net_g.infer(feats, p_len_t, pitch, pitchf, sid)[0][0, 0]
                ).data.cpu().float().numpy()
                del pitch, pitchf
            else:
                audio1 = (
                    net_g.infer(feats, p_len_t, sid)[0][0, 0]
                ).data.cpu().float().numpy()

        del feats, p_len_t, padding_mask
        gc.collect()
        return audio1

    def pipeline(self, hubert_model, net_g, sid, audio, f0_up_key,
                 f0_method, file_index, index_rate, if_f0,
                 filter_radius, tgt_sr, resample_sr, rms_mix_rate,
                 version, protect, crepe_hop_length=160,
                 f0_autotune=False, f0_min=50, f0_max=1100):
        """Full pipeline: audio → F0 → HuBERT features → VITS → audio."""
        index, big_npy = _load_index(file_index)

        audio = signal.filtfilt(_BH, _AH, audio)
        audio_pad = np.pad(audio, (self.window // 2, self.window // 2), mode="reflect")

        # Segment boundaries (minimise at silent spots)
        opt_ts = []
        if audio_pad.shape[0] > self.t_max:
            audio_sum = np.zeros_like(audio)
            for i in range(self.window):
                audio_sum += audio_pad[i:i - self.window]
            for t in range(self.t_center, audio.shape[0], self.t_center):
                chunk = np.abs(audio_sum[t - self.t_query:t + self.t_query])
                opt_ts.append(t - self.t_query + np.argmin(chunk))

        audio_pad = np.pad(audio, (self.t_pad, self.t_pad), mode="reflect")

        sid_t = torch.tensor(sid, device=self.device).unsqueeze(0).long()
        pitch_t = pitchf_t = None

        if if_f0:
            f0_coarse, f0_raw = self.get_f0(
                audio_pad, f0_up_key, f0_method,
                filter_radius=filter_radius,
                crepe_hop_length=crepe_hop_length,
                f0_autotune=f0_autotune,
                f0_min=f0_min, f0_max=f0_max,
            )
            p_len = min(f0_coarse.shape[0], f0_raw.shape[0])
            f0_coarse = f0_coarse[:p_len]
            f0_raw = f0_raw[:p_len]
            if self.device == "mps":
                f0_coarse = f0_coarse.astype(np.float32)
            else:
                f0_coarse = f0_coarse.astype(np.int64)
            pitch_t  = torch.from_numpy(f0_coarse).to(self.device).unsqueeze(0)
            pitchf_t = torch.from_numpy(f0_raw).to(self.device).unsqueeze(0)

        audio_opt = []
        s = 0
        t = None
        for t in opt_ts:
            t = t // self.window * self.window
            end = t + self.t_pad2 + self.window
            seg = audio_pad[s:end]
            p_slice = pitch_t[:, s // self.window:end // self.window]  if if_f0 else None
            pf_slice = pitchf_t[:, s // self.window:end // self.window] if if_f0 else None
            out = self._vc_segment(hubert_model, net_g, sid_t,
                                   seg, p_slice, pf_slice,
                                   index, big_npy, index_rate,
                                   version, protect)
            audio_opt.append(out[self.t_pad_tgt:-self.t_pad_tgt])
            s = t

        # Last segment
        seg = audio_pad[t:] if t is not None else audio_pad
        p_slice  = pitch_t[:, t // self.window:]  if if_f0 and t is not None else pitch_t
        pf_slice = pitchf_t[:, t // self.window:] if if_f0 and t is not None else pitchf_t
        out = self._vc_segment(hubert_model, net_g, sid_t,
                               seg, p_slice, pf_slice,
                               index, big_npy, index_rate,
                               version, protect)
        audio_opt.append(out[self.t_pad_tgt:-self.t_pad_tgt])

        audio_out = np.concatenate(audio_opt)

        # RMS mix
        if rms_mix_rate < 1.0:
            audio_out = _change_rms(audio, 16000, audio_out, tgt_sr, rms_mix_rate)

        # Optional resample
        if resample_sr >= 16000 and tgt_sr != resample_sr:
            audio_out = _resample(audio_out, tgt_sr, resample_sr)

        audio_max = np.abs(audio_out).max() / 0.99
        audio_out = (audio_out * MAX_INT16 / audio_max).astype(np.int16)

        gc.collect()
        return audio_out


# ── Model cache ───────────────────────────────────────────────────────────────

_vc_cache: dict = {}
_vc_lock = threading.Lock()


def clear_cache():
    """Evict all cached RVC models (call after code changes or on reload)."""
    with _vc_lock:
        _vc_cache.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_vc(model_path: str,
           index_path: Optional[str] = None,
           config: Optional[Config] = None,
           device: Optional[str] = None) -> dict:
    """
    Load (and cache) an RVC model.

    Returns a dict with keys: vc, cpt, net_g, model_name, file_index, sr.
    """
    from .config import config as _global_config
    if config is None:
        config = _global_config
    if device is None:
        device = config.device

    cache_key = f"{model_path}|{index_path or ''}"
    with _vc_lock:
        if cache_key in _vc_cache:
            return _vc_cache[cache_key]

    print(f"[RVC] Loading model: {os.path.basename(model_path)}")
    cpt = torch.load(model_path, map_location="cpu", weights_only=False)
    tgt_sr = cpt["config"][-1]

    net_g = _build_net_g(cpt, config, device)
    vc = VC(tgt_sr, config)

    # Pre-load FAISS index
    file_index_data: str | tuple = ""
    if index_path and os.path.exists(index_path):
        try:
            import faiss
            import sys
            from io import StringIO
            old_stdout = sys.stdout
            sys.stdout = StringIO()
            try:
                idx = faiss.read_index(index_path)
            finally:
                sys.stdout = old_stdout
            big_npy = idx.reconstruct_n(0, idx.ntotal)
            file_index_data = (idx, big_npy)
            print(f"[RVC] Loaded FAISS index ({idx.ntotal} vectors)")
        except Exception as e:
            print(f"[RVC] Could not load FAISS index: {e}")

    result = {
        "vc": vc,
        "cpt": cpt,
        "net_g": net_g,
        "model_name": os.path.splitext(os.path.basename(model_path))[0],
        "file_index": file_index_data,
        "sr": tgt_sr,
    }
    with _vc_lock:
        _vc_cache[cache_key] = result
    return result


# ── WAV helpers ───────────────────────────────────────────────────────────────

def _wav_bytes_to_numpy(wav_bytes: bytes):
    """Parse a 16-bit mono PCM WAV blob → (float32 array, sample_rate)."""
    try:
        import soundfile as sf
        buf = io.BytesIO(wav_bytes)
        audio, sr = sf.read(buf, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio, sr
    except ImportError:
        pass
    # Fallback: manual WAV parsing (handles variable-length headers)
    buf = io.BytesIO(wav_bytes)
    riff = buf.read(4)
    if riff != b"RIFF":
        raise ValueError("Not a WAV file")
    buf.read(4)  # file size
    wave = buf.read(4)
    if wave != b"WAVE":
        raise ValueError("Not a WAV file")
    sample_rate = 0
    pcm_data = b""
    while True:
        chunk_hdr = buf.read(8)
        if len(chunk_hdr) < 8:
            break
        chunk_id = chunk_hdr[:4]
        chunk_size = struct.unpack("<I", chunk_hdr[4:8])[0]
        if chunk_id == b"fmt ":
            fmt_data = buf.read(chunk_size)
            sample_rate = struct.unpack("<I", fmt_data[4:8])[0]
        elif chunk_id == b"data":
            pcm_data = buf.read(chunk_size)
            break
        else:
            buf.read(chunk_size)
    pcm = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, sample_rate


def _numpy_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Write a float32 numpy array as a 16-bit mono PCM WAV blob."""
    if audio.dtype != np.int16:
        audio_i16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    else:
        audio_i16 = audio
    data = audio_i16.tobytes()
    n = len(data)
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + n))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH",
                          16,           # subchunk1 size
                          1,            # PCM
                          1,            # mono
                          sample_rate,
                          sample_rate * 2,  # byte rate
                          2,            # block align
                          16))          # bits per sample
    buf.write(b"data")
    buf.write(struct.pack("<I", n))
    buf.write(data)
    return buf.getvalue()


# ── Public convert_wav convenience function ───────────────────────────────────

def convert_wav(wav_bytes: bytes,
                model_path: str,
                index_path: Optional[str] = None,
                f0_up_key: int = 0,
                f0_method: str = "rmvpe",
                index_rate: float = 0.75,
                filter_radius: int = 3,
                resample_sr: int = 0,
                rms_mix_rate: float = 0.25,
                protect: float = 0.33,
                config: Optional[Config] = None) -> bytes:
    """
    One-shot WAV-in → WAV-out voice conversion.

    Parameters
    ----------
    wav_bytes   : Raw PCM WAV bytes (16-bit mono, any sample-rate).
    model_path  : Absolute path to .pth RVC checkpoint.
    index_path  : Optional .index FAISS file for retrieval improvement.
    f0_up_key   : Pitch shift in semitones (int).
    f0_method   : One of "rmvpe", "pm", "harvest", "dio", "fcpe".
    index_rate  : FAISS retrieval blend 0–1.
    filter_radius: Median-filter radius for harvest/dio.
    resample_sr : Optional output sample-rate (0 = keep tgt_sr).
    rms_mix_rate: Loudness blend between input and output (0–1).
    protect     : Voiceless-consonant protection (0–0.5).
    config      : Config object; if None, uses the global singleton.
    """
    from .config import config as _global_config
    if config is None:
        config = _global_config

    # Load models
    vc_data = get_vc(model_path, index_path, config)
    vc_obj: VC = vc_data["vc"]
    net_g = vc_data["net_g"]
    cpt = vc_data["cpt"]
    file_index = vc_data["file_index"]
    tgt_sr: int = vc_data["sr"]
    if_f0: int = cpt.get("f0", 1)
    version: str = cpt.get("version", "v1")

    # Load HuBERT
    try:
        import folder_paths
        models_dir = folder_paths.models_dir
    except ImportError:
        models_dir = os.path.join(os.getcwd(), "models")

    hubert_path = _find_hubert(models_dir)
    hubert_model = _load_hubert(hubert_path, config)

    # Decode input WAV
    audio, input_sr = _wav_bytes_to_numpy(wav_bytes)
    if input_sr != 16000:
        audio = _resample(audio, input_sr, 16000)

    t0 = time.perf_counter()
    audio_out = vc_obj.pipeline(
        hubert_model, net_g,
        sid=0,
        audio=audio,
        f0_up_key=f0_up_key,
        f0_method=f0_method,
        file_index=file_index,
        index_rate=index_rate,
        if_f0=if_f0,
        filter_radius=filter_radius,
        tgt_sr=tgt_sr,
        resample_sr=resample_sr,
        rms_mix_rate=rms_mix_rate,
        version=version,
        protect=protect,
    )
    elapsed = time.perf_counter() - t0
    out_sr = resample_sr if (resample_sr >= 16000 and tgt_sr != resample_sr) else tgt_sr
    print(f"[RVC] {vc_data['model_name']}: {elapsed:.2f}s  out_sr={out_sr}")

    return _numpy_to_wav_bytes(audio_out, out_sr)
