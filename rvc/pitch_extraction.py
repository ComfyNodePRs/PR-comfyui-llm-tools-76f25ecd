"""
Pitch (F0) extraction methods for RVC — no fairseq dependency.
Supports: rmvpe (default), pm, harvest, dio, fcpe.

Adapted from https://github.com/diodiogod/TTS-Audio-Suite (MIT License)
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal

# NumPy 2.x compat shim (some downstream libs still use np.float etc.)
if not hasattr(np, "float"):
    np.float = float
    np.int = int
    np.bool = bool
    np.complex = complex


def _hz_to_mel(f0: np.ndarray) -> np.ndarray:
    """Convert Hz to mel scale (HTK formula, handles zeros)."""
    nonzero = f0 > 0
    result = np.zeros_like(f0)
    result[nonzero] = 1127.0 * np.log(1.0 + f0[nonzero] / 700.0)
    return result


def _pad_audio(*arrays: np.ndarray) -> np.ndarray:
    """Pad a list of 1-D arrays to the same length with zeros."""
    max_len = max(a.shape[0] for a in arrays)
    return np.stack([
        np.pad(a, (0, max_len - a.shape[0])) for a in arrays
    ])


# ── F0 index for faiss retrieval ──────────────────────────────────────────────

def _load_index(file_index):
    """Return (index, big_npy) or (None, None) from a path or pre-loaded tuple."""
    if file_index is None or file_index == "":
        return None, None
    if isinstance(file_index, tuple):
        return file_index
    try:
        import faiss
        import sys
        from io import StringIO
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        try:
            index = faiss.read_index(file_index)
        finally:
            sys.stdout = old_stdout
        big_npy = index.reconstruct_n(0, index.ntotal)
        return index, big_npy
    except Exception as e:
        print(f"[RVC] Could not load FAISS index: {e}")
        return None, None


# ── RMS-based loudness change_rms (no librosa) ────────────────────────────────

def _change_rms(data1: np.ndarray, sr1: int,
                data2: np.ndarray, sr2: int, rate: float) -> np.ndarray:
    """Mix RMS loudness between input (data1) and output (data2) by *rate*."""
    frame_len1 = (sr1 // 2) * 2
    hop1 = sr1 // 2
    frame_len2 = (sr2 // 2) * 2
    hop2 = sr2 // 2

    def rms_frames(data, frame_len, hop):
        n = 1 + max(0, (len(data) - frame_len)) // hop
        rms = np.zeros(n, dtype=np.float32)
        for i in range(n):
            start = i * hop
            end = min(start + frame_len, len(data))
            rms[i] = np.sqrt(np.mean(data[start:end] ** 2) + 1e-8)
        return rms

    rms1 = torch.from_numpy(rms_frames(data1, frame_len1, hop1))
    rms2 = torch.from_numpy(rms_frames(data2, frame_len2, hop2))
    rms1 = F.interpolate(rms1.unsqueeze(0).unsqueeze(0),
                         size=data2.shape[0], mode="linear",
                         align_corners=False).squeeze()
    rms2 = F.interpolate(rms2.unsqueeze(0).unsqueeze(0),
                         size=data2.shape[0], mode="linear",
                         align_corners=False).squeeze()
    rms2 = torch.clamp(rms2, min=1e-6)
    data2 = data2 * (
        rms1.pow(1 - rate) * rms2.pow(rate - 1)
    ).numpy()
    return data2


# ── FeatureExtractor ──────────────────────────────────────────────────────────

class FeatureExtractor:
    """
    Base class providing all F0 extraction methods used by the RVC pipeline.

    Parameters
    ----------
    tgt_sr : int     Target sample-rate of the synthesized audio.
    config  : Config  Device / is_half config object from rvc.config.
    """

    def __init__(self, tgt_sr: int, config):
        self.sr = 16000          # HuBERT input sample-rate
        self.window = 160        # hop size (10 ms at 16 kHz)
        self.f0_bins = 256
        self.is_half = config.is_half
        self.device = config.device

        x_pad = config.x_pad
        x_query = config.x_query
        x_center = config.x_center
        x_max = config.x_max

        self.t_pad = self.sr * x_pad
        self.t_pad_tgt = tgt_sr * x_pad
        self.t_pad2 = self.t_pad * 2
        self.t_query = self.sr * x_query
        self.t_center = self.sr * x_center
        self.t_max = self.sr * x_max

    def __del__(self):
        if hasattr(self, "model_rmvpe"):
            del self.model_rmvpe
            try:
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    # ── FAISS index loader ─────────────────────────────────────────────────────

    def load_index(self, file_index):
        return _load_index(file_index)

    # ── pitch methods ──────────────────────────────────────────────────────────

    def get_pm(self, x: np.ndarray, f0_min=50, f0_max=1100, **kwargs) -> np.ndarray:
        import parselmouth  # praat-parselmouth
        p_len = x.shape[0] // 160 + 1
        f0 = parselmouth.Sound(x, self.sr).to_pitch_ac(
            time_step=0.01,
            voicing_threshold=0.6,
            pitch_floor=f0_min,
            pitch_ceiling=f0_max,
        ).selected_array["frequency"]
        pad_size = (p_len - len(f0) + 1) // 2
        if pad_size > 0 or p_len - len(f0) - pad_size > 0:
            f0 = np.pad(f0, [[pad_size, p_len - len(f0) - pad_size]],
                        mode="constant")
        return f0

    def get_harvest(self, x: np.ndarray, f0_min=50, f0_max=1100,
                    hop_length=160, **kwargs) -> np.ndarray:
        import pyworld
        f0_spectral = pyworld.harvest(
            x.astype(np.double), fs=self.sr,
            f0_ceil=f0_max, f0_floor=f0_min,
            frame_period=1000 * hop_length / self.sr)
        return pyworld.stonemask(x.astype(np.double), *f0_spectral, self.sr)

    def get_dio(self, x: np.ndarray, f0_min=50, f0_max=1100,
                hop_length=160, filter_radius=3, **kwargs) -> np.ndarray:
        import pyworld
        f0_spectral = pyworld.dio(
            x.astype(np.double), fs=self.sr,
            f0_ceil=f0_max, f0_floor=f0_min,
            frame_period=1000 * hop_length / self.sr)
        f0 = pyworld.stonemask(x.astype(np.double), *f0_spectral, self.sr)
        if filter_radius > 2:
            f0 = signal.medfilt(f0, filter_radius)
        return f0

    def _rmvpe_model(self):
        """Lazy-load the RMVPE model from models/TTS/RVC/rmvpe.pt."""
        if not hasattr(self, "model_rmvpe"):
            from .lib.rmvpe import RMVPE
            rmvpe_path = self._find_rmvpe()
            self.model_rmvpe = RMVPE(rmvpe_path,
                                     is_half=self.is_half,
                                     device=self.device)
        return self.model_rmvpe

    def _find_rmvpe(self) -> str:
        """Locate rmvpe.pt in the ComfyUI models tree; auto-download if missing."""
        candidates = []
        try:
            import folder_paths
            models_dir = folder_paths.models_dir
            candidates.extend([
                os.path.join(models_dir, "TTS", "RVC", "rmvpe.pt"),
                os.path.join(models_dir, "TTS", "rmvpe.pt"),
                os.path.join(models_dir, "rmvpe.pt"),
            ])
        except ImportError:
            pass
        for p in candidates:
            if os.path.exists(p):
                return p

        # Auto-download rmvpe.pt
        if not candidates:
            raise RuntimeError("[RVC] Cannot determine models directory for rmvpe.pt")
        dest = candidates[0]
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        url = ("https://huggingface.co/lj1995/VoiceConversionWebUI/"
               "resolve/main/rmvpe.pt")
        print(f"[RVC] Downloading rmvpe.pt → {dest}")
        try:
            import requests
            r = requests.get(url, stream=True, timeout=120)
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            tmp = dest + ".download"
            downloaded = 0
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(65536):
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded * 100 // total
                        print(f"\r[RVC] rmvpe.pt: {pct}% ({downloaded}/{total})",
                              end="", flush=True)
            print()  # newline after progress
            os.rename(tmp, dest)
            print("[RVC] rmvpe.pt download complete.")
            return dest
        except Exception as e:
            # Clean up partial download
            tmp = dest + ".download"
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            raise RuntimeError(
                f"[RVC] Could not download rmvpe.pt.\n"
                f"Please manually download from:\n"
                f"  {url}\n"
                f"and place it at: {dest}"
            ) from e

    def get_rmvpe(self, x: np.ndarray, **kwargs) -> np.ndarray:
        return self._rmvpe_model().infer_from_audio(x, thred=0.03)

    def get_rmvpe_with_pitch(self, x: np.ndarray,
                              f0_min: float = 50, f0_max: float = 1100,
                              **kwargs) -> np.ndarray:
        return self._rmvpe_model().infer_from_audio_with_pitch(
            x, thred=0.03, f0_min=f0_min, f0_max=f0_max)

    def get_fcpe(self, x: np.ndarray, f0_min=80, f0_max=880, **kwargs) -> np.ndarray:
        try:
            from torchfcpe import spawn_bundled_infer_model
            if not hasattr(self, "model_fcpe"):
                self.model_fcpe = spawn_bundled_infer_model(device=self.device)
            audio = x.astype(np.float32)
            audio = audio / (np.max(np.abs(audio)) + 1e-8)
            audio_t = torch.from_numpy(audio).float().unsqueeze(0).unsqueeze(-1)
            if str(self.device) != "cpu":
                audio_t = audio_t.to(self.device)
            f0_target_length = (len(audio) // 160) + 1
            with torch.no_grad():
                f0 = self.model_fcpe.infer(
                    audio_t, sr=self.sr,
                    decoder_mode="local_argmax",
                    threshold=0.006,
                    f0_min=f0_min,
                    f0_max=f0_max,
                    interp_uv=False,
                    output_interp_target_length=f0_target_length,
                )
            if isinstance(f0, torch.Tensor):
                f0 = f0.squeeze().cpu().numpy()
            p_len = x.shape[0] // self.window + 1
            if len(f0) != p_len:
                f0 = np.interp(np.linspace(0, len(f0) - 1, p_len),
                               np.arange(len(f0)), f0)
            return f0
        except ImportError:
            print("[RVC] torchfcpe not available — falling back to rmvpe")
            return self.get_rmvpe(x, **kwargs)
        except Exception as e:
            print(f"[RVC] FCPE failed ({e}) — falling back to rmvpe")
            return self.get_rmvpe(x, **kwargs)

    # ── unified F0 computation ─────────────────────────────────────────────────

    def get_f0(self, x: np.ndarray, f0_up_key: int, f0_method: str,
               filter_radius: int = 3, crepe_hop_length: int = 160,
               f0_autotune: bool = False, inp_f0=None,
               f0_min: float = 50, f0_max: float = 1100) -> tuple:
        """
        Compute quantised (coarse) and raw (fine) F0 arrays.
        Returns (pitch_coarse, pitchf_raw) as numpy int16 and float32.
        """
        time_step = self.window / self.sr * 1000
        f0_mel_min = _hz_to_mel(np.array([f0_min]))[0]
        f0_mel_max = _hz_to_mel(np.array([f0_max]))[0]

        params = dict(x=x, f0_min=f0_min, f0_max=f0_max,
                      hop_length=crepe_hop_length, filter_radius=filter_radius)

        method_map = {
            "rmvpe":  self.get_rmvpe,
            "rmvpe+": self.get_rmvpe_with_pitch,
            "pm":     self.get_pm,
            "harvest":self.get_harvest,
            "dio":    self.get_dio,
            "fcpe":   self.get_fcpe,
        }

        if isinstance(f0_method, list):
            # Hybrid: compute multiple methods and take median
            stacks = []
            for m in f0_method:
                fn = method_map.get(m, self.get_rmvpe)
                f0_i = fn(**params)
                if m in ("harvest", "dio") and filter_radius > 2:
                    f0_i = signal.medfilt(f0_i, filter_radius)
                stacks.append(f0_i)
            stacked = _pad_audio(*stacks)
            f0 = np.median(stacked, axis=0)
        else:
            fn = method_map.get(f0_method, self.get_rmvpe)
            f0 = fn(**params)
            if f0_method in ("harvest", "dio") and filter_radius > 2:
                f0 = signal.medfilt(f0, filter_radius)

        if f0_autotune:
            f0 = self._autotune_f0(f0)

        # Apply pitch shift
        f0 *= 2 ** (f0_up_key / 12)

        # Optionally replace a segment from a user-supplied file
        if inp_f0 is not None:
            tf0 = self.sr // self.window
            delta_t = int(round(
                (inp_f0[:, 0].max() - inp_f0[:, 0].min()) * tf0 + 1))
            replace_f0 = np.interp(
                list(range(delta_t)), inp_f0[:, 0] * 100, inp_f0[:, 1])
            shape = f0[self.x_pad * tf0:self.x_pad * tf0 + len(replace_f0)].shape[0]
            f0[self.x_pad * tf0:self.x_pad * tf0 + len(replace_f0)] = replace_f0[:shape]

        # Mel-scale quantisation
        f0_mel = _hz_to_mel(f0)
        f0_mel = (f0_mel - f0_mel_min) * (self.f0_bins - 2) / (f0_mel_max - f0_mel_min) + 1
        f0_mel = np.clip(f0_mel, 1, self.f0_bins - 1)
        f0_coarse = np.rint(f0_mel).astype(np.int16)
        return f0_coarse, f0.astype(np.float32)

    # ── autotune ───────────────────────────────────────────────────────────────

    _AUTOTUNE_NOTES = np.array([
        65.41, 69.30, 73.42, 77.78, 82.41, 87.31,
        92.50, 98.00, 103.83, 110.00, 116.54, 123.47,
        130.81, 138.59, 146.83, 155.56, 164.81, 174.61,
        185.00, 196.00, 207.65, 220.00, 233.08, 246.94,
        261.63, 277.18, 293.66, 311.13, 329.63, 349.23,
        369.99, 392.00, 415.30, 440.00, 466.16, 493.88,
        523.25, 554.37, 587.33, 622.25, 659.25, 698.46,
        739.99, 783.99, 830.61, 880.00, 932.33, 987.77,
        1046.50, 1108.73, 1174.66, 1244.51, 1318.51, 1396.91,
        1479.98, 1567.98, 1661.22, 1760.00, 1864.66, 1975.53,
        2093.00,
    ])

    def _autotune_f0(self, f0: np.ndarray) -> np.ndarray:
        voiced = f0 > 0
        if not voiced.any():
            return f0
        result = f0.copy()
        # Snap each voiced frame to nearest chromatic note
        diffs = np.abs(f0[voiced, None] - self._AUTOTUNE_NOTES[None, :])
        result[voiced] = self._AUTOTUNE_NOTES[np.argmin(diffs, axis=1)]
        return result
