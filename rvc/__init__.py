# RVC inference subpackage — no fairseq dependency.
# HuBERT content encoder runs via transformers.HubertModel.
# Adapted from https://github.com/diodiogod/TTS-Audio-Suite (MIT License)

# ── Numba JIT workaround for Python 3.13 + librosa ────────────────────────────
# numba's np.empty(dtype=bool) JIT compilation is broken on 3.13.
# Must be set before numba/librosa are first imported anywhere.
import os, sys
if sys.version_info >= (3, 13):
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
