# AI Development Notes

This document is written for AI assistants (Claude, GPT, etc.) working on this codebase.
It captures hard-won knowledge from debugging sessions to prevent repeating mistakes.

---

## Project Overview

**comfyui-llm-tools** is a ComfyUI custom node pack that combines:
1. **Local LLM inference** via llama-cpp-python (GGUF models)
2. **Kokoro TTS** via kokoro-onnx (ONNX Runtime)
3. **RVC voice conversion** via a vendored `rvc/` subpackage (no fairseq, no librosa)

The interactive chat widget (`web/js/llm_chat_widget.js`) ties it all together with SSE
streaming, sentence-by-sentence TTS playback, and RVC voice selection.

---

## Critical: The Vendored `rvc/` Package

The `rvc/` directory is a **self-contained, fairseq-free, librosa-free** RVC inference
package. It was built from scratch referencing the official
[RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
and [TTS-Audio-Suite](https://github.com/diodiogod/TTS-Audio-Suite) (MIT).

### Why vendored?
The standard `rvc-python` pip package depends on `fairseq==0.12.2` which:
- Requires `numpy<=1.23.5` (incompatible with Python 3.13)
- Depends on `omegaconf` with broken Cython builds
- Pulls in 500MB+ of training dependencies not needed for inference

### Why no librosa?
Librosa depends on `numba` for JIT-compiled resampling. On Python 3.13, numba's JIT
crashes with `np.empty(dtype=bool)` errors and `'function' object has no attribute
'get_call_template'`. Setting `NUMBA_DISABLE_JIT=1` doesn't work because other ComfyUI
components may import numba before our code runs.

**Solution:** All librosa usage was replaced:
- `librosa.resample()` -> `scipy.signal.resample_poly()`
- `librosa.filters.mel()` -> Pure numpy mel filterbank in `rvc/lib/rmvpe.py`
- `librosa.util.pad_center()` -> Pure numpy implementation
- `librosa.util.normalize()` -> Pure numpy implementation

---

## RVC Architecture Reference

### Model Variants
RVC checkpoints come in 4 variants determined by `cpt["version"]` and `cpt["f0"]`:

| Version | F0 | Class | HuBERT dim | Description |
|---------|-----|-------|-----------|-------------|
| v1 | 1 | `SynthesizerTrnMs256NSFsid` | 256 | v1 with pitch (NSF) |
| v1 | 0 | `SynthesizerTrnMs256NSFsid_nono` | 256 | v1 without pitch |
| v2 | 1 | `SynthesizerTrnMs768NSFsid` | 768 | v2 with pitch (NSF) |
| v2 | 0 | `SynthesizerTrnMs768NSFsid_nono` | 768 | v2 without pitch |

Most modern models are **v2 with f0=1** (768-dim HuBERT + NSF vocoder).

### Checkpoint Format
RVC `.pth` files contain:
```python
cpt = torch.load("model.pth")
cpt["config"]   # 18-element list (constructor args)
cpt["weight"]   # state_dict
cpt["f0"]       # 1 = pitch model, 0 = no pitch
cpt["version"]  # "v1" or "v2"
cpt["info"]     # training info string
cpt["sr"]       # sample rate string like "48k"
```

The `config` list maps positionally to constructor parameters:
```
[spec_channels, segment_size, inter_channels, hidden_channels,
 filter_channels, n_heads, n_layers, kernel_size, p_dropout,
 resblock, resblock_kernel_sizes, resblock_dilation_sizes,
 upsample_rates, upsample_initial_channel, upsample_kernel_sizes,
 spk_embed_dim, gin_channels, sr]
```

Typical v2 values:
```
[1025, 32, 192, 192, 768, 2, 6, 3, 0, '1',
 [3,7,11], [[1,3,5],[1,3,5],[1,3,5]],
 [12,10,2,2], 512, [24,20,4,4], 109, 256, 48000]
```

### Inference Pipeline Flow
```
Input WAV (any SR)
  -> resample to 16kHz (scipy.signal.resample_poly)
  -> high-pass filter (butter, 48Hz cutoff)
  -> pad + segment (if long audio)
  -> HuBERT content-vec feature extraction (layer 9 for v1, layer 12 for v2)
  -> FAISS retrieval (k=8 nearest neighbors, inverse-distance weighted)
  -> F.interpolate features (2x upsample)
  -> RMVPE pitch extraction -> mel-scale quantisation
  -> VITS synthesizer inference:
       TextEncoder (phone + pitch embeddings, sqrt scaling, relative-position attention)
       -> Normalizing Flow (ResidualCouplingBlock, reverse)
       -> GeneratorNSF (SineGen + HiFi-GAN decoder)
  -> RMS loudness matching
  -> output WAV at target sample rate
```

### Auto-Downloaded Models
Two models auto-download on first RVC use:
1. **content-vec-best.safetensors** (~400MB) — HuBERT encoder
   - From: `https://huggingface.co/SayanoAI/RVC-models/resolve/main/content-vec-best.safetensors`
   - Location: `ComfyUI/models/TTS/RVC/`
2. **rmvpe.pt** (~180MB) — RMVPE pitch model
   - From: `https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt`
   - Location: `ComfyUI/models/TTS/RVC/`

---

## Bugs That Were Fixed (Don't Re-Introduce These)

### 1. SineGen Phase Algorithm
**Wrong:** Naive `torch.cumsum(f0 / sr)` causes phase drift and clicking artifacts.
**Right:** Official RVC uses `torch.fmod`-based phase accumulation with `rad_acc`:
```python
rad2 = torch.fmod(rad[:, :-1, -1:].float() + 0.5, 1.0) - 0.5
rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
rad += F.pad(rad_acc, (0, 0, 1, 0), mode="constant")
```

### 2. SineGen Axis Convention
**Wrong:** `f0[:, None]` then treating as `(B, 1, T)` channels-first.
**Right:** `f0.unsqueeze(-1)` to get `(B, T, 1)` then `_f02sine` produces `(B, T*upp, dim)`.
The output flows through `SourceModuleHnNSF.l_linear` which expects features in the last dim.

### 3. TextEncoder Embedding Scaling
**Wrong:** Missing `x = x * math.sqrt(self.hidden_channels)` after embedding lookup.
**Right:** Standard transformer scaling. Without it, attention scores are ~13.8x too small
(sqrt(192) for typical RVC), completely distorting the model output.

### 4. WaveNet Gating Function
**Wrong:** `x[:, :H, :] * sigmoid(x[:, H:, :])` — missing tanh, activations unbounded.
**Right:** `tanh(x[:, :H, :]) * sigmoid(x[:, H:, :])` — standard LSTM-style gating.

### 5. Relative Position Embeddings in Attention
**Wrong:** `emb_rel_k` and `emb_rel_v` parameters loaded from checkpoint but never used.
**Right:** Must augment attention scores with relative position logits and add relative
position values to the output. See `_MultiHeadAttention._attention()` for the full
implementation including helper methods: `_get_relative_embeddings`,
`_relative_position_to_absolute_position`, `_absolute_position_to_relative_position`.

### 6. ResidualCouplingBlock Reverse Path
**Wrong (original port):** `flow(x, ...)[0]` — indexes into tensor batch dim, corrupting output.
**Right:** `ret = flow(x, ...); x = ret[0] if isinstance(ret, tuple) else ret`.
In the official code, all flow layers always return tuples even in reverse mode, so
`x, _ = flow(...)` works. Our implementation handles both cases defensively.

### 7. ResidualCouplingBlock n_layers
**Wrong:** `n_layers=4` in ResidualCouplingBlock WN.
**Right:** `n_layers=3`. Determined by inspecting checkpoint: `res_skip_layers.2` exists
but `res_skip_layers.3` doesn't. Shape: `[192]` = hidden_channels (last layer).

### 8. _Encoder window_size
**Wrong:** `window_size=4` (default from VITS).
**Right:** `window_size=10` for RVC v2. Determined from checkpoint weight shape:
`emb_rel_k` shape `[1, 21, 96]` = `[1, 2*window_size+1, k_channels]`.

### 9. SourceModuleHnNSF `is_half` parameter
**Wrong:** Constructor didn't accept `is_half` keyword.
**Right:** `GeneratorNSF` passes `is_half=is_half` to it; must accept even if unused.

### 10. Pitch Tensor Dtype
**Wrong:** `f0_coarse` as `np.int16` -> `torch.ShortTensor` for embedding lookup.
**Right:** Cast to `np.int64` before `torch.from_numpy()`. Embeddings require Long/Int.

### 11. Float16 Model Dtype Mismatch
**Wrong:** Model in `.half()` but input `feats`, `pitchf` stay float32.
**Right:** Cast `feats` and `pitchf` to `target_dtype` before `net_g.infer()`.
Also cast `sine_wavs` in `SourceModuleHnNSF` to match `l_linear.weight.dtype`.

---

## File-by-File Notes

### `rvc/pipeline.py`
- **`convert_wav()`** is the main public API. Takes raw WAV bytes, returns WAV bytes.
- **`get_vc()`** loads and caches models. Cache key is `model_path`.
- **`clear_cache()`** evicts all cached models. Call after code changes during development.
- **`_resample()`** uses `scipy.signal.resample_poly` — no librosa/numba.
- **`_wav_bytes_to_numpy()`** tries soundfile first, then manual WAV chunk parsing.
- **`_find_hubert()`** auto-downloads content-vec-best.safetensors from HuggingFace.
- **`_build_net_g()`** has shape mismatch detection — raises RuntimeError with details
  if checkpoint weights don't match model architecture.
- **FAISS uses k=8** nearest neighbors with inverse-squared-distance weighting.

### `rvc/infer_pack/models.py`
- Contains 4 synthesizer classes + all sub-components (SineGen, generators, encoders, etc.)
- **`_WaveNet`** is used by `ResidualCouplingLayer` and `PosteriorEncoder` inside models.py.
  There is a SEPARATE `WN` class in `modules.py` used by `ResidualCouplingLayer` in modules.py.
  The models.py `_WaveNet` is the one used by the synthesizers — make sure its gating
  uses `tanh(x) * sigmoid(x)`.
- **`_MultiHeadAttention`** has relative position embedding support. The `_Encoder` uses it
  with `window_size=10`. Don't lose the relative position methods if refactoring.
- **`_Encoder`** defaults to `window_size=10` (not 4!). This is critical for RVC v2.

### `rvc/infer_pack/loaders.py`
- **`HubertModelWithFinalProj`** — HuBERT with extra linear projection for v1.
- **`_TransformersHubertWrapper`** — wraps plain transformers HuBERT for v2.
- Loads from `.safetensors` only. Config is in safetensors metadata or companion JSON.
- **`extract_features()`** returns hidden state from layer 9 (v1) or 12 (v2).

### `rvc/lib/rmvpe.py`
- **Pure numpy mel filterbank** (`librosa_mel_fn`) — supports both HTK and Slaney formulas.
- **`ConvBlockRes`** shortcut conv uses `bias=True` (not False!) to match rmvpe.pt checkpoint.
- **STFT class** is pure PyTorch (no librosa STFT).
- **RMVPE** model: DeepUnet (encoder-decoder) + E2E (BiGRU) + mel spectrogram.

### `rvc/pitch_extraction.py`
- **`FeatureExtractor`** is the base class for `VC` in pipeline.py.
- Default F0 method: `rmvpe`. Others (pm, harvest, dio, fcpe) are optional.
- **`_find_rmvpe()`** auto-downloads rmvpe.pt if missing.
- NumPy 2.x compat shims at top of file (`np.float`, `np.int`, etc.).

### `kokoro_tts_server.py`
- Custom WAV encoder writes PCM headers manually (no soundfile dependency for output).
- Thread lock `_kokoro_lock` prevents concurrent TTS generation (model not thread-safe).
- RVC conversion is optional — controlled by `rvc_model` field in request JSON.

### `llm_chat_server.py`
- Two locks: `_model_lock` (model loading) and `_gen_lock` (generation, with VRAM race fix).
- **`_gen_lock`** must be acquired before generation to prevent VRAM exhaustion from
  concurrent requests (the chat UI can fire multiple requests rapidly).
- Cancellation uses `llama_set_abort_callback()` for C-level instant abort.
- SSE response format: `data: {"token": "..."}\n\n` per token, `data: {"done": true}\n\n` at end.

### `web/js/llm_chat_widget.js`
- Sentence splitting regex: `/[^]*?(?:[.!?]["\u201d]?(?:\s|$)|\n\n)/g`
- TTS mode and voice selection persist in `localStorage` with keys like
  `llm_chat_tts_mode`, `llm_chat_tts_voice`.
- The voice dropdown uses `<optgroup>` to separate Kokoro voices from RVC models.
- Session IDs prevent stale sentence queue playback after new messages.

---

## Development Tips

### Testing RVC Changes
After modifying any `rvc/` code, you must restart ComfyUI. The models are cached in memory.
If you only changed model architecture code, also call `clear_cache()` or delete the cached
models to force a fresh load with the new architecture.

### Debugging Shape Mismatches
`_build_net_g()` in `pipeline.py` has shape mismatch detection. If you see shape errors
after changing model architecture, the detection will print exactly which keys mismatch
and their expected vs actual shapes. This saved hours during development.

### Common Pitfalls
1. **Don't import librosa anywhere in `rvc/`** — it will crash on Python 3.13
2. **Don't use `bias=False` on rmvpe ConvBlockRes shortcut** — checkpoint has bias
3. **Don't forget `math.sqrt(hidden_channels)` scaling in TextEncoder**
4. **Don't use naive cumsum for SineGen phase** — use fmod-based accumulation
5. **Always return tuples from flow layers** — ResidualCouplingBlock expects them
6. **Cast tensors to model dtype before inference** when `is_half=True`

### Reference Repositories
- **Official RVC:** https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
  - `infer/lib/infer_pack/models.py` — ground truth for model architecture
  - `infer/lib/infer_pack/modules.py` — WN, Flip, ResidualCouplingLayer
  - `infer/modules/vc/pipeline.py` — inference pipeline reference
- **TTS-Audio-Suite:** https://github.com/diodiogod/TTS-Audio-Suite
  - MIT-licensed fairseq-free RVC port (our starting point)
  - Has several bugs vs official RVC (SineGen, WaveNet gating, missing sqrt scaling)
- **VITS original:** https://github.com/jaywalnut310/vits
  - Foundation architecture for RVC synthesizer

---

## Dependency Matrix

| Feature | Required Packages | Auto-Downloads |
|---------|------------------|----------------|
| LLM Chat | `llama-cpp-python` | None (GGUF models manual) |
| Kokoro TTS | `kokoro-onnx`, `onnxruntime` | Kokoro model + voices (~310MB) |
| RVC | `faiss-cpu`, `transformers`, `safetensors`, `soundfile`, `requests` | content-vec (~400MB), rmvpe.pt (~180MB) |
| RVC (optional F0) | `praat-parselmouth`, `pyworld`, `torchfcpe` | None |
| Core (always present) | `torch`, `numpy`, `scipy`, `aiohttp` | N/A (from ComfyUI) |

**Not required:** fairseq, librosa, numba, monotonic-alignment-search
