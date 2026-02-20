# AI Development Notes

This document is written for AI assistants (Claude, GPT, etc.) working on this codebase.
It captures hard-won knowledge from debugging sessions to prevent repeating mistakes.

---

## Project Overview

**comfyui-llm-tools** is a ComfyUI custom node pack that combines:
1. **Local LLM inference** via llama-cpp-python (GGUF models)
2. **Kokoro TTS** via kokoro-onnx (ONNX Runtime)
3. **VibeVoice TTS** via Microsoft's VibeVoice (Qwen2.5 backbone + diffusion head)
4. **RVC voice conversion** via a vendored `rvc/` subpackage (no fairseq, no librosa)

The interactive chat widget (`web/js/llm_chat_widget.js`) ties it all together with SSE
streaming, sentence-by-sentence TTS playback, streaming audio playback (VibeVoice via
Web Audio API), engine selection (Kokoro or VibeVoice), and RVC voice conversion.

---

## VibeVoice TTS Integration

### Overview

VibeVoice is Microsoft's LLM-based TTS system. It uses a Qwen2.5 language model backbone
with a diffusion head for speech synthesis. Two model variants are supported:

| Model | HF Repo | Architecture | Size | Notes |
|-------|---------|-------------|------|-------|
| **vibevoice-1.5B** (default) | `microsoft/VibeVoice-1.5B` | Standard (`VibeVoiceForConditionalGenerationInference`) | ~5.4 GB | Multi-speaker, voice cloning, stable |
| vibevoice-realtime-0.5B | `microsoft/VibeVoice-Realtime-0.5B` | Streaming (`VibeVoiceStreamingForConditionalGenerationInference`) | ~2.0 GB | Single speaker, uses pre-computed `.pt` voice prompts, experimental |

**The 1.5B standard model is the recommended default.** The 0.5B streaming model produced
garbled audio despite extensive debugging and is kept as an experimental option.

### Key Files

- **`vibevoice_tts_server.py`** — Subprocess manager + HTTP proxy (routes requests to worker)
- **`vibevoice_subprocess.py`** — Standalone HTTP worker that loads VibeVoice with transformers 4.51.3
- **`vv_deps/`** — Isolated dependency directory (transformers 4.51.3, accelerate 1.6.0, etc.)
- **`web/js/llm_chat_widget.js`** — Chat widget with VibeVoice engine selector and VV settings modal
- **`__init__.py`** — Registers VibeVoice routes (probes `import vibevoice` first)

### Subprocess Isolation Architecture

VibeVoice requires **transformers 4.51.3**, but ComfyUI ships **transformers 5.0.0**.
Despite 22+ compatibility patches to site-packages and runtime monkey-patching, the model
produces garbled audio with transformers 5.x due to fundamental changes in weight loading
(hundreds of "not sharded" warnings, missing `lm_head.weight`).

**Solution:** Run VibeVoice in a subprocess with its own isolated dependencies.

```
ComfyUI Main Process (transformers 5.0.0)
    │
    │  POST /vibevoice_tts/speak    (non-streaming, full WAV)
    │  POST /vibevoice_tts/speak-stream  (streaming, chunked float32 PCM)
    ▼
vibevoice_tts_server.py  ──HTTP proxy──►  vibevoice_subprocess.py
    (aiohttp routes)                       (stdlib http.server)
    │                                       │
    │  RVC post-processing                  │  VibeVoice inference
    │  (stays in main process,              │  (transformers 4.51.3)
    │   non-streaming only)                 │  AudioStreamer for streaming
    │                                       │
    ▼                                       ▼
  WAV/PCM bytes back to JS widget        WAV/PCM bytes back to proxy
```

**Key design decisions:**
- **Frontend uses streaming when available** — `fetchTTSStream()` for VibeVoice (no RVC),
  falls back to `fetchTTSBlob()` + `playBlob()` for Kokoro or VibeVoice+RVC
- **`vv_deps/` directory**: Contains transformers 4.51.3, accelerate 1.6.0, tokenizers 0.21.0,
  huggingface-hub 0.30.2 installed via `pip install --target=vv_deps --no-deps`
- **`sys.path.insert(0, deps_dir)`** in subprocess before ANY imports makes old transformers
  take priority over the system-wide transformers 5.0.0
- **No patches needed**: The subprocess uses native transformers 4.51.3, so all the
  meta-tensor fixes, DynamicCache patches, and signature adapters are unnecessary
- **Subprocess lifecycle**: Persistent process, launched lazily on first request, auto-restarts
  on crash, port announced via stdout `VIBEVOICE_PORT=<port>`
- **RVC stays in main process**: RVC has its own dependency chain that works with transformers 5.x
- **ComfyUI's embedded Python lacks `venv` module**, so `pip install --target` is used instead

**Why not just patches?** The transformers 5.0.0 weight loading machinery fundamentally
changed how sharded models are loaded. VibeVoice's checkpoint format is incompatible —
`lm_head.weight` goes missing and hundreds of layers report "not sharded". No amount of
monkey-patching can fix this because the issue is deep in `from_pretrained()`.

### Streaming Audio Architecture

VibeVoice supports real-time audio streaming — audio starts playing within ~1-2s of generation
starting, instead of waiting for the full WAV to be generated (which can take 10-30s for long text).

**Three-layer architecture:**

```
Layer 1: Subprocess (vibevoice_subprocess.py)
  - AudioStreamer (from vibevoice.modular.streamer) receives chunks during model.generate()
  - Background thread runs model.generate(audio_streamer=streamer)
  - Main thread iterates streamer.get_stream(0), writes float32 PCM via HTTP chunked encoding
  - Each chunk is a torch tensor of float32 audio samples at 24kHz

Layer 2: Proxy (vibevoice_tts_server.py)
  - aiohttp StreamResponse forwards raw bytes from subprocess to browser
  - urllib.request.urlopen handles chunked decoding transparently
  - Passes X-Sample-Rate header from subprocess

Layer 3: Browser (llm_chat_widget.js)
  - fetch() to /vibevoice_tts/speak-stream, read via response.body.getReader()
  - Create/reuse AudioContext at 24kHz sample rate
  - As float32 PCM chunks arrive: copy into aligned ArrayBuffer, create AudioBuffer
  - Schedule AudioBufferSourceNode.start(scheduledEnd) for gapless playback
  - MIN_CHUNK_SAMPLES=512 to avoid scheduling tiny fragments
  - AbortController for clean stop (cancels fetch + stops all scheduled nodes)
```

**When streaming is used:**
- VibeVoice engine selected AND no RVC model selected AND browser supports ReadableStream+AudioContext
- `shouldStreamTTS()` checks all three conditions
- Falls back to `fetchTTSBlob()` + `playBlob()` (full WAV) when any condition is false

**Why no RVC with streaming:**
RVC voice conversion needs the complete audio to process (resampling, HuBERT features, FAISS
retrieval, VITS synthesis). It can't work on partial chunks. When RVC is selected, the browser
uses the non-streaming `/speak` endpoint which returns a complete WAV after RVC processing.

### Model Loading Pattern

In the subprocess, the model is loaded with native transformers 4.51.3 — no patches needed:

```python
model_kwargs = {
    "trust_remote_code": True,
    "torch_dtype": dtype,
    "cache_dir": cache_dir,
    "device_map": target_device,  # "cuda" or "cpu"
}
model = ModelClass.from_pretrained(model_path, **model_kwargs)
```

With transformers 4.51.3, `torch_dtype` is always the correct keyword (no need for
`inspect.signature()` detection). `device_map="cuda"` uses the fast meta-tensor loading
path (~5-10s on NVMe SSD).

### HuggingFace Cache & Offline Loading

Models are cached in `ComfyUI/models/TTS/VibeVoice/` using HF hub cache structure:
```
models--microsoft--VibeVoice-1.5B/snapshots/<hash>/config.json
models--Qwen--Qwen2.5-1.5B/snapshots/<hash>/tokenizer.json
```

The `_is_repo_cached()` helper checks this structure. When cache exists,
`local_files_only=True` is passed to avoid HF HTTP HEAD requests on every restart.

### Voice Sample Requirement (1.5B Model)

The 1.5B standard model **requires** `speech_tensors` (voice samples) — it crashes with
`AttributeError: 'NoneType' object has no attribute 'to'` if passed `None`.

When no voice reference audio is provided, a synthetic voice sample is generated via
`_create_synthetic_voice_sample()` (sine waves + formants + envelope). This matches
the fallback approach used by TTS-Audio-Suite.

```python
# Always provide voice samples — never pass None
inputs = processor(
    [script_text],
    voice_samples=[[voice_np]],  # voice_np is NEVER None
    return_tensors="pt",
    return_attention_mask=True,
)
```

### Generation Configuration

Key generation parameters (matching TTS-Audio-Suite / official demo):
- `bos_token_id=151643` (Qwen2.5 BOS token)
- `do_sample=False` (deterministic output)
- `cfg_scale=1.5` (classifier-free guidance — NOT 3.0, that produces artifacts)
- `inference_steps=10` (DPM solver diffusion steps)

### Audio Output

`speech_outputs` from the model is a **list** with one element per batch sample.
Each element is already the full concatenated audio. Use `speech_outputs[0]` directly —
**NOT** `torch.cat(speech_outputs, dim=-1)` which was a major source of garbled audio.

WAV encoding uses `soundfile.write()` with `subtype="FLOAT"` to match the official demo.

---

## VibeVoice Site-Packages Patches (HISTORICAL — No Longer Needed)

> **NOTE:** With the subprocess isolation architecture, these patches are **no longer needed**.
> The subprocess runs with transformers 4.51.3 from `vv_deps/`, so all these compatibility
> issues are avoided entirely. This section is preserved for historical reference only.

VibeVoice's pip package was written for transformers ~4.46. Running it on transformers 5.x
requires several patches to the installed site-packages files. These are the patches that
were applied and **MUST be preserved** if VibeVoice is reinstalled.

### The Meta-Tensor Problem

When `device_map="cuda"` is used, transformers creates ALL tensors on the **meta device**
during `__init__`. Meta tensors have no actual data — they only track shape and dtype.
Any code that tries to USE tensor data during `__init__` (`.to("cpu")`, `.item()`,
`.numpy()`, arithmetic operations) will crash with:

```
NotImplementedError: Cannot copy out of meta tensor; no data!
```

The fix pattern is to wrap tensor creation in `with torch.device("cpu"):` so those
specific tensors are created with real data on CPU, even during meta-init.

### Patched Files (in site-packages/vibevoice/)

#### 1. `schedule/dpm_solver.py` — DPMSolverMultistepScheduler.__init__

**Problem:** `self.sigmas = self.sigmas.to("cpu")` on line ~295 crashes on meta tensors.
Also `torch.linspace`, `torch.cumprod`, `torch.sqrt`, `torch.log` all create meta tensors
that are used in subsequent arithmetic.

**Fix:** Wrap the entire tensor-creation block (betas, alphas, sigmas, timesteps) with
`with torch.device("cpu"):`.

```python
# Force CPU device for all scheduler tensors
with torch.device("cpu"):
    if trained_betas is not None:
        self.betas = torch.tensor(trained_betas, dtype=torch.float32)
    elif beta_schedule == "linear":
        self.betas = torch.linspace(...)
    # ... all tensor ops through self.sigmas ...

# Also wrap timesteps creation:
with torch.device("cpu"):
    timesteps = np.linspace(...)
    self.timesteps = torch.from_numpy(timesteps)
```

#### 2. `modular/modeling_vibevoice.py` — VibeVoiceModel.__init__

**Problem:** `register_buffer('speech_scaling_factor', torch.tensor(float('nan')))`
creates a meta tensor buffer.

**Fix:**
```python
with torch.device("cpu"):
    self.register_buffer('speech_scaling_factor', torch.tensor(float('nan')))
    self.register_buffer('speech_bias_factor', torch.tensor(float('nan')))
```

#### 3. `modular/modeling_vibevoice_streaming.py` — VibeVoiceStreamingModel.__init__

**Problem:** Same `register_buffer` issue as above.

**Fix:** Same `with torch.device("cpu"):` wrapper.

#### 4. `schedule/timestep_sampler.py` — LogitNormalSampler.__init__

**Problem:** `torch.linspace(0, 1, timesteps)` creates a meta tensor, then `torch.log`,
`torch.exp` chain on it all produce meta tensors. `.sample()` later calls
`torch.multinomial(self.prob, ...)` which needs real data.

**Fix:**
```python
with torch.device("cpu"):
    timesteps = torch.linspace(0, 1, timesteps)
    logit = torch.log(timesteps / (1 - timesteps))
    self.prob = torch.exp(-0.5 * (logit - m) ** 2 / s ** 2) / (s * math.sqrt(2 * math.pi))
```

#### 5. `modular/modular_vibevoice_tokenizer.py` — Multiple locations

**Problem:** `torch.linspace` in encoder/decoder `__init__` for drop-path rates, and
`register_buffer('fix_std', torch.tensor(...))` in VibeVoiceAcousticTokenizer.

**Fix:** All wrapped with `with torch.device("cpu"):`. The encoder/decoder `torch.linspace`
calls also use `.item()` to extract Python floats, which requires real data.

#### 6. `modular/configuration_vibevoice.py` — num_hidden_layers

**Problem:** transformers 5.x expects `num_hidden_layers` on the top-level config. VibeVoice
only has it on `decoder_config`.

**Fix:** Runtime monkey-patch in `_apply_transformers_patches()` in `vibevoice_tts_server.py`:
```python
if not hasattr(self, "num_hidden_layers"):
    dc = getattr(self, "decoder_config", None)
    if dc:
        self.num_hidden_layers = getattr(dc, "num_hidden_layers", 24)
```

#### 7. `modular/modeling_vibevoice_inference.py` — Multiple transformers 5.x changes

- `tie_weights()` signature changed to accept `**kwargs`
- `_prepare_cache_for_generation` gained an `assistant_model` parameter in 4.56+, then
  lost it again in 5.0. VibeVoice code detects the correct signature via `inspect.signature()`
  and calls with 5 or 6 params accordingly.
- `_prepare_generation_config` signature changed — detected and adapted at runtime
- **`KeyError: 'past_key_values'`** in the `speech_start` handler (line ~571): When
  `refresh_negative=True` (default), the negative forward pass is skipped on regular steps.
  But the `speech_start` event handler tried to access `negative_model_kwargs['past_key_values']`
  which doesn't exist until after the first negative forward pass. Fixed with:
  ```python
  neg_pkv = negative_model_kwargs.get('past_key_values', None)
  if neg_pkv is not None:
      # ... cache manipulation ...
  ```
  Same guard applied at the non-diffusion cache correction site (line ~634).
- **DynamicCache format detection**: Both cache manipulation sites now have dual-format
  access: check `hasattr(neg_pkv, 'layers')` for transformers 5.x first, then fall back
  to `.key_cache`/`.value_cache` for older versions. With the global DynamicCache property
  patch (see below), the `.key_cache`/`.value_cache` branch also works on transformers 5.x.

#### 8. `modular/modular_vibevoice_text_tokenizer.py` — Tokenizer import

**Problem:** `tokenization_qwen2_fast` moved in newer transformers versions.

**Fix:** Try/except import with fallback to `transformers.models.qwen2.tokenization_qwen2_fast`.

#### 9. `modular/modeling_vibevoice_streaming_inference.py` — EOS threshold

**Problem:** The EOS classifier threshold was set to 0.95, preventing the model from ever
stopping generation naturally.

**Fix:** Reverted to 0.5 (matches reference implementation).

### DynamicCache Global Property Patch (Runtime, in vibevoice_tts_server.py)

In addition to the per-site patches in `modeling_vibevoice_inference.py`, we apply a
**global DynamicCache monkey-patch** at runtime in `_apply_transformers_patches()`. This
adds `.key_cache` and `.value_cache` as property getters/setters on `DynamicCache` itself:

```python
DynamicCache.key_cache = property(_key_cache_getter, _key_cache_setter)
DynamicCache.value_cache = property(_value_cache_getter, _value_cache_setter)
```

The getters check `self._key_cache` first (for direct assignment), then fall through to
`[layer.keys for layer in self.layers]` for transformers 5.x format. This means ANY code
in VibeVoice that accesses `.key_cache[i]` or `.value_cache[i]` will transparently work
without needing per-site patching.

**This approach is borrowed from TTS-Audio-Suite's `transformers_compatibility.py`** and is
the most robust fix — it catches cache access sites we may have missed.

### Console Log Spam Suppression

The `from_pretrained()` call with `device_map` produces thousands of "Loading weights:
Materializing param=..." tqdm progress lines. We suppress these at load time by:
1. Setting `transformers.modeling_utils` logger to WARNING level
2. Monkey-patching `tqdm.tqdm` and `tqdm.auto.tqdm` with `disable=True`
3. Restoring both in a `finally` block

### If VibeVoice Gets Reinstalled

If you `pip install vibevoice` again, **all site-packages patches will be lost**. You must
re-apply them. The easiest way is to search this document for each file name and re-apply
the described changes.

Files that need patching after reinstall:
1. `vibevoice/schedule/dpm_solver.py`
2. `vibevoice/modular/modeling_vibevoice.py`
3. `vibevoice/modular/modeling_vibevoice_streaming.py`
4. `vibevoice/schedule/timestep_sampler.py`
5. `vibevoice/modular/modular_vibevoice_tokenizer.py`
6. `vibevoice/modular/configuration_vibevoice.py`
7. `vibevoice/modular/modeling_vibevoice_inference.py`
8. `vibevoice/modular/modular_vibevoice_text_tokenizer.py`
9. `vibevoice/modular/modeling_vibevoice_streaming_inference.py`

---

## VibeVoice 0.5B Streaming Model — Known Issues

The 0.5B realtime/streaming model was extensively debugged but **never produced clear audio**.
Issues found and fixed (but audio remained garbled):

1. **DynamicCache format mismatch:** Voice `.pt` files saved with transformers <5.0 use
   `key_cache`/`value_cache` lists; transformers 5.0+ expects `.layers` list of `DynamicLayer`.
   Fixed with `_migrate_dynamic_cache()`.

2. **`torch.cat(speech_outputs, dim=-1)`** was concatenating across batch samples instead
   of using `speech_outputs[0]`.

3. **`max_new_tokens=2048`** forced generation past the natural end. Changed to `None`.

4. **EOS threshold 0.95** prevented natural stopping. Reverted to 0.5.

5. **Manual int16 WAV encoding** was lossy. Switched to soundfile float32.

6. **cfg_scale=3.0** was too high. Changed to 1.5.

Despite all these fixes, the streaming model's audio was still garbled/jumbled. The 1.5B
standard model is recommended instead. If someone wants to debug the 0.5B model further,
the code path is preserved in `_generate_streaming()`.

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

### RVC Bugs

#### 1. SineGen Phase Algorithm
**Wrong:** Naive `torch.cumsum(f0 / sr)` causes phase drift and clicking artifacts.
**Right:** Official RVC uses `torch.fmod`-based phase accumulation with `rad_acc`:
```python
rad2 = torch.fmod(rad[:, :-1, -1:].float() + 0.5, 1.0) - 0.5
rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
rad += F.pad(rad_acc, (0, 0, 1, 0), mode="constant")
```

#### 2. SineGen Axis Convention
**Wrong:** `f0[:, None]` then treating as `(B, 1, T)` channels-first.
**Right:** `f0.unsqueeze(-1)` to get `(B, T, 1)` then `_f02sine` produces `(B, T*upp, dim)`.
The output flows through `SourceModuleHnNSF.l_linear` which expects features in the last dim.

#### 3. TextEncoder Embedding Scaling
**Wrong:** Missing `x = x * math.sqrt(self.hidden_channels)` after embedding lookup.
**Right:** Standard transformer scaling. Without it, attention scores are ~13.8x too small
(sqrt(192) for typical RVC), completely distorting the model output.

#### 4. WaveNet Gating Function
**Wrong:** `x[:, :H, :] * sigmoid(x[:, H:, :])` — missing tanh, activations unbounded.
**Right:** `tanh(x[:, :H, :]) * sigmoid(x[:, H:, :])` — standard LSTM-style gating.

#### 5. Relative Position Embeddings in Attention
**Wrong:** `emb_rel_k` and `emb_rel_v` parameters loaded from checkpoint but never used.
**Right:** Must augment attention scores with relative position logits and add relative
position values to the output. See `_MultiHeadAttention._attention()` for the full
implementation including helper methods: `_get_relative_embeddings`,
`_relative_position_to_absolute_position`, `_absolute_position_to_relative_position`.

#### 6. ResidualCouplingBlock Reverse Path
**Wrong (original port):** `flow(x, ...)[0]` — indexes into tensor batch dim, corrupting output.
**Right:** `ret = flow(x, ...); x = ret[0] if isinstance(ret, tuple) else ret`.
In the official code, all flow layers always return tuples even in reverse mode, so
`x, _ = flow(...)` works. Our implementation handles both cases defensively.

#### 7. ResidualCouplingBlock n_layers
**Wrong:** `n_layers=4` in ResidualCouplingBlock WN.
**Right:** `n_layers=3`. Determined by inspecting checkpoint: `res_skip_layers.2` exists
but `res_skip_layers.3` doesn't. Shape: `[192]` = hidden_channels (last layer).

#### 8. _Encoder window_size
**Wrong:** `window_size=4` (default from VITS).
**Right:** `window_size=10` for RVC v2. Determined from checkpoint weight shape:
`emb_rel_k` shape `[1, 21, 96]` = `[1, 2*window_size+1, k_channels]`.

#### 9. SourceModuleHnNSF `is_half` parameter
**Wrong:** Constructor didn't accept `is_half` keyword.
**Right:** `GeneratorNSF` passes `is_half=is_half` to it; must accept even if unused.

#### 10. Pitch Tensor Dtype
**Wrong:** `f0_coarse` as `np.int16` -> `torch.ShortTensor` for embedding lookup.
**Right:** Cast to `np.int64` before `torch.from_numpy()`. Embeddings require Long/Int.

#### 11. Float16 Model Dtype Mismatch
**Wrong:** Model in `.half()` but input `feats`, `pitchf` stay float32.
**Right:** Cast `feats` and `pitchf` to `target_dtype` before `net_g.infer()`.
Also cast `sine_wavs` in `SourceModuleHnNSF` to match `l_linear.weight.dtype`.

### VibeVoice Bugs

#### 12. speech_outputs Extraction
**Wrong:** `torch.cat(output.speech_outputs, dim=-1)` — concatenates across batch samples.
**Right:** `output.speech_outputs[0]` — each element is already the full audio for one sample.

#### 13. speech_tensors=None Crash (1.5B)
**Wrong:** Passing `voice_samples=None` to the 1.5B model.
**Right:** Always provide a voice sample. Use `_create_synthetic_voice_sample()` as fallback.

#### 14. cfg_scale Too High
**Wrong:** `cfg_scale=3.0` produces distorted audio.
**Right:** `cfg_scale=1.5` (matches official demo and TTS-Audio-Suite).

#### 15. max_new_tokens=2048 (Streaming Model)
**Wrong:** Forces generation to continue past the natural end, producing garbage audio.
**Right:** `max_new_tokens=None` — let the model compute its own limit.

#### 16. EOS Threshold 0.95 (Streaming Model)
**Wrong:** Almost never triggers, model runs until max_new_tokens.
**Right:** Threshold of 0.5 (matches reference).

#### 17. Meta-Tensor Crashes with device_map
**Wrong:** VibeVoice's `__init__` methods use `torch.linspace`, `.to("cpu")`, `.item()` etc.
which crash when transformers uses meta-init with `device_map="cuda"`.
**Right:** Wrap all tensor creation in `__init__` with `with torch.device("cpu"):`.
See "VibeVoice Site-Packages Patches" section above for all locations.

#### 18. torch_dtype vs dtype Kwarg
**Wrong:** Using version-based threshold checks (`if tv >= Version("4.52.0")`) to decide
between `torch_dtype` and `dtype` — breaks when intermediate versions behave differently.
**Right:** `inspect.signature(ModelClass.from_pretrained)` to check actual parameter names.

#### 19. HuggingFace Re-downloading on Every Restart
**Wrong:** Not setting `local_files_only=True` even when model is cached. HF does HTTP HEAD
requests to check for updates, adding 10-30s of network delay.
**Right:** Check `_is_repo_cached()` and set `local_files_only=True` when cache exists.

#### 20. KeyError: 'past_key_values' in speech_start Handler
**Wrong:** `negative_model_kwargs['past_key_values']` assumes the key always exists.
When `refresh_negative=True` (default), the negative forward pass is skipped on regular
steps, so `past_key_values` doesn't exist until after the first negative forward.
**Right:** `neg_pkv = negative_model_kwargs.get('past_key_values', None)` + guard.

#### 21. DynamicCache .key_cache/.value_cache Missing in transformers 5.x
**Wrong:** VibeVoice accesses `cache.key_cache[i]` / `cache.value_cache[i]` which don't
exist in transformers 5.x's DynamicCache (replaced by `.layers[i].keys`/`.values`).
**Right:** Two-layer fix: (a) Global property patch on DynamicCache that adds
`.key_cache`/`.value_cache` as compatibility properties, (b) Per-site dual-format
detection in `modeling_vibevoice_inference.py` as a belt-and-suspenders approach.

#### 22. Console Log Spam from Weight Loading
**Wrong:** Thousands of "Loading weights: Materializing param=..." tqdm lines fill console.
**Right:** Monkey-patch `tqdm.tqdm`/`tqdm.auto.tqdm` with `disable=True` and set
`transformers.modeling_utils` logger to WARNING during `from_pretrained()`.

#### 23. "Speaker N:" Prefix Spoken Aloud
**Wrong:** Wrapping text in `"Speaker 0: hello"` or `"Speaker 1: hello"` before passing to
the processor — the model reads "speaker zero" or "speaker one" as part of the speech.
**Root cause:** Both VibeVoice processors encode the entire input string as literal text tokens:
- **1.5B (`_process_single`)**: Line 275 encodes `f" Speaker {speaker_id}:{speaker_text}\n"`
  into the token stream. The `_parse_script()` method requires "Speaker N:" format and raises
  `ValueError` for plain text.
- **0.5B (`process_input_with_cached_prompt`)**: Line 233 directly tokenizes the full input
  string: `self.tokenizer.encode(text_input.strip() + "\n")`. Any "Speaker N:" prefix gets
  tokenized as regular text tokens.
**Fix (1.5B):** Monkey-patch `_process_single()` via `_patch_processor_no_speaker_prefix()` to
bypass `_parse_script()` entirely and encode just the raw text without any speaker label. Pass
plain text (no wrapping) to the processor.
**Fix (0.5B):** Simply pass plain text — do NOT wrap in "Speaker 1:" since
`process_input_with_cached_prompt` tokenizes the full string directly.
**Key insight:** TTS-Audio-Suite passes raw text to the processor without any Speaker prefix,
confirming this is the correct approach.

#### 24. Windows HF Cache Symlinks (WinError 1463)
**Wrong:** Using `Path.exists()` or `Path.is_dir()` on HuggingFace cache directories on Windows.
**Root cause:** HuggingFace Hub creates symlinks in its cache structure (`snapshots/<hash>` →
`blobs/<hash>`). Windows requires Developer Mode or admin privileges for symlinks. When symlinks
are broken/inaccessible, `.exists()` and `.is_dir()` raise `OSError: [WinError 1463]` instead
of returning `False`.
**Fix:** `_safe_exists()` and `_safe_is_dir()` helper functions that wrap the calls in
`try/except OSError` and return `False` on symlink errors. Used in `_find_local_model()`,
`_is_repo_cached()`, and `_scan_local_models()`.

#### 25. CUDA Capability Mismatch (GPU Fallback)
**Wrong:** Trusting `torch.cuda.is_available()` to mean CUDA is functional. On older GPUs
(e.g., GTX 1080 = sm_61), PyTorch may be compiled for newer architectures (sm_75+).
`torch.cuda.is_available()` returns `True` but actual CUDA operations fail with
`RuntimeError: no kernel image is available for execution on the device`.
**Fix:** Test actual CUDA functionality before using it:
```python
cuda_ok = False
if torch.cuda.is_available():
    try:
        _test = torch.zeros(1, device="cuda")
        del _test
        cuda_ok = True
    except Exception as e:
        log.warning(f"CUDA available but not functional, falling back to CPU: {e}")
```
Use `"cuda" if cuda_ok else "cpu"` for device selection. VibeVoice runs fine on CPU (just slower).

---

## File-by-File Notes

### `vibevoice_tts_server.py` (Subprocess Proxy)
- **No model loading/inference code** — all of that moved to `vibevoice_subprocess.py`
- **`_ensure_deps_installed()`** — Checks `vv_deps/.installed` marker, runs pip if missing
- **`_start_subprocess()`** — Spawns worker, reads port from stdout (`VIBEVOICE_PORT=<port>`)
- **`_ensure_subprocess()`** — Checks if alive (`poll()`), restarts if dead. Thread-safe.
- **`_kill_subprocess()`** — Terminate with 5s timeout, then kill
- **`_proxy_json_post()`** — Forward POST to subprocess via urllib. Retry once on failure.
- **`_proxy_get()`** — Forward GET to subprocess via urllib
- **Route handlers** (`vibevoice_speak`, `vibevoice_unload`, `vibevoice_voices`) — same
  signatures as before, now proxy to subprocess. Voice reference forwarded as base64.
- **`vibevoice_speak_stream`** — Streaming proxy route (`POST /vibevoice_tts/speak-stream`).
  Opens chunked HTTP connection to subprocess `/speak-stream`, forwards raw float32 PCM
  bytes via `aiohttp.StreamResponse`. Passes `X-Sample-Rate` header from subprocess.
  No RVC support in streaming mode (falls back to non-streaming on browser side).
- **RVC post-processing** stays in main process (works with transformers 5.x)
- **`atexit.register(_kill_subprocess)`** — Clean shutdown on ComfyUI exit

### `vibevoice_subprocess.py` (Standalone Worker)
- **Standalone HTTP server** using stdlib `http.server` (zero extra deps in subprocess)
- **`sys.path.insert(0, deps_dir)`** before any imports — transformers 4.51.3 from vv_deps
- **Version assertion**: Exits if transformers version doesn't start with "4."
- **CUDA capability check**: Tests actual CUDA functionality with `torch.zeros(1, device="cuda")`
  at startup. Falls back to CPU if GPU is incompatible (e.g., sm_61 vs sm_75+ PyTorch build).
- **Model registry** maps friendly names to HF repo IDs and architecture classes
- **`_safe_exists()` / `_safe_is_dir()`** — Wrappers around `Path.exists()` / `Path.is_dir()`
  that catch `OSError` from broken Windows HF cache symlinks (WinError 1463).
- **`_load_model()`** — Same logic as before but NO patches needed (native transformers 4.51.3).
  Applies `_patch_processor_no_speaker_prefix()` after loading for standard (non-streaming) arch.
- **`_generate_standard()`** — 1.5B model inference. Always provides voice samples.
  Sets `bos_token_id=151643`, `do_sample=False`. Passes plain text (no "Speaker N:" wrapping).
- **`_generate_streaming()`** — 0.5B model inference. Uses pre-computed `.pt` voice prompts.
  Passes plain text (no "Speaker N:" wrapping) — `process_input_with_cached_prompt` tokenizes
  the full string directly.
- **`_write_wav_bytes()`** — Uses soundfile float32 WAV. Falls back to manual int16 PCM.
- **`_create_synthetic_voice_sample()`** — Sine wave + formant voice sample fallback.
- **`_patch_processor_no_speaker_prefix()`** — Monkey-patches `_process_single()` on the
  1.5B processor to encode text WITHOUT "Speaker N:" prefix in the token stream. Bypasses
  `_parse_script()` entirely and builds the token sequence directly from raw text. Applied
  after processor loads for non-streaming arch.
- **`_handle_speak_stream()`** — Streaming endpoint (`POST /speak-stream`). Uses VibeVoice's
  `AudioStreamer` to get audio chunks during generation. Runs `model.generate()` in a background
  thread, streams float32 PCM chunks via HTTP chunked transfer encoding. Works with both 1.5B
  and 0.5B models (both support `audio_streamer` parameter). Plain text only, no Speaker prefix.
- **`_find_local_model()` / `_is_repo_cached()` / `_scan_local_models()`** — All use safe
  path helpers to handle broken Windows symlinks gracefully.
- **Endpoints**: `GET /health`, `POST /speak`, `POST /speak-stream`, `POST /unload`, `GET /voices`
- **Port 0 binding** — OS picks free ephemeral port, announced via stdout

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
- TTS engine selector switches between Kokoro and VibeVoice
- VibeVoice settings modal (accessible via gear icon) configures: model, cfg_scale, seed, inference_steps
- TTS mode and voice selection persist in `localStorage` with keys like
  `llm_chat_tts_mode`, `llm_chat_tts_voice`, `llm_chat_tts_engine`, `llm_chat_vv_model`.
- The voice dropdown uses `<optgroup>` to separate Kokoro voices from RVC models.
- Session IDs prevent stale sentence queue playback after new messages.
- **Streaming TTS** (`fetchTTSStream()`) — Fetches from `/vibevoice_tts/speak-stream`,
  reads `ReadableStream` of raw float32 PCM, schedules chunks as `AudioBufferSourceNode`
  via Web Audio API for gapless playback. Audio starts playing within ~1-2s instead of
  waiting for full generation. Supports `AbortController` for clean stop.
- **`shouldStreamTTS()`** — Checks if streaming path should be used: requires VibeVoice
  engine, no RVC model selected, and browser support (`ReadableStream` + `AudioContext`).
- **`drainQueue()`** — Sentence queue drain loop. Uses streaming path (`fetchTTSStream()`)
  when `shouldStreamTTS()` is true, otherwise falls back to `fetchTTSBlob()` + `playBlob()`
  with prefetching. Streaming path doesn't need prefetch since audio starts during generation.
- **`speakText()`** — Manual speak button handler. Also uses streaming when available.

---

## Development Tips

### Testing VibeVoice Changes
After modifying `vibevoice_subprocess.py`, restart ComfyUI (or call `/vibevoice_tts/unload`
which kills the subprocess — it auto-restarts on next request). The subprocess holds the
model in memory.

After modifying `vibevoice_tts_server.py` (the proxy), restart ComfyUI.

You can test the subprocess standalone:
```bash
python vibevoice_subprocess.py --deps-dir vv_deps --cache-dir <path_to_models>
# Then in another terminal:
curl -X POST http://127.0.0.1:<port>/speak -H "Content-Type: application/json" \
  -d '{"text":"Hello world","model":"vibevoice-1.5B"}' --output test.wav

# Test streaming endpoint (chunks arrive progressively):
curl --no-buffer -X POST http://127.0.0.1:<port>/speak-stream \
  -H "Content-Type: application/json" \
  -d '{"text":"This is a longer test sentence to verify streaming.","model":"vibevoice-1.5B"}' \
  --output test_stream.pcm
# The .pcm file is raw float32 at 24kHz — play with: ffplay -f f32le -ar 24000 test_stream.pcm
```

### Windows Compatibility Notes
- **HuggingFace cache symlinks**: Windows blocks symlinks without Developer Mode. All path
  operations on HF cache directories MUST use `_safe_exists()` / `_safe_is_dir()` to catch
  `OSError: [WinError 1463]`. Never use bare `.exists()` or `.is_dir()` on cache paths.
- **CUDA compatibility**: ComfyUI portable bundles may include PyTorch compiled for sm_75+
  while the user's GPU is sm_61 (GTX 1080). `torch.cuda.is_available()` returns True but
  actual operations fail. Always test with `torch.zeros(1, device="cuda")` before assuming
  CUDA works.
- **Subprocess spawning**: Use `sys.executable` to get the correct Python path from ComfyUI's
  embedded Python. The subprocess inherits the parent's environment but uses `--deps-dir` for
  its own isolated transformers.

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
7. **Don't reinstall vibevoice without re-applying patches** — see patch list above (only if NOT using subprocess isolation)
8. **Don't pass `voice_samples=None` to VibeVoice 1.5B** — it crashes
9. **Don't use `torch.cat` on `speech_outputs`** — use index `[0]` directly
10. **Don't use version-based checks for transformers API** — use `inspect.signature()`
11. **Don't wrap text in "Speaker N:" for ANY model** — both processors encode it as literal
    text tokens. For 1.5B: `_process_single()` tokenizes `" Speaker N: text\n"` — our
    monkey-patch removes the prefix. For 0.5B: `process_input_with_cached_prompt()` tokenizes
    the entire input string directly — so pass plain text, never wrap in "Speaker N:".
12. **Don't set `Transfer-Encoding: chunked` manually in aiohttp** — aiohttp handles chunked
    encoding automatically with `StreamResponse.write()`. The header is for documentation only.
13. **Don't use bare `.exists()` / `.is_dir()` on HF cache paths** — Windows raises OSError
    on broken symlinks instead of returning False. Always use `_safe_exists()` / `_safe_is_dir()`.
14. **Don't trust `torch.cuda.is_available()`** — test actual CUDA functionality with
    `torch.zeros(1, device="cuda")` in a try/except before using GPU.
15. **Don't use `Float32Array(buffer, byteOffset, length)` on unaligned buffers** — when
    combining Uint8Array chunks from ReadableStream, the backing ArrayBuffer may not be 4-byte
    aligned. Always copy into an aligned `new ArrayBuffer(usable)` first.

### Reference Repositories
- **Official VibeVoice:** https://github.com/microsoft/VibeVoice
  - `vibevoice/modular/` — model definitions, configs, tokenizers
  - `vibevoice/schedule/` — DPM solver scheduler
  - `vibevoice/processor/` — audio/text processors
- **TTS-Audio-Suite:** https://github.com/diodiogod/TTS-Audio-Suite
  - `engines/vibevoice_engine/vibevoice_engine.py` — reference loading/inference pattern
  - `engines/vibevoice_engine/transformers_compatibility.py` — DynamicCache property patch,
    `_prepare_cache_for_generation` signature adapter, `num_hidden_layers` config fix.
    Our DynamicCache property patch in `_apply_transformers_patches()` is based on this.
  - Uses `device_map="cuda"`, always provides voice samples, `bos_token_id=151643`
  - Only supports standard (1.5B/7B) models, not the streaming 0.5B
- **FushionHub VibeVoice fork:** https://github.com/FushionHub/VibeVoice
  - Community fork with streaming model support and additional voices
  - Install with `--no-deps` to avoid pulling unnecessary dependencies
- **Official RVC:** https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
  - `infer/lib/infer_pack/models.py` — ground truth for model architecture
  - `infer/lib/infer_pack/modules.py` — WN, Flip, ResidualCouplingLayer
  - `infer/modules/vc/pipeline.py` — inference pipeline reference
- **VITS original:** https://github.com/jaywalnut310/vits
  - Foundation architecture for RVC synthesizer

---

## Dependency Matrix

| Feature | Required Packages | Auto-Downloads |
|---------|------------------|----------------|
| LLM Chat | `llama-cpp-python` | None (GGUF models manual) |
| Kokoro TTS | `kokoro-onnx`, `onnxruntime` | Kokoro model + voices (~310MB) |
| VibeVoice TTS | `vibevoice`, `diffusers`, `soundfile` + `vv_deps/` (auto-installed) | VibeVoice model (~5.4GB), Qwen2.5 tokenizer (~100MB) |
| RVC | `faiss-cpu`, `transformers`, `safetensors`, `soundfile`, `requests` | content-vec (~400MB), rmvpe.pt (~180MB) |
| RVC (optional F0) | `praat-parselmouth`, `pyworld`, `torchfcpe` | None |
| Core (always present) | `torch`, `numpy`, `scipy`, `aiohttp` | N/A (from ComfyUI) |

**Not required:** fairseq, librosa, numba, monotonic-alignment-search
