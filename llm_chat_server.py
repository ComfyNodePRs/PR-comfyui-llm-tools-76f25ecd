"""
Server-side API routes for the LLM Chat widget.
Manages model loading and conversation state so the frontend
can send messages without going through ComfyUI's queue.
"""

import json
import os
import time
import threading

import folder_paths
from server import PromptServer
from aiohttp import web

# ── lazy model loader ──────────────────────────────────────────────────────
# We keep exactly one model loaded at a time, protected by a lock so
# concurrent requests don't corrupt state.

_lock = threading.Lock()
_llm = None                 # Llama instance
_llm_model_path = None      # which file is loaded
_llm_ctx = None             # context length it was loaded with
_llm_gpu = None             # gpu_layers it was loaded with


def _load_model(model_rel, context_length, gpu_layers):
    """Load a model (or reuse the cached one)."""
    global _llm, _llm_model_path, _llm_ctx, _llm_gpu

    model_path = folder_paths.get_full_path_or_raise("LLMs", model_rel)

    if (
        _llm is not None
        and _llm_model_path == model_path
        and _llm_ctx == context_length
        and _llm_gpu == gpu_layers
    ):
        return _llm

    # New model or changed params → evict
    _unload_model()

    from llama_cpp import Llama

    print(f"[LLM-Chat] Loading {model_rel}  ctx={context_length}  gpu={gpu_layers}")
    _llm = Llama(
        model_path=model_path,
        n_ctx=context_length,
        n_gpu_layers=gpu_layers,
        verbose=False,
    )
    _llm_model_path = model_path
    _llm_ctx = context_length
    _llm_gpu = gpu_layers
    return _llm


def _unload_model():
    global _llm, _llm_model_path, _llm_ctx, _llm_gpu
    if _llm is not None:
        del _llm
        _llm = None
        _llm_model_path = None
        _llm_ctx = None
        _llm_gpu = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


# ── API routes ─────────────────────────────────────────────────────────────

routes = PromptServer.instance.routes


@routes.get("/llm_chat/models")
async def llm_chat_models(request):
    """Return the list of available .gguf models."""
    models = folder_paths.get_filename_list("LLMs")
    return web.json_response({"models": models})


@routes.post("/llm_chat/send")
async def llm_chat_send(request):
    """
    Send a message and get a response.

    Expected JSON body:
    {
        "model":          "GGUF/dolphin3.0-llama3.2-1b-q4_k_m.gguf",
        "messages":       [ {"role":"system","content":"..."}, {"role":"user","content":"..."} ],
        "max_tokens":     512,
        "temperature":    0.7,
        "top_p":          0.9,
        "context_length": 2048,
        "gpu_layers":     -1,
        "seed":           0
    }
    """
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON"}, status=400)

    model = data.get("model", "")
    messages = data.get("messages", [])
    max_tokens = int(data.get("max_tokens", 512))
    temperature = float(data.get("temperature", 0.7))
    top_p = float(data.get("top_p", 0.9))
    context_length = int(data.get("context_length", 2048))
    gpu_layers = int(data.get("gpu_layers", -1))
    seed = int(data.get("seed", 0))

    if not model:
        return web.json_response({"error": "No model specified"}, status=400)
    if not messages:
        return web.json_response({"error": "No messages provided"}, status=400)

    def _do_inference():
        with _lock:
            llm = _load_model(model, context_length, gpu_layers)
            start = time.perf_counter()
            result = llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed if seed != 0 else None,
            )
            elapsed = time.perf_counter() - start
            return result, elapsed

    # Run in thread to avoid blocking the event loop
    import asyncio
    loop = asyncio.get_event_loop()
    result, elapsed = await loop.run_in_executor(None, _do_inference)

    response_text = ""
    if result and "choices" in result and len(result["choices"]) > 0:
        response_text = result["choices"][0].get("message", {}).get("content", "")

    usage = result.get("usage", {})
    print(
        f"[LLM-Chat] {elapsed:.1f}s | "
        f"prompt={usage.get('prompt_tokens','?')} "
        f"completion={usage.get('completion_tokens','?')}"
    )

    return web.json_response({
        "response": response_text,
        "usage": usage,
        "elapsed": round(elapsed, 2),
    })


@routes.post("/llm_chat/unload")
async def llm_chat_unload(request):
    """Unload the currently loaded model to free VRAM."""
    with _lock:
        _unload_model()
    print("[LLM-Chat] Model unloaded")
    return web.json_response({"status": "unloaded"})
