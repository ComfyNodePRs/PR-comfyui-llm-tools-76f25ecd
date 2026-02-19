"""
Server-side API routes for the LLM Chat widget.
Manages model loading and conversation state so the frontend
can send messages without going through ComfyUI's queue.

Inference uses streaming (Server-Sent Events) so the frontend
can display tokens as they arrive and abort mid-generation.
Uses llama_set_abort_callback for instant mid-computation cancellation.
"""

import ctypes
import json
import os
import time
import threading

import folder_paths
from server import PromptServer
from aiohttp import web

from .llm_utils import resolve_gpu_layers

# ── model state ────────────────────────────────────────────────────────────

_model_lock = threading.Lock()       # protects load/unload/replace
_gen_lock   = threading.Lock()       # held for the entire duration of generation
_llm = None
_llm_model_path = None
_llm_ctx = None
_llm_gpu = None

# Cancel flag: set by stop/unload, checked by abort callback inside llama.cpp
_cancel = threading.Event()

# Keep a reference to the ctypes callback so it isn't garbage-collected
_abort_cb_ref = None


def _install_abort_callback(llm):
    """Install a C-level abort callback that checks _cancel every compute step."""
    global _abort_cb_ref
    try:
        from llama_cpp._ggml import ggml_abort_callback
        from llama_cpp.llama_cpp import llama_set_abort_callback

        @ggml_abort_callback
        def _abort_cb(data):
            if _cancel.is_set():
                print("[LLM-Chat] Abort callback fired — stopping generation")
                return True
            return False

        _abort_cb_ref = _abort_cb  # prevent GC
        ctx = llm.ctx
        llama_set_abort_callback(ctx, _abort_cb, None)
        print(f"[LLM-Chat] Abort callback installed (ctx={ctx})")
    except Exception as exc:
        import traceback
        print(f"[LLM-Chat] Could not install abort callback: {exc}")
        traceback.print_exc()


def _load_model(model_rel, context_length, gpu_layers):
    """Load a model (or reuse the cached one).
    Must be called with _model_lock held.
    When gpu_layers is -1 (auto), estimates how many layers fit in VRAM."""
    global _llm, _llm_model_path, _llm_ctx, _llm_gpu

    model_path = folder_paths.get_full_path_or_raise("LLMs", model_rel)
    actual_gpu_layers = resolve_gpu_layers(model_path, context_length, gpu_layers)

    if (
        _llm is not None
        and _llm_model_path == model_path
        and _llm_ctx == context_length
        and _llm_gpu == actual_gpu_layers
    ):
        return _llm

    _unload_model_inner()

    from llama_cpp import Llama

    print(f"[LLM-Chat] Loading {model_rel}  ctx={context_length}  gpu_layers={actual_gpu_layers}")
    new_llm = None
    try:
        new_llm = Llama(
            model_path=model_path,
            n_ctx=context_length,
            n_gpu_layers=actual_gpu_layers,
            verbose=False,
        )
        _install_abort_callback(new_llm)
    except Exception as exc:
        # Clean up the partially-constructed object before re-raising
        if new_llm is not None:
            try:
                new_llm.close()
            except Exception:
                pass
            del new_llm
        import gc
        gc.collect()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print(f"[LLM-Chat] FAILED to load model: {exc}")
        raise

    _llm = new_llm
    _llm_model_path = model_path
    _llm_ctx = context_length
    _llm_gpu = actual_gpu_layers
    return _llm


def _unload_model_inner():
    """
    Release the current model. Must be called with _model_lock held.
    Does NOT wait for generation to finish — call _unload_model() from
    outside to do that safely.
    """
    global _llm, _llm_model_path, _llm_ctx, _llm_gpu, _abort_cb_ref
    if _llm is None:
        return

    # Remove the abort callback first (prevent dangling pointer)
    try:
        from llama_cpp.llama_cpp import llama_set_abort_callback
        llama_set_abort_callback(_llm.ctx, None, None)
    except Exception:
        pass
    _abort_cb_ref = None

    # Explicitly close the model (frees native CUDA/CPU memory)
    try:
        _llm.close()
    except Exception:
        pass

    del _llm
    _llm = None
    _llm_model_path = None
    _llm_ctx = None
    _llm_gpu = None

    import gc
    gc.collect()
    gc.collect()

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass

    print("[LLM-Chat] Model unloaded")


def _unload_model():
    """
    Signal cancellation, wait for any active generation to finish,
    then unload the model under the model lock.
    """
    _cancel.set()

    # Wait until the generation thread releases _gen_lock (max 10s)
    acquired = _gen_lock.acquire(timeout=10.0)
    try:
        with _model_lock:
            _unload_model_inner()
    finally:
        if acquired:
            _gen_lock.release()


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
    Stream a chat response via Server-Sent Events.

    Sends events:
      data: {"token": "..."}        - each generated token
      data: {"done": true, ...}     - final message with stats
      data: {"error": "..."}        - on failure
      data: {"stopped": true}       - generation was cancelled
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

    # Prepare SSE response
    resp = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    await resp.prepare(request)

    import asyncio
    import queue as queue_mod

    q = queue_mod.Queue()
    _DONE = object()
    _error_holder = [None]

    # Clear any previous cancel signal
    _cancel.clear()

    def _producer():
        """Run blocking generation in a thread, push tokens to queue."""
        # Hold _gen_lock for the entire lifetime of this generation.
        # _unload_model() will block until we release it.
        with _gen_lock:
            try:
                with _model_lock:
                    llm = _load_model(model, context_length, gpu_layers)

                stream = llm.create_chat_completion(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed if seed != 0 else None,
                    stream=True,
                )
                for chunk in stream:
                    if _cancel.is_set():
                        break
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    token = delta.get("content")
                    if token:
                        q.put(token)
            except Exception as exc:
                # Abort callback causes an exception — treat as cancellation
                if _cancel.is_set():
                    pass
                else:
                    _error_holder[0] = exc
            finally:
                q.put(_DONE)

    thread = threading.Thread(target=_producer, daemon=True)
    thread.start()

    loop = asyncio.get_event_loop()
    full_text = []
    start = time.perf_counter()
    cancelled = False

    while True:
        try:
            tok = await loop.run_in_executor(
                None, lambda: q.get(timeout=0.5)
            )
        except queue_mod.Empty:
            if request.transport is None or request.transport.is_closing():
                _cancel.set()
                cancelled = True
                break
            continue

        if tok is _DONE:
            break

        full_text.append(tok)
        sse = f"data: {json.dumps({'token': tok})}\n\n"
        try:
            await resp.write(sse.encode("utf-8"))
        except Exception:
            _cancel.set()
            cancelled = True
            break

    thread.join(timeout=5.0)

    if cancelled or _cancel.is_set():
        print("[LLM-Chat] Generation stopped")
        try:
            sse = f"data: {json.dumps({'stopped': True, 'tokens': len(full_text)})}\n\n"
            await resp.write(sse.encode("utf-8"))
        except Exception:
            pass
    elif _error_holder[0] is not None:
        err_msg = str(_error_holder[0])
        print(f"[LLM-Chat] Generation error: {err_msg}")
        try:
            sse = f"data: {json.dumps({'error': err_msg})}\n\n"
            await resp.write(sse.encode("utf-8"))
        except Exception:
            pass
    else:
        elapsed = time.perf_counter() - start
        done_msg = {
            "done": True,
            "response": "".join(full_text),
            "elapsed": round(elapsed, 2),
            "tokens": len(full_text),
        }
        print(
            f"[LLM-Chat] {elapsed:.1f}s | "
            f"tokens={len(full_text)}"
        )
        try:
            sse = f"data: {json.dumps(done_msg)}\n\n"
            await resp.write(sse.encode("utf-8"))
        except Exception:
            pass

    try:
        await resp.write_eof()
    except Exception:
        pass
    return resp


@routes.post("/llm_chat/stop")
async def llm_chat_stop(request):
    """Signal the current generation to stop immediately."""
    was_set = _cancel.is_set()
    _cancel.set()
    print(f"[LLM-Chat] Stop requested (was_already_set={was_set})")
    return web.json_response({"status": "stopping"})


@routes.post("/llm_chat/unload")
async def llm_chat_unload(request):
    """Stop generation and unload the model to free VRAM."""
    import asyncio
    # Run the blocking unload (which waits for gen_lock) in a thread
    # so we don't block the aiohttp event loop
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _unload_model)
    print("[LLM-Chat] Unload complete")
    return web.json_response({"status": "unloaded"})
