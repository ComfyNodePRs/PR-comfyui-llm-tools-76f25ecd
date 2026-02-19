"""
Server-side API routes for the LLM Chat widget.
Manages model loading and conversation state so the frontend
can send messages without going through ComfyUI's queue.

Inference uses streaming (Server-Sent Events) so the frontend
can display tokens as they arrive and abort mid-generation.
"""

import json
import os
import time
import threading

import folder_paths
from server import PromptServer
from aiohttp import web

# ── lazy model loader ──────────────────────────────────────────────────────
_lock = threading.Lock()
_llm = None
_llm_model_path = None
_llm_ctx = None
_llm_gpu = None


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

    _unload_model()

    from llama_cpp import Llama

    print(f"[LLM-Chat] Loading {model_rel}  ctx={context_length}  gpu={gpu_layers}")
    try:
        _llm = Llama(
            model_path=model_path,
            n_ctx=context_length,
            n_gpu_layers=gpu_layers,
            verbose=True,
        )
    except Exception as exc:
        _llm = None
        print(f"[LLM-Chat] FAILED to load model: {exc}")
        raise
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
    Stream a chat response via Server-Sent Events.
    The frontend can abort the fetch to cancel generation.

    Sends events:
      data: {"token": "..."}        – each generated token
      data: {"done": true, ...}     – final message with stats
      data: {"error": "..."}        – on failure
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

    def _generate():
        """Run in thread — yields (token_text) or raises."""
        with _lock:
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
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                token = delta.get("content")
                if token:
                    yield token

    loop = asyncio.get_event_loop()
    full_text = []
    start = time.perf_counter()
    cancelled = False

    try:
        # We run the blocking generator in a thread but consume it
        # one token at a time so we can detect client disconnect.
        import queue

        q = queue.Queue()
        _DONE = object()
        _error_holder = [None]

        def _producer():
            try:
                for tok in _generate():
                    q.put(tok)
            except Exception as exc:
                _error_holder[0] = exc
            finally:
                q.put(_DONE)

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()

        while True:
            # Non-blocking poll so we can check for client disconnect
            tok = await loop.run_in_executor(None, lambda: q.get(timeout=0.5))
            if tok is _DONE:
                break

            full_text.append(tok)
            sse = f"data: {json.dumps({'token': tok})}\n\n"
            try:
                await resp.write(sse.encode("utf-8"))
            except (ConnectionResetError, ConnectionAbortedError):
                cancelled = True
                break

    except Exception as exc:
        # queue.get timeout just means no token yet — loop again
        # But if the generator raised, _error_holder has it
        if isinstance(exc, queue.Empty):
            pass

    # Drain remaining tokens if we broke out early
    if cancelled:
        # Let the thread finish naturally (it will end when the generator is done)
        print("[LLM-Chat] Client cancelled generation")

    # Check for generator errors
    if not cancelled and _error_holder[0] is not None:
        err_msg = str(_error_holder[0])
        try:
            sse = f"data: {json.dumps({'error': err_msg})}\n\n"
            await resp.write(sse.encode("utf-8"))
        except Exception:
            pass
    elif not cancelled:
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

    await resp.write_eof()
    return resp


@routes.post("/llm_chat/unload")
async def llm_chat_unload(request):
    """Unload the currently loaded model to free VRAM."""
    with _lock:
        _unload_model()
    print("[LLM-Chat] Model unloaded")
    return web.json_response({"status": "unloaded"})
