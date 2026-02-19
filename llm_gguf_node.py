import os
import time
from pathlib import Path

import folder_paths
from llama_cpp import Llama

# Register the LLMs folder so ComfyUI scans models/LLM for .gguf files
LLM_DIR = os.path.join(folder_paths.models_dir, "LLM")
os.makedirs(LLM_DIR, exist_ok=True)
folder_paths.add_model_folder_path("LLMs", LLM_DIR)
# Add .gguf to the supported extensions set
folder_paths.folder_names_and_paths["LLMs"][1].add(".gguf")


class LLMGGUFNode:
    """ComfyUI node for text generation using GGUF models via llama.cpp."""

    _model_cache = {}  # class-level cache: {model_path: Llama}

    @classmethod
    def INPUT_TYPES(cls):
        model_list = folder_paths.get_filename_list("LLMs")
        return {
            "required": {
                "model": (model_list, {"tooltip": "Select a .gguf model from ComfyUI/models/LLM"}),
                "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "User prompt"}),
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": "You are a helpful assistant.",
                    "tooltip": "System prompt to set the model's behavior",
                }),
                "max_tokens": ("INT", {
                    "default": 512,
                    "min": 1,
                    "max": 4096,
                    "step": 1,
                    "tooltip": "Maximum number of tokens to generate",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": "Sampling temperature (0 = deterministic, higher = more creative)",
                }),
                "top_p": ("FLOAT", {
                    "default": 0.9,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Top-p (nucleus) sampling",
                }),
                "context_length": ("INT", {
                    "default": 2048,
                    "min": 512,
                    "max": 32768,
                    "step": 256,
                    "tooltip": "Context window size in tokens",
                }),
                "gpu_layers": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 200,
                    "step": 1,
                    "tooltip": "Number of layers to offload to GPU (-1 = all)",
                }),
                "keep_model_loaded": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep model in memory between runs",
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xFFFFFFFF,
                    "tooltip": "Random seed (0 = random)",
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("response",)
    FUNCTION = "generate"
    CATEGORY = "LLM"
    OUTPUT_NODE = False

    def generate(
        self,
        model,
        prompt,
        system_prompt,
        max_tokens,
        temperature,
        top_p,
        context_length,
        gpu_layers,
        keep_model_loaded,
        seed,
    ):
        model_path = folder_paths.get_full_path_or_raise("LLMs", model)
        cache_key = model_path

        # Load or reuse model
        llm = self._model_cache.get(cache_key)
        if llm is None:
            # Evict any previously cached model to free memory
            self._evict_cache()
            print(f"[LLM-Tools] Loading model: {model}")
            llm = Llama(
                model_path=model_path,
                n_ctx=context_length,
                n_gpu_layers=gpu_layers,
                verbose=False,
            )
            self._model_cache[cache_key] = llm
        else:
            # Update context length if changed
            if llm.n_ctx() != context_length:
                self._evict_cache()
                llm = Llama(
                    model_path=model_path,
                    n_ctx=context_length,
                    n_gpu_layers=gpu_layers,
                    verbose=False,
                )
                self._model_cache[cache_key] = llm

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt})

        start = time.perf_counter()
        result = llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed if seed != 0 else None,
        )
        elapsed = time.perf_counter() - start

        response_text = ""
        if result and "choices" in result and len(result["choices"]) > 0:
            response_text = result["choices"][0].get("message", {}).get("content", "")

        tokens_used = result.get("usage", {})
        print(
            f"[LLM-Tools] Generated in {elapsed:.1f}s | "
            f"prompt_tokens={tokens_used.get('prompt_tokens', '?')} "
            f"completion_tokens={tokens_used.get('completion_tokens', '?')}"
        )

        if not keep_model_loaded:
            self._evict_cache()

        return (response_text,)

    @classmethod
    def _evict_cache(cls):
        for key in list(cls._model_cache.keys()):
            del cls._model_cache[key]
        cls._model_cache.clear()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


NODE_CLASS_MAPPINGS = {
    "LLMGGUFNode": LLMGGUFNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LLMGGUFNode": "LLM (GGUF)",
}
