"""
Shared utilities for LLM tools — GGUF metadata reading, VRAM estimation.
"""

import os
import struct


def get_vram_free_mb():
    """Return free VRAM in MB, or 0 if no GPU."""
    try:
        import torch
        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info()
            return free / (1024 * 1024)
    except Exception:
        pass
    return 0


def read_gguf_layer_count(model_path):
    """
    Read the block_count (layer count) from a GGUF file's metadata.
    Returns 0 if it can't be determined.
    """
    try:
        with open(model_path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                return 0
            _version = struct.unpack("<I", f.read(4))[0]
            _tensor_count = struct.unpack("<Q", f.read(8))[0]
            metadata_kv_count = struct.unpack("<Q", f.read(8))[0]

            for _ in range(metadata_kv_count):
                key_len = struct.unpack("<Q", f.read(8))[0]
                key = f.read(key_len).decode("utf-8", errors="replace")
                vtype = struct.unpack("<I", f.read(4))[0]
                value = _read_gguf_value(f, vtype)

                if key.endswith(".block_count"):
                    return int(value)
    except Exception:
        pass
    return 0


def estimate_gpu_layers(model_path, context_length):
    """
    Estimate how many layers fit in free VRAM.

    Strategy:
      1. Read total layer count from the GGUF metadata.
      2. Divide model file size evenly across layers.
      3. Reserve memory for KV cache and compute overhead.
      4. Return how many layers fit in the remaining free VRAM.
    """
    free_mb = get_vram_free_mb()
    if free_mb <= 0:
        return 0

    file_size_mb = os.path.getsize(model_path) / (1024 * 1024)

    total_layers = read_gguf_layer_count(model_path)
    if total_layers <= 0:
        total_layers = 32  # safe fallback

    # Reserve VRAM for KV cache and compute buffers.
    # Rough estimate: ~0.1 MB per layer per 1024 context tokens for Q4.
    kv_reserve_mb = 200 + (context_length / 1024) * total_layers * 0.1
    available_mb = free_mb - kv_reserve_mb
    if available_mb <= 0:
        return 0

    mb_per_layer = file_size_mb / total_layers
    fit = int(available_mb / mb_per_layer)
    fit = max(0, min(fit, total_layers))

    return fit


def resolve_gpu_layers(model_path, context_length, gpu_layers):
    """
    Resolve gpu_layers value.
    If -1 (auto), estimates how many layers fit in VRAM.
    Otherwise returns the value as-is.
    Prints a log line when auto-calculating.
    """
    if gpu_layers != -1:
        return gpu_layers

    actual = estimate_gpu_layers(model_path, context_length)
    file_mb = os.path.getsize(model_path) / (1024 * 1024)
    free_mb = get_vram_free_mb()
    total_layers = read_gguf_layer_count(model_path) or "?"
    print(
        f"[LLM-Tools] Auto gpu_layers: {actual}/{total_layers} "
        f"(model={file_mb:.0f}MB, VRAM free={free_mb:.0f}MB)"
    )
    return actual


# ── GGUF value reader ──────────────────────────────────────────────────────

def _read_gguf_value(f, vtype):
    """Read a single GGUF metadata value by type."""
    if vtype == 0:      # UINT8
        return struct.unpack("<B", f.read(1))[0]
    elif vtype == 1:    # INT8
        return struct.unpack("<b", f.read(1))[0]
    elif vtype == 2:    # UINT16
        return struct.unpack("<H", f.read(2))[0]
    elif vtype == 3:    # INT16
        return struct.unpack("<h", f.read(2))[0]
    elif vtype == 4:    # UINT32
        return struct.unpack("<I", f.read(4))[0]
    elif vtype == 5:    # INT32
        return struct.unpack("<i", f.read(4))[0]
    elif vtype == 6:    # FLOAT32
        return struct.unpack("<f", f.read(4))[0]
    elif vtype == 7:    # BOOL
        return struct.unpack("<B", f.read(1))[0] != 0
    elif vtype == 8:    # STRING
        slen = struct.unpack("<Q", f.read(8))[0]
        return f.read(slen).decode("utf-8", errors="replace")
    elif vtype == 9:    # ARRAY
        atype = struct.unpack("<I", f.read(4))[0]
        alen = struct.unpack("<Q", f.read(8))[0]
        return [_read_gguf_value(f, atype) for _ in range(alen)]
    elif vtype == 10:   # UINT64
        return struct.unpack("<Q", f.read(8))[0]
    elif vtype == 11:   # INT64
        return struct.unpack("<q", f.read(8))[0]
    elif vtype == 12:   # FLOAT64
        return struct.unpack("<d", f.read(8))[0]
    else:
        raise ValueError(f"Unknown GGUF value type: {vtype}")
