"""
RVC device/dtype config — no fairseq.
Adapted from https://github.com/diodiogod/TTS-Audio-Suite (MIT)
"""

import torch


class Config:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.is_half = self._should_use_half()
        self.n_cpu = 0
        self.gpu_mem = None

        if torch.cuda.is_available():
            try:
                self.gpu_mem = int(
                    torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
                )
            except Exception:
                pass

        # Padding params based on VRAM
        if self.is_half:
            self.x_pad, self.x_query, self.x_center, self.x_max = 3, 10, 60, 64
        else:
            self.x_pad, self.x_query, self.x_center, self.x_max = 1, 6, 38, 41

        if self.gpu_mem is not None and self.gpu_mem <= 4:
            self.x_pad, self.x_query, self.x_center, self.x_max = 1, 5, 30, 32

    def _should_use_half(self) -> bool:
        if not torch.cuda.is_available():
            return False
        name = torch.cuda.get_device_name(0).upper()
        # 16xx and some older GPUs don't support fp16 well
        for prefix in ("16", "75", "P40", "P10", "K80", "K40"):
            if prefix in name:
                return False
        return True


config = Config()
