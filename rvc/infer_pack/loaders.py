"""
HuBERT model loader — uses transformers.HubertModel, no fairseq.
Adapted from https://github.com/diodiogod/TTS-Audio-Suite (MIT)
"""

import json
import os

import torch
import torch.nn as nn
from transformers import HubertConfig, HubertModel


class HubertModelWithFinalProj(HubertModel):
    """HuBERT with an extra linear projection used by RVC v1 models."""

    def __init__(self, config: HubertConfig):
        super().__init__(config)
        self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)

    @staticmethod
    def from_safetensors(path: str, device: str = "cpu"):
        """Load from a .safetensors file (RVC-native or transformers format)."""
        from safetensors import safe_open
        from safetensors.torch import load_file

        assert path.endswith(".safetensors"), f"{path} must end with .safetensors"

        with safe_open(path, framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            state_dict = {k: f.get_tensor(k) for k in f.keys()}

        if "config" in metadata:
            # RVC-native format: config embedded in metadata
            cfg = HubertConfig.from_dict(json.loads(metadata["config"]))
            model = HubertModelWithFinalProj(cfg)
            model.load_state_dict(state_dict)
            model.eval()
            return model.to(device)
        else:
            # Transformers format: companion config.json in same directory
            config_path = os.path.join(os.path.dirname(path), "config.json")
            cfg = HubertConfig.from_pretrained(config_path)
            base = HubertModel(cfg)
            base.load_state_dict(state_dict, strict=False)
            base.eval()
            return _TransformersHubertWrapper(base).to(device)

    def extract_features(self, source: torch.Tensor, version: str = "v2", **_):
        """Return hidden-state features (layer 9 for v1, layer 12 for v2)."""
        with torch.no_grad():
            layer = 9 if version == "v1" else 12
            target_dtype = next(self.parameters()).dtype
            out = self(source.to(target_dtype), output_hidden_states=True)
            feats = out["hidden_states"][layer - 1]
            if version == "v1":
                feats = self.final_proj(feats)
        return feats.to(source.dtype)


class _TransformersHubertWrapper:
    """Thin wrapper so plain transformers HuBERT has the same API."""

    def __init__(self, model: HubertModel):
        self._model = model
        self.device = next(model.parameters()).device

    def extract_features(self, source: torch.Tensor, version: str = "v2", **_):
        with torch.no_grad():
            layer = 9 if version == "v1" else 12
            dtype = next(self._model.parameters()).dtype
            out = self._model(source.to(dtype), output_hidden_states=True)
            feats = out.hidden_states[layer - 1]
        return feats.to(source.dtype)

    def to(self, device):
        self._model = self._model.to(device)
        self.device = device
        return self

    def parameters(self):
        return self._model.parameters()

    def eval(self):
        self._model.eval()
        return self
