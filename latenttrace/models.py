from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, SiglipVisionConfig, SiglipVisionModel


class SimpleImageProcessor:
    """Lightweight offline image preprocessor matching SigLIP normalization."""

    def __init__(self, image_size: int = 64):
        self.image_size = image_size

    def __call__(self, images: Sequence[Image.Image], return_tensors: str = "pt") -> Dict[str, torch.Tensor]:
        del return_tensors
        tensors: List[torch.Tensor] = []
        for img in images:
            resized = img.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            arr = (arr - 0.5) / 0.5
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        return {"pixel_values": torch.stack(tensors, dim=0)}


class VisionBackboneWrapper(nn.Module):
    """Frozen vision backbone extracting unpooled spatial patch tokens or pooled embeddings."""

    def __init__(
        self,
        vision_model: nn.Module,
        processor: Any,
        model_source: str,
        hidden_dim: int,
        image_size: int,
        patch_size: int,
    ):
        super().__init__()
        self.vision_model = vision_model
        self.processor = processor
        self.model_source = model_source
        self.hidden_dim = hidden_dim
        self.image_size = image_size
        self.patch_size = patch_size
        for p in self.vision_model.parameters():
            p.requires_grad_(False)
        self.vision_model.eval()

    @torch.no_grad()
    def extract(
        self,
        images: Sequence[Image.Image],
        layer_index: int = 9,
        extract_mode: str = "patches",
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Extract patch embeddings `(B, N_patches, D)` or pooled `(B, 1, D)` and grid `(H_p, W_p)`."""
        inputs = self.processor(images=list(images), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=next(self.vision_model.parameters()).dtype)
        outputs = self.vision_model(pixel_values=pixel_values, output_hidden_states=True)

        if extract_mode == "pooled":
            if getattr(outputs, "pooler_output", None) is not None:
                feats = outputs.pooler_output.unsqueeze(1)
            else:
                feats = outputs.last_hidden_state.mean(dim=1, keepdim=True)
            return feats, (1, 1)

        hidden_states = outputs.hidden_states
        if hidden_states is None:
            tokens = outputs.last_hidden_state
        else:
            idx = layer_index if layer_index >= 0 else len(hidden_states) + layer_index
            idx = max(0, min(idx, len(hidden_states) - 1))
            tokens = hidden_states[idx]

        n_tokens = tokens.size(1)
        side = int(math.isqrt(n_tokens))
        if side * side != n_tokens:
            # Drop leading CLS token if present (e.g., CLIP ViT models)
            tokens = tokens[:, 1:, :]
            n_tokens = tokens.size(1)
            side = int(math.isqrt(n_tokens))
        return tokens, (side, side)


def load_vision_backbone(model_cfg: Dict[str, Any], device: torch.device) -> VisionBackboneWrapper:
    """Load frozen SigLIP / SigLIP2 vision model, or build a tiny local SigLIP for offline testing."""
    model_name = str(model_cfg.get("model_name", "google/siglip2-base-patch16-224"))
    load_mode = str(model_cfg.get("load_mode", "auto"))
    allow_download = load_mode in {"download", "auto"} and bool(model_cfg.get("allow_hf_download", True))
    local_only = load_mode == "local_only" or not allow_download
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    if load_mode != "local_tiny":
        try:
            processor = AutoImageProcessor.from_pretrained(model_name, local_files_only=local_only)
            loaded = AutoModel.from_pretrained(
                model_name,
                torch_dtype=dtype,
                local_files_only=local_only,
            )
            vision_model = loaded.vision_model if hasattr(loaded, "vision_model") else loaded
            vision_model.to(device=device, dtype=dtype)
            cfg = vision_model.config
            image_size = int(getattr(cfg, "image_size", model_cfg.get("image_size", 224)))
            patch_size = int(getattr(cfg, "patch_size", model_cfg.get("patch_size", 16)))
            hidden_dim = int(getattr(cfg, "hidden_size", 768))
            return VisionBackboneWrapper(
                vision_model=vision_model,
                processor=processor,
                model_source=f"hf:{model_name}",
                hidden_dim=hidden_dim,
                image_size=image_size,
                patch_size=patch_size,
            )
        except Exception as exc:
            print(f"[warn] Falling back to local_tiny_siglip because '{model_name}' failed: {exc}")

    hidden_dim = int(model_cfg.get("local_hidden_dim", 128))
    image_size = int(model_cfg.get("local_image_size", 64))
    patch_size = int(model_cfg.get("patch_size", 16))
    num_layers = int(model_cfg.get("local_num_layers", 3))
    cfg = SiglipVisionConfig(
        hidden_size=hidden_dim,
        intermediate_size=hidden_dim * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        image_size=image_size,
        patch_size=patch_size,
    )
    vision_model = SiglipVisionModel(cfg).to(device=device, dtype=dtype)
    processor = SimpleImageProcessor(image_size=image_size)
    return VisionBackboneWrapper(
        vision_model=vision_model,
        processor=processor,
        model_source="local_tiny_siglip",
        hidden_dim=hidden_dim,
        image_size=image_size,
        patch_size=patch_size,
    )
