from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from ..models import VisionBackboneWrapper, load_vision_backbone

SUPPORTED_HOOK_POINTS = ("mlp_act", "residual", "attn_out")


@dataclass
class ArchitectureSpec:
    """Dynamically verified vision encoder specification (never hardcoded)."""

    model_source: str
    model_class: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    image_size: int
    patch_size: int
    grid_hw: Tuple[int, int]
    num_patches: int
    num_tokens_observed: int
    has_cls_token: bool
    trainable_params: int
    total_params: int
    dtype: str
    verified_hooks: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerifiedSiglipBackbone:
    backbone: VisionBackboneWrapper
    spec: ArchitectureSpec
    encoder_layers: nn.ModuleList
    device: torch.device


def _get_encoder_layers(vision_model: nn.Module) -> nn.ModuleList:
    if hasattr(vision_model, "vision_model") and hasattr(vision_model.vision_model, "encoder"):
        return vision_model.vision_model.encoder.layers
    if hasattr(vision_model, "encoder"):
        return vision_model.encoder.layers
    raise ValueError(f"Unsupported vision model structure: {type(vision_model).__name__}")


def _verify_hook_targets(encoder_layers: nn.ModuleList, hook_points: Sequence[str]) -> List[str]:
    verified: List[str] = []
    for hp in hook_points:
        if hp not in SUPPORTED_HOOK_POINTS:
            raise ValueError(f"Unsupported hook point {hp!r}; expected one of {SUPPORTED_HOOK_POINTS}")
        for idx, layer in enumerate(encoder_layers):
            if hp == "mlp_act":
                if not (hasattr(layer, "mlp") and hasattr(layer.mlp, "activation_fn")):
                    raise RuntimeError(f"Layer {idx} missing mlp.activation_fn")
            elif hp == "attn_out":
                if not hasattr(layer, "self_attn"):
                    raise RuntimeError(f"Layer {idx} missing self_attn")
        verified.append(hp)
    return verified


@torch.no_grad()
def load_and_verify_siglip2(
    model_cfg: Dict[str, Any],
    device: torch.device,
    hook_points: Sequence[str] = ("mlp_act", "residual"),
) -> VerifiedSiglipBackbone:
    """Load SigLIP 2 (or offline local_tiny_siglip), freeze weights, and verify architecture."""
    backbone = load_vision_backbone(model_cfg=model_cfg, device=device)

    backbone.vision_model.eval()
    for p in backbone.vision_model.parameters():
        p.requires_grad_(False)

    trainable_params = sum(p.numel() for p in backbone.vision_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in backbone.vision_model.parameters())
    if trainable_params != 0:
        raise RuntimeError(f"Model is not frozen: trainable_params={trainable_params}")

    encoder_layers = _get_encoder_layers(backbone.vision_model)
    num_layers = len(encoder_layers)
    verified_hooks = _verify_hook_targets(encoder_layers, hook_points)

    cfg = getattr(backbone.vision_model, "config", None)
    v_cfg = getattr(cfg, "vision_config", cfg) if cfg is not None else None
    hidden_size = int(getattr(v_cfg, "hidden_size", backbone.hidden_dim))
    intermediate_size = int(
        getattr(v_cfg, "intermediate_size", encoder_layers[0].mlp.fc1.out_features)
    )
    image_size = int(getattr(v_cfg, "image_size", backbone.image_size))
    patch_size = int(getattr(v_cfg, "patch_size", backbone.patch_size))
    grid_h = image_size // patch_size
    grid_w = image_size // patch_size
    expected_patches = grid_h * grid_w

    model_dtype = next(backbone.vision_model.parameters()).dtype
    dummy = torch.zeros((1, 3, image_size, image_size), device=device, dtype=model_dtype)
    out = backbone.vision_model(pixel_values=dummy)
    seq_len = int(out.last_hidden_state.shape[1])
    has_cls_token = seq_len == expected_patches + 1
    if seq_len not in (expected_patches, expected_patches + 1):
        raise RuntimeError(
            f"Unexpected token count {seq_len} for image_size={image_size}, patch_size={patch_size}"
        )

    spec = ArchitectureSpec(
        model_source=backbone.model_source,
        model_class=type(backbone.vision_model).__name__,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        image_size=image_size,
        patch_size=patch_size,
        grid_hw=(grid_h, grid_w),
        num_patches=expected_patches,
        num_tokens_observed=seq_len,
        has_cls_token=has_cls_token,
        trainable_params=trainable_params,
        total_params=total_params,
        dtype=str(model_dtype).replace("torch.", ""),
        verified_hooks=verified_hooks,
    )
    return VerifiedSiglipBackbone(
        backbone=backbone,
        spec=spec,
        encoder_layers=encoder_layers,
        device=device,
    )
