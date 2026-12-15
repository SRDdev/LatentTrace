"""Inference-only SigLIP 2 steering built on the verified triplet backbone."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .model import VerifiedSiglipBackbone


class SteeredSigLIP2Encoder:
    """Run a frozen :class:`VerifiedSiglipBackbone` with optional MLP interventions.

    ``target_neurons`` contains ``(layer, neuron)`` pairs.  If it is omitted,
    ``top_k`` is selected from the clean MLP activations.  A reference tensor
    may be supplied in ``steering_config['reference_activations']`` (mapping
    layer number to ``(B, S, D)``); otherwise the selected current activation
    is amplified, which is the useful single-image inference form of the
    repository's ``h + (alpha-1)(h_edit-h_orig)`` intervention.
    """

    def __init__(self, backbone: VerifiedSiglipBackbone, steering_config: Mapping[str, Any] | None = None):
        self.backbone = backbone
        self.steering_config = dict(steering_config or {})
        self.backbone.backbone.vision_model.eval()
        for parameter in self.backbone.backbone.vision_model.parameters():
            parameter.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return self.backbone.device

    def _validate_targets(self, targets: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        layers = self.backbone.encoder_layers
        for layer, neuron in targets:
            layer, neuron = int(layer), int(neuron)
            if not 0 <= layer < len(layers):
                raise ValueError(f"Invalid steering layer {layer}; expected [0, {len(layers)})")
            width = int(layers[layer].mlp.fc1.out_features)
            if not 0 <= neuron < width:
                raise ValueError(f"Invalid steering neuron {neuron} at layer {layer}; expected [0, {width})")
            out.append((layer, neuron))
        return out

    @staticmethod
    def _patch_mask(mask: torch.Tensor | None, batch: int, tokens: int, device: torch.device) -> torch.Tensor | None:
        if mask is None:
            return None
        mask = torch.as_tensor(mask, device=device, dtype=torch.bool)
        if mask.ndim == 1:
            if mask.shape[0] != tokens:
                raise ValueError(f"patch_masks has {mask.shape[0]} patches; expected {tokens}")
            mask = mask.unsqueeze(0).expand(batch, -1)
        elif mask.ndim == 2 and tuple(mask.shape) == (batch, tokens):
            pass
        else:
            raise ValueError(f"patch_masks must have shape ({tokens},) or ({batch}, {tokens}), got {tuple(mask.shape)}")
        return mask

    def _targets_from_clean(self, clean: dict[int, torch.Tensor], target_neurons: Any, top_k: int, seed: int | None) -> list[tuple[int, int]]:
        if target_neurons is not None:
            return self._validate_targets([(int(x[0]), int(x[1])) for x in target_neurons])
        candidates: list[tuple[float, int, int]] = []
        for layer, value in clean.items():
            score = value.detach().float().abs().mean(dim=(0, 1))
            candidates.extend((float(score[n]), layer, n) for n in range(score.numel()))
        k = min(max(0, int(top_k)), len(candidates))
        if self.steering_config.get("random_k", False):
            generator = torch.Generator(device="cpu")
            if seed is not None:
                generator.manual_seed(int(seed))
            chosen = torch.randperm(len(candidates), generator=generator)[:k].tolist()
            return self._validate_targets([(candidates[i][1], candidates[i][2]) for i in chosen])
        candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
        return self._validate_targets([(x[1], x[2]) for x in candidates[:k]])

    def forward(self, images: Any, target_neurons: Sequence[tuple[int, int]] | None = None,
                steering_alpha: float = 1.0, patch_masks: torch.Tensor | None = None,
                mode: str = "steered") -> dict[str, Any]:
        if mode not in {"clean", "steered", "control"}:
            raise ValueError("mode must be 'clean', 'steered', or 'control'")
        alpha = float(steering_alpha)
        if not torch.isfinite(torch.tensor(alpha)) or alpha < 0:
            raise ValueError(f"steering_alpha must be finite and non-negative, got {steering_alpha}")
        processor_inputs = images if isinstance(images, Mapping) else self.backbone.backbone.processor(images=list(images), return_tensors="pt")
        if "pixel_values" not in processor_inputs:
            raise ValueError("images/processor output must contain pixel_values")
        pixel_values = processor_inputs["pixel_values"].to(self.device, dtype=next(self.backbone.backbone.vision_model.parameters()).dtype)
        batch = int(pixel_values.shape[0])
        clean_caps: dict[int, torch.Tensor] = {}
        handles = []
        for layer_idx, layer in enumerate(self.backbone.encoder_layers):
            def capture(_module, _inputs, output, li=layer_idx):
                clean_caps[li] = (output[0] if isinstance(output, tuple) else output).detach()
            handles.append(layer.mlp.activation_fn.register_forward_hook(capture))
        with torch.inference_mode():
            clean_out = self.backbone.backbone.vision_model(pixel_values=pixel_values)
        for handle in handles:
            handle.remove()
        clean_tokens = clean_out.last_hidden_state
        expected = self.backbone.spec.num_patches
        if clean_tokens.shape[1] == expected + 1:
            clean_tokens = clean_tokens[:, 1:, :]
        if clean_tokens.ndim != 3 or clean_tokens.shape[1] != expected:
            raise ValueError(f"Vision output must be (B, {expected}, D), got {tuple(clean_tokens.shape)}")
        if mode == "clean":
            steered = clean_tokens.detach()
            selected: list[tuple[int, int]] = []
        else:
            cfg = self.steering_config
            if target_neurons is None:
                raise ValueError("Fixed target_neurons are required; dynamic per-image selection is disabled")
            selected = self._validate_targets([(int(x[0]), int(x[1])) for x in target_neurons])
            selected_by_layer: dict[int, list[int]] = {}
            for layer, neuron in selected:
                selected_by_layer.setdefault(layer, []).append(neuron)
            activation_tokens = int(clean_caps[next(iter(clean_caps))].shape[1])
            mask = None
            if patch_masks is not None:
                raw_mask = torch.as_tensor(patch_masks, device=self.device, dtype=torch.bool)
                if raw_mask.ndim == 1 and raw_mask.shape[0] == expected:
                    raw_mask = raw_mask.unsqueeze(0).expand(batch, -1)
                elif raw_mask.ndim == 2 and tuple(raw_mask.shape) == (batch, expected):
                    pass
                else:
                    raise ValueError(f"patch_masks must have shape ({expected},) or ({batch}, {expected}), got {tuple(raw_mask.shape)}")
                if activation_tokens == expected + 1:
                    mask = torch.cat([torch.zeros((batch, 1), dtype=torch.bool, device=self.device), raw_mask], dim=1)
                elif activation_tokens == expected:
                    mask = raw_mask
                else:
                    raise ValueError(f"Cannot align patch mask with activation sequence length {activation_tokens}")
            references = cfg.get("reference_activations", {})
            intervention_handles = []
            for layer_idx, neurons in selected_by_layer.items():
                indices = torch.tensor(neurons, dtype=torch.long, device=self.device)
                reference = (references.get(layer_idx, references.get(str(layer_idx)))
                             if isinstance(references, Mapping) else None)
                if reference is not None:
                    reference = torch.as_tensor(reference, device=self.device, dtype=clean_caps[layer_idx].dtype)
                    if tuple(reference.shape) != tuple(clean_caps[layer_idx].shape):
                        raise ValueError(f"reference_activations[{layer_idx}] shape {tuple(reference.shape)} does not match {tuple(clean_caps[layer_idx].shape)}")
                def intervene(_module, _inputs, output, li=layer_idx, idx=indices, ref=reference, m=mask):
                    current = output[0] if isinstance(output, tuple) else output
                    if current.ndim != 3 or current.shape[0] != batch:
                        raise ValueError("Unexpected MLP activation shape during steering")
                    result = current.clone()
                    selected_current = current.index_select(2, idx)
                    # This experiment is direct activation amplification: h' = alpha*h.
                    if ref is not None:
                        raise ValueError("reference_activations are incompatible with direct amplification")
                    edited = alpha * selected_current
                    if m is not None:
                        edited = torch.where(m.unsqueeze(-1), edited, selected_current)
                    result.index_copy_(2, idx, edited)
                    return result
                intervention_handles.append(self.backbone.encoder_layers[layer_idx].mlp.activation_fn.register_forward_hook(intervene))
            with torch.inference_mode():
                steered_out = self.backbone.backbone.vision_model(pixel_values=pixel_values)
            for handle in intervention_handles:
                handle.remove()
            steered = steered_out.last_hidden_state
            if steered.shape[1] == expected + 1:
                steered = steered[:, 1:, :]
            steered = steered.detach()
        return {"clean_patches": clean_tokens.detach(), "steered_patches": steered,
                "metadata": {"num_patches": int(steered.shape[1]), "hidden_size": int(steered.shape[2]),
                             "steering_applied": bool(mode != "clean" and selected), "selected_neurons": selected,
                             "num_neurons_modified": sum(len(v) for v in selected_by_layer.values()) if mode != "clean" else 0,
                             "steering_alpha": alpha, "clean_feature_norm": float(clean_tokens.norm().item()),
                             "steered_feature_norm": float(steered.norm().item()),
                             "relative_feature_change": float((steered-clean_tokens).norm().item() / max(clean_tokens.norm().item(), 1e-12)),
                             "mode": mode}}
