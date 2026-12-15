"""Decoupled, training-free SigLIP 2 to PaliGemma integration."""

from __future__ import annotations

import json
import inspect
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from .model import VerifiedSiglipBackbone, load_and_verify_siglip2
from .steered_encoder import SteeredSigLIP2Encoder


@dataclass
class CompatibilityReport:
    compatible: bool
    encoder_hidden_size: int
    projector_input_size: int
    encoder_patch_count: int
    expected_patch_count: int
    encoder_dtype: str
    projector_dtype: str
    encoder_device: str
    projector_device: str
    projector_output_size: int = 0
    language_model_embedding_size: int = 0
    errors: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelCompatibilityError(RuntimeError):
    def __init__(self, report: CompatibilityReport):
        self.report = report
        super().__init__("Model compatibility validation failed: " + "; ".join(report.errors or ["unknown error"]))


def _first_parameter(module: nn.Module) -> torch.Tensor:
    try:
        return next(module.parameters())
    except StopIteration:
        return torch.empty((), dtype=torch.float32)


def _find(model: Any, *names: str) -> Any:
    for name in names:
        value = model
        try:
            for part in name.split("."):
                value = getattr(value, part)
            return value
        except AttributeError:
            continue
    return None


class SteeredSigLIP2PaliGemma:
    """Frozen projector/language-model bridge with four explicit vision modes."""

    def __init__(self, paligemma_model: nn.Module, processor: Any,
                 siglip2_encoder: SteeredSigLIP2Encoder,
                 steering_config: Mapping[str, Any] | None = None):
        self.model = paligemma_model
        self.processor = processor
        self.encoder = siglip2_encoder
        self.steering_config = dict(steering_config or {})
        self.projector = _find(paligemma_model, "multi_modal_projector", "model.multi_modal_projector")
        self.language_model = _find(paligemma_model, "language_model", "model.language_model", "model")
        if self.projector is None or self.language_model is None:
            raise ValueError("Could not locate PaliGemma multi_modal_projector and language_model")
        self.projector.eval().requires_grad_(False)
        self.language_model.eval().requires_grad_(False)
        self.encoder.backbone.backbone.vision_model.eval()
        for parameter in self.encoder.backbone.backbone.vision_model.parameters():
            parameter.requires_grad_(False)
        self.last_compatibility_report: CompatibilityReport | None = None

    @classmethod
    def from_pretrained(cls, paligemma_checkpoint: str, siglip2_checkpoint: str,
                        steering_config: Mapping[str, Any] | None = None,
                        device: str | torch.device = "auto", dtype: torch.dtype | None = None,
                        revision: str | None = None, **kwargs: Any) -> "SteeredSigLIP2PaliGemma":
        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
        dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
        actual_dtype = dtype or (torch.float16 if dev.type == "cuda" else torch.float32)
        load_kwargs = {"torch_dtype": actual_dtype}
        if revision is not None:
            load_kwargs["revision"] = revision
        load_kwargs.update(kwargs)
        model = PaliGemmaForConditionalGeneration.from_pretrained(paligemma_checkpoint, **load_kwargs).to(dev)
        processor = AutoProcessor.from_pretrained(paligemma_checkpoint, revision=revision) if revision else AutoProcessor.from_pretrained(paligemma_checkpoint)
        verified = load_and_verify_siglip2({"model_name": siglip2_checkpoint, "load_mode": "auto", "allow_hf_download": True}, dev)
        return cls(model, processor, SteeredSigLIP2Encoder(verified, steering_config), steering_config)

    def _projector_input_size(self) -> int:
        cfg = getattr(self.projector, "config", None)
        for name in ("input_size", "in_features", "hidden_size"):
            if cfg is not None and getattr(cfg, name, None) is not None:
                return int(getattr(cfg, name))
        for module in self.projector.modules():
            if isinstance(module, nn.Linear):
                return int(module.in_features)
        raise ValueError("Cannot determine multimodal projector input size")

    def _projector_output_size(self) -> int:
        for module in reversed(list(self.projector.modules())):
            if isinstance(module, nn.Linear):
                return int(module.out_features)
        raise ValueError("Cannot determine multimodal projector output size")

    def _lm_embedding_size(self) -> int:
        embedding = self.language_model.get_input_embeddings()
        return int(embedding.embedding_dim)

    def validate_compatibility(self, patches: torch.Tensor, expected_patch_count: int) -> CompatibilityReport:
        proj_param = _first_parameter(self.projector)
        proj_in = self._projector_input_size()
        proj_out = self._projector_output_size()
        lm_dim = self._lm_embedding_size()
        errors: list[str] = []
        if patches.ndim != 3:
            errors.append(f"encoder patches must be rank 3 (B,P,D), got rank {patches.ndim}")
        enc_dim = int(patches.shape[-1]) if patches.ndim else 0
        patch_count = int(patches.shape[1]) if patches.ndim >= 2 else 0
        if enc_dim != proj_in:
            errors.append(f"hidden-size mismatch: encoder D={enc_dim}, projector input={proj_in}")
        if patch_count != int(expected_patch_count):
            errors.append(f"patch-token mismatch: encoder P={patch_count}, expected image-token positions={expected_patch_count}")
        if patches.dtype != proj_param.dtype:
            errors.append(f"dtype mismatch: encoder={patches.dtype}, projector={proj_param.dtype}")
        if patches.device != proj_param.device:
            errors.append(f"device mismatch: encoder={patches.device}, projector={proj_param.device}")
        if proj_out != lm_dim:
            errors.append(f"projector/LM mismatch: projector output={proj_out}, LM embedding={lm_dim}")
        report = CompatibilityReport(not errors, enc_dim, proj_in, patch_count, int(expected_patch_count),
                                     str(patches.dtype), str(proj_param.dtype), str(patches.device),
                                     str(proj_param.device), proj_out, lm_dim, errors)
        self.last_compatibility_report = report
        if errors:
            raise ModelCompatibilityError(report)
        return report

    def _image_token_id(self) -> int:
        config = getattr(self.model, "config", None)
        for obj in (config, getattr(config, "text_config", None)):
            if obj is not None:
                for name in ("image_token_index", "image_token_id"):
                    token_id = getattr(obj, name, None)
                    if token_id is not None:
                        return int(token_id)
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None:
            token_id = tokenizer.convert_tokens_to_ids("<image>")
            if token_id is not None and token_id >= 0:
                return int(token_id)
        raise ValueError("Could not determine PaliGemma image_token_index from model config or tokenizer")

    @staticmethod
    def _image_prompts(prompts: Sequence[str]) -> list[str]:
        return [prompt if prompt.lstrip().startswith("<image>") else f"<image>{prompt}" for prompt in prompts]

    def _token_inputs(self, images: Sequence[Any], prompts: Sequence[str]) -> dict[str, torch.Tensor]:
        inputs = self.processor(text=self._image_prompts(prompts), images=list(images), return_tensors="pt", padding=True)
        return {k: v for k, v in inputs.items() if torch.is_tensor(v) and k != "pixel_values"}

    def _merge_embeddings(self, patches: torch.Tensor, images: Sequence[Any], prompts: Sequence[str]) -> tuple[dict[str, torch.Tensor], CompatibilityReport]:
        inputs, projected, report, positions = self._project_image_patches(patches, images, prompts)
        embed_layer = self.language_model.get_input_embeddings()
        embeds = embed_layer(inputs["input_ids"])
        mask = positions.to(projected.device)
        embeds = embeds.clone()
        embeds[mask] = projected.reshape(-1, projected.shape[-1])
        inputs["inputs_embeds"] = embeds
        inputs.pop("input_ids", None)
        return inputs, report

    def _project_image_patches(self, patches: torch.Tensor, images: Sequence[Any], prompts: Sequence[str]):
        inputs = self._token_inputs(images, prompts)
        if "input_ids" not in inputs:
            raise ValueError("Processor did not return input_ids")
        image_id = self._image_token_id()
        positions = inputs["input_ids"].eq(image_id)
        counts = positions.sum(dim=1)
        if not torch.all(counts == counts[0]):
            raise ModelCompatibilityError(CompatibilityReport(False, int(patches.shape[-1]), self._projector_input_size(), int(patches.shape[1]), int(counts.max()), str(patches.dtype), str(_first_parameter(self.projector).dtype), str(patches.device), str(_first_parameter(self.projector).device), errors=["image-token positions differ between batch elements"]))
        expected = int(counts[0])
        report = self.validate_compatibility(patches, expected)
        projected = self.projector(patches)
        if isinstance(projected, tuple):
            projected = projected[0]
        mask = positions.to(projected.device)
        if int(mask.sum()) != int(projected.shape[0] * projected.shape[1]):
            raise ValueError("Invalid image-token positions: count does not equal projected patch tokens")
        inputs = {k: v.to(projected.device) for k, v in inputs.items()}
        return inputs, projected, report, mask

    def _custom_generation_inputs(self, patches: torch.Tensor, images: Sequence[Any], prompts: Sequence[str]):
        """Prepare precomputed image features for the outer PaliGemma generator.

        Newer Transformers versions expose ``mm_encoder_outputs`` and keep the
        features through generation/cache updates. Older compatible versions
        may explicitly accept ``inputs_embeds`` instead. Neither path is
        selected based only on a version string: the installed model's forward
        signature is the source of truth.
        """
        inputs, projected, report, _ = self._project_image_patches(patches, images, prompts)
        try:
            parameters = inspect.signature(self.model.forward).parameters
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Cannot inspect PaliGemma forward(); cannot safely inject precomputed SigLIP2 features") from exc

        if "mm_encoder_outputs" in parameters:
            try:
                from transformers.modeling_outputs import BaseModelOutputWithPooling
            except ImportError as exc:
                raise RuntimeError("This Transformers build advertises mm_encoder_outputs but lacks BaseModelOutputWithPooling") from exc
            image_output = BaseModelOutputWithPooling(
                last_hidden_state=projected,
                pooler_output=projected,
            )
            inputs["mm_encoder_outputs"] = {"image": image_output}
            return inputs, report

        if "inputs_embeds" in parameters:
            embed_layer = self.language_model.get_input_embeddings()
            embeds = embed_layer(inputs["input_ids"])
            positions = inputs["input_ids"].eq(self._image_token_id())
            embeds = embeds.clone()
            embeds[positions] = projected.reshape(-1, projected.shape[-1])
            inputs["inputs_embeds"] = embeds
            inputs.pop("input_ids", None)
            return inputs, report

        raise RuntimeError(
            "Installed PaliGemma does not expose a supported precomputed-feature generation API: "
            "its forward() has neither mm_encoder_outputs nor inputs_embeds. "
            "Upgrade Transformers to a PaliGemma build supporting mm_encoder_outputs."
        )

    @torch.inference_mode()
    def forward(self, images: Sequence[Any], prompts: Sequence[str] | str, mode: str = "steered",
                target_neurons: Sequence[tuple[int, int]] | None = None,
                steering_alpha: float = 2.0, patch_masks: torch.Tensor | None = None) -> dict[str, Any]:
        if isinstance(prompts, str):
            prompts = [prompts] * len(images)
        if len(prompts) != len(images):
            raise ValueError("images and prompts must have the same batch size")
        if mode == "original":
            inputs = self.processor(text=list(prompts), images=list(images), return_tensors="pt", padding=True)
            device = _first_parameter(self.model).device
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            return {"inputs": inputs, "mode": mode, "vision_source": "original"}
        if mode not in {"siglip2", "steered", "control"}:
            raise ValueError("mode must be original, siglip2, steered, or control")
        enc_mode = "clean" if mode == "siglip2" else mode
        cfg = dict(self.steering_config)
        self.encoder.steering_config.update(cfg)
        if mode in {"steered", "control"} and target_neurons is None:
            raise ValueError(f"{mode} mode requires an explicit neuron list")
        effective_targets = target_neurons
        if mode == "control":
            import random
            target = list(target_neurons or [])
            counts = {}
            for layer, _ in target: counts[layer] = counts.get(layer, 0) + 1
            excluded = set(target); rng = random.Random(int(cfg.get("seed", 0)))
            effective_targets = []
            for layer, count in counts.items():
                width = int(self.encoder.backbone.encoder_layers[layer].mlp.fc1.out_features)
                candidates = [(layer, n) for n in range(width) if (layer, n) not in excluded]
                rng.shuffle(candidates)
                if len(candidates) < count: raise ValueError(f"Not enough non-target neurons in layer {layer}")
                effective_targets.extend(candidates[:count])
            effective_targets.sort(key=lambda x: target.index(x) if x in target else (x[0], x[1]))
        result = self.encoder.forward(images, target_neurons=effective_targets, steering_alpha=steering_alpha, patch_masks=patch_masks, mode=enc_mode)
        result["metadata"]["target_neurons"] = target_neurons if mode == "control" else effective_targets
        result["metadata"]["selected_neurons"] = effective_targets if mode != "siglip2" else []
        result["metadata"]["control_is_disjoint"] = mode != "control" or not (set(effective_targets) & set(target_neurons or []))
        merged, report = self._merge_embeddings(result["steered_patches"], images, prompts)
        output = self.language_model(**merged)
        return {"outputs": output, "encoder": result, "compatibility": report, "mode": mode, "vision_source": "custom_siglip2"}

    @torch.inference_mode()
    def generate(self, images: Sequence[Any], prompts: Sequence[str] | str, mode: str = "steered",
                 generation_config: Mapping[str, Any] | None = None,
                 steering_config: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        generation_config = dict(generation_config or {})
        if steering_config is not None:
            self.encoder.steering_config.update(dict(steering_config))
        if mode == "original":
            prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)
            inputs = self.processor(text=self._image_prompts(prompt_list), images=list(images), return_tensors="pt", padding=True)
            device = _first_parameter(self.model).device
            inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            ids = self.model.generate(**inputs, **generation_config)
            tokenizer = getattr(self.processor, "tokenizer", None)
            return {"mode": mode, "sequences": ids, "texts": tokenizer.batch_decode(ids, skip_special_tokens=True) if tokenizer else []}
        result = self.forward(images, prompts, mode=mode, **kwargs)
        enc_result = result["encoder"]
        prompt_list = [prompts] * len(images) if isinstance(prompts, str) else list(prompts)
        gen_inputs, report = self._custom_generation_inputs(enc_result["steered_patches"], images, prompt_list)
        result["compatibility"] = report
        generate = getattr(self.model, "generate", None)
        if generate is None:
            raise RuntimeError("Installed PaliGemma conditional-generation model does not expose generate()")
        ids = generate(**gen_inputs, **generation_config)
        tokenizer = getattr(self.processor, "tokenizer", None)
        result["sequences"] = ids
        result["texts"] = tokenizer.batch_decode(ids, skip_special_tokens=True) if tokenizer else []
        return result

