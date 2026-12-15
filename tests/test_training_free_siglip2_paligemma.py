"""Offline tests for the training-free SigLIP 2/PaliGemma bridge."""

import types

import pytest
import torch
import torch.nn as nn
from PIL import Image

from latenttrace.triplets.model import load_and_verify_siglip2
from latenttrace.triplets.paligemma_bridge import ModelCompatibilityError, SteeredSigLIP2PaliGemma
from latenttrace.triplets.steered_encoder import SteeredSigLIP2Encoder


def _encoder():
    verified = load_and_verify_siglip2({"model_name": "local_tiny_siglip", "load_mode": "local_tiny",
                                        "allow_hf_download": False, "local_image_size": 8,
                                        "local_hidden_dim": 8, "local_num_layers": 2,
                                        "patch_size": 4, "dtype": "float32"}, torch.device("cpu"), ("mlp_act",))
    return SteeredSigLIP2Encoder(verified, {"top_k": 2, "seed": 7})


def test_encoder_clean_steered_mask_and_no_grad():
    encoder = _encoder()
    image = Image.new("RGB", (8, 8), "white")
    clean = encoder.forward([image], mode="clean")
    steered = encoder.forward([image], target_neurons=[(0, 0)], steering_alpha=2.0,
                               patch_masks=torch.tensor([1, 0, 0, 0]), mode="steered")
    assert clean["clean_patches"].shape == (1, 4, 8)
    assert steered["steered_patches"].shape == (1, 4, 8)
    assert not clean["clean_patches"].requires_grad
    assert all(not p.requires_grad for p in encoder.backbone.backbone.vision_model.parameters())
    assert torch.equal(clean["clean_patches"], steered["clean_patches"])

    with pytest.raises(ValueError):
        encoder.forward([image], target_neurons=[(0, 999)], mode="steered")
    with pytest.raises(ValueError):
        encoder.forward([image], patch_masks=torch.ones(3), mode="steered")


class _Processor:
    def __init__(self):
        self.tokenizer = types.SimpleNamespace(batch_decode=lambda ids, **_: ["ok"] * ids.shape[0])

    def __call__(self, text, images, return_tensors="pt", padding=True):
        del return_tensors, padding
        batch = len(images)
        return {"input_ids": torch.tensor([[99, 99, 99, 99, 3]] * batch),
                "attention_mask": torch.ones(batch, 5, dtype=torch.long),
                "pixel_values": torch.zeros(batch, 3, 8, 8)}


class _LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(120, 6)
        self.head = nn.Linear(6, 120)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, inputs_embeds, attention_mask=None, **_):
        del attention_mask
        return types.SimpleNamespace(logits=self.head(inputs_embeds))

class _BridgeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.multi_modal_projector = nn.Linear(8, 6)
        self.language_model = _LanguageModel()
        self.config = types.SimpleNamespace(image_token_index=99)
        self.vision_tower = _RecordingVisionTower()
        self.custom_generation_kwargs = None

    def forward(self, input_ids=None, attention_mask=None, mm_encoder_outputs=None,
                inputs_embeds=None, pixel_values=None, **_):
        del input_ids, attention_mask, mm_encoder_outputs, inputs_embeds, pixel_values
        return types.SimpleNamespace()

    def generate(self, **kwargs):
        self.custom_generation_kwargs = kwargs
        if "pixel_values" in kwargs:
            self.vision_tower(kwargs["pixel_values"])
            return torch.zeros(kwargs["pixel_values"].shape[0], 2, dtype=torch.long)
        assert "mm_encoder_outputs" in kwargs
        assert "input_ids" in kwargs
        assert "pixel_values" not in kwargs
        features = kwargs["mm_encoder_outputs"]["image"].pooler_output
        return torch.zeros(features.shape[0], 2, dtype=torch.long)


class _RecordingVisionTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, *args, **kwargs):
        del args, kwargs
        self.calls += 1
        return types.SimpleNamespace(last_hidden_state=torch.zeros(1, 4, 8))


def test_bridge_custom_modes_bypass_original_tower_and_merge():
    model = _BridgeModel()
    bridge = SteeredSigLIP2PaliGemma(model, _Processor(), _encoder(), {"top_k": 1})
    images = [Image.new("RGB", (8, 8), "white"), Image.new("RGB", (8, 8), "black")]
    result = bridge.generate(images, ["describe", "describe"], mode="siglip2", generation_config={"max_new_tokens": 2})
    assert result["compatibility"].compatible
    assert result["sequences"].shape == (2, 2)
    assert result["texts"] == ["ok", "ok"]
    assert model.vision_tower.calls == 0
    assert model.custom_generation_kwargs["mm_encoder_outputs"]["image"].pooler_output.shape == (2, 4, 6)
    assert all(not p.requires_grad for p in bridge.projector.parameters())
    assert all(not p.requires_grad for p in bridge.language_model.parameters())


def test_bridge_original_mode_uses_original_vision_tower():
    model = _BridgeModel()
    bridge = SteeredSigLIP2PaliGemma(model, _Processor(), _encoder())
    bridge.generate([Image.new("RGB", (8, 8), "white")], ["describe"], mode="original")
    assert model.vision_tower.calls == 1


def test_bridge_regression_nested_language_model_need_not_generate():
    model = _BridgeModel()
    assert not hasattr(model.language_model, "generate")
    bridge = SteeredSigLIP2PaliGemma(model, _Processor(), _encoder())
    result = bridge.generate([Image.new("RGB", (8, 8), "white")], ["describe"], mode="siglip2")
    assert result["sequences"].shape == (1, 2)


def test_bridge_hidden_size_mismatch_is_structured():
    model = _BridgeModel()
    model.multi_modal_projector = nn.Linear(7, 6)
    bridge = SteeredSigLIP2PaliGemma(model, _Processor(), _encoder())
    image = Image.new("RGB", (8, 8), "white")
    with pytest.raises(ModelCompatibilityError) as error:
        bridge.generate([image], ["describe"], mode="siglip2")
    assert "hidden-size mismatch" in error.value.report.errors[0]
