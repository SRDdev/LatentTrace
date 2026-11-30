from pathlib import Path
import torch

from latenttrace.atlas_app import (
    PRELOADED_NEURONS,
    ActivationCache,
    build_dataset_catalog,
    build_preloaded_table,
    create_gradio_atlas_app,
    inspect_backbone_mlp_structure,
)
from latenttrace.layer_explorer import load_dog_samples
from latenttrace.models import load_vision_backbone


def test_atlas_extraction_cache_and_gradio_build(tmp_path):
    device = torch.device("cpu")
    backbone = load_vision_backbone(
        {"model_name": "local_tiny_siglip", "load_mode": "local_tiny", "local_hidden_dim": 64, "local_num_layers": 11},
        device=device,
    )
    info = inspect_backbone_mlp_structure(backbone)
    assert len(info) == 11
    assert info[0]["num_neurons"] == 128

    samples, _ = load_dog_samples(n_real=2, n_fake=2, seed=42, allow_hf_download=False)
    choices, img_map = build_dataset_catalog(samples=samples, stress_dir=tmp_path / "missing")
    assert len(choices) == 4

    cache = ActivationCache(backbone, device=device)
    rec1 = cache.get_or_extract(img_map[choices[0]], label=choices[0])
    assert rec1.cache_status == "freshly_computed"
    assert len(rec1.layer_patches) == 11

    rec2 = cache.get_or_extract(img_map[choices[0]], label=choices[0])
    assert rec2.cache_status == "cached"

    # Preloaded neurons exist and build_preloaded_table handles available layers safely
    assert len(PRELOADED_NEURONS) == 8
    rows = build_preloaded_table(rec1, rec2)
    assert isinstance(rows, list)

    demo = create_gradio_atlas_app(backbone=backbone, samples=samples, stress_dir=tmp_path / "missing", device=device)
    assert demo is not None
