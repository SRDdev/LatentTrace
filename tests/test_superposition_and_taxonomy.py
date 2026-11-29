import torch

from latenttrace.superposition import compute_dictionary_geometry, compute_neuron_superposition


def test_superposition_flags_polysemantic_mixed_neuron():
    # D=4 raw neurons, M=6 SAE latents
    # Neuron 0 is a 50/50 superposition of latent 0 (semantic) and latent 1 (forensic)
    w_dec = torch.zeros(4, 6)
    w_dec[0, 0] = 0.7071
    w_dec[0, 1] = 0.7071
    w_dec[1, 2] = 1.0  # pure semantic
    w_dec[2, 3] = 1.0  # pure forensic
    w_dec[3, 4] = 0.8
    w_dec[3, 5] = 0.6

    w_enc = w_dec.T.clone()
    latents = torch.ones(20, 6)
    taxonomy = {
        0: {"category": "retained_semantic", "dominant_generator": "real_coco", "top_concepts": ["dog"]},
        1: {"category": "repurposed_forensic", "dominant_generator": "sdxl", "top_concepts": []},
        2: {"category": "retained_semantic", "dominant_generator": "real_coco", "top_concepts": ["sky"]},
        3: {"category": "generator_signature", "dominant_generator": "dalle_3", "top_concepts": []},
        4: {"category": "retained_semantic", "dominant_generator": "real_coco", "top_concepts": ["tree"]},
        5: {"category": "retained_semantic", "dominant_generator": "real_coco", "top_concepts": ["leaf"]},
    }

    report = compute_neuron_superposition(w_dec, w_enc, latents, taxonomy, top_neurons=4, top_latents_per_neuron=3)
    assert report["mixed_polysemantic_neurons"] == 1
    top_n = report["top_polysemantic_neurons"][0]
    assert top_n["neuron_index"] == 0
    assert abs(top_n["participation_ratio"] - 2.0) < 0.05
    assert abs(top_n["semantic_energy_share"] - 0.5) < 0.05
    assert abs(top_n["forensic_energy_share"] - 0.5) < 0.05


def test_dictionary_geometry_detects_feature_splitting():
    w_before = torch.eye(4, 4)
    w_after = torch.tensor(
        [
            [0.9, 0.85, 0.0, 0.0],
            [0.4359, -0.5268, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    geom = compute_dictionary_geometry(w_after, w_before, split_cos_threshold=0.8)
    assert geom["feature_splits_count"] >= 1
    assert geom["top_feature_splits"][0]["seed_feature"] == 0
