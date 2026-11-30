import json
from pathlib import Path
import torch

from latenttrace.layer_explorer import (
    capture_all_layers,
    load_dog_samples,
    plot_layer_neuron_distributions,
    plot_layer_spatial_progression,
    plot_real_vs_fake_dog_neurons_by_layer,
    plot_specific_neuron,
    plot_all_layers_neuron_heatmaps,
    evaluate_top_neurons_on_mixed_images,
    run_2000_stress_test,
    run_10k_benchmark,
    run_fragfake_benchmark,
    harvest_defactify_all_neurons,
)
from latenttrace.models import load_vision_backbone


def test_dog_explorer_notebook_valid():
    nb_path = Path("notebooks/03_dog_layers_activation_explorer.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4


def test_capture_all_layers_and_plots(tmp_path):
    device = torch.device("cpu")
    backbone = load_vision_backbone({"model_name": "local_tiny_siglip", "load_mode": "local_tiny"}, device=device)
    samples, _ = load_dog_samples(n_real=4, n_fake=4, seed=42, allow_hf_download=False)

    trace = capture_all_layers(backbone, samples, device=device, batch_size=4)
    assert len(trace.residual) == 3
    assert len(trace.mlp) == 3
    assert trace.residual[0].shape == (8, 16, 128)
    assert trace.mlp[0].shape == (8, 16, 256)

    p1 = plot_layer_spatial_progression(trace, tmp_path / "p1.png", max_images=2)
    p2 = plot_layer_neuron_distributions(trace, tmp_path / "p2.png")
    p3 = plot_specific_neuron(trace, layer=1, neuron=0, kind="mlp", max_images=4, out_path=tmp_path / "p3.png")
    p4, stats = plot_real_vs_fake_dog_neurons_by_layer(trace, tmp_path / "p4.png")
    p5, per_layer = plot_all_layers_neuron_heatmaps(trace, tmp_path, kind="mlp")

    for p in [p1, p2, p3, p4, p5]:
        assert p is not None and p.exists()
    assert len(per_layer) == 3
    assert "best_layer" in stats and "best_neuron" in stats

    mixed = evaluate_top_neurons_on_mixed_images(
        backbone, [(1, stats["best_neuron"]), (2, 0)], device=device, n_real=4, n_fake=4, allow_hf_download=False
    )
    assert mixed["num_images"] == 8
    assert len(mixed["neurons"]) == 2

    stress = run_2000_stress_test(
        backbone,
        target_neurons=[(0, 1), (1, 2), (2, 3), (2, 4)],
        device=device,
        n_real=10,
        n_fake=10,
        allow_hf_download=False,
        out_dir=tmp_path / "stress",
    )
    assert stress["num_images"] == 20
    assert Path(stress["figures"]["failure_gallery"]).exists()
    assert Path(stress["figures"]["bucket_breakdown"]).exists()

    bench = run_10k_benchmark(
        backbone, device=device, n_real=10, n_fake=10, batch_size=8, allow_hf_download=False, out_dir=tmp_path / "bench10k"
    )
    assert bench["num_images"] == 20
    assert (tmp_path / "bench10k" / "benchmark_10k_bundle.zip").exists()
    assert (tmp_path / "bench10k" / "full_10k_neuron_stats.npz").exists()

    # Build a synthetic FragFake folder layout (original + Gemini-IG easy addition & replacement)
    from PIL import Image
    import numpy as np
    ff_root = tmp_path / "FragFake_images"
    orig_dir = ff_root / "Image" / "original"
    add_dir = ff_root / "Image" / "Gemini-IG" / "easy" / "addition"
    rep_dir = ff_root / "Image" / "Gemini-IG" / "easy" / "replacement"
    for d in [orig_dir, add_dir, rep_dir]:
        d.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        arr = np.full((64, 64, 3), 100 + i * 20, dtype=np.uint8)
        Image.fromarray(arr).save(orig_dir / f"dog_{i:03d}.jpg")
        Image.fromarray(np.clip(arr + 40, 0, 255).astype(np.uint8)).save(add_dir / f"dog_{i:03d}_addition.png")
        Image.fromarray(np.clip(arr - 40, 0, 255).astype(np.uint8)).save(rep_dir / f"dog_{i:03d}_replacement.png")

    ff = run_fragfake_benchmark(backbone, device=device, fragfake_dir=ff_root, batch_size=4, out_dir=tmp_path / "ff_out")
    assert ff["num_images"] == 12
    assert ff["edit_type_counts"] == {"addition": 4, "replacement": 4}
    assert (tmp_path / "ff_out" / "fragfake_benchmark_bundle.zip").exists()

    h_sum = harvest_defactify_all_neurons(
        backbone, device=device, splits=("validation",), shard_size=5, batch_size=4, max_per_split=8, allow_hf_download=False, out_dir=tmp_path / "all_neurons"
    )
    assert h_sum["splits"]["validation"]["num_images"] == 8
    assert h_sum["splits"]["validation"]["num_shards"] == 2
    s0 = np.load(tmp_path / "all_neurons" / "validation" / "shard_000.npz", allow_pickle=True)
    assert s0["activations"].shape == (5, 3, 256)
