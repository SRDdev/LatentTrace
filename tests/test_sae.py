import torch
import torch.nn.functional as F

from latenttrace.sae import (
    BatchTopKSAE,
    compute_dictionary_drift,
    compute_sae_metrics,
    fit_batch_topk_sae,
    load_pretrained_sae,
    save_sae_checkpoint,
)


def test_batch_topk_decoder_unit_norm_and_sparsity():
    torch.manual_seed(0)
    x = torch.randn(128, 32)
    sae, stats, norm_x = fit_batch_topk_sae(
        train_acts=x,
        latent_dim=64,
        batch_size=32,
        epochs=3,
        lr=1e-2,
        sparsity_weight=0.0,
        top_k=8,
        device=torch.device("cpu"),
    )
    col_norms = sae.decoder.weight.data.norm(dim=0)
    assert torch.allclose(col_norms, torch.ones_like(col_norms), atol=1e-4)
    assert 1.0 <= stats.l0 <= 24.0
    assert stats.r2 > 0.1

    sae.train()
    _, train_lat = sae(norm_x)
    assert (train_lat > 0).float().sum(dim=-1).mean().item() <= 8.0 + 1e-5

    sae.eval()
    recon, lat = sae(norm_x)
    metrics = compute_sae_metrics(recon, norm_x, lat)
    assert metrics["r2"] > 0.1


def test_checkpoint_roundtrip_and_dictionary_drift(tmp_path):
    sae = BatchTopKSAE(input_dim=16, latent_dim=32, top_k=4)
    w_before = sae.decoder.weight.data.clone()
    mean = torch.zeros(1, 16)
    std = torch.ones(1, 16)
    ckpt_path = tmp_path / "sae.pt"
    save_sae_checkpoint(sae, mean, std, ckpt_path)

    loaded, l_mean, l_std = load_pretrained_sae(ckpt_path, input_dim=16, latent_dim=32, top_k=4, device=torch.device("cpu"))
    assert l_mean is not None and l_std is not None
    drift_same = compute_dictionary_drift(w_before, loaded.decoder.weight.data)
    assert torch.allclose(drift_same, torch.zeros_like(drift_same), atol=1e-5)

    # Rotate one column and verify drift increases for that feature only
    w_rot = w_before.clone()
    w_rot[:, 0] = -w_rot[:, 0]
    drift_rot = compute_dictionary_drift(w_before, w_rot)
    assert drift_rot[0] > 1.9
    assert drift_rot[1] < 1e-5
