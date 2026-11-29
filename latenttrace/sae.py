from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class SAETrainStats:
    history: List[Dict[str, float]]
    mean: torch.Tensor
    std: torch.Tensor
    r2: float
    l0: float
    dead_fraction: float


class BatchTopKSAE(nn.Module):
    """BatchTopK Sparse Autoencoder (Bussmann et al., 2024; Fel et al., 2025)
    with pre-encoder centering, unit-norm decoder columns, EMA inference threshold,
    and dead-latent tracking for AuxK revival.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        top_k: Optional[int] = 32,
        aux_k: Optional[int] = None,
        dead_steps_threshold: int = 200,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.top_k = top_k
        self.aux_k = aux_k if aux_k is not None else (top_k * 2 if top_k else 32)
        self.dead_steps_threshold = dead_steps_threshold

        self.b_dec = nn.Parameter(torch.zeros(input_dim))
        self.encoder = nn.Linear(input_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, input_dim, bias=False)

        nn.init.normal_(self.encoder.weight, std=0.02)
        nn.init.zeros_(self.encoder.bias)
        nn.init.normal_(self.decoder.weight, std=0.02)
        self.normalize_decoder_()

        self.register_buffer("threshold", torch.tensor(0.0))
        self.register_buffer("inactive_steps", torch.zeros(latent_dim, dtype=torch.long))

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Enforce unit L2 norm on each decoder dictionary column."""
        self.decoder.weight.data = F.normalize(self.decoder.weight.data, dim=0)

    @torch.no_grad()
    def project_decoder_grads_(self) -> None:
        """Remove gradient component parallel to unit-norm decoder columns."""
        if self.decoder.weight.grad is None:
            return
        w = self.decoder.weight.data
        g = self.decoder.weight.grad
        parallel = (g * w).sum(dim=0, keepdim=True) * w
        self.decoder.weight.grad = g - parallel

    def encode_pre_act(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.encoder(x - self.b_dec))

    def _apply_sparsity(self, pre_act: torch.Tensor) -> torch.Tensor:
        if self.top_k is None or self.top_k <= 0 or self.top_k >= self.latent_dim:
            return pre_act

        if self.training:
            batch_size = pre_act.size(0)
            total_k = min(batch_size * self.top_k, pre_act.numel())
            flat = pre_act.reshape(-1)
            values, indices = torch.topk(flat, total_k, dim=0)
            sparse_flat = torch.zeros_like(flat)
            sparse_flat.scatter_(0, indices, values)
            latent = sparse_flat.view_as(pre_act)

            with torch.no_grad():
                pos_vals = values[values > 0]
                if pos_vals.numel() > 0:
                    min_pos = pos_vals.min()
                    if self.threshold.item() == 0.0:
                        self.threshold.copy_(min_pos)
                    else:
                        self.threshold.mul_(0.8).add_(min_pos * 0.2)
                fired = (latent > 0).any(dim=0)
                self.inactive_steps[fired] = 0
                self.inactive_steps[~fired] += 1
            return latent

        # Deterministic eval inference via learned JumpReLU threshold (fallback to per-token topk)
        if self.threshold.item() > 0.0:
            return pre_act * (pre_act > self.threshold).to(pre_act.dtype)
        values, indices = torch.topk(pre_act, self.top_k, dim=-1)
        sparse = torch.zeros_like(pre_act)
        sparse.scatter_(-1, indices, values)
        return sparse

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pre_act = self.encode_pre_act(x)
        latent = self._apply_sparsity(pre_act)
        recon = self.decoder(latent) + self.b_dec
        return recon, latent

    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning (recon, latent, aux_loss) for dead-latent revival."""
        pre_act = self.encode_pre_act(x)
        latent = self._apply_sparsity(pre_act)
        recon = self.decoder(latent) + self.b_dec

        dead_mask = self.inactive_steps >= self.dead_steps_threshold
        aux_loss = x.new_zeros(())
        if self.training and dead_mask.any() and self.aux_k > 0:
            residual = (x - recon).detach()
            dead_pre = pre_act * dead_mask.to(pre_act.dtype).unsqueeze(0)
            k_aux = min(self.aux_k, int(dead_mask.sum().item()))
            if k_aux > 0:
                vals, idx = torch.topk(dead_pre, k_aux, dim=-1)
                dead_sparse = torch.zeros_like(dead_pre)
                dead_sparse.scatter_(-1, idx, vals)
                aux_recon = self.decoder(dead_sparse)
                aux_loss = F.mse_loss(aux_recon, residual)
        return recon, latent, aux_loss


def standardize(
    train_x: torch.Tensor,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = train_x.float()
    if mean is None:
        mean = x.mean(dim=0, keepdim=True)
    if std is None:
        std = x.std(dim=0, keepdim=True).clamp(min=1e-6)
    return (x - mean) / std, mean, std


@torch.no_grad()
def compute_sae_metrics(recon: torch.Tensor, target: torch.Tensor, latents: torch.Tensor) -> Dict[str, float]:
    """Compute reconstruction MSE, variance explained (R^2), L0 sparsity, and dead-feature fraction."""
    recon_f = recon.float()
    target_f = target.float()
    mse = float(F.mse_loss(recon_f, target_f).item())
    total_var = float(((target_f - target_f.mean(dim=0, keepdim=True)) ** 2).sum().item())
    resid_var = float(((target_f - recon_f) ** 2).sum().item())
    r2 = 1.0 - (resid_var / max(total_var, 1e-8))
    l0 = float((latents > 0).float().sum(dim=-1).mean().item())
    fire_rate = (latents > 0).float().mean(dim=0)
    dead_mask = fire_rate < 1e-5
    return {
        "mse": mse,
        "r2": float(r2),
        "l0": l0,
        "dead_count": int(dead_mask.sum().item()),
        "dead_fraction": float(dead_mask.float().mean().item()),
    }


@torch.no_grad()
def compute_dictionary_drift(w_dec_before: torch.Tensor, w_dec_after: torch.Tensor) -> torch.Tensor:
    """Per-latent cosine drift: 1 - cos(d_j^(0), d_j^(ft)), shape (latent_dim,)."""
    a = F.normalize(w_dec_before.float(), dim=0)
    b = F.normalize(w_dec_after.float(), dim=0)
    cos = (a * b).sum(dim=0).clamp(-1.0, 1.0)
    return 1.0 - cos


def _train_sae_loop(
    model: BatchTopKSAE,
    train_norm: torch.Tensor,
    batch_size: int,
    epochs: int,
    lr: float,
    sparsity_weight: float,
    aux_alpha: float,
    device: torch.device,
    tag: str = "sae",
) -> List[Dict[str, float]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(train_norm), batch_size=batch_size, shuffle=True)
    history: List[Dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        total = 0
        total_loss = 0.0
        total_mse = 0.0
        total_l1 = 0.0
        total_aux = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            recon, latent, aux_loss = model.forward_with_aux(batch_x)
            mse = F.mse_loss(recon, batch_x)
            l1 = latent.abs().mean()
            loss = mse + sparsity_weight * l1 + aux_alpha * aux_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            model.project_decoder_grads_()
            optimizer.step()
            model.normalize_decoder_()

            bs = batch_x.size(0)
            total += bs
            total_loss += loss.item() * bs
            total_mse += mse.item() * bs
            total_l1 += l1.item() * bs
            total_aux += aux_loss.item() * bs

        record = {
            "epoch": float(epoch + 1),
            "loss": total_loss / max(total, 1),
            "mse": total_mse / max(total, 1),
            "l1": total_l1 / max(total, 1),
            "aux_loss": total_aux / max(total, 1),
            "threshold": float(model.threshold.item()),
        }
        history.append(record)
        print(
            f"[{tag}] epoch {epoch + 1}/{epochs} loss={record['loss']:.4f} "
            f"mse={record['mse']:.4f} l1={record['l1']:.4f} theta={record['threshold']:.4f}"
        )
    return history


@torch.no_grad()
def evaluate_sae_streaming(
    sae: BatchTopKSAE,
    activations: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    batch_size: int = 2048,
) -> Tuple[Dict[str, float], torch.Tensor]:
    """Compute SAE metrics (MSE, R^2, L0, dead fraction) and per-feature fire rate in streaming batches
    without allocating full (N_tokens, latent_dim) dense tensors in system RAM.
    """
    sae.eval()
    mean_d = mean.to(device).float()
    std_d = std.to(device).float()
    n_total = activations.size(0)
    d_in = activations.size(-1)
    m_lat = sae.latent_dim

    if n_total == 0:
        return {"mse": 0.0, "r2": 0.0, "l0": 0.0, "dead_count": m_lat, "dead_fraction": 1.0}, torch.zeros(m_lat)

    # Global mean of normalized activations for exact R^2 denominator
    sum_x = torch.zeros(d_in, dtype=torch.float64, device=device)
    for start in range(0, n_total, batch_size):
        bx = (activations[start : start + batch_size].to(device).float() - mean_d) / std_d
        sum_x += bx.sum(dim=0, dtype=torch.float64)
    mean_norm_x = (sum_x / n_total).float().unsqueeze(0)

    resid_ss = 0.0
    total_ss = 0.0
    l0_sum = 0.0
    fire_counts = torch.zeros(m_lat, dtype=torch.float64, device=device)

    for start in range(0, n_total, batch_size):
        bx = (activations[start : start + batch_size].to(device).float() - mean_d) / std_d
        recon, latent = sae(bx)
        resid_ss += float(((bx - recon) ** 2).sum().item())
        total_ss += float(((bx - mean_norm_x) ** 2).sum().item())
        active = latent > 0
        l0_sum += float(active.float().sum().item())
        fire_counts += active.sum(dim=0, dtype=torch.float64)

    mse = resid_ss / max(n_total * d_in, 1)
    r2 = 1.0 - (resid_ss / max(total_ss, 1e-8))
    l0 = l0_sum / max(n_total, 1)
    fire_rate = (fire_counts / max(n_total, 1)).float().cpu()
    dead_mask = fire_rate < 1e-5
    metrics = {
        "mse": float(mse),
        "r2": float(r2),
        "l0": float(l0),
        "dead_count": int(dead_mask.sum().item()),
        "dead_fraction": float(dead_mask.float().mean().item()),
    }
    return metrics, fire_rate


def fit_batch_topk_sae(
    train_acts: torch.Tensor,
    latent_dim: int,
    batch_size: int,
    epochs: int,
    lr: float,
    sparsity_weight: float,
    top_k: Optional[int],
    device: torch.device,
    aux_alpha: float = 0.03125,
    dead_steps_threshold: int = 200,
    tag: str = "sae",
) -> Tuple[BatchTopKSAE, SAETrainStats, torch.Tensor]:
    """Fit a BatchTopKSAE from scratch on normalized activation vectors."""
    train_norm, mean, std = standardize(train_acts)
    model = BatchTopKSAE(
        input_dim=train_norm.size(-1),
        latent_dim=latent_dim,
        top_k=top_k,
        dead_steps_threshold=dead_steps_threshold,
    ).to(device)

    history = _train_sae_loop(
        model=model,
        train_norm=train_norm,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        sparsity_weight=sparsity_weight,
        aux_alpha=aux_alpha,
        device=device,
        tag=tag,
    )
    metrics, _ = evaluate_sae_streaming(model, train_acts, mean, std, device=device)
    return model, SAETrainStats(
        history=history,
        mean=mean,
        std=std,
        r2=metrics["r2"],
        l0=metrics["l0"],
        dead_fraction=metrics["dead_fraction"],
    ), train_norm


def finetune_sae(
    model: BatchTopKSAE,
    train_acts: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    batch_size: int,
    epochs: int,
    lr: float,
    sparsity_weight: float,
    device: torch.device,
    aux_alpha: float = 0.03125,
    tag: str = "sae_ft",
) -> Tuple[BatchTopKSAE, SAETrainStats, torch.Tensor]:
    """Fine-tune an existing/pretrained BatchTopKSAE on forensic activations (Sparse Transfer Learning)."""
    train_norm, _, _ = standardize(train_acts, mean=mean, std=std)
    model = model.to(device)
    history = _train_sae_loop(
        model=model,
        train_norm=train_norm,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        sparsity_weight=sparsity_weight,
        aux_alpha=aux_alpha,
        device=device,
        tag=tag,
    )
    metrics, _ = evaluate_sae_streaming(model, train_acts, mean, std, device=device)
    return model, SAETrainStats(
        history=history,
        mean=mean,
        std=std,
        r2=metrics["r2"],
        l0=metrics["l0"],
        dead_fraction=metrics["dead_fraction"],
    ), compute_dictionary_drift(model.decoder.weight.data.cpu(), model.decoder.weight.data.cpu())


def save_sae_checkpoint(
    model: BatchTopKSAE,
    mean: torch.Tensor,
    std: torch.Tensor,
    path: str | Path,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    payload: Dict[str, Any] = {
        "state_dict": model.state_dict(),
        "input_dim": model.input_dim,
        "latent_dim": model.latent_dim,
        "top_k": model.top_k,
        "mean": mean.cpu(),
        "std": std.cpu(),
    }
    if extra:
        payload["extra"] = extra
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_pretrained_sae(
    path: str | Path,
    input_dim: int,
    latent_dim: int,
    top_k: Optional[int],
    device: torch.device,
) -> Tuple[BatchTopKSAE, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Load a BatchTopKSAE from a LatentTrace `.pt` checkpoint or external `.safetensors` / Overcomplete dict."""
    p = Path(path)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(p))
        mean = std = None
    else:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        raw = ckpt.get("state_dict", ckpt)
        mean = ckpt.get("mean")
        std = ckpt.get("std")
        input_dim = int(ckpt.get("input_dim", input_dim))
        latent_dim = int(ckpt.get("latent_dim", latent_dim))
        top_k = ckpt.get("top_k", top_k)

    model = BatchTopKSAE(input_dim=input_dim, latent_dim=latent_dim, top_k=top_k)
    if "encoder.weight" in raw and "decoder.weight" in raw:
        model.load_state_dict(raw, strict=False)
    else:
        # Map Overcomplete / external SAE naming conventions (W_enc, b_enc, W_dec, b_dec)
        mapped: Dict[str, torch.Tensor] = {}
        if "W_enc" in raw:
            w_enc = raw["W_enc"]
            mapped["encoder.weight"] = w_enc.T if w_enc.shape == (input_dim, latent_dim) else w_enc
        if "b_enc" in raw:
            mapped["encoder.bias"] = raw["b_enc"]
        if "W_dec" in raw:
            w_dec = raw["W_dec"]
            mapped["decoder.weight"] = w_dec.T if w_dec.shape == (latent_dim, input_dim) else w_dec
        if "b_dec" in raw:
            mapped["b_dec"] = raw["b_dec"]
        model.load_state_dict(mapped, strict=False)

    model.normalize_decoder_()
    return model.to(device), mean, std


@torch.no_grad()
def encode_flat_activations(
    sae: BatchTopKSAE,
    activations: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    batch_size: int = 1024,
    out_dtype: torch.dtype = torch.float16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode activation vectors into normalized reconstructions and sparse SAE latents."""
    sae.eval()
    mean_d = mean.to(device).float()
    std_d = std.to(device).float()
    recon_chunks: List[torch.Tensor] = []
    latent_chunks: List[torch.Tensor] = []
    for start in range(0, activations.size(0), batch_size):
        batch_x = (activations[start : start + batch_size].to(device).float() - mean_d) / std_d
        recon, latent = sae(batch_x)
        recon_chunks.append(recon.to(dtype=out_dtype, device="cpu"))
        latent_chunks.append(latent.to(dtype=out_dtype, device="cpu"))
    if not recon_chunks:
        return torch.empty(0, sae.input_dim), torch.empty(0, sae.latent_dim)
    return torch.cat(recon_chunks, dim=0), torch.cat(latent_chunks, dim=0)
