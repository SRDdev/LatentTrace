from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class SAETrainStats:
    history: List[Dict[str, float]]
    mean: torch.Tensor
    std: torch.Tensor


class SparseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, top_k: Optional[int] = None):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.top_k = top_k
        self.encoder = nn.Linear(input_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, input_dim, bias=False)
        nn.init.normal_(self.encoder.weight, std=0.02)
        nn.init.zeros_(self.encoder.bias)
        nn.init.normal_(self.decoder.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = F.relu(self.encoder(x))
        if self.top_k is not None and 0 < self.top_k < latent.size(-1):
            values, indices = torch.topk(latent, self.top_k, dim=-1)
            sparse = torch.zeros_like(latent)
            sparse.scatter_(-1, indices, values)
            latent = sparse
        recon = self.decoder(latent)
        return recon, latent


def standardize(train_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp(min=1e-6)
    return (train_x - mean) / std, mean, std


def fit_sae(
    train_acts: torch.Tensor,
    latent_dim: int,
    batch_size: int,
    epochs: int,
    lr: float,
    sparsity_weight: float,
    top_k: Optional[int],
    device: torch.device,
) -> Tuple[SparseAutoencoder, SAETrainStats, torch.Tensor]:
    train_norm, mean, std = standardize(train_acts)
    model = SparseAutoencoder(train_norm.size(-1), latent_dim, top_k=top_k).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(train_norm), batch_size=batch_size, shuffle=True)
    history: List[Dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        total = 0
        total_loss = 0.0
        total_mse = 0.0
        total_l1 = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            recon, latent = model(batch_x)
            mse = F.mse_loss(recon, batch_x)
            l1 = latent.abs().mean()
            loss = mse + sparsity_weight * l1
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            bs = batch_x.size(0)
            total += bs
            total_loss += loss.item() * bs
            total_mse += mse.item() * bs
            total_l1 += l1.item() * bs
        history.append(
            {
                "epoch": float(epoch + 1),
                "loss": total_loss / max(total, 1),
                "mse": total_mse / max(total, 1),
                "l1": total_l1 / max(total, 1),
            }
        )
        print(
            f"[sae] epoch {epoch + 1}/{epochs} loss={history[-1]['loss']:.4f} "
            f"mse={history[-1]['mse']:.4f} l1={history[-1]['l1']:.4f}"
        )
    return model, SAETrainStats(history=history, mean=mean, std=std), train_norm


@torch.no_grad()
def encode_flat_activations(
    sae: SparseAutoencoder,
    activations: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    norm = (activations - mean) / std
    loader = DataLoader(TensorDataset(norm), batch_size=batch_size, shuffle=False)
    recon_chunks = []
    latent_chunks = []
    sae.eval()
    for (batch_x,) in loader:
        batch_x = batch_x.to(device)
        recon, latent = sae(batch_x)
        recon_chunks.append(recon.cpu())
        latent_chunks.append(latent.cpu())
    return torch.cat(recon_chunks, dim=0), torch.cat(latent_chunks, dim=0)

