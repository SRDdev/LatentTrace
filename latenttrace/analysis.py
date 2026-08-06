from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from .utils import clip_text


def pool_latents_by_sample(flat_latents: torch.Tensor, sample_ids: torch.Tensor, num_samples: int, strategy: str = "mean") -> torch.Tensor:
    pooled = []
    for sample_idx in range(num_samples):
        mask = sample_ids == sample_idx
        sample_latents = flat_latents[mask]
        if sample_latents.numel() == 0:
            pooled.append(torch.zeros(flat_latents.size(-1)))
        elif strategy == "max":
            pooled.append(sample_latents.max(dim=0).values)
        else:
            pooled.append(sample_latents.mean(dim=0))
    return torch.stack(pooled, dim=0)


def train_linear_probe(
    train_latents: torch.Tensor,
    train_labels: torch.Tensor,
    eval_latents: torch.Tensor,
    eval_labels: torch.Tensor,
    num_labels: int,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> Tuple[nn.Linear, Dict[str, float]]:
    probe = nn.Linear(train_latents.size(-1), num_labels).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(train_latents, train_labels), batch_size=64, shuffle=True)
    for epoch in range(epochs):
        probe.train()
        total = 0
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = probe(batch_x)
            loss = loss_fn(logits, batch_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            bs = batch_x.size(0)
            total += bs
            total_loss += loss.item() * bs
        print(f"[probe] epoch {epoch + 1}/{epochs} loss={total_loss / max(total, 1):.4f}")

    def accuracy(latents: torch.Tensor, labels: torch.Tensor) -> float:
        probe.eval()
        with torch.no_grad():
            preds = probe(latents.to(device)).argmax(dim=-1).cpu()
            return float((preds == labels).float().mean().item())

    metrics = {
        "train_accuracy": accuracy(train_latents, train_labels),
        "eval_accuracy": accuracy(eval_latents, eval_labels),
        "weight_norm": float(probe.weight.norm().item()),
    }
    if probe.bias is not None:
        metrics["bias_norm"] = float(probe.bias.norm().item())
    return probe.cpu(), metrics


def top_feature_report(
    flat_latents: torch.Tensor,
    sample_ids: torch.Tensor,
    token_texts: Sequence[str],
    texts: Sequence[str],
    labels: torch.Tensor,
    label_names: Sequence[str],
    top_features: int,
    top_examples: int,
) -> List[Dict[str, object]]:
    mean_activation = flat_latents.mean(dim=0)
    feature_order = torch.argsort(mean_activation.abs(), descending=True).tolist()
    report: List[Dict[str, object]] = []
    for feature_idx in feature_order[: min(top_features, flat_latents.size(-1))]:
        values = flat_latents[:, feature_idx]
        top_vals, top_pos = torch.topk(values, k=min(top_examples, values.size(0)))
        examples = []
        for value, pos in zip(top_vals.tolist(), top_pos.tolist()):
            sample_idx = int(sample_ids[pos].item())
            label_idx = int(labels[sample_idx].item())
            examples.append(
                {
                    "sample_index": sample_idx,
                    "token": token_texts[pos],
                    "text": clip_text(texts[sample_idx]),
                    "label": label_names[label_idx] if label_idx < len(label_names) else str(label_idx),
                    "activation": float(value),
                }
            )
        class_means = []
        for label_idx, label_name in enumerate(label_names):
            mask = labels == label_idx
            if mask.any():
                sample_mask = mask[sample_ids]
                if sample_mask.any():
                    class_means.append(
                        {
                            "label": label_name,
                            "mean_activation": float(values[sample_mask].mean().item()),
                        }
                    )
        report.append(
            {
                "feature_index": int(feature_idx),
                "mean_activation": float(values.mean().item()),
                "std_activation": float(values.std(unbiased=False).item()),
                "label_means": class_means,
                "top_examples": examples,
            }
        )
    return report


def ablate_probe_features(
    probe: nn.Linear,
    latents: torch.Tensor,
    labels: torch.Tensor,
    feature_indices: Sequence[int],
    device: torch.device,
) -> Dict[str, object]:
    probe = probe.to(device)
    with torch.no_grad():
        base_logits = probe(latents.to(device))
        base_preds = base_logits.argmax(dim=-1).cpu()
        base_acc = float((base_preds == labels).float().mean().item())
        deltas = []
        for feature_idx in feature_indices:
            ablated = latents.clone()
            ablated[:, feature_idx] = 0.0
            ablated_logits = probe(ablated.to(device))
            ablated_preds = ablated_logits.argmax(dim=-1).cpu()
            ablated_acc = float((ablated_preds == labels).float().mean().item())
            deltas.append(
                {
                    "feature_index": int(feature_idx),
                    "base_accuracy": base_acc,
                    "ablated_accuracy": ablated_acc,
                    "accuracy_drop": base_acc - ablated_acc,
                    "mean_logit_change": float((base_logits - ablated_logits).abs().mean().item()),
                }
            )
    return {"base_accuracy": base_acc, "feature_effects": deltas}

