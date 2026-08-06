"""Single-file prototype for mechanistic interpretability with a tiny SAE.

This script intentionally keeps the full workflow compact:
1. Load a small Hugging Face text classification dataset.
2. Train a tiny 2-layer transformer classifier.
3. Harvest hidden states from one layer.
4. Fit a sparse autoencoder on those activations.
5. Train a linear probe on SAE latents and print top-activating examples.

Defaults are chosen to make the experiment quick and simple rather than
research-grade. The goal is to validate the interpretability logic in one file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class Sample:
    text: str
    label: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def clip_text(text: str, max_chars: int = 180) -> str:
    text = " ".join(text.strip().split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def infer_device(preferred: str) -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_text_samples(
    dataset_name: str,
    dataset_config: Optional[str],
    text_field: str,
    label_field: str,
    max_train_samples: int,
    max_eval_samples: int,
    seed: int,
    allow_hf_download: bool,
) -> Tuple[List[Sample], List[Sample], List[str]]:
    if not allow_hf_download:
        return load_builtin_samples(max_train_samples=max_train_samples, max_eval_samples=max_eval_samples, seed=seed)
    try:
        raw = load_dataset(dataset_name, dataset_config) if dataset_config else load_dataset(dataset_name)
        if "train" in raw:
            train_split = raw["train"]
        else:
            first_key = next(iter(raw.keys()))
            train_split = raw[first_key]
        if "validation" in raw:
            eval_split = raw["validation"]
        elif "validation_matched" in raw:
            eval_split = raw["validation_matched"]
        elif "test" in raw:
            eval_split = raw["test"]
        else:
            first_key = next(iter(raw.keys()))
            eval_split = raw[first_key]

        train_samples = [
            Sample(text=str(row[text_field]), label=int(row[label_field]))
            for row in train_split
            if row[text_field] is not None and row[label_field] is not None
        ]
        eval_samples = [
            Sample(text=str(row[text_field]), label=int(row[label_field]))
            for row in eval_split
            if row[text_field] is not None and row[label_field] is not None
        ]
        rng = random.Random(seed)
        rng.shuffle(train_samples)
        rng.shuffle(eval_samples)
        train_samples = train_samples[:max_train_samples]
        eval_samples = eval_samples[:max_eval_samples]

        label_names = None
        features = getattr(train_split, "features", None)
        if features is not None and label_field in features and getattr(features[label_field], "names", None):
            label_names = list(features[label_field].names)
        if not label_names:
            unique_labels = sorted({sample.label for sample in train_samples + eval_samples})
            label_names = [str(label) for label in unique_labels]
        return train_samples, eval_samples, label_names
    except Exception as exc:
        print(f"[warn] Falling back to a tiny built-in sentiment dataset because loading '{dataset_name}' failed: {exc}")
        return load_builtin_samples(max_train_samples=max_train_samples, max_eval_samples=max_eval_samples, seed=seed)


def load_builtin_samples(
    max_train_samples: int,
    max_eval_samples: int,
    seed: int,
) -> Tuple[List[Sample], List[Sample], List[str]]:
    positive = [
        "A charming movie with sharp dialogue and strong performances.",
        "The story is uplifting, well-paced, and genuinely funny.",
        "An engaging little film that is easy to recommend.",
        "The cast brings warmth and energy to every scene.",
        "A surprisingly thoughtful and satisfying watch.",
        "Bright, clever, and full of heart.",
        "A pleasant surprise with memorable characters.",
        "The film ends on a hopeful and rewarding note.",
    ]
    negative = [
        "A dull movie with flat dialogue and weak performances.",
        "The story drags, feels messy, and never lands its jokes.",
        "An exhausting film that is hard to recommend.",
        "The cast feels uninspired in almost every scene.",
        "A surprisingly empty and frustrating watch.",
        "Bland, predictable, and far too long.",
        "A disappointing mess with forgettable characters.",
        "The film ends on a sour and unsatisfying note.",
    ]
    samples = [Sample(text=t, label=1) for t in positive] + [Sample(text=t, label=0) for t in negative]
    rng = random.Random(seed)
    rng.shuffle(samples)
    train_samples = samples[: max(4, min(max_train_samples, len(samples) // 2))]
    eval_samples = samples[max(4, min(max_train_samples, len(samples) // 2)) : max(8, min(max_train_samples + max_eval_samples, len(samples)))]
    label_names = ["negative", "positive"]
    return train_samples, eval_samples, label_names


class TextClassificationDataset(Dataset):
    def __init__(self, samples: Sequence[Sample], tokenizer, max_length: int):
        self.samples = list(samples)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        encoded = self.tokenizer(
            sample.text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
        )
        item = {}
        for key, value in encoded.items():
            if isinstance(value, torch.Tensor):
                item[key] = value.squeeze(0) if value.dim() > 1 else value
            else:
                item[key] = torch.tensor(value)
        item["labels"] = torch.tensor(sample.label, dtype=torch.long)
        item["text"] = sample.text
        return item


def collate_text_batch(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    keys = ["input_ids", "attention_mask", "labels"]
    result: Dict[str, torch.Tensor] = {}
    for key in keys:
        result[key] = torch.stack([item[key] for item in batch], dim=0)
    result["text"] = [item["text"] for item in batch]
    return result


class SimpleTokenizer:
    def __init__(self, vocab: Dict[str, int], max_length: int):
        self.vocab = vocab
        self.max_length = max_length
        self.pad_token = "[PAD]"
        self.unk_token = "[UNK]"
        self.pad_token_id = self.vocab[self.pad_token]
        self.unk_token_id = self.vocab[self.unk_token]

    @classmethod
    def build(cls, samples: Sequence[Sample], max_length: int, min_freq: int = 1) -> "SimpleTokenizer":
        from collections import Counter

        counter = Counter()
        for sample in samples:
            counter.update(sample.text.lower().split())
        vocab = {"[PAD]": 0, "[UNK]": 1}
        for token, freq in sorted(counter.items()):
            if freq >= min_freq:
                vocab[token] = len(vocab)
        return cls(vocab=vocab, max_length=max_length)

    def encode(self, text: str) -> List[int]:
        tokens = text.lower().split()
        ids = [self.vocab.get(token, self.unk_token_id) for token in tokens[: self.max_length]]
        if not ids:
            ids = [self.unk_token_id]
        if len(ids) < self.max_length:
            ids = ids + [self.pad_token_id] * (self.max_length - len(ids))
        return ids

    def __call__(self, text: str, truncation: bool = True, padding: str = "max_length", max_length: Optional[int] = None):
        del truncation, padding
        max_length = max_length or self.max_length
        ids = self.encode(text)[:max_length]
        if len(ids) < max_length:
            ids = ids + [self.pad_token_id] * (max_length - len(ids))
        attention_mask = [1 if token_id != self.pad_token_id else 0 for token_id in ids]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class TinyTwoLayerTextClassifier(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int, num_labels: int, max_length: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.positional_embedding = nn.Embedding(max_length, hidden_dim)
        self.layer1 = nn.Linear(hidden_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_hidden_states: bool = True,
    ):
        batch_size, seq_len = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        hidden0 = self.embedding(input_ids) + self.positional_embedding(positions)
        hidden1 = F.relu(self.layer1(hidden0))
        hidden2 = F.relu(self.layer2(hidden1))
        mask = attention_mask.unsqueeze(-1).to(hidden2.dtype)
        pooled = (hidden2 * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        logits = self.classifier(pooled)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        hidden_states = (hidden0, hidden1, hidden2) if output_hidden_states else None
        return SimpleNamespace(loss=loss, logits=logits, hidden_states=hidden_states)


def load_tokenizer_and_model(
    model_name: str,
    num_labels: int,
    device: torch.device,
    train_samples: Sequence[Sample],
    max_length: int,
) -> Tuple[object, nn.Module, str]:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.sep_token
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            output_hidden_states=True,
            local_files_only=True,
        )
        model.to(device)
        return tokenizer, model, f"hf:{model_name}"
    except Exception as exc:
        print(f"[warn] Falling back to a fully local tiny model because HF load failed: {exc}")
        tokenizer = SimpleTokenizer.build(train_samples, max_length=max_length)
        model = TinyTwoLayerTextClassifier(
            vocab_size=len(tokenizer.vocab),
            hidden_dim=128,
            num_labels=num_labels,
            max_length=max_length,
        ).to(device)
        return tokenizer, model, "local_tiny"


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return summed / denom


def get_layer_index(layer_index: int, hidden_states: Sequence[torch.Tensor]) -> int:
    total = len(hidden_states)
    if layer_index < 0:
        layer_index = total + layer_index
    if layer_index < 0 or layer_index >= total:
        raise ValueError(f"layer_index={layer_index} is out of range for {total} hidden states")
    return layer_index


def evaluate_classifier(model, dataloader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits
            preds = logits.argmax(dim=-1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            loss_sum += loss.item() * labels.size(0)
    return {
        "loss": loss_sum / max(total, 1),
        "accuracy": correct / max(total, 1),
        "samples": total,
    }


def train_classifier(
    model,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    max_grad_norm: float,
) -> Dict[str, object]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: List[Dict[str, float]] = []
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        total = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)
        train_metrics = evaluate_classifier(model, train_loader, device)
        eval_metrics = evaluate_classifier(model, eval_loader, device)
        history.append(
            {
                "epoch": float(epoch + 1),
                "train_loss": running_loss / max(total, 1),
                "train_accuracy": train_metrics["accuracy"],
                "eval_loss": eval_metrics["loss"],
                "eval_accuracy": eval_metrics["accuracy"],
            }
        )
        print(
            f"[classifier] epoch {epoch + 1}/{epochs} "
            f"train_loss={history[-1]['train_loss']:.4f} train_acc={history[-1]['train_accuracy']:.3f} "
            f"eval_acc={history[-1]['eval_accuracy']:.3f}"
        )
    final_eval = evaluate_classifier(model, eval_loader, device)
    return {"history": history, "final_eval": final_eval}


@torch.no_grad()
def harvest_hidden_states(
    model,
    dataloader: DataLoader,
    device: torch.device,
    layer_index: int,
) -> Dict[str, object]:
    model.eval()
    activations: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    texts: List[str] = []
    logits_all: List[torch.Tensor] = []
    selected_layer_index: Optional[int] = None

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("Model did not return hidden states. Enable output_hidden_states=True.")
        if selected_layer_index is None:
            selected_layer_index = get_layer_index(layer_index, hidden_states)
        layer_hidden = hidden_states[selected_layer_index]
        pooled = mean_pool(layer_hidden, attention_mask)
        activations.append(pooled.cpu())
        labels.append(batch["labels"].cpu())
        texts.extend(batch["text"])
        logits_all.append(outputs.logits.cpu())

    return {
        "activations": torch.cat(activations, dim=0),
        "labels": torch.cat(labels, dim=0),
        "texts": texts,
        "logits": torch.cat(logits_all, dim=0),
        "layer_index": selected_layer_index,
    }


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


def standardize(train_x: torch.Tensor, other_x: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp(min=1e-6)
    train_norm = (train_x - mean) / std
    other_norm = None if other_x is None else (other_x - mean) / std
    return train_norm, other_norm, mean, std


def fit_sae(
    train_acts: torch.Tensor,
    latent_dim: int,
    batch_size: int,
    epochs: int,
    lr: float,
    sparsity_weight: float,
    top_k: Optional[int],
    device: torch.device,
) -> Tuple[SparseAutoencoder, Dict[str, object], torch.Tensor, torch.Tensor]:
    train_norm, _, mean, std = standardize(train_acts)
    model = SparseAutoencoder(train_norm.size(-1), latent_dim, top_k=top_k).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    train_ds = torch.utils.data.TensorDataset(train_norm)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    history: List[Dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_mse = 0.0
        total_l1 = 0.0
        total = 0
        for (batch_x,) in train_loader:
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
    return model, {"history": history, "mean": mean, "std": std}, train_norm, torch.empty(0)


@torch.no_grad()
def encode_acts(model: SparseAutoencoder, activations: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    norm = (activations - mean) / std
    ds = torch.utils.data.TensorDataset(norm)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    recon_chunks: List[torch.Tensor] = []
    latent_chunks: List[torch.Tensor] = []
    model.eval()
    for (batch_x,) in loader:
        batch_x = batch_x.to(device)
        recon, latent = model(batch_x)
        recon_chunks.append(recon.cpu())
        latent_chunks.append(latent.cpu())
    return torch.cat(recon_chunks, dim=0), torch.cat(latent_chunks, dim=0)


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
) -> Dict[str, object]:
    probe = nn.Linear(train_latents.size(-1), num_labels).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    train_ds = torch.utils.data.TensorDataset(train_latents, train_labels)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    for epoch in range(epochs):
        probe.train()
        total_loss = 0.0
        total = 0
        for batch_x, batch_y in train_loader:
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
            logits = probe(latents.to(device))
            preds = logits.argmax(dim=-1).cpu()
            return (preds == labels).float().mean().item()

    return {
        "train_accuracy": accuracy(train_latents, train_labels),
        "eval_accuracy": accuracy(eval_latents, eval_labels),
        "weight_norm": float(probe.weight.norm().item()),
        "bias_norm": float(probe.bias.norm().item()) if probe.bias is not None else 0.0,
    }


def build_feature_report(
    latents: torch.Tensor,
    samples: Sequence[Sample],
    labels: torch.Tensor,
    label_names: Sequence[str],
    max_features: int = 5,
    top_examples_per_feature: int = 3,
) -> List[Dict[str, object]]:
    report: List[Dict[str, object]] = []
    feature_count = latents.size(-1)
    feature_scores = latents.mean(dim=0)
    feature_order = torch.argsort(feature_scores.abs(), descending=True).tolist()
    selected_features = feature_order[: min(max_features, feature_count)]

    for feature_idx in selected_features:
        values = latents[:, feature_idx]
        top_values, top_indices = torch.topk(values, k=min(top_examples_per_feature, values.size(0)))
        examples = []
        for value, idx in zip(top_values.tolist(), top_indices.tolist()):
            sample = samples[idx]
            label_name = label_names[sample.label] if sample.label < len(label_names) else str(sample.label)
            examples.append(
                {
                    "text": clip_text(sample.text),
                    "label": label_name,
                    "activation": float(value),
                }
            )
        label_means = []
        for label_idx, label_name in enumerate(label_names):
            mask = labels == label_idx
            if mask.any():
                label_means.append({"label": label_name, "mean_activation": float(values[mask].mean().item())})
        report.append(
            {
                "feature_index": int(feature_idx),
                "overall_mean_activation": float(values.mean().item()),
                "overall_std_activation": float(values.std(unbiased=False).item()),
                "top_examples": examples,
                "label_means": label_means,
            }
        )
    return report


def make_dataloader(samples: Sequence[Sample], tokenizer, max_length: int, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TextClassificationDataset(samples, tokenizer, max_length=max_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_text_batch)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-file SAE prototype for mechanistic interpretability.")
    parser.add_argument("--dataset_name", type=str, default="glue")
    parser.add_argument("--dataset_config", type=str, default="sst2")
    parser.add_argument("--text_field", type=str, default="sentence")
    parser.add_argument("--label_field", type=str, default="label")
    parser.add_argument("--model_name", type=str, default="prajjwal1/bert-tiny")
    parser.add_argument("--max_train_samples", type=int, default=256)
    parser.add_argument("--max_eval_samples", type=int, default=128)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--classifier_epochs", type=int, default=2)
    parser.add_argument("--classifier_lr", type=float, default=5e-5)
    parser.add_argument("--classifier_weight_decay", type=float, default=0.01)
    parser.add_argument("--sae_latent_dim", type=int, default=64)
    parser.add_argument("--sae_epochs", type=int, default=10)
    parser.add_argument("--sae_lr", type=float, default=1e-3)
    parser.add_argument("--sae_sparsity_weight", type=float, default=1e-3)
    parser.add_argument("--sae_top_k", type=int, default=8)
    parser.add_argument("--probe_epochs", type=int, default=20)
    parser.add_argument("--probe_lr", type=float, default=1e-2)
    parser.add_argument("--probe_weight_decay", type=float, default=0.0)
    parser.add_argument("--layer_index", type=int, default=1, help="Which hidden state to harvest. Negative values count from the end.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--report_features", type=int, default=5)
    parser.add_argument("--report_examples", type=int, default=3)
    parser.add_argument("--no_top_k", action="store_true", help="Disable top-k sparsity and use only ReLU + L1 sparsity.")
    parser.add_argument("--allow_hf_download", action="store_true", help="Try downloading the HF dataset instead of using the built-in fallback corpus.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = infer_device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] device={device}")
    print(f"[setup] loading dataset={args.dataset_name}/{args.dataset_config}")
    train_samples, eval_samples, label_names = load_text_samples(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        text_field=args.text_field,
        label_field=args.label_field,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
        allow_hf_download=args.allow_hf_download,
    )
    num_labels = len(label_names)
    print(f"[data] train={len(train_samples)} eval={len(eval_samples)} labels={label_names}")

    print(f"[setup] loading tokenizer/model={args.model_name}")
    tokenizer, model, model_source = load_tokenizer_and_model(
        model_name=args.model_name,
        num_labels=num_labels,
        device=device,
        train_samples=train_samples,
        max_length=args.max_length,
    )
    print(f"[setup] model_source={model_source}")

    train_loader = make_dataloader(train_samples, tokenizer, args.max_length, args.batch_size, shuffle=True)
    eval_loader = make_dataloader(eval_samples, tokenizer, args.max_length, args.batch_size, shuffle=False)

    print("[run] training classifier")
    classifier_stats = train_classifier(
        model=model,
        train_loader=train_loader,
        eval_loader=eval_loader,
        device=device,
        epochs=args.classifier_epochs,
        lr=args.classifier_lr,
        weight_decay=args.classifier_weight_decay,
        max_grad_norm=1.0,
    )

    print("[run] harvesting hidden states")
    train_harvest = harvest_hidden_states(model, train_loader, device=device, layer_index=args.layer_index)
    eval_harvest = harvest_hidden_states(model, eval_loader, device=device, layer_index=args.layer_index)
    hidden_dim = int(train_harvest["activations"].size(-1))
    resolved_layer = int(train_harvest["layer_index"])
    print(f"[harvest] layer_index={resolved_layer} hidden_dim={hidden_dim}")

    print("[run] fitting SAE")
    sae_model, sae_stats, _, _ = fit_sae(
        train_acts=train_harvest["activations"],
        latent_dim=args.sae_latent_dim,
        batch_size=args.batch_size,
        epochs=args.sae_epochs,
        lr=args.sae_lr,
        sparsity_weight=args.sae_sparsity_weight,
        top_k=None if args.no_top_k else args.sae_top_k,
        device=device,
    )

    train_recon, train_latents = encode_acts(
        sae_model,
        train_harvest["activations"],
        sae_stats["mean"],
        sae_stats["std"],
        device=device,
    )
    eval_recon, eval_latents = encode_acts(
        sae_model,
        eval_harvest["activations"],
        sae_stats["mean"],
        sae_stats["std"],
        device=device,
    )
    train_recon_mse = F.mse_loss(train_recon, ((train_harvest["activations"] - sae_stats["mean"]) / sae_stats["std"])).item()
    eval_recon_mse = F.mse_loss(eval_recon, ((eval_harvest["activations"] - sae_stats["mean"]) / sae_stats["std"])).item()
    active_features = (train_latents > 0).float().sum(dim=1)
    sparsity_stats = {
        "avg_active_features": float(active_features.mean().item()),
        "median_active_features": float(active_features.median().item()),
        "latent_density": float((train_latents > 0).float().mean().item()),
    }

    print("[run] training linear probe on SAE latents")
    probe_stats = train_linear_probe(
        train_latents=train_latents,
        train_labels=train_harvest["labels"],
        eval_latents=eval_latents,
        eval_labels=eval_harvest["labels"],
        num_labels=num_labels,
        device=device,
        epochs=args.probe_epochs,
        lr=args.probe_lr,
        weight_decay=args.probe_weight_decay,
    )

    feature_report = build_feature_report(
        latents=train_latents,
        samples=train_samples,
        labels=train_harvest["labels"],
        label_names=label_names,
        max_features=args.report_features,
        top_examples_per_feature=args.report_examples,
    )

    summary = {
        "config": vars(args),
        "device": str(device),
        "dataset": {
            "name": args.dataset_name,
            "config": args.dataset_config,
            "labels": label_names,
            "train_samples": len(train_samples),
            "eval_samples": len(eval_samples),
        },
        "classifier": {
            "history": classifier_stats["history"],
            "final_eval": classifier_stats["final_eval"],
        },
        "sae": {
            "hidden_dim": hidden_dim,
            "latent_dim": args.sae_latent_dim,
            "history": sae_stats["history"],
            "train_recon_mse": train_recon_mse,
            "eval_recon_mse": eval_recon_mse,
            "sparsity": sparsity_stats,
            "top_k": None if args.no_top_k else args.sae_top_k,
        },
        "probe": probe_stats,
        "feature_report": feature_report,
    }

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report_path = output_dir / "feature_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(feature_report, f, indent=2)

    print("\n=== Summary ===")
    print(f"classifier eval accuracy: {classifier_stats['final_eval']['accuracy']:.3f}")
    print(f"SAE train recon MSE: {train_recon_mse:.4f}")
    print(f"SAE eval recon MSE: {eval_recon_mse:.4f}")
    print(f"SAE avg active features: {sparsity_stats['avg_active_features']:.2f}")
    print(f"probe train accuracy: {probe_stats['train_accuracy']:.3f}")
    print(f"probe eval accuracy: {probe_stats['eval_accuracy']:.3f}")
    print(f"saved: {summary_path}")
    print(f"saved: {report_path}")

    print("\n=== Top SAE Features ===")
    for item in feature_report:
        feature_idx = item["feature_index"]
        print(f"\nFeature {feature_idx}")
        for ex in item["top_examples"]:
            print(f"  [{ex['label']}] act={ex['activation']:.4f} | {ex['text']}")


if __name__ == "__main__":
    main()
