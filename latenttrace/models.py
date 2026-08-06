from __future__ import annotations

from types import SimpleNamespace
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import Sample, SimpleTokenizer


class TinyTwoLayerTextClassifier(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int, num_labels: int, max_length: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.positional_embedding = nn.Embedding(max_length, hidden_dim)
        self.layer1 = nn.Linear(hidden_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, input_ids, attention_mask=None, labels=None, output_hidden_states: bool = True):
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


def load_model_and_tokenizer(
    model_cfg: dict,
    num_labels: int,
    train_samples: Sequence[Sample],
    max_length: int,
    device: torch.device,
) -> Tuple[object, object, str]:
    model_name = str(model_cfg["model_name"])
    load_mode = str(model_cfg.get("load_mode", "auto"))
    allow_download = load_mode in {"download", "auto"} and bool(model_cfg.get("allow_hf_download", True))
    local_only = load_mode == "local_only" or not allow_download

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=local_only)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.sep_token
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            output_hidden_states=True,
            local_files_only=local_only,
        )
        model.to(device)
        return tokenizer, model, f"hf:{model_name}"
    except Exception as exc:
        print(f"[warn] Falling back to a local tiny model because HF load failed: {exc}")
        tokenizer = SimpleTokenizer.build(train_samples, max_length=max_length)
        hidden_dim = int(model_cfg.get("local_hidden_dim", 128))
        model = TinyTwoLayerTextClassifier(
            vocab_size=len(tokenizer.vocab),
            hidden_dim=hidden_dim,
            num_labels=num_labels,
            max_length=max_length,
        ).to(device)
        return tokenizer, model, "local_tiny"

