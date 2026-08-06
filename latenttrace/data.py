from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from datasets import load_dataset
from torch.utils.data import Dataset

from .utils import clip_text


@dataclass
class Sample:
    text: str
    label: int


def load_builtin_samples(max_train_samples: int, max_eval_samples: int, seed: int) -> Tuple[List[Sample], List[Sample], List[str]]:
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
    return train_samples, eval_samples, ["negative", "positive"]


def load_text_samples(dataset_cfg: Dict[str, object], seed: int) -> Tuple[List[Sample], List[Sample], List[str], str]:
    allow_download = bool(dataset_cfg.get("allow_hf_download", True))
    dataset_name = str(dataset_cfg["name"])
    dataset_config = dataset_cfg.get("config")
    max_train_samples = int(dataset_cfg["max_train_samples"])
    max_eval_samples = int(dataset_cfg["max_eval_samples"])
    text_field = str(dataset_cfg["text_field"])
    label_field = str(dataset_cfg["label_field"])

    if not allow_download:
        train_samples, eval_samples, label_names = load_builtin_samples(max_train_samples, max_eval_samples, seed)
        return train_samples, eval_samples, label_names, "builtin"

    try:
        raw = load_dataset(dataset_name, dataset_config) if dataset_config else load_dataset(dataset_name)
        if "train" in raw:
            train_split = raw["train"]
        else:
            train_split = raw[next(iter(raw.keys()))]
        if "validation" in raw:
            eval_split = raw["validation"]
        elif "validation_matched" in raw:
            eval_split = raw["validation_matched"]
        elif "test" in raw:
            eval_split = raw["test"]
        else:
            eval_split = raw[next(iter(raw.keys()))]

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
        features = getattr(train_split, "features", None)
        label_names = None
        if features is not None and label_field in features and getattr(features[label_field], "names", None):
            label_names = list(features[label_field].names)
        if not label_names:
            label_names = [str(i) for i in sorted({s.label for s in train_samples + eval_samples})]
        return train_samples, eval_samples, label_names, f"hf:{dataset_name}"
    except Exception as exc:
        print(f"[warn] Falling back to builtin dataset because '{dataset_name}' failed: {exc}")
        train_samples, eval_samples, label_names = load_builtin_samples(max_train_samples, max_eval_samples, seed)
        return train_samples, eval_samples, label_names, "builtin"


class SimpleTokenizer:
    def __init__(self, vocab: Dict[str, int], max_length: int):
        self.vocab = vocab
        self.max_length = max_length
        self.pad_token = "[PAD]"
        self.unk_token = "[UNK]"
        self.pad_token_id = self.vocab[self.pad_token]
        self.unk_token_id = self.vocab[self.unk_token]
        self.id_to_token = {idx: tok for tok, idx in vocab.items()}

    @classmethod
    def build(cls, samples: Sequence[Sample], max_length: int, min_freq: int = 1) -> "SimpleTokenizer":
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

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> List[str]:
        return [self.id_to_token.get(int(idx), self.unk_token) for idx in ids]

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self.convert_ids_to_tokens(ids))


class TextClassificationDataset(Dataset):
    def __init__(self, samples: Sequence[Sample], tokenizer, max_length: int):
        self.samples = list(samples)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        encoded = self.tokenizer(sample.text, truncation=True, padding="max_length", max_length=self.max_length)
        item: Dict[str, torch.Tensor] = {}
        for key, value in encoded.items():
            item[key] = value if isinstance(value, torch.Tensor) else torch.tensor(value)
        item["labels"] = torch.tensor(sample.label, dtype=torch.long)
        item["text"] = sample.text
        return item


def collate_text_batch(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    result: Dict[str, torch.Tensor] = {}
    for key in ["input_ids", "attention_mask", "labels"]:
        result[key] = torch.stack([item[key] for item in batch], dim=0)
    result["text"] = [item["text"] for item in batch]
    return result
