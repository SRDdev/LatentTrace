from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .data import VisionSample
from .models import VisionBackboneWrapper
from .utils import ensure_dir, load_json, save_json


def compute_patch_forensic_stats(
    image: Image.Image,
    image_size: int,
    grid_hw: Tuple[int, int],
) -> np.ndarray:
    """Compute 4 low-level forensic descriptors per spatial patch:
    [high_freq_fft_ratio, laplacian_var, rgb_channel_corr, edge_density].
    Returns array of shape (H_p * W_p, 4).
    """
    gh, gw = grid_hw
    if gh == 1 and gw == 1:
        resized = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        patches = [np.asarray(resized, dtype=np.float32)]
    else:
        resized = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
        ph, pw = image_size // gh, image_size // gw
        patches = [
            arr[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw]
            for r in range(gh)
            for c in range(gw)
        ]

    stats = np.zeros((len(patches), 4), dtype=np.float32)
    for idx, p in enumerate(patches):
        gray = p.mean(axis=-1)
        # 1. High-frequency FFT energy ratio
        fft = np.fft.fftshift(np.fft.fft2(gray - gray.mean()))
        mag2 = np.abs(fft) ** 2
        ch, cw = gray.shape[0] // 2, gray.shape[1] // 2
        yy, xx = np.ogrid[: gray.shape[0], : gray.shape[1]]
        radius = np.sqrt((yy - ch) ** 2 + (xx - cw) ** 2)
        cutoff = max(1.0, min(gray.shape) * 0.25)
        hf_ratio = float(mag2[radius >= cutoff].sum() / (mag2.sum() + 1e-8))

        # 2. Laplacian sharpness variance
        if gray.shape[0] >= 3 and gray.shape[1] >= 3:
            lap = (
                -4.0 * gray[1:-1, 1:-1]
                + gray[:-2, 1:-1]
                + gray[2:, 1:-1]
                + gray[1:-1, :-2]
                + gray[1:-1, 2:]
            )
            lap_var = float(np.var(lap))
        else:
            lap_var = 0.0

        # 3. Mean off-diagonal RGB channel correlation
        r_ch, g_ch, b_ch = p[:, :, 0].ravel(), p[:, :, 1].ravel(), p[:, :, 2].ravel()
        rg = np.corrcoef(r_ch, g_ch)[0, 1] if r_ch.std() > 1e-5 and g_ch.std() > 1e-5 else 0.0
        gb = np.corrcoef(g_ch, b_ch)[0, 1] if g_ch.std() > 1e-5 and b_ch.std() > 1e-5 else 0.0
        rgb_corr = float(np.nan_to_num(0.5 * (rg + gb), nan=0.0))

        # 4. Spatial gradient / edge density
        gx = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
        gy = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
        edge_density = float(0.5 * (gx + gy))

        stats[idx] = [hf_ratio, lap_var, rgb_corr, edge_density]
    return stats


def _cache_key(
    split_name: str,
    model_source: str,
    layer_index: int,
    extract_mode: str,
    dataset_source: str,
    n_samples: int,
    seed: int,
) -> str:
    raw = f"{split_name}|{model_source}|{layer_index}|{extract_mode}|{dataset_source}|{n_samples}|{seed}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


class HarvestedPatchSplit:
    """In-memory or shard-backed container for harvested patch activations and forensic metadata."""

    def __init__(
        self,
        activations: torch.Tensor,
        sample_ids: torch.Tensor,
        patch_coords: torch.Tensor,
        patch_stats: torch.Tensor,
        label_a: torch.Tensor,
        label_b: torch.Tensor,
        captions: List[str],
        thumbnail_paths: List[Optional[str]],
        grid_hw: Tuple[int, int],
        cache_dir: Optional[Path] = None,
    ):
        self.activations = activations  # (N_tokens, D) float32 or float16
        self.sample_ids = sample_ids    # (N_tokens,) long
        self.patch_coords = patch_coords  # (N_tokens, 2) long (row, col)
        self.patch_stats = patch_stats  # (N_tokens, 4) float32
        self.label_a = label_a          # (N_samples,) long
        self.label_b = label_b          # (N_samples,) long
        self.captions = captions
        self.thumbnail_paths = thumbnail_paths
        self.grid_hw = grid_hw
        self.cache_dir = cache_dir

    @property
    def num_samples(self) -> int:
        return int(self.label_a.size(0))

    @property
    def num_tokens(self) -> int:
        return int(self.activations.size(0))

    @property
    def hidden_dim(self) -> int:
        return int(self.activations.size(-1)) if self.activations.numel() else 0

    def filter_by_label_a(self, target_label_a: int) -> torch.Tensor:
        """Return float32 activation vectors belonging to samples with `label_a == target_label_a`."""
        mask = (self.label_a[self.sample_ids] == target_label_a)
        return self.activations[mask].float()


def harvest_or_load_split(
    split_name: str,
    samples: Sequence[VisionSample],
    backbone: VisionBackboneWrapper,
    dataset_source: str,
    layer_index: int,
    extract_mode: str,
    batch_size: int,
    seed: int,
    device: torch.device,
    cache_root: str | Path = "cache/activations",
    use_cache: bool = True,
    save_shards: bool = True,
    shard_size_samples: int = 256,
) -> HarvestedPatchSplit:
    """Harvest unpooled patch activations from frozen backbone, caching fp16 shards to disk."""
    key = _cache_key(split_name, backbone.model_source, layer_index, extract_mode, dataset_source, len(samples), seed)
    split_dir = Path(cache_root) / f"{split_name}_{key}"
    meta_path = split_dir / "metadata.json"

    if use_cache and meta_path.exists():
        meta = load_json(meta_path)
        shards = sorted(split_dir.glob("shard_*.pt"))
        if shards and len(shards) == meta["num_shards"]:
            acts = torch.cat([torch.load(s, map_location="cpu", weights_only=True) for s in shards], dim=0)
            tensors = torch.load(split_dir / "tensors.pt", map_location="cpu", weights_only=True)
            print(f"[harvest] loaded cached '{split_name}' split from {split_dir} ({acts.shape[0]} tokens)")
            return HarvestedPatchSplit(
                activations=acts,
                sample_ids=tensors["sample_ids"],
                patch_coords=tensors["patch_coords"],
                patch_stats=tensors["patch_stats"],
                label_a=tensors["label_a"],
                label_b=tensors["label_b"],
                captions=meta["captions"],
                thumbnail_paths=meta["thumbnail_paths"],
                grid_hw=tuple(meta["grid_hw"]),
                cache_dir=split_dir,
            )

    all_acts: List[torch.Tensor] = []
    all_sample_ids: List[torch.Tensor] = []
    all_coords: List[torch.Tensor] = []
    all_stats: List[torch.Tensor] = []
    label_a_list: List[int] = []
    label_b_list: List[int] = []
    captions: List[str] = []
    thumb_paths: List[Optional[str]] = []
    grid_hw: Tuple[int, int] = (1, 1)

    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        imgs = [s.image for s in batch]
        tokens, grid_hw = backbone.extract(imgs, layer_index=layer_index, extract_mode=extract_mode, device=device)
        tokens_cpu = tokens.detach().to(dtype=torch.float16 if device.type == "cuda" else torch.float32, device="cpu")
        gh, gw = grid_hw
        coords = torch.tensor([(r, c) for r in range(gh) for c in range(gw)], dtype=torch.long)

        for i, sample in enumerate(batch):
            sid = start + i
            all_acts.append(tokens_cpu[i])
            all_sample_ids.append(torch.full((tokens_cpu.size(1),), sid, dtype=torch.long))
            all_coords.append(coords)
            p_stats = compute_patch_forensic_stats(sample.image, backbone.image_size, grid_hw)
            all_stats.append(torch.from_numpy(p_stats))
            label_a_list.append(int(sample.label_a))
            label_b_list.append(int(sample.label_b))
            captions.append(sample.caption)
            thumb_paths.append(sample.image_path)

    activations = torch.cat(all_acts, dim=0) if all_acts else torch.empty(0, backbone.hidden_dim)
    sample_ids = torch.cat(all_sample_ids, dim=0) if all_sample_ids else torch.empty(0, dtype=torch.long)
    patch_coords = torch.cat(all_coords, dim=0) if all_coords else torch.empty(0, 2, dtype=torch.long)
    patch_stats = torch.cat(all_stats, dim=0) if all_stats else torch.empty(0, 4)
    label_a_t = torch.tensor(label_a_list, dtype=torch.long)
    label_b_t = torch.tensor(label_b_list, dtype=torch.long)

    if save_shards and len(samples) > 0:
        ensure_dir(split_dir)
        tokens_per_sample = grid_hw[0] * grid_hw[1]
        tokens_per_shard = max(tokens_per_sample, shard_size_samples * tokens_per_sample)
        num_shards = 0
        for s_idx, offset in enumerate(range(0, activations.size(0), tokens_per_shard)):
            torch.save(activations[offset : offset + tokens_per_shard], split_dir / f"shard_{s_idx:03d}.pt")
            num_shards += 1
        torch.save(
            {
                "sample_ids": sample_ids,
                "patch_coords": patch_coords,
                "patch_stats": patch_stats,
                "label_a": label_a_t,
                "label_b": label_b_t,
            },
            split_dir / "tensors.pt",
        )
        save_json(
            {
                "split": split_name,
                "num_samples": len(samples),
                "num_tokens": int(activations.size(0)),
                "hidden_dim": int(activations.size(-1)),
                "grid_hw": list(grid_hw),
                "num_shards": num_shards,
                "captions": captions,
                "thumbnail_paths": thumb_paths,
            },
            meta_path,
        )

    return HarvestedPatchSplit(
        activations=activations,
        sample_ids=sample_ids,
        patch_coords=patch_coords,
        patch_stats=patch_stats,
        label_a=label_a_t,
        label_b=label_b_t,
        captions=captions,
        thumbnail_paths=thumb_paths,
        grid_hw=grid_hw,
        cache_dir=split_dir if save_shards else None,
    )
