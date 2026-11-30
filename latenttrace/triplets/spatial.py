from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..utils import ensure_dir, save_json
from .schema import TripletRecord
from .stats import bootstrap_ci_mean


def build_patch_mask(
    record: TripletRecord,
    grid_hw: Tuple[int, int],
    image_size: int,
) -> Optional[np.ndarray]:
    """Map triplet edit mask or bounding box to a boolean patch mask of shape (H_p * W_p,)."""
    gh, gw = grid_hw
    if record.mask_path is not None and record.mask_path.exists():
        with Image.open(record.mask_path) as im:
            resized = im.convert("L").resize((gw, gh), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
        mask = (arr > 0.25).ravel()
        if mask.any():
            return mask

    if record.bbox_xyxy is not None:
        x1, y1, x2, y2 = record.bbox_xyxy
        if record.bbox_format == "pixel":
            with Image.open(record.original_path) as im:
                w, h = im.size
            x1, x2 = x1 / max(1, w), x2 / max(1, w)
            y1, y2 = y1 / max(1, h), y2 / max(1, h)
        # Patch centers in normalized [0, 1] coordinates
        xs = (np.arange(gw, dtype=np.float32) + 0.5) / gw
        ys = (np.arange(gh, dtype=np.float32) + 0.5) / gh
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        mask = ((xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)).ravel()
        if mask.any():
            return mask

    return None


def _normalized_spatial_entropy(patch_l2: np.ndarray) -> float:
    """Normalized Shannon entropy in [0, 1] of patch L2 divergence over the spatial grid."""
    total = float(patch_l2.sum())
    if total <= 1e-12 or patch_l2.size <= 1:
        return 0.0
    p = patch_l2 / total
    p = p[p > 1e-12]
    ent = -float((p * np.log(p)).sum())
    return ent / float(np.log(patch_l2.size))


def compute_spatial_localization(
    records: Sequence[TripletRecord],
    activations_dir: Path,
    hook_point: str,
    grid_hw: Tuple[int, int],
    image_size: int,
    out_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure inside-vs-outside edit-region divergence and spatial entropy across layers."""
    ensure_dir(out_dir)
    if not records:
        raise ValueError("No records provided for spatial localization")

    with np.load(activations_dir / f"{records[0].triplet_id}.npz") as first:
        num_layers, num_patches, _ = first[f"original__{hook_point}"].shape

    entropies_local = np.zeros((len(records), num_layers), dtype=np.float32)
    entropies_full = np.zeros((len(records), num_layers), dtype=np.float32)
    mean_patch_map_local = np.zeros((num_layers, num_patches), dtype=np.float64)

    inside_rows: List[np.ndarray] = []
    outside_rows: List[np.ndarray] = []
    ratio_rows: List[np.ndarray] = []

    for idx, rec in enumerate(records):
        with np.load(activations_dir / f"{rec.triplet_id}.npz") as z:
            orig = z[f"original__{hook_point}"].astype(np.float32)
            loc = z[f"local_edit__{hook_point}"].astype(np.float32)
            full = z[f"full_generation__{hook_point}"].astype(np.float32)

        patch_l2_loc = np.linalg.norm(loc - orig, axis=-1)   # (L, P)
        patch_l2_full = np.linalg.norm(full - orig, axis=-1) # (L, P)
        mean_patch_map_local += patch_l2_loc

        for l_idx in range(num_layers):
            entropies_local[idx, l_idx] = _normalized_spatial_entropy(patch_l2_loc[l_idx])
            entropies_full[idx, l_idx] = _normalized_spatial_entropy(patch_l2_full[l_idx])

        patch_mask = build_patch_mask(rec, grid_hw=grid_hw, image_size=image_size)
        if patch_mask is not None and patch_mask.any() and (~patch_mask).any():
            in_l2 = patch_l2_loc[:, patch_mask].mean(axis=1)
            out_l2 = patch_l2_loc[:, ~patch_mask].mean(axis=1)
            inside_rows.append(in_l2)
            outside_rows.append(out_l2)
            ratio_rows.append(in_l2 / (out_l2 + 1e-8))

    mean_patch_map_local /= max(1, len(records))
    np.savez(
        out_dir / f"spatial_maps_{hook_point}.npz",
        mean_patch_l2_local_edit=mean_patch_map_local.astype(np.float32),
        entropies_local=entropies_local,
        entropies_full=entropies_full,
    )

    summary: Dict[str, Any] = {
        "hook_point": hook_point,
        "num_triplets": len(records),
        "num_triplets_with_spatial_mask": len(inside_rows),
        "grid_hw": list(grid_hw),
        "entropy_local_edit_mean": [float(x) for x in entropies_local.mean(axis=0)],
        "entropy_full_gen_mean": [float(x) for x in entropies_full.mean(axis=0)],
    }

    if inside_rows:
        in_arr = np.stack(inside_rows, axis=0)
        out_arr = np.stack(outside_rows, axis=0)
        rat_arr = np.stack(ratio_rows, axis=0)
        rat_lo, rat_hi = bootstrap_ci_mean(rat_arr, seed=seed)
        summary["inside_l2_mean"] = [float(x) for x in in_arr.mean(axis=0)]
        summary["outside_l2_mean"] = [float(x) for x in out_arr.mean(axis=0)]
        summary["inside_outside_ratio_mean"] = [float(x) for x in rat_arr.mean(axis=0)]
        summary["inside_outside_ratio_ci95_low"] = [float(x) for x in rat_lo]
        summary["inside_outside_ratio_ci95_high"] = [float(x) for x in rat_hi]

    save_json(summary, out_dir / f"spatial_localization_{hook_point}.json")
    return summary
