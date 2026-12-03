from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from ..utils import ensure_dir, save_json
from .model import VerifiedSiglipBackbone


def _compute_edit_patch_mask(
    orig_img: Image.Image,
    edit_img: Image.Image,
    image_size: int,
    grid_hw: Tuple[int, int],
    diff_threshold: float = 20.0,
) -> np.ndarray:
    """Compute boolean patch mask (H_p * W_p,) where pixels changed significantly."""
    gh, gw = grid_hw
    ph, pw = image_size // gh, image_size // gw
    a = np.asarray(orig_img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR), dtype=np.float32)
    b = np.asarray(edit_img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR), dtype=np.float32)
    pdiff = np.abs(b - a).mean(axis=-1)  # (H, W)
    patch_diff = pdiff.reshape(gh, ph, gw, pw).mean(axis=(1, 3)).ravel()
    mask = patch_diff > float(diff_threshold)
    if not mask.any():
        # Fallback to top-25% most changed patches if threshold is strict
        k = max(1, patch_diff.size // 4)
        idx = np.argpartition(patch_diff, -k)[-k:]
        mask = np.zeros_like(patch_diff, dtype=bool)
        mask[idx] = True
    return mask


@torch.no_grad()
def analyze_attention_diffusion(
    pairs: Sequence[Tuple[str, Path, Path]],
    verified: VerifiedSiglipBackbone,
    out_dir: str | Path,
    diff_threshold: float = 20.0,
    top_k_heads: int = 15,
) -> Dict[str, Any]:
    """Measure per-(layer, head) background->edited-region attention & map shifts.

    `pairs`: sequence of (pair_id, original_path, local_edit_path).
    """
    out_path = ensure_dir(out_dir)
    vm = verified.backbone.vision_model
    if hasattr(vm, "set_attn_implementation"):
        try:
            vm.set_attn_implementation("eager")
        except Exception:
            pass
    elif hasattr(vm, "config") and hasattr(vm.config, "_attn_implementation"):
        try:
            vm.config._attn_implementation = "eager"
        except Exception:
            pass

    model_dtype = next(vm.parameters()).dtype
    num_layers = verified.spec.num_layers
    grid_hw = verified.spec.grid_hw
    image_size = verified.spec.image_size

    bg_to_edit_orig_sum: Optional[np.ndarray] = None
    bg_to_edit_edit_sum: Optional[np.ndarray] = None
    attn_shift_sum: Optional[np.ndarray] = None
    valid_pairs = 0
    num_heads = 0

    for _pid, orig_p, edit_p in pairs:
        with Image.open(orig_p) as im_o_raw, Image.open(edit_p) as im_e_raw:
            im_o = im_o_raw.convert("RGB")
            im_e = im_e_raw.convert("RGB")
            mask = _compute_edit_patch_mask(
                im_o, im_e, image_size=image_size, grid_hw=grid_hw, diff_threshold=diff_threshold
            )
            if mask.all() or (~mask).sum() == 0:
                continue

            inputs = verified.backbone.processor(images=[im_o, im_e], return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=verified.device, dtype=model_dtype)
            out = vm(pixel_values=pixel_values, output_attentions=True)

        attentions = getattr(out, "attentions", None)
        if not attentions or attentions[0] is None:
            raise RuntimeError(
                "Model did not return attention weights; eager attention is required for output_attentions=True"
            )

        if bg_to_edit_orig_sum is None:
            num_heads = int(attentions[0].size(1))
            bg_to_edit_orig_sum = np.zeros((num_layers, num_heads), dtype=np.float64)
            bg_to_edit_edit_sum = np.zeros((num_layers, num_heads), dtype=np.float64)
            attn_shift_sum = np.zeros((num_layers, num_heads), dtype=np.float64)

        ed_idx = np.where(mask)[0]
        bg_idx = np.where(~mask)[0]
        start_tok = 1 if verified.spec.has_cls_token else 0

        for l_idx, att_l in enumerate(attentions):
            # att_l: (2, H, T, T) -> strip CLS if present
            a_o = att_l[0, :, start_tok:, start_tok:].float().cpu().numpy()  # (H, P, P)
            a_e = att_l[1, :, start_tok:, start_tok:].float().cpu().numpy()
            # Total attention paid by each background query token to all edited key tokens
            bg_to_edit_orig_sum[l_idx] += a_o[:, bg_idx, :][:, :, ed_idx].sum(axis=2).mean(axis=1)
            bg_to_edit_edit_sum[l_idx] += a_e[:, bg_idx, :][:, :, ed_idx].sum(axis=2).mean(axis=1)
            attn_shift_sum[l_idx] += np.linalg.norm(a_e - a_o, axis=(1, 2))

        valid_pairs += 1

    if valid_pairs == 0 or bg_to_edit_orig_sum is None or bg_to_edit_edit_sum is None or attn_shift_sum is None:
        raise RuntimeError("No valid pairs with both background and edited patches found")

    orig_mean = bg_to_edit_orig_sum / valid_pairs
    edit_mean = bg_to_edit_edit_sum / valid_pairs
    delta_mean = edit_mean - orig_mean
    shift_mean = attn_shift_sum / valid_pairs

    # Rank heads by absolute change in background->edit attention leakage
    flat_abs = np.abs(delta_mean).ravel()
    k = min(top_k_heads, flat_abs.size)
    top_idx = np.argpartition(flat_abs, -k)[-k:]
    top_idx = top_idx[np.argsort(-flat_abs[top_idx])]

    top_heads: List[Dict[str, Any]] = []
    for fi in top_idx:
        l_idx, h_idx = divmod(int(fi), num_heads)
        top_heads.append(
            {
                "layer": l_idx,
                "head": h_idx,
                "bg_to_edit_attn_orig": float(orig_mean[l_idx, h_idx]),
                "bg_to_edit_attn_edit": float(edit_mean[l_idx, h_idx]),
                "bg_to_edit_attn_delta": float(delta_mean[l_idx, h_idx]),
                "attn_frobenius_shift": float(shift_mean[l_idx, h_idx]),
            }
        )

    summary = {
        "num_pairs": valid_pairs,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "layer_mean_bg_to_edit_orig": [float(x) for x in orig_mean.mean(axis=1)],
        "layer_mean_bg_to_edit_edit": [float(x) for x in edit_mean.mean(axis=1)],
        "layer_mean_attn_shift": [float(x) for x in shift_mean.mean(axis=1)],
        "top_diffuser_heads": top_heads,
    }
    save_json(summary, out_path / "attention_diffusion.json")
    return summary
