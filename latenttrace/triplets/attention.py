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


@torch.no_grad()
def _forward_head_patch_bg_l2(
    pairs: Sequence[Tuple[str, Path, Path]],
    verified: VerifiedSiglipBackbone,
    target_heads: Optional[Sequence[Tuple[int, int]]] = None,
    diff_threshold: float = 20.0,
) -> Tuple[float, float]:
    """Patch target (layer, head) slices at self_attn.out_proj from ORIGINAL into LOCAL_EDIT.

    Returns (mean_bg_final_l2, mean_edit_final_l2).
    """
    from collections import defaultdict

    vm = verified.backbone.vision_model
    model_dtype = next(vm.parameters()).dtype
    start_tok = 1 if verified.spec.has_cls_token else 0
    num_heads = int(verified.encoder_layers[0].self_attn.num_heads)
    head_dim = verified.spec.hidden_size // num_heads

    heads_by_layer: Dict[int, List[int]] = defaultdict(list)
    for l_idx, h_idx in (target_heads or []):
        heads_by_layer[int(l_idx)].append(int(h_idx))

    bg_l2s: List[float] = []
    ed_l2s: List[float] = []

    for _pid, op, ep in pairs:
        with Image.open(op) as im_o_raw, Image.open(ep) as im_e_raw:
            im_o, im_e = im_o_raw.convert("RGB"), im_e_raw.convert("RGB")
            mask = _compute_edit_patch_mask(
                im_o, im_e, image_size=verified.spec.image_size, grid_hw=verified.spec.grid_hw, diff_threshold=diff_threshold
            )
            if mask.all() or (~mask).sum() == 0:
                continue
            orig_px = verified.backbone.processor(images=[im_o], return_tensors="pt")["pixel_values"].to(
                device=verified.device, dtype=model_dtype
            )
            edit_px = verified.backbone.processor(images=[im_e], return_tensors="pt")["pixel_values"].to(
                device=verified.device, dtype=model_dtype
            )

        saved_orig: Dict[int, torch.Tensor] = {}
        cap_handles = []
        for l_idx in heads_by_layer:
            def _make_cap(li: int):
                def _pre(_mod, inp):
                    saved_orig[li] = inp[0].detach()
                return _pre
            cap_handles.append(verified.encoder_layers[l_idx].self_attn.out_proj.register_forward_pre_hook(_make_cap(l_idx)))

        try:
            orig_out = vm(pixel_values=orig_px).last_hidden_state[0, start_tok:, :].float().cpu().numpy()
        finally:
            for h in cap_handles:
                h.remove()

        patch_handles = []
        for l_idx, h_list in heads_by_layer.items():
            def _make_patch(li: int, hs: List[int]):
                def _pre(_mod, inp):
                    x = inp[0].clone()
                    bsz, seqlen, _ = x.shape
                    x_v = x.view(bsz, seqlen, num_heads, head_dim)
                    o_v = saved_orig[li].view(bsz, seqlen, num_heads, head_dim)
                    for h_i in hs:
                        x_v[:, :, h_i, :] = o_v[:, :, h_i, :]
                    return (x_v.view(bsz, seqlen, -1),) + inp[1:]
                return _pre
            patch_handles.append(verified.encoder_layers[l_idx].self_attn.out_proj.register_forward_pre_hook(_make_patch(l_idx, h_list)))

        try:
            edit_out = vm(pixel_values=edit_px).last_hidden_state[0, start_tok:, :].float().cpu().numpy()
        finally:
            for h in patch_handles:
                h.remove()

        patch_l2 = np.linalg.norm(edit_out - orig_out, axis=-1)
        bg_l2s.append(float(patch_l2[~mask].mean()))
        ed_l2s.append(float(patch_l2[mask].mean()))

    return float(np.mean(bg_l2s)), float(np.mean(ed_l2s))


def run_head_patching(
    pairs: Sequence[Tuple[str, Path, Path]],
    verified: VerifiedSiglipBackbone,
    target_heads: Sequence[Tuple[int, int]],
    out_dir: str | Path,
    diff_threshold: float = 20.0,
    n_random_trials: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Experiment 3: Patch target diffuser heads (ORIGINAL -> LOCAL_EDIT) vs. random heads."""
    out_path = ensure_dir(out_dir)
    base_bg, base_ed = _forward_head_patch_bg_l2(pairs, verified, target_heads=None, diff_threshold=diff_threshold)
    tgt_bg, tgt_ed = _forward_head_patch_bg_l2(pairs, verified, target_heads=target_heads, diff_threshold=diff_threshold)

    num_heads = int(verified.encoder_layers[0].self_attn.num_heads)
    rng = np.random.default_rng(seed)
    rand_bgs: List[float] = []
    rand_eds: List[float] = []
    for _ in range(max(1, n_random_trials)):
        r_heads = [(l_idx, int(rng.integers(0, num_heads))) for l_idx, _ in target_heads]
        r_bg, r_ed = _forward_head_patch_bg_l2(pairs, verified, target_heads=r_heads, diff_threshold=diff_threshold)
        rand_bgs.append(r_bg)
        rand_eds.append(r_ed)

    summary = {
        "num_pairs": len(pairs),
        "target_heads": [[int(l), int(h)] for l, h in target_heads],
        "baseline_bg_l2": base_bg,
        "target_patched_bg_l2": tgt_bg,
        "target_bg_l2_drop": float(base_bg - tgt_bg),
        "random_patched_bg_l2_mean": float(np.mean(rand_bgs)),
        "random_bg_l2_drop_mean": float(base_bg - np.mean(rand_bgs)),
        "baseline_edit_l2": base_ed,
        "target_patched_edit_l2": tgt_ed,
        "random_patched_edit_l2_mean": float(np.mean(rand_eds)),
    }
    save_json(summary, out_path / "head_patching.json")
    return summary
