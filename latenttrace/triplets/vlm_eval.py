from __future__ import annotations

import gc
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from ..utils import ensure_dir, save_json
from .ablation import (
    PairInput,
    _group_kfold_indices,
    _rank_fold_neurons_and_norms,
    _resolve_pair_edit_and_sham_masks,
    _sample_norm_matched_random_neurons,
    _scene_bootstrap_ci,
    _unpack_pair,
)


def _get_vision_layers(vlm_model: Any):
    """Locate encoder layers inside PaliGemma's vision_tower."""
    vt = getattr(vlm_model, "vision_tower", None)
    if vt is None and hasattr(vlm_model, "model"):
        vt = getattr(vlm_model.model, "vision_tower", None)
    if vt is None:
        raise ValueError("Could not find `vision_tower` on VLM model")
    vm = getattr(vt, "vision_model", vt)
    return vm.encoder.layers, vm


@torch.no_grad()
def _score_vlm_yes_no_logodds(
    vlm_model: Any,
    processor: Any,
    images: Sequence[Image.Image],
    prompt: str,
    yes_id: int,
    no_id: int,
    device: torch.device,
    model_dtype: torch.dtype,
) -> np.ndarray:
    """Return `log P(yes) - log P(no)` next-token log-odds for each image."""
    prompts = [prompt] * len(images)
    inputs = processor(text=prompts, images=list(images), return_tensors="pt", padding=True)
    inputs = {
        k: (v.to(device=device, dtype=model_dtype) if v.is_floating_point() else v.to(device=device))
        for k, v in inputs.items()
    }
    outputs = vlm_model(**inputs)
    next_logits = outputs.logits[:, -1, :].float()
    log_probs = torch.log_softmax(next_logits, dim=-1)
    return (log_probs[:, yes_id] - log_probs[:, no_id]).cpu().numpy()


@torch.no_grad()
def _stream_vlm_vision_summaries(
    simple_pairs: Sequence[Tuple[str, Path, Path]],
    vlm_model: Any,
    processor: Any,
    prompt: str,
    device: torch.device,
    model_dtype: torch.dtype,
    batch_pairs: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream per-pair ReLU MLP summaries from PaliGemma's vision_tower with O(batch_pairs) RAM."""
    enc_layers, _vm = _get_vision_layers(vlm_model)
    num_layers = len(enc_layers)
    dim = int(enc_layers[0].mlp.fc1.out_features)
    n = len(simple_pairs)

    pos_orig_mean = np.zeros((n, num_layers, dim), dtype=np.float32)
    pos_edit_mean = np.zeros((n, num_layers, dim), dtype=np.float32)
    pos_l2_norm = np.zeros((n, num_layers, dim), dtype=np.float32)

    step = max(1, int(batch_pairs))
    for s in range(0, n, step):
        chunk = simple_pairs[s : s + step]
        bsz = len(chunk)
        imgs: List[Image.Image] = []
        for _pid, op, ep in chunk:
            imgs.append(Image.open(op).convert("RGB"))
            imgs.append(Image.open(ep).convert("RGB"))

        inputs = processor(text=[prompt] * len(imgs), images=imgs, return_tensors="pt", padding=True)
        inputs = {
            k: (v.to(device=device, dtype=model_dtype) if v.is_floating_point() else v.to(device=device))
            for k, v in inputs.items()
        }
        for im in imgs:
            im.close()

        layer_pos_mean: Dict[int, np.ndarray] = {}
        layer_pos_sq: Dict[int, np.ndarray] = {}
        handles = []
        for l_idx in range(num_layers):
            def _make_hook(li: int):
                def _hook(_mod, _inp, out):
                    pos = torch.clamp_min(out.detach().float(), 0.0)
                    layer_pos_mean[li] = pos.mean(dim=1).cpu().numpy()
                    layer_pos_sq[li] = (pos * pos).mean(dim=1).cpu().numpy()
                return _hook
            handles.append(enc_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_hook(l_idx)))

        try:
            _ = vlm_model(**inputs)
        finally:
            for h in handles:
                h.remove()

        for i in range(bsz):
            idx = s + i
            for l_idx in range(num_layers):
                pm = layer_pos_mean[l_idx]
                psq = layer_pos_sq[l_idx]
                pos_orig_mean[idx, l_idx] = pm[2 * i]
                pos_edit_mean[idx, l_idx] = pm[2 * i + 1]
                pos_l2_norm[idx, l_idx] = np.sqrt(0.5 * (psq[2 * i] + psq[2 * i + 1]))

        del inputs, layer_pos_mean, layer_pos_sq

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pos_orig_mean, pos_edit_mean, pos_l2_norm


@torch.no_grad()
def _forward_vlm_region_patch(
    pairs: Sequence[Tuple[str, Path, Path]],
    patch_masks: Sequence[np.ndarray],
    vlm_model: Any,
    processor: Any,
    prompt: str,
    yes_id: int,
    no_id: int,
    patch_neurons: Sequence[Tuple[int, int]],
    device: torch.device,
    model_dtype: torch.dtype,
    batch_pairs: int = 2,
    steering_alpha: float = 0.0,
    generate_samples: int = 0,
) -> Tuple[np.ndarray, List[str]]:
    """Patch (alpha=0) or amplify (alpha>1) (layer, neuron) units inside `patch_masks` on PaliGemma.

    `steering_alpha = 0.0` replaces `LOCAL_EDIT` with `ORIGINAL` (`orig`).
    `steering_alpha > 1.0` amplifies the edit shift: `edit + (alpha - 1) * (edit - orig)`.
    Returns `(edit_logodds, generated_texts_for_first_generate_samples)`.
    """
    enc_layers, _vm = _get_vision_layers(vlm_model)
    patch_by_layer: Dict[int, List[int]] = defaultdict(list)
    for l_idx, n_idx in patch_neurons:
        patch_by_layer[int(l_idx)].append(int(n_idx))

    edit_logodds: List[float] = []
    gen_texts: List[str] = []
    step = max(1, int(batch_pairs))
    for s in range(0, len(pairs), step):
        chunk = pairs[s : s + step]
        chunk_masks = patch_masks[s : s + step]
        orig_imgs = [Image.open(op).convert("RGB") for _pid, op, _ep in chunk]
        edit_imgs = [Image.open(ep).convert("RGB") for _pid, _op, ep in chunk]

        orig_in = processor(text=[prompt] * len(orig_imgs), images=orig_imgs, return_tensors="pt", padding=True)
        edit_in = processor(text=[prompt] * len(edit_imgs), images=edit_imgs, return_tensors="pt", padding=True)
        orig_in = {
            k: (v.to(device=device, dtype=model_dtype) if v.is_floating_point() else v.to(device=device))
            for k, v in orig_in.items()
        }
        edit_in = {
            k: (v.to(device=device, dtype=model_dtype) if v.is_floating_point() else v.to(device=device))
            for k, v in edit_in.items()
        }
        for im in orig_imgs + edit_imgs:
            im.close()

        mask_np = np.stack([np.asarray(m, dtype=bool).ravel() for m in chunk_masks], axis=0)
        mask_t = torch.from_numpy(mask_np).to(device=device)

        saved_orig: Dict[int, torch.Tensor] = {}
        cap_handles = []
        for l_idx in patch_by_layer:
            def _make_cap(li: int):
                def _cap(_mod, _inp, out):
                    saved_orig[li] = out.detach()
                return _cap
            cap_handles.append(enc_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_cap(l_idx)))

        try:
            _ = vlm_model(**orig_in)
        finally:
            for h in cap_handles:
                h.remove()

        int_handles = []
        alpha_f = float(steering_alpha)
        for l_idx, n_list in patch_by_layer.items():
            idx_t = torch.tensor(n_list, dtype=torch.long, device=device)
            def _make_patch(li: int, it: torch.Tensor, mt: torch.Tensor):
                def _hook(_mod, _inp, out):
                    mod = out.clone()
                    sel_cur = mod.index_select(2, it)
                    sel_ref = saved_orig[li].index_select(2, it)
                    if alpha_f == 0.0:
                        target_val = sel_ref
                    else:
                        target_val = sel_cur + (alpha_f - 1.0) * (sel_cur - sel_ref)
                    patched = torch.where(mt.unsqueeze(-1), target_val, sel_cur)
                    mod.index_copy_(2, it, patched)
                    return mod
                return _hook
            int_handles.append(enc_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_patch(l_idx, idx_t, mask_t)))

        try:
            out_e = vlm_model(**edit_in)
            logits_e = out_e.logits[:, -1, :].float()
            lp = torch.log_softmax(logits_e, dim=-1)
            lo = (lp[:, yes_id] - lp[:, no_id]).cpu().numpy()
            edit_logodds.extend([float(x) for x in lo])

            if len(gen_texts) < generate_samples and hasattr(vlm_model, "generate"):
                need = min(len(chunk), generate_samples - len(gen_texts))
                gen_in = {k: v[:need] for k, v in edit_in.items()}
                # Note: mask_t in hook has batch size len(chunk), so slice mask? Only if need == len(chunk)
                if need == len(chunk):
                    gen_ids = vlm_model.generate(**gen_in, max_new_tokens=12, do_sample=False)
                    in_len = int(gen_in["input_ids"].shape[1]) if "input_ids" in gen_in else 0
                    for gi in range(need):
                        txt = processor.tokenizer.decode(gen_ids[gi, in_len:], skip_special_tokens=True).strip()
                        gen_texts.append(txt)
        finally:
            for h in int_handles:
                h.remove()

    return np.asarray(edit_logodds, dtype=np.float64), gen_texts


def run_paligemma_vlm_intervention(
    pairs: Sequence[PairInput],
    vlm_model: Any,
    processor: Any,
    out_dir: str | Path,
    k_list: Sequence[int] = (50, 150, 300),
    steering_alphas: Sequence[float] = (2.0, 5.0, 10.0),
    prompt: str = "<image> Has this image been edited or manipulated? Answer yes or no.",
    diff_threshold: float = 20.0,
    n_folds: int = 5,
    n_random_trials: int = 2,
    n_boot: int = 500,
    batch_pairs: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Downstream PaliGemma VLM test: fold-isolated vision_tower patching vs norm-matched random & no-intervention."""
    out_path = ensure_dir(out_dir)
    unpacked = [_unpack_pair(p) for p in pairs]
    n = len(unpacked)
    if n < 2:
        raise ValueError(f"run_paligemma_vlm_intervention requires at least 2 pairs; got {n}")

    simple_pairs = [(pid, op, ep) for pid, op, ep, _mp, _sid in unpacked]
    scene_ids = [sid for _pid, _op, _ep, _mp, sid in unpacked]

    enc_layers, vm = _get_vision_layers(vlm_model)
    num_layers = len(enc_layers)
    dim = int(enc_layers[0].mlp.fc1.out_features)
    image_size = int(getattr(getattr(vm, "config", None), "image_size", 224))
    patch_size = int(getattr(getattr(vm, "config", None), "patch_size", 16))
    gh = gw = max(1, image_size // patch_size)

    device = next(vlm_model.parameters()).device
    model_dtype = next(vlm_model.parameters()).dtype

    tok = processor.tokenizer
    yes_id = int(tok.encode("yes", add_special_tokens=False)[0])
    no_id = int(tok.encode("no", add_special_tokens=False)[0])

    rng = np.random.default_rng(seed)
    edit_masks: List[np.ndarray] = []
    for _pid, op, ep, mp, _sid in unpacked:
        em, _sm, _src = _resolve_pair_edit_and_sham_masks(
            orig_path=op,
            edit_path=ep,
            mask_path=mp,
            image_size=image_size,
            grid_hw=(gh, gw),
            diff_threshold=diff_threshold,
            rng=rng,
        )
        edit_masks.append(em)

    # 1. Clean VLM judgments (no-intervention baseline) on ORIGINAL and LOCAL_EDIT
    clean_orig_lo = np.zeros(n, dtype=np.float64)
    clean_edit_lo = np.zeros(n, dtype=np.float64)
    step = max(1, int(batch_pairs))
    for s in range(0, n, step):
        chunk = simple_pairs[s : s + step]
        o_imgs = [Image.open(op).convert("RGB") for _pid, op, _ep in chunk]
        e_imgs = [Image.open(ep).convert("RGB") for _pid, _op, ep in chunk]
        clean_orig_lo[s : s + len(chunk)] = _score_vlm_yes_no_logodds(
            vlm_model, processor, o_imgs, prompt, yes_id, no_id, device, model_dtype
        )
        clean_edit_lo[s : s + len(chunk)] = _score_vlm_yes_no_logodds(
            vlm_model, processor, e_imgs, prompt, yes_id, no_id, device, model_dtype
        )
        for im in o_imgs + e_imgs:
            im.close()

    # 2. Stream vision_tower ReLU summaries and rank cells strictly per training fold
    pos_orig_mean, pos_edit_mean, pos_l2_norm = _stream_vlm_vision_summaries(
        simple_pairs, vlm_model, processor, prompt, device, model_dtype, batch_pairs=batch_pairs
    )
    splits = _group_kfold_indices(scene_ids=scene_ids, n_folds=n_folds, seed=seed)
    fold_rankings: List[List[Tuple[int, int, float]]] = []
    fold_norms: List[np.ndarray] = []
    for tr_idx, _te_idx in splits:
        ranked_tr, _d, norm_tr = _rank_fold_neurons_and_norms(pos_orig_mean, pos_edit_mean, pos_l2_norm, tr_idx)
        fold_rankings.append(ranked_tr)
        fold_norms.append(norm_tr)

    # 3. Evaluate fixed fold-selected intervention vs norm-matched random on held-out pairs
    n_trials = max(1, int(n_random_trials))
    sweep: List[Dict[str, Any]] = []
    for k in k_list:
        k_eff = min(int(k), num_layers * dim)
        tgt_lo = np.zeros(n, dtype=np.float64)
        rand_lo = np.zeros((n_trials, n), dtype=np.float64)

        for fold_i, (_tr_idx, te_idx) in enumerate(splits):
            targets = [(l, u) for l, u, _ in fold_rankings[fold_i][:k_eff]]
            target_set = set(targets)
            te_pairs = [simple_pairs[int(i)] for i in te_idx]
            te_masks = [edit_masks[int(i)] for i in te_idx]

            tgt_lo[te_idx], _ = _forward_vlm_region_patch(
                te_pairs, te_masks, vlm_model, processor, prompt, yes_id, no_id, targets, device, model_dtype, batch_pairs,
                steering_alpha=0.0,
            )
            for t_i in range(n_trials):
                rcells = _sample_norm_matched_random_neurons(targets, fold_norms[fold_i], target_set, rng)
                rand_lo[t_i, te_idx], _ = _forward_vlm_region_patch(
                    te_pairs, te_masks, vlm_model, processor, prompt, yes_id, no_id, rcells, device, model_dtype, batch_pairs,
                    steering_alpha=0.0,
                )

        tgt_drop = clean_edit_lo - tgt_lo
        rand_drop = clean_edit_lo - rand_lo.mean(axis=0)
        excess = tgt_drop - rand_drop
        clean_yes_mask = clean_edit_lo > 0.0
        tgt_flip = float((tgt_lo[clean_yes_mask] <= 0.0).mean()) if clean_yes_mask.any() else 0.0
        rand_flip = float(
            np.mean([(rand_lo[t_i, clean_yes_mask] <= 0.0).mean() if clean_yes_mask.any() else 0.0 for t_i in range(n_trials)])
        )

        sweep.append(
            {
                "k": k_eff,
                "target_edit_logodds_drop": float(tgt_drop.mean()),
                "target_edit_logodds_drop_ci95": list(_scene_bootstrap_ci(tgt_drop, scene_ids, n_boot=n_boot, seed=seed)),
                "norm_matched_random_logodds_drop": float(rand_drop.mean()),
                "excess_logodds_drop_vs_norm_random": float(excess.mean()),
                "excess_logodds_drop_vs_norm_random_ci95": list(_scene_bootstrap_ci(excess, scene_ids, n_boot=n_boot, seed=seed)),
                "target_yes_to_no_flip_rate": tgt_flip,
                "random_yes_to_no_flip_rate": rand_flip,
            }
        )

    # 4. N-fold steering / amplification sweep on largest k in k_list
    steering_sweep: List[Dict[str, Any]] = []
    if steering_alphas and k_list:
        k_steer = min(int(max(k_list)), num_layers * dim)
        for alpha in steering_alphas:
            alpha_f = float(alpha)
            st_tgt_lo = np.zeros(n, dtype=np.float64)
            st_rand_lo = np.zeros(n, dtype=np.float64)
            sample_texts: List[str] = []
            for fold_i, (_tr_idx, te_idx) in enumerate(splits):
                targets = [(l, u) for l, u, _ in fold_rankings[fold_i][:k_steer]]
                rcells = _sample_norm_matched_random_neurons(targets, fold_norms[fold_i], set(targets), rng)
                te_pairs = [simple_pairs[int(i)] for i in te_idx]
                te_masks = [edit_masks[int(i)] for i in te_idx]
                st_tgt_lo[te_idx], texts = _forward_vlm_region_patch(
                    te_pairs, te_masks, vlm_model, processor, prompt, yes_id, no_id, targets,
                    device, model_dtype, batch_pairs, steering_alpha=alpha_f,
                    generate_samples=(4 - len(sample_texts)) if len(sample_texts) < 4 else 0,
                )
                sample_texts.extend(texts)
                st_rand_lo[te_idx], _ = _forward_vlm_region_patch(
                    te_pairs, te_masks, vlm_model, processor, prompt, yes_id, no_id, rcells,
                    device, model_dtype, batch_pairs, steering_alpha=alpha_f,
                )
            tgt_shift = st_tgt_lo - clean_edit_lo
            rand_shift = st_rand_lo - clean_edit_lo
            steering_sweep.append(
                {
                    "k": k_steer,
                    "alpha": alpha_f,
                    "target_steered_yes_rate": float((st_tgt_lo > 0.0).mean()),
                    "random_steered_yes_rate": float((st_rand_lo > 0.0).mean()),
                    "target_logodds_shift": float(tgt_shift.mean()),
                    "target_logodds_shift_ci95": list(_scene_bootstrap_ci(tgt_shift, scene_ids, n_boot=n_boot, seed=seed)),
                    "random_logodds_shift": float(rand_shift.mean()),
                    "excess_shift_vs_norm_random": float((tgt_shift - rand_shift).mean()),
                    "sample_generated_texts": sample_texts[:4],
                }
            )

    summary = {
        "protocol": "paligemma_downstream_vlm_intervention_v1",
        "num_pairs": n,
        "num_unique_scenes": len(set(scene_ids)),
        "vision_layers": num_layers,
        "vision_mlp_dim": dim,
        "clean_original_yes_rate": float((clean_orig_lo > 0.0).mean()),
        "clean_edit_yes_rate": float((clean_edit_lo > 0.0).mean()),
        "clean_original_mean_logodds": float(clean_orig_lo.mean()),
        "clean_edit_mean_logodds": float(clean_edit_lo.mean()),
        "vlm_intervention_sweep": sweep,
        "vlm_steering_amplification_sweep": steering_sweep,
    }
    save_json(summary, out_path / "paligemma_vlm_intervention.json")
    return summary
