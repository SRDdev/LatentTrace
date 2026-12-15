from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from ..utils import ensure_dir, save_json
from .attention import _compute_edit_patch_mask
from .model import VerifiedSiglipBackbone
from .stats import bootstrap_ci_mean

PairInput = Union[
    Tuple[str, Path, Path],
    Tuple[str, Path, Path, Optional[Path]],
    Tuple[str, Path, Path, Optional[Path], str],
]


def _unpack_pair(item: PairInput) -> Tuple[str, Path, Path, Optional[Path], str]:
    """Normalize pair tuple to (pair_id, orig_path, edit_path, mask_path, scene_id)."""
    if len(item) == 3:
        pid, op, ep = item  # type: ignore[misc]
        return str(pid), Path(op), Path(ep), None, str(pid)
    if len(item) == 4:
        pid, op, ep, mp = item  # type: ignore[misc]
        return str(pid), Path(op), Path(ep), (Path(mp) if mp else None), str(pid)
    pid, op, ep, mp, sid = item  # type: ignore[misc]
    return str(pid), Path(op), Path(ep), (Path(mp) if mp else None), (str(sid) if sid else str(pid))


def _resolve_pair_edit_and_sham_masks(
    orig_path: Path,
    edit_path: Path,
    mask_path: Optional[Path],
    image_size: int,
    grid_hw: Tuple[int, int],
    diff_threshold: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Return (edit_mask, sham_mask, mask_source) of boolean shape (num_patches,).

    `sham_mask` is sampled strictly from unedited background patches (`~edit_mask`)
    with `|sham_mask| == min(|edit_mask|, |~edit_mask|)` to test spatial specificity.
    """
    gh, gw = grid_hw
    edit_mask: Optional[np.ndarray] = None
    mask_source = "pixel_diff"

    if mask_path is not None and mask_path.exists():
        with Image.open(mask_path) as im_m:
            resized = im_m.convert("L").resize((gw, gh), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
        cand = (arr > 0.25).ravel()
        if cand.any() and (~cand).any():
            edit_mask = cand
            mask_source = "ground_truth_mask"

    if edit_mask is None:
        with Image.open(orig_path) as im_o, Image.open(edit_path) as im_e:
            cand = _compute_edit_patch_mask(
                im_o.convert("RGB"),
                im_e.convert("RGB"),
                image_size=image_size,
                grid_hw=grid_hw,
                diff_threshold=diff_threshold,
            )
        if cand.all():
            # Leave at least 25% least-changed patches as background so sham control is well-defined
            with Image.open(orig_path) as im_o, Image.open(edit_path) as im_e:
                a = np.asarray(im_o.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR), dtype=np.float32)
                b = np.asarray(im_e.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR), dtype=np.float32)
            ph, pw = image_size // gh, image_size // gw
            patch_diff = np.abs(b - a).mean(axis=-1).reshape(gh, ph, gw, pw).mean(axis=(1, 3)).ravel()
            keep = max(1, (3 * patch_diff.size) // 4)
            top_idx = np.argpartition(patch_diff, -keep)[-keep:]
            cand = np.zeros_like(patch_diff, dtype=bool)
            cand[top_idx] = True
        edit_mask = cand

    bg_idx = np.where(~edit_mask)[0]
    m = int(edit_mask.sum())
    sham_k = min(m, int(bg_idx.size))
    sham_mask = np.zeros_like(edit_mask, dtype=bool)
    if sham_k > 0:
        chosen = rng.choice(bg_idx, size=sham_k, replace=False)
        sham_mask[chosen] = True
    return edit_mask, sham_mask, mask_source


def _group_kfold_indices(scene_ids: Sequence[str], n_folds: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Split sample indices into K folds grouped by `scene_id` so scenes never leak across folds."""
    unique_scenes = sorted(set(scene_ids))
    n = len(scene_ids)
    if len(unique_scenes) < 2:
        idx = np.arange(n, dtype=np.int64)
        return [(idx, idx)]
    eff_folds = min(int(n_folds), len(unique_scenes))
    kf = KFold(n_splits=eff_folds, shuffle=True, random_state=seed)
    scene_arr = np.asarray(scene_ids)
    unique_arr = np.asarray(unique_scenes)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for tr_s, te_s in kf.split(unique_arr):
        te_set = set(unique_arr[te_s].tolist())
        te_mask = np.asarray([s in te_set for s in scene_arr], dtype=bool)
        tr_idx = np.where(~te_mask)[0]
        te_idx = np.where(te_mask)[0]
        if tr_idx.size > 0 and te_idx.size > 0:
            splits.append((tr_idx, te_idx))
    return splits


def _scene_bootstrap_ci(
    per_pair_values: np.ndarray,
    scene_ids: Sequence[str],
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float]:
    """Bootstrap 95% CI of the mean by resampling unique scenes (cluster bootstrap)."""
    vals = np.asarray(per_pair_values, dtype=np.float64)
    if vals.size == 0:
        return 0.0, 0.0
    scene_to_vals: Dict[str, List[float]] = defaultdict(list)
    for v, sid in zip(vals.tolist(), scene_ids):
        scene_to_vals[str(sid)].append(float(v))
    scene_means = np.asarray([np.mean(vs) for vs in scene_to_vals.values()], dtype=np.float64)
    lo, hi = bootstrap_ci_mean(scene_means, n_boot=n_boot, seed=seed)
    return float(lo), float(hi)


def _scene_bootstrap_auc_ci(
    orig_probs: np.ndarray,
    edit_probs: np.ndarray,
    scene_ids: Sequence[str],
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float]:
    """Cluster-bootstrap 95% CI for paired binary ROC-AUC resampled over unique scenes."""
    unique_scenes = sorted(set(str(s) for s in scene_ids))
    if len(unique_scenes) < 2:
        y = np.concatenate([np.zeros_like(orig_probs), np.ones_like(edit_probs)])
        p = np.concatenate([orig_probs, edit_probs])
        auc = float(roc_auc_score(y, p)) if orig_probs.size > 0 else 0.5
        return auc, auc
    scene_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, sid in enumerate(scene_ids):
        scene_to_idx[str(sid)].append(i)
    grouped = [np.asarray(scene_to_idx[s], dtype=np.int64) for s in unique_scenes]
    rng = np.random.default_rng(seed)
    aucs: List[float] = []
    m = len(grouped)
    for _ in range(max(10, n_boot)):
        sampled = rng.integers(0, m, size=m)
        idx = np.concatenate([grouped[j] for j in sampled])
        y_b = np.concatenate([np.zeros(idx.size, dtype=np.int64), np.ones(idx.size, dtype=np.int64)])
        p_b = np.concatenate([orig_probs[idx], edit_probs[idx]])
        aucs.append(float(roc_auc_score(y_b, p_b)))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


class FrozenPairedProbeSuite:
    """K-fold LogisticRegression probes trained ONCE on clean pairs and frozen for causal eval."""

    def __init__(self, orig_emb: np.ndarray, edit_emb: np.ndarray, n_folds: int = 5, seed: int = 42):
        self.n = orig_emb.shape[0]
        self.folds = min(n_folds, max(2, self.n))
        self.fold_models: List[Tuple[np.ndarray, LogisticRegression]] = []

        if self.n >= 2:
            kf = KFold(n_splits=self.folds, shuffle=True, random_state=seed)
            for tr, te in kf.split(np.arange(self.n)):
                x_tr = np.vstack([orig_emb[tr], edit_emb[tr]])
                y_tr = np.concatenate([np.zeros(len(tr)), np.ones(len(tr))])
                clf = LogisticRegression(max_iter=500, random_state=seed)
                clf.fit(x_tr, y_tr)
                self.fold_models.append((te, clf))

        self.clean_orig_emb = orig_emb
        self.clean_metrics = self.evaluate(orig_emb, edit_emb)

    def evaluate(self, orig_emb: np.ndarray, edit_emb: np.ndarray) -> Dict[str, Any]:
        if not self.fold_models:
            return {"probe_auc": 0.5, "mean_edit_logit": 0.0, "edit_pred_rate": 0.5}
        y_all = np.concatenate([np.zeros(self.n, dtype=np.int64), np.ones(self.n, dtype=np.int64)])
        oof_probs = np.zeros(2 * self.n, dtype=np.float64)
        edit_logits = np.zeros(self.n, dtype=np.float64)
        for te, clf in self.fold_models:
            p_o = clf.predict_proba(orig_emb[te])[:, 1]
            p_e = clf.predict_proba(edit_emb[te])[:, 1]
            l_e = clf.decision_function(edit_emb[te])
            oof_probs[te] = p_o
            oof_probs[te + self.n] = p_e
            edit_logits[te] = l_e
        return {
            "probe_auc": float(roc_auc_score(y_all, oof_probs)),
            "mean_edit_logit": float(edit_logits.mean()),
            "edit_pred_rate": float((oof_probs[self.n :] >= 0.5).mean()),
            "_edit_probs": oof_probs[self.n :],
        }


@torch.no_grad()
def _forward_paired_with_patch(
    pairs: Sequence[Tuple[str, Path, Path]],
    verified: VerifiedSiglipBackbone,
    patch_layers: Optional[Sequence[int]] = None,
    patch_neurons: Optional[Sequence[Tuple[int, int]]] = None,
    ablate_neurons: Optional[Sequence[Tuple[int, int]]] = None,
    ablate_mode: str = "zero",
    batch_pairs: int = 4,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run paired forward passes with optional ORIGINAL->LOCAL_EDIT patching or ablation."""
    vm = verified.backbone.vision_model
    model_dtype = next(vm.parameters()).dtype
    start_tok = 1 if verified.spec.has_cls_token else 0

    patch_layer_set = set(int(l) for l in (patch_layers or []))
    patch_by_layer: Dict[int, List[int]] = defaultdict(list)
    for l_idx, n_idx in (patch_neurons or []):
        patch_by_layer[int(l_idx)].append(int(n_idx))

    ablate_by_layer: Dict[int, List[int]] = defaultdict(list)
    for l_idx, n_idx in (ablate_neurons or []):
        ablate_by_layer[int(l_idx)].append(int(n_idx))

    orig_list: List[np.ndarray] = []
    edit_list: List[np.ndarray] = []
    l2_vals: List[float] = []

    for s in range(0, len(pairs), max(1, batch_pairs)):
        chunk = pairs[s : s + max(1, batch_pairs)]
        orig_imgs = [Image.open(op).convert("RGB") for _pid, op, _ep in chunk]
        edit_imgs = [Image.open(ep).convert("RGB") for _pid, _op, ep in chunk]
        orig_px = verified.backbone.processor(images=orig_imgs, return_tensors="pt")["pixel_values"].to(
            device=verified.device, dtype=model_dtype
        )
        edit_px = verified.backbone.processor(images=edit_imgs, return_tensors="pt")["pixel_values"].to(
            device=verified.device, dtype=model_dtype
        )
        for im in orig_imgs + edit_imgs:
            im.close()

        # 1. Capture ORIGINAL MLP activations if patching is requested
        saved_orig: Dict[int, torch.Tensor] = {}
        cap_handles = []
        needed_capture = patch_layer_set | set(patch_by_layer.keys())
        for l_idx in needed_capture:
            def _make_cap(li: int):
                def _cap(_mod, _inp, out):
                    saved_orig[li] = out.detach()
                return _cap
            cap_handles.append(verified.encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_cap(l_idx)))

        try:
            orig_out = vm(pixel_values=orig_px).last_hidden_state[:, start_tok:, :].float().cpu().numpy()
        finally:
            for h in cap_handles:
                h.remove()

        # 2. Run LOCAL_EDIT with patching / ablation hooks
        int_handles = []
        for l_idx in patch_layer_set:
            def _make_layer_patch(li: int):
                def _hook(_mod, _inp, out):
                    return saved_orig[li]
                return _hook
            int_handles.append(verified.encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_layer_patch(l_idx)))

        for l_idx, n_list in patch_by_layer.items():
            if l_idx in patch_layer_set:
                continue
            idx_t = torch.tensor(n_list, dtype=torch.long, device=verified.device)
            def _make_neuron_patch(li: int, it: torch.Tensor):
                def _hook(_mod, _inp, out):
                    mod = out.clone()
                    mod[:, :, it] = saved_orig[li][:, :, it]
                    return mod
                return _hook
            int_handles.append(verified.encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_neuron_patch(l_idx, idx_t)))

        for l_idx, n_list in ablate_by_layer.items():
            idx_t = torch.tensor(n_list, dtype=torch.long, device=verified.device)
            def _make_ablate(it: torch.Tensor):
                def _hook(_mod, _inp, out):
                    mod = out.clone()
                    if ablate_mode == "mean":
                        mod[:, :, it] = mod[:, :, it].mean(dim=(0, 1), keepdim=True)
                    else:
                        mod[:, :, it] = 0.0
                    return mod
                return _hook
            int_handles.append(verified.encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_ablate(idx_t)))

        try:
            edit_out = vm(pixel_values=edit_px).last_hidden_state[:, start_tok:, :].float().cpu().numpy()
        finally:
            for h in int_handles:
                h.remove()

        for i in range(len(chunk)):
            a, b = orig_out[i], edit_out[i]
            orig_list.append(a.mean(axis=0))
            edit_list.append(b.mean(axis=0))
            l2_vals.append(float(np.linalg.norm(b - a, axis=-1).mean()))

    return np.stack(orig_list, axis=0), np.stack(edit_list, axis=0), float(np.mean(l2_vals))


@torch.no_grad()
def rank_positive_neurons_on_pairs(
    pairs: Sequence[Tuple[str, Path, Path]],
    verified: VerifiedSiglipBackbone,
    batch_pairs: int = 4,
) -> List[Tuple[int, int, float]]:
    """Rank (layer, neuron) by positive-only ReLU paired Cohen's d directly on `pairs`."""
    from .extractor import extract_batch_hooks

    n = len(pairs)
    num_layers = verified.spec.num_layers
    dim = verified.spec.intermediate_size
    pos_deltas = np.zeros((n, num_layers, dim), dtype=np.float32)
    pos_a_sum = np.zeros((num_layers, dim), dtype=np.float64)
    pos_b_sum = np.zeros((num_layers, dim), dtype=np.float64)

    for s in range(0, n, max(1, batch_pairs)):
        chunk = pairs[s : s + max(1, batch_pairs)]
        imgs: List[Image.Image] = []
        for _pid, op, ep in chunk:
            imgs.append(Image.open(op).convert("RGB"))
            imgs.append(Image.open(ep).convert("RGB"))
        acts = extract_batch_hooks(verified, imgs, hook_points=("mlp_act",), storage_dtype=np.float32)["mlp_act"]
        for im in imgs:
            im.close()
        for i in range(len(chunk)):
            a_pos = np.maximum(acts[2 * i], 0.0).mean(axis=1)
            b_pos = np.maximum(acts[2 * i + 1], 0.0).mean(axis=1)
            pos_a_sum += a_pos
            pos_b_sum += b_pos
            pos_deltas[s + i] = b_pos - a_pos

    mean_d = pos_deltas.mean(axis=0)
    std_d = pos_deltas.std(axis=0, ddof=1) + 1e-8 if n > 1 else np.ones_like(mean_d)
    d_val = mean_d / std_d
    active = np.maximum(pos_a_sum / n, pos_b_sum / n) >= 0.01
    score = np.where(active, np.abs(d_val), 0.0)
    order = np.argsort(-score.ravel())
    ranked: List[Tuple[int, int, float]] = []
    for fi in order:
        l_idx, n_idx = divmod(int(fi), dim)
        ranked.append((l_idx, n_idx, float(d_val[l_idx, n_idx])))
    return ranked


def run_layer_and_neuron_patching(
    pairs: Sequence[Tuple[str, Path, Path]],
    verified: VerifiedSiglipBackbone,
    out_dir: str | Path,
    k_list: Sequence[int] = (10, 50, 150, 300),
    n_random_trials: int = 2,
    batch_pairs: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Experiment 2A (Layer Patching) + 2B (Top-k ReLU Neuron Patching Sweep) with a FROZEN probe."""
    out_path = ensure_dir(out_dir)

    # 1. Clean baseline + FREEZE probes
    base_orig, base_edit, base_l2 = _forward_paired_with_patch(pairs, verified, batch_pairs=batch_pairs)
    frozen = FrozenPairedProbeSuite(base_orig, base_edit, seed=seed)
    clean_auc = frozen.clean_metrics["probe_auc"]
    clean_logit = frozen.clean_metrics["mean_edit_logit"]
    clean_pos_mask = frozen.clean_metrics.get("_edit_probs", np.zeros(len(pairs))) >= 0.5

    # 2A. Coarse-to-fine Layer MLP Patching (ORIGINAL -> LOCAL_EDIT)
    layer_results: List[Dict[str, Any]] = []
    for l_idx in range(verified.spec.num_layers):
        _, p_edit, p_l2 = _forward_paired_with_patch(
            pairs, verified, patch_layers=[l_idx], batch_pairs=batch_pairs
        )
        ev = frozen.evaluate(base_orig, p_edit)
        flips = float((ev["_edit_probs"][clean_pos_mask] < 0.5).mean()) if clean_pos_mask.any() else 0.0
        layer_results.append(
            {
                "layer": l_idx,
                "frozen_probe_auc": ev["probe_auc"],
                "auc_drop": float(clean_auc - ev["probe_auc"]),
                "logit_drop": float(clean_logit - ev["mean_edit_logit"]),
                "flip_rate": flips,
                "final_l2": p_l2,
                "final_l2_drop": float(base_l2 - p_l2),
            }
        )

    # 2B. Rank positive ReLU neurons directly on `pairs` and sweep k
    ranked_neurons = rank_positive_neurons_on_pairs(pairs, verified, batch_pairs=batch_pairs)
    rng = np.random.default_rng(seed)
    mlp_dim = verified.spec.intermediate_size
    sweep_results: List[Dict[str, Any]] = []

    for k in k_list:
        k_eff = min(int(k), len(ranked_neurons))
        targets = [(l, n) for l, n, _ in ranked_neurons[:k_eff]]
        _, p_edit, p_l2 = _forward_paired_with_patch(
            pairs, verified, patch_neurons=targets, batch_pairs=batch_pairs
        )
        ev = frozen.evaluate(base_orig, p_edit)
        flips = float((ev["_edit_probs"][clean_pos_mask] < 0.5).mean()) if clean_pos_mask.any() else 0.0

        rand_auc_drops: List[float] = []
        rand_logit_drops: List[float] = []
        for _ in range(max(1, n_random_trials)):
            rand_t = [(l, int(rng.integers(0, mlp_dim))) for l, _ in targets]
            _, r_edit, _ = _forward_paired_with_patch(
                pairs, verified, patch_neurons=rand_t, batch_pairs=batch_pairs
            )
            r_ev = frozen.evaluate(base_orig, r_edit)
            rand_auc_drops.append(float(clean_auc - r_ev["probe_auc"]))
            rand_logit_drops.append(float(clean_logit - r_ev["mean_edit_logit"]))

        sweep_results.append(
            {
                "k": k_eff,
                "frozen_probe_auc": ev["probe_auc"],
                "target_auc_drop": float(clean_auc - ev["probe_auc"]),
                "target_logit_drop": float(clean_logit - ev["mean_edit_logit"]),
                "target_flip_rate": flips,
                "random_auc_drop_mean": float(np.mean(rand_auc_drops)),
                "random_logit_drop_mean": float(np.mean(rand_logit_drops)),
                "final_l2": p_l2,
                "final_l2_drop": float(base_l2 - p_l2),
            }
        )

    summary = {
        "num_pairs": len(pairs),
        "clean_frozen_probe_auc": clean_auc,
        "clean_mean_edit_logit": clean_logit,
        "clean_final_l2": base_l2,
        "layer_patching": layer_results,
        "top_10_relu_neurons": [[int(l), int(n), round(d, 4)] for l, n, d in ranked_neurons[:10]],
        "neuron_patching_sweep": sweep_results,
    }
    save_json(summary, out_path / "causal_patching.json")
    return summary


def run_causal_ablation(
    pairs: Sequence[Tuple[str, Path, Path]],
    verified: VerifiedSiglipBackbone,
    target_neurons: Sequence[Tuple[int, int]],
    out_dir: str | Path,
    ablate_mode: str = "zero",
    n_random_trials: int = 3,
    batch_pairs: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare baseline vs. target-neuron ablation vs. random-neuron ablation using a FROZEN probe."""
    out_path = ensure_dir(out_dir)
    if not target_neurons:
        raise ValueError("target_neurons must be non-empty")

    base_orig, base_edit, base_l2 = _forward_paired_with_patch(pairs, verified, batch_pairs=batch_pairs)
    frozen = FrozenPairedProbeSuite(base_orig, base_edit, seed=seed)
    base_auc = frozen.clean_metrics["probe_auc"]
    base_logit = frozen.clean_metrics["mean_edit_logit"]

    _, tgt_edit, tgt_l2 = _forward_paired_with_patch(
        pairs, verified, ablate_neurons=target_neurons, ablate_mode=ablate_mode, batch_pairs=batch_pairs
    )
    tgt_ev = frozen.evaluate(base_orig, tgt_edit)

    rng = np.random.default_rng(seed)
    mlp_dim = verified.spec.intermediate_size
    rand_aucs: List[float] = []
    rand_logits: List[float] = []
    rand_l2s: List[float] = []
    for _ in range(max(1, n_random_trials)):
        rand_targets = [(l_idx, int(rng.integers(0, mlp_dim))) for l_idx, _ in target_neurons]
        _, r_edit, r_l2 = _forward_paired_with_patch(
            pairs, verified, ablate_neurons=rand_targets, ablate_mode=ablate_mode, batch_pairs=batch_pairs
        )
        r_ev = frozen.evaluate(base_orig, r_edit)
        rand_aucs.append(r_ev["probe_auc"])
        rand_logits.append(r_ev["mean_edit_logit"])
        rand_l2s.append(r_l2)

    summary = {
        "num_pairs": len(pairs),
        "ablate_mode": ablate_mode,
        "frozen_probe": True,
        "num_target_neurons": len(target_neurons),
        "target_neurons": [[int(l), int(n)] for l, n in target_neurons],
        "baseline_probe_auc": base_auc,
        "target_ablated_probe_auc": tgt_ev["probe_auc"],
        "target_auc_drop": float(base_auc - tgt_ev["probe_auc"]),
        "target_logit_drop": float(base_logit - tgt_ev["mean_edit_logit"]),
        "random_ablated_probe_auc_mean": float(np.mean(rand_aucs)),
        "random_auc_drop_mean": float(base_auc - np.mean(rand_aucs)),
        "random_logit_drop_mean": float(base_logit - np.mean(rand_logits)),
        "baseline_final_l2": base_l2,
        "target_ablated_final_l2": tgt_l2,
        "random_ablated_final_l2_mean": float(np.mean(rand_l2s)),
    }
    save_json(summary, out_path / "causal_ablation.json")
    return summary


@torch.no_grad()
def _forward_region_neuron_patch(
    pairs: Sequence[Tuple[str, Path, Path]],
    patch_masks: Sequence[np.ndarray],
    verified: VerifiedSiglipBackbone,
    patch_neurons: Sequence[Tuple[int, int]],
    batch_pairs: int = 4,
) -> Tuple[np.ndarray, float]:
    """Patch selected (layer, neuron) units from ORIGINAL into LOCAL_EDIT ONLY on `patch_masks` tokens.

    Returns `(patched_edit_pooled_embeddings, mean_final_l2)`.
    """
    vm = verified.backbone.vision_model
    model_dtype = next(vm.parameters()).dtype
    start_tok = 1 if verified.spec.has_cls_token else 0

    patch_by_layer: Dict[int, List[int]] = defaultdict(list)
    for l_idx, n_idx in patch_neurons:
        patch_by_layer[int(l_idx)].append(int(n_idx))

    edit_list: List[np.ndarray] = []
    l2_vals: List[float] = []

    for s in range(0, len(pairs), max(1, batch_pairs)):
        chunk = pairs[s : s + max(1, batch_pairs)]
        chunk_masks = patch_masks[s : s + max(1, batch_pairs)]
        orig_imgs = [Image.open(op).convert("RGB") for _pid, op, _ep in chunk]
        edit_imgs = [Image.open(ep).convert("RGB") for _pid, _op, ep in chunk]
        orig_px = verified.backbone.processor(images=orig_imgs, return_tensors="pt")["pixel_values"].to(
            device=verified.device, dtype=model_dtype
        )
        edit_px = verified.backbone.processor(images=edit_imgs, return_tensors="pt")["pixel_values"].to(
            device=verified.device, dtype=model_dtype
        )
        for im in orig_imgs + edit_imgs:
            im.close()

        # Boolean mask tensor (B, T) aligned with vision sequence tokens
        bsz = len(chunk)
        num_patches = int(chunk_masks[0].size)
        seq_len = num_patches + start_tok
        mask_np = np.zeros((bsz, seq_len), dtype=bool)
        for bi, m_arr in enumerate(chunk_masks):
            mask_np[bi, start_tok:] = np.asarray(m_arr, dtype=bool).ravel()
        mask_t = torch.from_numpy(mask_np).to(device=verified.device)

        saved_orig: Dict[int, torch.Tensor] = {}
        cap_handles = []
        for l_idx in patch_by_layer:
            def _make_cap(li: int):
                def _cap(_mod, _inp, out):
                    saved_orig[li] = out.detach()
                return _cap
            cap_handles.append(verified.encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_cap(l_idx)))

        try:
            orig_out = vm(pixel_values=orig_px).last_hidden_state[:, start_tok:, :].float().cpu().numpy()
        finally:
            for h in cap_handles:
                h.remove()

        int_handles = []
        for l_idx, n_list in patch_by_layer.items():
            idx_t = torch.tensor(n_list, dtype=torch.long, device=verified.device)
            def _make_region_patch(li: int, it: torch.Tensor, mt: torch.Tensor):
                def _hook(_mod, _inp, out):
                    mod = out.clone()
                    # mt: (B, T) -> broadcast across selected neuron columns
                    sel_cur = mod.index_select(2, it)
                    sel_ref = saved_orig[li].index_select(2, it)
                    patched_cols = torch.where(mt.unsqueeze(-1), sel_ref, sel_cur)
                    mod.index_copy_(2, it, patched_cols)
                    return mod
                return _hook
            int_handles.append(
                verified.encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(
                    _make_region_patch(l_idx, idx_t, mask_t)
                )
            )

        try:
            edit_out = vm(pixel_values=edit_px).last_hidden_state[:, start_tok:, :].float().cpu().numpy()
        finally:
            for h in int_handles:
                h.remove()

        for i in range(bsz):
            a, b = orig_out[i], edit_out[i]
            edit_list.append(b.mean(axis=0))
            l2_vals.append(float(np.linalg.norm(b - a, axis=-1).mean()))

    return np.stack(edit_list, axis=0), float(np.mean(l2_vals))


def _rank_fold_neurons_and_norms(
    pos_orig_mean: np.ndarray,
    pos_edit_mean: np.ndarray,
    pos_l2_norm: np.ndarray,
    tr_idx: np.ndarray,
    min_active_threshold: float = 0.01,
) -> Tuple[List[Tuple[int, int, float]], np.ndarray, np.ndarray]:
    """Rank positive-firing ReLU neurons STRICTLY on training indices `tr_idx`.

    Args:
        pos_orig_mean: (N, L, D) per-pair mean ReLU activation on ORIGINAL.
        pos_edit_mean: (N, L, D) per-pair mean ReLU activation on LOCAL_EDIT.
        pos_l2_norm: (N, L, D) per-pair patch L2 norm of ReLU activations across both images.
        tr_idx: 1D integer training fold indices.

    Returns:
        `(ranked_list, d_val_matrix, tr_norm_matrix)` computed strictly on `tr_idx`.
    """
    n_tr = int(tr_idx.size)
    _, dim = pos_orig_mean.shape[1], pos_orig_mean.shape[2]
    tr_orig = pos_orig_mean[tr_idx]
    tr_edit = pos_edit_mean[tr_idx]
    tr_deltas = tr_edit - tr_orig

    mean_d = tr_deltas.mean(axis=0)
    std_d = tr_deltas.std(axis=0, ddof=1) + 1e-8 if n_tr > 1 else np.ones_like(mean_d)
    d_val = mean_d / std_d
    active = np.maximum(tr_orig.mean(axis=0), tr_edit.mean(axis=0)) >= float(min_active_threshold)
    score = np.where(active, np.abs(d_val), 0.0)
    tr_norm = pos_l2_norm[tr_idx].mean(axis=0)  # (L, D)

    order = np.argsort(-score.ravel())
    ranked: List[Tuple[int, int, float]] = []
    for fi in order:
        l_idx, n_idx = divmod(int(fi), dim)
        ranked.append((l_idx, n_idx, float(d_val[l_idx, n_idx])))
    return ranked, d_val, tr_norm


def _sample_norm_matched_random_neurons(
    targets: Sequence[Tuple[int, int]],
    tr_norm: np.ndarray,
    excluded: set[Tuple[int, int]],
    rng: np.random.Generator,
    candidate_pool: int = 24,
) -> List[Tuple[int, int]]:
    """Sample control neurons matched by layer AND training-fold ReLU L2 norm without replacement."""
    dim = tr_norm.shape[1]
    used = set(excluded)
    matched: List[Tuple[int, int]] = []

    for l_idx, n_idx in targets:
        target_val = float(tr_norm[l_idx, n_idx])
        avail = [c for c in range(dim) if (l_idx, c) not in used]
        if not avail:
            avail = [c for c in range(dim) if c != n_idx]
        if not avail:
            matched.append((l_idx, n_idx))
            continue
        avail_arr = np.asarray(avail, dtype=np.int64)
        diffs = np.abs(tr_norm[l_idx, avail_arr] - target_val)
        pool_sz = min(max(4, candidate_pool), avail_arr.size)
        nearest_idx = np.argpartition(diffs, pool_sz - 1)[:pool_sz]
        chosen_n = int(rng.choice(avail_arr[nearest_idx]))
        used.add((l_idx, chosen_n))
        matched.append((l_idx, chosen_n))
    return matched


def _compute_heldout_localization_from_delta(
    abs_pos_delta: np.ndarray,
    edit_mask: np.ndarray,
    neurons: Sequence[Tuple[int, int]],
) -> Tuple[float, float]:
    """Compute patch-level localization AUROC and Top-m IoU from precomputed |ReLU(edit) - ReLU(orig)|.

    `abs_pos_delta`: shape (L, P, D) float32/float16 for a single held-out pair.
    `edit_mask`: boolean shape (P,).
    """
    mask_b = np.asarray(edit_mask, dtype=bool).ravel()
    m = int(mask_b.sum())
    p_tot = int(mask_b.size)
    if m <= 0 or m >= p_tot or not neurons:
        return 0.5, 0.0

    layers = np.asarray([int(l) for l, _ in neurons], dtype=np.int64)
    units = np.asarray([int(u) for _, u in neurons], dtype=np.int64)
    patch_scores = abs_pos_delta[layers, :, units].astype(np.float32).mean(axis=0)

    if np.allclose(patch_scores.max(), patch_scores.min()):
        auroc = 0.5
    else:
        auroc = float(roc_auc_score(mask_b.astype(np.int64), patch_scores))

    top_m_idx = np.argpartition(patch_scores, -m)[-m:]
    pred_mask = np.zeros(p_tot, dtype=bool)
    pred_mask[top_m_idx] = True
    inter = int((pred_mask & mask_b).sum())
    union = int((pred_mask | mask_b).sum())
    iou = float(inter / union) if union > 0 else 0.0
    return auroc, iou


def _compute_heldout_localization_overlap(
    orig_acts_pos: np.ndarray,
    edit_acts_pos: np.ndarray,
    edit_mask: np.ndarray,
    neurons: Sequence[Tuple[int, int]],
) -> Tuple[float, float]:
    """Compute patch-level localization AUROC and Top-m IoU on a single held-out pair."""
    return _compute_heldout_localization_from_delta(
        np.abs(edit_acts_pos - orig_acts_pos), edit_mask=edit_mask, neurons=neurons
    )


@torch.no_grad()
def _stream_clean_summaries(
    simple_pairs: Sequence[Tuple[str, Path, Path]],
    verified: VerifiedSiglipBackbone,
    batch_pairs: int = 4,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass streaming extraction of clean final embeddings + per-pair ReLU MLP summaries.

    Reduces patch dimensions directly inside GPU hooks so full (N, L, P, D) tensors (~8.7 GB for N=300)
    are NEVER allocated in system RAM. Persistent output size for N=300 is ~134 MB.
    """
    import gc

    vm = verified.backbone.vision_model
    model_dtype = next(vm.parameters()).dtype
    start_tok = 1 if verified.spec.has_cls_token else 0

    n = len(simple_pairs)
    num_layers = verified.spec.num_layers
    dim = verified.spec.intermediate_size
    hidden = verified.spec.hidden_size

    clean_orig = np.zeros((n, hidden), dtype=np.float32)
    clean_edit = np.zeros((n, hidden), dtype=np.float32)
    l2_vals: List[float] = []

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
        px = verified.backbone.processor(images=imgs, return_tensors="pt")["pixel_values"].to(
            device=verified.device, dtype=model_dtype
        )
        for im in imgs:
            im.close()

        layer_pos_mean: Dict[int, np.ndarray] = {}
        layer_pos_sq_mean: Dict[int, np.ndarray] = {}
        handles = []
        for l_idx in range(num_layers):
            def _make_stat_hook(li: int):
                def _hook(_mod, _inp, out):
                    pos = torch.clamp_min(out.detach()[:, start_tok:, :].float(), 0.0)
                    layer_pos_mean[li] = pos.mean(dim=1).cpu().numpy()
                    layer_pos_sq_mean[li] = (pos * pos).mean(dim=1).cpu().numpy()
                return _hook
            handles.append(verified.encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_stat_hook(l_idx)))

        try:
            last_h = vm(pixel_values=px).last_hidden_state[:, start_tok:, :].float().cpu().numpy()
        finally:
            for h in handles:
                h.remove()

        for i in range(bsz):
            idx = s + i
            a_h = last_h[2 * i]
            b_h = last_h[2 * i + 1]
            clean_orig[idx] = a_h.mean(axis=0)
            clean_edit[idx] = b_h.mean(axis=0)
            l2_vals.append(float(np.linalg.norm(b_h - a_h, axis=-1).mean()))
            for l_idx in range(num_layers):
                pm = layer_pos_mean[l_idx]
                psq = layer_pos_sq_mean[l_idx]
                pos_orig_mean[idx, l_idx] = pm[2 * i]
                pos_edit_mean[idx, l_idx] = pm[2 * i + 1]
                pos_l2_norm[idx, l_idx] = np.sqrt(0.5 * (psq[2 * i] + psq[2 * i + 1]))

        del px, last_h, layer_pos_mean, layer_pos_sq_mean

    gc.collect()
    if verified.device.type == "cuda":
        torch.cuda.empty_cache()
    return clean_orig, clean_edit, float(np.mean(l2_vals)), pos_orig_mean, pos_edit_mean, pos_l2_norm


@torch.no_grad()
def _stream_heldout_localization(
    simple_pairs: Sequence[Tuple[str, Path, Path]],
    edit_masks: Sequence[np.ndarray],
    verified: VerifiedSiglipBackbone,
    neuron_sets_per_sample: Sequence[Dict[str, List[Tuple[int, int]]]],
    batch_pairs: int = 4,
) -> List[Dict[str, Tuple[float, float]]]:
    """Stream held-out localization (AUROC, Top-m IoU) chunk-by-chunk with O(batch_pairs) RAM.

    `neuron_sets_per_sample[i]` maps an arbitrary key (e.g. `'tgt_50'` or `'rand_50_0'`) to a list
    of `(layer, neuron)` tuples specific to sample `i`'s training fold.
    """
    import gc

    vm = verified.backbone.vision_model
    model_dtype = next(vm.parameters()).dtype
    start_tok = 1 if verified.spec.has_cls_token else 0
    num_layers = verified.spec.num_layers
    n = len(simple_pairs)
    results: List[Dict[str, Tuple[float, float]]] = [{} for _ in range(n)]

    # Cap streaming chunk size at 4 pairs so temporary CPU buffer stays < 120 MB
    step = max(1, min(int(batch_pairs), 4))
    for s in range(0, n, step):
        chunk_end = min(n, s + step)
        if all(not neuron_sets_per_sample[idx] for idx in range(s, chunk_end)):
            continue
        chunk = simple_pairs[s:chunk_end]
        bsz = len(chunk)
        imgs: List[Image.Image] = []
        for _pid, op, ep in chunk:
            imgs.append(Image.open(op).convert("RGB"))
            imgs.append(Image.open(ep).convert("RGB"))
        px = verified.backbone.processor(images=imgs, return_tensors="pt")["pixel_values"].to(
            device=verified.device, dtype=model_dtype
        )
        for im in imgs:
            im.close()

        # Compute |ReLU(edit) - ReLU(orig)| directly on GPU -> shape (bsz, P, D) in float16 (~14 MB per layer for bsz=4)
        layer_abs_delta: List[Optional[np.ndarray]] = [None] * num_layers
        handles = []
        for l_idx in range(num_layers):
            def _make_delta_hook(li: int):
                def _hook(_mod, _inp, out):
                    pos = torch.clamp_min(out.detach()[:, start_tok:, :].float(), 0.0)
                    delta = torch.abs(pos[1::2] - pos[0::2]).to(torch.float16).cpu().numpy()
                    layer_abs_delta[li] = delta
                return _hook
            handles.append(verified.encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_delta_hook(l_idx)))

        try:
            _ = vm(pixel_values=px)
        finally:
            for h in handles:
                h.remove()

        # Stack per sample: (L, P, D) float16 (~28 MB for a single SigLIP2-Base image)
        for i in range(bsz):
            idx = s + i
            nsets = neuron_sets_per_sample[idx]
            if not nsets:
                continue
            sample_delta = np.stack([layer_abs_delta[l_i][i] for l_i in range(num_layers)], axis=0)  # type: ignore[index]
            em = edit_masks[idx]
            out_map: Dict[str, Tuple[float, float]] = {}
            for key, cells in nsets.items():
                out_map[key] = _compute_heldout_localization_from_delta(sample_delta, em, cells)
            results[idx] = out_map
            del sample_delta

        del px, layer_abs_delta

    gc.collect()
    if verified.device.type == "cuda":
        torch.cuda.empty_cache()
    return results


@torch.no_grad()
def run_tightened_causal_patching(
    pairs: Sequence[PairInput],
    verified: VerifiedSiglipBackbone,
    out_dir: str | Path,
    k_list: Sequence[int] = (10, 50, 150, 300),
    diff_threshold: float = 20.0,
    n_folds: int = 5,
    n_random_trials: int = 3,
    n_boot: int = 500,
    batch_pairs: int = 4,
    include_layer_patching: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Cross-fitted, edited-region-only causal patching with sham-patch & norm-matched controls.

    Addresses all 5 methodological requirements for causal localization claims:
      1. Zero selection leakage: probes AND top-k positive-firing ReLU cells are selected
         strictly on each training fold (`tr`), grouped by `scene_id`.
      2. Edited-region-only patching: patches `(edited_mask, top_k_cells)` on held-out pairs (`te`).
      3. Sham-patch spatial control: patches `(sham_bg_mask, top_k_cells)` with equal patch count
         sampled strictly from unedited background patches (`~edited_mask`).
      4. Norm-matched random cells: matches layer AND training-fold ReLU L2 activation norm.
      5. Reports out-of-fold probe-logit drops, ROC-AUC, flip rates, AND held-out patch-level
         localization overlap (AUROC + Top-m IoU) with scene-bootstrapped 95% CIs.
    """
    out_path = ensure_dir(out_dir)
    unpacked = [_unpack_pair(p) for p in pairs]
    n = len(unpacked)
    if n < 2:
        raise ValueError(f"run_tightened_causal_patching requires at least 2 pairs; got {n}")

    simple_pairs: List[Tuple[str, Path, Path]] = [(pid, op, ep) for pid, op, ep, _mp, _sid in unpacked]
    scene_ids: List[str] = [sid for _pid, _op, _ep, _mp, sid in unpacked]

    rng = np.random.default_rng(seed)
    edit_masks: List[np.ndarray] = []
    sham_masks: List[np.ndarray] = []
    mask_sources: Dict[str, int] = defaultdict(int)
    for _pid, op, ep, mp, _sid in unpacked:
        em, sm, src = _resolve_pair_edit_and_sham_masks(
            orig_path=op,
            edit_path=ep,
            mask_path=mp,
            image_size=verified.spec.image_size,
            grid_hw=verified.spec.grid_hw,
            diff_threshold=diff_threshold,
            rng=rng,
        )
        edit_masks.append(em)
        sham_masks.append(sm)
        mask_sources[src] += 1

    # 1. Single-pass GPU-reduced streaming extraction (~134 MB RAM instead of ~8.7 GB 4D patch cache)
    num_layers = verified.spec.num_layers
    num_patches = verified.spec.num_patches
    dim = verified.spec.intermediate_size

    clean_orig, clean_edit, clean_l2, pos_orig_mean, pos_edit_mean, pos_l2_norm = _stream_clean_summaries(
        simple_pairs=simple_pairs, verified=verified, batch_pairs=batch_pairs
    )

    # 2. Scene-grouped K-fold splits: fit probe AND select neurons strictly on `tr`
    splits = _group_kfold_indices(scene_ids=scene_ids, n_folds=n_folds, seed=seed)
    fold_clfs: List[LogisticRegression] = []
    fold_rankings: List[List[Tuple[int, int, float]]] = []
    fold_tr_norms: List[np.ndarray] = []

    clean_orig_probs = np.zeros(n, dtype=np.float64)
    clean_edit_probs = np.zeros(n, dtype=np.float64)
    clean_edit_logits = np.zeros(n, dtype=np.float64)

    for tr_idx, te_idx in splits:
        x_tr = np.vstack([clean_orig[tr_idx], clean_edit[tr_idx]])
        y_tr = np.concatenate([np.zeros(tr_idx.size, dtype=np.int64), np.ones(tr_idx.size, dtype=np.int64)])
        clf = LogisticRegression(max_iter=500, random_state=seed)
        clf.fit(x_tr, y_tr)
        fold_clfs.append(clf)

        clean_orig_probs[te_idx] = clf.predict_proba(clean_orig[te_idx])[:, 1]
        clean_edit_probs[te_idx] = clf.predict_proba(clean_edit[te_idx])[:, 1]
        clean_edit_logits[te_idx] = clf.decision_function(clean_edit[te_idx])

        ranked_tr, _d_tr, norm_tr = _rank_fold_neurons_and_norms(
            pos_orig_mean=pos_orig_mean,
            pos_edit_mean=pos_edit_mean,
            pos_l2_norm=pos_l2_norm,
            tr_idx=tr_idx,
        )
        fold_rankings.append(ranked_tr)
        fold_tr_norms.append(norm_tr)

    y_all = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
    clean_auc = float(roc_auc_score(y_all, np.concatenate([clean_orig_probs, clean_edit_probs])))
    clean_auc_ci = _scene_bootstrap_auc_ci(clean_orig_probs, clean_edit_probs, scene_ids, n_boot=n_boot, seed=seed)
    clean_logit_ci = _scene_bootstrap_ci(clean_edit_logits, scene_ids, n_boot=n_boot, seed=seed)
    clean_pos_mask = clean_edit_probs >= 0.5

    # Cross-fold stability audit of top-50 selected cells
    top50_sets = [set((l, u) for l, u, _ in r[: min(50, len(r))]) for r in fold_rankings]
    pairwise_jaccards: List[float] = []
    for i in range(len(top50_sets)):
        for j in range(i + 1, len(top50_sets)):
            union_sz = len(top50_sets[i] | top50_sets[j])
            if union_sz > 0:
                pairwise_jaccards.append(len(top50_sets[i] & top50_sets[j]) / union_sz)

    # Pre-sample norm-matched random cells per (fold_i, k_eff, t_i) so held-out localization streams in 1 pass
    n_trials = max(1, int(n_random_trials))
    k_eff_list = [min(int(k), num_layers * dim) for k in k_list]
    targets_by_fold_k: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    rands_by_fold_k: Dict[Tuple[int, int], List[List[Tuple[int, int]]]] = {}
    neuron_sets_per_sample: List[Dict[str, List[Tuple[int, int]]]] = [{} for _ in range(n)]

    for k_eff in k_eff_list:
        for fold_i, (_tr_idx, te_idx) in enumerate(splits):
            targets = [(l, u) for l, u, _ in fold_rankings[fold_i][:k_eff]]
            target_set = set(targets)
            targets_by_fold_k[(fold_i, k_eff)] = targets
            r_trials = [
                _sample_norm_matched_random_neurons(
                    targets=targets, tr_norm=fold_tr_norms[fold_i], excluded=target_set, rng=rng
                )
                for _ in range(n_trials)
            ]
            rands_by_fold_k[(fold_i, k_eff)] = r_trials
            for idx in te_idx:
                s_dict = neuron_sets_per_sample[int(idx)]
                s_dict[f"tgt_{k_eff}"] = targets
                for t_i, rc in enumerate(r_trials):
                    s_dict[f"rand_{k_eff}_{t_i}"] = rc

    streamed_loc = _stream_heldout_localization(
        simple_pairs=simple_pairs,
        edit_masks=edit_masks,
        verified=verified,
        neuron_sets_per_sample=neuron_sets_per_sample,
        batch_pairs=batch_pairs,
    )

    # 3. Sweep k across strictly out-of-fold interventions
    all_patch_masks = [np.ones(num_patches, dtype=bool) for _ in range(n)]
    sweep_results: List[Dict[str, Any]] = []

    for k_eff in k_eff_list:
        tgt_edit_probs = np.zeros(n, dtype=np.float64)
        tgt_edit_logits = np.zeros(n, dtype=np.float64)
        tgt_l2s: List[float] = []

        sham_edit_probs = np.zeros(n, dtype=np.float64)
        sham_edit_logits = np.zeros(n, dtype=np.float64)
        sham_l2s: List[float] = []

        allp_edit_probs = np.zeros(n, dtype=np.float64)
        allp_edit_logits = np.zeros(n, dtype=np.float64)

        rand_trial_probs = np.zeros((n_trials, n), dtype=np.float64)
        rand_trial_logits = np.zeros((n_trials, n), dtype=np.float64)

        loc_tgt_aurocs = np.zeros(n, dtype=np.float64)
        loc_tgt_ious = np.zeros(n, dtype=np.float64)
        loc_rand_aurocs = np.zeros(n, dtype=np.float64)
        loc_rand_ious = np.zeros(n, dtype=np.float64)

        for fold_i, (_tr_idx, te_idx) in enumerate(splits):
            clf = fold_clfs[fold_i]
            targets = targets_by_fold_k[(fold_i, k_eff)]
            r_trials = rands_by_fold_k[(fold_i, k_eff)]

            te_pairs = [simple_pairs[int(idx)] for idx in te_idx]
            te_edit_masks = [edit_masks[int(idx)] for idx in te_idx]
            te_sham_masks = [sham_masks[int(idx)] for idx in te_idx]
            te_all_masks = [all_patch_masks[int(idx)] for idx in te_idx]

            # (a) Target cells patched ONLY inside edited region on held-out fold
            p_tgt_emb, p_tgt_l2 = _forward_region_neuron_patch(
                te_pairs, te_edit_masks, verified, patch_neurons=targets, batch_pairs=batch_pairs
            )
            tgt_edit_probs[te_idx] = clf.predict_proba(p_tgt_emb)[:, 1]
            tgt_edit_logits[te_idx] = clf.decision_function(p_tgt_emb)
            tgt_l2s.append(p_tgt_l2 * te_idx.size)

            # (b) Sham spatial control: same fold-selected cells patched on unedited background patches
            p_sham_emb, p_sham_l2 = _forward_region_neuron_patch(
                te_pairs, te_sham_masks, verified, patch_neurons=targets, batch_pairs=batch_pairs
            )
            sham_edit_probs[te_idx] = clf.predict_proba(p_sham_emb)[:, 1]
            sham_edit_logits[te_idx] = clf.decision_function(p_sham_emb)
            sham_l2s.append(p_sham_l2 * te_idx.size)

            # (c) Whole-image (all 196 patches) reference for the same fold-selected cells
            p_all_emb, _ = _forward_region_neuron_patch(
                te_pairs, te_all_masks, verified, patch_neurons=targets, batch_pairs=batch_pairs
            )
            allp_edit_probs[te_idx] = clf.predict_proba(p_all_emb)[:, 1]
            allp_edit_logits[te_idx] = clf.decision_function(p_all_emb)

            # (d) Read pre-streamed held-out localization overlap for target & random cells
            for idx in te_idx:
                ii = int(idx)
                auroc_t, iou_t = streamed_loc[ii][f"tgt_{k_eff}"]
                loc_tgt_aurocs[ii] = auroc_t
                loc_tgt_ious[ii] = iou_t

            fold_rand_aurocs = np.zeros((n_trials, te_idx.size), dtype=np.float64)
            fold_rand_ious = np.zeros((n_trials, te_idx.size), dtype=np.float64)
            for t_i, rand_cells in enumerate(r_trials):
                p_rand_emb, _ = _forward_region_neuron_patch(
                    te_pairs, te_edit_masks, verified, patch_neurons=rand_cells, batch_pairs=batch_pairs
                )
                rand_trial_probs[t_i, te_idx] = clf.predict_proba(p_rand_emb)[:, 1]
                rand_trial_logits[t_i, te_idx] = clf.decision_function(p_rand_emb)
                for local_j, idx in enumerate(te_idx):
                    ra, ri = streamed_loc[int(idx)][f"rand_{k_eff}_{t_i}"]
                    fold_rand_aurocs[t_i, local_j] = ra
                    fold_rand_ious[t_i, local_j] = ri
            loc_rand_aurocs[te_idx] = fold_rand_aurocs.mean(axis=0)
            loc_rand_ious[te_idx] = fold_rand_ious.mean(axis=0)

        # Out-of-fold metrics & scene-bootstrapped 95% CIs
        tgt_logit_drops = clean_edit_logits - tgt_edit_logits
        sham_logit_drops = clean_edit_logits - sham_edit_logits
        allp_logit_drops = clean_edit_logits - allp_edit_logits
        rand_mean_logits = rand_trial_logits.mean(axis=0)
        rand_logit_drops = clean_edit_logits - rand_mean_logits

        diff_vs_rand = tgt_logit_drops - rand_logit_drops
        diff_vs_sham = tgt_logit_drops - sham_logit_drops

        tgt_auc = float(roc_auc_score(y_all, np.concatenate([clean_orig_probs, tgt_edit_probs])))
        sham_auc = float(roc_auc_score(y_all, np.concatenate([clean_orig_probs, sham_edit_probs])))
        allp_auc = float(roc_auc_score(y_all, np.concatenate([clean_orig_probs, allp_edit_probs])))
        rand_aucs = [
            float(roc_auc_score(y_all, np.concatenate([clean_orig_probs, rand_trial_probs[t_i]])))
            for t_i in range(n_trials)
        ]

        tgt_flips = float((tgt_edit_probs[clean_pos_mask] < 0.5).mean()) if clean_pos_mask.any() else 0.0
        sham_flips = float((sham_edit_probs[clean_pos_mask] < 0.5).mean()) if clean_pos_mask.any() else 0.0
        rand_flips = float(
            np.mean([
                (rand_trial_probs[t_i, clean_pos_mask] < 0.5).mean() if clean_pos_mask.any() else 0.0
                for t_i in range(n_trials)
            ])
        )

        sweep_results.append(
            {
                "k": k_eff,
                # 1. Target edited-region intervention
                "target_edit_region": {
                    "oof_probe_auc": tgt_auc,
                    "oof_probe_auc_ci95": list(_scene_bootstrap_auc_ci(clean_orig_probs, tgt_edit_probs, scene_ids, n_boot=n_boot, seed=seed)),
                    "auc_drop": float(clean_auc - tgt_auc),
                    "logit_drop_mean": float(tgt_logit_drops.mean()),
                    "logit_drop_ci95": list(_scene_bootstrap_ci(tgt_logit_drops, scene_ids, n_boot=n_boot, seed=seed)),
                    "flip_rate": tgt_flips,
                    "final_l2": float(sum(tgt_l2s) / n),
                },
                # 2. Sham background-region control (same fold-selected cells, same patch count)
                "sham_bg_region": {
                    "oof_probe_auc": sham_auc,
                    "auc_drop": float(clean_auc - sham_auc),
                    "logit_drop_mean": float(sham_logit_drops.mean()),
                    "logit_drop_ci95": list(_scene_bootstrap_ci(sham_logit_drops, scene_ids, n_boot=n_boot, seed=seed)),
                    "flip_rate": sham_flips,
                    "final_l2": float(sum(sham_l2s) / n),
                },
                # 3. Norm-matched & layer-matched random cells inside edited region
                "norm_matched_random_edit_region": {
                    "oof_probe_auc_mean": float(np.mean(rand_aucs)),
                    "auc_drop_mean": float(clean_auc - float(np.mean(rand_aucs))),
                    "logit_drop_mean": float(rand_logit_drops.mean()),
                    "logit_drop_ci95": list(_scene_bootstrap_ci(rand_logit_drops, scene_ids, n_boot=n_boot, seed=seed)),
                    "flip_rate_mean": rand_flips,
                },
                # 4. Whole-image cell patching reference (for comparison with prior all-196-patch sweep)
                "target_all_patches_reference": {
                    "oof_probe_auc": allp_auc,
                    "auc_drop": float(clean_auc - allp_auc),
                    "logit_drop_mean": float(allp_logit_drops.mean()),
                    "logit_drop_ci95": list(_scene_bootstrap_ci(allp_logit_drops, scene_ids, n_boot=n_boot, seed=seed)),
                },
                # 5. Paired specificity excesses (with scene-bootstrapped 95% CIs)
                "specificity_contrasts": {
                    "excess_logit_drop_vs_norm_random": float(diff_vs_rand.mean()),
                    "excess_logit_drop_vs_norm_random_ci95": list(_scene_bootstrap_ci(diff_vs_rand, scene_ids, n_boot=n_boot, seed=seed)),
                    "excess_logit_drop_vs_sham_region": float(diff_vs_sham.mean()),
                    "excess_logit_drop_vs_sham_region_ci95": list(_scene_bootstrap_ci(diff_vs_sham, scene_ids, n_boot=n_boot, seed=seed)),
                },
                # 6. Held-out localization overlap (fold-selected cells vs ground-truth/pixel-diff edit mask)
                "heldout_localization": {
                    "target_patch_auroc_mean": float(loc_tgt_aurocs.mean()),
                    "target_patch_auroc_ci95": list(_scene_bootstrap_ci(loc_tgt_aurocs, scene_ids, n_boot=n_boot, seed=seed)),
                    "target_top_m_iou_mean": float(loc_tgt_ious.mean()),
                    "target_top_m_iou_ci95": list(_scene_bootstrap_ci(loc_tgt_ious, scene_ids, n_boot=n_boot, seed=seed)),
                    "norm_random_patch_auroc_mean": float(loc_rand_aurocs.mean()),
                    "norm_random_top_m_iou_mean": float(loc_rand_ious.mean()),
                    "excess_patch_auroc_vs_norm_random": float((loc_tgt_aurocs - loc_rand_aurocs).mean()),
                    "excess_patch_auroc_vs_norm_random_ci95": list(
                        _scene_bootstrap_ci(loc_tgt_aurocs - loc_rand_aurocs, scene_ids, n_boot=n_boot, seed=seed)
                    ),
                    "excess_top_m_iou_vs_norm_random": float((loc_tgt_ious - loc_rand_ious).mean()),
                    "excess_top_m_iou_vs_norm_random_ci95": list(
                        _scene_bootstrap_ci(loc_tgt_ious - loc_rand_ious, scene_ids, n_boot=n_boot, seed=seed)
                    ),
                },
            }
        )

    # Optional coarse appendix diagnostic: whole-layer MLP patching (off by default per mentor feedback)
    appendix_layer_results: List[Dict[str, Any]] = []
    if include_layer_patching:
        for l_idx in range(num_layers):
            _, p_edit, p_l2 = _forward_paired_with_patch(
                simple_pairs, verified, patch_layers=[l_idx], batch_pairs=batch_pairs
            )
            l_probs = np.zeros(n, dtype=np.float64)
            l_logits = np.zeros(n, dtype=np.float64)
            for fold_i, (_tr_idx, te_idx) in enumerate(splits):
                l_probs[te_idx] = fold_clfs[fold_i].predict_proba(p_edit[te_idx])[:, 1]
                l_logits[te_idx] = fold_clfs[fold_i].decision_function(p_edit[te_idx])
            l_auc = float(roc_auc_score(y_all, np.concatenate([clean_orig_probs, l_probs])))
            appendix_layer_results.append(
                {
                    "layer": l_idx,
                    "note": "Coarse appendix diagnostic only; whole-layer swaps may disrupt broader visual processing.",
                    "oof_probe_auc": l_auc,
                    "auc_drop": float(clean_auc - l_auc),
                    "logit_drop_mean": float((clean_edit_logits - l_logits).mean()),
                    "final_l2": p_l2,
                }
            )

    summary: Dict[str, Any] = {
        "protocol": "cross_fitted_edited_region_causal_patching_v2",
        "selection_leakage_free": True,
        "num_pairs": n,
        "num_unique_scenes": len(set(scene_ids)),
        "num_folds": len(splits),
        "n_random_trials": max(1, int(n_random_trials)),
        "n_boot_scenes": int(n_boot),
        "mask_sources": dict(mask_sources),
        "mean_edited_patch_fraction": float(np.mean([m.mean() for m in edit_masks])),
        "mean_sham_patch_fraction": float(np.mean([m.mean() for m in sham_masks])),
        "fold_top50_jaccard_mean": float(np.mean(pairwise_jaccards)) if pairwise_jaccards else 1.0,
        "clean_baseline": {
            "oof_probe_auc": clean_auc,
            "oof_probe_auc_ci95": list(clean_auc_ci),
            "mean_edit_logit": float(clean_edit_logits.mean()),
            "mean_edit_logit_ci95": list(clean_logit_ci),
            "edit_pred_rate": float(clean_pos_mask.mean()),
            "clean_final_l2": clean_l2,
        },
        "fold0_top_10_relu_neurons": [[int(l), int(u), round(d, 4)] for l, u, d in fold_rankings[0][:10]],
        "tightened_patching_sweep": sweep_results,
    }
    if include_layer_patching:
        summary["appendix_whole_layer_patching"] = appendix_layer_results

    save_json(summary, out_path / "tightened_causal_patching.json")
    return summary
