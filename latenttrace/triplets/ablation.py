from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from ..utils import ensure_dir, save_json
from .model import VerifiedSiglipBackbone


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
