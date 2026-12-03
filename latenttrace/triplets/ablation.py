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


@torch.no_grad()
def _forward_final_pooled_and_l2(
    pairs: Sequence[Tuple[str, Path, Path]],
    verified: VerifiedSiglipBackbone,
    ablate_neurons: Optional[Sequence[Tuple[int, int]]] = None,
    ablate_mode: str = "zero",
    batch_pairs: int = 4,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run vision model with optional neuron ablation hooks and return (orig_emb, edit_emb, mean_final_l2)."""
    vm = verified.backbone.vision_model
    model_dtype = next(vm.parameters()).dtype
    by_layer: Dict[int, List[int]] = defaultdict(list)
    if ablate_neurons:
        for l_idx, n_idx in ablate_neurons:
            by_layer[int(l_idx)].append(int(n_idx))

    handles = []

    def _make_ablate_hook(neuron_indices: List[int]):
        idx_tensor = torch.tensor(neuron_indices, dtype=torch.long, device=verified.device)

        def _hook(_mod, _inp, out):
            modified = out.clone()
            if ablate_mode == "mean":
                mean_vals = modified[:, :, idx_tensor].mean(dim=(0, 1), keepdim=True)
                modified[:, :, idx_tensor] = mean_vals
            else:
                modified[:, :, idx_tensor] = 0.0
            return modified

        return _hook

    for l_idx, n_list in by_layer.items():
        if 0 <= l_idx < len(verified.encoder_layers):
            handles.append(
                verified.encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(
                    _make_ablate_hook(n_list)
                )
            )

    orig_list: List[np.ndarray] = []
    edit_list: List[np.ndarray] = []
    l2_vals: List[float] = []
    start_tok = 1 if verified.spec.has_cls_token else 0

    try:
        for s in range(0, len(pairs), max(1, batch_pairs)):
            chunk = pairs[s : s + max(1, batch_pairs)]
            imgs: List[Image.Image] = []
            for _pid, op, ep in chunk:
                imgs.append(Image.open(op).convert("RGB"))
                imgs.append(Image.open(ep).convert("RGB"))
            inputs = verified.backbone.processor(images=imgs, return_tensors="pt")
            for im in imgs:
                im.close()
            pixel_values = inputs["pixel_values"].to(device=verified.device, dtype=model_dtype)
            out = vm(pixel_values=pixel_values).last_hidden_state[:, start_tok:, :].float().cpu().numpy()
            for i in range(len(chunk)):
                a = out[2 * i]
                b = out[2 * i + 1]
                orig_list.append(a.mean(axis=0))
                edit_list.append(b.mean(axis=0))
                l2_vals.append(float(np.linalg.norm(b - a, axis=-1).mean()))
    finally:
        for h in handles:
            h.remove()

    return np.stack(orig_list, axis=0), np.stack(edit_list, axis=0), float(np.mean(l2_vals))


def _paired_probe_auc(
    orig_emb: np.ndarray,
    edit_emb: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
) -> float:
    n = orig_emb.shape[0]
    if n < 2:
        return 0.5
    folds = min(n_folds, n)
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    y_all = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
    oof = np.zeros(2 * n, dtype=np.float64)
    for tr, te in kf.split(np.arange(n)):
        x_tr = np.vstack([orig_emb[tr], edit_emb[tr]])
        y_tr = np.concatenate([np.zeros(len(tr)), np.ones(len(tr))])
        x_te = np.vstack([orig_emb[te], edit_emb[te]])
        clf = LogisticRegression(max_iter=500, random_state=seed)
        clf.fit(x_tr, y_tr)
        probs = clf.predict_proba(x_te)[:, 1]
        oof[np.concatenate([te, te + n])] = probs
    return float(roc_auc_score(y_all, oof))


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
    """Compare baseline vs. target-neuron ablation vs. random-neuron ablation."""
    out_path = ensure_dir(out_dir)
    if not target_neurons:
        raise ValueError("target_neurons must be non-empty")

    # 1. Baseline (no ablation)
    base_orig, base_edit, base_l2 = _forward_final_pooled_and_l2(
        pairs=pairs, verified=verified, ablate_neurons=None, batch_pairs=batch_pairs
    )
    base_auc = _paired_probe_auc(base_orig, base_edit, seed=seed)

    # 2. Target neuron ablation
    tgt_orig, tgt_edit, tgt_l2 = _forward_final_pooled_and_l2(
        pairs=pairs,
        verified=verified,
        ablate_neurons=target_neurons,
        ablate_mode=ablate_mode,
        batch_pairs=batch_pairs,
    )
    tgt_auc = _paired_probe_auc(tgt_orig, tgt_edit, seed=seed)

    # 3. Matched random-neuron control ablation (same layer counts)
    rng = np.random.default_rng(seed)
    mlp_dim = verified.spec.intermediate_size
    rand_aucs: List[float] = []
    rand_l2s: List[float] = []
    for _ in range(max(1, n_random_trials)):
        rand_targets = [(l_idx, int(rng.integers(0, mlp_dim))) for l_idx, _ in target_neurons]
        r_orig, r_edit, r_l2 = _forward_final_pooled_and_l2(
            pairs=pairs,
            verified=verified,
            ablate_neurons=rand_targets,
            ablate_mode=ablate_mode,
            batch_pairs=batch_pairs,
        )
        rand_aucs.append(_paired_probe_auc(r_orig, r_edit, seed=seed))
        rand_l2s.append(r_l2)

    summary = {
        "num_pairs": len(pairs),
        "ablate_mode": ablate_mode,
        "num_target_neurons": len(target_neurons),
        "target_neurons": [[int(l), int(n)] for l, n in target_neurons],
        "baseline_probe_auc": base_auc,
        "target_ablated_probe_auc": tgt_auc,
        "target_auc_drop": float(base_auc - tgt_auc),
        "random_ablated_probe_auc_mean": float(np.mean(rand_aucs)),
        "random_auc_drop_mean": float(base_auc - np.mean(rand_aucs)),
        "baseline_final_l2": base_l2,
        "target_ablated_final_l2": tgt_l2,
        "random_ablated_final_l2_mean": float(np.mean(rand_l2s)),
    }
    save_json(summary, out_path / "causal_ablation.json")
    return summary
