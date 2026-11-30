from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import KFold

from ..utils import ensure_dir, save_json


def run_simple_baselines(
    triplet_ids: Sequence[str],
    activations_dir: Path,
    hook_point: str,
    out_dir: Path,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate simple pooled linear probes & best single-neuron AUC grouped by triplet_id."""
    ensure_dir(out_dir)
    n = len(triplet_ids)
    if n < 2:
        res = {"hook_point": hook_point, "skipped": True, "reason": "Need >= 2 triplets for CV baselines"}
        save_json(res, out_dir / f"baselines_{hook_point}.json")
        return res

    with np.load(activations_dir / f"{triplet_ids[0]}.npz") as first:
        num_layers, _, dim = first[f"original__{hook_point}"].shape

    pooled: Dict[str, np.ndarray] = {
        "original": np.zeros((n, num_layers, dim), dtype=np.float32),
        "local_edit": np.zeros((n, num_layers, dim), dtype=np.float32),
        "full_generation": np.zeros((n, num_layers, dim), dtype=np.float32),
    }
    for t_idx, tid in enumerate(triplet_ids):
        with np.load(activations_dir / f"{tid}.npz") as z:
            for cond in pooled:
                pooled[cond][t_idx] = z[f"{cond}__{hook_point}"].astype(np.float32).mean(axis=1)

    folds = min(n_folds, n)
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    tasks: Tuple[Tuple[str, str, str], ...] = (
        ("original", "local_edit", "original_vs_local_edit"),
        ("original", "full_generation", "original_vs_full_generation"),
    )

    out: Dict[str, Any] = {"hook_point": hook_point, "num_triplets": n, "n_folds": folds, "tasks": {}}
    for cond_a, cond_b, task_name in tasks:
        layer_probe_auc: List[float] = []
        layer_probe_acc: List[float] = []
        layer_best_neuron_auc: List[float] = []

        for l_idx in range(num_layers):
            xa = pooled[cond_a][:, l_idx, :]
            xb = pooled[cond_b][:, l_idx, :]

            # Best single-neuron ROC-AUC on pooled activations
            x_all = np.vstack([xa, xb])
            y_all = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
            best_auc = 0.5
            # Check top-64 neurons by mean difference magnitude for speed
            diff_mag = np.abs(xb.mean(axis=0) - xa.mean(axis=0))
            cand_idx = np.argsort(-diff_mag)[: min(64, dim)]
            for d_idx in cand_idx:
                auc = roc_auc_score(y_all, x_all[:, d_idx])
                auc = max(auc, 1.0 - auc)
                if auc > best_auc:
                    best_auc = float(auc)
            layer_best_neuron_auc.append(best_auc)

            # Triplet-grouped K-fold linear probe
            oof_probs = np.zeros(2 * n, dtype=np.float64)
            oof_preds = np.zeros(2 * n, dtype=np.int64)
            for tr_t, te_t in kf.split(np.arange(n)):
                x_tr = np.vstack([xa[tr_t], xb[tr_t]])
                y_tr = np.concatenate([np.zeros(len(tr_t)), np.ones(len(tr_t))])
                x_te = np.vstack([xa[te_t], xb[te_t]])
                clf = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
                clf.fit(x_tr, y_tr)
                probs = clf.predict_proba(x_te)[:, 1]
                te_slots = np.concatenate([te_t, te_t + n])
                oof_probs[te_slots] = probs
                oof_preds[te_slots] = (probs >= 0.5).astype(np.int64)

            layer_probe_auc.append(float(roc_auc_score(y_all, oof_probs)))
            layer_probe_acc.append(float(accuracy_score(y_all, oof_preds)))

        out["tasks"][task_name] = {
            "linear_probe_auc_per_layer": layer_probe_auc,
            "linear_probe_acc_per_layer": layer_probe_acc,
            "best_single_neuron_auc_per_layer": layer_best_neuron_auc,
        }

    save_json(out, out_dir / f"baselines_{hook_point}.json")
    return out
