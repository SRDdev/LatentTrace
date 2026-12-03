from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..utils import ensure_dir, save_json

COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("local_edit", "original", "local_edit_vs_original"),
    ("full_generation", "original", "full_generation_vs_original"),
    ("full_generation", "local_edit", "full_generation_vs_local_edit"),
)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values for an arbitrary-shape p-value array."""
    flat = np.asarray(p_values, dtype=np.float64).ravel()
    m = flat.size
    if m == 0:
        return flat.reshape(p_values.shape)
    order = np.argsort(flat, kind="mergesort")
    ranked_p = flat[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = ranked_p * (m / ranks)
    # Enforce monotonicity from largest rank down to smallest
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    out = np.empty_like(flat)
    out[order] = q_sorted
    return out.reshape(p_values.shape)


def _two_sided_t_pvalues(t_stats: np.ndarray, df: int) -> np.ndarray:
    """Two-sided p-values from Student's t (uses scipy if available, else normal approximation)."""
    abs_t = np.abs(np.asarray(t_stats, dtype=np.float64))
    if df <= 0:
        return np.ones_like(abs_t)
    try:
        from scipy import stats as scipy_stats  # type: ignore

        return 2.0 * scipy_stats.t.sf(abs_t, df=df)
    except Exception:
        # Vectorized normal approximation via erfc(|t| / sqrt(2))
        v_erfc = np.vectorize(math.erfc, otypes=[np.float64])
        return np.clip(v_erfc(abs_t / math.sqrt(2.0)), 0.0, 1.0)


def bootstrap_ci_mean(
    values: np.ndarray,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Triplet-level bootstrap CI for mean along axis=0."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        empty = np.zeros(arr.shape[1:], dtype=np.float64)
        return empty, empty
    if n == 1:
        return arr[0].copy(), arr[0].copy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo = np.percentile(boot_means, 100.0 * (alpha / 2.0), axis=0)
    hi = np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0), axis=0)
    return lo, hi


def _rank_neurons(
    mean_diff: np.ndarray,
    cohens_d: np.ndarray,
    consistency: np.ndarray,
    pos_frac: np.ndarray,
    q_values: np.ndarray,
    p_values: np.ndarray,
    top_k: int = 50,
) -> List[Dict[str, Any]]:
    """Build transparent multi-metric neuron rankings across (layer, neuron)."""
    num_layers, dim = mean_diff.shape
    flat_abs_d = np.abs(cohens_d).ravel()
    k = min(top_k, flat_abs_d.size)
    top_idx = np.argpartition(flat_abs_d, -k)[-k:]
    top_idx = top_idx[np.argsort(-flat_abs_d[top_idx])]

    rows: List[Dict[str, Any]] = []
    for flat_i in top_idx:
        l_idx, n_idx = divmod(int(flat_i), dim)
        rows.append(
            {
                "layer": l_idx,
                "neuron": n_idx,
                "mean_diff": float(mean_diff[l_idx, n_idx]),
                "cohens_d": float(cohens_d[l_idx, n_idx]),
                "abs_cohens_d": float(abs(cohens_d[l_idx, n_idx])),
                "directional_consistency": float(consistency[l_idx, n_idx]),
                "pos_fraction": float(pos_frac[l_idx, n_idx]),
                "p_value": float(p_values[l_idx, n_idx]),
                "fdr_q_value": float(q_values[l_idx, n_idx]),
            }
        )
    return rows


def compute_paired_statistics(
    triplet_ids: Sequence[str],
    activations_dir: Path,
    hook_point: str,
    out_dir: Path,
    top_k: int = 50,
    n_boot: int = 500,
    fdr_alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired triplet statistics for all 3 condition pairs on `hook_point`."""
    ensure_dir(out_dir)
    n_triplets = len(triplet_ids)
    if n_triplets == 0:
        raise ValueError("No completed triplets provided for paired statistics")

    # Inspect shape from first triplet
    with np.load(activations_dir / f"{triplet_ids[0]}.npz") as first:
        sample_arr = first[f"{'original'}__{hook_point}"]
        num_layers, num_patches, dim = sample_arr.shape

    results_summary: Dict[str, Any] = {
        "hook_point": hook_point,
        "num_triplets": n_triplets,
        "num_layers": num_layers,
        "num_patches": num_patches,
        "dim": dim,
        "fdr_alpha": fdr_alpha,
        "comparisons": {},
    }

    for cond_b, cond_a, comp_name in COMPARISONS:
        # Stream per-triplet paired patch-mean delta: (N, L, D)
        deltas = np.zeros((n_triplets, num_layers, dim), dtype=np.float32)
        pos_deltas = np.zeros((n_triplets, num_layers, dim), dtype=np.float32)
        pos_a_sum = np.zeros((num_layers, dim), dtype=np.float64)
        pos_b_sum = np.zeros((num_layers, dim), dtype=np.float64)
        layer_l2 = np.zeros((n_triplets, num_layers), dtype=np.float32)
        layer_cos = np.zeros((n_triplets, num_layers), dtype=np.float32)

        for t_idx, tid in enumerate(triplet_ids):
            with np.load(activations_dir / f"{tid}.npz") as z:
                a = z[f"{cond_a}__{hook_point}"].astype(np.float32)  # (L, P, D)
                b = z[f"{cond_b}__{hook_point}"].astype(np.float32)
            diff = b - a  # (L, P, D)
            deltas[t_idx] = diff.mean(axis=1)  # (L, D)

            a_pos = np.maximum(a, 0.0)
            b_pos = np.maximum(b, 0.0)
            a_pos_m = a_pos.mean(axis=1)
            b_pos_m = b_pos.mean(axis=1)
            pos_a_sum += a_pos_m
            pos_b_sum += b_pos_m
            pos_deltas[t_idx] = b_pos_m - a_pos_m

            layer_l2[t_idx] = np.linalg.norm(diff, axis=-1).mean(axis=1)  # (L,)

            # Patch-wise cosine similarity averaged over patches
            norm_a = np.linalg.norm(a, axis=-1) + 1e-8
            norm_b = np.linalg.norm(b, axis=-1) + 1e-8
            cos_lp = (a * b).sum(axis=-1) / (norm_a * norm_b)
            layer_cos[t_idx] = cos_lp.mean(axis=1)

        mean_diff = deltas.mean(axis=0)  # (L, D)
        std_diff = deltas.std(axis=0, ddof=1) if n_triplets > 1 else np.zeros((num_layers, dim), dtype=np.float32)
        cohens_d = mean_diff / (std_diff + 1e-8)

        if n_triplets > 1:
            se = std_diff / math.sqrt(n_triplets)
            t_stats = mean_diff / (se + 1e-12)
            p_values = _two_sided_t_pvalues(t_stats, df=n_triplets - 1)
        else:
            p_values = np.ones((num_layers, dim), dtype=np.float64)

        q_values = benjamini_hochberg(p_values)
        pos_frac = (deltas > 0).mean(axis=0)
        neg_frac = (deltas < 0).mean(axis=0)
        consistency = np.maximum(pos_frac, neg_frac)

        l2_mean = layer_l2.mean(axis=0)
        l2_ci_lo, l2_ci_hi = bootstrap_ci_mean(layer_l2, n_boot=n_boot, seed=seed)
        cos_mean = layer_cos.mean(axis=0)
        cos_ci_lo, cos_ci_hi = bootstrap_ci_mean(layer_cos, n_boot=n_boot, seed=seed)

        ranked = _rank_neurons(
            mean_diff=mean_diff,
            cohens_d=cohens_d,
            consistency=consistency,
            pos_frac=pos_frac,
            q_values=q_values,
            p_values=p_values,
            top_k=top_k,
        )

        # Add triplet-level bootstrap CIs for the top-k neurons
        if ranked:
            top_layers = [r["layer"] for r in ranked]
            top_neurons = [r["neuron"] for r in ranked]
            top_deltas = deltas[:, top_layers, top_neurons]  # (N, K)
            ci_lo, ci_hi = bootstrap_ci_mean(top_deltas, n_boot=n_boot, seed=seed)
            for idx, r in enumerate(ranked):
                r["ci95_low"] = float(ci_lo[idx])
                r["ci95_high"] = float(ci_hi[idx])

        # Save dense arrays for plotting/downstream inspection
        np.savez(
            out_dir / f"paired_stats_{hook_point}_{comp_name}.npz",
            mean_diff=mean_diff.astype(np.float32),
            std_diff=std_diff.astype(np.float32),
            cohens_d=cohens_d.astype(np.float32),
            p_values=p_values.astype(np.float64),
            q_values=q_values.astype(np.float64),
            consistency=consistency.astype(np.float32),
            layer_l2_per_triplet=layer_l2.astype(np.float32),
            layer_cos_per_triplet=layer_cos.astype(np.float32),
        )

        # Save transparent CSV ranking
        csv_path = out_dir / f"neuron_rankings_{hook_point}_{comp_name}.csv"
        if ranked:
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(ranked[0].keys()))
                writer.writeheader()
                writer.writerows(ranked)

        # Positive-only (ReLU) ranking: excludes GELU negative-tail dead neurons
        pos_mean_diff = pos_deltas.mean(axis=0)
        pos_std_diff = pos_deltas.std(axis=0, ddof=1) if n_triplets > 1 else np.zeros((num_layers, dim), dtype=np.float32)
        pos_cohens_d = pos_mean_diff / (pos_std_diff + 1e-8)
        active_mask = np.maximum(pos_a_sum / n_triplets, pos_b_sum / n_triplets) >= 0.01
        pos_cohens_d_filtered = np.where(active_mask, pos_cohens_d, 0.0)
        if n_triplets > 1:
            pos_t = pos_mean_diff / (pos_std_diff / math.sqrt(n_triplets) + 1e-12)
            pos_p = _two_sided_t_pvalues(pos_t, df=n_triplets - 1)
        else:
            pos_p = np.ones((num_layers, dim), dtype=np.float64)
        pos_q = benjamini_hochberg(pos_p)
        pos_cons = np.maximum((pos_deltas > 0).mean(axis=0), (pos_deltas < 0).mean(axis=0))
        ranked_pos = _rank_neurons(
            mean_diff=pos_mean_diff,
            cohens_d=pos_cohens_d_filtered,
            consistency=pos_cons,
            pos_frac=(pos_deltas > 0).mean(axis=0),
            q_values=pos_q,
            p_values=pos_p,
            top_k=top_k,
        )
        pos_csv_path = out_dir / f"neuron_rankings_pos_{hook_point}_{comp_name}.csv"
        if ranked_pos:
            with pos_csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(ranked_pos[0].keys()))
                writer.writeheader()
                writer.writerows(ranked_pos)

        sig_per_layer = (q_values < fdr_alpha).sum(axis=1).tolist()
        results_summary["comparisons"][comp_name] = {
            "cond_b": cond_b,
            "cond_a": cond_a,
            "significant_neurons_total": int((q_values < fdr_alpha).sum()),
            "significant_neurons_per_layer": [int(x) for x in sig_per_layer],
            "layer_l2_mean": [float(x) for x in l2_mean],
            "layer_l2_ci95_low": [float(x) for x in l2_ci_lo],
            "layer_l2_ci95_high": [float(x) for x in l2_ci_hi],
            "layer_cos_mean": [float(x) for x in cos_mean],
            "layer_cos_ci95_low": [float(x) for x in cos_ci_lo],
            "layer_cos_ci95_high": [float(x) for x in cos_ci_hi],
            "top_neurons": ranked[:20],
            "top_positive_neurons": ranked_pos[:20],
        }

    save_json(results_summary, out_dir / f"paired_summary_{hook_point}.json")
    return results_summary
