"""Mask-aware neuron-level statistical analysis for localized AI image edits."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..utils import ensure_dir, save_json
from .schema import TripletRecord
from .spatial import PatchMaskResult, resolve_patch_mask
from .stats import _rank_neurons, _two_sided_t_pvalues, benjamini_hochberg

MASK_FAMILIES: Tuple[str, ...] = (
    "inside_mask",
    "outside_mask",
    "inside_minus_outside",
)


def _bootstrap_ci_mean_streamed(
    values: np.ndarray,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Memory-efficient triplet-level bootstrap CI for mean along axis=0."""
    arr = np.asarray(values, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        empty = np.zeros(arr.shape[1:], dtype=np.float32)
        return empty, empty
    if n == 1:
        return arr[0].copy(), arr[0].copy()

    rng = np.random.default_rng(seed)
    boot_means = np.empty((n_boot,) + arr.shape[1:], dtype=np.float32)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = arr[idx].mean(axis=0)

    lo = np.percentile(boot_means, 100.0 * (alpha / 2.0), axis=0).astype(np.float32)
    hi = np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0), axis=0).astype(np.float32)
    return lo, hi


def _compute_family_stats(
    deltas: np.ndarray,
    top_k: int,
    n_boot: int,
    fdr_alpha: float,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]], Dict[str, Any]]:
    """Compute paired statistics, BH-FDR, and triplet-level bootstrap CIs for one testing family."""
    n_valid, num_layers, dim = deltas.shape
    mean_diff = deltas.mean(axis=0).astype(np.float32)
    std_diff = (
        deltas.std(axis=0, ddof=1).astype(np.float32)
        if n_valid > 1
        else np.zeros((num_layers, dim), dtype=np.float32)
    )
    cohens_d = (mean_diff / (std_diff + 1e-8)).astype(np.float32)

    if n_valid > 1:
        se = std_diff / math.sqrt(n_valid)
        t_stats = mean_diff / (se + 1e-12)
        p_values = _two_sided_t_pvalues(t_stats, df=n_valid - 1)
    else:
        p_values = np.ones((num_layers, dim), dtype=np.float64)

    q_values = benjamini_hochberg(p_values)
    pos_frac = (deltas > 0).mean(axis=0).astype(np.float32)
    neg_frac = (deltas < 0).mean(axis=0).astype(np.float32)
    consistency = np.maximum(pos_frac, neg_frac).astype(np.float32)

    ci95_low, ci95_high = _bootstrap_ci_mean_streamed(
        deltas, n_boot=n_boot, alpha=0.05, seed=seed
    )

    ranked = _rank_neurons(
        mean_diff=mean_diff,
        cohens_d=cohens_d,
        consistency=consistency,
        pos_frac=pos_frac,
        q_values=q_values,
        p_values=p_values,
        top_k=top_k,
    )
    for row in ranked:
        l_idx = row["layer"]
        n_idx = row["neuron"]
        row["ci95_low"] = float(ci95_low[l_idx, n_idx])
        row["ci95_high"] = float(ci95_high[l_idx, n_idx])

    arrays = {
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "cohens_d": cohens_d,
        "directional_consistency": consistency,
        "pos_fraction": pos_frac,
        "p_values": p_values,
        "q_values": q_values,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
    }
    summary = {
        "num_tests_in_family": int(num_layers * dim),
        "significant_neurons_total": int((q_values < fdr_alpha).sum()),
        "significant_neurons_per_layer": [int((q_values[l] < fdr_alpha).sum()) for l in range(num_layers)],
        "mean_abs_cohens_d_per_layer": [float(np.abs(cohens_d[l]).mean()) for l in range(num_layers)],
        "max_abs_cohens_d_per_layer": [float(np.abs(cohens_d[l]).max()) for l in range(num_layers)],
        "top_neurons": ranked,
    }
    return arrays, ranked, summary


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def render_mask_aware_figures(
    hook_point: str,
    family_arrays: Dict[str, Dict[str, np.ndarray]],
    family_summaries: Dict[str, Dict[str, Any]],
    figures_dir: Path,
    fdr_alpha: float = 0.05,
) -> List[str]:
    """Render layer-wise inside/outside comparison and spatially selective neuron scatter."""
    ensure_dir(figures_dir)
    created: List[str] = []

    num_layers = len(family_summaries["inside_mask"]["mean_abs_cohens_d_per_layer"])
    layers = np.arange(num_layers)

    # 1. Layer-wise comparison: mean |Cohen's d| and significant neuron counts
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    palette = {
        "inside_mask": ("#d62728", "Inside Mask (LOCAL_EDIT - ORIGINAL)"),
        "outside_mask": ("#1f77b4", "Outside Mask (LOCAL_EDIT - ORIGINAL)"),
        "inside_minus_outside": ("#2ca02c", "Inside - Outside Differential"),
    }
    for fam, (color, label) in palette.items():
        s = family_summaries[fam]
        ax1.plot(layers, s["mean_abs_cohens_d_per_layer"], marker="o", ms=3.5, color=color, label=label)
        ax2.plot(layers, s["significant_neurons_per_layer"], marker="o", ms=3.5, color=color, label=label)

    ax1.set_title(f"Layer-wise Mean |Cohen's d| ({hook_point})")
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Mean |Cohen's d|")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=8)

    ax2.set_title(f"Significant Neurons (BH-FDR q < {fdr_alpha}) ({hook_point})")
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("Count")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False, fontsize=8)

    stem1 = figures_dir / f"mask_aware_layer_comparison_{hook_point}"
    fig.savefig(stem1.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(stem1.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    created.extend([str(stem1.with_suffix(".png")), str(stem1.with_suffix(".svg"))])

    # 2. Spatially selective neurons: inside Cohen's d vs outside Cohen's d
    d_in = family_arrays["inside_mask"]["cohens_d"].ravel()
    d_out = family_arrays["outside_mask"]["cohens_d"].ravel()
    q_diff = family_arrays["inside_minus_outside"]["q_values"].ravel()
    sig_mask = q_diff < fdr_alpha

    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    # Subsample non-significant points if very large for clean rendering
    non_sig = np.where(~sig_mask)[0]
    if non_sig.size > 5000:
        rng = np.random.default_rng(0)
        non_sig = rng.choice(non_sig, size=5000, replace=False)
    ax.scatter(d_out[non_sig], d_in[non_sig], s=6, alpha=0.25, color="#7f7f7f", label="Non-selective")
    if sig_mask.any():
        ax.scatter(d_out[sig_mask], d_in[sig_mask], s=14, alpha=0.75, color="#2ca02c", label=f"Selective (q < {fdr_alpha})")

    lim = float(max(np.abs(d_in).max(), np.abs(d_out).max(), 0.5)) * 1.05
    ax.plot([-lim, lim], [-lim, lim], linestyle="--", color="#333333", linewidth=1.0, label="y = x")
    ax.axhline(0.0, color="#aaaaaa", linewidth=0.7)
    ax.axvline(0.0, color="#aaaaaa", linewidth=0.7)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Outside-Mask Cohen's d")
    ax.set_ylabel("Inside-Mask Cohen's d")
    ax.set_title(f"Spatially Selective Neurons ({hook_point})")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)

    stem2 = figures_dir / f"mask_aware_selective_neurons_{hook_point}"
    fig.savefig(stem2.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(stem2.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    created.extend([str(stem2.with_suffix(".png")), str(stem2.with_suffix(".svg"))])

    return created


def compute_mask_aware_neuron_stats(
    records: Sequence[TripletRecord],
    activations_dir: Path,
    hook_point: str,
    grid_hw: Tuple[int, int],
    image_size: int,
    out_dir: Path,
    figures_dir: Optional[Path] = None,
    top_k: int = 50,
    n_boot: int = 500,
    fdr_alpha: float = 0.05,
    mask_threshold: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute mask-conditioned neuron-level statistics for LOCAL_EDIT vs ORIGINAL."""
    ensure_dir(out_dir)
    if not records:
        raise ValueError("No records provided for mask-aware neuron analysis")

    # Resolve masks for all records upfront (lightweight) and record coverage
    mask_results: List[Tuple[TripletRecord, PatchMaskResult]] = []
    status_counts: Dict[str, int] = {
        "valid": 0,
        "missing": 0,
        "empty": 0,
        "full_image": 0,
        "invalid": 0,
    }
    per_triplet_coverage: List[Dict[str, Any]] = []

    for rec in records:
        res = resolve_patch_mask(rec, grid_hw=grid_hw, image_size=image_size, threshold=mask_threshold)
        status_counts[res.status] = status_counts.get(res.status, 0) + 1
        per_triplet_coverage.append(
            {
                "triplet_id": rec.triplet_id,
                "status": res.status,
                "source": res.source,
                "n_inside": res.n_inside,
                "n_outside": res.n_outside,
                "detail": res.detail,
            }
        )
        if res.status == "valid":
            mask_results.append((rec, res))

    n_valid = len(mask_results)
    if n_valid == 0:
        raise ValueError(
            f"No valid masked triplets found (status_counts={status_counts}). "
            "Cannot compute inside-vs-outside statistics."
        )

    # Inspect activation shape from first valid triplet
    first_rec = mask_results[0][0]
    with np.load(activations_dir / f"{first_rec.triplet_id}.npz") as first_z:
        sample_arr = first_z[f"original__{hook_point}"]
        num_layers, num_patches, dim = sample_arr.shape
        has_full_gen = f"full_generation__{hook_point}" in first_z

    expected_patches = grid_hw[0] * grid_hw[1]
    if num_patches != expected_patches:
        raise ValueError(
            f"Patch count mismatch: activations have {num_patches} patches, "
            f"but grid_hw={grid_hw} expects {expected_patches}"
        )

    # Stream one triplet at a time to keep RAM usage bounded
    deltas_in = np.zeros((n_valid, num_layers, dim), dtype=np.float32)
    deltas_out = np.zeros((n_valid, num_layers, dim), dtype=np.float32)
    deltas_diff = np.zeros((n_valid, num_layers, dim), dtype=np.float32)
    full_gen_deltas = np.zeros((n_valid, num_layers, dim), dtype=np.float32) if has_full_gen else None

    for idx, (rec, res) in enumerate(mask_results):
        assert res.mask is not None
        with np.load(activations_dir / f"{rec.triplet_id}.npz") as z:
            orig = z[f"original__{hook_point}"].astype(np.float32)
            loc = z[f"local_edit__{hook_point}"].astype(np.float32)
            diff = loc - orig  # Signed difference (L, P, D)
            d_in = diff[:, res.mask, :].mean(axis=1)
            d_out = diff[:, ~res.mask, :].mean(axis=1)
            deltas_in[idx] = d_in
            deltas_out[idx] = d_out
            deltas_diff[idx] = d_in - d_out

            if full_gen_deltas is not None and f"full_generation__{hook_point}" in z:
                full = z[f"full_generation__{hook_point}"].astype(np.float32)
                full_gen_deltas[idx] = (full - orig).mean(axis=1)

    family_inputs = {
        "inside_mask": deltas_in,
        "outside_mask": deltas_out,
        "inside_minus_outside": deltas_diff,
    }

    family_arrays: Dict[str, Dict[str, np.ndarray]] = {}
    family_summaries: Dict[str, Dict[str, Any]] = {}
    csv_paths: Dict[str, str] = {}
    npz_payload: Dict[str, np.ndarray] = {}

    for fam_idx, fam in enumerate(MASK_FAMILIES):
        arrays, ranked, fam_summary = _compute_family_stats(
            deltas=family_inputs[fam],
            top_k=top_k,
            n_boot=n_boot,
            fdr_alpha=fdr_alpha,
            seed=seed + fam_idx,
        )
        family_arrays[fam] = arrays
        family_summaries[fam] = fam_summary
        for k, v in arrays.items():
            npz_payload[f"{fam}__{k}"] = v

        csv_path = out_dir / f"mask_neuron_rankings_{hook_point}_{fam}.csv"
        _write_csv(csv_path, ranked)
        csv_paths[fam] = str(csv_path)

    npz_path = out_dir / f"mask_aware_stats_{hook_point}.npz"
    np.savez(npz_path, **npz_payload)

    # Build 0.1% - 2.0% neuron sweep & special Real/Fake neuron JSON
    sweep_percents: Tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0)
    total_neurons = int(num_layers * dim)
    sweep_results: Dict[str, List[Dict[str, Any]]] = {}
    special_neurons_payload: Dict[str, Any] = {
        "hook_point": hook_point,
        "total_neurons": total_neurons,
        "top_k": int(top_k),
        "sweep_percents": list(sweep_percents),
        "sweep": sweep_results,
        "families": {},
    }
    for fam in ("inside_minus_outside", "inside_mask"):
        arrs = family_arrays[fam]
        d_flat = arrs["cohens_d"].reshape(-1)
        q_flat = arrs["q_values"].reshape(-1)
        c_flat = arrs["directional_consistency"].reshape(-1)
        m_flat = arrs["mean_diff"].reshape(-1)
        order = np.argsort(-np.abs(d_flat))

        fam_sweep: List[Dict[str, Any]] = []
        for pct in sweep_percents:
            k_pct = max(1, min(total_neurons, int(round(total_neurons * pct / 100.0))))
            idx = order[:k_pct]
            fam_sweep.append({
                "percent": float(pct),
                "k": int(k_pct),
                "significant_fdr_count": int((q_flat[idx] <= fdr_alpha).sum()),
                "mean_abs_cohens_d": float(np.abs(d_flat[idx]).mean()),
                "mean_consistency": float(c_flat[idx].mean()),
            })
        sweep_results[fam] = fam_sweep

        def _entry(flat_idx: int, role: str) -> Dict[str, Any]:
            layer_i, neuron_i = divmod(int(flat_idx), int(dim))
            return {
                "layer": int(layer_i),
                "neuron": int(neuron_i),
                "cohens_d": float(d_flat[flat_idx]),
                "mean_diff": float(m_flat[flat_idx]),
                "consistency": float(c_flat[flat_idx]),
                "q_value": float(q_flat[flat_idx]),
                "role": role,
            }

        top_k_list = [
            _entry(int(i), "fake_neuron" if d_flat[i] > 0 else "real_neuron")
            for i in order[:top_k]
        ]
        fake_order = [int(i) for i in order if d_flat[i] > 0][:top_k]
        real_order = [int(i) for i in order if d_flat[i] < 0][:top_k]
        special_neurons_payload["families"][fam] = {
            "top_k_neurons": top_k_list,
            "special_fake_neurons": [_entry(i, "fake_neuron") for i in fake_order],
            "special_real_neurons": [_entry(i, "real_neuron") for i in real_order],
        }

    special_json_path = out_dir / f"special_neurons_{hook_point}.json"
    save_json(special_neurons_payload, special_json_path)

    figures: List[str] = []
    if figures_dir is not None:
        figures = render_mask_aware_figures(
            hook_point=hook_point,
            family_arrays=family_arrays,
            family_summaries=family_summaries,
            figures_dir=figures_dir,
            fdr_alpha=fdr_alpha,
        )

    full_gen_ref: Optional[Dict[str, Any]] = None
    if full_gen_deltas is not None:
        fg_mean = full_gen_deltas.mean(axis=0)
        fg_std = full_gen_deltas.std(axis=0, ddof=1) if n_valid > 1 else np.zeros((num_layers, dim), dtype=np.float32)
        fg_d = fg_mean / (fg_std + 1e-8)
        full_gen_ref = {
            "note": "Whole-image FULL_GENERATION vs ORIGINAL on the same valid-mask triplet subset (not mask-conditioned).",
            "mean_abs_cohens_d_per_layer": [float(np.abs(fg_d[l]).mean()) for l in range(num_layers)],
        }

    summary: Dict[str, Any] = {
        "hook_point": hook_point,
        "config": {
            "grid_hw": list(grid_hw),
            "image_size": image_size,
            "mask_threshold": mask_threshold,
            "top_k": top_k,
            "n_boot": n_boot,
            "fdr_alpha": fdr_alpha,
            "seed": seed,
        },
        "sample_counts": {
            "total_records": len(records),
            "valid_masked_triplets": n_valid,
            "excluded_triplets": len(records) - n_valid,
            "status_breakdown": status_counts,
        },
        "testing_families": {
            "inside_mask": "BH-FDR applied separately across all (layer, neuron) pairs for LOCAL_EDIT - ORIGINAL inside mask.",
            "outside_mask": "BH-FDR applied separately across all (layer, neuron) pairs for LOCAL_EDIT - ORIGINAL outside mask.",
            "inside_minus_outside": "BH-FDR applied separately across all (layer, neuron) pairs for (inside - outside) differential response.",
        },
        "families": family_summaries,
        "full_generation_reference": full_gen_ref,
        "mask_coverage_per_triplet": per_triplet_coverage,
        "outputs": {
            "npz": str(npz_path),
            "csv_rankings": csv_paths,
            "figures": figures,
            "special_neurons_json": str(special_json_path),
        },
    }

    json_path = out_dir / f"mask_aware_summary_{hook_point}.json"
    summary["outputs"]["json"] = str(json_path)
    save_json(summary, json_path)
    return summary
