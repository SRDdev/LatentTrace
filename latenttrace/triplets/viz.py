from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..utils import ensure_dir


def _save_both(fig: plt.Figure, out_stem: Path) -> List[str]:
    png = out_stem.with_suffix(".png")
    svg = out_stem.with_suffix(".svg")
    fig.savefig(png, dpi=180, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return [str(png), str(svg)]


def render_triplet_figures(
    hook_point: str,
    paired_summary: Dict[str, Any],
    spatial_summary: Dict[str, Any],
    baselines_summary: Dict[str, Any],
    spatial_maps_npz: Path,
    figures_dir: Path,
) -> List[str]:
    """Render PNG + SVG figures from computed triplet analysis outputs."""
    ensure_dir(figures_dir)
    created: List[str] = []
    num_layers = int(paired_summary["num_layers"])
    layers = np.arange(num_layers)

    # 1. Layer-wise L2 divergence with 95% bootstrap CIs
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    palette = {
        "local_edit_vs_original": ("#1f77b4", "LOCAL_EDIT vs ORIGINAL"),
        "full_generation_vs_original": ("#d62728", "FULL_GENERATION vs ORIGINAL"),
        "full_generation_vs_local_edit": ("#2ca02c", "FULL_GENERATION vs LOCAL_EDIT"),
    }
    for comp_name, (color, label) in palette.items():
        comp = paired_summary["comparisons"].get(comp_name)
        if not comp:
            continue
        mean = np.asarray(comp["layer_l2_mean"], dtype=np.float64)
        lo = np.asarray(comp["layer_l2_ci95_low"], dtype=np.float64)
        hi = np.asarray(comp["layer_l2_ci95_high"], dtype=np.float64)
        ax.plot(layers, mean, marker="o", color=color, label=label, linewidth=2.0)
        ax.fill_between(layers, lo, hi, color=color, alpha=0.18)
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Mean Patch L2 Divergence")
    ax.set_title(f"Layer-Wise Representation Divergence ({hook_point}, 95% Bootstrap CI)")
    ax.set_xticks(layers)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    created.extend(_save_both(fig, figures_dir / f"layer_divergence_{hook_point}"))

    # 2. BH-FDR significant neurons per layer
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    width = 0.26
    offsets = {
        "local_edit_vs_original": -width,
        "full_generation_vs_original": 0.0,
        "full_generation_vs_local_edit": width,
    }
    for comp_name, (color, label) in palette.items():
        comp = paired_summary["comparisons"].get(comp_name)
        if not comp:
            continue
        counts = np.asarray(comp["significant_neurons_per_layer"], dtype=np.float64)
        ax.bar(layers + offsets[comp_name], counts, width=width, color=color, label=label, alpha=0.88)
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel(f"Significant Neurons (BH-FDR q < {paired_summary['fdr_alpha']})")
    ax.set_title(f"BH-FDR Significant Neurons Across Depth ({hook_point})")
    ax.set_xticks(layers)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    created.extend(_save_both(fig, figures_dir / f"significant_neurons_{hook_point}"))

    # 3. Spatial localization (entropy + inside/outside ratio if available + mean patch grid)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].plot(layers, spatial_summary["entropy_local_edit_mean"], marker="o", label="LOCAL_EDIT vs ORIGINAL")
    axes[0].plot(layers, spatial_summary["entropy_full_gen_mean"], marker="s", label="FULL_GENERATION vs ORIGINAL")
    axes[0].set_xlabel("Transformer Layer")
    axes[0].set_ylabel("Normalized Spatial Entropy [0, 1]")
    axes[0].set_title("Spatial Spread Across Depth")
    axes[0].set_xticks(layers)
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)

    if "inside_outside_ratio_mean" in spatial_summary:
        ratio = np.asarray(spatial_summary["inside_outside_ratio_mean"], dtype=np.float64)
        r_lo = np.asarray(spatial_summary["inside_outside_ratio_ci95_low"], dtype=np.float64)
        r_hi = np.asarray(spatial_summary["inside_outside_ratio_ci95_high"], dtype=np.float64)
        axes[1].plot(layers, ratio, marker="o", color="#9467bd", label="Inside / Outside L2 Ratio")
        axes[1].fill_between(layers, r_lo, r_hi, color="#9467bd", alpha=0.2)
        axes[1].axhline(1.0, linestyle="--", color="gray", linewidth=1.0)
        axes[1].set_xlabel("Transformer Layer")
        axes[1].set_ylabel("Inside / Outside Edit L2 Ratio")
        axes[1].set_title("Edit Mask Localization Across Depth")
        axes[1].set_xticks(layers)
        axes[1].grid(alpha=0.25)
    elif spatial_maps_npz.exists():
        with np.load(spatial_maps_npz) as z:
            pmap = z["mean_patch_l2_local_edit"][-1]
        gh, gw = spatial_summary["grid_hw"]
        im = axes[1].imshow(pmap.reshape(gh, gw), cmap="inferno")
        axes[1].set_title(f"Final Layer ({num_layers - 1}) Mean Patch L2 (LOCAL_EDIT)")
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    created.extend(_save_both(fig, figures_dir / f"spatial_localization_{hook_point}"))

    # 4. Baseline linear probe & single-neuron ROC-AUC
    if not baselines_summary.get("skipped"):
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        for task_name, color, label in (
            ("original_vs_local_edit", "#1f77b4", "ORIGINAL vs LOCAL_EDIT"),
            ("original_vs_full_generation", "#d62728", "ORIGINAL vs FULL_GENERATION"),
        ):
            t = baselines_summary["tasks"].get(task_name)
            if not t:
                continue
            ax.plot(layers, t["linear_probe_auc_per_layer"], marker="o", color=color, label=f"{label} (Linear Probe)")
            ax.plot(layers, t["best_single_neuron_auc_per_layer"], marker="^", linestyle="--", color=color, alpha=0.75, label=f"{label} (Best Neuron)")
        ax.axhline(0.5, linestyle=":", color="gray")
        ax.set_xlabel("Transformer Layer")
        ax.set_ylabel("ROC-AUC (Triplet-Grouped CV)")
        ax.set_ylim(0.4, 1.02)
        ax.set_title(f"Simple Baselines Across Depth ({hook_point})")
        ax.set_xticks(layers)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
        created.extend(_save_both(fig, figures_dir / f"baseline_auc_{hook_point}"))

    return created
