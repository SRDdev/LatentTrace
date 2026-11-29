from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def _load_or_blank(path: Optional[str], size: int = 224) -> np.ndarray:
    if path and Path(path).exists():
        return np.asarray(Image.open(path).convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    return np.zeros((size, size, 3), dtype=np.float32)


def render_feature_cards(
    dossiers: Sequence[Dict[str, Any]],
    flat_latents: torch.Tensor,
    sample_ids: torch.Tensor,
    patch_coords: torch.Tensor,
    grid_hw: Tuple[int, int],
    out_dir: str | Path,
    max_cards: int = 12,
) -> List[str]:
    """Render 2x4 patch-heatmap contact sheets for top forensic and semantic features."""
    cards_dir = Path(out_dir) / "feature_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    gh, gw = grid_hw

    for dossier in dossiers[:max_cards]:
        f_idx = int(dossier["feature_index"])
        examples = dossier.get("top_examples", [])
        if not examples:
            continue

        # Deduplicate by sample_id to show diverse images
        seen_sids = set()
        unique_ex = []
        for ex in examples:
            if ex["sample_id"] not in seen_sids:
                seen_sids.add(ex["sample_id"])
                unique_ex.append(ex)
        unique_ex = unique_ex[:8]

        cols = min(4, max(1, len(unique_ex)))
        rows = 2 if len(unique_ex) > 4 else 1
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.3 * rows))
        axes_flat = np.atleast_1d(axes).ravel()

        for ax in axes_flat:
            ax.axis("off")

        for ax, ex in zip(axes_flat, unique_ex):
            sid = int(ex["sample_id"])
            img_arr = _load_or_blank(ex.get("thumbnail_path"), size=224)
            ax.imshow(img_arr)

            if gh > 1 and gw > 1:
                mask = sample_ids == sid
                heatmap = np.zeros((gh, gw), dtype=np.float32)
                if mask.any():
                    coords = patch_coords[mask].numpy()
                    vals = flat_latents[mask, f_idx].float().numpy()
                    for (r, c), v in zip(coords, vals):
                        if 0 <= r < gh and 0 <= c < gw:
                            heatmap[r, c] = v
                hm_img = Image.fromarray(heatmap).resize((224, 224), Image.Resampling.BILINEAR)
                hm_arr = np.asarray(hm_img, dtype=np.float32)
                if hm_arr.max() > 0:
                    hm_arr = hm_arr / hm_arr.max()
                ax.imshow(hm_arr, cmap="inferno", alpha=0.45, vmin=0.0, vmax=1.0)

            ax.set_title(
                f"{ex['generator']} | act={ex['activation']:.2f}\np({ex['patch_row']},{ex['patch_col']})",
                fontsize=8,
            )

        concepts = ", ".join(c["word"] for c in dossier.get("top_concepts", [])[:3]) or "-"
        fig.suptitle(
            f"Feature #{f_idx} [{dossier['category']}] | dom={dossier['dominant_generator']} | "
            f"AUC={dossier['auroc']:.2f} drift={dossier['drift']:.3f} | concepts: {concepts}",
            fontsize=9.5,
        )
        plt.tight_layout()
        card_path = cards_dir / f"feature_{f_idx:04d}.png"
        fig.savefig(card_path, dpi=130)
        plt.close(fig)
        saved.append(str(card_path))

    return saved


def render_diagnostic_plots(
    superposition_report: Dict[str, Any],
    ablation_report: Optional[Dict[str, Any]],
    taxonomy: Dict[int, Dict[str, Any]],
    attr_probe_metrics: Optional[Dict[str, Any]],
    generator_names: Sequence[str],
    figures_dir: str | Path,
) -> Dict[str, str]:
    """Generate summary diagnostic figures for superposition, causal ablation, taxonomy, and confusion matrix."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1. Superposition Overview
    pr_vals = superposition_report.get("all_pr_values", [])
    top_neurons = superposition_report.get("top_polysemantic_neurons", [])[:8]
    if pr_vals:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        ax1.hist(pr_vals, bins=min(30, max(5, len(pr_vals) // 4)), color="#3b82f6", edgecolor="white")
        ax1.axvline(superposition_report["mean_participation_ratio"], color="#ef4444", linestyle="--", label="Mean PR")
        ax1.set_title("Raw Backbone Neuron Polysemanticity (PR)")
        ax1.set_xlabel("Participation Ratio (effective SAE latents per neuron)")
        ax1.set_ylabel("Neuron Count")
        ax1.legend()

        if top_neurons:
            labels = [f"N{r['neuron_index']}" for r in top_neurons]
            sem_s = [r["semantic_energy_share"] for r in top_neurons]
            for_s = [r["forensic_energy_share"] for r in top_neurons]
            x = np.arange(len(labels))
            ax2.bar(x, sem_s, label="Semantic Latents", color="#10b981")
            ax2.bar(x, for_s, bottom=sem_s, label="Forensic Latents", color="#f97316")
            ax2.set_xticks(x)
            ax2.set_xticklabels(labels)
            ax2.set_ylim(0, 1.05)
            ax2.set_title("Top Polysemantic Mixed Neurons")
            ax2.set_ylabel("Energy Share")
            ax2.legend()

        plt.tight_layout()
        p = fig_dir / "superposition_overview.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["superposition_overview"] = str(p)

    # 2. Causal Ablation Curve
    if ablation_report and ablation_report.get("ablation_sweep"):
        sweep = ablation_report["ablation_sweep"]
        ks = [r["k_ablated"] for r in sweep]
        t_flip = [r["targeted_fake_to_real_flip_rate"] for r in sweep]
        r_flip = [r["random_flip_rate_mean"] for r in sweep]
        r_std = [r["random_flip_rate_std"] for r in sweep]
        t_auc = [r["targeted_auroc"] for r in sweep]
        r_auc = [r["random_auroc_mean"] for r in sweep]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        ax1.plot(ks, t_flip, marker="o", color="#dc2626", linewidth=2, label="Targeted Forensic Ablation")
        ax1.errorbar(ks, r_flip, yerr=r_std, marker="s", color="#64748b", linestyle="--", label="Random Active Control")
        ax1.set_title("Causal Necessity: Fake → Real Flip Rate")
        ax1.set_xlabel("# Ablated Top SAE Features")
        ax1.set_ylabel("Fake → Real Flip Rate")
        ax1.set_ylim(-0.05, 1.05)
        ax1.legend()

        ax2.plot(ks, t_auc, marker="o", color="#dc2626", linewidth=2, label="Targeted Ablation")
        ax2.plot(ks, r_auc, marker="s", color="#64748b", linestyle="--", label="Random Control")
        ax2.set_title("Binary Detection AUROC Under Ablation")
        ax2.set_xlabel("# Ablated Top SAE Features")
        ax2.set_ylabel("Eval AUROC")
        ax2.set_ylim(0.0, 1.05)
        ax2.legend()

        plt.tight_layout()
        p = fig_dir / "causal_ablation_curve.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["causal_ablation_curve"] = str(p)

    # 3. Taxonomy Scatter (Drift vs. AUROC)
    active = [v for v in taxonomy.values() if v.get("category") != "dead"]
    if active:
        fig, ax = plt.subplots(figsize=(6.8, 4.8))
        palette = {
            "retained_semantic": "#10b981",
            "repurposed_forensic": "#f97316",
            "generator_signature": "#8b5cf6",
        }
        for cat, color in palette.items():
            pts = [v for v in active if v["category"] == cat]
            if pts:
                ax.scatter(
                    [v["drift"] for v in pts],
                    [v["auroc"] for v in pts],
                    s=18,
                    alpha=0.7,
                    color=color,
                    label=f"{cat} ({len(pts)})",
                )
        ax.axhline(0.5, color="#94a3b8", linestyle=":", linewidth=1)
        ax.set_title("SAE Feature Taxonomy: Dictionary Drift vs. Forensic AUROC")
        ax.set_xlabel("Decoder Cosine Drift (1 - cos)")
        ax.set_ylabel("Single-Feature Binary AUROC")
        ax.legend()
        plt.tight_layout()
        p = fig_dir / "taxonomy_scatter.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["taxonomy_scatter"] = str(p)

    # 4. Generator Attribution Confusion Matrix
    if attr_probe_metrics and "confusion_matrix" in attr_probe_metrics:
        cm = np.asarray(attr_probe_metrics["confusion_matrix"], dtype=np.float32)
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(generator_names)))
        ax.set_yticks(range(len(generator_names)))
        ax.set_xticklabels(generator_names, rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(generator_names, fontsize=8)
        ax.set_xlabel("Predicted Generator")
        ax.set_ylabel("True Generator")
        ax.set_title(f"6-Way Generator Attribution (Macro-F1={attr_probe_metrics.get('eval_macro_f1', 0):.3f})")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() * 0.5 else "black")
        plt.tight_layout()
        p = fig_dir / "generator_confusion.png"
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["generator_confusion"] = str(p)

    return paths
