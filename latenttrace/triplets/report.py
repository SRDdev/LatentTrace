from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from ..utils import ensure_dir, save_json


def generate_experiment_report(
    experiment_meta: Dict[str, Any],
    hook_results: Dict[str, Dict[str, Any]],
    figures: List[str],
    out_dir: Path,
) -> Dict[str, Path]:
    """Write `summary_report.json` and `summary_report.md` from observed analysis outputs."""
    ensure_dir(out_dir)
    json_path = out_dir / "summary_report.json"
    md_path = out_dir / "summary_report.md"

    payload = {
        "experiment_meta": experiment_meta,
        "hooks": hook_results,
        "figures": figures,
    }
    save_json(payload, json_path)

    arch = experiment_meta.get("architecture", {})
    env = experiment_meta.get("environment", {})
    lines = [
        "# SigLIP 2 Triplet Raw-Activation Analysis Report",
        "",
        "## 1. Experiment & Environment",
        f"- **Model:** `{arch.get('model_source')}` (`{arch.get('model_class')}`)",
        f"- **Verified Architecture:** {arch.get('num_layers')} layers, hidden={arch.get('hidden_size')}, intermediate={arch.get('intermediate_size')}, image={arch.get('image_size')}, patch={arch.get('patch_size')}, patches={arch.get('num_patches')}, has_cls_token={arch.get('has_cls_token')}",
        f"- **Trainable Parameters:** {arch.get('trainable_params')} (frozen={arch.get('trainable_params') == 0})",
        f"- **Triplets Analyzed:** {experiment_meta.get('num_triplets')}",
        f"- **Dataset Manifest SHA-256:** `{experiment_meta.get('dataset_manifest_sha256', '')}`",
        f"- **Git Commit:** `{env.get('git_commit')}` (dirty={env.get('git_dirty')})",
        f"- **PyTorch / Transformers:** `{env.get('torch_version')}` / `{env.get('transformers_version')}`",
        "",
    ]

    for hp, res in hook_results.items():
        paired = res["paired"]
        spatial = res["spatial"]
        baselines = res["baselines"]
        lines.extend([
            f"## 2. Hook Point: `{hp}`",
            "",
            "### Paired Condition Comparisons",
        ])
        for comp_name, comp in paired.get("comparisons", {}).items():
            peak_layer = int(max(range(len(comp["layer_l2_mean"])), key=lambda i: comp["layer_l2_mean"][i]))
            lines.append(
                f"- **{comp_name}**: significant neurons (BH-FDR q < {paired['fdr_alpha']}) = {comp['significant_neurons_total']}; "
                f"peak mean patch L2 at Layer {peak_layer} ({comp['layer_l2_mean'][peak_layer]:.4f})"
            )
            top3 = comp.get("top_neurons", [])[:3]
            if top3:
                top_str = ", ".join(
                    f"L{n['layer']}:N{n['neuron']} (d={n['cohens_d']:.3f}, cons={n['directional_consistency']:.2f}, q={n['fdr_q_value']:.2e})"
                    for n in top3
                )
                lines.append(f"  - Top neurons: {top_str}")

        lines.extend([
            "",
            "### Spatial Localization",
            f"- Triplets with spatial mask/bbox: {spatial.get('num_triplets_with_spatial_mask')} / {spatial.get('num_triplets')}",
        ])
        if "inside_outside_ratio_mean" in spatial:
            ratios = spatial["inside_outside_ratio_mean"]
            lines.append(f"- Inside/Outside Edit L2 Ratio (Layer 0 -> Final): {ratios[0]:.3f} -> {ratios[-1]:.3f}")

        if not baselines.get("skipped"):
            lines.extend(["", "### Simple Baselines (Triplet-Grouped CV)"])
            for task_name, t in baselines.get("tasks", {}).items():
                aucs = t["linear_probe_auc_per_layer"]
                best_l = int(max(range(len(aucs)), key=lambda i: aucs[i]))
                lines.append(f"- **{task_name}**: best linear probe ROC-AUC = {aucs[best_l]:.4f} (Layer {best_l})")
        lines.append("")

    if figures:
        lines.append("## 3. Generated Figures")
        for fig in figures:
            lines.append(f"- `{fig}`")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
