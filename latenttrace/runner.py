from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .analysis import (
    build_forensic_taxonomy_and_dossiers,
    pool_patch_latents,
    run_causal_intervention,
    train_forensic_probe,
)
from .bundle import export_analysis_bundle
from .config import DEFAULT_REGISTRY_PATH, load_config_file, load_named_config, validate_config
from .data import BINARY_LABEL_NAMES, DEFACTIFY_GENERATOR_NAMES, load_vision_samples, save_eval_thumbnails
from .harvest import harvest_or_load_split
from .models import load_vision_backbone
from .sae import (
    BatchTopKSAE,
    compute_dictionary_drift,
    encode_flat_activations,
    evaluate_sae_streaming,
    finetune_sae,
    fit_batch_topk_sae,
    load_pretrained_sae,
    save_sae_checkpoint,
    standardize,
)
from .superposition import (
    compare_raw_vs_sae,
    compute_dictionary_geometry,
    compute_feature_circuits,
    compute_neuron_superposition,
)
from .utils import apply_dotted_overrides, deep_merge, ensure_dir, git_revision, load_json, save_json, set_seed, timestamp
from .viz import render_diagnostic_plots, render_feature_cards


def infer_device(preferred: str) -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_relative(base_path: Path, candidate: str) -> Path:
    path = Path(candidate)
    return path if path.is_absolute() else (base_path.parent / path).resolve()


@torch.no_grad()
def _encode_and_pool_streaming(
    sae: BatchTopKSAE,
    activations: torch.Tensor,
    sample_ids: torch.Tensor,
    num_samples: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    strategy: str = "topk_mean",
    top_k_patches: int = 4,
    samples_per_chunk: int = 128,
) -> torch.Tensor:
    """Encode and pool patch latents sample-chunk by sample-chunk so dense (N_tokens, M) never spikes RAM."""
    sae.eval()
    mean_d = mean.to(device).float()
    std_d = std.to(device).float()
    pooled = torch.zeros(num_samples, sae.latent_dim, dtype=torch.float32)

    for s_start in range(0, num_samples, samples_per_chunk):
        s_end = min(num_samples, s_start + samples_per_chunk)
        chunk_mask = (sample_ids >= s_start) & (sample_ids < s_end)
        if not chunk_mask.any():
            continue
        sub_acts = (activations[chunk_mask].to(device).float() - mean_d) / std_d
        _, sub_lat = sae(sub_acts)
        sub_sids = sample_ids[chunk_mask].to(device)
        for sid in range(s_start, s_end):
            m = sub_sids == sid
            if not m.any():
                continue
            p_vecs = sub_lat[m]
            if strategy == "max":
                pooled[sid] = p_vecs.max(dim=0).values.cpu()
            elif strategy == "topk_mean":
                k = min(top_k_patches, p_vecs.size(0))
                pooled[sid] = torch.topk(p_vecs, k=k, dim=0).values.mean(dim=0).cpu()
            else:
                pooled[sid] = p_vecs.mean(dim=0).cpu()
    return pooled


def build_run_directory(config: Dict[str, Any], root: Path) -> Path:
    run_name = config["name"]
    run_id = f"{timestamp()}_{run_name}"
    return ensure_dir(root / run_name / run_id)


def run_experiment(config: Dict[str, Any], config_path: Path | None = None, command: List[str] | None = None) -> Dict[str, Any]:
    validate_config(config)
    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = infer_device(str(config.get("runtime", {}).get("device", "auto")))

    output_root = Path(config["output"]["root"])
    cache_root = Path(config["output"].get("cache_dir", "cache"))
    run_dir = build_run_directory(config, output_root)
    save_json(config, run_dir / "resolved_config.json")

    print(f"[setup] device={device} run_dir={run_dir}")
    train_samples, eval_samples, dataset_source = load_vision_samples(config["dataset"], seed=seed)
    thumb_dir = cache_root / "eval_thumbnails" / f"{config['name']}_{seed}"
    save_eval_thumbnails(eval_samples, thumb_dir, size=int(config["model"].get("image_size", 224)))

    backbone = load_vision_backbone(config["model"], device=device)
    print(f"[setup] backbone={backbone.model_source} hidden_dim={backbone.hidden_dim} dataset={dataset_source}")

    harvest_cfg = config.get("harvest", {})
    layer_index = int(config["model"]["hidden_layer_index"])
    extract_mode = str(config["model"]["extract_mode"])
    h_batch = int(harvest_cfg.get("batch_size", 32))

    train_split = harvest_or_load_split(
        split_name="train",
        samples=train_samples,
        backbone=backbone,
        dataset_source=dataset_source,
        layer_index=layer_index,
        extract_mode=extract_mode,
        batch_size=h_batch,
        seed=seed,
        device=device,
        cache_root=cache_root / "activations",
        use_cache=bool(harvest_cfg.get("use_cache", True)),
        save_shards=bool(harvest_cfg.get("save_shards", True)),
    )
    eval_split = harvest_or_load_split(
        split_name="eval",
        samples=eval_samples,
        backbone=backbone,
        dataset_source=dataset_source,
        layer_index=layer_index,
        extract_mode=extract_mode,
        batch_size=h_batch,
        seed=seed,
        device=device,
        cache_root=cache_root / "activations",
        use_cache=bool(harvest_cfg.get("use_cache", True)),
        save_shards=bool(harvest_cfg.get("save_shards", True)),
    )

    # Free backbone VRAM before SAE training
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sae_cfg = config["sae"]
    transfer_cfg = config["transfer"]
    mode = str(transfer_cfg["mode"])
    latent_dim = int(sae_cfg["latent_dim"])
    top_k = None if sae_cfg.get("disable_top_k", False) else int(sae_cfg["top_k"])
    sae_batch = int(sae_cfg["batch_size"])
    aux_alpha = float(sae_cfg.get("aux_alpha", 0.03125))
    dead_thresh = int(sae_cfg.get("dead_steps_threshold", 200))

    w_dec_before: Optional[torch.Tensor] = None
    pre_ft_real_freq: Optional[torch.Tensor] = None

    if mode == "scratch":
        print("[run] training BatchTopKSAE from scratch on full forensic stream")
        sae_model, sae_stats, _ = fit_batch_topk_sae(
            train_acts=train_split.activations,
            latent_dim=latent_dim,
            batch_size=sae_batch,
            epochs=int(sae_cfg["epochs"]),
            lr=float(sae_cfg["lr"]),
            sparsity_weight=float(sae_cfg.get("sparsity_weight", 0.0)),
            top_k=top_k,
            device=device,
            aux_alpha=aux_alpha,
            dead_steps_threshold=dead_thresh,
            tag="sae_scratch",
        )
        mean, std = sae_stats.mean, sae_stats.std
    else:
        pretrained_ckpt = transfer_cfg.get("pretrained_checkpoint")
        if pretrained_ckpt:
            print(f"[run] loading pretrained SAE checkpoint: {pretrained_ckpt}")
            sae_model, mean, std = load_pretrained_sae(
                pretrained_ckpt,
                input_dim=train_split.hidden_dim,
                latent_dim=latent_dim,
                top_k=top_k,
                device=device,
            )
            if mean is None or std is None:
                _, mean, std = standardize(train_split.activations)
        else:
            real_acts = train_split.filter_by_label_a(0)
            seed_acts = real_acts if real_acts.numel() > 0 else train_split.activations.float()
            print(f"[run] seeding semantic BatchTopKSAE on {seed_acts.size(0)} COCO-Real patches")
            sae_model, seed_stats, _ = fit_batch_topk_sae(
                train_acts=seed_acts,
                latent_dim=latent_dim,
                batch_size=sae_batch,
                epochs=int(transfer_cfg.get("seed_epochs", sae_cfg["epochs"])),
                lr=float(transfer_cfg.get("seed_lr", sae_cfg["lr"])),
                sparsity_weight=float(sae_cfg.get("sparsity_weight", 0.0)),
                top_k=top_k,
                device=device,
                aux_alpha=aux_alpha,
                dead_steps_threshold=dead_thresh,
                tag="sae_seed",
            )
            mean, std = seed_stats.mean, seed_stats.std

        w_dec_before = sae_model.decoder.weight.detach().cpu().clone()
        real_eval_acts = eval_split.filter_by_label_a(0)
        if real_eval_acts.numel() > 0:
            _, pre_ft_real_freq = evaluate_sae_streaming(sae_model, real_eval_acts, mean, std, device=device)

        if mode == "transfer":
            print("[run] forensic fine-tuning BatchTopKSAE (Sparse Transfer Learning)")
            sae_model, sae_stats, _ = finetune_sae(
                model=sae_model,
                train_acts=train_split.activations,
                mean=mean,
                std=std,
                batch_size=sae_batch,
                epochs=int(transfer_cfg.get("ft_epochs", sae_cfg["epochs"])),
                lr=float(transfer_cfg.get("ft_lr", float(sae_cfg["lr"]) * 0.2)),
                sparsity_weight=float(sae_cfg.get("sparsity_weight", 0.0)),
                device=device,
                aux_alpha=aux_alpha,
                tag="sae_ft",
            )
        else:
            sae_stats = seed_stats if not pretrained_ckpt else None

    if config["output"].get("save_checkpoints", True):
        ckpt_dir = cache_root / "checkpoints" / run_dir.name
        save_sae_checkpoint(sae_model, mean, std, ckpt_dir / "sae_final.pt", extra={"mode": mode})

    print("[run] computing streaming SAE reconstruction & sparsity metrics")
    train_sae_metrics, _ = evaluate_sae_streaming(sae_model, train_split.activations, mean, std, device=device)
    eval_sae_metrics, _ = evaluate_sae_streaming(sae_model, eval_split.activations, mean, std, device=device)
    _, eval_latents = encode_flat_activations(
        sae_model, eval_split.activations, mean, std, device=device, out_dtype=torch.float16
    )

    w_dec_after = sae_model.decoder.weight.detach().cpu().clone()
    w_enc_after = sae_model.encoder.weight.detach().cpu().clone()
    drift = compute_dictionary_drift(w_dec_before, w_dec_after) if w_dec_before is not None else None

    # Pool latents and raw activations by sample for forensic probes
    probe_cfg = config["probes"]
    pool_strategy = str(probe_cfg.get("pool_strategy", "topk_mean"))
    top_k_patches = int(probe_cfg.get("top_k_patches", 4))

    pooled_train_sae = _encode_and_pool_streaming(
        sae_model, train_split.activations, train_split.sample_ids, train_split.num_samples,
        mean=mean, std=std, device=device, strategy=pool_strategy, top_k_patches=top_k_patches,
    )
    pooled_eval_sae = pool_patch_latents(eval_latents, eval_split.sample_ids, eval_split.num_samples, strategy=pool_strategy, top_k_patches=top_k_patches)
    pooled_train_raw = pool_patch_latents(train_split.activations, train_split.sample_ids, train_split.num_samples, strategy="mean")
    pooled_eval_raw = pool_patch_latents(eval_split.activations, eval_split.sample_ids, eval_split.num_samples, strategy="mean")

    print("[run] training Label_A (Binary) and Label_B (6-Generator) forensic probes")
    probe_bin, bin_metrics = train_forensic_probe(
        pooled_train_sae, train_split.label_a, pooled_eval_sae, eval_split.label_a,
        num_labels=2, class_names=BINARY_LABEL_NAMES, device=device,
        epochs=int(probe_cfg["epochs"]), lr=float(probe_cfg["lr"]), weight_decay=float(probe_cfg.get("weight_decay", 1e-4)),
    )
    probe_attr, attr_metrics = train_forensic_probe(
        pooled_train_sae, train_split.label_b, pooled_eval_sae, eval_split.label_b,
        num_labels=len(DEFACTIFY_GENERATOR_NAMES), class_names=DEFACTIFY_GENERATOR_NAMES, device=device,
        epochs=int(probe_cfg["epochs"]), lr=float(probe_cfg["lr"]), weight_decay=float(probe_cfg.get("weight_decay", 1e-4)),
    )
    raw_vs_sae = compare_raw_vs_sae(
        pooled_train_raw, pooled_eval_raw, pooled_train_sae, pooled_eval_sae,
        train_split.label_a, eval_split.label_a, device=device,
        epochs=int(probe_cfg["epochs"]), lr=float(probe_cfg["lr"]),
    )

    # Taxonomy, Feature Dossiers, Superposition Decomposition, Circuits, Causal Ablation
    an_cfg = config["analysis"]
    print("[run] building forensic taxonomy & feature dossiers")
    taxonomy, dossiers, tax_summary = build_forensic_taxonomy_and_dossiers(
        flat_latents=eval_latents,
        pooled_latents=pooled_eval_sae,
        sample_ids=eval_split.sample_ids,
        patch_coords=eval_split.patch_coords,
        patch_stats=eval_split.patch_stats,
        label_a=eval_split.label_a,
        label_b=eval_split.label_b,
        captions=eval_split.captions,
        thumbnail_paths=eval_split.thumbnail_paths,
        probe_bin=probe_bin,
        w_dec=w_dec_after,
        w_enc=w_enc_after,
        drift=drift,
        pre_ft_real_freq=pre_ft_real_freq,
        top_dossiers=int(an_cfg.get("top_dossiers", 60)),
        top_examples=int(an_cfg.get("top_examples", 8)),
    )
    save_json(tax_summary, run_dir / "taxonomy_report.json")
    save_json(dossiers, run_dir / "feature_dossiers.json")

    print("[run] analyzing neuron superposition & feature circuits")
    sup_report = compute_neuron_superposition(
        w_dec=w_dec_after,
        w_enc=w_enc_after,
        latents=eval_latents,
        feature_taxonomy=taxonomy,
        top_neurons=int(an_cfg.get("top_neurons", 30)),
    )
    sup_report["dictionary_geometry"] = compute_dictionary_geometry(w_dec_after, w_dec_before)
    save_json(sup_report, run_dir / "superposition_report.json")

    circuits = compute_feature_circuits(eval_latents, eval_split.sample_ids, eval_split.label_b, DEFACTIFY_GENERATOR_NAMES)
    save_json(circuits, run_dir / "circuits.json")

    ranked_forensic = [
        d["feature_index"]
        for d in sorted(dossiers, key=lambda r: abs(r["attribution"]), reverse=True)
        if d["category"] in {"repurposed_forensic", "generator_signature"}
    ]
    if not ranked_forensic:
        ranked_forensic = [d["feature_index"] for d in dossiers]

    ablation_report = None
    if bool(an_cfg.get("run_ablation", True)):
        print("[run] running causal ablation & steering interventions")
        ablation_report = run_causal_intervention(
            probe=probe_bin,
            pooled_eval=pooled_eval_sae,
            eval_label_a=eval_split.label_a,
            ranked_forensic_features=ranked_forensic,
            device=device,
            k_list=an_cfg.get("ablation_k_list", [1, 3, 5, 10, 25]),
            seed=seed,
        )
        save_json(ablation_report, run_dir / "ablation_report.json")

    # Compact numeric summary arrays for fast local inspection
    np.savez_compressed(
        run_dir / "sae_compact_stats.npz",
        probe_bin_weight=probe_bin.weight.detach().cpu().numpy(),
        probe_attr_weight=probe_attr.weight.detach().cpu().numpy(),
        drift=drift.cpu().numpy() if drift is not None else np.zeros(latent_dim, dtype=np.float32),
    )

    figures_dir = run_dir / "figures"
    plot_paths = render_diagnostic_plots(sup_report, ablation_report, taxonomy, attr_metrics, DEFACTIFY_GENERATOR_NAMES, figures_dir)
    card_paths = render_feature_cards(
        dossiers, eval_latents, eval_split.sample_ids, eval_split.patch_coords, eval_split.grid_hw, figures_dir,
        max_cards=int(an_cfg.get("max_feature_cards", 12)),
    )

    summary = {
        "config_name": config["name"],
        "config_path": str(config_path) if config_path else None,
        "seed": seed,
        "device": str(device),
        "git_revision": git_revision(),
        "dataset_source": dataset_source,
        "model_source": f"{config['model']['model_name']} ({extract_mode}@layer{layer_index})",
        "transfer_mode": mode,
        "run_dir": str(run_dir),
        "harvest": {
            "train_samples": train_split.num_samples,
            "eval_samples": eval_split.num_samples,
            "train_tokens": train_split.num_tokens,
            "eval_tokens": eval_split.num_tokens,
            "hidden_dim": train_split.hidden_dim,
            "grid_hw": list(train_split.grid_hw),
        },
        "sae": {
            "latent_dim": latent_dim,
            "top_k": top_k,
            "train": train_sae_metrics,
            "eval": eval_sae_metrics,
            "mean_drift": float(drift.mean().item()) if drift is not None else 0.0,
        },
        "binary_probe": bin_metrics,
        "attribution_probe": attr_metrics,
        "raw_vs_sae": raw_vs_sae,
        "taxonomy_counts": tax_summary["counts"],
        "superposition_summary": {
            "mean_pr": sup_report["mean_participation_ratio"],
            "mixed_polysemantic_neurons": sup_report["mixed_polysemantic_neurons"],
        },
        "ablation_summary": ablation_report["ablation_sweep"][:3] if ablation_report else [],
        "figures": {"plots": plot_paths, "num_feature_cards": len(card_paths)},
    }
    save_json(summary, run_dir / "summary.json")
    save_json(
        {
            "run_dir": str(run_dir),
            "config_name": config["name"],
            "git_revision": git_revision(),
            "seed": seed,
            "device": str(device),
            "command": command or sys.argv,
        },
        run_dir / "manifest.json",
    )

    if bool(config["output"].get("export_bundle", True)):
        bundle_path = export_analysis_bundle(run_dir)
        print(f"[bundle] exported: {bundle_path}")

    print("\n=== LatentTrace Summary ===")
    print(f"SAE eval R^2={eval_sae_metrics['r2']:.4f} | L0={eval_sae_metrics['l0']:.2f} | dead={eval_sae_metrics['dead_fraction']:.2%}")
    print(f"Binary Probe (Label_A): Acc={bin_metrics['eval_accuracy']:.3f} AUROC={bin_metrics['eval_auroc']:.3f}")
    print(f"Attribution Probe (Label_B): Acc={attr_metrics['eval_accuracy']:.3f} Macro-F1={attr_metrics['eval_macro_f1']:.3f}")
    print(f"Superposition: mean_PR={sup_report['mean_participation_ratio']:.2f} mixed_neurons={sup_report['mixed_polysemantic_neurons']}")
    print(f"Saved: {run_dir}")
    return summary


def compare_runs(run_dirs: List[str]) -> None:
    rows = []
    for run_dir in run_dirs:
        p = Path(run_dir) / "summary.json"
        if not p.exists():
            continue
        s = load_json(p)
        rows.append(
            {
                "run_dir": run_dir,
                "mode": s.get("transfer_mode"),
                "eval_r2": s.get("sae", {}).get("eval", {}).get("r2"),
                "eval_l0": s.get("sae", {}).get("eval", {}).get("l0"),
                "binary_auroc": s.get("binary_probe", {}).get("eval_auroc"),
                "attr_macro_f1": s.get("attribution_probe", {}).get("eval_macro_f1"),
                "mean_pr": s.get("superposition_summary", {}).get("mean_pr"),
            }
        )
    print(json.dumps(rows, indent=2))


def run_sweep(sweep_config: Dict[str, Any], sweep_path: Path, command: List[str] | None = None) -> None:
    base_path = resolve_relative(sweep_path, str(sweep_config["base"]))
    base_config = load_config_file(base_path)
    results = []
    for variant in sweep_config["variants"]:
        vname = variant.get("name", "variant")
        merged = deep_merge(base_config, variant.get("overrides", {}))
        merged["name"] = f"{sweep_config['name']}_{vname}"
        print(f"\n=== Sweep variant: {merged['name']} ===")
        summary = run_experiment(merged, config_path=sweep_path, command=command)
        results.append(
            {
                "variant": vname,
                "transfer_mode": summary.get("transfer_mode"),
                "eval_r2": summary["sae"]["eval"]["r2"],
                "binary_auroc": summary["binary_probe"]["eval_auroc"],
                "attr_macro_f1": summary["attribution_probe"]["eval_macro_f1"],
            }
        )
    sweep_out = ensure_dir(Path(base_config["output"]["root"]) / sweep_config["name"] / timestamp())
    save_json({"sweep": sweep_config["name"], "results": results}, sweep_out / "sweep_summary.json")
    print(f"\n[sweep] saved: {sweep_out / 'sweep_summary.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LatentTrace Vision Mechanistic Interpretability Runner")
    parser.add_argument("--config", type=str, default=None, help="Path to a JSON config file")
    parser.add_argument("--experiment", type=str, default=None, help="Named experiment from configs/registry.json")
    parser.add_argument("--override", action="append", default=[], help="Dotted override, e.g. dataset.max_train_samples=600")
    parser.add_argument("--list-experiments", action="store_true")
    parser.add_argument("--compare", nargs="*", default=None, help="Compare saved run directories")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_experiments:
        from .config import load_registry
        print(json.dumps(load_registry(), indent=2))
        return
    if args.compare is not None and len(args.compare) > 0:
        compare_runs(args.compare)
        return

    if args.config:
        config = load_config_file(args.config)
        config_path = Path(args.config).resolve()
    elif args.experiment:
        config, config_path = load_named_config(args.experiment)
    else:
        config, config_path = load_named_config("defactify_smoke")

    if "base" in config and "variants" in config:
        run_sweep(config, config_path, command=sys.argv)
        return

    if args.override:
        config = apply_dotted_overrides(config, args.override)
    run_experiment(config, config_path=config_path, command=sys.argv)


if __name__ == "__main__":
    main()
