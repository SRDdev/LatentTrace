from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .analysis import ablate_probe_features, pool_latents_by_sample, top_feature_report, train_linear_probe
from .config import DEFAULT_REGISTRY_PATH, load_config_file, load_named_config, validate_config
from .data import TextClassificationDataset, collate_text_batch, load_text_samples
from .models import load_model_and_tokenizer
from .sae import encode_flat_activations, fit_sae
from .utils import apply_dotted_overrides, deep_merge, ensure_dir, git_revision, load_json, save_json, set_seed, timestamp


def infer_device(preferred: str) -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_relative(base_path: Path, candidate: str) -> Path:
    path = Path(candidate)
    return path if path.is_absolute() else (base_path.parent / path).resolve()


def get_dataloader(samples, tokenizer, max_length: int, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TextClassificationDataset(samples, tokenizer, max_length=max_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_text_batch)


def evaluate_classifier(model, dataloader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            preds = outputs.logits.argmax(dim=-1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            loss_sum += loss.item() * labels.size(0)
    return {"loss": loss_sum / max(total, 1), "accuracy": correct / max(total, 1), "samples": total}


def train_classifier(model, train_loader: DataLoader, eval_loader: DataLoader, device: torch.device, epochs: int, lr: float, weight_decay: float, max_grad_norm: float) -> Dict[str, Any]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0
        total_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            bs = labels.size(0)
            total += bs
            total_loss += loss.item() * bs
        train_metrics = evaluate_classifier(model, train_loader, device)
        eval_metrics = evaluate_classifier(model, eval_loader, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": total_loss / max(total, 1),
            "train_accuracy": train_metrics["accuracy"],
            "eval_loss": eval_metrics["loss"],
            "eval_accuracy": eval_metrics["accuracy"],
        }
        history.append(record)
        print(
            f"[classifier] epoch {epoch + 1}/{epochs} "
            f"train_loss={record['train_loss']:.4f} train_acc={record['train_accuracy']:.3f} "
            f"eval_acc={record['eval_accuracy']:.3f}"
        )
    return {"history": history, "final_eval": evaluate_classifier(model, eval_loader, device)}


@torch.no_grad()
def harvest_flat_activations(model, tokenizer, dataloader: DataLoader, device: torch.device, layer_index: int) -> Dict[str, Any]:
    model.eval()
    flat_acts = []
    sample_ids = []
    token_texts: List[str] = []
    texts: List[str] = []
    labels = []
    selected_layer = None
    global_token_index = 0
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("Model did not return hidden states")
        if selected_layer is None:
            selected_layer = layer_index if layer_index >= 0 else len(hidden_states) + layer_index
        layer_hidden = hidden_states[selected_layer].detach().cpu()
        masks = attention_mask.cpu().bool()
        batch_size = input_ids.size(0)
        for i in range(batch_size):
            valid = masks[i]
            token_vecs = layer_hidden[i, valid]
            ids = input_ids[i, valid].cpu().tolist()
            tokens = tokenizer.convert_ids_to_tokens(ids) if hasattr(tokenizer, "convert_ids_to_tokens") else [str(t) for t in ids]
            flat_acts.append(token_vecs)
            sample_ids.extend([len(texts)] * token_vecs.size(0))
            token_texts.extend(tokens)
            texts.append(batch["text"][i])
            labels.append(int(batch["labels"][i].item()))
            global_token_index += token_vecs.size(0)
    if flat_acts:
        flat_acts_tensor = torch.cat(flat_acts, dim=0)
    else:
        flat_acts_tensor = torch.empty(0, 0)
    return {
        "flat_activations": flat_acts_tensor,
        "sample_ids": torch.tensor(sample_ids, dtype=torch.long),
        "token_texts": token_texts,
        "texts": texts,
        "labels": torch.tensor(labels, dtype=torch.long),
        "layer_index": selected_layer,
    }


def build_run_directory(config: Dict[str, Any], root: Path) -> Path:
    run_name = config["name"]
    run_id = f"{timestamp()}_{run_name}"
    return ensure_dir(root / run_name / run_id)


def run_experiment(config: Dict[str, Any], config_path: Path | None = None, command: List[str] | None = None) -> Dict[str, Any]:
    validate_config(config)
    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = infer_device(str(config["runtime"]["device"]))

    output_root = Path(config["output"]["root"])
    run_dir = build_run_directory(config, output_root)
    ensure_dir(run_dir)
    save_json(config, run_dir / "resolved_config.json")

    dataset_cfg = config["dataset"]
    train_samples, eval_samples, label_names, dataset_source = load_text_samples(dataset_cfg, seed=seed)
    num_labels = len(label_names)

    tokenizer, model, model_source = load_model_and_tokenizer(
        config["model"],
        num_labels=num_labels,
        train_samples=train_samples,
        max_length=int(config["training"]["max_length"]),
        device=device,
    )

    train_loader = get_dataloader(train_samples, tokenizer, int(config["training"]["max_length"]), int(config["training"]["batch_size"]), True)
    eval_loader = get_dataloader(eval_samples, tokenizer, int(config["training"]["max_length"]), int(config["training"]["batch_size"]), False)

    stages = config.get("stages", ["classifier", "harvest", "sae", "probe", "analysis"])
    summary: Dict[str, Any] = {
        "config_name": config["name"],
        "config_path": str(config_path) if config_path else None,
        "seed": seed,
        "device": str(device),
        "git_revision": git_revision(),
        "dataset_source": dataset_source,
        "model_source": model_source,
        "run_dir": str(run_dir),
        "dataset": {
            "name": dataset_cfg["name"],
            "config": dataset_cfg.get("config"),
            "train_samples": len(train_samples),
            "eval_samples": len(eval_samples),
            "labels": label_names,
        },
    }

    classifier_stats = None
    if "classifier" in stages:
        print("[run] training classifier")
        classifier_stats = train_classifier(
            model,
            train_loader,
            eval_loader,
            device=device,
            epochs=int(config["training"]["classifier_epochs"]),
            lr=float(config["training"]["classifier_lr"]),
            weight_decay=float(config["training"].get("classifier_weight_decay", 0.01)),
            max_grad_norm=float(config["training"].get("max_grad_norm", 1.0)),
        )
        summary["classifier"] = classifier_stats

    train_harvest = eval_harvest = None
    if "harvest" in stages or "sae" in stages or "probe" in stages or "analysis" in stages:
        print("[run] harvesting hidden states")
        train_harvest = harvest_flat_activations(model, tokenizer, train_loader, device=device, layer_index=int(config["model"]["hidden_layer_index"]))
        eval_harvest = harvest_flat_activations(model, tokenizer, eval_loader, device=device, layer_index=int(config["model"]["hidden_layer_index"]))
        summary["harvest"] = {
            "layer_index": train_harvest["layer_index"],
            "hidden_dim": int(train_harvest["flat_activations"].size(-1)) if train_harvest["flat_activations"].numel() else 0,
            "train_tokens": int(train_harvest["flat_activations"].size(0)),
            "eval_tokens": int(eval_harvest["flat_activations"].size(0)),
        }
        if config["output"].get("save_activations", True):
            save_json(
                {
                    "layer_index": summary["harvest"]["layer_index"],
                    "hidden_dim": summary["harvest"]["hidden_dim"],
                    "train_tokens": summary["harvest"]["train_tokens"],
                    "eval_tokens": summary["harvest"]["eval_tokens"],
                },
                run_dir / "activation_cache_meta.json",
            )
            torch.save(train_harvest["flat_activations"], run_dir / "train_flat_activations.pt")
            torch.save(eval_harvest["flat_activations"], run_dir / "eval_flat_activations.pt")

    sae_model = sae_stats = train_recon = eval_recon = None
    if "sae" in stages:
        print("[run] fitting SAE")
        sae_model, sae_stats, _ = fit_sae(
            train_harvest["flat_activations"],
            latent_dim=int(config["sae"]["latent_dim"]),
            batch_size=int(config["sae"].get("batch_size", config["training"]["batch_size"])),
            epochs=int(config["sae"]["epochs"]),
            lr=float(config["sae"]["lr"]),
            sparsity_weight=float(config["sae"]["sparsity_weight"]),
            top_k=None if config["sae"].get("disable_top_k", False) else int(config["sae"]["top_k"]),
            device=device,
        )
        train_recon, train_latents = encode_flat_activations(sae_model, train_harvest["flat_activations"], sae_stats.mean, sae_stats.std, device=device)
        eval_recon, eval_latents = encode_flat_activations(sae_model, eval_harvest["flat_activations"], sae_stats.mean, sae_stats.std, device=device)
        summary["sae"] = {
            "latent_dim": int(config["sae"]["latent_dim"]),
            "history": sae_stats.history,
            "train_recon_mse": float(torch.nn.functional.mse_loss(train_recon, (train_harvest["flat_activations"] - sae_stats.mean) / sae_stats.std).item()),
            "eval_recon_mse": float(torch.nn.functional.mse_loss(eval_recon, (eval_harvest["flat_activations"] - sae_stats.mean) / sae_stats.std).item()),
            "avg_active_features": float((train_latents > 0).float().sum(dim=1).mean().item()),
        }
        if config["output"].get("save_checkpoints", True):
            torch.save(
                {
                    "state_dict": sae_model.state_dict(),
                    "mean": sae_stats.mean,
                    "std": sae_stats.std,
                    "config": config["sae"],
                },
                run_dir / "sae_checkpoint.pt",
            )

    probe = probe_stats = None
    pooled_train_latents = pooled_eval_latents = None
    if "probe" in stages and sae_model is not None:
        print("[run] training linear probe on SAE latents")
        pooled_train_latents = pool_latents_by_sample(train_latents, train_harvest["sample_ids"], len(train_harvest["texts"]), strategy=str(config["analysis"].get("pool_strategy", "mean")))
        pooled_eval_latents = pool_latents_by_sample(eval_latents, eval_harvest["sample_ids"], len(eval_harvest["texts"]), strategy=str(config["analysis"].get("pool_strategy", "mean")))
        probe, probe_stats = train_linear_probe(
            pooled_train_latents,
            train_harvest["labels"],
            pooled_eval_latents,
            eval_harvest["labels"],
            num_labels=num_labels,
            device=device,
            epochs=int(config["training"]["probe_epochs"]),
            lr=float(config["training"]["probe_lr"]),
            weight_decay=float(config["training"].get("probe_weight_decay", 0.0)),
        )
        summary["probe"] = probe_stats

    feature_report = None
    ablation_report = None
    if "analysis" in stages and sae_model is not None:
        print("[run] building feature report")
        feature_report = top_feature_report(
            train_latents,
            train_harvest["sample_ids"],
            train_harvest["token_texts"],
            train_harvest["texts"],
            train_harvest["labels"],
            label_names,
            top_features=int(config["analysis"]["top_features"]),
            top_examples=int(config["analysis"]["top_examples"]),
        )
        save_json(feature_report, run_dir / "feature_report.json")
        with (run_dir / "feature_report.jsonl").open("w", encoding="utf-8") as f:
            for row in feature_report:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if bool(config["analysis"]["run_ablation"]) and probe is not None:
            top_feature_indices = [row["feature_index"] for row in feature_report[: min(3, len(feature_report))]]
            ablation_report = ablate_probe_features(
                probe,
                pooled_eval_latents,
                eval_harvest["labels"],
                top_feature_indices,
                device=device,
            )
            save_json(ablation_report, run_dir / "ablation_report.json")
        summary["analysis"] = {
            "top_features": feature_report,
            "ablation": ablation_report,
        }

    save_json(summary, run_dir / "summary.json")
    manifest = {
        "run_dir": str(run_dir),
        "config_name": config["name"],
        "config_path": str(config_path) if config_path else None,
        "resolved_config_path": str(run_dir / "resolved_config.json"),
        "git_revision": git_revision(),
        "seed": seed,
        "device": str(device),
        "command": command or sys.argv,
    }
    save_json(manifest, run_dir / "manifest.json")

    print("\n=== Summary ===")
    if classifier_stats is not None:
        print(f"classifier eval accuracy: {classifier_stats['final_eval']['accuracy']:.3f}")
    if sae_stats is not None:
        print(f"SAE train recon MSE: {summary['sae']['train_recon_mse']:.4f}")
        print(f"SAE eval recon MSE: {summary['sae']['eval_recon_mse']:.4f}")
        print(f"SAE avg active features: {summary['sae']['avg_active_features']:.2f}")
    if probe_stats is not None:
        print(f"probe train accuracy: {probe_stats['train_accuracy']:.3f}")
        print(f"probe eval accuracy: {probe_stats['eval_accuracy']:.3f}")
    print(f"saved: {run_dir}")
    return summary


def compare_runs(run_dirs: List[str]) -> None:
    rows = []
    for run_dir in run_dirs:
        summary_path = Path(run_dir) / "summary.json"
        if not summary_path.exists():
            print(f"[skip] {run_dir} has no summary.json")
            continue
        summary = load_json(summary_path)
        row = {
            "run_dir": run_dir,
            "config_name": summary.get("config_name"),
            "classifier_eval_accuracy": summary.get("classifier", {}).get("final_eval", {}).get("accuracy"),
            "sae_train_recon_mse": summary.get("sae", {}).get("train_recon_mse"),
            "sae_eval_recon_mse": summary.get("sae", {}).get("eval_recon_mse"),
            "probe_eval_accuracy": summary.get("probe", {}).get("eval_accuracy"),
        }
        rows.append(row)
    print(json.dumps(rows, indent=2))


def run_sweep(sweep_config: Dict[str, Any], sweep_path: Path, command: List[str] | None = None) -> None:
    base_path = resolve_relative(sweep_path, str(sweep_config["base"]))
    base_config = load_config_file(base_path)
    results = []
    for variant in sweep_config["variants"]:
        variant_name = variant.get("name", "variant")
        merged = deep_merge(base_config, variant.get("overrides", {}))
        merged["name"] = f"{sweep_config['name']}_{variant_name}"
        print(f"\n=== Sweep variant: {merged['name']} ===")
        summary = run_experiment(merged, config_path=sweep_path, command=command)
        results.append({
            "variant": variant_name,
            "run_name": merged["name"],
            "summary": {
                "classifier_eval_accuracy": summary.get("classifier", {}).get("final_eval", {}).get("accuracy"),
                "sae_train_recon_mse": summary.get("sae", {}).get("train_recon_mse"),
                "sae_eval_recon_mse": summary.get("sae", {}).get("eval_recon_mse"),
                "probe_eval_accuracy": summary.get("probe", {}).get("eval_accuracy"),
            },
        })
    sweep_out = ensure_dir(Path(base_config["output"]["root"]) / sweep_config["name"] / timestamp())
    save_json({"sweep": sweep_config["name"], "results": results}, sweep_out / "sweep_summary.json")
    print(f"\n[sweep] saved: {sweep_out / 'sweep_summary.json'}")


def list_experiments(registry_path: str = str(DEFAULT_REGISTRY_PATH)) -> None:
    from .config import load_registry

    registry = load_registry(registry_path)
    print(json.dumps(registry, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LatentTrace research experimentation runner")
    parser.add_argument("--config", type=str, default=None, help="Path to a JSON config file")
    parser.add_argument("--experiment", type=str, default=None, help="Named experiment from configs/registry.json")
    parser.add_argument("--override", action="append", default=[], help="Dotted override, e.g. training.classifier_epochs=1")
    parser.add_argument("--list-experiments", action="store_true")
    parser.add_argument("--compare", nargs="*", default=None, help="Compare saved run directories")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_experiments:
        list_experiments()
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
        config, config_path = load_named_config("sst2_research")

    if "base" in config and "variants" in config:
        run_sweep(config, config_path, command=sys.argv)
        return

    if args.override:
        config = apply_dotted_overrides(config, args.override)
    run_experiment(config, config_path=config_path, command=sys.argv)


if __name__ == "__main__":
    main()
