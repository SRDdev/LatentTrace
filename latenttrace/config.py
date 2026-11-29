from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from .utils import deep_merge, load_json


DEFAULT_REGISTRY_PATH = Path("configs/registry.json")


def _resolve_path(base: Path, candidate: str) -> Path:
    path = Path(candidate)
    return path if path.is_absolute() else (base.parent / path).resolve()


def load_config_file(path: str | Path) -> Dict[str, Any]:
    path = Path(path).resolve()
    raw = load_json(path)
    includes = raw.pop("include", []) or raw.pop("includes", [])
    if isinstance(includes, str):
        includes = [includes]
    merged: Dict[str, Any] = {}
    for include in includes:
        merged = deep_merge(merged, load_config_file(_resolve_path(path, include)))
    return deep_merge(merged, raw)


def load_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> Dict[str, Any]:
    if not Path(path).exists():
        return {"experiments": {}, "sweeps": {}}
    return load_json(path)


def load_named_config(name: str, registry_path: str | Path = DEFAULT_REGISTRY_PATH) -> Tuple[Dict[str, Any], Path]:
    registry = load_registry(registry_path)
    for section in ("experiments", "sweeps", "configs"):
        if name in registry.get(section, {}):
            rel = registry[section][name]
            cfg_path = (Path(registry_path).parent / rel).resolve()
            return load_config_file(cfg_path), cfg_path
    raise KeyError(f"Unknown config '{name}'. Add it to {registry_path}.")


def validate_config(config: Dict[str, Any]) -> None:
    required = ["name", "dataset", "model", "sae", "transfer", "probes", "analysis", "output"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")

    dataset = config["dataset"]
    for key in ["source", "max_train_samples", "max_eval_samples"]:
        if key not in dataset:
            raise ValueError(f"dataset.{key} is required")

    model = config["model"]
    for key in ["model_name", "hidden_layer_index", "load_mode", "extract_mode"]:
        if key not in model:
            raise ValueError(f"model.{key} is required")

    sae = config["sae"]
    for key in ["latent_dim", "top_k", "epochs", "lr", "batch_size"]:
        if key not in sae:
            raise ValueError(f"sae.{key} is required")
    if int(sae["latent_dim"]) <= 0:
        raise ValueError("sae.latent_dim must be > 0")

    transfer = config["transfer"]
    if transfer.get("mode") not in {"transfer", "scratch", "frozen_semantic"}:
        raise ValueError("transfer.mode must be one of: transfer, scratch, frozen_semantic")

    probes = config["probes"]
    for key in ["epochs", "lr", "pool_strategy"]:
        if key not in probes:
            raise ValueError(f"probes.{key} is required")

    output = config["output"]
    if "root" not in output:
        raise ValueError("output.root is required")
