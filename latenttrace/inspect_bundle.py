from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .utils import load_json


def resolve_bundle_dir(target: str | Path, unpack_to: Optional[str | Path] = None) -> Path:
    """Accept either an unpacked run directory or a `<run_id>_bundle.zip` and return the run directory."""
    p = Path(target)
    if p.is_dir():
        return p
    if p.is_file() and p.suffix == ".zip":
        dest = Path(unpack_to) if unpack_to else p.parent
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "r") as zf:
            zf.extractall(dest)
            top_dirs = {Path(name).parts[0] for name in zf.namelist() if Path(name).parts}
        if len(top_dirs) == 1:
            candidate = dest / next(iter(top_dirs))
            if candidate.is_dir():
                return candidate
        return dest
    raise FileNotFoundError(f"Bundle path '{target}' not found")


def _load_optional(run_dir: Path, name: str) -> Any:
    p = run_dir / name
    return load_json(p) if p.exists() else None


def print_summary(run_dir: Path) -> None:
    summary = _load_optional(run_dir, "summary.json") or {}
    tax = _load_optional(run_dir, "taxonomy_report.json") or {}
    sup = _load_optional(run_dir, "superposition_report.json") or {}
    abl = _load_optional(run_dir, "ablation_report.json") or {}

    out = {
        "run_dir": str(run_dir),
        "config_name": summary.get("config_name"),
        "backbone": summary.get("model_source"),
        "dataset": summary.get("dataset_source"),
        "sae": summary.get("sae"),
        "binary_probe": summary.get("binary_probe"),
        "attribution_probe": {
            k: v for k, v in (summary.get("attribution_probe") or {}).items() if k != "confusion_matrix"
        },
        "raw_vs_sae": summary.get("raw_vs_sae"),
        "taxonomy_counts": tax.get("counts"),
        "superposition": {
            "mean_pr": sup.get("mean_participation_ratio"),
            "mixed_polysemantic_neurons": sup.get("mixed_polysemantic_neurons"),
        },
        "ablation_top": abl.get("ablation_sweep", [])[:3],
    }
    print(json.dumps(out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a LatentTrace run directory or Colab bundle zip")
    parser.add_argument("target", type=str, help="Path to run directory or <run_id>_bundle.zip")
    parser.add_argument("--unpack-to", type=str, default=None, help="Directory to extract zip bundle into")
    parser.add_argument("--summary", action="store_true", help="Print high-level metrics & taxonomy summary")
    parser.add_argument("--superposition", action="store_true", help="Print top polysemantic neurons and decompositions")
    parser.add_argument("--neuron", type=int, default=None, help="Inspect specific raw backbone neuron index")
    parser.add_argument("--feature", type=int, default=None, help="Inspect specific SAE latent dossier")
    parser.add_argument("--generator", type=str, default=None, help="Filter dossiers by dominant generator")
    parser.add_argument("--circuits", action="store_true", help="Print top co-activating feature circuits")
    args = parser.parse_args()

    run_dir = resolve_bundle_dir(args.target, unpack_to=args.unpack_to)

    if args.summary or not any([args.superposition, args.neuron is not None, args.feature is not None, args.generator, args.circuits]):
        print_summary(run_dir)

    if args.superposition:
        sup = _load_optional(run_dir, "superposition_report.json") or {}
        print("\n=== Top Polysemantic Neurons ===")
        print(json.dumps(sup.get("top_polysemantic_neurons", [])[:10], indent=2))

    if args.neuron is not None:
        sup = _load_optional(run_dir, "superposition_report.json") or {}
        matches = [r for r in sup.get("top_polysemantic_neurons", []) if r["neuron_index"] == args.neuron]
        print(json.dumps(matches, indent=2))

    if args.feature is not None:
        dossiers = _load_optional(run_dir, "feature_dossiers.json") or []
        matches = [d for d in dossiers if d["feature_index"] == args.feature]
        print(json.dumps(matches, indent=2))

    if args.generator:
        dossiers = _load_optional(run_dir, "feature_dossiers.json") or []
        matches = [d for d in dossiers if d.get("dominant_generator") == args.generator]
        print(json.dumps(matches[:10], indent=2))

    if args.circuits:
        circuits = _load_optional(run_dir, "circuits.json") or {}
        print("\n=== Co-Activation Circuits ===")
        print(json.dumps(circuits, indent=2))


if __name__ == "__main__":
    main()
