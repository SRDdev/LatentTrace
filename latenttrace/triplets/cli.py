"""Command line workflow for Paper 1 raw SigLIP 2 triplet analysis."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("USE_TF", "0")
from ..utils import ensure_dir, load_json, save_json, set_seed


def _assert_no_forbidden_imports() -> None:
    forbidden = ("sae", "superposition", "paligemma", "vlm", "ablation", "attention", "generalization")
    loaded = [n for n in sys.modules if n.startswith("latenttrace.") and any(x in n for x in forbidden)]
    if loaded:
        raise RuntimeError(f"Out-of-scope modules imported: {loaded}")


def _cfg(path: Optional[str]) -> Dict[str, Any]:
    return load_json(path) if path else {}


def cmd_validate(args: argparse.Namespace) -> int:
    from .dataset import validate_triplet_dataset
    _, report = validate_triplet_dataset(args.dataset_root, args.manifest, args.expected_triplets)
    if args.out:
        out = Path(args.out); ensure_dir(out.parent); save_json(report.to_dict(), out)
    print(json.dumps(report.to_dict(), indent=2))
    if args.verify_no_forbidden: _assert_no_forbidden_imports()
    return 0 if report.valid else 1


def _extract(args: argparse.Namespace, resume: bool) -> int:
    import torch
    from .dataset import validate_triplet_dataset
    from .extractor import extract_triplet_activations
    from .model import load_and_verify_siglip2
    cfg = _cfg(args.config); set_seed(int(cfg.get("seed", 42)))
    root = args.dataset_root or cfg.get("dataset", {}).get("root")
    manifest = args.manifest or cfg.get("dataset", {}).get("manifest")
    if not root: raise ValueError("--dataset-root or config dataset.root is required")
    records, validation = validate_triplet_dataset(root, manifest, cfg.get("dataset", {}).get("expected_triplets"))
    if not validation.valid:
        print(json.dumps(validation.to_dict(), indent=2), file=sys.stderr); return 1
    model_cfg = dict(cfg.get("model", {}))
    if args.model_name: model_cfg["model_name"] = args.model_name
    if args.local_tiny: model_cfg.update(load_mode="local_tiny", model_name="local_tiny_siglip", allow_hf_download=False)
    device_name = args.device or cfg.get("runtime", {}).get("device", "auto")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else ("cpu" if device_name == "auto" else device_name))
    hooks = tuple(args.hooks.split(",")) if args.hooks else tuple(cfg.get("extraction", {}).get("hook_points", ["mlp_act", "residual"]))
    verified = load_and_verify_siglip2(model_cfg, device, hooks)
    exp = args.experiment_dir or cfg.get("output", {}).get("experiment_dir")
    if not exp: raise ValueError("--experiment-dir or config output.experiment_dir is required")
    result = extract_triplet_activations(records, verified, exp, hooks,
        storage_dtype=args.storage_dtype or cfg.get("extraction", {}).get("storage_dtype", "float16"),
        batch_triplets=args.batch_triplets or int(cfg.get("extraction", {}).get("batch_triplets", 4)),
        resume=resume, dataset_manifest_sha256=validation.manifest_sha256, config_snapshot=cfg)
    if args.verify_no_forbidden: _assert_no_forbidden_imports()
    print(json.dumps(result, indent=2)); return 0 if result["failed_now"] == 0 else 1


def cmd_analyze(args: argparse.Namespace) -> int:
    from .dataset import discover_triplets
    from .report import generate_experiment_report
    from .spatial import compute_spatial_localization
    from .stats import compute_paired_statistics
    from .viz import render_triplet_figures
    cfg = _cfg(args.config); exp = Path(args.experiment_dir)
    meta = load_json(exp / "experiment_meta.json"); manifest = load_json(exp / "extraction_manifest.json")
    ids = sorted(t for t, info in manifest.get("triplets", {}).items() if info.get("status") == "completed")
    if not ids: raise RuntimeError(f"No completed triplets found in {exp}")
    root = args.dataset_root or cfg.get("dataset", {}).get("root")
    records = {r.triplet_id: r for r in discover_triplets(root, args.manifest or cfg.get("dataset", {}).get("manifest"))} if root else {}
    completed = [records[t] for t in ids if t in records]
    analysis = ensure_dir(exp / "analysis"); figures = ensure_dir(exp / "figures"); arch = meta["architecture"]
    grid = tuple(arch["grid_hw"]); hooks = tuple(args.hooks.split(",")) if args.hooks else tuple(meta.get("hook_points", ["mlp_act", "residual"]))
    results = {}; made = []
    for hook in hooks:
        paired = compute_paired_statistics(ids, exp / "activations", hook, analysis, n_boot=args.n_boot or cfg.get("analysis", {}).get("n_boot", 500), seed=int(cfg.get("seed", 42)))
        spatial = compute_spatial_localization(completed, exp / "activations", hook, grid, int(arch["image_size"]), analysis) if completed else {"num_triplets": len(ids), "num_triplets_with_spatial_mask": 0, "grid_hw": list(grid), "entropy_local_edit_mean": [], "entropy_full_gen_mean": []}
        made += render_triplet_figures(hook, paired, spatial, analysis / f"spatial_maps_{hook}.npz", figures)
        results[hook] = {"paired": paired, "spatial": spatial}
    paths = generate_experiment_report(meta, results, made, analysis)
    if args.verify_no_forbidden: _assert_no_forbidden_imports()
    print(json.dumps({"analysis_dir": str(analysis), "report_md": str(paths["markdown"]), "figures": len(made)}, indent=2)); return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from .extractor import inspect_experiment_status
    print(json.dumps(inspect_experiment_status(args.experiment_dir), indent=2)); return 0


def cmd_analyze_mask_neurons(args: argparse.Namespace) -> int:
    from .dataset import discover_triplets
    from .mask_stats import compute_mask_aware_neuron_stats
    cfg = _cfg(args.config); exp = Path(args.experiment_dir)
    meta = load_json(exp / "experiment_meta.json"); manifest = load_json(exp / "extraction_manifest.json")
    ids = set(t for t, info in manifest.get("triplets", {}).items() if info.get("status") == "completed")
    if not ids: raise RuntimeError(f"No completed triplets found in {exp}")
    root = args.dataset_root or cfg.get("dataset", {}).get("root")
    if not root: raise ValueError("--dataset-root or config dataset.root is required for mask-aware analysis")
    records = [r for r in discover_triplets(root, args.manifest or cfg.get("dataset", {}).get("manifest")) if r.triplet_id in ids]
    records.sort(key=lambda r: r.triplet_id)
    analysis = ensure_dir(exp / "analysis"); figures = ensure_dir(exp / "figures"); arch = meta["architecture"]
    grid = tuple(arch["grid_hw"])
    hooks_arg = args.hook_point or args.hooks
    hooks = tuple(hooks_arg.split(",")) if hooks_arg else tuple(meta.get("hook_points", ["mlp_act", "residual"]))
    n_boot = args.n_boot or int(cfg.get("analysis", {}).get("n_boot", 500))
    top_k = args.top_k or int(cfg.get("analysis", {}).get("top_k", 300))
    seed = int(cfg.get("seed", 42))
    out_summaries = {}
    for hook in hooks:
        out_summaries[hook] = compute_mask_aware_neuron_stats(
            records=records,
            activations_dir=exp / "activations",
            hook_point=hook,
            grid_hw=grid,
            image_size=int(arch["image_size"]),
            out_dir=analysis,
            figures_dir=figures,
            top_k=top_k,
            n_boot=n_boot,
            seed=seed,
        )["outputs"]
    if args.verify_no_forbidden: _assert_no_forbidden_imports()
    print(json.dumps({"analysis_dir": str(analysis), "hooks": out_summaries}, indent=2)); return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Paper 1: SigLIP 2 localized-edit raw activation analysis")
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate-dataset"); v.add_argument("--dataset-root", required=True); v.add_argument("--manifest"); v.add_argument("--expected-triplets", type=int); v.add_argument("--out"); v.add_argument("--verify-no-forbidden", action="store_true"); v.set_defaults(func=cmd_validate)
    for name, resume in (("extract-activations", False), ("resume-extraction", True), ("run-all", False)):
        x = sub.add_parser(name); x.add_argument("--config"); x.add_argument("--dataset-root"); x.add_argument("--manifest"); x.add_argument("--experiment-dir"); x.add_argument("--model-name"); x.add_argument("--local-tiny", action="store_true"); x.add_argument("--device"); x.add_argument("--hooks"); x.add_argument("--storage-dtype", choices=["float16", "float32"]); x.add_argument("--batch-triplets", type=int); x.add_argument("--n-boot", type=int); x.add_argument("--verify-no-forbidden", action="store_true"); x.set_defaults(resume=resume)
    a = sub.add_parser("analyze-triplets"); a.add_argument("--config"); a.add_argument("--experiment-dir", required=True); a.add_argument("--dataset-root"); a.add_argument("--manifest"); a.add_argument("--hooks"); a.add_argument("--n-boot", type=int); a.add_argument("--verify-no-forbidden", action="store_true"); a.set_defaults(func=cmd_analyze)
    m = sub.add_parser("analyze-mask-neurons"); m.add_argument("--config"); m.add_argument("--experiment-dir", required=True); m.add_argument("--dataset-root"); m.add_argument("--manifest"); m.add_argument("--hooks"); m.add_argument("--hook-point"); m.add_argument("--top-k", type=int); m.add_argument("--n-boot", type=int); m.add_argument("--verify-no-forbidden", action="store_true"); m.set_defaults(func=cmd_analyze_mask_neurons)
    i = sub.add_parser("inspect-experiment"); i.add_argument("--experiment-dir", required=True); i.set_defaults(func=cmd_inspect)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in ("extract-activations", "resume-extraction"): return _extract(args, args.resume)
    if args.command == "run-all":
        rc = _extract(args, False); return rc if rc else cmd_analyze(args)
    return args.func(args)


if __name__ == "__main__": raise SystemExit(main())
