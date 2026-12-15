from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..utils import ensure_dir, load_json, save_json, set_seed


def _assert_no_sae_imports() -> None:
    forbidden = [m for m in sys.modules if m.startswith(("latenttrace.sae", "latenttrace.superposition", "latenttrace.bundle"))]
    if forbidden:
        raise RuntimeError(f"SAE modules must not be imported in triplet pipeline: {forbidden}")


def _load_config(config_path: Optional[str]) -> Dict[str, Any]:
    if not config_path:
        return {}
    return load_json(config_path)


def cmd_validate_dataset(args: argparse.Namespace) -> int:
    from .dataset import validate_triplet_dataset

    records, report = validate_triplet_dataset(
        dataset_root=args.dataset_root,
        manifest_path=args.manifest,
        expected_triplets=args.expected_triplets,
    )
    if args.out:
        out_path = Path(args.out)
        ensure_dir(out_path.parent)
        save_json(report.to_dict(), out_path)
    print(json.dumps(report.to_dict(), indent=2))
    if args.verify_no_sae:
        _assert_no_sae_imports()
    return 0 if report.valid else 1


def _run_extraction(args: argparse.Namespace, resume: bool) -> int:
    import torch
    from .dataset import validate_triplet_dataset
    from .extractor import extract_triplet_activations
    from .model import load_and_verify_siglip2

    cfg = _load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    dataset_root = args.dataset_root or cfg.get("dataset", {}).get("root")
    manifest = args.manifest or cfg.get("dataset", {}).get("manifest")
    if not dataset_root:
        raise ValueError("--dataset-root (or config dataset.root) is required")

    records, val_report = validate_triplet_dataset(
        dataset_root=dataset_root,
        manifest_path=manifest,
        expected_triplets=cfg.get("dataset", {}).get("expected_triplets"),
    )
    if not val_report.valid:
        print(json.dumps(val_report.to_dict(), indent=2), file=sys.stderr)
        return 1

    model_cfg = dict(cfg.get("model", {}))
    if args.model_name:
        model_cfg["model_name"] = args.model_name
    if args.local_tiny:
        model_cfg["load_mode"] = "local_tiny"
        model_cfg["model_name"] = "local_tiny_siglip"
        model_cfg["allow_hf_download"] = False

    device_str = args.device or cfg.get("runtime", {}).get("device", "auto")
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))

    hook_points = tuple(args.hooks.split(",")) if args.hooks else tuple(cfg.get("extraction", {}).get("hook_points", ["mlp_act", "residual"]))
    verified = load_and_verify_siglip2(model_cfg=model_cfg, device=device, hook_points=hook_points)

    exp_dir = args.experiment_dir or cfg.get("output", {}).get("experiment_dir")
    if not exp_dir:
        raise ValueError("--experiment-dir (or config output.experiment_dir) is required")

    summary = extract_triplet_activations(
        records=records,
        verified=verified,
        experiment_dir=exp_dir,
        hook_points=hook_points,
        storage_dtype=args.storage_dtype or cfg.get("extraction", {}).get("storage_dtype", "float16"),
        batch_triplets=args.batch_triplets or int(cfg.get("extraction", {}).get("batch_triplets", 4)),
        resume=resume,
        dataset_manifest_sha256=val_report.manifest_sha256,
        config_snapshot=cfg,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(summary, indent=2))
    return 0 if summary["failed_now"] == 0 else 1


def cmd_analyze_triplets(args: argparse.Namespace) -> int:
    from .baselines import run_simple_baselines
    from .dataset import discover_triplets
    from .report import generate_experiment_report
    from .spatial import compute_spatial_localization
    from .stats import compute_paired_statistics
    from .viz import render_triplet_figures

    cfg = _load_config(args.config)
    exp_dir = Path(args.experiment_dir or cfg.get("output", {}).get("experiment_dir", ""))
    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    meta = load_json(exp_dir / "experiment_meta.json")
    manifest = load_json(exp_dir / "extraction_manifest.json")
    completed_ids = sorted(
        tid for tid, info in manifest.get("triplets", {}).items() if info.get("status") == "completed"
    )
    if not completed_ids:
        raise RuntimeError(f"No completed triplets found in {exp_dir}")

    dataset_root = args.dataset_root or cfg.get("dataset", {}).get("root")
    manifest_file = args.manifest or cfg.get("dataset", {}).get("manifest")
    records_by_id = {}
    if dataset_root:
        for r in discover_triplets(dataset_root, manifest_path=manifest_file):
            records_by_id[r.triplet_id] = r
    completed_records = [records_by_id[tid] for tid in completed_ids if tid in records_by_id]

    act_dir = exp_dir / "activations"
    analysis_dir = ensure_dir(exp_dir / "analysis")
    figures_dir = ensure_dir(exp_dir / "figures")
    arch = meta["architecture"]
    grid_hw = (int(arch["grid_hw"][0]), int(arch["grid_hw"][1]))
    image_size = int(arch["image_size"])
    seed = int(cfg.get("seed", 42))
    n_boot = int(args.n_boot or cfg.get("analysis", {}).get("n_boot", 500))

    hook_points = tuple(args.hooks.split(",")) if args.hooks else tuple(meta.get("hook_points", ["mlp_act"]))
    hook_results: Dict[str, Dict[str, Any]] = {}
    all_figures: List[str] = []

    for hp in hook_points:
        paired = compute_paired_statistics(
            triplet_ids=completed_ids,
            activations_dir=act_dir,
            hook_point=hp,
            out_dir=analysis_dir,
            n_boot=n_boot,
            seed=seed,
        )
        if completed_records:
            spatial = compute_spatial_localization(
                records=completed_records,
                activations_dir=act_dir,
                hook_point=hp,
                grid_hw=grid_hw,
                image_size=image_size,
                out_dir=analysis_dir,
                seed=seed,
            )
        else:
            spatial = {
                "hook_point": hp,
                "num_triplets": len(completed_ids),
                "num_triplets_with_spatial_mask": 0,
                "grid_hw": list(grid_hw),
                "entropy_local_edit_mean": [0.0] * int(arch["num_layers"]),
                "entropy_full_gen_mean": [0.0] * int(arch["num_layers"]),
            }
        baselines = run_simple_baselines(
            triplet_ids=completed_ids,
            activations_dir=act_dir,
            hook_point=hp,
            out_dir=analysis_dir,
            seed=seed,
        )
        figs = render_triplet_figures(
            hook_point=hp,
            paired_summary=paired,
            spatial_summary=spatial,
            baselines_summary=baselines,
            spatial_maps_npz=analysis_dir / f"spatial_maps_{hp}.npz",
            figures_dir=figures_dir,
        )
        all_figures.extend(figs)
        hook_results[hp] = {"paired": paired, "spatial": spatial, "baselines": baselines}

    report_paths = generate_experiment_report(
        experiment_meta=meta,
        hook_results=hook_results,
        figures=all_figures,
        out_dir=analysis_dir,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps({"analysis_dir": str(analysis_dir), "report_md": str(report_paths["markdown"]), "figures": len(all_figures)}, indent=2))
    return 0


def cmd_inspect_experiment(args: argparse.Namespace) -> int:
    from .extractor import inspect_experiment_status

    info = inspect_experiment_status(args.experiment_dir)
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LatentTrace SigLIP 2 Triplet Raw-Activation Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-dataset", help="Validate triplet dataset without loading model/GPU")
    p_val.add_argument("--dataset-root", required=True)
    p_val.add_argument("--manifest", default=None)
    p_val.add_argument("--expected-triplets", type=int, default=None)
    p_val.add_argument("--out", default=None)
    p_val.add_argument("--verify-no-sae", action="store_true")

    for name in ("extract-activations", "resume-extraction", "run-all"):
        p = sub.add_parser(name, help=f"Run {name}")
        p.add_argument("--config", default=None)
        p.add_argument("--dataset-root", default=None)
        p.add_argument("--manifest", default=None)
        p.add_argument("--experiment-dir", default=None)
        p.add_argument("--model-name", default=None)
        p.add_argument("--local-tiny", action="store_true")
        p.add_argument("--device", default=None)
        p.add_argument("--hooks", default=None, help="Comma-separated hook points (e.g. mlp_act,residual)")
        p.add_argument("--storage-dtype", choices=["float16", "float32"], default=None)
        p.add_argument("--batch-triplets", type=int, default=None)
        p.add_argument("--n-boot", type=int, default=None)
        p.add_argument("--verify-no-sae", action="store_true")

    p_an = sub.add_parser("analyze-triplets", help="Run paired stats, spatial localization, baselines, and plots")
    p_an.add_argument("--config", default=None)
    p_an.add_argument("--experiment-dir", required=True)
    p_an.add_argument("--dataset-root", default=None)
    p_an.add_argument("--manifest", default=None)
    p_an.add_argument("--hooks", default=None)
    p_an.add_argument("--n-boot", type=int, default=None)
    p_an.add_argument("--verify-no-sae", action="store_true")

    p_ins = sub.add_parser("inspect-experiment", help="Inspect extraction manifest and artifacts")
    p_ins.add_argument("--experiment-dir", required=True)
    p_ins.add_argument("--verify-no-sae", action="store_true")

    p_ctrl = sub.add_parser("prepare-controls", help="Build size_matched, paste_back, or nuisance (jpeg/blur/resize) pairs")
    p_ctrl.add_argument("--pairs-csv", required=True)
    p_ctrl.add_argument("--masks-csv", default=None)
    p_ctrl.add_argument("--out-root", required=True)
    p_ctrl.add_argument(
        "--mode",
        choices=["size_matched", "paste_back", "jpeg_q75", "gaussian_blur", "bicubic_resize"],
        default="size_matched",
    )
    p_ctrl.add_argument("--nuisance-scope", choices=["localized", "full"], default="localized")
    p_ctrl.add_argument("--diff-threshold", type=float, default=20.0)
    p_ctrl.add_argument("--verify-no-sae", action="store_true")

    p_me = sub.add_parser("prepare-multi-editor", help="Build scene-aligned multi-editor pairs from FragFake folders")
    p_me.add_argument("--fragfake-root", required=True)
    p_me.add_argument("--out-root", required=True)
    p_me.add_argument("--editors", default="Gemini-IG,Flux,UltraEdit")
    p_me.add_argument("--difficulty", default="easy")
    p_me.add_argument("--edit-types", default="addition,replacement")
    p_me.add_argument("--control-mode", choices=["paste_back", "size_matched"], default="paste_back")
    p_me.add_argument("--diff-threshold", type=float, default=20.0)
    p_me.add_argument("--max-scenes", type=int, default=150)
    p_me.add_argument("--seed", type=int, default=42)
    p_me.add_argument("--verify-no-sae", action="store_true")

    p_ce = sub.add_parser(
        "cross-editor-eval",
        help="Primary generalization test: split by source scene + hold out test_editor + nuisance & detector baselines",
    )
    p_ce.add_argument("--pairs-csv", required=True)
    p_ce.add_argument("--train-editors", required=True, help="Comma-separated train editors, e.g. 'Gemini-IG'")
    p_ce.add_argument("--test-editor", required=True, help="Held-out test editor, e.g. 'Flux'")
    p_ce.add_argument("--out-dir", required=True)
    p_ce.add_argument("--k-list", default="10,50,150")
    p_ce.add_argument("--diff-threshold", type=float, default=20.0)
    p_ce.add_argument("--n-folds", type=int, default=5)
    p_ce.add_argument("--n-random-trials", type=int, default=2)
    p_ce.add_argument("--n-boot", type=int, default=500)
    p_ce.add_argument("--batch-pairs", type=int, default=4)
    p_ce.add_argument("--skip-nuisance-audit", action="store_true")
    p_ce.add_argument("--nuisance-scope", choices=["localized", "full"], default="localized")
    p_ce.add_argument("--seed", type=int, default=42)
    p_ce.add_argument("--model-name", default="google/siglip2-base-patch16-224")
    p_ce.add_argument("--local-tiny", action="store_true")
    p_ce.add_argument("--device", default="auto")
    p_ce.add_argument("--verify-no-sae", action="store_true")

    p_vlm = sub.add_parser(
        "paligemma-vlm-eval",
        help="Downstream PaliGemma VLM test: fold-isolated vision_tower patching vs norm-matched random & no-intervention",
    )
    p_vlm.add_argument("--pairs-csv", required=True)
    p_vlm.add_argument("--masks-csv", default=None)
    p_vlm.add_argument("--out-dir", required=True)
    p_vlm.add_argument("--model-name", default="google/paligemma2-3b-pt-224")
    p_vlm.add_argument("--k-list", default="50,150")
    p_vlm.add_argument("--n-folds", type=int, default=5)
    p_vlm.add_argument("--n-random-trials", type=int, default=2)
    p_vlm.add_argument("--n-boot", type=int, default=500)
    p_vlm.add_argument("--batch-pairs", type=int, default=2)
    p_vlm.add_argument("--seed", type=int, default=42)
    p_vlm.add_argument("--device", default="auto")
    p_vlm.add_argument("--verify-no-sae", action="store_true")

    p_att = sub.add_parser("attention-diffusion", help="Measure background->edited attention leakage across heads")
    p_att.add_argument("--pairs-csv", required=True)
    p_att.add_argument("--out-dir", required=True)
    p_att.add_argument("--model-name", default="google/siglip2-base-patch16-224")
    p_att.add_argument("--local-tiny", action="store_true")
    p_att.add_argument("--device", default="auto")
    p_att.add_argument("--diff-threshold", type=float, default=20.0)
    p_att.add_argument("--verify-no-sae", action="store_true")

    p_abl = sub.add_parser("causal-ablation", help="Compare target-neuron vs random-neuron ablation on pairs")
    p_abl.add_argument("--pairs-csv", required=True)
    p_abl.add_argument("--out-dir", required=True)
    p_abl.add_argument("--neurons", required=True, help="Comma-separated L:N pairs, e.g. '3:1937,5:2485'")
    p_abl.add_argument("--ablate-mode", choices=["zero", "mean"], default="zero")
    p_abl.add_argument("--model-name", default="google/siglip2-base-patch16-224")
    p_abl.add_argument("--local-tiny", action="store_true")
    p_abl.add_argument("--device", default="auto")
    p_abl.add_argument("--n-random-trials", type=int, default=3)
    p_abl.add_argument("--verify-no-sae", action="store_true")

    p_cp = sub.add_parser("causal-patching", help="Experiment 2: Frozen-probe layer + top-k ReLU neuron patching")
    p_cp.add_argument("--pairs-csv", required=True)
    p_cp.add_argument("--out-dir", required=True)
    p_cp.add_argument("--k-list", default="10,50,150,300")
    p_cp.add_argument("--model-name", default="google/siglip2-base-patch16-224")
    p_cp.add_argument("--local-tiny", action="store_true")
    p_cp.add_argument("--device", default="auto")
    p_cp.add_argument("--n-random-trials", type=int, default=2)
    p_cp.add_argument("--batch-pairs", type=int, default=4)
    p_cp.add_argument("--verify-no-sae", action="store_true")

    p_tp = sub.add_parser(
        "tightened-patching",
        help="Cross-fitted, edited-region-only causal patching with sham-patch & norm-matched controls",
    )
    p_tp.add_argument("--pairs-csv", required=True)
    p_tp.add_argument("--masks-csv", default=None, help="Optional CSV (e.g. paste_back pairs.csv) supplying mask_path by pair_id")
    p_tp.add_argument("--out-dir", required=True)
    p_tp.add_argument("--k-list", default="10,50,150,300")
    p_tp.add_argument("--diff-threshold", type=float, default=20.0)
    p_tp.add_argument("--n-folds", type=int, default=5)
    p_tp.add_argument("--n-random-trials", type=int, default=3)
    p_tp.add_argument("--n-boot", type=int, default=500)
    p_tp.add_argument("--batch-pairs", type=int, default=4)
    p_tp.add_argument("--include-layer-patching", action="store_true", help="Include coarse whole-layer appendix diagnostic")
    p_tp.add_argument("--seed", type=int, default=42)
    p_tp.add_argument("--model-name", default="google/siglip2-base-patch16-224")
    p_tp.add_argument("--local-tiny", action="store_true")
    p_tp.add_argument("--device", default="auto")
    p_tp.add_argument("--verify-no-sae", action="store_true")

    p_hp = sub.add_parser("head-patching", help="Experiment 3: Patch target diffuser attention heads vs random heads")
    p_hp.add_argument("--pairs-csv", required=True)
    p_hp.add_argument("--out-dir", required=True)
    p_hp.add_argument("--heads", required=True, help="Comma-separated L:H pairs, e.g. '11:2,11:0,11:7,2:8'")
    p_hp.add_argument("--model-name", default="google/siglip2-base-patch16-224")
    p_hp.add_argument("--local-tiny", action="store_true")
    p_hp.add_argument("--device", default="auto")
    p_hp.add_argument("--diff-threshold", type=float, default=20.0)
    p_hp.add_argument("--n-random-trials", type=int, default=3)
    p_hp.add_argument("--verify-no-sae", action="store_true")

    return parser


def _load_pairs_tuples(pairs_csv: str | Path) -> List[tuple]:
    import csv

    with Path(pairs_csv).open("r", encoding="utf-8", newline="") as f:
        return [(r["pair_id"], Path(r["original_path"]), Path(r["local_edit_path"])) for r in csv.DictReader(f)]


def _load_pairs_with_masks_and_scenes(pairs_csv: str | Path, masks_csv: Optional[str | Path] = None) -> List[tuple]:
    import csv

    ext_masks: Dict[str, Path] = {}
    if masks_csv:
        with Path(masks_csv).open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                mp = (r.get("mask_path") or "").strip()
                if mp:
                    ext_masks[r["pair_id"]] = Path(mp)

    out: List[tuple] = []
    with Path(pairs_csv).open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            pid = r["pair_id"]
            mp_str = (r.get("mask_path") or "").strip()
            mask_p = Path(mp_str) if mp_str else ext_masks.get(pid)
            scene_id = (r.get("scene_id") or r.get("source_id") or "").strip() or Path(r["original_path"]).stem
            # If original_path stem is generic (e.g. 'original' inside raw/pair_0001/original.png), fall back to pair_id
            if scene_id.lower() in ("original", "orig", "real_image"):
                scene_id = pid
            out.append((pid, Path(r["original_path"]), Path(r["local_edit_path"]), mask_p, scene_id))
    return out


def _load_model_for_cli(args: argparse.Namespace):
    import torch
    from .model import load_and_verify_siglip2

    model_cfg: Dict[str, Any] = {"model_name": args.model_name, "load_mode": "auto", "allow_hf_download": True}
    if args.local_tiny:
        model_cfg = {"model_name": "local_tiny_siglip", "load_mode": "local_tiny", "allow_hf_download": False}
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    return load_and_verify_siglip2(model_cfg=model_cfg, device=device, hook_points=("mlp_act",))


def cmd_attention_diffusion(args: argparse.Namespace) -> int:
    from .attention import analyze_attention_diffusion

    verified = _load_model_for_cli(args)
    res = analyze_attention_diffusion(
        pairs=_load_pairs_tuples(args.pairs_csv),
        verified=verified,
        out_dir=args.out_dir,
        diff_threshold=args.diff_threshold,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_paligemma_vlm_eval(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    from .vlm_eval import run_paligemma_vlm_intervention

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = PaliGemmaForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    res = run_paligemma_vlm_intervention(
        pairs=_load_pairs_with_masks_and_scenes(args.pairs_csv, masks_csv=args.masks_csv),
        vlm_model=model,
        processor=processor,
        out_dir=args.out_dir,
        k_list=k_list,
        n_folds=args.n_folds,
        n_random_trials=args.n_random_trials,
        n_boot=args.n_boot,
        batch_pairs=args.batch_pairs,
        seed=args.seed,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_causal_ablation(args: argparse.Namespace) -> int:
    from .ablation import run_causal_ablation

    targets = []
    for tok in args.neurons.split(","):
        l_s, n_s = tok.strip().split(":")
        targets.append((int(l_s), int(n_s)))
    verified = _load_model_for_cli(args)
    res = run_causal_ablation(
        pairs=_load_pairs_tuples(args.pairs_csv),
        verified=verified,
        target_neurons=targets,
        out_dir=args.out_dir,
        ablate_mode=args.ablate_mode,
        n_random_trials=args.n_random_trials,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_paligemma_vlm_eval(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    from .vlm_eval import run_paligemma_vlm_intervention

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = PaliGemmaForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    res = run_paligemma_vlm_intervention(
        pairs=_load_pairs_with_masks_and_scenes(args.pairs_csv, masks_csv=args.masks_csv),
        vlm_model=model,
        processor=processor,
        out_dir=args.out_dir,
        k_list=k_list,
        n_folds=args.n_folds,
        n_random_trials=args.n_random_trials,
        n_boot=args.n_boot,
        batch_pairs=args.batch_pairs,
        seed=args.seed,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_prepare_controls(args: argparse.Namespace) -> int:
    from .controls import prepare_pair_controls

    res = prepare_pair_controls(
        pairs_csv=args.pairs_csv,
        out_root=args.out_root,
        mode=args.mode,
        diff_threshold=args.diff_threshold,
        nuisance_scope=args.nuisance_scope,
        masks_csv=args.masks_csv,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_paligemma_vlm_eval(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    from .vlm_eval import run_paligemma_vlm_intervention

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = PaliGemmaForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    res = run_paligemma_vlm_intervention(
        pairs=_load_pairs_with_masks_and_scenes(args.pairs_csv, masks_csv=args.masks_csv),
        vlm_model=model,
        processor=processor,
        out_dir=args.out_dir,
        k_list=k_list,
        n_folds=args.n_folds,
        n_random_trials=args.n_random_trials,
        n_boot=args.n_boot,
        batch_pairs=args.batch_pairs,
        seed=args.seed,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_prepare_multi_editor(args: argparse.Namespace) -> int:
    from .generalization import prepare_fragfake_multi_editor_pairs

    editors = [e.strip() for e in args.editors.split(",") if e.strip()]
    edit_types = [e.strip() for e in args.edit_types.split(",") if e.strip()]
    max_scenes = args.max_scenes if (args.max_scenes and args.max_scenes > 0) else None
    res = prepare_fragfake_multi_editor_pairs(
        fragfake_root=args.fragfake_root,
        out_root=args.out_root,
        editors=editors,
        difficulty=args.difficulty,
        edit_types=edit_types,
        control_mode=args.control_mode,
        diff_threshold=args.diff_threshold,
        max_scenes=max_scenes,
        seed=args.seed,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_paligemma_vlm_eval(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    from .vlm_eval import run_paligemma_vlm_intervention

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = PaliGemmaForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    res = run_paligemma_vlm_intervention(
        pairs=_load_pairs_with_masks_and_scenes(args.pairs_csv, masks_csv=args.masks_csv),
        vlm_model=model,
        processor=processor,
        out_dir=args.out_dir,
        k_list=k_list,
        n_folds=args.n_folds,
        n_random_trials=args.n_random_trials,
        n_boot=args.n_boot,
        batch_pairs=args.batch_pairs,
        seed=args.seed,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_cross_editor_eval(args: argparse.Namespace) -> int:
    from .generalization import run_cross_editor_generalization

    train_editors = [e.strip() for e in args.train_editors.split(",") if e.strip()]
    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    verified = _load_model_for_cli(args)
    res = run_cross_editor_generalization(
        pairs_csv=args.pairs_csv,
        train_editors=train_editors,
        test_editor=args.test_editor,
        verified=verified,
        out_dir=args.out_dir,
        k_list=k_list,
        diff_threshold=args.diff_threshold,
        n_folds=args.n_folds,
        n_random_trials=args.n_random_trials,
        n_boot=args.n_boot,
        batch_pairs=args.batch_pairs,
        run_nuisance_audit=not args.skip_nuisance_audit,
        nuisance_scope=args.nuisance_scope,
        seed=args.seed,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_paligemma_vlm_eval(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    from .vlm_eval import run_paligemma_vlm_intervention

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = PaliGemmaForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    res = run_paligemma_vlm_intervention(
        pairs=_load_pairs_with_masks_and_scenes(args.pairs_csv, masks_csv=args.masks_csv),
        vlm_model=model,
        processor=processor,
        out_dir=args.out_dir,
        k_list=k_list,
        n_folds=args.n_folds,
        n_random_trials=args.n_random_trials,
        n_boot=args.n_boot,
        batch_pairs=args.batch_pairs,
        seed=args.seed,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_causal_patching(args: argparse.Namespace) -> int:
    from .ablation import run_layer_and_neuron_patching

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    verified = _load_model_for_cli(args)
    res = run_layer_and_neuron_patching(
        pairs=_load_pairs_tuples(args.pairs_csv),
        verified=verified,
        out_dir=args.out_dir,
        k_list=k_list,
        n_random_trials=args.n_random_trials,
        batch_pairs=args.batch_pairs,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_paligemma_vlm_eval(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    from .vlm_eval import run_paligemma_vlm_intervention

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = PaliGemmaForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    res = run_paligemma_vlm_intervention(
        pairs=_load_pairs_with_masks_and_scenes(args.pairs_csv, masks_csv=args.masks_csv),
        vlm_model=model,
        processor=processor,
        out_dir=args.out_dir,
        k_list=k_list,
        n_folds=args.n_folds,
        n_random_trials=args.n_random_trials,
        n_boot=args.n_boot,
        batch_pairs=args.batch_pairs,
        seed=args.seed,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_tightened_patching(args: argparse.Namespace) -> int:
    from .ablation import run_tightened_causal_patching

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    verified = _load_model_for_cli(args)
    res = run_tightened_causal_patching(
        pairs=_load_pairs_with_masks_and_scenes(args.pairs_csv, masks_csv=args.masks_csv),
        verified=verified,
        out_dir=args.out_dir,
        k_list=k_list,
        diff_threshold=args.diff_threshold,
        n_folds=args.n_folds,
        n_random_trials=args.n_random_trials,
        n_boot=args.n_boot,
        batch_pairs=args.batch_pairs,
        include_layer_patching=args.include_layer_patching,
        seed=args.seed,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_paligemma_vlm_eval(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    from .vlm_eval import run_paligemma_vlm_intervention

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = PaliGemmaForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    res = run_paligemma_vlm_intervention(
        pairs=_load_pairs_with_masks_and_scenes(args.pairs_csv, masks_csv=args.masks_csv),
        vlm_model=model,
        processor=processor,
        out_dir=args.out_dir,
        k_list=k_list,
        n_folds=args.n_folds,
        n_random_trials=args.n_random_trials,
        n_boot=args.n_boot,
        batch_pairs=args.batch_pairs,
        seed=args.seed,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_head_patching(args: argparse.Namespace) -> int:
    from .attention import run_head_patching

    heads = []
    for tok in args.heads.split(","):
        l_s, h_s = tok.strip().split(":")
        heads.append((int(l_s), int(h_s)))
    verified = _load_model_for_cli(args)
    res = run_head_patching(
        pairs=_load_pairs_tuples(args.pairs_csv),
        verified=verified,
        target_heads=heads,
        out_dir=args.out_dir,
        diff_threshold=args.diff_threshold,
        n_random_trials=args.n_random_trials,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def cmd_paligemma_vlm_eval(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
    from .vlm_eval import run_paligemma_vlm_intervention

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = PaliGemmaForConditionalGeneration.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    res = run_paligemma_vlm_intervention(
        pairs=_load_pairs_with_masks_and_scenes(args.pairs_csv, masks_csv=args.masks_csv),
        vlm_model=model,
        processor=processor,
        out_dir=args.out_dir,
        k_list=k_list,
        n_folds=args.n_folds,
        n_random_trials=args.n_random_trials,
        n_boot=args.n_boot,
        batch_pairs=args.batch_pairs,
        seed=args.seed,
    )
    if args.verify_no_sae:
        _assert_no_sae_imports()
    print(json.dumps(res, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "validate-dataset":
        return cmd_validate_dataset(args)
    if args.command == "extract-activations":
        return _run_extraction(args, resume=False)
    if args.command == "resume-extraction":
        return _run_extraction(args, resume=True)
    if args.command == "analyze-triplets":
        return cmd_analyze_triplets(args)
    if args.command == "inspect-experiment":
        return cmd_inspect_experiment(args)
    if args.command == "prepare-controls":
        return cmd_prepare_controls(args)
    if args.command == "prepare-multi-editor":
        return cmd_prepare_multi_editor(args)
    if args.command == "cross-editor-eval":
        return cmd_cross_editor_eval(args)
    if args.command == "paligemma-vlm-eval":
        return cmd_paligemma_vlm_eval(args)
    if args.command == "attention-diffusion":
        return cmd_attention_diffusion(args)
    if args.command == "causal-ablation":
        return cmd_causal_ablation(args)
    if args.command == "causal-patching":
        return cmd_causal_patching(args)
    if args.command == "tightened-patching":
        return cmd_tightened_patching(args)
    if args.command == "head-patching":
        return cmd_head_patching(args)
    if args.command == "run-all":
        rc = _run_extraction(args, resume=False)
        if rc != 0:
            return rc
        return cmd_analyze_triplets(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
