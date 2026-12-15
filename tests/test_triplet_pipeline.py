from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from latenttrace.triplets.cli import main as triplet_cli_main
from latenttrace.triplets.dataset import validate_triplet_dataset
from latenttrace.triplets.extractor import extract_triplet_activations, inspect_experiment_status
from latenttrace.triplets.model import load_and_verify_siglip2
from latenttrace.triplets.spatial import compute_spatial_localization
from latenttrace.triplets.stats import benjamini_hochberg, compute_paired_statistics


def _make_synthetic_triplet_dataset(root: Path, n_triplets: int = 4, size: int = 64) -> Path:
    rng = np.random.default_rng(123)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for i in range(n_triplets):
        tdir = raw / f"triplet_{i:04d}"
        tdir.mkdir(parents=True, exist_ok=True)
        base = rng.integers(30, 180, size=(size, size, 3), dtype=np.uint8)
        orig_img = Image.fromarray(base, mode="RGB")

        # Local edit: strongly perturb top-left quadrant (0:32, 0:32)
        loc_arr = base.copy()
        loc_arr[: size // 2, : size // 2, :] = (255 - loc_arr[: size // 2, : size // 2, :])
        loc_img = Image.fromarray(loc_arr, mode="RGB")

        # Full generation: completely different texture
        full_arr = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
        full_img = Image.fromarray(full_arr, mode="RGB")

        # Mask covering top-left quadrant
        mask_arr = np.zeros((size, size), dtype=np.uint8)
        mask_arr[: size // 2, : size // 2] = 255
        mask_img = Image.fromarray(mask_arr, mode="L")

        orig_img.save(tdir / "original.png")
        loc_img.save(tdir / "local_edit.png")
        full_img.save(tdir / "full_generation.png")
        mask_img.save(tdir / "mask.png")
        (tdir / "meta.json").write_text(
            json.dumps({"edit_type": "replacement", "bbox": [0.0, 0.0, 0.5, 0.5], "bbox_format": "normalized"}),
            encoding="utf-8",
        )
    return root


def test_dataset_validation_and_leakage_checks(tmp_path: Path) -> None:
    ds_root = _make_synthetic_triplet_dataset(tmp_path / "ds_valid", n_triplets=3)
    records, report = validate_triplet_dataset(ds_root, expected_triplets=3)
    assert report.valid is True
    assert report.num_triplets == 3
    assert report.num_images == 9
    assert report.num_with_mask == 3
    assert report.num_with_bbox == 3
    assert len(report.manifest_sha256) == 64

    # Missing condition should fail validation
    (ds_root / "raw" / "triplet_0001" / "full_generation.png").unlink()
    _, bad_report = validate_triplet_dataset(ds_root)
    assert bad_report.valid is False
    assert any("Missing full_generation" in e for e in bad_report.errors)

    # Cross-triplet duplicate leakage via CSV manifest should fail
    csv_root = tmp_path / "ds_leak"
    _make_synthetic_triplet_dataset(csv_root, n_triplets=2)
    csv_path = csv_root / "triplets.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["triplet_id", "original_path", "local_edit_path", "full_generation_path"])
        w.writerow(["t0", "raw/triplet_0000/original.png", "raw/triplet_0000/local_edit.png", "raw/triplet_0000/full_generation.png"])
        w.writerow(["t1", "raw/triplet_0000/original.png", "raw/triplet_0001/local_edit.png", "raw/triplet_0001/full_generation.png"])
    _, leak_report = validate_triplet_dataset(csv_root, manifest_path=csv_path)
    assert leak_report.valid is False
    assert any("Cross-triplet identical image leakage" in e for e in leak_report.errors)


def test_bh_fdr_properties() -> None:
    p = np.array([[0.001, 0.04, 0.5], [0.002, 0.8, 0.01]], dtype=np.float64)
    q = benjamini_hochberg(p)
    assert q.shape == p.shape
    assert np.all((q >= 0.0) & (q <= 1.0))
    assert np.all(q >= p)
    # Smallest p-value should have smallest q-value
    assert q[0, 0] <= q[1, 0] <= q[1, 2] <= q[0, 1] <= q[0, 2] <= q[1, 1]


def test_offline_extraction_resume_and_analysis(tmp_path: Path) -> None:
    import torch

    ds_root = _make_synthetic_triplet_dataset(tmp_path / "ds", n_triplets=4, size=64)
    records, val_report = validate_triplet_dataset(ds_root)
    assert val_report.valid

    model_cfg = {
        "model_name": "local_tiny_siglip",
        "load_mode": "local_tiny",
        "allow_hf_download": False,
        "local_image_size": 64,
        "local_hidden_dim": 128,
        "local_num_layers": 3,
        "patch_size": 16,
        "dtype": "float32",
    }
    verified = load_and_verify_siglip2(model_cfg=model_cfg, device=torch.device("cpu"), hook_points=("mlp_act", "residual"))
    assert verified.spec.trainable_params == 0
    assert verified.spec.num_layers == 3
    assert verified.spec.hidden_size == 128
    assert verified.spec.intermediate_size == 256
    assert verified.spec.num_patches == 16
    assert verified.spec.grid_hw == (4, 4)
    assert verified.spec.has_cls_token is False

    exp_dir = tmp_path / "exp"
    ext_res = extract_triplet_activations(
        records=records,
        verified=verified,
        experiment_dir=exp_dir,
        hook_points=("mlp_act", "residual"),
        storage_dtype="float16",
        batch_triplets=2,
        resume=False,
        dataset_manifest_sha256=val_report.manifest_sha256,
    )
    assert ext_res["processed_now"] == 4
    assert ext_res["failed_now"] == 0

    with np.load(exp_dir / "activations" / "triplet_0000.npz") as z:
        assert z["original__mlp_act"].shape == (3, 16, 256)
        assert z["local_edit__residual"].shape == (3, 16, 128)
        assert z["original__mlp_act"].dtype == np.float16

    # Simulate partial crash & resume
    (exp_dir / "activations" / "triplet_0003.npz").unlink()
    resumed = extract_triplet_activations(
        records=records,
        verified=verified,
        experiment_dir=exp_dir,
        hook_points=("mlp_act", "residual"),
        storage_dtype="float16",
        batch_triplets=2,
        resume=True,
    )
    assert resumed["skipped_completed"] == 3
    assert resumed["processed_now"] == 1

    status = inspect_experiment_status(exp_dir)
    assert status["status_counts"]["completed"] == 4

    # Paired stats + spatial localization
    tids = [r.triplet_id for r in records]
    paired = compute_paired_statistics(
        triplet_ids=tids,
        activations_dir=exp_dir / "activations",
        hook_point="mlp_act",
        out_dir=exp_dir / "analysis",
        top_k=10,
        n_boot=20,
    )
    assert set(paired["comparisons"].keys()) == {
        "local_edit_vs_original",
        "full_generation_vs_original",
        "full_generation_vs_local_edit",
    }

    spatial = compute_spatial_localization(
        records=records,
        activations_dir=exp_dir / "activations",
        hook_point="mlp_act",
        grid_hw=verified.spec.grid_hw,
        image_size=verified.spec.image_size,
        out_dir=exp_dir / "analysis",
    )
    assert spatial["num_triplets_with_spatial_mask"] == 4
    # Layer 0 should localize strongly inside the edited quadrant
    assert spatial["inside_outside_ratio_mean"][0] > 1.5


def test_cli_end_to_end_and_no_sae_imports(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    ds_root = _make_synthetic_triplet_dataset(tmp_path / "ds_cli", n_triplets=3, size=64)
    exp_dir = tmp_path / "exp_cli"
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["USE_TF"] = "0"

    # Run in a fresh subprocess to prove zero SAE module imports
    res_val = subprocess.run(
        [sys.executable, str(repo_root / "run_triplet_pipeline.py"), "validate-dataset", "--dataset-root", str(ds_root), "--verify-no-forbidden"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_val.returncode == 0, res_val.stderr

    res_all = subprocess.run(
        [
            sys.executable,
            str(repo_root / "run_triplet_pipeline.py"),
            "run-all",
            "--dataset-root",
            str(ds_root),
            "--experiment-dir",
            str(exp_dir),
            "--local-tiny",
            "--device",
            "cpu",
            "--hooks",
            "mlp_act,residual",
            "--batch-triplets",
            "2",
            "--n-boot",
            "20",
            "--verify-no-forbidden",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res_all.returncode == 0, res_all.stderr
    assert (exp_dir / "analysis" / "summary_report.md").exists()
    assert (exp_dir / "analysis" / "summary_report.json").exists()
    assert (exp_dir / "figures" / "layer_divergence_mlp_act.png").exists()
    assert (exp_dir / "figures" / "layer_divergence_mlp_act.svg").exists()
    assert (exp_dir / "analysis" / "neuron_rankings_pos_mlp_act_local_edit_vs_original.csv").exists()


def test_prepare_pair_controls(tmp_path: Path) -> None:
    from latenttrace.triplets.controls import prepare_pair_controls

    src_dir = tmp_path / "src_pairs"
    src_dir.mkdir(parents=True, exist_ok=True)
    orig = np.full((64, 64, 3), 100, dtype=np.uint8)
    edit = np.full((128, 128, 3), 100, dtype=np.uint8)
    edit[:64, :64, :] = 220  # top-left quadrant edited
    Image.fromarray(orig).save(src_dir / "orig.png")
    Image.fromarray(edit).save(src_dir / "edit.png")

    csv_path = src_dir / "pairs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "edit_type", "original_path", "local_edit_path"])
        w.writerow(["pair_0000", "replacement", str(src_dir / "orig.png"), str(src_dir / "edit.png")])

    res_sm = prepare_pair_controls(csv_path, tmp_path / "out_sm", mode="size_matched")
    assert res_sm["num_pairs"] == 1
    with Image.open(tmp_path / "out_sm" / "raw" / "pair_0000" / "local_edit.png") as im:
        assert im.size == (64, 64)

    res_pb = prepare_pair_controls(csv_path, tmp_path / "out_pb", mode="paste_back", diff_threshold=20.0)
    assert res_pb["num_pairs"] == 1
    assert (tmp_path / "out_pb" / "raw" / "pair_0000" / "mask.png").exists()
    pasted = np.asarray(Image.open(tmp_path / "out_pb" / "raw" / "pair_0000" / "local_edit.png"))
    # Untouched bottom-right quadrant must match original exactly
    assert np.array_equal(pasted[40:, 40:], orig[40:, 40:])


def test_attention_diffusion_and_causal_ablation(tmp_path: Path) -> None:
    import torch
    from latenttrace.triplets.ablation import run_causal_ablation
    from latenttrace.triplets.attention import analyze_attention_diffusion

    ds_root = _make_synthetic_triplet_dataset(tmp_path / "ds_attn_abl", n_triplets=4, size=64)
    records, _ = validate_triplet_dataset(ds_root)
    pairs = [(r.triplet_id, r.original_path, r.local_edit_path) for r in records]

    verified = load_and_verify_siglip2(
        model_cfg={
            "model_name": "local_tiny_siglip",
            "load_mode": "local_tiny",
            "allow_hf_download": False,
            "local_image_size": 64,
            "local_hidden_dim": 128,
            "local_num_layers": 3,
            "patch_size": 16,
            "dtype": "float32",
        },
        device=torch.device("cpu"),
        hook_points=("mlp_act",),
    )

    attn_res = analyze_attention_diffusion(pairs=pairs, verified=verified, out_dir=tmp_path / "attn_out")
    assert attn_res["num_pairs"] == 4
    assert len(attn_res["layer_mean_bg_to_edit_orig"]) == 3
    assert len(attn_res["top_diffuser_heads"]) > 0
    assert (tmp_path / "attn_out" / "attention_diffusion.json").exists()

    abl_res = run_causal_ablation(
        pairs=pairs,
        verified=verified,
        target_neurons=[(0, 5), (1, 10), (2, 20)],
        out_dir=tmp_path / "abl_out",
        ablate_mode="zero",
        n_random_trials=2,
    )
    assert abl_res["num_pairs"] == 4
    assert abl_res["num_target_neurons"] == 3
    assert abl_res["frozen_probe"] is True
    assert (tmp_path / "abl_out" / "causal_ablation.json").exists()

    from latenttrace.triplets.ablation import run_layer_and_neuron_patching
    from latenttrace.triplets.attention import run_head_patching

    cp_res = run_layer_and_neuron_patching(
        pairs=pairs,
        verified=verified,
        out_dir=tmp_path / "cp_out",
        k_list=(5, 20),
        n_random_trials=1,
    )
    assert len(cp_res["layer_patching"]) == 3
    assert len(cp_res["neuron_patching_sweep"]) == 2
    assert (tmp_path / "cp_out" / "causal_patching.json").exists()

    hp_res = run_head_patching(
        pairs=pairs,
        verified=verified,
        target_heads=[(2, 0), (2, 1)],
        out_dir=tmp_path / "hp_out",
        n_random_trials=1,
    )
    assert hp_res["num_pairs"] == 4
    assert (tmp_path / "hp_out" / "head_patching.json").exists()


def test_tightened_cross_fitted_causal_patching_and_cli(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys
    import torch
    from latenttrace.triplets.ablation import run_tightened_causal_patching

    ds_root = _make_synthetic_triplet_dataset(tmp_path / "ds_tight", n_triplets=6, size=64)
    records, _ = validate_triplet_dataset(ds_root)
    # Group pairs into 3 unique scenes (2 pairs per scene) to verify scene-grouped K-fold & bootstrap
    pairs_with_masks = [
        (r.triplet_id, r.original_path, r.local_edit_path, r.mask_path, f"scene_{idx // 2}")
        for idx, r in enumerate(records)
    ]

    verified = load_and_verify_siglip2(
        model_cfg={
            "model_name": "local_tiny_siglip",
            "load_mode": "local_tiny",
            "allow_hf_download": False,
            "local_image_size": 64,
            "local_hidden_dim": 128,
            "local_num_layers": 3,
            "patch_size": 16,
            "dtype": "float32",
        },
        device=torch.device("cpu"),
        hook_points=("mlp_act",),
    )

    tp_out = tmp_path / "tp_out"
    res = run_tightened_causal_patching(
        pairs=pairs_with_masks,
        verified=verified,
        out_dir=tp_out,
        k_list=(5, 15),
        n_folds=3,
        n_random_trials=2,
        n_boot=30,
        batch_pairs=2,
        include_layer_patching=False,
    )
    assert res["selection_leakage_free"] is True
    assert res["num_pairs"] == 6
    assert res["num_unique_scenes"] == 3
    assert res["num_folds"] == 3
    assert res["mask_sources"] == {"ground_truth_mask": 6}
    assert "appendix_whole_layer_patching" not in res
    assert len(res["tightened_patching_sweep"]) == 2

    row0 = res["tightened_patching_sweep"][0]
    assert set(row0.keys()) >= {
        "k",
        "target_edit_region",
        "sham_bg_region",
        "norm_matched_random_edit_region",
        "specificity_contrasts",
        "heldout_localization",
    }
    loc = row0["heldout_localization"]
    assert 0.0 <= loc["target_patch_auroc_mean"] <= 1.0
    assert 0.0 <= loc["target_top_m_iou_mean"] <= 1.0
    assert len(row0["target_edit_region"]["logit_drop_ci95"]) == 2
    assert (tp_out / "tightened_causal_patching.json").exists()

    # Test CLI subcommand + --masks-csv + --verify-no-forbidden in clean subprocess
    pairs_csv = tmp_path / "pairs.csv"
    masks_csv = tmp_path / "masks.csv"
    with pairs_csv.open("w", encoding="utf-8", newline="") as f_p, masks_csv.open("w", encoding="utf-8", newline="") as f_m:
        wp = csv.writer(f_p)
        wm = csv.writer(f_m)
        wp.writerow(["pair_id", "scene_id", "original_path", "local_edit_path"])
        wm.writerow(["pair_id", "mask_path"])
        for idx, r in enumerate(records):
            wp.writerow([r.triplet_id, f"scene_{idx // 2}", str(r.original_path), str(r.local_edit_path)])
            wm.writerow([r.triplet_id, str(r.mask_path)])

    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["USE_TF"] = "0"
    cli_out = tmp_path / "tp_cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "run_triplet_pipeline.py"),
            "tightened-patching",
            "--pairs-csv",
            str(pairs_csv),
            "--masks-csv",
            str(masks_csv),
            "--out-dir",
            str(cli_out),
            "--k-list",
            "4,12",
            "--n-folds",
            "3",
            "--n-random-trials",
            "1",
            "--n-boot",
            "20",
            "--local-tiny",
            "--device",
            "cpu",
            "--verify-no-forbidden",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert (cli_out / "tightened_causal_patching.json").exists()


def test_nuisance_controls_and_cross_editor_generalization(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys
    import torch
    from latenttrace.triplets.controls import NUISANCE_MODES, prepare_pair_controls
    from latenttrace.triplets.generalization import (
        prepare_fragfake_multi_editor_pairs,
        run_cross_editor_generalization,
    )

    # 1. Build synthetic FragFake folder tree with 2 editors (Gemini-IG as PNG, UltraEdit as JPG) across 4 scenes
    rng = np.random.default_rng(7)
    ff_img = tmp_path / "FragFake_images" / "Image"
    (ff_img / "original").mkdir(parents=True, exist_ok=True)
    for ed in ("Gemini-IG", "UltraEdit"):
        (ff_img / ed / "easy" / "replacement").mkdir(parents=True, exist_ok=True)

    for s_idx in range(4):
        sid = f"airplane_{s_idx:06d}"
        base = rng.integers(30, 190, size=(64, 64, 3), dtype=np.uint8)
        orig_jpg = ff_img / "original" / f"{sid}.jpg"
        Image.fromarray(base, mode="RGB").save(orig_jpg, quality=95)
        saved_base = np.asarray(Image.open(orig_jpg).convert("RGB"), dtype=np.uint8)

        gem = saved_base.copy()
        gem[:32, :32, :] = 255 - gem[:32, :32, :]
        Image.fromarray(gem, mode="RGB").save(
            ff_img / "Gemini-IG" / "easy" / "replacement" / f"{sid}_replacement.png"
        )

        ult = saved_base.copy()
        ult[:32, :32, :] = np.clip(ult[:32, :32, :].astype(np.int32) + 80, 0, 255).astype(np.uint8)
        Image.fromarray(ult, mode="RGB").save(
            ff_img / "UltraEdit" / "easy" / "replacement" / f"{sid}_replacement.jpg",
            quality=98,
        )

    me_res = prepare_fragfake_multi_editor_pairs(
        fragfake_root=tmp_path / "FragFake_images",
        out_root=tmp_path / "multi_ed_pb",
        editors=("Gemini-IG", "UltraEdit"),
        edit_types=("replacement",),
        control_mode="paste_back",
    )
    assert me_res["num_unique_scenes"] == 4
    assert me_res["num_total_pairs"] == 8
    me_csv = Path(me_res["pairs_csv"])
    assert me_csv.exists()

    # 2. Verify all 3 non-AI nuisance control generators (jpeg_q75, gaussian_blur, bicubic_resize)
    for n_mode in NUISANCE_MODES:
        n_out = tmp_path / f"nuis_{n_mode}"
        n_res = prepare_pair_controls(me_csv, n_out, mode=n_mode, nuisance_scope="localized")
        assert n_res["num_pairs"] == 8
        first_row = next(csv.DictReader(Path(n_res["pairs_csv"]).open("r", encoding="utf-8")))
        o_arr = np.asarray(Image.open(first_row["original_path"]))
        e_arr = np.asarray(Image.open(first_row["local_edit_path"]))
        # Bottom-right unedited quadrant must remain pixel-identical in localized nuisance mode
        assert np.array_equal(o_arr[40:, 40:], e_arr[40:, 40:])

    # 3. Verify scene-split held-out editor generalization + detector baseline + nuisance audit
    verified = load_and_verify_siglip2(
        model_cfg={
            "model_name": "local_tiny_siglip",
            "load_mode": "local_tiny",
            "allow_hf_download": False,
            "local_image_size": 64,
            "local_hidden_dim": 128,
            "local_num_layers": 3,
            "patch_size": 16,
            "dtype": "float32",
        },
        device=torch.device("cpu"),
        hook_points=("mlp_act",),
    )

    # Reject accidental inclusion of test_editor inside train_editors
    with pytest.raises(ValueError, match="must NOT appear in train_editors"):
        run_cross_editor_generalization(
            pairs_csv=me_csv,
            train_editors=["Gemini-IG", "UltraEdit"],
            test_editor="UltraEdit",
            verified=verified,
            out_dir=tmp_path / "bad_ce",
        )

    ce_out = tmp_path / "ce_out"
    ce_res = run_cross_editor_generalization(
        pairs_csv=me_csv,
        train_editors=["Gemini-IG"],
        test_editor="UltraEdit",
        verified=verified,
        out_dir=ce_out,
        k_list=(4, 10),
        n_folds=2,
        n_random_trials=1,
        n_boot=20,
        batch_pairs=2,
        run_nuisance_audit=True,
    )
    assert ce_res["scene_leakage_free"] is True
    assert ce_res["editor_held_out"] is True
    assert ce_res["heldout_test_editor"] == "UltraEdit"
    assert ce_res["num_evaluated_test_pairs"] == 4
    assert 0.0 <= ce_res["siglip2_frozen_probe_generalization"]["cross_editor_oof_auc"] <= 1.0
    assert 0.0 <= ce_res["forensics_residual_detector_baseline"]["cross_editor_oof_auc"] <= 1.0
    assert set(ce_res["nuisance_controls_specificity"].keys()) == set(NUISANCE_MODES)
    assert len(ce_res["cross_editor_cell_transfer_and_patching"]) == 2
    assert (ce_out / "cross_editor_ultraedit.json").exists()

    # 4. Verify CLI subprocess with --verify-no-forbidden
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["USE_TF"] = "0"
    cli_ce_out = tmp_path / "ce_cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "run_triplet_pipeline.py"),
            "cross-editor-eval",
            "--pairs-csv",
            str(me_csv),
            "--train-editors",
            "Gemini-IG",
            "--test-editor",
            "UltraEdit",
            "--out-dir",
            str(cli_ce_out),
            "--k-list",
            "4",
            "--n-folds",
            "2",
            "--n-random-trials",
            "1",
            "--n-boot",
            "20",
            "--local-tiny",
            "--device",
            "cpu",
            "--verify-no-forbidden",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert (cli_ce_out / "cross_editor_ultraedit.json").exists()


def test_paligemma_vlm_intervention_offline(tmp_path: Path) -> None:
    import types
    import torch
    import torch.nn as nn
    from latenttrace.triplets.vlm_eval import run_paligemma_vlm_intervention

    ds_root = _make_synthetic_triplet_dataset(tmp_path / "ds_vlm", n_triplets=4, size=64)
    records, _ = validate_triplet_dataset(ds_root)
    pairs = [(r.triplet_id, r.original_path, r.local_edit_path, r.mask_path, f"s_{i}") for i, r in enumerate(records)]

    verified = load_and_verify_siglip2(
        model_cfg={
            "model_name": "local_tiny_siglip",
            "load_mode": "local_tiny",
            "allow_hf_download": False,
            "local_image_size": 64,
            "local_hidden_dim": 128,
            "local_num_layers": 2,
            "patch_size": 16,
            "dtype": "float32",
        },
        device=torch.device("cpu"),
        hook_points=("mlp_act",),
    )

    class _TinyMockVLM(nn.Module):
        def __init__(self, vm):
            super().__init__()
            self.vision_tower = vm
            self.head = nn.Linear(128, 4)

        def forward(self, pixel_values, **_kwargs):
            h = self.vision_tower(pixel_values=pixel_values).last_hidden_state.mean(dim=1)
            logits = self.head(h).unsqueeze(1)  # (B, 1, 4)
            return types.SimpleNamespace(logits=logits)

    class _MockTok:
        def encode(self, s, add_special_tokens=False):
            return [1] if s == "yes" else [2]

    class _MockProc:
        def __init__(self, base_proc):
            self.base_proc = base_proc
            self.tokenizer = _MockTok()

        def __call__(self, text, images, return_tensors="pt", padding=True):
            return self.base_proc(images=images, return_tensors=return_tensors)

    vlm = _TinyMockVLM(verified.backbone.vision_model)
    proc = _MockProc(verified.backbone.processor)
    res = run_paligemma_vlm_intervention(
        pairs=pairs,
        vlm_model=vlm,
        processor=proc,
        out_dir=tmp_path / "vlm_out",
        k_list=(4, 8),
        steering_alphas=(2.0, 5.0),
        n_folds=2,
        n_random_trials=1,
        n_boot=20,
        batch_pairs=2,
    )
    assert res["num_pairs"] == 4
    assert len(res["vlm_intervention_sweep"]) == 2
    assert len(res["vlm_steering_amplification_sweep"]) == 2
    assert res["vlm_steering_amplification_sweep"][0]["k"] == 8
    assert (tmp_path / "vlm_out" / "paligemma_vlm_intervention.json").exists()
