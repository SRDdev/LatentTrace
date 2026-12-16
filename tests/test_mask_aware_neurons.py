from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from latenttrace.triplets.mask_stats import compute_mask_aware_neuron_stats
from latenttrace.triplets.schema import TripletRecord
from latenttrace.triplets.spatial import resolve_patch_mask


def _make_mask_image(path: Path, arr_u8: np.ndarray) -> Path:
    Image.fromarray(arr_u8, mode="L").save(path)
    return path


def _make_synthetic_dataset(
    tmp_path: Path,
    n_triplets: int = 8,
    num_layers: int = 3,
    grid_hw: tuple[int, int] = (4, 4),
    dim: int = 6,
) -> tuple[list[TripletRecord], Path]:
    act_dir = tmp_path / "activations"
    act_dir.mkdir(parents=True, exist_ok=True)
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    gh, gw = grid_hw
    num_patches = gh * gw

    # Top-left 2x2 quadrant mask in 64x64 image -> maps to top-left 2x2 patches in 4x4 grid
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[:32, :32] = 255
    mask_path = _make_mask_image(img_dir / "mask_tl.png", mask_arr)

    rng = np.random.default_rng(123)
    records: list[TripletRecord] = []
    for i in range(n_triplets):
        tid = f"t_{i:03d}"
        orig_p = img_dir / f"{tid}_orig.png"
        Image.new("RGB", (64, 64), color=(100, 100, 100)).save(orig_p)
        rec = TripletRecord(
            triplet_id=tid,
            original_path=orig_p,
            local_edit_path=orig_p,
            full_generation_path=orig_p,
            mask_path=mask_path,
        )
        records.append(rec)

        orig = rng.normal(0.0, 0.05, size=(num_layers, num_patches, dim)).astype(np.float32)
        loc = orig.copy()

        # Patch mask for 4x4 grid: top-left 2x2 (indices 0,1,4,5)
        pmask = np.zeros((gh, gw), dtype=bool)
        pmask[:2, :2] = True
        pmask_flat = pmask.ravel()

        # Neuron 0: positive change ONLY inside mask
        loc[:, pmask_flat, 0] += 2.0
        # Neuron 1: negative change ONLY inside mask
        loc[:, pmask_flat, 1] -= 2.0
        # Neuron 2: positive change ONLY outside mask
        loc[:, ~pmask_flat, 2] += 1.5
        # Neuron 3: uniform positive change BOTH inside and outside mask
        loc[:, :, 3] += 1.2
        # Neuron 4 & 5: noise only

        full = orig + rng.normal(0.5, 0.1, size=orig.shape).astype(np.float32)
        np.savez(
            act_dir / f"{tid}.npz",
            original__mlp_act=orig,
            local_edit__mlp_act=loc,
            full_generation__mlp_act=full,
        )

    return records, act_dir


def test_mask_resolution_edge_cases(tmp_path: Path) -> None:
    orig_p = tmp_path / "orig.png"
    Image.new("RGB", (64, 64)).save(orig_p)

    # Empty mask
    empty_p = _make_mask_image(tmp_path / "empty.png", np.zeros((64, 64), dtype=np.uint8))
    res_empty = resolve_patch_mask(
        TripletRecord("e", orig_p, orig_p, orig_p, mask_path=empty_p),
        grid_hw=(4, 4),
        image_size=64,
    )
    assert res_empty.status == "empty"
    assert res_empty.n_inside == 0
    assert res_empty.n_outside == 16

    # Full-image mask
    full_p = _make_mask_image(tmp_path / "full.png", np.full((64, 64), 255, dtype=np.uint8))
    res_full = resolve_patch_mask(
        TripletRecord("f", orig_p, orig_p, orig_p, mask_path=full_p),
        grid_hw=(4, 4),
        image_size=64,
    )
    assert res_full.status == "full_image"
    assert res_full.n_inside == 16
    assert res_full.n_outside == 0

    # Missing mask (no path)
    res_missing = resolve_patch_mask(
        TripletRecord("m", orig_p, orig_p, orig_p, mask_path=None),
        grid_hw=(4, 4),
        image_size=64,
    )
    assert res_missing.status == "missing"

    # Invalid mask (corrupt file)
    bad_p = tmp_path / "bad.png"
    bad_p.write_text("not an image", encoding="utf-8")
    res_bad = resolve_patch_mask(
        TripletRecord("b", orig_p, orig_p, orig_p, mask_path=bad_p),
        grid_hw=(4, 4),
        image_size=64,
    )
    assert res_bad.status == "invalid"

    # Grayscale mask alignment: right half = 128 (~0.5 > 0.25), left half = 0
    gray_arr = np.zeros((64, 64), dtype=np.uint8)
    gray_arr[:, 32:] = 128
    gray_p = _make_mask_image(tmp_path / "gray.png", gray_arr)
    res_gray = resolve_patch_mask(
        TripletRecord("g", orig_p, orig_p, orig_p, mask_path=gray_p),
        grid_hw=(4, 4),
        image_size=64,
    )
    assert res_gray.status == "valid"
    assert res_gray.n_inside == 8
    assert res_gray.n_outside == 8
    assert res_gray.mask is not None
    expected = np.zeros((4, 4), dtype=bool)
    expected[:, 2:] = True
    assert np.array_equal(res_gray.mask.reshape(4, 4), expected)


def test_mask_aware_neuron_stats_and_outputs(tmp_path: Path) -> None:
    records, act_dir = _make_synthetic_dataset(tmp_path, n_triplets=10)
    out_dir = tmp_path / "analysis"
    fig_dir = tmp_path / "figures"

    summary = compute_mask_aware_neuron_stats(
        records=records,
        activations_dir=act_dir,
        hook_point="mlp_act",
        grid_hw=(4, 4),
        image_size=64,
        out_dir=out_dir,
        figures_dir=fig_dir,
        top_k=10,
        n_boot=100,
        seed=42,
    )

    assert summary["sample_counts"]["valid_masked_triplets"] == 10
    assert summary["sample_counts"]["excluded_triplets"] == 0

    npz_path = Path(summary["outputs"]["npz"])
    assert npz_path.exists()
    with np.load(npz_path) as z:
        in_mean = z["inside_mask__mean_diff"]
        out_mean = z["outside_mask__mean_diff"]
        diff_mean = z["inside_minus_outside__mean_diff"]
        q_in = z["inside_mask__q_values"]
        ci_lo = z["inside_mask__ci95_low"]
        ci_hi = z["inside_mask__ci95_high"]

    assert in_mean.shape == (3, 6)
    assert q_in.shape == (3, 6)
    assert np.all((q_in >= 0.0) & (q_in <= 1.0))
    assert np.all(ci_lo <= ci_hi)

    # Neuron 0: positive inside, ~0 outside
    assert np.allclose(in_mean[:, 0], 2.0, atol=0.1)
    assert np.allclose(out_mean[:, 0], 0.0, atol=0.1)
    assert np.allclose(diff_mean[:, 0], 2.0, atol=0.1)

    # Neuron 1: negative inside (signed preserved!), ~0 outside
    assert np.allclose(in_mean[:, 1], -2.0, atol=0.1)
    assert np.allclose(out_mean[:, 1], 0.0, atol=0.1)
    assert np.allclose(diff_mean[:, 1], -2.0, atol=0.1)

    # Neuron 2: ~0 inside, positive outside
    assert np.allclose(in_mean[:, 2], 0.0, atol=0.1)
    assert np.allclose(out_mean[:, 2], 1.5, atol=0.1)
    assert np.allclose(diff_mean[:, 2], -1.5, atol=0.1)

    # Neuron 3: uniform inside and outside -> ~0 differential
    assert np.allclose(in_mean[:, 3], 1.2, atol=0.1)
    assert np.allclose(out_mean[:, 3], 1.2, atol=0.1)
    assert np.allclose(diff_mean[:, 3], 0.0, atol=0.1)

    # Check CSVs, JSON, and figures exist
    for fam in ("inside_mask", "outside_mask", "inside_minus_outside"):
        assert Path(summary["outputs"]["csv_rankings"][fam]).exists()
    assert Path(summary["outputs"]["json"]).exists()
    assert len(summary["outputs"]["figures"]) == 4
    for fig_p in summary["outputs"]["figures"]:
        assert Path(fig_p).exists()


def test_mask_aware_reproducibility(tmp_path: Path) -> None:
    records, act_dir = _make_synthetic_dataset(tmp_path, n_triplets=6)
    s1 = compute_mask_aware_neuron_stats(
        records=records,
        activations_dir=act_dir,
        hook_point="mlp_act",
        grid_hw=(4, 4),
        image_size=64,
        out_dir=tmp_path / "run1",
        n_boot=50,
        seed=7,
    )
    s2 = compute_mask_aware_neuron_stats(
        records=records,
        activations_dir=act_dir,
        hook_point="mlp_act",
        grid_hw=(4, 4),
        image_size=64,
        out_dir=tmp_path / "run2",
        n_boot=50,
        seed=7,
    )
    with np.load(s1["outputs"]["npz"]) as z1, np.load(s2["outputs"]["npz"]) as z2:
        for k in z1.files:
            assert np.array_equal(z1[k], z2[k])
    assert json.dumps(s1["families"], sort_keys=True) == json.dumps(s2["families"], sort_keys=True)
