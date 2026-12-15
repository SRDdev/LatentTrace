from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ..utils import ensure_dir, save_json
from .ablation import (
    _compute_heldout_localization_overlap,
    _forward_paired_with_patch,
    _forward_region_neuron_patch,
    _group_kfold_indices,
    _rank_fold_neurons_and_norms,
    _resolve_pair_edit_and_sham_masks,
    _sample_norm_matched_random_neurons,
    _scene_bootstrap_auc_ci,
    _scene_bootstrap_ci,
)
from .controls import NUISANCE_MODES, apply_nuisance_transform
from .model import VerifiedSiglipBackbone


def prepare_fragfake_multi_editor_pairs(
    fragfake_root: str | Path,
    out_root: str | Path,
    editors: Sequence[str] = ("Gemini-IG", "Flux", "UltraEdit"),
    difficulty: str = "easy",
    edit_types: Sequence[str] = ("addition", "replacement"),
    control_mode: str = "paste_back",
    diff_threshold: float = 20.0,
    max_scenes: Optional[int] = 150,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build a scene-aligned multi-editor pairs dataset from local `FragFake` folders.

    Expects `<fragfake_root>/Image/original/<scene_id>.(jpg|png)` and
    `<fragfake_root>/Image/<editor>/<difficulty>/<edit_type>/<scene_id>_<edit_type>.(png|jpg)`.
    Saves normalized `original.png`, `local_edit.png`, and `mask.png` per `(editor, scene_id, edit_type)`
    so zero resolution or background-resynthesis shortcuts confound cross-editor testing.
    """
    if control_mode not in ("size_matched", "paste_back"):
        raise ValueError(f"control_mode must be 'size_matched' or 'paste_back'; got {control_mode!r}")

    ff_root = Path(fragfake_root)
    img_root = ff_root / "Image" if (ff_root / "Image").exists() else ff_root
    orig_dir = img_root / "original"
    if not orig_dir.exists():
        raise FileNotFoundError(f"FragFake original directory not found: {orig_dir}")

    orig_by_scene: Dict[str, Path] = {}
    for p in sorted(orig_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            orig_by_scene[p.stem] = p

    # Index available (scene_id, edit_type) files per editor
    editor_files: Dict[str, Dict[Tuple[str, str], Path]] = {ed: {} for ed in editors}
    for ed in editors:
        for et in edit_types:
            et_dir = img_root / ed / difficulty / et
            if not et_dir.exists():
                continue
            suffix_tag = f"_{et}"
            for p in sorted(et_dir.iterdir()):
                if not p.is_file() or p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                    continue
                stem = p.stem
                scene_id = stem[: -len(suffix_tag)] if stem.endswith(suffix_tag) else stem
                if scene_id in orig_by_scene:
                    editor_files[ed][(scene_id, et)] = p

    # Keep (scene_id, edit_type) tuples available across ALL requested editors for clean matched evaluation
    common_keys = sorted(
        set.intersection(*(set(editor_files[ed].keys()) for ed in editors))
    ) if editors else []
    if not common_keys:
        raise RuntimeError(
            f"No matched (scene_id, edit_type) pairs found across editors {list(editors)} under {img_root}"
        )

    # Subsample at the SCENE level so matched edits stay grouped together
    unique_scenes = sorted(set(sid for sid, _et in common_keys))
    if max_scenes is not None and len(unique_scenes) > int(max_scenes):
        rng = np.random.default_rng(seed)
        chosen_idx = np.sort(rng.choice(len(unique_scenes), size=int(max_scenes), replace=False))
        keep_scenes = set(unique_scenes[int(i)] for i in chosen_idx)
        common_keys = [(sid, et) for sid, et in common_keys if sid in keep_scenes]
        unique_scenes = sorted(keep_scenes)

    out_dir = ensure_dir(out_root)
    raw_dir = ensure_dir(out_dir / "raw")
    meta_dir = ensure_dir(out_dir / "metadata")

    rows: List[Dict[str, Any]] = []
    pair_counter = 0
    for sid, et in common_keys:
        orig_src = orig_by_scene[sid]
        with Image.open(orig_src) as im_o_raw:
            orig_rgb = im_o_raw.convert("RGB")
            w, h = orig_rgb.size
            orig_arr = np.asarray(orig_rgb, dtype=np.float32)

        for ed in editors:
            edit_src = editor_files[ed][(sid, et)]
            ed_slug = ed.lower().replace("-", "_").replace(" ", "_")
            pid = f"{ed_slug}_{pair_counter:04d}"
            pdir = ensure_dir(raw_dir / pid)
            out_o = pdir / "original.png"
            out_e = pdir / "local_edit.png"
            out_m = pdir / "mask.png"

            orig_rgb.save(out_o)
            with Image.open(edit_src) as im_e_raw:
                edit_resized = im_e_raw.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
            edit_arr = np.asarray(edit_resized, dtype=np.float32)
            mask_bool = np.abs(edit_arr - orig_arr).mean(axis=-1) > float(diff_threshold)
            Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L").save(out_m)

            if control_mode == "paste_back":
                pasted = np.where(mask_bool[..., None], edit_arr, orig_arr).astype(np.uint8)
                Image.fromarray(pasted, mode="RGB").save(out_e)
            else:
                edit_resized.save(out_e)

            rows.append(
                {
                    "pair_id": pid,
                    "scene_id": sid,
                    "editor": ed,
                    "difficulty": difficulty,
                    "edit_type": et,
                    "control_mode": control_mode,
                    "original_path": str(out_o),
                    "local_edit_path": str(out_e),
                    "mask_path": str(out_m),
                    "original_dimensions": f"{w}x{h}",
                    "local_edit_dimensions": f"{w}x{h}",
                }
            )
            pair_counter += 1

    out_csv = meta_dir / "multi_editor_pairs.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return {
        "editors": list(editors),
        "control_mode": control_mode,
        "num_unique_scenes": len(unique_scenes),
        "num_matched_scene_edit_keys": len(common_keys),
        "num_total_pairs": len(rows),
        "pairs_csv": str(out_csv),
    }


def extract_forensics_residual_features(img: Image.Image, image_size: int = 224) -> np.ndarray:
    """Extract a 24-D spatial-residual + 2D-FFT spectral forensics feature vector (detector baseline).

    Captures multi-scale high-pass reconstruction residuals (analogous to local noise/reconstruction
    error forensics) and radial frequency band log-energies without requiring external diffusion weights.
    """
    rgb = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0

    # Multi-scale high-pass spatial residuals: img - GaussianBlur(img, r)
    feats: List[float] = []
    for rad in (0.8, 2.0):
        blur = np.asarray(rgb.filter(ImageFilter.GaussianBlur(radius=rad)), dtype=np.float32) / 255.0
        res = np.abs(arr - blur)  # (H, W, 3)
        for c in range(3):
            rc = res[:, :, c]
            feats.extend([
                float(rc.mean()),
                float(rc.std()),
                float(np.percentile(rc, 90)),
            ])

    # Radial 2D-FFT log power spectrum in 6 annular frequency bands on luminance
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    fft2 = np.fft.fftshift(np.fft.fft2(gray - gray.mean()))
    log_psd = np.log1p(np.abs(fft2) ** 2)
    cy, cx = image_size / 2.0, image_size / 2.0
    yy, xx = np.ogrid[:image_size, :image_size]
    rad_norm = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / max(1.0, np.sqrt(cy ** 2 + cx ** 2))
    edges = np.linspace(0.0, 1.0, 7)
    for b_i in range(6):
        band = (rad_norm >= edges[b_i]) & (rad_norm < edges[b_i + 1] + (1e-6 if b_i == 5 else 0.0))
        feats.append(float(log_psd[band].mean()) if band.any() else 0.0)

    return np.asarray(feats, dtype=np.float32)


def _load_multi_editor_rows(pairs_csv: str | Path) -> List[Dict[str, Any]]:
    with Path(pairs_csv).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        sid = (r.get("scene_id") or r.get("source_id") or "").strip()
        if not sid:
            stem = Path(r["original_path"]).stem
            sid = r["pair_id"] if stem.lower() in ("original", "orig", "real_image") else stem
        r["scene_id"] = sid
        r["editor"] = (r.get("editor") or "unknown").strip()
    return rows


@torch.no_grad()
def run_cross_editor_generalization(
    pairs_csv: str | Path,
    train_editors: Sequence[str],
    test_editor: str,
    verified: VerifiedSiglipBackbone,
    out_dir: str | Path,
    k_list: Sequence[int] = (10, 50, 150),
    diff_threshold: float = 20.0,
    n_folds: int = 5,
    n_random_trials: int = 2,
    n_boot: int = 500,
    batch_pairs: int = 4,
    run_nuisance_audit: bool = True,
    nuisance_scope: str = "localized",
    seed: int = 42,
) -> Dict[str, Any]:
    """Primary generalization benchmark: split by source scene AND hold out `test_editor` at test time.

    In each scene-grouped K-fold split:
      - Training fold uses ONLY `train_scenes` from `train_editors`.
      - Test fold evaluates ONLY `test_scenes` from `test_editor` (disjoint scenes AND unseen editor!).
      - Fits frozen SigLIP 2 linear probe, selects top-k positive-firing ReLU cells, and trains the
        24-D spatial/spectral forensics detector baseline strictly on the training fold.
      - Evaluates zero-shot cross-editor probe AUC, top-k cell probe AUC, held-out localization overlap,
        edited-region causal patching vs sham-region & norm-matched random controls, forensics detector
        baseline AUC, and false-positive specificity on `jpeg_q75`, `gaussian_blur`, and `bicubic_resize`
        nuisance controls — all with scene-bootstrapped 95% CIs.
    """
    from .extractor import extract_batch_hooks

    out_path = ensure_dir(out_dir)
    all_rows = _load_multi_editor_rows(pairs_csv)
    tr_ed_set = set(e.strip() for e in train_editors if e.strip())
    te_ed = test_editor.strip()
    if te_ed in tr_ed_set:
        raise ValueError(
            f"Held-out test_editor {te_ed!r} must NOT appear in train_editors {sorted(tr_ed_set)}"
        )

    train_pool = [r for r in all_rows if r["editor"] in tr_ed_set]
    test_pool = [r for r in all_rows if r["editor"] == te_ed]
    if len(train_pool) < 2 or len(test_pool) < 2:
        raise ValueError(
            f"Need >=2 rows in train_editors ({len(train_pool)}) and test_editor {te_ed!r} ({len(test_pool)})"
        )

    # Build scene-grouped splits across the union of scenes so train_scenes and test_scenes are 100% disjoint
    all_scenes = sorted(set(r["scene_id"] for r in train_pool) | set(r["scene_id"] for r in test_pool))
    if len(all_scenes) < 2:
        raise ValueError("Need at least 2 unique source scenes for scene-split cross-editor evaluation")

    scene_splits = _group_kfold_indices(all_scenes, n_folds=n_folds, seed=seed)
    rng = np.random.default_rng(seed)

    # Pre-extract features for train_pool and test_pool once
    def _extract_pool_tensors(pool_rows: List[Dict[str, Any]], compute_masks_and_patches: bool):
        m = len(pool_rows)
        simple = [(r["pair_id"], Path(r["original_path"]), Path(r["local_edit_path"])) for r in pool_rows]
        orig_emb, edit_emb, clean_l2 = _forward_paired_with_patch(simple, verified, batch_pairs=batch_pairs)

        num_l = verified.spec.num_layers
        num_p = verified.spec.num_patches
        dim = verified.spec.intermediate_size
        p_orig_m = np.zeros((m, num_l, dim), dtype=np.float32)
        p_edit_m = np.zeros((m, num_l, dim), dtype=np.float32)
        p_norm = np.zeros((m, num_l, dim), dtype=np.float32)
        o_patches = np.zeros((m, num_l, num_p, dim), dtype=np.float16) if compute_masks_and_patches else None
        e_patches = np.zeros((m, num_l, num_p, dim), dtype=np.float16) if compute_masks_and_patches else None

        det_orig = np.zeros((m, 24), dtype=np.float32)
        det_edit = np.zeros((m, 24), dtype=np.float32)
        ed_masks: List[np.ndarray] = []
        sh_masks: List[np.ndarray] = []

        for s in range(0, m, max(1, batch_pairs)):
            chunk = pool_rows[s : s + max(1, batch_pairs)]
            imgs: List[Image.Image] = []
            for local_i, r in enumerate(chunk):
                im_o = Image.open(r["original_path"]).convert("RGB")
                im_e = Image.open(r["local_edit_path"]).convert("RGB")
                det_orig[s + local_i] = extract_forensics_residual_features(im_o, image_size=verified.spec.image_size)
                det_edit[s + local_i] = extract_forensics_residual_features(im_e, image_size=verified.spec.image_size)
                imgs.extend([im_o, im_e])
                if compute_masks_and_patches:
                    mp_str = (r.get("mask_path") or "").strip()
                    mp = Path(mp_str) if mp_str else None
                    em, sm, _ = _resolve_pair_edit_and_sham_masks(
                        orig_path=Path(r["original_path"]),
                        edit_path=Path(r["local_edit_path"]),
                        mask_path=mp,
                        image_size=verified.spec.image_size,
                        grid_hw=verified.spec.grid_hw,
                        diff_threshold=diff_threshold,
                        rng=rng,
                    )
                    ed_masks.append(em)
                    sh_masks.append(sm)

            acts = extract_batch_hooks(verified, imgs, hook_points=("mlp_act",), storage_dtype=np.float32)["mlp_act"]
            for im in imgs:
                im.close()
            for local_i in range(len(chunk)):
                a_pos = np.maximum(acts[2 * local_i], 0.0)
                b_pos = np.maximum(acts[2 * local_i + 1], 0.0)
                idx = s + local_i
                p_orig_m[idx] = a_pos.mean(axis=1)
                p_edit_m[idx] = b_pos.mean(axis=1)
                p_norm[idx] = np.sqrt(0.5 * ((a_pos ** 2).mean(axis=1) + (b_pos ** 2).mean(axis=1)))
                if o_patches is not None and e_patches is not None:
                    o_patches[idx] = a_pos.astype(np.float16)
                    e_patches[idx] = b_pos.astype(np.float16)

        return {
            "simple": simple,
            "orig_emb": orig_emb,
            "edit_emb": edit_emb,
            "clean_l2": clean_l2,
            "pos_orig_mean": p_orig_m,
            "pos_edit_mean": p_edit_m,
            "pos_l2_norm": p_norm,
            "orig_patches": o_patches,
            "edit_patches": e_patches,
            "det_orig": det_orig,
            "det_edit": det_edit,
            "edit_masks": ed_masks,
            "sham_masks": sh_masks,
        }

    tr_data = _extract_pool_tensors(train_pool, compute_masks_and_patches=False)
    te_data = _extract_pool_tensors(test_pool, compute_masks_and_patches=True)

    n_te = len(test_pool)
    te_scenes = [r["scene_id"] for r in test_pool]
    tr_scenes = [r["scene_id"] for r in train_pool]

    # Check whether train_pool and test_pool ALREADY live on completely disjoint scenes
    disjoint_already = len(set(tr_scenes) & set(te_scenes)) == 0
    active_folds: List[Tuple[np.ndarray, np.ndarray]] = []
    if disjoint_already:
        active_folds.append((np.arange(len(train_pool), dtype=np.int64), np.arange(n_te, dtype=np.int64)))
    else:
        for tr_s_idx, te_s_idx in scene_splits:
            tr_scene_set = set(all_scenes[int(i)] for i in tr_s_idx)
            te_scene_set = set(all_scenes[int(i)] for i in te_s_idx)
            assert not (tr_scene_set & te_scene_set), "BUG: scene leakage between train and test folds"
            tr_row_idx = np.asarray([i for i, s in enumerate(tr_scenes) if s in tr_scene_set], dtype=np.int64)
            te_row_idx = np.asarray([i for i, s in enumerate(te_scenes) if s in te_scene_set], dtype=np.int64)
            if tr_row_idx.size > 0 and te_row_idx.size > 0:
                active_folds.append((tr_row_idx, te_row_idx))

    if not active_folds:
        raise RuntimeError("Could not construct non-empty scene-disjoint train/test editor splits")

    oof_orig_probs = np.zeros(n_te, dtype=np.float64)
    oof_edit_probs = np.zeros(n_te, dtype=np.float64)
    oof_edit_logits = np.zeros(n_te, dtype=np.float64)
    oof_orig_logits = np.zeros(n_te, dtype=np.float64)

    det_orig_probs = np.zeros(n_te, dtype=np.float64)
    det_edit_probs = np.zeros(n_te, dtype=np.float64)
    covered_te = np.zeros(n_te, dtype=bool)

    fold_clfs: List[LogisticRegression] = []
    fold_rankings: List[List[Tuple[int, int, float]]] = []
    fold_norms: List[np.ndarray] = []

    for tr_idx, te_idx in active_folds:
        covered_te[te_idx] = True
        # 1. SigLIP 2 frozen linear probe trained ONLY on Editor A (train_scenes)
        x_tr = np.vstack([tr_data["orig_emb"][tr_idx], tr_data["edit_emb"][tr_idx]])
        y_tr = np.concatenate([np.zeros(tr_idx.size, dtype=np.int64), np.ones(tr_idx.size, dtype=np.int64)])
        clf = LogisticRegression(max_iter=500, random_state=seed)
        clf.fit(x_tr, y_tr)
        fold_clfs.append(clf)

        oof_orig_probs[te_idx] = clf.predict_proba(te_data["orig_emb"][te_idx])[:, 1]
        oof_edit_probs[te_idx] = clf.predict_proba(te_data["edit_emb"][te_idx])[:, 1]
        oof_orig_logits[te_idx] = clf.decision_function(te_data["orig_emb"][te_idx])
        oof_edit_logits[te_idx] = clf.decision_function(te_data["edit_emb"][te_idx])

        # 2. Forensics residual detector baseline trained ONLY on Editor A (train_scenes)
        scaler = StandardScaler()
        dx_tr = scaler.fit_transform(np.vstack([tr_data["det_orig"][tr_idx], tr_data["det_edit"][tr_idx]]))
        det_clf = LogisticRegression(max_iter=500, random_state=seed)
        det_clf.fit(dx_tr, y_tr)
        det_orig_probs[te_idx] = det_clf.predict_proba(scaler.transform(te_data["det_orig"][te_idx]))[:, 1]
        det_edit_probs[te_idx] = det_clf.predict_proba(scaler.transform(te_data["det_edit"][te_idx]))[:, 1]

        # 3. Rank positive-firing ReLU cells ONLY on Editor A (train_scenes)
        ranked_tr, _d_tr, norm_tr = _rank_fold_neurons_and_norms(
            pos_orig_mean=tr_data["pos_orig_mean"],
            pos_edit_mean=tr_data["pos_edit_mean"],
            pos_l2_norm=tr_data["pos_l2_norm"],
            tr_idx=tr_idx,
        )
        fold_rankings.append(ranked_tr)
        fold_norms.append(norm_tr)

    eval_idx = np.where(covered_te)[0]
    eval_scenes = [te_scenes[int(i)] for i in eval_idx]
    n_eval = int(eval_idx.size)
    y_eval = np.concatenate([np.zeros(n_eval, dtype=np.int64), np.ones(n_eval, dtype=np.int64)])

    siglip_auc = float(roc_auc_score(y_eval, np.concatenate([oof_orig_probs[eval_idx], oof_edit_probs[eval_idx]])))
    siglip_auc_ci = _scene_bootstrap_auc_ci(
        oof_orig_probs[eval_idx], oof_edit_probs[eval_idx], eval_scenes, n_boot=n_boot, seed=seed
    )
    det_auc = float(roc_auc_score(y_eval, np.concatenate([det_orig_probs[eval_idx], det_edit_probs[eval_idx]])))
    det_auc_ci = _scene_bootstrap_auc_ci(
        det_orig_probs[eval_idx], det_edit_probs[eval_idx], eval_scenes, n_boot=n_boot, seed=seed
    )

    # 4. Cross-editor top-k cell probe generalization + edited-region causal patching on Held-Out Editor B
    num_l = verified.spec.num_layers
    dim = verified.spec.intermediate_size
    cross_sweep: List[Dict[str, Any]] = []
    n_trials = max(1, int(n_random_trials))

    for k in k_list:
        k_eff = min(int(k), num_l * dim)
        cell_orig_probs = np.zeros(n_te, dtype=np.float64)
        cell_edit_probs = np.zeros(n_te, dtype=np.float64)

        tgt_edit_probs = np.zeros(n_te, dtype=np.float64)
        tgt_edit_logits = np.zeros(n_te, dtype=np.float64)
        sham_edit_logits = np.zeros(n_te, dtype=np.float64)
        rand_trial_logits = np.zeros((n_trials, n_te), dtype=np.float64)

        loc_aurocs = np.zeros(n_te, dtype=np.float64)
        loc_ious = np.zeros(n_te, dtype=np.float64)

        for fold_i, (tr_idx, te_idx) in enumerate(active_folds):
            clf = fold_clfs[fold_i]
            ranked_tr = fold_rankings[fold_i]
            tr_norm = fold_norms[fold_i]
            targets = [(l, u) for l, u, _ in ranked_tr[:k_eff]]
            target_set = set(targets)
            tl = [l for l, _ in targets]
            tu = [u for _, u in targets]

            # Sparse k-cell linear probe trained strictly on Editor A, tested zero-shot on Editor B
            cx_tr = np.vstack([
                tr_data["pos_orig_mean"][tr_idx][:, tl, tu],
                tr_data["pos_edit_mean"][tr_idx][:, tl, tu],
            ])
            cy_tr = np.concatenate([np.zeros(tr_idx.size, dtype=np.int64), np.ones(tr_idx.size, dtype=np.int64)])
            c_clf = LogisticRegression(max_iter=500, random_state=seed)
            c_clf.fit(cx_tr, cy_tr)
            cell_orig_probs[te_idx] = c_clf.predict_proba(te_data["pos_orig_mean"][te_idx][:, tl, tu])[:, 1]
            cell_edit_probs[te_idx] = c_clf.predict_proba(te_data["pos_edit_mean"][te_idx][:, tl, tu])[:, 1]

            te_pairs = [te_data["simple"][int(i)] for i in te_idx]
            te_em = [te_data["edit_masks"][int(i)] for i in te_idx]
            te_sm = [te_data["sham_masks"][int(i)] for i in te_idx]

            p_tgt, _ = _forward_region_neuron_patch(te_pairs, te_em, verified, patch_neurons=targets, batch_pairs=batch_pairs)
            tgt_edit_probs[te_idx] = clf.predict_proba(p_tgt)[:, 1]
            tgt_edit_logits[te_idx] = clf.decision_function(p_tgt)

            p_sham, _ = _forward_region_neuron_patch(te_pairs, te_sm, verified, patch_neurons=targets, batch_pairs=batch_pairs)
            sham_edit_logits[te_idx] = clf.decision_function(p_sham)

            for t_i in range(n_trials):
                rcells = _sample_norm_matched_random_neurons(targets=targets, tr_norm=tr_norm, excluded=target_set, rng=rng)
                p_rand, _ = _forward_region_neuron_patch(te_pairs, te_em, verified, patch_neurons=rcells, batch_pairs=batch_pairs)
                rand_trial_logits[t_i, te_idx] = clf.decision_function(p_rand)

            assert te_data["orig_patches"] is not None and te_data["edit_patches"] is not None
            for idx in te_idx:
                au, io = _compute_heldout_localization_overlap(
                    te_data["orig_patches"][int(idx)].astype(np.float32),
                    te_data["edit_patches"][int(idx)].astype(np.float32),
                    te_data["edit_masks"][int(idx)],
                    targets,
                )
                loc_aurocs[idx] = au
                loc_ious[idx] = io

        cell_auc = float(roc_auc_score(y_eval, np.concatenate([cell_orig_probs[eval_idx], cell_edit_probs[eval_idx]])))
        tgt_drops = oof_edit_logits[eval_idx] - tgt_edit_logits[eval_idx]
        sham_drops = oof_edit_logits[eval_idx] - sham_edit_logits[eval_idx]
        rand_drops = oof_edit_logits[eval_idx] - rand_trial_logits[:, eval_idx].mean(axis=0)

        cross_sweep.append(
            {
                "k": k_eff,
                "sparse_k_cell_cross_editor_auc": cell_auc,
                "sparse_k_cell_cross_editor_auc_ci95": list(
                    _scene_bootstrap_auc_ci(cell_orig_probs[eval_idx], cell_edit_probs[eval_idx], eval_scenes, n_boot=n_boot, seed=seed)
                ),
                "target_edit_region_logit_drop": float(tgt_drops.mean()),
                "target_edit_region_logit_drop_ci95": list(_scene_bootstrap_ci(tgt_drops, eval_scenes, n_boot=n_boot, seed=seed)),
                "sham_bg_region_logit_drop": float(sham_drops.mean()),
                "norm_matched_random_logit_drop": float(rand_drops.mean()),
                "excess_logit_drop_vs_norm_random": float((tgt_drops - rand_drops).mean()),
                "excess_logit_drop_vs_norm_random_ci95": list(
                    _scene_bootstrap_ci(tgt_drops - rand_drops, eval_scenes, n_boot=n_boot, seed=seed)
                ),
                "excess_logit_drop_vs_sham_region": float((tgt_drops - sham_drops).mean()),
                "excess_logit_drop_vs_sham_region_ci95": list(
                    _scene_bootstrap_ci(tgt_drops - sham_drops, eval_scenes, n_boot=n_boot, seed=seed)
                ),
                "heldout_editor_patch_auroc": float(loc_aurocs[eval_idx].mean()),
                "heldout_editor_top_m_iou": float(loc_ious[eval_idx].mean()),
            }
        )

    # 5. Low-level non-AI nuisance controls audit (`jpeg_q75`, `gaussian_blur`, `bicubic_resize`)
    nuisance_results: Dict[str, Any] = {}
    if run_nuisance_audit:
        vm = verified.backbone.vision_model
        model_dtype = next(vm.parameters()).dtype
        start_tok = 1 if verified.spec.has_cls_token else 0

        for n_mode in NUISANCE_MODES:
            nuis_embs = np.zeros((n_te, verified.spec.hidden_size), dtype=np.float32)
            for s in range(0, n_te, max(1, batch_pairs)):
                chunk = test_pool[s : s + max(1, batch_pairs)]
                pert_imgs: List[Image.Image] = []
                for r in chunk:
                    with Image.open(r["original_path"]) as im_o_raw:
                        orig_rgb = im_o_raw.convert("RGB")
                    pert = apply_nuisance_transform(orig_rgb, mode=n_mode)
                    if nuisance_scope == "localized":
                        mp_str = (r.get("mask_path") or "").strip()
                        if mp_str and Path(mp_str).exists():
                            w, h = orig_rgb.size
                            with Image.open(mp_str) as im_m:
                                m_bool = np.asarray(im_m.convert("L").resize((w, h), Image.Resampling.NEAREST)) > 64
                            o_arr = np.asarray(orig_rgb, dtype=np.uint8)
                            p_arr = np.asarray(pert, dtype=np.uint8)
                            pert = Image.fromarray(np.where(m_bool[..., None], p_arr, o_arr), mode="RGB")
                    pert_imgs.append(pert)

                px = verified.backbone.processor(images=pert_imgs, return_tensors="pt")["pixel_values"].to(
                    device=verified.device, dtype=model_dtype
                )
                for im in pert_imgs:
                    im.close()
                out_h = vm(pixel_values=px).last_hidden_state[:, start_tok:, :].float().cpu().numpy()
                nuis_embs[s : s + len(chunk)] = out_h.mean(axis=1)

            nuis_probs = np.zeros(n_te, dtype=np.float64)
            nuis_logits = np.zeros(n_te, dtype=np.float64)
            for fold_i, (_tr_idx, te_idx) in enumerate(active_folds):
                clf = fold_clfs[fold_i]
                nuis_probs[te_idx] = clf.predict_proba(nuis_embs[te_idx])[:, 1]
                nuis_logits[te_idx] = clf.decision_function(nuis_embs[te_idx])

            logit_shift_vs_orig = nuis_logits[eval_idx] - oof_orig_logits[eval_idx]
            ai_shift_vs_orig = oof_edit_logits[eval_idx] - oof_orig_logits[eval_idx]
            nuisance_results[n_mode] = {
                "scope": nuisance_scope,
                "false_positive_edit_rate": float((nuis_probs[eval_idx] >= 0.5).mean()),
                "mean_logit": float(nuis_logits[eval_idx].mean()),
                "mean_logit_shift_from_original": float(logit_shift_vs_orig.mean()),
                "logit_shift_ci95": list(_scene_bootstrap_ci(logit_shift_vs_orig, eval_scenes, n_boot=n_boot, seed=seed)),
                "ai_edit_logit_shift_from_original": float(ai_shift_vs_orig.mean()),
                "nuisance_to_ai_shift_ratio": float(
                    abs(logit_shift_vs_orig.mean()) / (abs(ai_shift_vs_orig.mean()) + 1e-8)
                ),
            }

    summary: Dict[str, Any] = {
        "protocol": "scene_split_heldout_editor_generalization_v1",
        "scene_leakage_free": True,
        "editor_held_out": True,
        "train_editors": sorted(tr_ed_set),
        "heldout_test_editor": te_ed,
        "num_train_pairs": len(train_pool),
        "num_evaluated_test_pairs": n_eval,
        "num_evaluated_unique_scenes": len(set(eval_scenes)),
        "num_scene_folds": len(active_folds),
        "siglip2_frozen_probe_generalization": {
            "cross_editor_oof_auc": siglip_auc,
            "cross_editor_oof_auc_ci95": list(siglip_auc_ci),
            "mean_original_logit": float(oof_orig_logits[eval_idx].mean()),
            "mean_heldout_editor_logit": float(oof_edit_logits[eval_idx].mean()),
            "heldout_editor_recall_at_0p5": float((oof_edit_probs[eval_idx] >= 0.5).mean()),
            "original_false_positive_rate_at_0p5": float((oof_orig_probs[eval_idx] >= 0.5).mean()),
        },
        "forensics_residual_detector_baseline": {
            "description": "24-D multi-scale high-pass spatial residual + 2D-FFT radial spectral log-energy logistic detector",
            "cross_editor_oof_auc": det_auc,
            "cross_editor_oof_auc_ci95": list(det_auc_ci),
            "siglip2_auc_advantage_over_detector": float(siglip_auc - det_auc),
        },
        "cross_editor_cell_transfer_and_patching": cross_sweep,
        "nuisance_controls_specificity": nuisance_results,
    }
    save_json(summary, out_path / f"cross_editor_{te_ed.lower().replace('-', '_')}.json")
    return summary
