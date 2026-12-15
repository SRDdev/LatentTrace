from __future__ import annotations

import csv
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageFilter

from ..utils import ensure_dir

NUISANCE_MODES = ("jpeg_q75", "gaussian_blur", "bicubic_resize")
ALL_CONTROL_MODES = ("size_matched", "paste_back", *NUISANCE_MODES)


def apply_nuisance_transform(
    img: Image.Image,
    mode: str,
    jpeg_quality: int = 75,
    blur_radius: float = 1.0,
    resize_scale: float = 0.5,
) -> Image.Image:
    """Apply a non-AI low-level nuisance perturbation to an RGB PIL image."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if mode == "jpeg_q75":
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=int(jpeg_quality))
        buf.seek(0)
        with Image.open(buf) as dec:
            return dec.convert("RGB")
    if mode == "gaussian_blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))
    if mode == "bicubic_resize":
        dw = max(8, int(round(w * float(resize_scale))))
        dh = max(8, int(round(h * float(resize_scale))))
        down = rgb.resize((dw, dh), Image.Resampling.BICUBIC)
        return down.resize((w, h), Image.Resampling.BICUBIC)
    raise ValueError(f"Unknown nuisance transform {mode!r}; expected one of {NUISANCE_MODES}")


def _infer_scene_id(row: Dict[str, Any]) -> str:
    sid = (row.get("scene_id") or row.get("source_id") or "").strip()
    if sid:
        return sid
    stem = Path(row["original_path"]).stem
    if stem.lower() in ("original", "orig", "real_image"):
        return str(row["pair_id"])
    return stem


def prepare_pair_controls(
    pairs_csv: str | Path,
    out_root: str | Path,
    mode: str = "size_matched",
    diff_threshold: float = 20.0,
    nuisance_scope: str = "localized",
    masks_csv: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Build resolution-matched, paste-back, or non-AI nuisance control pairs.

    Modes:
      - `size_matched`: resizes `local_edit` to match `original`'s exact (W, H) dimensions.
      - `paste_back`: resizes `local_edit` to `original`'s (W, H), masks pixels where
        mean RGB |edit - orig| > diff_threshold, and pastes only those pixels onto `original`,
        also saving `mask.png`.
      - `jpeg_q75` / `gaussian_blur` / `bicubic_resize`: applies a non-AI low-level perturbation
        to `original` itself (either `localized` inside the edit mask so spatial area matches
        `paste_back`, or `full` across the entire image).
    """
    if mode not in ALL_CONTROL_MODES:
        raise ValueError(f"Unsupported control mode {mode!r}; expected one of {ALL_CONTROL_MODES}")
    if nuisance_scope not in ("localized", "full"):
        raise ValueError(f"Unsupported nuisance_scope {nuisance_scope!r}; expected 'localized' or 'full'")

    src_csv = Path(pairs_csv)
    out_dir = ensure_dir(out_root)
    raw_dir = ensure_dir(out_dir / "raw")
    meta_dir = ensure_dir(out_dir / "metadata")

    ext_masks: Dict[str, Path] = {}
    if masks_csv:
        with Path(masks_csv).open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                mp = (r.get("mask_path") or "").strip()
                if mp:
                    ext_masks[r["pair_id"]] = Path(mp)

    with src_csv.open("r", encoding="utf-8", newline="") as f:
        src_rows = list(csv.DictReader(f))

    out_rows: List[Dict[str, Any]] = []
    for r in src_rows:
        pid = r["pair_id"]
        scene_id = _infer_scene_id(r)
        pdir = ensure_dir(raw_dir / pid)
        with Image.open(r["original_path"]) as im_o, Image.open(r["local_edit_path"]) as im_e:
            orig_rgb = im_o.convert("RGB")
            w, h = orig_rgb.size
            edit_resized = im_e.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)

            out_o = pdir / "original.png"
            out_e = pdir / "local_edit.png"
            orig_rgb.save(out_o)

            row_out: Dict[str, Any] = {
                "pair_id": pid,
                "scene_id": scene_id,
                "editor": r.get("editor", ""),
                "edit_type": r.get("edit_type", ""),
                "original_path": str(out_o),
                "local_edit_path": str(out_e),
                "original_dimensions": f"{w}x{h}",
                "local_edit_dimensions": f"{w}x{h}",
                "control_mode": mode,
            }

            if mode == "size_matched":
                edit_resized.save(out_e)
                mp_existing = (r.get("mask_path") or "").strip()
                if mp_existing and Path(mp_existing).exists():
                    row_out["mask_path"] = mp_existing
                elif pid in ext_masks and ext_masks[pid].exists():
                    row_out["mask_path"] = str(ext_masks[pid])
            elif mode == "paste_back":
                orig_arr = np.asarray(orig_rgb, dtype=np.float32)
                edit_arr = np.asarray(edit_resized, dtype=np.float32)
                pix_diff = np.abs(edit_arr - orig_arr).mean(axis=-1)
                mask_bool = pix_diff > float(diff_threshold)
                pasted = np.where(mask_bool[..., None], edit_arr, orig_arr).astype(np.uint8)
                Image.fromarray(pasted, mode="RGB").save(out_e)

                out_m = pdir / "mask.png"
                Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L").save(out_m)
                row_out["mask_path"] = str(out_m)
            else:
                pert_rgb = apply_nuisance_transform(orig_rgb, mode=mode)
                row_out["nuisance_scope"] = nuisance_scope
                if nuisance_scope == "full":
                    pert_rgb.save(out_e)
                else:
                    orig_arr = np.asarray(orig_rgb, dtype=np.float32)
                    pert_arr = np.asarray(pert_rgb, dtype=np.float32)
                    mp_str = (r.get("mask_path") or "").strip()
                    mp_cand = Path(mp_str) if mp_str else ext_masks.get(pid)
                    if mp_cand is not None and mp_cand.exists():
                        with Image.open(mp_cand) as im_m:
                            m_resized = im_m.convert("L").resize((w, h), Image.Resampling.NEAREST)
                            mask_bool = np.asarray(m_resized, dtype=np.uint8) > 64
                    else:
                        edit_arr = np.asarray(edit_resized, dtype=np.float32)
                        mask_bool = np.abs(edit_arr - orig_arr).mean(axis=-1) > float(diff_threshold)
                    pasted = np.where(mask_bool[..., None], pert_arr, orig_arr).astype(np.uint8)
                    Image.fromarray(pasted, mode="RGB").save(out_e)
                    out_m = pdir / "mask.png"
                    Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L").save(out_m)
                    row_out["mask_path"] = str(out_m)

            out_rows.append(row_out)

    out_csv = meta_dir / "pairs.csv"
    if out_rows:
        fieldnames: List[str] = []
        for r_out in out_rows:
            for k in r_out.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(out_rows)

    return {
        "mode": mode,
        "nuisance_scope": nuisance_scope if mode in NUISANCE_MODES else None,
        "num_pairs": len(out_rows),
        "out_root": str(out_dir),
        "pairs_csv": str(out_csv),
    }
