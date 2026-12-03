from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from ..utils import ensure_dir


def prepare_pair_controls(
    pairs_csv: str | Path,
    out_root: str | Path,
    mode: str = "size_matched",
    diff_threshold: float = 20.0,
) -> Dict[str, Any]:
    """Build resolution-matched (`size_matched`) or local-only (`paste_back`) control pairs.

    - `size_matched`: resizes `local_edit` to match `original`'s exact (W, H) dimensions.
    - `paste_back`: resizes `local_edit` to `original`'s (W, H), masks pixels where
      mean RGB |edit - orig| > diff_threshold, and pastes only those pixels onto `original`,
      also saving `mask.png`.
    """
    if mode not in ("size_matched", "paste_back"):
        raise ValueError(f"Unsupported control mode {mode!r}; expected 'size_matched' or 'paste_back'")

    src_csv = Path(pairs_csv)
    out_dir = ensure_dir(out_root)
    raw_dir = ensure_dir(out_dir / "raw")
    meta_dir = ensure_dir(out_dir / "metadata")

    with src_csv.open("r", encoding="utf-8", newline="") as f:
        src_rows = list(csv.DictReader(f))

    out_rows: List[Dict[str, Any]] = []
    for r in src_rows:
        pid = r["pair_id"]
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
                "edit_type": r.get("edit_type", ""),
                "original_path": str(out_o),
                "local_edit_path": str(out_e),
                "original_dimensions": f"{w}x{h}",
                "local_edit_dimensions": f"{w}x{h}",
                "control_mode": mode,
            }

            if mode == "size_matched":
                edit_resized.save(out_e)
            else:
                orig_arr = np.asarray(orig_rgb, dtype=np.float32)
                edit_arr = np.asarray(edit_resized, dtype=np.float32)
                pix_diff = np.abs(edit_arr - orig_arr).mean(axis=-1)
                mask_bool = pix_diff > float(diff_threshold)
                pasted = np.where(mask_bool[..., None], edit_arr, orig_arr).astype(np.uint8)
                Image.fromarray(pasted, mode="RGB").save(out_e)

                out_m = pdir / "mask.png"
                Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L").save(out_m)
                row_out["mask_path"] = str(out_m)

            out_rows.append(row_out)

    out_csv = meta_dir / "pairs.csv"
    if out_rows:
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            writer.writeheader()
            writer.writerows(out_rows)

    return {
        "mode": mode,
        "num_pairs": len(out_rows),
        "out_root": str(out_dir),
        "pairs_csv": str(out_csv),
    }
