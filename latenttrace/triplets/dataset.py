from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from .schema import CONDITIONS, DatasetValidationReport, TripletRecord

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.ravel():
        bits = (bits << 1) | int(bool(val))
    return bits


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _resolve_path(root: Path, raw: Optional[str]) -> Optional[Path]:
    if raw is None or str(raw).strip() == "":
        return None
    p = Path(str(raw).strip())
    if not p.is_absolute():
        return root / p
    if p.exists():
        return p
    # Re-root stale absolute paths (e.g. moved Drive folders) relative to `root`.
    parts = p.parts
    if root.name and root.name in parts:
        idx = len(parts) - 1 - parts[::-1].index(root.name)
        if idx + 1 < len(parts):
            candidate = root.joinpath(*parts[idx + 1 :])
            if candidate.exists():
                return candidate
    if len(parts) >= 2:
        for tail in (Path(*parts[-2:]), Path("raw", *parts[-2:])):
            candidate = root / tail
            if candidate.exists():
                return candidate
    return p


def _parse_bbox(row: Dict[str, Any]) -> Tuple[Optional[Tuple[float, float, float, float]], str]:
    fmt = str(row.get("bbox_format") or "normalized").strip().lower()
    if all(row.get(k) not in (None, "") for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")):
        bbox = (
            float(row["bbox_x1"]),
            float(row["bbox_y1"]),
            float(row["bbox_x2"]),
            float(row["bbox_y2"]),
        )
        return bbox, fmt
    raw_bbox = row.get("bbox")
    if raw_bbox not in (None, ""):
        if isinstance(raw_bbox, str):
            vals = json.loads(raw_bbox) if raw_bbox.strip().startswith("[") else [float(x) for x in raw_bbox.split(",")]
        else:
            vals = list(raw_bbox)
        if len(vals) == 4:
            return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])), fmt
    return None, fmt


def _load_from_csv(csv_path: Path, dataset_root: Path) -> List[TripletRecord]:
    records: List[TripletRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tid = str(row.get("triplet_id") or "").strip()
            if not tid:
                raise ValueError(f"Missing triplet_id in {csv_path}")
            orig = _resolve_path(dataset_root, row.get("original_path") or row.get("original"))
            loc = _resolve_path(dataset_root, row.get("local_edit_path") or row.get("local_edit"))
            full = _resolve_path(dataset_root, row.get("full_generation_path") or row.get("full_generation"))
            if orig is None or loc is None or full is None:
                raise ValueError(f"Triplet {tid!r} missing one of original/local_edit/full_generation paths")
            mask = _resolve_path(dataset_root, row.get("mask_path") or row.get("mask"))
            bbox, bbox_fmt = _parse_bbox(row)
            records.append(
                TripletRecord(
                    triplet_id=tid,
                    original_path=orig,
                    local_edit_path=loc,
                    full_generation_path=full,
                    mask_path=mask,
                    bbox_xyxy=bbox,
                    bbox_format=bbox_fmt,
                    edit_type=(row.get("edit_type") or None),
                    source_dataset=(row.get("source_dataset") or None),
                    generator_local=(row.get("generator_local") or None),
                    generator_full=(row.get("generator_full") or None),
                    notes=(row.get("notes") or None),
                )
            )
    return records


def _load_from_json(json_path: Path, dataset_root: Path) -> List[TripletRecord]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    items = payload["triplets"] if isinstance(payload, dict) and "triplets" in payload else payload
    if not isinstance(items, list):
        raise ValueError(f"Expected list or {{'triplets': [...]}} in {json_path}")
    records: List[TripletRecord] = []
    for row in items:
        tid = str(row["triplet_id"]).strip()
        orig = _resolve_path(dataset_root, row.get("original_path") or row.get("original"))
        loc = _resolve_path(dataset_root, row.get("local_edit_path") or row.get("local_edit"))
        full = _resolve_path(dataset_root, row.get("full_generation_path") or row.get("full_generation"))
        if orig is None or loc is None or full is None:
            raise ValueError(f"Triplet {tid!r} missing required condition path")
        mask = _resolve_path(dataset_root, row.get("mask_path") or row.get("mask"))
        bbox, bbox_fmt = _parse_bbox(row)
        records.append(
            TripletRecord(
                triplet_id=tid,
                original_path=orig,
                local_edit_path=loc,
                full_generation_path=full,
                mask_path=mask,
                bbox_xyxy=bbox,
                bbox_format=bbox_fmt,
                edit_type=row.get("edit_type"),
                source_dataset=row.get("source_dataset"),
                generator_local=row.get("generator_local"),
                generator_full=row.get("generator_full"),
                notes=row.get("notes"),
            )
        )
    return records


def _find_condition_file(triplet_dir: Path, stem: str) -> Optional[Path]:
    for ext in sorted(IMAGE_EXTENSIONS):
        cand = triplet_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def _load_from_directory_tree(raw_root: Path) -> List[TripletRecord]:
    records: List[TripletRecord] = []
    for sub in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        orig = _find_condition_file(sub, "original")
        loc = _find_condition_file(sub, "local_edit")
        full = _find_condition_file(sub, "full_generation")
        if orig is None and loc is None and full is None:
            continue
        mask = _find_condition_file(sub, "mask")
        meta_path = sub / "meta.json"
        meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        bbox, bbox_fmt = _parse_bbox(meta)
        records.append(
            TripletRecord(
                triplet_id=sub.name,
                original_path=orig or (sub / "original.missing"),
                local_edit_path=loc or (sub / "local_edit.missing"),
                full_generation_path=full or (sub / "full_generation.missing"),
                mask_path=mask,
                bbox_xyxy=bbox,
                bbox_format=bbox_fmt,
                edit_type=meta.get("edit_type"),
                source_dataset=meta.get("source_dataset"),
                generator_local=meta.get("generator_local"),
                generator_full=meta.get("generator_full"),
                notes=meta.get("notes"),
            )
        )
    return records


def discover_triplets(
    dataset_root: str | Path,
    manifest_path: Optional[str | Path] = None,
) -> List[TripletRecord]:
    """Discover triplets from an explicit manifest CSV/JSON or directory layout."""
    root = Path(dataset_root).resolve()
    if manifest_path is not None:
        mp = Path(manifest_path)
        if not mp.is_absolute():
            mp = (root / mp).resolve()
        if mp.suffix.lower() == ".csv":
            return _load_from_csv(mp, root)
        return _load_from_json(mp, root)

    for candidate in (
        root / "metadata" / "triplets.csv",
        root / "triplets.csv",
        root / "metadata" / "triplets.json",
        root / "dataset_manifest.json",
    ):
        if candidate.exists():
            if candidate.suffix.lower() == ".csv":
                return _load_from_csv(candidate, root)
            return _load_from_json(candidate, root)

    raw_dir = root / "raw" if (root / "raw").is_dir() else root
    return _load_from_directory_tree(raw_dir)


def validate_triplet_dataset(
    dataset_root: str | Path,
    manifest_path: Optional[str | Path] = None,
    expected_triplets: Optional[int] = None,
    near_dup_threshold: int = 2,
) -> Tuple[List[TripletRecord], DatasetValidationReport]:
    """Validate triplet completeness, image readability, masks/bboxes, and duplicate leakage."""
    root = Path(dataset_root).resolve()
    errors: List[str] = []
    warnings: List[str] = []

    if not root.exists():
        report = DatasetValidationReport(
            valid=False,
            dataset_root=str(root),
            num_triplets=0,
            num_images=0,
            num_with_mask=0,
            num_with_bbox=0,
            errors=[f"Dataset root does not exist: {root}"],
        )
        return [], report

    try:
        records = discover_triplets(root, manifest_path=manifest_path)
    except Exception as exc:
        report = DatasetValidationReport(
            valid=False,
            dataset_root=str(root),
            num_triplets=0,
            num_images=0,
            num_with_mask=0,
            num_with_bbox=0,
            errors=[f"Failed to discover triplets: {exc}"],
        )
        return [], report

    if not records:
        errors.append(f"No triplets found under {root}")

    if expected_triplets is not None and len(records) != expected_triplets:
        warnings.append(f"Expected {expected_triplets} triplets, found {len(records)}")

    seen_ids: set[str] = set()
    hash_to_refs: Dict[str, List[Tuple[str, str]]] = {}
    orig_dhashes: List[Tuple[str, int]] = []
    dim_counter: Counter[str] = Counter()
    edit_type_counter: Counter[str] = Counter()
    manifest_hasher = hashlib.sha256()

    num_images = 0
    num_with_mask = 0
    num_with_bbox = 0

    for rec in sorted(records, key=lambda r: r.triplet_id):
        if rec.triplet_id in seen_ids:
            errors.append(f"Duplicate triplet_id: {rec.triplet_id}")
        seen_ids.add(rec.triplet_id)

        if rec.edit_type:
            edit_type_counter[rec.edit_type] += 1

        cond_hashes: Dict[str, str] = {}
        cond_dhashes: Dict[str, int] = {}
        orig_size: Optional[Tuple[int, int]] = None

        for cond in CONDITIONS:
            img_path = rec.path_for(cond)
            if not img_path.exists():
                errors.append(f"[{rec.triplet_id}] Missing {cond} image: {img_path}")
                continue
            if img_path.stat().st_size == 0:
                errors.append(f"[{rec.triplet_id}] Empty {cond} image file: {img_path}")
                continue

            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im2:
                    rgb = im2.convert("RGB")
                    w, h = rgb.size
                    dim_counter[f"{w}x{h}"] += 1
                    if cond == "original":
                        orig_size = (w, h)
                    dhash = _compute_dhash(rgb)
                    cond_dhashes[cond] = dhash
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                errors.append(f"[{rec.triplet_id}] Corrupted {cond} image ({img_path}): {exc}")
                continue

            file_hash = _sha256_file(img_path)
            cond_hashes[cond] = file_hash
            hash_to_refs.setdefault(file_hash, []).append((rec.triplet_id, cond))
            manifest_hasher.update(f"{rec.triplet_id}|{cond}|{file_hash}\n".encode("utf-8"))
            num_images += 1

        # Intra-triplet checks
        if "original" in cond_hashes and "local_edit" in cond_hashes:
            if cond_hashes["original"] == cond_hashes["local_edit"]:
                warnings.append(f"[{rec.triplet_id}] original and local_edit are byte-identical")
        if "original" in cond_hashes and "full_generation" in cond_hashes:
            if cond_hashes["original"] == cond_hashes["full_generation"]:
                errors.append(f"[{rec.triplet_id}] original and full_generation are byte-identical")
        if "original" in cond_dhashes and "full_generation" in cond_dhashes:
            dist = _hamming_distance(cond_dhashes["original"], cond_dhashes["full_generation"])
            if dist <= near_dup_threshold:
                warnings.append(
                    f"[{rec.triplet_id}] original and full_generation are near-duplicates (dHash dist={dist})"
                )
        if "original" in cond_dhashes:
            orig_dhashes.append((rec.triplet_id, cond_dhashes["original"]))

        # Optional mask check
        if rec.mask_path is not None:
            num_with_mask += 1
            if not rec.mask_path.exists():
                errors.append(f"[{rec.triplet_id}] Missing mask_path: {rec.mask_path}")
            else:
                try:
                    with Image.open(rec.mask_path) as m_im:
                        m_arr = np.asarray(m_im.convert("L"))
                    if m_arr.max() == 0:
                        warnings.append(f"[{rec.triplet_id}] Edit mask is completely empty (all zeros)")
                    if orig_size is not None and m_im.size != orig_size:
                        warnings.append(
                            f"[{rec.triplet_id}] Mask size {m_im.size} differs from original size {orig_size}"
                        )
                except Exception as exc:
                    errors.append(f"[{rec.triplet_id}] Corrupted mask ({rec.mask_path}): {exc}")

        # Optional bbox check
        if rec.bbox_xyxy is not None:
            num_with_bbox += 1
            x1, y1, x2, y2 = rec.bbox_xyxy
            if x2 <= x1 or y2 <= y1:
                errors.append(f"[{rec.triplet_id}] Invalid bbox_xyxy={rec.bbox_xyxy}: x2<=x1 or y2<=y1")
            if rec.bbox_format == "normalized":
                if min(x1, y1) < 0.0 or max(x2, y2) > 1.0:
                    errors.append(f"[{rec.triplet_id}] Normalized bbox out of [0,1]: {rec.bbox_xyxy}")

    # Cross-triplet exact duplicate check
    for file_hash, refs in hash_to_refs.items():
        distinct_tids = {tid for tid, _ in refs}
        if len(distinct_tids) > 1:
            errors.append(f"Cross-triplet identical image leakage ({file_hash[:12]}): {refs}")

    # Cross-triplet near-duplicate check on ORIGINAL images
    for i in range(len(orig_dhashes)):
        tid_a, h_a = orig_dhashes[i]
        for j in range(i + 1, len(orig_dhashes)):
            tid_b, h_b = orig_dhashes[j]
            dist = _hamming_distance(h_a, h_b)
            if dist <= near_dup_threshold:
                warnings.append(
                    f"Near-duplicate ORIGINAL images across triplets: {tid_a} vs {tid_b} (dHash dist={dist})"
                )

    report = DatasetValidationReport(
        valid=(len(errors) == 0),
        dataset_root=str(root),
        num_triplets=len(records),
        num_images=num_images,
        num_with_mask=num_with_mask,
        num_with_bbox=num_with_bbox,
        errors=errors,
        warnings=warnings,
        manifest_sha256=manifest_hasher.hexdigest(),
        summary_by_edit_type=dict(sorted(edit_type_counter.items())),
        image_dimensions=dict(sorted(dim_counter.items())),
    )
    return records, report
