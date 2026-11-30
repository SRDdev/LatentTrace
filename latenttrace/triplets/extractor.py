from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from ..utils import ensure_dir, git_revision, load_json, save_json
from .model import VerifiedSiglipBackbone
from .schema import CONDITIONS, TripletRecord


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_git_dirty(repo_root: Path) -> Optional[bool]:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return len(out.strip()) > 0
    except Exception:
        return None


def collect_environment_metadata(repo_root: Path) -> Dict[str, Any]:
    import transformers

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "transformers_version": transformers.__version__,
        "numpy_version": np.__version__,
        "git_commit": git_revision(),
        "git_dirty": _is_git_dirty(repo_root),
    }


def _strip_cls_if_present(tensor: torch.Tensor, spec_num_patches: int, has_cls: bool) -> torch.Tensor:
    if has_cls and tensor.size(1) == spec_num_patches + 1:
        return tensor[:, 1:, :]
    return tensor


@torch.no_grad()
def extract_batch_hooks(
    verified: VerifiedSiglipBackbone,
    images: Sequence[Image.Image],
    hook_points: Sequence[str],
    storage_dtype: np.dtype = np.float16,
) -> Dict[str, np.ndarray]:
    """Run one batch of images and return {hook_point: np.ndarray(B, L, P, D)}."""
    num_layers = verified.spec.num_layers
    captured: Dict[str, List[Optional[torch.Tensor]]] = {
        hp: [None] * num_layers for hp in hook_points
    }
    handles = []

    def _register(hp: str, layer_idx: int):
        layer = verified.encoder_layers[layer_idx]
        if hp == "mlp_act":
            target = layer.mlp.activation_fn
        elif hp == "residual":
            target = layer
        elif hp == "attn_out":
            target = layer.self_attn
        else:
            raise ValueError(f"Unsupported hook point: {hp!r}")

        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            t = _strip_cls_if_present(t, verified.spec.num_patches, verified.spec.has_cls_token)
            captured[hp][layer_idx] = t.detach().float().cpu()

        return target.register_forward_hook(_hook)

    for hp in hook_points:
        for l_idx in range(num_layers):
            handles.append(_register(hp, l_idx))

    model_dtype = next(verified.backbone.vision_model.parameters()).dtype
    try:
        inputs = verified.backbone.processor(images=list(images), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=verified.device, dtype=model_dtype)
        verified.backbone.vision_model(pixel_values=pixel_values)
    finally:
        for h in handles:
            h.remove()

    result: Dict[str, np.ndarray] = {}
    for hp in hook_points:
        layer_tensors = captured[hp]
        if any(t is None for t in layer_tensors):
            raise RuntimeError(f"Missing hook output for {hp}")
        # Stack to (B, L, P, D)
        stacked = torch.stack([t for t in layer_tensors if t is not None], dim=1)
        result[hp] = stacked.numpy().astype(storage_dtype, copy=False)
    return result


def _atomic_save_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    ensure_dir(path.parent)
    tmp_path = path.with_name(path.name + ".tmp.npz")
    with tmp_path.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp_path, path)


def _load_or_init_manifest(
    manifest_path: Path,
    records: Sequence[TripletRecord],
) -> Dict[str, Any]:
    if manifest_path.exists():
        return load_json(manifest_path)
    entries = {
        rec.triplet_id: {
            "triplet_id": rec.triplet_id,
            "status": "pending",
            "artifact_path": None,
            "error": None,
            "updated_at": None,
        }
        for rec in records
    }
    return {
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "triplets": entries,
    }


def _save_manifest(manifest_path: Path, manifest: Dict[str, Any]) -> None:
    manifest["updated_at"] = _utc_now()
    tmp_path = manifest_path.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def extract_triplet_activations(
    records: Sequence[TripletRecord],
    verified: VerifiedSiglipBackbone,
    experiment_dir: str | Path,
    hook_points: Sequence[str] = ("mlp_act", "residual"),
    storage_dtype: str = "float16",
    batch_triplets: int = 4,
    resume: bool = False,
    dataset_manifest_sha256: str = "",
    config_snapshot: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Extract patch-level activations for all triplets with atomic per-triplet NPZ persistence."""
    exp_dir = ensure_dir(experiment_dir)
    act_dir = ensure_dir(exp_dir / "activations")
    manifest_path = exp_dir / "extraction_manifest.json"
    meta_path = exp_dir / "experiment_meta.json"

    np_dtype = np.float16 if storage_dtype == "float16" else np.float32
    repo_base = repo_root or Path(__file__).resolve().parents[2]
    meta_payload = {
        "created_at": _utc_now(),
        "experiment_dir": str(exp_dir),
        "hook_points": list(hook_points),
        "storage_dtype": storage_dtype,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "num_triplets": len(records),
        "architecture": verified.spec.to_dict(),
        "environment": collect_environment_metadata(repo_base),
        "config": config_snapshot or {},
    }
    save_json(meta_payload, meta_path)

    manifest = _load_or_init_manifest(manifest_path, records)
    entries: Dict[str, Dict[str, Any]] = manifest["triplets"]

    pending_records: List[TripletRecord] = []
    skipped = 0
    for rec in records:
        entry = entries.setdefault(
            rec.triplet_id,
            {
                "triplet_id": rec.triplet_id,
                "status": "pending",
                "artifact_path": None,
                "error": None,
                "updated_at": None,
            },
        )
        out_file = act_dir / f"{rec.triplet_id}.npz"
        if resume and entry.get("status") == "completed" and out_file.exists() and out_file.stat().st_size > 0:
            skipped += 1
            continue
        pending_records.append(rec)

    processed = 0
    failed = 0
    step = max(1, int(batch_triplets))
    for start in range(0, len(pending_records), step):
        chunk = pending_records[start : start + step]
        for rec in chunk:
            entries[rec.triplet_id]["status"] = "running"
            entries[rec.triplet_id]["updated_at"] = _utc_now()
        _save_manifest(manifest_path, manifest)

        images: List[Image.Image] = []
        valid_chunk: List[TripletRecord] = []
        for rec in chunk:
            try:
                imgs = [Image.open(rec.path_for(c)).convert("RGB") for c in CONDITIONS]
                images.extend(imgs)
                valid_chunk.append(rec)
            except Exception as exc:
                failed += 1
                entries[rec.triplet_id]["status"] = "failed"
                entries[rec.triplet_id]["error"] = repr(exc)
                entries[rec.triplet_id]["updated_at"] = _utc_now()

        if not valid_chunk:
            _save_manifest(manifest_path, manifest)
            continue

        try:
            hook_arrays = extract_batch_hooks(
                verified=verified,
                images=images,
                hook_points=hook_points,
                storage_dtype=np_dtype,
            )
            for idx, rec in enumerate(valid_chunk):
                base = idx * len(CONDITIONS)
                arrays_to_save: Dict[str, np.ndarray] = {}
                for c_idx, cond in enumerate(CONDITIONS):
                    for hp in hook_points:
                        arrays_to_save[f"{cond}__{hp}"] = hook_arrays[hp][base + c_idx]
                out_file = act_dir / f"{rec.triplet_id}.npz"
                _atomic_save_npz(out_file, arrays_to_save)
                entries[rec.triplet_id]["status"] = "completed"
                entries[rec.triplet_id]["artifact_path"] = f"activations/{rec.triplet_id}.npz"
                entries[rec.triplet_id]["error"] = None
                entries[rec.triplet_id]["updated_at"] = _utc_now()
                processed += 1
        except Exception as exc:
            for rec in valid_chunk:
                failed += 1
                entries[rec.triplet_id]["status"] = "failed"
                entries[rec.triplet_id]["error"] = repr(exc)
                entries[rec.triplet_id]["updated_at"] = _utc_now()
        finally:
            for im in images:
                im.close()
            _save_manifest(manifest_path, manifest)

    return {
        "total_triplets": len(records),
        "processed_now": processed,
        "skipped_completed": skipped,
        "failed_now": failed,
        "manifest_path": str(manifest_path),
        "meta_path": str(meta_path),
    }


def inspect_experiment_status(experiment_dir: str | Path) -> Dict[str, Any]:
    """Summarize extraction manifest and metadata for `inspect-experiment`."""
    exp_dir = Path(experiment_dir)
    meta_path = exp_dir / "experiment_meta.json"
    manifest_path = exp_dir / "extraction_manifest.json"
    meta = load_json(meta_path) if meta_path.exists() else {}
    manifest = load_json(manifest_path) if manifest_path.exists() else {"triplets": {}}

    counts: Dict[str, int] = {"pending": 0, "running": 0, "completed": 0, "failed": 0}
    failed_ids: List[str] = []
    for tid, info in manifest.get("triplets", {}).items():
        st = info.get("status", "pending")
        counts[st] = counts.get(st, 0) + 1
        if st == "failed":
            failed_ids.append(tid)

    return {
        "experiment_dir": str(exp_dir),
        "model_source": meta.get("architecture", {}).get("model_source"),
        "hook_points": meta.get("hook_points"),
        "storage_dtype": meta.get("storage_dtype"),
        "git_commit": meta.get("environment", {}).get("git_commit"),
        "git_dirty": meta.get("environment", {}).get("git_dirty"),
        "status_counts": counts,
        "failed_triplets": failed_ids,
        "analysis_exists": (exp_dir / "analysis" / "summary_report.json").exists(),
    }
