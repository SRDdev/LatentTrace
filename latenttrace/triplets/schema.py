from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CONDITIONS: Tuple[str, ...] = ("original", "local_edit", "full_generation")

CONDITION_ALIASES: Dict[str, str] = {
    "original": "original",
    "ORIGINAL": "original",
    "local_edit": "local_edit",
    "LOCAL_EDIT": "local_edit",
    "full_generation": "full_generation",
    "FULL_GENERATION": "full_generation",
}


@dataclass
class TripletRecord:
    """Single matched triplet linking ORIGINAL, LOCAL_EDIT, and FULL_GENERATION."""

    triplet_id: str
    original_path: Path
    local_edit_path: Path
    full_generation_path: Path
    mask_path: Optional[Path] = None
    bbox_xyxy: Optional[Tuple[float, float, float, float]] = None
    bbox_format: str = "normalized"  # "normalized" ([0, 1]) or "pixel"
    edit_type: Optional[str] = None
    source_dataset: Optional[str] = None
    generator_local: Optional[str] = None
    generator_full: Optional[str] = None
    notes: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def path_for(self, condition: str) -> Path:
        norm = CONDITION_ALIASES.get(condition, condition)
        if norm == "original":
            return self.original_path
        if norm == "local_edit":
            return self.local_edit_path
        if norm == "full_generation":
            return self.full_generation_path
        raise ValueError(f"Unknown triplet condition: {condition!r}")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["original_path"] = str(self.original_path)
        d["local_edit_path"] = str(self.local_edit_path)
        d["full_generation_path"] = str(self.full_generation_path)
        d["mask_path"] = str(self.mask_path) if self.mask_path is not None else None
        return d


@dataclass
class DatasetValidationReport:
    """Structured outcome of `validate-dataset`."""

    valid: bool
    dataset_root: str
    num_triplets: int
    num_images: int
    num_with_mask: int
    num_with_bbox: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    manifest_sha256: str = ""
    summary_by_edit_type: Dict[str, int] = field(default_factory=dict)
    image_dimensions: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
