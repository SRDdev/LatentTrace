from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Optional


_BUNDLE_JSONS = {
    "summary.json",
    "manifest.json",
    "resolved_config.json",
    "taxonomy_report.json",
    "feature_dossiers.json",
    "superposition_report.json",
    "circuits.json",
    "ablation_report.json",
    "sae_compact_stats.npz",
}


def export_analysis_bundle(run_dir: str | Path, bundle_path: Optional[str | Path] = None) -> Path:
    """Package lightweight JSON/NPZ telemetry and diagnostic figures into a compact zip for local analysis."""
    run_path = Path(run_dir)
    if bundle_path is None:
        bundle_file = run_path.parent / f"{run_path.name}_bundle.zip"
    else:
        bundle_file = Path(bundle_path)
    bundle_file.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(bundle_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in sorted(_BUNDLE_JSONS):
            fpath = run_path / fname
            if fpath.exists():
                zf.write(fpath, arcname=f"{run_path.name}/{fname}")

        fig_dir = run_path / "figures"
        if fig_dir.exists():
            for p in sorted(fig_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".json"}:
                    rel = p.relative_to(run_path)
                    zf.write(p, arcname=f"{run_path.name}/{rel.as_posix()}")

    return bundle_file
