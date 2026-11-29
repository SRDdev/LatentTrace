import json
from pathlib import Path

from latenttrace.config import load_named_config
from latenttrace.inspect_bundle import resolve_bundle_dir
from latenttrace.runner import run_experiment


def test_notebooks_are_valid_nbformat():
    for nb_name in ["01_colab_latenttrace_pipeline.ipynb", "02_feature_and_superposition_explorer.ipynb"]:
        nb_path = Path("notebooks") / nb_name
        assert nb_path.exists()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 3


def test_defactify_smoke_and_bundle_roundtrip(tmp_path):
    cfg, cfg_path = load_named_config("defactify_smoke")
    cfg["output"]["root"] = str(tmp_path / "outputs")
    cfg["output"]["cache_dir"] = str(tmp_path / "cache")

    summary = run_experiment(cfg, config_path=cfg_path)
    run_dir = Path(summary["run_dir"])
    bundle_zip = run_dir.parent / f"{run_dir.name}_bundle.zip"
    assert bundle_zip.exists()

    unpacked = resolve_bundle_dir(bundle_zip, unpack_to=tmp_path / "unpacked")
    for required in [
        "summary.json",
        "taxonomy_report.json",
        "feature_dossiers.json",
        "superposition_report.json",
        "circuits.json",
        "ablation_report.json",
        "sae_compact_stats.npz",
    ]:
        assert (unpacked / required).exists(), f"Missing {required} in unpacked bundle"
    assert (unpacked / "figures" / "superposition_overview.png").exists()
    assert len(list((unpacked / "figures" / "feature_cards").glob("*.png"))) >= 1
