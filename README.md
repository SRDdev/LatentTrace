# Paper 1: Localized AI Edits and SigLIP 2 Representations

This repository contains the standalone raw-activation study of how localized AI image edits affect frozen SigLIP 2 internal representations.

## Workflow

```bash
pip install -r requirements.txt
python run_triplet_pipeline.py validate-dataset --dataset-root data/triplets_300 --expected-triplets 300
python run_triplet_pipeline.py run-all --config configs/triplets/siglip2_300triplets.json
```

For an offline smoke test, use `configs/triplets/tiny_offline_smoke.json` with `--local-tiny` and a local synthetic triplet dataset. The workflow verifies the frozen SigLIP 2 architecture, loads ORIGINAL/LOCAL_EDIT/FULL_GENERATION triplets, preserves masks and bounding boxes, stores patch-level MLP and residual activations resumably, and produces paired effect sizes, bootstrap intervals, BH-FDR correction, spatial localization, entropy, figures, and reports.

See [docs/TRIPLET_METHODOLOGY.md](docs/TRIPLET_METHODOLOGY.md), [docs/DATASET_AND_REPRODUCTION.md](docs/DATASET_AND_REPRODUCTION.md), [docs/AUDIT_AND_DESIGN.md](docs/AUDIT_AND_DESIGN.md), and [docs/RESEARCH_UPDATE.md](docs/RESEARCH_UPDATE.md) for the method, reproduction details, design audit, and 299-triplet results.

## Layout

```text
configs/triplets/       Paper 1 experiment configurations
docs/                   Paper 1 method, audit, reproduction, and results
latenttrace/triplets/   Dataset, model, extraction, statistics, spatial analysis, reports, and plots
tests/                  Paper 1 pipeline tests and offline smoke test
run_triplet_pipeline.py Single Paper 1 CLI entry point
```
