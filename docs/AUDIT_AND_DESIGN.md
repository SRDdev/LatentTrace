# LatentTrace Repository Audit & Target Architecture Design

**Branch:** `research/raw-activation-triplet-pipeline`  
**Base Commit:** `f42495f` (`master`)  
**Study:** 300-Triplet (`ORIGINAL` vs `LOCAL_EDIT` vs `FULL_GENERATION`) SigLIP 2 Raw-Activation Mechanistic Interpretability Pipeline

---

## 1. Stage 1 — Repository Audit

### 1.1 Inventory of Existing Repository (`master` at `f42495f`)
- **Top-level:** `run_experiment.py`, `README.md`, `RESEARCH_REPORT.md`, `requirements.txt`.
- **Core package (`latenttrace/`):**
  - `models.py`: Loads `google/siglip2-base-patch16-224` (`SiglipVisionModel`) or offline `local_tiny_siglip` (`SiglipVisionConfig` + `SiglipVisionModel`). Uses `USE_TF=0` to avoid TensorFlow import overhead.
  - `data.py`: Loads Defactify HF dataset, image folders, or synthetic forensic samples (`VisionSample` dataclass).
  - `harvest.py`: Extracts single-layer patch activations (`(N_tokens, D)`), computes 4 low-level patch forensic stats, and caches shards (`cache/activations/`).
  - `sae.py`, `superposition.py`, `analysis.py`, `bundle.py`, `inspect_bundle.py`, `viz.py`: Sparse Autoencoder (`BatchTopKSAE`), superposition geometry, probes, causal ablation, and Gradio/bundle export.
  - `layer_explorer.py`, `atlas_app.py`: All-layer (`residual` + `mlp.activation_fn`) exploration (`MultiLayerTrace`) for small batches and interactive Gradio atlas.
  - `config.py`, `runner.py`, `utils.py`: JSON config inheritance (`include` + `deep_merge`), CLI overrides, deterministic seeding, git revision tracking.
- **Configs (`configs/`):** `base.json`, `registry.json`, `models/`, `datasets/`, `sae/`, `experiments/`, `sweeps/`.
- **Tests (`tests/`):** `test_atlas_app.py`, `test_colab_bundle_roundtrip.py`, `test_layer_explorer.py`, `test_sae.py`, `test_superposition_and_taxonomy.py`.
- **Historical Outputs (`outputs/`, `cache/`, `notebooks/`):** Preserved untouched (`defactify_smoke`, `defactify_siglip2_transfer`, `stress_test_2000`, `sst2_*`, Colab notebooks).

### 1.2 Findings & Gaps Relative to the 300-Triplet Study
1. **No Triplet Dataset Contract or Validator:** `data.py` only models unpaired `VisionSample` items (`label_a`, `label_b`). It has no `triplet_id`, no `condition` (`ORIGINAL` / `LOCAL_EDIT` / `FULL_GENERATION`), no edit mask / bounding box support, and no pre-GPU integrity checks (missing conditions, corrupted images, duplicate/near-duplicate leakage).
2. **All-Layer Extraction Was In-Memory Only:** `layer_explorer.py::capture_all_layers` accumulates every layer's full tensor list in RAM (`List[List[torch.Tensor]]`) for small interactive batches (~24 images). At 300 triplets = 900 images × 12 layers × 196 patches × 3,072 MLP neurons × 4 bytes ≈ **26.0 GB** (or ~13.0 GB in `float16`), in-memory accumulation risks OOM, lacks per-triplet/chunked disk persistence, and cannot resume after interruption.
3. **No Triplet-Paired Statistical Pipeline:** Existing `analysis.py` computes unpaired probe metrics and SAE feature dossiers. It does not compute paired per-triplet differences (`LOCAL_EDIT - ORIGINAL`, `FULL_GENERATION - ORIGINAL`, `FULL_GENERATION - LOCAL_EDIT`), paired Cohen's d, triplet-level bootstrap confidence intervals, Benjamini-Hochberg FDR correction across `(layer, neuron)` tests, directional consistency, or inside-vs-outside edit-mask spatial localization.
4. **SAE Coupling in Main Runner:** `runner.py` imports `sae.py`, `superposition.py`, and `bundle.py` unconditionally. The new 300-triplet raw-activation study must be strictly isolated from SAE code, configs, and dependencies.
5. **Reproducibility & Environment Snapshots:** Need manifest hashing, package version capture, dirty-git flag, and atomic status tracking (`pending` / `running` / `completed` / `failed`) per triplet.

### 1.3 What Will Be Preserved vs Added
- **Preserved untouched:** All existing SAE modules (`sae.py`, `superposition.py`, `bundle.py`, `inspect_bundle.py`, `runner.py`), `configs/sae/`, `outputs/`, `cache/`, `notebooks/`, and existing `tests/`.
- **Added cleanly:** A dedicated, self-contained `latenttrace/triplets/` subpackage, `configs/triplets/`, `run_triplet_pipeline.py`, `docs/`, and dedicated `tests/test_triplet_*.py`.

---

## 2. Stage 2 — Target Architecture (`latenttrace/triplets/`)

```text
latenttrace/triplets/
├── __init__.py          # Public exports (zero SAE imports)
├── schema.py            # TripletRecord, DatasetManifest, ExperimentMetadata dataclasses
├── dataset.py           # Dataset discovery, CSV/JSON manifest loading, validate-dataset checks
├── model.py             # Frozen SigLIP 2 loader, dynamic config/hook-target verification
├── extractor.py         # Multi-hook chunked extractor, atomic per-triplet NPZ/PT + manifest resume
├── stats.py             # Paired diffs, Cohen's d, triplet bootstrap CIs, BH-FDR, consistency
├── spatial.py           # Patch grid mapping, edit mask/bbox inside-vs-outside localization
├── baselines.py         # Simple pooled linear probe & single-neuron ROC-AUC baselines
├── viz.py               # Publication PNG + SVG figures (layer profiles, spatial maps, consistency)
├── report.py            # JSON + Markdown summary reports
└── cli.py               # Subcommands: validate-dataset, extract-activations, resume-extraction,
                         # analyze-triplets, inspect-experiment, run-all
```

### 2.1 Storage Layout & Memory Budget
- Output root: `outputs/triplet_experiments/<experiment_id>/`
  - `experiment_meta.json`: config snapshot, model architecture verification, git commit + dirty flag, dataset manifest SHA-256, Python/torch/transformers/numpy versions.
  - `extraction_manifest.json`: per-triplet status (`pending`, `running`, `completed`, `failed`), image hashes, error trace if failed, shard path.
  - `activations/<triplet_id>.npz` (or `.pt` / compressed float16): stores per condition (`original`, `local_edit`, `full_generation`) the hooked tensors of shape `(num_layers, num_patches, dim)` + `grid_hw` + `patch_size` + `image_size` + token layout metadata.
  - `analysis/`: `paired_stats_<comparison>.npz`, `neuron_rankings_<comparison>.csv`, `spatial_localization.json`, `baselines.json`, `summary_report.json`, `summary_report.md`.
  - `figures/`: `.png` + `.svg` plots.
- **Why per-triplet atomic files?**
  - Peak RAM during extraction = 1 batch (e.g. 4–16 images) instead of 900 images.
  - Atomic write (`temp file -> os.replace`) + manifest update makes `resume-extraction` exact and crash-safe.
  - Analysis streams one triplet file at a time (or layer-by-layer) using Welford/running paired sums or memmap-friendly arrays so 300 triplets run comfortably on 8–16 GB RAM.

### 2.2 Hook Points & Dynamic Architecture Verification
- Verified dynamically from `vision_model.config` and module tree (never hardcoded):
  - `mlp_act`: `encoder.layers[i].mlp.activation_fn` output -> `(B, N_patches, intermediate_size)` (3072 for `siglip2-base-patch16-224`).
  - `residual`: `encoder.layers[i]` output -> `(B, N_patches, hidden_size)` (768 for `siglip2-base-patch16-224`).
  - Optional `attn_out`: `encoder.layers[i].self_attn` output -> `(B, N_patches, hidden_size)`.
- Model is set to `.eval()`, `requires_grad_(False)`, and verified to have zero trainable parameters before extraction.
