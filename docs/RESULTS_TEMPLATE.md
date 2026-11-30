# 300-Triplet SigLIP 2 Study — Results Template

> **Status:** Pending real 300-triplet dataset run. Populate this template exclusively from `outputs/triplet_experiments/<experiment_id>/analysis/summary_report.json` and generated CSVs. Do not fill in placeholder or estimated numbers.

## 1. Run & Environment Metadata
- **Experiment ID:** `<fill from experiment_meta.json>`
- **Model:** `<model_source>` (`num_layers=`, `hidden_size=`, `intermediate_size=`, `num_patches=`)
- **Dataset Manifest SHA-256:** `<manifest_sha256>`
- **Completed Triplets:** `<N / 300>`
- **Git Commit / Dirty:** `<git_commit>` / `<git_dirty>`

## 2. Paired Comparison Summary
| Comparison | Significant Neurons (BH-FDR q < 0.05) | Peak Layer (Mean Patch L2) | Top Neuron (L:N, Cohen's d, Consistency) |
| --- | --- | --- | --- |
| `LOCAL_EDIT vs ORIGINAL` | | | |
| `FULL_GENERATION vs ORIGINAL` | | | |
| `FULL_GENERATION vs LOCAL_EDIT` | | | |

## 3. Spatial Localization (Edit Mask / BBox)
- **Triplets with spatial mask:** `<count>`
- **Inside/Outside Edit L2 Ratio (Early -> Middle -> Late layers):** `<values>`
- **Spatial Entropy Trend:** `<values>`

## 4. Simple Baselines (Triplet-Grouped CV)
- **ORIGINAL vs LOCAL_EDIT (Best Layer Linear Probe AUC / Best Single-Neuron AUC):** `<values>`
- **ORIGINAL vs FULL_GENERATION (Best Layer Linear Probe AUC / Best Single-Neuron AUC):** `<values>`
