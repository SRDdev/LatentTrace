# Dataset Contract & Reproduction Guide

## 1. Triplet Dataset Layout
Two discovery formats are supported:

### Option A: Directory Tree
```text
data/triplets_300/raw/
  triplet_0001/
    original.png
    local_edit.png
    full_generation.png
    mask.png            # optional binary/grayscale edit mask
    meta.json           # optional {"edit_type": "...", "bbox": [x1, y1, x2, y2], "bbox_format": "normalized"}
```

### Option B: CSV / JSON Manifest
Place `metadata/triplets.csv` (or pass `--manifest path/to/triplets.csv`) with columns:
`triplet_id,original_path,local_edit_path,full_generation_path,mask_path,bbox_x1,bbox_y1,bbox_x2,bbox_y2,bbox_format,edit_type`

## 2. Step-by-Step Commands

### Step 1: Validate Dataset (No GPU / No Model Download)
```bash
python run_triplet_pipeline.py validate-dataset --dataset-root data/triplets_300 --expected-triplets 300 --verify-no-forbidden
```

### Step 2: Extract Patch-Level Activations (Resumable)
```bash
python run_triplet_pipeline.py extract-activations --config configs/triplets/siglip2_300triplets.json --verify-no-forbidden
```
If interrupted, resume cleanly without recomputing completed triplets:
```bash
python run_triplet_pipeline.py resume-extraction --config configs/triplets/siglip2_300triplets.json --verify-no-forbidden
```

### Step 3: Run Paired Statistics, Spatial Localization & Plots
```bash
python run_triplet_pipeline.py analyze-triplets --config configs/triplets/siglip2_300triplets.json --experiment-dir outputs/triplet_experiments/siglip2_base_300triplets --verify-no-forbidden
```

### Step 4: Inspect Experiment Status
```bash
python run_triplet_pipeline.py inspect-experiment --experiment-dir outputs/triplet_experiments/siglip2_base_300triplets
```

### Offline Smoke Test
```bash
python -m pytest -q tests/test_triplet_pipeline.py
```


## Mask-Aware Neuron-Level Analysis

To run mask-aware neuron-level analysis on an existing extraction:

```bash
python -m latenttrace.triplets.cli analyze-mask-neurons \
  --experiment-dir experiments/paper1_siglip2 \
  --dataset-root data/triplets \
  --hooks mlp_act,residual \
  --n-boot 500
```

### Outputs
- `analysis/mask_aware_stats_<hook>.npz`: Dense `(L, D)` arrays (`mean_diff`, `std_diff`, `cohens_d`, `directional_consistency`, `pos_fraction`, `p_values`, `q_values`, `ci95_low`, `ci95_high`) for `inside_mask`, `outside_mask`, and `inside_minus_outside`.
- `analysis/mask_neuron_rankings_<hook>_{inside_mask,outside_mask,inside_minus_outside}.csv`: Top-k neuron rankings per testing family.
- `analysis/mask_aware_summary_<hook>.json`: Configuration, sample counts, mask-status breakdown, per-triplet `n_inside`/`n_outside` coverage, testing family documentation, and output paths.
- `figures/mask_aware_layer_comparison_<hook>.{png,svg}` and `figures/mask_aware_selective_neurons_<hook>.{png,svg}`: Layer-wise inside/outside comparison and spatially selective neuron scatter plots.
