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
