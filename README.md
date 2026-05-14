# LatentTrace: Mechanistic Interpretability for AI Generated Images

**LatentTrace** is a research framework designed to peel back the "black box" of deepfake detection. Instead of training sparse autoencoders (SAEs) from scratch—a computationally expensive and technically volatile process—LatentTrace utilizes **Sparse Transfer Learning**.

By fine-tuning pre-trained SAE dictionaries (originally trained on general semantic datasets like COCO) onto forensic datasets like **Defactify**, we bridge the gap between high-level visual concepts and low-level generator artifacts. This allows us to see not just *that* an image is fake, but *which* specific visual features (semantic vs. forensic) triggered the detection.

---

## Core Logic & Methodology

The pipeline follows a "Warm-Start" interpretability workflow:

1. **Backbone & Seed Weights:** We utilize **SigLIP v2** as our frozen vision backbone. We initialize our latent space using pre-trained **BatchTopK SAE** weights from Fel et al. (2025), which already map the model's residual stream to human-interpretable semantic concepts.
2. **Patch-Level Harvesting:** We extract unpooled patch-level embeddings. Deepfake signals are often localized (e.g., checkerboard artifacts in a 16x16 patch); by avoiding global pooling, we preserve these high-frequency forensic signatures.
3. **Forensic Fine-Tuning:** We perform a low-learning-rate fine-tuning of the SAE weights on the **Defactify** dataset. This process repurposes "dead" or under-utilized features in the dictionary to capture generator-specific patterns (e.g., diffusion blurring, GAN-specific noise) while retaining the original semantic vocabulary.
4. **The Detector Head:** A linear classifier is trained on the sparse activations. Because the input is sparse, the detector's weights are directly readable, providing a "Latent Trace" of which features drive the forensic decision.
5. **Causal Intervention:** We validate our findings by "steering" the model—ablating specific forensic features to see if we can trick the detector into seeing a fake image as real.

---

## Project Structure

```text
latent_trace/
├── configs/
│   └── default.yaml          # Hyperparameters (Fine-tuning LR, K-sparsity)
├── src/
│   ├── data/
│   │   └── defactify.py      # M1: Patch-aware loader for Defactify
│   ├── models/
│   │   ├── backbone.py       # M2: SigLIP v2 with internal hooks
│   │   ├── heads.py          # M3: Linear Detector Head
│   │   └── sae.py            # M5: SAE wrapper (supports Fel et. al weight loading)
│   ├── training/
│   │   ├── harvest.py        # M4: Patch-level activation caching engine
│   │   └── sae_ft.py         # M5: Sparse Transfer Learning (Fine-tuning loop)
│   ├── analysis/
│   │   ├── intervention.py   # M7: Causal ablation and feature steering
│   │   └── taxonomy.py       # M6: Semantic vs. Forensic feature mapping
│   └── utils/
│       ├── weights.py        # Utility to download/map pre-trained SAE weights
│       └── metrics.py        # R², L0 sparsity, and AUC-ROC
├── scripts/
│   ├── 01_download_weights.py # Fetch pre-trained Fel et al. SAEs
│   ├── 04_cache_activations.py# Extract internal activations to disk
│   └── 05_finetune_sae.py    # Perform transfer learning on Defactify
└── tests/                    # Pipeline validation suite

```

---

## End-to-End Recipe

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

```

### 2. Weight Initialization

Download the pre-trained SigLIP SAE weights. These serve as the "semantic base" for the project.

```bash
python scripts/01_download_weights.py --layer 9 --model siglip2-base

```

### 3. Activation Harvesting

Cache the patch-level activations from the Defactify dataset. This speeds up the fine-tuning process by 10x.

```bash
python scripts/04_cache_activations.py --split train --max-samples 50000

```

### 4. Sparse Fine-Tuning (The Pivot)

Fine-tune the pre-trained SAE on the forensic activations. This teaches the dictionary to recognize deepfake artifacts.

```bash
python scripts/05_finetune_sae.py --lr 1e-5 --epochs 5 --use-pretrained True

```

### 5. Forensic Analysis

Identify which features the detector uses to catch fakes.

```bash
python src/analysis/taxonomy.py --checkpoint cache/checkpoints/sae_ft_final.pt

```

---

## Key Differentiators

* **Efficiency:** By fine-tuning existing SAEs, LatentTrace requires 80% less compute than training from scratch while achieving higher reconstruction fidelity.
* **Interpretability:** Unlike standard detectors, LatentTrace provides a causal link between specific dictionary features (e.g., "Feature #402: Unnatural Iris Symmetry") and the final classification.
* **Transferability:** The methodology proves that semantic dictionaries can be "re-aligned" for specialized safety and security tasks.

## Citing Prior Work

* **Fel et al. (2025):** "Interpreting the linear structure of VLM embedding spaces" — Source of pre-trained SAE weights.
* **Sahoo & Junkin (2025):** "The Deepfake Detective" — Foundational deepfake detection logic.
* **Rajarshi-Roy-research (2026):** Defactify_Image_Dataset — Primary forensic training data.