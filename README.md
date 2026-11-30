# LatentTrace: Mechanistic Interpretability for AI-Generated Images

> **Active Branch (`research/raw-activation-triplet-pipeline`):**  
> This branch introduces the **300-Triplet SigLIP 2 Raw-Activation Pipeline** (`latenttrace/triplets/`, `run_triplet_pipeline.py`) for studying localized AI image edits (`ORIGINAL` vs `LOCAL_EDIT` vs `FULL_GENERATION`) using raw patch-level activations only (strictly isolated from SAE dependencies).  
> - **Audit & Design:** [`docs/AUDIT_AND_DESIGN.md`](docs/AUDIT_AND_DESIGN.md)  
> - **Methodology:** [`docs/TRIPLET_METHODOLOGY.md`](docs/TRIPLET_METHODOLOGY.md)  
> - **Dataset & Reproduction Guide:** [`docs/DATASET_AND_REPRODUCTION.md`](docs/DATASET_AND_REPRODUCTION.md)  
> - **Results Template:** [`docs/RESULTS_TEMPLATE.md`](docs/RESULTS_TEMPLATE.md)  
>
> Quick start:
> ```bash
> python run_triplet_pipeline.py validate-dataset --dataset-root data/triplets_300 --expected-triplets 300 --verify-no-sae
> python run_triplet_pipeline.py run-all --config configs/triplets/siglip2_300triplets.json --verify-no-sae
> ```

---

## Legacy / `master` Overview: Vision SAE & Colab Pipeline

**LatentTrace** is a mechanistic interpretability research framework for deepfake and AI-generated image forensics. Using **BatchTopK Sparse Autoencoders (SAEs)** and **Sparse Transfer Learning** on frozen **SigLIP v2** vision representations, LatentTrace disentangles polysemantic backbone neurons into interpretable semantic concepts, repurposed forensic features, and generator-specific signatures across **Defactify** (`real_coco`, `sd_2_1`, `sdxl`, `sd_3`, `dalle_3`, `midjourney_v6`).

---

## Workflow: Colab GPU Execution $\rightarrow$ Local Superposition Analysis

1. **Run Heavy GPU Pipeline on Google Colab:** Open [notebooks/01_colab_latenttrace_pipeline.ipynb](notebooks/01_colab_latenttrace_pipeline.ipynb) to stream `Rajarshi-Roy-research/Defactify_Image_Dataset`, harvest unpooled $14 \times 14$ SigLIP v2 patch activations, run Sparse Transfer Learning (COCO-Real seed $\rightarrow$ forensic fine-tuning), train binary (`Label_A`) & 6-way generator (`Label_B`) probes, and export a compact `<run_id>_bundle.zip`.
2. **Analyze Superposition & Circuits Locally:** Drop `<run_id>_bundle.zip` into `outputs/` and inspect neuron-to-latent decompositions, caption PMI, patch FFT/sharpness profiles, causal Flip-Rate curves, and $14 \times 14$ spatial heatmap cards via `python -m latenttrace.inspect_bundle`.

---

## Project Structure

```text
LatentTrace/
├── configs/
│   ├── base.json                               # Shared runtime, probe, analysis & output defaults
│   ├── registry.json                           # Named experiments & sweeps
│   ├── datasets/
│   │   ├── defactify_hf.json                   # Streaming stratified Defactify loader
│   │   └── synthetic_forensic.json             # Offline synthetic patch-artifact testbed
│   ├── models/
│   │   ├── siglip2_base.json                   # google/siglip2-base-patch16-224 (Layer 9 patches)
│   │   └── tiny_siglip.json                    # Offline tiny SigLIP for fast smoke tests
│   ├── sae/batch_topk_3072.json                # 4x overcomplete BatchTopK SAE (768 -> 3072, K=32)
│   ├── experiments/
│   │   ├── defactify_smoke.json                # Fast offline end-to-end smoke run
│   │   ├── defactify_siglip2_transfer.json     # Sparse Transfer Learning flagship run
│   │   └── defactify_siglip2_scratch.json      # Scratch BatchTopK SAE baseline
│   └── sweeps/transfer_vs_scratch_sweep.json   # Frozen-Semantic vs Scratch vs Sparse-Transfer
├── latenttrace/
│   ├── data.py                                 # Defactify streaming, local folder & synthetic loaders
│   ├── models.py                               # Frozen SigLIP v2 & tiny local vision wrapper
│   ├── harvest.py                              # fp16 sharded patch harvesting + pixel FFT/edge stats
│   ├── sae.py                                  # BatchTopKSAE, AuxK, checkpoint transfer & drift
│   ├── superposition.py                        # Neuron PR, semantic-forensic mixing, circuits, raw-vs-SAE
│   ├── analysis.py                             # Multi-task probes, taxonomy, dossiers & causal ablation
│   ├── viz.py                                  # Patch heatmap cards & diagnostic plots
│   ├── bundle.py                               # Compact Colab bundle exporter (<run_id>_bundle.zip)
│   ├── inspect_bundle.py                       # Local CLI for post-Colab bundle querying
│   └── runner.py                               # Config-driven experiment & sweep runner
├── notebooks/
│   ├── 01_colab_latenttrace_pipeline.ipynb     # End-to-end Colab GPU training & bundle export
│   └── 02_feature_and_superposition_explorer.ipynb
├── tests/                                      # Pytest verification suite
├── requirements.txt
└── run_experiment.py
```

---

## Quickstart

### 1. Local Setup & Verification
```bash
pip install -r requirements.txt
pytest tests/ -v
python run_experiment.py --experiment defactify_smoke
```

### 2. Running on Colab / GPU
```bash
python run_experiment.py --experiment defactify_siglip2_transfer
# Or run the 3-way comparison sweep:
python run_experiment.py --experiment transfer_vs_scratch_sweep
```

### 3. Inspecting an Exported Bundle
```bash
python -m latenttrace.inspect_bundle outputs/<run_id>_bundle.zip --summary --superposition --circuits
python -m latenttrace.inspect_bundle outputs/<run_id>_bundle.zip --neuron 42
python -m latenttrace.inspect_bundle outputs/<run_id>_bundle.zip --generator midjourney_v6
```
