# LatentTrace: Mechanistic Interpretability on AI-Generated Images

LatentTrace is a research framework designed to peel back the "black box" of deepfake detection. By applying Sparse Autoencoders (SAEs) to the internal representations of SigLIP v2, we move beyond simple binary classification toward a granular, feature-based understanding of forensic signals.

## Core Concepts and Logic

The research pipeline begins with the ingestion of the Defactify dataset through a specialized loader that preserves the spatial integrity of the image. Rather than extracting a single global vector, we harvest unpooled patch-level embeddings from the residual stream of a frozen SigLIP v2 backbone. This ensures that local forensic artifacts—such as checkerboard patterns or frequency anomalies—are preserved before they are averaged out by global pooling. These dense activations are cached to disk to allow for high-velocity experimentation without re-running the heavy vision transformer.

Once harvested, we train a detector head on these local features to establish a performance ceiling for forensic classification. We then introduce a Sparse Autoencoder (SAE) as an interpretability bridge. The SAE projects the dense activations into a much higher-dimensional, sparse latent space using a Top-K activation function. The logic dictates that if the SAE successfully disentangles the model's "thoughts," a small number of sparse features should be sufficient to reconstruct the original signal.

To verify the scientific validity of these features, we perform two faithfulness checks. First, we replace the model's original activations with the SAE-reconstructed versions and pass them into the pre-trained detector; a successful "Latent Trace" means detection accuracy remains stable. Second, we perform a cross-modal alignment check by passing the reconstructed activations through the remaining layers of SigLIP to ensure they still map correctly to the original descriptive text captions. This dual-validation ensures that the features we isolate are both forensically relevant and semantically meaningful.

---

## Project Structure

```text
latent_trace/
├── configs/
│   └── default.yaml          # Hyperparameters (K-sparsity, expansion, LR)
├── src/
│   ├── data/
│   │   └── defactify.py      # M1: Patch-aware loader for Defactify dataset
│   ├── models/
│   │   ├── backbone.py       # M2: SigLIP v2 with internal activation hooks
│   │   ├── heads.py          # M3: Binary DetectorHead (Global vs. Patch-level)
│   │   └── sae.py            # M5: Top-K SAE with dead-feature revival
│   ├── training/
│   │   ├── baseline.py       # Training logic for the forensic classifier
│   │   ├── harvest.py        # M4: Activation caching engine
│   │   └── sae_trainer.py    # SAE optimization & Faithfulness evaluation
│   ├── analysis/
│   │   ├── intervention.py   # M7: Feature steering and ablation studies
│   │   └── cross_modal.py    # M8: Text-alignment verification experiments
│   └── utils/
│       └── metrics.py        # R², L0 sparsity, and AUC-ROC diagnostics
├── scripts/
│   ├── 03_train_detector.py  # Train the forensic head on patch features
│   ├── 04_cache_layers.py    # Extract internal activations to disk
│   └── 05_train_sae.py       # Optimize the interpretability model
└── tests/                    # Pipeline validation suite

```

## Installation Guide

Clone the Repository: Begin by cloning the LatentTrace repository to your local machine:

```bash
git clone https://github.com/SRDdev/LatentTrace.git
cd LatentTrace

```

Install Dependencies: Make sure Python 3.9+ is installed, and then install the required packages:

```bash
pip install -r requirements.txt

```

## Contact

If you have any questions or need assistance regarding the mechanistic interpretability pipeline, feel free to reach out and open an issue.