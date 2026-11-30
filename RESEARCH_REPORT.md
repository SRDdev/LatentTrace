# LatentTrace Research Report: Mechanistic Interpretability of Real vs. AI-Generated Images in SigLIP 2

## Executive Summary

Over this session, we transformed **LatentTrace** from a text-only prototype into an end-to-end **Vision Mechanistic Interpretability framework** on frozen **SigLIP v2 (`google/siglip2-base-patch16-224`)**. Across **4 major experimental stages**—spanning Sparse Autoencoders (SAEs), 2,000-image controlled stress tests, interactive patch-level neuron atlases, 4 minimal-pair edits, and 3,252 `FragFake` (`Gemini-IG`) images—we established two core scientific findings:

1. **SigLIP 2 contains native, training-free forensic neurons** across multiple layers (`L2`–`L10`) that separate Real photos from AI-generated images at **`0.85–0.94` AUROC** without training a dense classifier.
2. **Whole-image AI generation vs. localized AI editing activate different depths:**
   - **Full-image generation** (DALL-E 3, Midjourney v6, SDXL) concentrates in **late layers (`L7–L10`)**, often parked in **1–2 global "register/sink" border patches**.
   - **Localized object edits** (`FragFake` `Gemini-IG` additions & minimal-pair inpainting) concentrate in **early-to-mid layers (`L2–L7`)**, firing directly on the edited patches.

---

## 1. Infrastructure Built & Verified

* **Core Package (`latenttrace/`):**
  * [data.py](file:///c:/Users/ASUS/Desktop/Shreyas/LatentTrace/latenttrace/data.py), [models.py](file:///c:/Users/ASUS/Desktop/Shreyas/LatentTrace/latenttrace/models.py), [harvest.py](file:///c:/Users/ASUS/Desktop/Shreyas/LatentTrace/latenttrace/harvest.py): Frozen SigLIP v2 patch harvesting (`14 × 14 = 196` patches/image) with `fp16` disk sharding and pixel-level FFT/Laplacian descriptors.
  * [sae.py](file:///c:/Users/ASUS/Desktop/Shreyas/LatentTrace/latenttrace/sae.py), [superposition.py](file:///c:/Users/ASUS/Desktop/Shreyas/LatentTrace/latenttrace/superposition.py), [analysis.py](file:///c:/Users/ASUS/Desktop/Shreyas/LatentTrace/latenttrace/analysis.py), [viz.py](file:///c:/Users/ASUS/Desktop/Shreyas/LatentTrace/latenttrace/viz.py): `BatchTopKSAE` with Sparse Transfer Learning, neuron polysemanticity decomposition, causal ablation curves, and patch heatmap cards.
  * [layer_explorer.py](file:///c:/Users/ASUS/Desktop/Shreyas/LatentTrace/latenttrace/layer_explorer.py): All-layer (`L0..L11`) residual & native `MLP` (`GELUTanh`, `3,072` neurons/layer) hooks, 2,000-image bucketed stress test, `FragFake` paired benchmark, and the resumable 96,000-image `harvest_defactify_all_neurons` sharded exporter.
  * [atlas_app.py](file:///c:/Users/ASUS/Desktop/Shreyas/LatentTrace/latenttrace/atlas_app.py): 4-tab Interactive Gradio + Plotly Neuron Activation Atlas (`Full Neuron Atlas`, `Patch Spatial Inspector`, `Image A vs B Comparison`, `Preloaded 8 Neurons & Custom Uploads`).
* **Colab Notebooks (`notebooks/`):**
  * `01_colab_latenttrace_pipeline.ipynb`, `02_feature_and_superposition_explorer.ipynb`, `03_dog_layers_activation_explorer.ipynb`.

---

## 2. Key Experimental Results

### Stage A — Sparse Transfer Learning (`BatchTopKSAE`, 3,000 Defactify Images)
Seeding a `768 → 3,072` (`TopK = 32`) `BatchTopKSAE` on COCO-Real patches and fine-tuning on Real + 5 AI generators (`sd_2_1`, `sdxl`, `sd_3`, `dalle_3`, `midjourney_v6`):
* **SAE Reconstruction:** `eval R² = 0.8206`, `L0 = 32.70`, **`0.00%` dead features**.
* **Binary Veracity (`Label_A`):** **`96.8%` Accuracy | `0.995` AUROC**.
* **6-Way Generator Attribution (`Label_B`):** **`88.8%` Accuracy | `0.830` Macro-F1** (`Real`: `97.2%` F1, `DALL-E 3`: `97.4%` F1, `Midjourney v6`: `86.6%` F1).
* **Superposition Disentanglement:** `713 / 768` raw SigLIP 2 neurons were polysemantic (`mean PR = 26.7`). Untangling raised **best single-unit AUROC from `0.706` (raw neuron) $\rightarrow$ `0.967` (SAE latent)**.

### Stage B — 2,000-Image Controlled Stress Test (Native Neurons Only)
Testing the initial 4 dog-discovered neurons (`L6 #1875`, `L7 #441`, `L8 #467`, `L9 #2077`) on **2,000 images (`1,000 Real + 1,000 AI`)** split into `animals_dogs`, `unrelated_everyday`, and `irregular_trap`:
* **4-Neuron Probe:** **`86.8%` Accuracy | `0.936` AUROC** overall (`0.966` AUROC on `animals_dogs`; **`0.930` AUROC on `unrelated_everyday`**—proving they are *not* dog-only).
* **Failure Gallery Insight:** Real photos with **sharp subjects on smooth bokeh or flat sky/wall backgrounds** caused `13.3%` false positives on unrelated scenes (because `L9 #2077` associates smooth backgrounds with `DALL-E 3` / `Midjourney v6`), while hazy/grainy `SD 3` images (`70.5%` acc) slipped past.
* **Full 36,864-Neuron Subject-Invariant Scan:** Discovered stronger universal neurons working equally on animals and non-animals:
  * **`L5 #1493`** (`higher_on_real`): `0.914` AUROC (`0.890` animals, `0.921` unrelated)
  * **`L7 #1077`** (`higher_on_ai`): `0.913` AUROC (`0.916` animals, `0.913` unrelated)
  * **`L10 #275`** (`higher_on_real`): `0.909` AUROC (`0.930` animals, `0.905` unrelated)
  * **`L10 #2323`** (`higher_on_ai`): `0.859` AUROC (`0.852` animals, `0.862` unrelated)

### Stage C — Interactive Atlas & 4 Minimal-Pair Edits (`Results 1–4`)
Inspecting exact `(12, 196, 3072)` patch maps on 4 controlled minimal pairs (`Dining Pasta→Indian`, `Selfie Polo→Suit`, `Golden→Shepherd`, `Galleon→Cruise`):
1. **Why Averaging (`mean`) Fails:** In `L5 #2663` (German Shepherd vs. Golden Retriever), the neuron spiked to `0.921` on **4 ear patches** while staying `-0.10` on the other 192 patches—`mean` pooling drowned the signal out completely.
2. **Global Register / Sink Patches:** High-AUROC forensic neurons (`L7 #1077`, `L9 #2077`, `L10 #275`, `L10 #300`) often fire on **only 1–2 border patches**, acting as global summary registers for SigLIP 2 (which lacks a `[CLS]` token). Meanwhile, `L9 #1038` (`~1,470` activation) is a pure structural ViT register (`AUROC = 0.505`).
3. **Edit-Sensitive Neurons (4/4 Consistent Across All 4 Minimal Pairs):**
   * *Higher on AI (4/4):* `L11 #2715`, `L11 #2357`, `L9 #1697`, `L4 #1167`, `L0 #1339` (firing directly on edited food/suit/dog patches).
   * *Higher on Real (4/4):* `L10 #300`, `L11 #1054`, `L0 #2702` (and clean Real-only switches `L8 #1797`, `L9 #2465`).

### Stage D — `FragFake` (`Gemini-IG` Localized Additions, 3,252 Images)
* Due to the `3,204` original vs. `48` `addition` imbalance, `AUROC` is the true metric: `orig_4 = 0.705`, `new_8 = 0.824`, `univ_4 = 0.870`, **`combined_16 = 0.890` AUROC**.
* **Early-to-Mid Layer Specialization (`L2–L7`):** All 15 neurons with `AUROC >= 0.80` on `FragFake` sit in `L2–L7` (`L5 #1102`: `0.862`, `L3 #1152`: `0.847`, `L6 #203`: `0.845`, `L2 #2707`: `0.822`), including clean on/off switches **`L7 #2420`** (`71.8%` Real $\rightarrow$ `15.7%` AI, `0.818` AUROC) and **`L7 #588`** (`14.7%` Real $\rightarrow$ `54.4%` AI, `0.700` AUROC).

---

## 3. Next Steps
Once your full **96,000-image `Defactify` sharded harvest** (`(N, 12, 3072)` `fp16` shards) finishes in Colab:
1. Compute the **96k-scale universal neuron ranking** across `validation` (9k) and `test` (45k) to separate true forensic neurons from style/bokeh shortcuts.
2. Train a **lightweight cross-layer sparse rule / SAE** specifically on **`L3`, `L5`, `L7`, and `L10`** (combining early-layer edit sensitivity with late-layer generation signatures).
