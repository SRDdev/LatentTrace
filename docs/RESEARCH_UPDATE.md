# Research Update: 299-Triplet SigLIP 2 Raw-Activation Study (Run 1 — MagicBrush + SD1.5)

**Branch:** `research/raw-activation-triplet-pipeline` (commit `24bb807`)  
**Model:** `google/siglip2-base-patch16-224` (`12` layers, `hidden=768`, `intermediate=3072`, `196` patches = `14x14`, `has_cls_token=False`, frozen `trainable_params=0`)  
**Dataset:** 299 clean triplets (`897` images) from `MagicBrush` (`ORIGINAL` 500x500, `LOCAL_EDIT` 1024x1024) + `stable-diffusion-v1-5` (`FULL_GENERATION` 512x512), after excluding `triplet_0164` due to an exact SHA-256 duplicate in `full_generation.png` (`e9c4a470ad90`).

---

## 1. Key Findings from Run 1

### A. Global vs. Localized Representation Divergence (`mlp_act` & `residual`)
- **`FULL_GENERATION vs ORIGINAL`:** Diverges strongly from Layer 0 (`L2 = 25.55` in `mlp_act`, `12.70` in `residual`) and grows to `64.83` (`mlp_act`) / `57.36` (`residual`) at Layer 11, with low patch cosine similarity (`0.13`–`0.38` in `mlp_act`).
- **`LOCAL_EDIT vs ORIGINAL`:** Stays close in early-to-mid layers (`L2 = 3.01`–`4.16` in `mlp_act` L1–L7; `residual` cosine similarity `0.9605` at L0 $\rightarrow$ `0.8288` at L11), then rises sharply in late layers (`L2 = 28.77` at L11).

### B. Spatial Spread Across Depth
- Normalized spatial entropy (`mlp_act`):
  - `LOCAL_EDIT vs ORIGINAL` starts concentrated at Layer 0 (`0.839`) and diffuses steadily to `0.965` at Layer 11.
  - `FULL_GENERATION vs ORIGINAL` is near-uniform from Layer 0 (`0.990`) through Layer 11 (`0.995`).

### C. High-Consistency Neurons & Baselines
- In `mlp_act` (`LOCAL_EDIT vs ORIGINAL`), early/mid layers show broad small shifts (`1,431`–`1,891` BH-FDR significant neurons in L0–L5), followed by a sharp bottleneck in L8–L10 (`142`–`223` neurons) and a rebound at L11 (`1,189`).
- Top neurons show extreme directional consistency across 299 triplets:
  - `L10:N2785`: Cohen's $d = +2.567$, consistency $= 0.983$, $q = 8.03 \times 10^{-129}$ (flips to $d = -2.533$ in `FULL_GENERATION vs LOCAL_EDIT`).
  - `L10:N360`: Cohen's $d = +2.534$, consistency $= 0.983$, $q = 1.17 \times 10^{-127}$.
  - `L1:N403`: consistency $= 0.997$ (298 / 299 triplets).
- 5-fold triplet-grouped CV linear probe ROC-AUC (`ORIGINAL vs LOCAL_EDIT`): **`0.9642`** (`mlp_act` L7) and **`0.9868`** (`residual` L11); best single-neuron AUC (`mlp_act`) reaches **`0.9888`** at L10.

---

## 2. Critical Discovery: Dataset Shortcuts Caught by Spatial Heatmaps
Inspection of `spatial_localization_mlp_act.png` (Layer 11 mean patch L2 heatmap) revealed a bright hotspot (`60+`) in the **bottom-right corner (row 13, columns 11–13)** across all 299 triplets:
1. **DALL-E 2 Watermark:** MagicBrush `LOCAL_EDIT` images were generated with DALL-E 2 and contain the 5-color rainbow watermark in the bottom-right corner.
2. **Resolution Mismatch:** `ORIGINAL` (`500x500`) vs. `LOCAL_EDIT` (`1024x1024`) vs. `FULL_GENERATION` (`512x512`) introduces systematic resizing/sharpness differences before `224x224` preprocessing.

---

## 3. Next Step: Move Away from DALL-E 2 to Realistic Gemini / GPT Edits
To isolate **true localized AI-edit representations** without DALL-E 2 watermark or resolution shortcuts:
1. Switch to a realistic **Gemini / GPT** localized-edit dataset (e.g., `Vincent-HKUSTGZ/FragFake` `Image/Gemini-IG` + `Image/original`, or a GPT-Image-1 edit dataset) paired with an independent `FULL_GENERATION` condition.
2. Standardize image resolution before encoding and include ground-truth edit masks (`mask.png`) to measure the **Inside/Outside Edit-Region L2 Ratio** across all 12 layers.
