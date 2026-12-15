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

## 3. Run 2: FragFake Gemini-IG (300 Matched `(ORIGINAL, LOCAL_EDIT)` Pairs)

**Dataset:** `Vincent-HKUSTGZ/FragFake` (`Image/original` + `Image/Gemini-IG`), 300 pairs (`168` replacement, `132` addition).  
**Model:** `google/siglip2-base-patch16-224` (frozen, `mlp_act` + `residual`, `float16`).

### A. Watermark Shortcut Eliminated & Depth Shift
- The DALL-E 2 bottom-right corner hotspot from Run 1 is **completely gone** in `summary_mlp_act.png` and `summary_residual.png`; Layer 11 patch L2 differences now concentrate naturally across the center/lower-center of scenes.
- Top `mlp_act` neurons shift earlier to **Layers 1–5** (e.g., `L3:N1687` $d=-1.89$, `98.0%` consistency; `L3:N902` $d=-1.89$, `95.7%` consistency; `L5:N2420` $d=+1.78$, `96.3%` consistency; `L2:N1156` $d=+1.66$, `97.7%` consistency across all 300 pairs).
- Persistent residual-stream dimensions (`N555` across L2–L9, `93%–96%` consistency; `N148` across L2–L6, `90%–93%` consistency) track the edit across network depth.
- **Resolution note:** `0 / 300` pairs share identical native dimensions (`original` ~`640x480`/`640x427` vs. `Gemini-IG` ~`1024x766`/`1024x682`), because Gemini re-renders the full canvas at ~1024px.

### B. Raw `.npz` Deep-Dive: True Positive-Firing Real vs. Fake Neurons (19 Pairs + `pair_0001` Spatial Split)
Inspecting raw `mlp_act` tensors (`(12, 196, 3072)`) revealed that `GELUTanh` produces a negative "off" tail (`[-0.17, 0]`), which caused some inactive neurons (`max = 0.00`) to rank highly when unfiltered. Filtering for **genuinely positive-firing (`> 0`) neurons** on `pair_0000`–`pair_0022` (`19` pairs) and cross-checking against Run 1 (`DALL-E 2`, `SD 1.5`) identified:
- **Fake-Image Neurons** (higher on AI-edited images across Gemini, DALL-E 2, and SD 1.5): `L3:N1937` (`0.119 -> 0.176`, `100%` of 19 pairs), `L6:N2290` (`0.077 -> 0.119`, `94.7%`), `L5:N982` (`0.049 -> 0.076`, `100%`), `L3:N537` (localized spot-spike, `0.295 -> 0.490` on top-10 patches), `L9:N2071` (`0.021 -> 0.041`).
- **Real-Image Neurons** (fire on real camera photos, drop on AI): `L5:N2485` (`0.399 -> 0.298`, drops in `95.7%` of all 300 pairs), `L2:N1576` (`0.182 -> 0.134`, `100%` of 19 pairs), `L3:N902` (`1.395 -> 1.054`, drops in `95.7%` of all 300 pairs), `L6:N61` (`0.075 -> 0.032`).
- **Edited-Object vs. Untouched-Background (`pair_0001`):** At Layer 0, patch L2 divergence is **`9.70x` higher** on the edited object (`31.19`) than on the untouched background (`3.22`), and Real-Image neurons collapse by **64%–78%** right on the edited object (`L5:N2485`: `0.255 -> 0.093`; `L2:N1576`: `0.068 -> 0.015`), while still shifting modestly on the untouched background (`L5:N2485`: `0.255 -> 0.181`) due to full-canvas Gemini re-rendering.

## 4. Controls & Frozen-Probe Causal Patching (300 FragFake Gemini-IG Pairs)

### A. Clean Signal Decomposition (`size_matched` vs. `paste_back`)
- **`size_matched` (exact `(W, H)` resolution matched):** Frozen 5-fold linear probe ROC-AUC = **`0.8162`** (`logit = 2.589`, `final L2 = 29.95`).
- **`paste_back` (100% untouched original background pixels + edited object only):** Frozen 5-fold linear probe ROC-AUC = **`0.6665`** (`logit = 1.177`, `final L2 = 27.09`).
- **Interpretation:** Roughly half the gap (`0.6665 -> 0.8162`) stems from Gemini's full-canvas re-rendering, while **`0.6665`** comes purely from the localized fake object.

### B. Coarse-to-Fine Layer MLP Patching (`ORIGINAL -> LOCAL_EDIT`, Frozen Probe)
- **Layer 0** is the primary causal bottleneck (`size_matched`: AUC drops `0.8162 -> 0.6331`, edit logit drops `-3.348`, **`46.9%`** of fakes flip to Real; `paste_back`: **`22.8%`** flip).
- **Layer 11** is the second bottleneck (`size_matched`: **`13.3%`** flip; `paste_back`: **`13.9%`** flip).

### C. Top-$k$ Positive `ReLU(act)` Neuron Patching Dose-Response (`size_matched`)
- Top 5 `ReLU(act)` neurons on `size_matched`: `L3:N278`, `L3:N1191`, `L3:N902`, `L3:N1767`, `L5:N2485`.
- Transplanting `ORIGINAL -> LOCAL_EDIT` values produces a monotonic causal drop while random-$k$ neurons stay at `~0.000`:
  - `k = 10`: AUC drop **`-0.0113`** (rand `-0.0001`), flip **`4.0%`**
  - `k = 50`: AUC drop **`-0.0234`** (rand `-0.0001`), flip **`5.3%`**
  - `k = 150`: AUC drop **`-0.0239`** (rand `+0.0039`), flip **`6.2%`**
  - `k = 300`: AUC drop **`-0.0379`** (rand `+0.0017`), flip **`12.4%`**

### D. Causal Attention-Head Patching (`paste_back`)
- Patching the 5 diffuser heads (`L11:H2, L11:H0, L11:H7, L11:H4, L2:H8`) reduces untouched-background L2 spillover by **`0.485`** (`23.605 -> 23.120`), **`1.65x`** larger than 5 random heads (`0.294`).

---

## Run 5: Mentor Feedback Suite (`dbe58da`, Cross-Fitted Patching, Cross-Editor Generalization & Nuisance Controls)

To eliminate cell-selection leakage, test spatial specificity, and verify generalization across unseen editors and non-AI image perturbations, we ran the full 4-part Mentor Suite on T4 GPU with 5-fold scene-grouped splits and 500-sample scene-bootstrapped 95% confidence intervals.

### 1. Cross-Fitted Edited-Region Causal Patching (`tightened-patching`, 300 pairs)

| Control | Clean OOF AUC (95% CI) | Fold Top-50 Jaccard | $k$ | Target Edit LogitDrop | Sham BG LogitDrop | Norm-Matched Rand | Excess vs. Rand (95% CI) | Held-Out Loc AUROC (IoU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`paste_back`** | `0.6658` (`0.6407..0.6906`) | `0.796` | `10` | `+0.035` | `+0.015` | `-0.009` | **`+0.044`** (`+0.028..+0.061`) | `0.864` (`0.575`) |
| **`paste_back`** | `0.6658` (`0.6407..0.6906`) | `0.796` | `50` | `-0.034` | `+0.008` | `-0.087` | **`+0.053`** (`+0.007..+0.094`) | `0.909` (`0.644`) |
| **`paste_back`** | `0.6658` (`0.6407..0.6906`) | `0.796` | `150` | `-0.122` | `+0.015` | `-0.188` | `+0.067` (`-0.008..+0.139`) | `0.938` (`0.713`) |
| **`paste_back`** | `0.6658` (`0.6407..0.6906`) | `0.796` | `300` | `-0.534` | `-0.026` | `-0.331` | `-0.203` (`-0.313..-0.096`) | **`0.948`** (`0.735`) |
| **`size_matched`** | `0.8162` (`0.7917..0.8448`) | `0.809` | `50` | `+0.147` | `+0.232` | `-0.140` | **`+0.287`** (`+0.220..+0.353`) | `0.804` (`0.473`) |
| **`size_matched`** | `0.8162` (`0.7917..0.8448`) | `0.809` | `150` | `+0.209` | `+0.242` | `-0.239` | **`+0.448`** (`+0.348..+0.532`) | `0.842` (`0.546`) |
| **`size_matched`** | `0.8162` (`0.7917..0.8448`) | `0.809` | `300` | `+0.386` | `+0.327` | `-0.273` | **`+0.660`** (`+0.534..+0.773`) | **`0.855`** (`0.586`) |

### 2. Scene-Split Cross-Editor Generalization (`Gemini-IG` $\to$ Held-Out `Flux` & `UltraEdit`, 150 Disjoint Scenes, 300 Pairs)

Probes and top-$k$ `ReLU` cells were trained/selected **strictly on `Gemini-IG` (`train_scenes`)** and evaluated zero-shot on **disjoint `test_scenes`** from unseen editors (`paste_back` control):

- **`Gemini-IG` $\to$ Held-Out `Flux`:**
  - SigLIP 2 Zero-Shot Probe AUC: **`0.6606`** (`0.6357..0.6862`) vs. 24-D Forensics Detector Baseline: `0.6379` (`0.6183..0.6626`).
  - Sparse $k=150$ `Gemini-IG` Cells Only: **`AUC = 0.6659`**, Zero-Shot Localization **`AUROC = 0.946`**.
- **`Gemini-IG` $\to$ Held-Out `UltraEdit`:**
  - SigLIP 2 Zero-Shot Probe AUC: **`0.6990`** (`0.6691..0.7332`) vs. 24-D Forensics Detector Baseline: `0.8224` (`0.7871..0.8561`).
  - Sparse $k=150$ `Gemini-IG` Cells Only: **`AUC = 0.8715`** (outperforming both the full 768-D probe and the forensics baseline), Zero-Shot Localization **`AUROC = 0.923`**, and Cross-Editor Patching LogitDrop = **`+0.119`** (vs. Sham BG `-0.016`, Norm-Matched Random `-0.112`).

### 3. Low-Level Non-AI Nuisance Controls (`jpeg_q75`, `gaussian_blur`, `bicubic_resize`)

- **`jpeg_q75`:** Shifts the probe logit by only **`+0.021`** (`Flux` scenes) / **`+0.018`** (`UltraEdit` scenes) compared to **`+3.180` / `+4.037`** for AI edits (**< 0.7%** of the AI edit shift).
- **`gaussian_blur` & `bicubic_resize`:** Shift the probe logit by **`+0.345` to `+0.460`** (~**11%** of the AI edit shift), confirming small sensitivity to blur/resizing relative to generative manipulation.

### 4. Downstream PaliGemma VLM Intervention & $n$-Fold Steering (`google/paligemma2-3b-pt-224`, 300 `paste_back` pairs)

Prompt: `"<image> Has this image been edited or manipulated? Answer yes or no."` (`27` vision layers, `4,304` MLP neurons/layer).

- **Zero-Shot Baseline:** Clean `"Yes"` rate is **`19.7%`** on `ORIGINAL` (mean log-odds `-0.305`) vs. **`19.0%`** on `LOCAL_EDIT` (mean log-odds `-0.293`), showing no zero-shot separation at the language head.
- **Edited-Region Patching (`k = 50, 150, 300`):** No cell-specific causal drop (`k=300` `Yes`-to-`No` flip = `8.8%` vs. `9.6%` norm-matched random; `Excess = -0.016`, 95% CI `[-0.025, -0.005]`).
- **$n$-Fold Steering Amplification (`k = 300`, `alpha = 2.0, 5.0, 10.0`):**
  - `alpha = 2.0`: `"Yes"` rate `22.7%` vs. `21.0%` random (`Excess = +0.002`, CI `[-0.011, +0.022]`).
  - `alpha = 5.0`: `"Yes"` rate `26.3%` vs. `27.3%` random (`Excess = +0.003`, CI `[+0.011, +0.115]` for target vs. `+0.062` random — generic norm effect, not cell-specific).
  - `alpha = 10.0`: `"Yes"` rate `16.0%` vs. `31.7%` random (`LogOddsShift = -0.100`).
- **Conclusion:** Cleanly establishes an **Encoder-vs-VLM Readout Gap**: frozen vision encoders encode localized edits internally, but a zero-shot pretrained VLM (`-pt-`) does not read out that forensic signal without task-specific fine-tuning or probing.
