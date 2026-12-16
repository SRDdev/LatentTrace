# Methodology: SigLIP 2 Raw-Activation Triplet Study

## 1. Scientific Motivation
We study how localized AI image edits (`LOCAL_EDIT`) perturb internal neural representations in a frozen **SigLIP 2** vision encoder (`google/siglip2-base-patch16-224`) compared to:
1. The unedited source image (`ORIGINAL`) — isolating edit-induced neural changes while controlling for scene content.
2. An independently generated full image (`FULL_GENERATION`) — separating localized edit artifacts from global generative synthesis.

This pipeline uses **raw activations only** (no Sparse Autoencoders, no causal steering, no neuron manipulation) as a discovery and characterization stage.

## 2. Hook Points & Tensor Layout
All architectural parameters (`num_layers`, `hidden_size`, `intermediate_size`, `image_size`, `patch_size`, `has_cls_token`) are verified dynamically from the loaded model config and a forward-pass token check.
- `mlp_act`: post-activation output of `encoder.layers[l].mlp.activation_fn`, shape `(L, P, D_mlp)`.
- `residual`: transformer block output of `encoder.layers[l]`, shape `(L, P, D_res)`.
- Spatial patch tokens (`P = 196 = 14 x 14` for `224x224` at `16x16` patch size) are preserved intact in per-triplet `.npz` files (`float16` by default) rather than prematurely averaged during extraction.

## 3. Paired Statistical Design
For each triplet $t \in \{1, \dots, N\}$ and comparison $(A, B) \in \{(\text{ORIGINAL}, \text{LOCAL\_EDIT}), (\text{ORIGINAL}, \text{FULL\_GENERATION}), (\text{LOCAL\_EDIT}, \text{FULL\_GENERATION})\}$:
- **Paired difference:** $\Delta_{t, l, d} = \frac{1}{P}\sum_{p=1}^{P}(B_{t,l,p,d} - A_{t,l,p,d})$
- **Paired effect size:** Cohen's $d = \bar{\Delta}_{l,d} / s_{\Delta, l, d}$
- **Multiple testing correction:** Benjamini-Hochberg FDR across all `(layer, neuron)` pairs per comparison.
- **Uncertainty:** Triplet-level bootstrap 95% confidence intervals (resampling triplets, not patches or images independently).
- **Directional consistency:** $\max(\Pr(\Delta > 0), \Pr(\Delta < 0))$ across triplets.
- **Spatial localization:** When edit masks or bounding boxes are present, patches are partitioned into inside-edit vs outside-edit sets to compute the layer-wise inside/outside L2 divergence ratio and normalized spatial entropy.


## Mask-Aware Neuron-Level Analysis

To determine whether individual neurons respond differently inside versus outside localized edit regions, the pipeline supports mask-conditioned neuron-level analysis (`latenttrace/triplets/mask_stats.py`) on `LOCAL_EDIT` vs `ORIGINAL`.

### Mask-to-Patch Mapping
- Image-space edit masks (binary or grayscale) are converted to `"L"`, resized to the SigLIP 2 patch grid `(H_p, W_p)` using bilinear interpolation, normalized to `[0, 1]`, and thresholded at `> 0.25`.
- Bounding boxes (`bbox_xyxy`) are mapped using patch centers in normalized `[0, 1]` coordinates.
- Every triplet is explicitly classified as `valid`, `missing`, `empty` (0 inside patches), `full_image` (0 outside patches), or `invalid`. Missing/empty/full-image/invalid masks are never silently treated as valid localization evidence; only `valid` triplets (with both inside and outside patches) are included in inside-vs-outside statistics, and all exclusions are recorded in the JSON summary.

### Mask-Conditioned Statistics & Testing Families
For each valid triplet $i$, layer $l$, and neuron $d$, we compute signed activation differences $\Delta_{i,l,p,d} = A^{\text{local\_edit}}_{i,l,p,d} - A^{\text{original}}_{i,l,p,d}$ (without ReLU or discarding negative responses):
- **Inside-mask**: $\Delta^{\text{in}}_{i,l,d} = \frac{1}{|M_i|} \sum_{p \in M_i} \Delta_{i,l,p,d}$
- **Outside-mask**: $\Delta^{\text{out}}_{i,l,d} = \frac{1}{|\bar{M}_i|} \sum_{p \notin M_i} \Delta_{i,l,p,d}$
- **Inside-minus-outside**: $\Delta^{\text{diff}}_{i,l,d} = \Delta^{\text{in}}_{i,l,d} - \Delta^{\text{out}}_{i,l,d}$

For each of the three testing families independently, we compute mean paired difference, sample standard deviation, Cohen's $d$, directional consistency, two-sided paired $t$-test $p$-values, **Benjamini-Hochberg FDR-adjusted $q$-values** (applied separately per family across all $L \times D$ tests), and **triplet-level bootstrap 95% confidence intervals** (resampling independent triplets, never individual patches). These statistics are correlational and do not establish causal necessity.
