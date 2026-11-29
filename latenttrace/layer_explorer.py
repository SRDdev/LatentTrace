from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from .data import DEFACTIFY_GENERATOR_NAMES, VisionSample, load_synthetic_forensic_samples
from .models import VisionBackboneWrapper


_DOG_PATTERN = re.compile(r"\b(dog|dogs|puppy|puppies|retriever|pug|beagle|husky|labrador|terrier)\b", re.IGNORECASE)


@dataclass
class MultiLayerTrace:
    """All-layer residual and native MLP activations for a batch of images."""

    images: List[Image.Image]
    labels_a: List[int]
    generators: List[str]
    captions: List[str]
    grid_hw: Tuple[int, int]
    residual: List[torch.Tensor]  # len = num_layers, each (N_imgs, N_patches, D_res)
    mlp: List[torch.Tensor]       # len = num_layers, each (N_imgs, N_patches, D_mlp)


def load_dog_samples(
    n_real: int = 12,
    n_fake: int = 12,
    seed: int = 42,
    custom_paths: Optional[Sequence[str | Path]] = None,
    allow_hf_download: bool = True,
) -> Tuple[List[VisionSample], str]:
    """Load Real COCO dog photos and AI-generated dog images from Defactify (or custom paths / offline fallback)."""
    if custom_paths:
        samples: List[VisionSample] = []
        for idx, p in enumerate(custom_paths):
            path = Path(p)
            img = Image.open(path).convert("RGB")
            samples.append(VisionSample(sample_id=idx, image=img, label_a=0, label_b=0, caption=path.stem, image_path=str(path)))
        return samples, "custom_paths"

    if allow_hf_download:
        try:
            from datasets import load_dataset

            ds = load_dataset("Rajarshi-Roy-research/Defactify_Image_Dataset", split="train", streaming=True)
            ds = ds.shuffle(seed=seed, buffer_size=4000)
            real_dogs: List[VisionSample] = []
            fake_dogs: List[VisionSample] = []

            for row in ds:
                cap = str(row.get("Caption") or "")
                if not _DOG_PATTERN.search(cap):
                    continue
                la = int(row["Label_A"])
                lb = int(row["Label_B"])
                if la == 0 and len(real_dogs) >= n_real:
                    continue
                if la == 1 and len(fake_dogs) >= n_fake:
                    continue
                img = row["Image"]
                if not isinstance(img, Image.Image):
                    img = Image.open(img)
                sample = VisionSample(
                    sample_id=len(real_dogs) + len(fake_dogs),
                    image=img.convert("RGB"),
                    label_a=la,
                    label_b=lb,
                    caption=cap,
                )
                if la == 0:
                    real_dogs.append(sample)
                else:
                    fake_dogs.append(sample)
                if len(real_dogs) >= n_real and len(fake_dogs) >= n_fake:
                    break

            combined = real_dogs + fake_dogs
            if combined:
                return combined, "hf:Rajarshi-Roy-research/Defactify_Image_Dataset (dogs)"
        except Exception as exc:
            print(f"[warn] HF dog streaming failed ({exc}); falling back to synthetic_forensic.")

    train_s, _, src = load_synthetic_forensic_samples(max_train_samples=n_real + n_fake, max_eval_samples=4, seed=seed)
    for s in train_s:
        s.caption = "synthetic dog test image"
    return train_s, src


@torch.no_grad()
def capture_all_layers(
    backbone: VisionBackboneWrapper,
    samples: Sequence[VisionSample],
    device: torch.device,
    batch_size: int = 8,
) -> MultiLayerTrace:
    """Run images through frozen SigLIP v2 and hook every layer's residual stream and native MLP neurons."""
    encoder_layers = backbone.vision_model.vision_model.encoder.layers if hasattr(backbone.vision_model, "vision_model") else backbone.vision_model.encoder.layers
    num_layers = len(encoder_layers)

    res_per_layer: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    mlp_per_layer: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    handles = []

    def _make_layer_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            res_per_layer[layer_idx].append(t.detach().float().cpu())
        return _hook

    def _make_mlp_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            mlp_per_layer[layer_idx].append(out.detach().float().cpu())
        return _hook

    for idx, layer in enumerate(encoder_layers):
        handles.append(layer.register_forward_hook(_make_layer_hook(idx)))
        handles.append(layer.mlp.activation_fn.register_forward_hook(_make_mlp_hook(idx)))

    model_dtype = next(backbone.vision_model.parameters()).dtype
    try:
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            inputs = backbone.processor(images=[s.image for s in batch], return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=device, dtype=model_dtype)
            backbone.vision_model(pixel_values=pixel_values)
    finally:
        for h in handles:
            h.remove()

    residual = [torch.cat(chunks, dim=0) for chunks in res_per_layer]
    mlp = [torch.cat(chunks, dim=0) for chunks in mlp_per_layer]
    n_patches = residual[0].size(1)
    side = int(math.isqrt(n_patches))
    grid_hw = (side, side) if side * side == n_patches else (1, n_patches)

    return MultiLayerTrace(
        images=[s.image for s in samples],
        labels_a=[int(s.label_a) for s in samples],
        generators=[DEFACTIFY_GENERATOR_NAMES[s.label_b] if s.label_b < len(DEFACTIFY_GENERATOR_NAMES) else str(s.label_b) for s in samples],
        captions=[s.caption for s in samples],
        grid_hw=grid_hw,
        residual=residual,
        mlp=mlp,
    )


def _overlay_patch_map(ax, img: Image.Image, patch_vals: np.ndarray, grid_hw: Tuple[int, int], cmap: str = "inferno") -> None:
    base = np.asarray(img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    ax.imshow(base)
    gh, gw = grid_hw
    if gh > 1 and gw > 1 and patch_vals.size == gh * gw:
        hm = Image.fromarray(patch_vals.reshape(gh, gw).astype(np.float32)).resize((224, 224), Image.Resampling.BILINEAR)
        hm_arr = np.asarray(hm, dtype=np.float32)
        vmax = float(hm_arr.max())
        vmin = float(hm_arr.min())
        if vmax > vmin:
            hm_arr = (hm_arr - vmin) / (vmax - vmin)
            ax.imshow(hm_arr, cmap=cmap, alpha=0.5, vmin=0.0, vmax=1.0)
    ax.axis("off")


def plot_layer_spatial_progression(
    trace: MultiLayerTrace,
    out_path: str | Path,
    max_images: int = 4,
) -> Path:
    """Plot spatial patch norm progression across all layers (L0 -> L11) for sample dog images."""
    n_imgs = min(max_images, len(trace.images))
    n_layers = len(trace.residual)
    fig, axes = plt.subplots(n_imgs, n_layers + 1, figsize=(1.6 * (n_layers + 1), 1.9 * n_imgs))
    axes = np.atleast_2d(axes)

    for r in range(n_imgs):
        axes[r, 0].imshow(trace.images[r].resize((224, 224)))
        axes[r, 0].set_title(f"{trace.generators[r]}", fontsize=8)
        axes[r, 0].axis("off")
        for l_idx in range(n_layers):
            norms = trace.mlp[l_idx][r].norm(dim=-1).numpy()
            _overlay_patch_map(axes[r, l_idx + 1], trace.images[r], norms, trace.grid_hw)
            if r == 0:
                axes[r, l_idx + 1].set_title(f"L{l_idx}", fontsize=8)

    fig.suptitle("Where SigLIP v2 Looks Across All Layers (MLP Patch Activation Norm: L0 -> L11)", fontsize=11)
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_layer_neuron_distributions(trace: MultiLayerTrace, out_path: str | Path) -> Path:
    """Plot residual & MLP activation distributions and active neuron counts across all layers."""
    n_layers = len(trace.mlp)
    layers = np.arange(n_layers)
    mlp_means, mlp_maxs, mlp_active_frac = [], [], []
    res_means, res_maxs = [], []

    for l_idx in range(n_layers):
        m = trace.mlp[l_idx]
        r = trace.residual[l_idx]
        mlp_means.append(float(m.mean().item()))
        mlp_maxs.append(float(m.max().item()))
        mlp_active_frac.append(float((m > 0.5).float().mean().item()))
        res_means.append(float(r.abs().mean().item()))
        res_maxs.append(float(r.abs().max().item()))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.0))
    ax1.plot(layers, res_means, marker="o", label="Mean |Residual|")
    ax1.plot(layers, mlp_means, marker="s", label="Mean MLP (GELUTanh)")
    ax1.set_title("Mean Activation Across Layers")
    ax1.set_xlabel("Layer")
    ax1.legend()

    ax2.plot(layers, res_maxs, marker="o", label="Max |Residual|")
    ax2.plot(layers, mlp_maxs, marker="s", label="Max MLP Spike")
    ax2.set_title("Peak Neuron Spikes Across Layers")
    ax2.set_xlabel("Layer")
    ax2.legend()

    ax3.bar(layers, [v * 100.0 for v in mlp_active_frac], color="#f97316")
    ax3.set_title("% MLP Neurons Firing (> 0.5) per Patch")
    ax3.set_xlabel("Layer")
    ax3.set_ylabel("% Active")

    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_specific_neuron(
    trace: MultiLayerTrace,
    layer: int,
    neuron: int,
    kind: str = "mlp",
    max_images: int = 6,
    out_path: Optional[str | Path] = None,
) -> Optional[Path]:
    """Plot a single native neuron's 14x14 spatial heatmap balanced across Real (top) and AI (bottom) images."""
    tensor_list = trace.mlp if kind == "mlp" else trace.residual
    act_tensor = tensor_list[layer]  # (N_imgs, N_patches, D)

    real_idx = [i for i, la in enumerate(trace.labels_a) if la == 0]
    fake_idx = [i for i, la in enumerate(trace.labels_a) if la == 1]
    if real_idx and fake_idx:
        half = max(1, max_images // 2)
        chosen = real_idx[:half] + fake_idx[: max_images - len(real_idx[:half])]
    else:
        chosen = list(range(min(max_images, len(trace.images))))

    n_imgs = len(chosen)
    cols = min(3, n_imgs)
    rows = math.ceil(n_imgs / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.4 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis("off")

    for plot_i, img_idx in enumerate(chosen):
        vals = act_tensor[img_idx, :, neuron].numpy()
        _overlay_patch_map(axes_flat[plot_i], trace.images[img_idx], vals, trace.grid_hw)
        tag = "REAL" if trace.labels_a[img_idx] == 0 else "AI"
        axes_flat[plot_i].set_title(f"[{tag}] {trace.generators[img_idx]} | max={vals.max():.2f}", fontsize=9)

    fig.suptitle(f"Layer {layer} {kind.upper()} Neuron #{neuron} (Real vs. AI Dogs)", fontsize=11)
    plt.tight_layout()
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=140)
        plt.close(fig)
        return out
    return None


def plot_real_vs_fake_dog_neurons_by_layer(
    trace: MultiLayerTrace,
    out_path: str | Path,
) -> Tuple[Path, Dict[str, Any]]:
    """Find which layer & native MLP neuron best separates Real vs. Fake dogs via peak patch activation."""
    y = np.asarray(trace.labels_a)
    has_both = len(np.unique(y)) > 1
    n_layers = len(trace.mlp)
    best_auroc_per_layer: List[float] = []
    best_neuron_per_layer: List[int] = []

    for l_idx in range(n_layers):
        peak = trace.mlp[l_idx].max(dim=1).values.numpy()  # (N_imgs, D_mlp)
        best_auc = 0.5
        best_n = 0
        if has_both:
            for j in range(peak.shape[1]):
                col = peak[:, j]
                if col.std() > 1e-6:
                    auc = float(roc_auc_score(y, col))
                    auc_sym = max(auc, 1.0 - auc)
                    if auc_sym > best_auc:
                        best_auc = auc_sym
                        best_n = j
        best_auroc_per_layer.append(best_auc)
        best_neuron_per_layer.append(best_n)

    top_layer = int(np.argmax(best_auroc_per_layer))
    top_neuron = best_neuron_per_layer[top_layer]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(range(n_layers), best_auroc_per_layer, marker="o", color="#dc2626", linewidth=2)
    ax1.axhline(0.5, color="#94a3b8", linestyle=":")
    ax1.set_title("Best Single Native MLP Neuron AUROC (Real vs. Fake Dogs)")
    ax1.set_xlabel("SigLIP Layer")
    ax1.set_ylabel("Peak-Patch AUROC")
    ax1.set_ylim(0.45, 1.02)

    peak_top = trace.mlp[top_layer][:, :, top_neuron].max(dim=1).values.numpy()
    real_vals = peak_top[y == 0]
    fake_vals = peak_top[y == 1]
    ax2.boxplot([real_vals, fake_vals], labels=["Real Dogs", "AI Dogs"])
    ax2.set_title(f"Top Single Neuron: L{top_layer} MLP #{top_neuron} (AUROC={best_auroc_per_layer[top_layer]:.3f})")
    ax2.set_ylabel("Peak Patch Activation")

    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)

    stats = {
        "best_layer": top_layer,
        "best_neuron": top_neuron,
        "best_auroc": best_auroc_per_layer[top_layer],
        "per_layer_best_auroc": best_auroc_per_layer,
        "per_layer_best_neuron": best_neuron_per_layer,
    }
    return out, stats


def _grid_shape_for_neurons(n_neurons: int) -> Tuple[int, int]:
    """Find a near-square (rows, cols) grid for n_neurons (e.g. 3072 -> 48x64)."""
    root = int(math.isqrt(n_neurons))
    for r in range(root, 0, -1):
        if n_neurons % r == 0:
            return (r, n_neurons // r)
    cols = math.ceil(math.sqrt(n_neurons))
    rows = math.ceil(n_neurons / cols)
    return (rows, cols)


def plot_all_layers_neuron_heatmaps(
    trace: MultiLayerTrace,
    out_dir: str | Path,
    kind: str = "mlp",
) -> Tuple[Path, List[Path]]:
    """Render one all-neuron heatmap per layer (L0..L11) AND one combined 3x4 grid of all layers.
    Each cell in the 2D grid (e.g. 48x64 = 3072) is one native neuron's peak-patch activation.
    """
    tensor_list = trace.mlp if kind == "mlp" else trace.residual
    n_layers = len(tensor_list)
    d_neurons = tensor_list[0].size(-1)
    gh, gw = _grid_shape_for_neurons(d_neurons)

    out_root = Path(out_dir)
    per_layer_dir = out_root / "per_layer_neuron_maps"
    per_layer_dir.mkdir(parents=True, exist_ok=True)

    layer_grids: List[np.ndarray] = []
    for l_idx in range(n_layers):
        # Mean over images of each neuron's peak patch activation -> (D,)
        vals = tensor_list[l_idx].max(dim=1).values.mean(dim=0).numpy()
        padded = np.zeros(gh * gw, dtype=np.float32)
        padded[:d_neurons] = vals
        layer_grids.append(padded.reshape(gh, gw))

    per_layer_paths: List[Path] = []
    for l_idx, grid in enumerate(layer_grids):
        log_grid = np.log1p(np.maximum(grid, 0.0))
        fig, ax = plt.subplots(figsize=(6.5, 5.0))
        im = ax.imshow(log_grid, cmap="inferno", aspect="auto")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="log1p(activation)")
        ax.set_title(f"Layer {l_idx} — All {d_neurons} {kind.upper()} Neurons ({gh}x{gw}, max={grid.max():.2f})")
        ax.set_xlabel("Neuron Column")
        ax.set_ylabel("Neuron Row")
        plt.tight_layout()
        p = per_layer_dir / f"layer_{l_idx:02d}_all_neurons.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        per_layer_paths.append(p)

    cols = 4
    rows = math.ceil(n_layers / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 3.0 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis("off")

    for l_idx, grid in enumerate(layer_grids):
        ax = axes_flat[l_idx]
        ax.axis("on")
        log_grid = np.log1p(np.maximum(grid, 0.0))
        ax.imshow(log_grid, cmap="inferno", aspect="auto")
        ax.set_title(f"L{l_idx} (max={grid.max():.2f})", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"Combined All-Neuron Heatmap Grid (log1p per-layer scale, {d_neurons} {kind.upper()} Neurons/Layer)", fontsize=12)
    plt.tight_layout()
    combined_path = out_root / "05_all_layers_neuron_grid_combined.png"
    fig.savefig(combined_path, dpi=150)
    plt.close(fig)
    return combined_path, per_layer_paths


@torch.no_grad()
def evaluate_top_neurons_on_mixed_images(
    backbone: VisionBackboneWrapper,
    candidate_neurons: Sequence[Tuple[int, int]],
    device: torch.device,
    n_real: int = 250,
    n_fake: int = 250,
    seed: int = 42,
    batch_size: int = 32,
    allow_hf_download: bool = True,
) -> Dict[str, Any]:
    """Test whether candidate native MLP neurons (e.g. L7 #441) generalize across 500 mixed-subject Real vs. AI images."""
    from .data import load_vision_samples

    train_s, _, src = load_vision_samples(
        {
            "source": "hf_defactify" if allow_hf_download else "synthetic_forensic",
            "max_train_samples": n_real + n_fake,
            "max_eval_samples": 16,
            "allow_hf_download": allow_hf_download,
        },
        seed=seed,
    )

    # Hook only the needed layers to keep memory tiny across 500 images
    target_layers = sorted({int(l_idx) for l_idx, _ in candidate_neurons})
    encoder_layers = backbone.vision_model.vision_model.encoder.layers if hasattr(backbone.vision_model, "vision_model") else backbone.vision_model.encoder.layers
    peaks: Dict[Tuple[int, int], List[torch.Tensor]] = {pair: [] for pair in candidate_neurons}
    handles = []

    def _make_hook(l_idx: int):
        layer_pairs = [(li, ni) for li, ni in candidate_neurons if li == l_idx]
        def _hook(_mod, _inp, out):
            for li, ni in layer_pairs:
                peaks[(li, ni)].append(out[:, :, ni].max(dim=1).values.detach().float().cpu())
        return _hook

    for l_idx in target_layers:
        if l_idx < len(encoder_layers):
            handles.append(encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_hook(l_idx)))

    model_dtype = next(backbone.vision_model.parameters()).dtype
    try:
        for start in range(0, len(train_s), batch_size):
            batch = train_s[start : start + batch_size]
            inputs = backbone.processor(images=[s.image for s in batch], return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=device, dtype=model_dtype)
            backbone.vision_model(pixel_values=pixel_values)
    finally:
        for h in handles:
            h.remove()

    y_a = np.asarray([s.label_a for s in train_s])
    y_b = np.asarray([s.label_b for s in train_s])
    has_both = len(np.unique(y_a)) > 1
    results: List[Dict[str, Any]] = []
    combined_scores = np.zeros(len(train_s), dtype=np.float32)

    for pair in candidate_neurons:
        vals = torch.cat(peaks[pair], dim=0).numpy() if peaks[pair] else np.zeros(len(train_s))
        auc = float(roc_auc_score(y_a, vals)) if has_both and vals.std() > 1e-6 else 0.5
        direction = 1.0 if auc >= 0.5 else -1.0
        auc_sym = max(auc, 1.0 - auc)
        if vals.std() > 1e-6:
            combined_scores += direction * ((vals - vals.mean()) / vals.std())
        per_gen = {
            DEFACTIFY_GENERATOR_NAMES[g]: round(float(vals[y_b == g].mean()), 4)
            for g in range(len(DEFACTIFY_GENERATOR_NAMES))
            if (y_b == g).any()
        }
        results.append(
            {
                "layer": pair[0],
                "neuron": pair[1],
                "auroc": round(auc_sym, 4),
                "direction": "higher_on_ai" if direction > 0 else "higher_on_real",
                "real_mean_peak": round(float(vals[y_a == 0].mean()), 4) if (y_a == 0).any() else 0.0,
                "ai_mean_peak": round(float(vals[y_a == 1].mean()), 4) if (y_a == 1).any() else 0.0,
                "per_generator_mean_peak": per_gen,
            }
        )

    combo_auc = float(roc_auc_score(y_a, combined_scores)) if has_both and combined_scores.std() > 1e-6 else 0.5
    return {
        "dataset_source": src,
        "num_images": len(train_s),
        "neurons": results,
        "combined_equal_weight_auroc": round(max(combo_auc, 1.0 - combo_auc), 4),
    }
