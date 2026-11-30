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


_ANIMAL_PATTERN = re.compile(
    r"\b(dog|dogs|puppy|puppies|cat|cats|kitten|bird|birds|horse|horses|cow|sheep|giraffe|zebra|elephant|bear|animal|pet|retriever|pug|beagle|husky)\b",
    re.IGNORECASE,
)
_TRAP_PATTERN = re.compile(
    r"\b(blur|blurry|bokeh|painting|illustration|drawing|sketch|cartoon|anime|night|dark|shadow|neon|silhouette|reflection|art|statue|abstract)\b",
    re.IGNORECASE,
)


def _tag_diagnostic_bucket(caption: str, img: Image.Image) -> str:
    if _TRAP_PATTERN.search(caption):
        return "irregular_trap"
    # Also flag very low-sharpness (blurry/bokeh) photos via Laplacian variance
    gray = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float32)
    lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    if float(np.var(lap)) < 45.0:
        return "irregular_trap"
    if _ANIMAL_PATTERN.search(caption):
        return "animals_dogs"
    return "unrelated_everyday"


@torch.no_grad()
def run_2000_stress_test(
    backbone: VisionBackboneWrapper,
    target_neurons: Sequence[Tuple[int, int]] = ((6, 1875), (7, 441), (8, 467), (9, 2077)),
    device: torch.device = torch.device("cpu"),
    n_real: int = 1000,
    n_fake: int = 1000,
    seed: int = 42,
    batch_size: int = 32,
    allow_hf_download: bool = True,
    out_dir: str | Path = "outputs/stress_test_2000",
) -> Dict[str, Any]:
    """Run a 2,000-image controlled stress test by streaming images in small batches (low RAM),
    training a 4-neuron special probe, rendering failure-gallery heatmaps, and scanning all 12 layers.
    """
    import gc
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from .data import load_synthetic_forensic_samples
    from .utils import save_json

    def _iter_image_batches():
        if allow_hf_download:
            try:
                from datasets import load_dataset

                ds = load_dataset("Rajarshi-Roy-research/Defactify_Image_Dataset", split="train", streaming=True)
                ds = ds.shuffle(seed=seed, buffer_size=2000)
                per_gen = max(1, n_fake // 5)
                quotas = {0: n_real, 1: per_gen, 2: per_gen, 3: per_gen, 4: per_gen, 5: max(1, n_fake - 4 * per_gen)}
                counts = {k: 0 for k in quotas}
                buf: List[VisionSample] = []
                sid = 0
                for row in ds:
                    lb = int(row["Label_B"])
                    la = int(row["Label_A"])
                    if lb not in quotas or counts[lb] >= quotas[lb]:
                        if sum(counts.values()) >= sum(quotas.values()):
                            break
                        continue
                    img = row["Image"]
                    if not isinstance(img, Image.Image):
                        img = Image.open(img)
                    buf.append(VisionSample(sample_id=sid, image=img.convert("RGB"), label_a=la, label_b=lb, caption=str(row.get("Caption") or "")))
                    counts[lb] += 1
                    sid += 1
                    if len(buf) >= batch_size:
                        yield buf, "hf:Rajarshi-Roy-research/Defactify_Image_Dataset"
                        buf = []
                    if sum(counts.values()) >= sum(quotas.values()):
                        break
                if buf:
                    yield buf, "hf:Rajarshi-Roy-research/Defactify_Image_Dataset"
                return
            except Exception as exc:
                print(f"[warn] HF streaming failed ({exc}); falling back to synthetic_forensic.")

        synth, _, src_name = load_synthetic_forensic_samples(max_train_samples=n_real + n_fake, max_eval_samples=4, seed=seed)
        for i in range(0, len(synth), batch_size):
            yield synth[i : i + batch_size], src_name

    encoder_layers = (
        backbone.vision_model.vision_model.encoder.layers
        if hasattr(backbone.vision_model, "vision_model")
        else backbone.vision_model.encoder.layers
    )
    num_layers = len(encoder_layers)
    target_set = {(int(li), int(ni)) for li, ni in target_neurons}

    layer_peaks: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    target_patch_maps: Dict[Tuple[int, int], List[torch.Tensor]] = {pair: [] for pair in target_neurons}
    handles = []

    def _make_hook(l_idx: int):
        t_in_layer = [(li, ni) for li, ni in target_set if li == l_idx]

        def _hook(_mod, _inp, out):
            layer_peaks[l_idx].append(out.max(dim=1).values.detach().to(dtype=torch.float16, device="cpu"))
            for li, ni in t_in_layer:
                target_patch_maps[(li, ni)].append(out[:, :, ni].detach().to(dtype=torch.float16, device="cpu"))

        return _hook

    for l_idx in range(num_layers):
        handles.append(encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_hook(l_idx)))

    model_dtype = next(backbone.vision_model.parameters()).dtype
    buckets: List[str] = []
    labels_a_list: List[int] = []
    labels_b_list: List[int] = []
    thumbs: List[Image.Image] = []
    src = "unknown"

    try:
        for batch, batch_src in _iter_image_batches():
            src = batch_src
            for s in batch:
                buckets.append(_tag_diagnostic_bucket(s.caption, s.image))
                labels_a_list.append(int(s.label_a))
                labels_b_list.append(int(s.label_b))
                thumbs.append(s.image.resize((128, 128), Image.Resampling.BILINEAR))
            inputs = backbone.processor(images=[s.image for s in batch], return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=device, dtype=model_dtype)
            backbone.vision_model(pixel_values=pixel_values)
            del batch, inputs, pixel_values
    finally:
        for h in handles:
            h.remove()
        gc.collect()

    all_peaks = [torch.cat(chunks, dim=0).float() for chunks in layer_peaks]  # each (N, D_mlp)
    y_a = np.asarray(labels_a_list)
    y_b = np.asarray(labels_b_list)
    buckets_arr = np.asarray(buckets)

    # 1. Special 4-neuron probe (70/30 stratified split)
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(y_a))
    rng.shuffle(idx_all)
    split = int(0.7 * len(idx_all))
    tr_idx, ev_idx = idx_all[:split], idx_all[split:]

    x_4 = np.stack([all_peaks[li][:, ni].numpy() for li, ni in target_neurons], axis=1)
    clf = LogisticRegression(max_iter=500, C=1.0)
    has_both_tr = len(np.unique(y_a[tr_idx])) > 1
    if has_both_tr:
        clf.fit(x_4[tr_idx], y_a[tr_idx])
        ev_probs = clf.predict_proba(x_4[ev_idx])[:, 1]
        ev_preds = clf.predict(x_4[ev_idx])
        all_probs = clf.predict_proba(x_4)[:, 1]
    else:
        ev_probs = np.full(len(ev_idx), 0.5)
        ev_preds = np.zeros(len(ev_idx), dtype=int)
        all_probs = np.full(len(y_a), 0.5)

    overall_auc = float(roc_auc_score(y_a[ev_idx], ev_probs)) if len(np.unique(y_a[ev_idx])) > 1 else 0.5
    overall_acc = float(accuracy_score(y_a[ev_idx], ev_preds))

    bucket_metrics: Dict[str, Any] = {}
    for b_name in ("animals_dogs", "unrelated_everyday", "irregular_trap"):
        mask_ev = buckets_arr[ev_idx] == b_name
        n_b = int(mask_ev.sum())
        if n_b == 0:
            continue
        yb = y_a[ev_idx][mask_ev]
        pb = ev_probs[mask_ev]
        prb = ev_preds[mask_ev]
        bucket_metrics[b_name] = {
            "count": n_b,
            "real_count": int((yb == 0).sum()),
            "ai_count": int((yb == 1).sum()),
            "accuracy": round(float(accuracy_score(yb, prb)), 4),
            "auroc": round(float(roc_auc_score(yb, pb)), 4) if len(np.unique(yb)) > 1 else None,
            "false_positive_rate_on_real": round(float((prb[yb == 0] == 1).mean()), 4) if (yb == 0).any() else None,
        }

    # Per-generator stats on eval split
    gen_metrics: Dict[str, Any] = {}
    for g_idx, g_name in enumerate(DEFACTIFY_GENERATOR_NAMES):
        mg = y_b[ev_idx] == g_idx
        if mg.any():
            expected = 0 if g_idx == 0 else 1
            gen_metrics[g_name] = {
                "count": int(mg.sum()),
                "accuracy": round(float((ev_preds[mg] == expected).mean()), 4),
                "mean_ai_prob": round(float(ev_probs[mg].mean()), 4),
            }

    # 2. Full 12-layer scan across all native MLP neurons for Subject-Invariant AUROC
    m_ani = buckets_arr == "animals_dogs"
    m_unr = buckets_arr == "unrelated_everyday"
    top_universal: List[Dict[str, Any]] = []
    for l_idx in range(num_layers):
        mat = all_peaks[l_idx].numpy()
        for j in range(mat.shape[1]):
            col = mat[:, j]
            if col.std() <= 1e-6:
                continue
            auc_all = float(roc_auc_score(y_a, col)) if len(np.unique(y_a)) > 1 else 0.5
            auc_all_s = max(auc_all, 1.0 - auc_all)
            auc_ani = (
                max(float(roc_auc_score(y_a[m_ani], col[m_ani])), 1.0 - float(roc_auc_score(y_a[m_ani], col[m_ani])))
                if m_ani.any() and len(np.unique(y_a[m_ani])) > 1
                else auc_all_s
            )
            auc_unr = (
                max(float(roc_auc_score(y_a[m_unr], col[m_unr])), 1.0 - float(roc_auc_score(y_a[m_unr], col[m_unr])))
                if m_unr.any() and len(np.unique(y_a[m_unr])) > 1
                else auc_all_s
            )
            inv_score = min(auc_ani, auc_unr)
            if inv_score >= 0.65 or len(top_universal) < 15:
                top_universal.append(
                    {
                        "layer": l_idx,
                        "neuron": j,
                        "subject_invariant_auroc": round(inv_score, 4),
                        "overall_auroc": round(auc_all_s, 4),
                        "animals_auroc": round(auc_ani, 4),
                        "unrelated_auroc": round(auc_unr, 4),
                        "direction": "higher_on_ai" if auc_all >= 0.5 else "higher_on_real",
                    }
                )
    top_universal.sort(key=lambda r: r["subject_invariant_auroc"], reverse=True)
    top_universal = top_universal[:15]

    # 3. Render Failure Gallery & Bucket Breakdown plots
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Failure gallery using the primary AI-spiking neuron (last target neuron, e.g. L9 #2077)
    vis_pair = target_neurons[-1]
    vis_maps = torch.cat(target_patch_maps[vis_pair], dim=0).float().numpy()  # (N, N_patches)
    n_patches = vis_maps.shape[1]
    side = int(math.isqrt(n_patches))
    grid_hw = (side, side) if side * side == n_patches else (1, n_patches)

    real_indices = np.where(y_a == 0)[0]
    fake_indices = np.where(y_a == 1)[0]
    fp_order = real_indices[np.argsort(-all_probs[real_indices])][:6] if len(real_indices) else []
    fn_order = fake_indices[np.argsort(all_probs[fake_indices])][:6] if len(fake_indices) else []

    gallery_path = out_root / "06_target_neurons_failure_gallery.png"
    gallery_thumbs_dir = out_root / "failure_gallery_thumbs"
    gallery_thumbs_dir.mkdir(parents=True, exist_ok=True)
    gallery_items: List[Dict[str, Any]] = []

    fig, axes = plt.subplots(2, 6, figsize=(18, 6.4))
    for ax in axes.ravel():
        ax.axis("off")
    for c_i, s_idx in enumerate(fp_order):
        _overlay_patch_map(axes[0, c_i], thumbs[s_idx], vis_maps[s_idx], grid_hw)
        axes[0, c_i].set_title(f"FP (Real->AI p={all_probs[s_idx]:.2f})\n{buckets[s_idx]}", fontsize=8)
        t_path = gallery_thumbs_dir / f"fp_{c_i}_{s_idx}.png"
        thumbs[s_idx].save(t_path)
        gallery_items.append({
            "kind": "false_positive",
            "label": f"FP #{c_i+1} | Real->AI p={all_probs[s_idx]:.2f} | {buckets[s_idx]}",
            "generator": "real_coco",
            "bucket": buckets[s_idx],
            "ai_prob": round(float(all_probs[s_idx]), 4),
            "path": str(t_path),
        })
    for c_i, s_idx in enumerate(fn_order):
        _overlay_patch_map(axes[1, c_i], thumbs[s_idx], vis_maps[s_idx], grid_hw)
        g_name = DEFACTIFY_GENERATOR_NAMES[y_b[s_idx]] if y_b[s_idx] < len(DEFACTIFY_GENERATOR_NAMES) else str(y_b[s_idx])
        axes[1, c_i].set_title(f"FN ({g_name} p={all_probs[s_idx]:.2f})\n{buckets[s_idx]}", fontsize=8)
        t_path = gallery_thumbs_dir / f"fn_{c_i}_{s_idx}.png"
        thumbs[s_idx].save(t_path)
        gallery_items.append({
            "kind": "false_negative",
            "label": f"FN #{c_i+1} | {g_name} p={all_probs[s_idx]:.2f} | {buckets[s_idx]}",
            "generator": g_name,
            "bucket": buckets[s_idx],
            "ai_prob": round(float(all_probs[s_idx]), 4),
            "path": str(t_path),
        })
    fig.suptitle(f"Failure Gallery on L{vis_pair[0]} MLP #{vis_pair[1]}: Top False Positives (Top) vs False Negatives (Bottom)", fontsize=11)
    plt.tight_layout()
    fig.savefig(gallery_path, dpi=140)
    plt.close(fig)
    save_json(gallery_items, out_root / "failure_gallery_items.json")

    bucket_plot_path = out_root / "07_stress_test_bucket_breakdown.png"
    b_labels = list(bucket_metrics.keys())
    b_accs = [bucket_metrics[k]["accuracy"] for k in b_labels]
    b_aucs = [bucket_metrics[k]["auroc"] or 0.5 for k in b_labels]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x_pos = np.arange(len(b_labels))
    ax1.bar(x_pos - 0.18, b_accs, width=0.35, label="Accuracy", color="#3b82f6")
    ax1.bar(x_pos + 0.18, b_aucs, width=0.35, label="AUROC", color="#f97316")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(b_labels, fontsize=9)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("4-Neuron Probe Performance by Diagnostic Bucket")
    ax1.legend()

    g_labels = list(gen_metrics.keys())
    g_accs = [gen_metrics[k]["accuracy"] for k in g_labels]
    ax2.bar(np.arange(len(g_labels)), g_accs, color="#10b981")
    ax2.set_xticks(np.arange(len(g_labels)))
    ax2.set_xticklabels(g_labels, rotation=25, ha="right", fontsize=8)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("4-Neuron Probe Accuracy by Generator")
    plt.tight_layout()
    fig.savefig(bucket_plot_path, dpi=140)
    plt.close(fig)

    report = {
        "dataset_source": src,
        "num_images": int(len(y_a)),
        "target_neurons": [{"layer": li, "neuron": ni} for li, ni in target_neurons],
        "probe_4_neurons": {
            "eval_accuracy": round(overall_acc, 4),
            "eval_auroc": round(overall_auc, 4),
            "weights": [round(float(w), 4) for w in clf.coef_[0]] if has_both_tr else [],
            "bias": round(float(clf.intercept_[0]), 4) if has_both_tr else 0.0,
        },
        "bucket_metrics": bucket_metrics,
        "generator_metrics": gen_metrics,
        "top_15_subject_invariant_neurons": top_universal,
        "figures": {
            "failure_gallery": str(gallery_path),
            "bucket_breakdown": str(bucket_plot_path),
        },
    }
    save_json(report, out_root / "stress_test_2000_report.json")
    return report


def _fast_auroc_matrix(scores_2d: np.ndarray, y_bin: np.ndarray) -> np.ndarray:
    """Vectorized exact Mann-Whitney U AUROC for all columns of scores_2d (N, D) against binary y_bin (N,)."""
    from scipy.stats import rankdata

    pos_mask = y_bin == 1
    n_pos = int(pos_mask.sum())
    n_neg = int((~pos_mask).sum())
    if n_pos == 0 or n_neg == 0:
        return np.full(scores_2d.shape[1], 0.5, dtype=np.float32)

    ranks = rankdata(scores_2d, axis=0, method="average")
    pos_rank_sum = ranks[pos_mask].sum(axis=0)
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return auc.astype(np.float32)


@torch.no_grad()
def run_10k_benchmark(
    backbone: VisionBackboneWrapper,
    device: torch.device,
    n_real: int = 5000,
    n_fake: int = 5000,
    seed: int = 42,
    batch_size: int = 64,
    allow_hf_download: bool = True,
    out_dir: str | Path = "/content/drive/MyDrive/LatentTrace_10K_Benchmark",
) -> Dict[str, Any]:
    """GPU-optimized 10,000-image (5k Real + 5k AI) benchmark tracking all 16 key neurons
    plus full 36,864-neuron AUROC & per-generator stats, saved to a single Drive folder + zip.
    """
    import gc
    import zipfile
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from .data import load_synthetic_forensic_samples
    from .utils import save_json

    orig_4 = [(6, 1875), (7, 441), (8, 467), (9, 2077)]
    univ_4 = [(5, 1493), (7, 1077), (10, 275), (10, 2323)]
    new_8 = [(11, 2715), (11, 2357), (9, 1697), (4, 1167), (0, 1339), (10, 300), (11, 1054), (0, 2702)]
    all_16 = orig_4 + univ_4 + new_8

    encoder_layers = (
        backbone.vision_model.vision_model.encoder.layers
        if hasattr(backbone.vision_model, "vision_model")
        else backbone.vision_model.encoder.layers
    )
    num_layers = len(encoder_layers)
    d_mlp = int(encoder_layers[0].mlp.fc1.out_features)
    valid_16 = [(li, ni) for li, ni in all_16 if li < num_layers and ni < d_mlp]

    def _iter_batches():
        if allow_hf_download:
            try:
                from datasets import load_dataset

                ds = load_dataset("Rajarshi-Roy-research/Defactify_Image_Dataset", split="train", streaming=True)
                ds = ds.shuffle(seed=seed, buffer_size=4000)
                per_gen = max(1, n_fake // 5)
                quotas = {0: n_real, 1: per_gen, 2: per_gen, 3: per_gen, 4: per_gen, 5: max(1, n_fake - 4 * per_gen)}
                counts = {k: 0 for k in quotas}
                buf: List[VisionSample] = []
                sid = 0
                for row in ds:
                    lb = int(row["Label_B"])
                    la = int(row["Label_A"])
                    if lb not in quotas or counts[lb] >= quotas[lb]:
                        if sum(counts.values()) >= sum(quotas.values()):
                            break
                        continue
                    img = row["Image"]
                    if not isinstance(img, Image.Image):
                        img = Image.open(img)
                    buf.append(VisionSample(sample_id=sid, image=img.convert("RGB"), label_a=la, label_b=lb, caption=str(row.get("Caption") or "")))
                    counts[lb] += 1
                    sid += 1
                    if len(buf) >= batch_size:
                        yield buf, "hf:Rajarshi-Roy-research/Defactify_Image_Dataset"
                        buf = []
                    if sum(counts.values()) >= sum(quotas.values()):
                        break
                if buf:
                    yield buf, "hf:Rajarshi-Roy-research/Defactify_Image_Dataset"
                return
            except Exception as exc:
                print(f"[warn] HF 10k streaming failed ({exc}); falling back to synthetic_forensic.")

        synth, _, src_name = load_synthetic_forensic_samples(max_train_samples=n_real + n_fake, max_eval_samples=4, seed=seed)
        for i in range(0, len(synth), batch_size):
            yield synth[i : i + batch_size], src_name

    layer_peaks: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    tracked_active_counts: Dict[Tuple[int, int], List[torch.Tensor]] = {p: [] for p in valid_16}
    handles = []

    def _make_hook(l_idx: int):
        t_in = [(li, ni) for li, ni in valid_16 if li == l_idx]

        def _hook(_mod, _inp, out):
            layer_peaks[l_idx].append(out.max(dim=1).values.detach().to(dtype=torch.float16, device="cpu"))
            for li, ni in t_in:
                tracked_active_counts[(li, ni)].append((out[:, :, ni] > 0).sum(dim=1).detach().to(dtype=torch.int16, device="cpu"))

        return _hook

    for l_idx in range(num_layers):
        handles.append(encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_hook(l_idx)))

    model_dtype = next(backbone.vision_model.parameters()).dtype
    y_a_list, y_b_list, buckets = [], [], []
    src = "unknown"
    processed = 0

    try:
        for batch, b_src in _iter_batches():
            src = b_src
            for s in batch:
                y_a_list.append(int(s.label_a))
                y_b_list.append(int(s.label_b))
                buckets.append(_tag_diagnostic_bucket(s.caption, s.image))
            inputs = backbone.processor(images=[s.image for s in batch], return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=device, dtype=model_dtype)
            backbone.vision_model(pixel_values=pixel_values)
            processed += len(batch)
            if processed % 1000 < batch_size:
                print(f"[10k_benchmark] processed {processed}/{n_real + n_fake} images...")
            del batch, inputs, pixel_values
    finally:
        for h in handles:
            h.remove()
        gc.collect()

    y_a = np.asarray(y_a_list, dtype=np.int32)
    y_b = np.asarray(y_b_list, dtype=np.int32)
    buckets_arr = np.asarray(buckets)
    n_total = len(y_a)

    # Compute exact AUROC + generator means for all 36,864 neurons layer-by-layer (low RAM)
    auroc_overall = np.zeros((num_layers, d_mlp), dtype=np.float32)
    auroc_animals = np.zeros((num_layers, d_mlp), dtype=np.float32)
    auroc_unrelated = np.zeros((num_layers, d_mlp), dtype=np.float32)
    direction_mat = np.zeros((num_layers, d_mlp), dtype=np.int8)  # +1 higher on AI, -1 higher on Real
    real_mean_pk = np.zeros((num_layers, d_mlp), dtype=np.float32)
    ai_mean_pk = np.zeros((num_layers, d_mlp), dtype=np.float32)
    real_fire_rate = np.zeros((num_layers, d_mlp), dtype=np.float32)
    ai_fire_rate = np.zeros((num_layers, d_mlp), dtype=np.float32)
    gen_mean_pk = np.zeros((len(DEFACTIFY_GENERATOR_NAMES), num_layers, d_mlp), dtype=np.float32)

    m_ani = buckets_arr == "animals_dogs"
    m_unr = buckets_arr == "unrelated_everyday"
    m_real = y_a == 0
    m_ai = y_a == 1

    tracked_vectors: Dict[Tuple[int, int], np.ndarray] = {}
    tracked_set = set(valid_16)

    for l_idx in range(num_layers):
        mat = torch.cat(layer_peaks[l_idx], dim=0).float().numpy()  # (N, D_mlp)
        layer_peaks[l_idx] = []  # free fp16 chunks immediately
        for li, ni in [p for p in tracked_set if p[0] == l_idx]:
            tracked_vectors[(li, ni)] = mat[:, ni].copy()

        raw_auc = _fast_auroc_matrix(mat, y_a)
        direction_mat[l_idx] = np.where(raw_auc >= 0.5, 1, -1).astype(np.int8)
        auroc_overall[l_idx] = np.maximum(raw_auc, 1.0 - raw_auc)

        if m_ani.any() and len(np.unique(y_a[m_ani])) > 1:
            a_ani = _fast_auroc_matrix(mat[m_ani], y_a[m_ani])
            auroc_animals[l_idx] = np.maximum(a_ani, 1.0 - a_ani)
        else:
            auroc_animals[l_idx] = auroc_overall[l_idx]

        if m_unr.any() and len(np.unique(y_a[m_unr])) > 1:
            a_unr = _fast_auroc_matrix(mat[m_unr], y_a[m_unr])
            auroc_unrelated[l_idx] = np.maximum(a_unr, 1.0 - a_unr)
        else:
            auroc_unrelated[l_idx] = auroc_overall[l_idx]

        if m_real.any():
            real_mean_pk[l_idx] = mat[m_real].mean(axis=0)
            real_fire_rate[l_idx] = (mat[m_real] > 0).mean(axis=0)
        if m_ai.any():
            ai_mean_pk[l_idx] = mat[m_ai].mean(axis=0)
            ai_fire_rate[l_idx] = (mat[m_ai] > 0).mean(axis=0)
        for g_idx in range(len(DEFACTIFY_GENERATOR_NAMES)):
            mg = y_b == g_idx
            if mg.any():
                gen_mean_pk[g_idx, l_idx] = mat[mg].mean(axis=0)

    subj_inv = np.minimum(auroc_animals, auroc_unrelated)

    # Tracked 16-neuron individual stats
    tracked_stats: List[Dict[str, Any]] = []
    for li, ni in valid_16:
        act_cnt = torch.cat(tracked_active_counts[(li, ni)], dim=0).numpy() if tracked_active_counts[(li, ni)] else np.zeros(n_total)
        group = "orig_4" if (li, ni) in orig_4 else ("univ_4" if (li, ni) in univ_4 else "new_8")
        tracked_stats.append({
            "id": f"L{li} #{ni}",
            "layer": li,
            "neuron": ni,
            "group": group,
            "auroc_overall": round(float(auroc_overall[li, ni]), 4),
            "auroc_animals": round(float(auroc_animals[li, ni]), 4),
            "auroc_unrelated": round(float(auroc_unrelated[li, ni]), 4),
            "subject_invariant_auroc": round(float(subj_inv[li, ni]), 4),
            "direction": "higher_on_ai" if direction_mat[li, ni] > 0 else "higher_on_real",
            "real_mean_peak": round(float(real_mean_pk[li, ni]), 4),
            "ai_mean_peak": round(float(ai_mean_pk[li, ni]), 4),
            "real_fire_rate": round(float(real_fire_rate[li, ni]), 4),
            "ai_fire_rate": round(float(ai_fire_rate[li, ni]), 4),
            "real_mean_active_patches": round(float(act_cnt[m_real].mean()), 2) if m_real.any() else 0.0,
            "ai_mean_active_patches": round(float(act_cnt[m_ai].mean()), 2) if m_ai.any() else 0.0,
            "per_generator_mean_peak": {
                DEFACTIFY_GENERATOR_NAMES[g]: round(float(gen_mean_pk[g, li, ni]), 4)
                for g in range(len(DEFACTIFY_GENERATOR_NAMES))
            },
        })

    # Joint Probes (70/30 split)
    rng = np.random.default_rng(seed)
    perm = np.arange(n_total)
    rng.shuffle(perm)
    sp = int(0.7 * n_total)
    tr_idx, ev_idx = perm[:sp], perm[sp:]

    def _eval_probe_set(pairs: List[Tuple[int, int]]) -> Dict[str, Any]:
        pairs_ok = [p for p in pairs if p in tracked_vectors]
        if not pairs_ok or len(np.unique(y_a[tr_idx])) < 2:
            return {"eval_accuracy": 0.5, "eval_auroc": 0.5}
        x = np.stack([tracked_vectors[p] for p in pairs_ok], axis=1)
        clf = LogisticRegression(max_iter=500, C=1.0).fit(x[tr_idx], y_a[tr_idx])
        probs = clf.predict_proba(x[ev_idx])[:, 1]
        preds = clf.predict(x[ev_idx])
        res: Dict[str, Any] = {
            "neurons": [f"L{li}#{ni}" for li, ni in pairs_ok],
            "eval_accuracy": round(float(accuracy_score(y_a[ev_idx], preds)), 4),
            "eval_auroc": round(float(roc_auc_score(y_a[ev_idx], probs)), 4) if len(np.unique(y_a[ev_idx])) > 1 else 0.5,
            "weights": [round(float(w), 4) for w in clf.coef_[0]],
            "bias": round(float(clf.intercept_[0]), 4),
            "per_generator_accuracy": {
                DEFACTIFY_GENERATOR_NAMES[g]: round(float((preds[y_b[ev_idx] == g] == (0 if g == 0 else 1)).mean()), 4)
                for g in range(len(DEFACTIFY_GENERATOR_NAMES))
                if (y_b[ev_idx] == g).any()
            },
        }
        return res

    probe_comparison = {
        "orig_4": _eval_probe_set(orig_4),
        "univ_4": _eval_probe_set(univ_4),
        "new_8": _eval_probe_set(new_8),
        "combined_16": _eval_probe_set(valid_16),
    }

    # Top-50 Subject-Invariant neurons globally
    flat_top = np.argsort(-subj_inv.ravel())[:50]
    top_50 = []
    for fi in flat_top:
        li, ni = divmod(int(fi), d_mlp)
        top_50.append({
            "layer": li,
            "neuron": ni,
            "subject_invariant_auroc": round(float(subj_inv[li, ni]), 4),
            "overall_auroc": round(float(auroc_overall[li, ni]), 4),
            "animals_auroc": round(float(auroc_animals[li, ni]), 4),
            "unrelated_auroc": round(float(auroc_unrelated[li, ni]), 4),
            "direction": "higher_on_ai" if direction_mat[li, ni] > 0 else "higher_on_real",
            "real_mean_peak": round(float(real_mean_pk[li, ni]), 4),
            "ai_mean_peak": round(float(ai_mean_pk[li, ni]), 4),
        })

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Save diagnostic comparison plot
    plot_path = out_root / "benchmark_10k_summary.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    p_names = list(probe_comparison.keys())
    p_aucs = [probe_comparison[k]["eval_auroc"] for k in p_names]
    p_accs = [probe_comparison[k]["eval_accuracy"] for k in p_names]
    xp = np.arange(len(p_names))
    ax1.bar(xp - 0.18, p_accs, width=0.35, label="Accuracy", color="#3b82f6")
    ax1.bar(xp + 0.18, p_aucs, width=0.35, label="AUROC", color="#f97316")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(p_names)
    ax1.set_ylim(0.4, 1.02)
    ax1.set_title(f"10K Benchmark ({n_total} imgs): Neuron Group Probes")
    ax1.legend()

    ax2.plot(range(num_layers), auroc_overall.max(axis=1), marker="o", color="#dc2626", label="Max Single-Neuron AUROC")
    ax2.plot(range(num_layers), subj_inv.max(axis=1), marker="s", color="#10b981", label="Max Subject-Invariant AUROC")
    ax2.set_title("Best Native Neuron AUROC by Layer (All 36,864)")
    ax2.set_xlabel("SigLIP Layer")
    ax2.set_ylim(0.45, 1.02)
    ax2.legend()
    plt.tight_layout()
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)

    report = {
        "dataset_source": src,
        "num_images": n_total,
        "real_count": int(m_real.sum()),
        "ai_count": int(m_ai.sum()),
        "probe_comparison": probe_comparison,
        "tracked_16_neurons": tracked_stats,
        "top_50_subject_invariant_neurons": top_50,
        "figure": str(plot_path),
    }
    json_path = out_root / "benchmark_10k_report.json"
    npz_path = out_root / "full_10k_neuron_stats.npz"
    save_json(report, json_path)
    np.savez_compressed(
        npz_path,
        auroc_overall=auroc_overall,
        auroc_animals=auroc_animals,
        auroc_unrelated=auroc_unrelated,
        subject_invariant_auroc=subj_inv,
        direction=direction_mat,
        real_mean_peak=real_mean_pk,
        ai_mean_peak=ai_mean_pk,
        real_fire_rate=real_fire_rate,
        ai_fire_rate=ai_fire_rate,
        per_generator_mean_peak=gen_mean_pk,
    )

    zip_path = out_root / "benchmark_10k_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in [json_path, npz_path, plot_path]:
            if p.exists():
                zf.write(p, arcname=p.name)

    print(f"[10k_benchmark] Saved report + full 36,864-neuron NPZ + zip in: {out_root}")
    return report


@torch.no_grad()
def run_fragfake_benchmark(
    backbone: VisionBackboneWrapper,
    device: torch.device,
    fragfake_dir: str | Path = "./FragFake_images",
    batch_size: int = 64,
    seed: int = 42,
    out_dir: str | Path = "/content/drive/MyDrive/LatentTrace_FragFake_Benchmark",
) -> Dict[str, Any]:
    """Run GPU-optimized benchmark on all original + Gemini-IG (addition/replacement) images in FragFake."""
    import gc
    import zipfile
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from .utils import save_json

    root = Path(fragfake_dir)
    orig_dir = root / "Image" / "original"
    edit_dir = root / "Image" / "Gemini-IG"
    if not orig_dir.exists() or not edit_dir.exists():
        raise FileNotFoundError(f"Expected '{orig_dir}' and '{edit_dir}' inside '{root}'")

    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    orig_by_stem: Dict[str, Path] = {
        p.stem: p for p in sorted(orig_dir.rglob("*")) if p.is_file() and p.suffix.lower() in exts
    }

    records_meta: List[Dict[str, Any]] = []
    for stem, p in orig_by_stem.items():
        records_meta.append(
            {
                "path": p,
                "label_a": 0,
                "edit_type": "original",
                "difficulty": "original",
                "orig_stem": stem,
            }
        )

    edit_types_found = set()
    for p in sorted(edit_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        rel_parts = p.relative_to(edit_dir).parts
        difficulty = rel_parts[0] if len(rel_parts) >= 3 else "unknown"
        edit_type = rel_parts[1] if len(rel_parts) >= 3 else (rel_parts[0] if len(rel_parts) >= 2 else "edited")
        edit_types_found.add(edit_type)
        # Match <stem>_<edit_type> back to original stem
        orig_stem = p.stem[: -(len(edit_type) + 1)] if p.stem.endswith(f"_{edit_type}") else p.stem.rsplit("_", 1)[0]
        records_meta.append(
            {
                "path": p,
                "label_a": 1,
                "edit_type": edit_type,
                "difficulty": difficulty,
                "orig_stem": orig_stem,
            }
        )

    orig_4 = [(6, 1875), (7, 441), (8, 467), (9, 2077)]
    univ_4 = [(5, 1493), (7, 1077), (10, 275), (10, 2323)]
    new_8 = [(11, 2715), (11, 2357), (9, 1697), (4, 1167), (0, 1339), (10, 300), (11, 1054), (0, 2702)]
    all_16 = orig_4 + univ_4 + new_8

    encoder_layers = (
        backbone.vision_model.vision_model.encoder.layers
        if hasattr(backbone.vision_model, "vision_model")
        else backbone.vision_model.encoder.layers
    )
    num_layers = len(encoder_layers)
    d_mlp = int(encoder_layers[0].mlp.fc1.out_features)
    valid_16 = [(li, ni) for li, ni in all_16 if li < num_layers and ni < d_mlp]

    layer_peaks: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
    tracked_active_counts: Dict[Tuple[int, int], List[torch.Tensor]] = {p: [] for p in valid_16}
    handles = []

    def _make_hook(l_idx: int):
        t_in = [(li, ni) for li, ni in valid_16 if li == l_idx]

        def _hook(_mod, _inp, out):
            layer_peaks[l_idx].append(out.max(dim=1).values.detach().to(dtype=torch.float16, device="cpu"))
            for li, ni in t_in:
                tracked_active_counts[(li, ni)].append((out[:, :, ni] > 0).sum(dim=1).detach().to(dtype=torch.int16, device="cpu"))

        return _hook

    for l_idx in range(num_layers):
        handles.append(encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_hook(l_idx)))

    model_dtype = next(backbone.vision_model.parameters()).dtype
    n_total = len(records_meta)
    try:
        for start in range(0, n_total, batch_size):
            batch_meta = records_meta[start : start + batch_size]
            imgs = [Image.open(m["path"]).convert("RGB") for m in batch_meta]
            inputs = backbone.processor(images=imgs, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=device, dtype=model_dtype)
            backbone.vision_model(pixel_values=pixel_values)
            if (start + len(batch_meta)) % 1000 < batch_size or (start + len(batch_meta)) == n_total:
                print(f"[fragfake] processed {start + len(batch_meta)}/{n_total} images...")
            del imgs, inputs, pixel_values
    finally:
        for h in handles:
            h.remove()
        gc.collect()

    y_a = np.asarray([m["label_a"] for m in records_meta], dtype=np.int32)
    edit_arr = np.asarray([m["edit_type"] for m in records_meta])
    diff_arr = np.asarray([m["difficulty"] for m in records_meta])
    stems_arr = [m["orig_stem"] for m in records_meta]

    # Map original stem -> row index for exact paired delta computation
    orig_row_by_stem = {stems_arr[i]: i for i in range(n_total) if y_a[i] == 0}

    auroc_overall = np.zeros((num_layers, d_mlp), dtype=np.float32)
    direction_mat = np.zeros((num_layers, d_mlp), dtype=np.int8)
    real_mean_pk = np.zeros((num_layers, d_mlp), dtype=np.float32)
    ai_mean_pk = np.zeros((num_layers, d_mlp), dtype=np.float32)
    real_fire_rate = np.zeros((num_layers, d_mlp), dtype=np.float32)
    ai_fire_rate = np.zeros((num_layers, d_mlp), dtype=np.float32)

    sorted_edit_types = sorted(edit_types_found)
    auroc_by_edit: Dict[str, np.ndarray] = {et: np.zeros((num_layers, d_mlp), dtype=np.float32) for et in sorted_edit_types}
    paired_delta_by_edit: Dict[str, np.ndarray] = {et: np.zeros((num_layers, d_mlp), dtype=np.float32) for et in sorted_edit_types}

    m_real = y_a == 0
    m_ai = y_a == 1
    tracked_vectors: Dict[Tuple[int, int], np.ndarray] = {}
    tracked_set = set(valid_16)

    for l_idx in range(num_layers):
        mat = torch.cat(layer_peaks[l_idx], dim=0).float().numpy()
        layer_peaks[l_idx] = []
        for li, ni in [p for p in tracked_set if p[0] == l_idx]:
            tracked_vectors[(li, ni)] = mat[:, ni].copy()

        raw_auc = _fast_auroc_matrix(mat, y_a)
        direction_mat[l_idx] = np.where(raw_auc >= 0.5, 1, -1).astype(np.int8)
        auroc_overall[l_idx] = np.maximum(raw_auc, 1.0 - raw_auc)

        if m_real.any():
            real_mean_pk[l_idx] = mat[m_real].mean(axis=0)
            real_fire_rate[l_idx] = (mat[m_real] > 0).mean(axis=0)
        if m_ai.any():
            ai_mean_pk[l_idx] = mat[m_ai].mean(axis=0)
            ai_fire_rate[l_idx] = (mat[m_ai] > 0).mean(axis=0)

        for et in sorted_edit_types:
            m_et = m_real | (edit_arr == et)
            if m_et.any() and len(np.unique(y_a[m_et])) > 1:
                a_et = _fast_auroc_matrix(mat[m_et], y_a[m_et])
                auroc_by_edit[et][l_idx] = np.maximum(a_et, 1.0 - a_et)
            # Paired delta on matched original->edited pairs
            edit_indices = np.where(edit_arr == et)[0]
            paired_orig = [orig_row_by_stem[stems_arr[i]] for i in edit_indices if stems_arr[i] in orig_row_by_stem]
            paired_edit = [i for i in edit_indices if stems_arr[i] in orig_row_by_stem]
            if paired_orig:
                paired_delta_by_edit[et][l_idx] = (mat[paired_edit] - mat[paired_orig]).mean(axis=0)

    tracked_stats: List[Dict[str, Any]] = []
    for li, ni in valid_16:
        act_cnt = torch.cat(tracked_active_counts[(li, ni)], dim=0).numpy() if tracked_active_counts[(li, ni)] else np.zeros(n_total)
        group = "orig_4" if (li, ni) in orig_4 else ("univ_4" if (li, ni) in univ_4 else "new_8")
        tracked_stats.append(
            {
                "id": f"L{li} #{ni}",
                "layer": li,
                "neuron": ni,
                "group": group,
                "auroc_overall": round(float(auroc_overall[li, ni]), 4),
                "auroc_by_edit": {et: round(float(auroc_by_edit[et][li, ni]), 4) for et in sorted_edit_types},
                "paired_mean_delta_by_edit": {et: round(float(paired_delta_by_edit[et][li, ni]), 4) for et in sorted_edit_types},
                "direction": "higher_on_ai" if direction_mat[li, ni] > 0 else "higher_on_real",
                "real_mean_peak": round(float(real_mean_pk[li, ni]), 4),
                "ai_mean_peak": round(float(ai_mean_pk[li, ni]), 4),
                "real_mean_active_patches": round(float(act_cnt[m_real].mean()), 2) if m_real.any() else 0.0,
                "ai_mean_active_patches": round(float(act_cnt[m_ai].mean()), 2) if m_ai.any() else 0.0,
            }
        )

    # Joint probes (70/30 split)
    rng = np.random.default_rng(seed)
    perm = np.arange(n_total)
    rng.shuffle(perm)
    sp = int(0.7 * n_total)
    tr_idx, ev_idx = perm[:sp], perm[sp:]

    def _eval_probe(pairs: List[Tuple[int, int]]) -> Dict[str, Any]:
        pairs_ok = [p for p in pairs if p in tracked_vectors]
        if not pairs_ok or len(np.unique(y_a[tr_idx])) < 2:
            return {"eval_accuracy": 0.5, "eval_auroc": 0.5}
        x = np.stack([tracked_vectors[p] for p in pairs_ok], axis=1)
        clf = LogisticRegression(max_iter=500, C=1.0).fit(x[tr_idx], y_a[tr_idx])
        probs = clf.predict_proba(x[ev_idx])[:, 1]
        preds = clf.predict(x[ev_idx])
        res: Dict[str, Any] = {
            "neurons": [f"L{li}#{ni}" for li, ni in pairs_ok],
            "eval_accuracy": round(float(accuracy_score(y_a[ev_idx], preds)), 4),
            "eval_auroc": round(float(roc_auc_score(y_a[ev_idx], probs)), 4) if len(np.unique(y_a[ev_idx])) > 1 else 0.5,
            "weights": [round(float(w), 4) for w in clf.coef_[0]],
            "bias": round(float(clf.intercept_[0]), 4),
            "by_edit_type_accuracy": {
                et: round(float((preds[edit_arr[ev_idx] == et] == (0 if et == "original" else 1)).mean()), 4)
                for et in ["original"] + sorted_edit_types
                if (edit_arr[ev_idx] == et).any()
            },
        }
        return res

    probe_comparison = {
        "orig_4": _eval_probe(orig_4),
        "univ_4": _eval_probe(univ_4),
        "new_8": _eval_probe(new_8),
        "combined_16": _eval_probe(valid_16),
    }

    # Top-50 overall neurons on FragFake
    flat_top = np.argsort(-auroc_overall.ravel())[:50]
    top_50 = []
    for fi in flat_top:
        li, ni = divmod(int(fi), d_mlp)
        top_50.append(
            {
                "layer": li,
                "neuron": ni,
                "auroc_overall": round(float(auroc_overall[li, ni]), 4),
                "auroc_by_edit": {et: round(float(auroc_by_edit[et][li, ni]), 4) for et in sorted_edit_types},
                "paired_mean_delta_by_edit": {et: round(float(paired_delta_by_edit[et][li, ni]), 4) for et in sorted_edit_types},
                "direction": "higher_on_ai" if direction_mat[li, ni] > 0 else "higher_on_real",
                "real_mean_peak": round(float(real_mean_pk[li, ni]), 4),
                "ai_mean_peak": round(float(ai_mean_pk[li, ni]), 4),
            }
        )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    plot_path = out_root / "fragfake_benchmark_summary.png"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    p_names = list(probe_comparison.keys())
    xp = np.arange(len(p_names))
    ax1.bar(xp - 0.18, [probe_comparison[k]["eval_accuracy"] for k in p_names], width=0.35, label="Accuracy", color="#3b82f6")
    ax1.bar(xp + 0.18, [probe_comparison[k]["eval_auroc"] for k in p_names], width=0.35, label="AUROC", color="#f97316")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(p_names)
    ax1.set_ylim(0.4, 1.02)
    ax1.set_title(f"FragFake ({n_total} imgs): Neuron Group Probes")
    ax1.legend()

    ax2.plot(range(num_layers), auroc_overall.max(axis=1), marker="o", color="#dc2626", label="Overall Max AUROC")
    for et in sorted_edit_types:
        ax2.plot(range(num_layers), auroc_by_edit[et].max(axis=1), marker="s", linestyle="--", label=f"{et} Max AUROC")
    ax2.set_title("Best Single Native Neuron AUROC by Layer (FragFake)")
    ax2.set_xlabel("SigLIP Layer")
    ax2.set_ylim(0.45, 1.02)
    ax2.legend()
    plt.tight_layout()
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)

    report = {
        "dataset": "Vincent-HKUSTGZ/FragFake (original + Gemini-IG)",
        "num_images": n_total,
        "original_count": int(m_real.sum()),
        "edited_count": int(m_ai.sum()),
        "edit_type_counts": {et: int((edit_arr == et).sum()) for et in sorted_edit_types},
        "difficulty_counts": {df: int((diff_arr == df).sum()) for df in sorted(set(diff_arr.tolist())) if df != "original"},
        "probe_comparison": probe_comparison,
        "tracked_16_neurons": tracked_stats,
        "top_50_neurons": top_50,
        "figure": str(plot_path),
    }

    json_path = out_root / "fragfake_benchmark_report.json"
    npz_path = out_root / "fragfake_full_neuron_stats.npz"
    save_json(report, json_path)

    npz_payload: Dict[str, Any] = {
        "auroc_overall": auroc_overall,
        "direction": direction_mat,
        "real_mean_peak": real_mean_pk,
        "ai_mean_peak": ai_mean_pk,
        "real_fire_rate": real_fire_rate,
        "ai_fire_rate": ai_fire_rate,
    }
    for et in sorted_edit_types:
        npz_payload[f"auroc_{et}"] = auroc_by_edit[et]
        npz_payload[f"paired_delta_{et}"] = paired_delta_by_edit[et]
    np.savez_compressed(npz_path, **npz_payload)

    zip_path = out_root / "fragfake_benchmark_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in [json_path, npz_path, plot_path]:
            if p.exists():
                zf.write(p, arcname=p.name)

    print(f"[fragfake] Saved report + full 36,864-neuron NPZ + zip in: {out_root}")
    return report


@torch.no_grad()
def harvest_defactify_all_neurons(
    backbone: VisionBackboneWrapper,
    device: torch.device,
    splits: Sequence[str] = ("validation", "train", "test"),
    shard_size: int = 2000,
    batch_size: int = 64,
    max_per_split: Optional[int] = None,
    allow_hf_download: bool = True,
    out_dir: str | Path = "/content/drive/MyDrive/LatentTrace_Defactify_AllNeurons",
) -> Dict[str, Any]:
    """Stream Defactify_Image_Dataset splits on GPU and save per-image 36,864 peak-patch neuron values
    (shape per shard: (N, 12, 3072) float16) + Label_A + Label_B + Captions directly into Drive shards.
    Supports automatic resume by skipping existing shard files.
    """
    import gc
    from .data import load_synthetic_forensic_samples
    from .utils import save_json

    encoder_layers = (
        backbone.vision_model.vision_model.encoder.layers
        if hasattr(backbone.vision_model, "vision_model")
        else backbone.vision_model.encoder.layers
    )
    num_layers = len(encoder_layers)
    d_mlp = int(encoder_layers[0].mlp.fc1.out_features)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    model_dtype = next(backbone.vision_model.parameters()).dtype

    summary: Dict[str, Any] = {"dataset": "Rajarshi-Roy-research/Defactify_Image_Dataset", "splits": {}}

    for split_name in splits:
        split_dir = out_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        if allow_hf_download:
            from datasets import load_dataset
            ds_iter = iter(load_dataset("Rajarshi-Roy-research/Defactify_Image_Dataset", split=split_name, streaming=True))
        else:
            synth, _, _ = load_synthetic_forensic_samples(max_train_samples=max_per_split or 24, max_eval_samples=4, seed=42)
            ds_iter = iter([
                {"Image": s.image, "Label_A": s.label_a, "Label_B": s.label_b, "Caption": s.caption}
                for s in synth
            ])

        shard_idx = 0
        total_split = 0
        done = False

        while not done:
            shard_path = split_dir / f"shard_{shard_idx:03d}.npz"
            # Collect up to shard_size rows
            rows_buf = []
            while len(rows_buf) < shard_size:
                if max_per_split is not None and total_split + len(rows_buf) >= max_per_split:
                    done = True
                    break
                try:
                    rows_buf.append(next(ds_iter))
                except StopIteration:
                    done = True
                    break

            if not rows_buf:
                break

            n_shard = len(rows_buf)
            total_split += n_shard
            if shard_path.exists():
                print(f"[{split_name}] skipping existing {shard_path.name} ({n_shard} imgs)")
                shard_idx += 1
                continue

            # Pre-allocate compact fp16 array for this shard only: (N_shard, 12, 3072) -> ~147 MB for 2k imgs
            shard_acts = np.empty((n_shard, num_layers, d_mlp), dtype=np.float16)
            label_a = np.empty(n_shard, dtype=np.int8)
            label_b = np.empty(n_shard, dtype=np.int8)
            captions: List[str] = []

            batch_buf: List[np.ndarray] = [np.empty(0) for _ in range(num_layers)]
            handles = []

            def _make_hook(l_idx: int):
                def _hook(_mod, _inp, out):
                    batch_buf[l_idx] = out.max(dim=1).values.detach().to(dtype=torch.float16, device="cpu").numpy()
                return _hook

            for l_idx in range(num_layers):
                handles.append(encoder_layers[l_idx].mlp.activation_fn.register_forward_hook(_make_hook(l_idx)))

            try:
                for start in range(0, n_shard, batch_size):
                    sub = rows_buf[start : start + batch_size]
                    imgs = []
                    for offset, row in enumerate(sub):
                        img = row["Image"]
                        if not isinstance(img, Image.Image):
                            img = Image.open(img)
                        imgs.append(img.convert("RGB"))
                        label_a[start + offset] = int(row["Label_A"])
                        label_b[start + offset] = int(row["Label_B"])
                        captions.append(str(row.get("Caption") or ""))

                    inputs = backbone.processor(images=imgs, return_tensors="pt")
                    pixel_values = inputs["pixel_values"].to(device=device, dtype=model_dtype)
                    backbone.vision_model(pixel_values=pixel_values)
                    for l_idx in range(num_layers):
                        shard_acts[start : start + len(sub), l_idx, :] = batch_buf[l_idx]
                    del imgs, inputs, pixel_values
            finally:
                for h in handles:
                    h.remove()

            np.savez_compressed(
                shard_path,
                activations=shard_acts,
                label_a=label_a,
                label_b=label_b,
                captions=np.asarray(captions, dtype=object),
            )
            print(f"[{split_name}] saved {shard_path.name} | shape={shard_acts.shape} | total={total_split}")
            del shard_acts, rows_buf
            gc.collect()
            shard_idx += 1

        summary["splits"][split_name] = {"num_images": total_split, "num_shards": shard_idx, "dir": str(split_dir)}

    save_json(summary, out_root / "harvest_manifest.json")
    return summary
