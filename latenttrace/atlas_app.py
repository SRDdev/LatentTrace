from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from .data import DEFACTIFY_GENERATOR_NAMES, VisionSample
from .models import VisionBackboneWrapper
from .utils import load_json


PRELOADED_NEURONS: List[Dict[str, Any]] = [
    {"id": "L5 #1493", "layer": 5, "neuron": 1493, "group": "Universal (2000-img)", "prior_observation": "AUROC 0.914 overall (0.890 animals, 0.921 unrelated); higher on real"},
    {"id": "L7 #1077", "layer": 7, "neuron": 1077, "group": "Universal (2000-img)", "prior_observation": "AUROC 0.913 overall (0.916 animals, 0.913 unrelated); higher on AI"},
    {"id": "L10 #275", "layer": 10, "neuron": 275, "group": "Universal (2000-img)", "prior_observation": "AUROC 0.909 overall (0.930 animals, 0.905 unrelated); higher on real"},
    {"id": "L10 #2323", "layer": 10, "neuron": 2323, "group": "Universal (2000-img)", "prior_observation": "AUROC 0.859 overall (0.852 animals, 0.862 unrelated); higher on AI"},
    {"id": "L6 #1875", "layer": 6, "neuron": 1875, "group": "Original (Dog-run)", "prior_observation": "AUROC 0.733 on 500-img test; higher on real"},
    {"id": "L7 #441", "layer": 7, "neuron": 441, "group": "Original (Dog-run)", "prior_observation": "AUROC 1.000 on 24 dogs, 0.747 on 500-img test; higher on AI"},
    {"id": "L8 #467", "layer": 8, "neuron": 467, "group": "Original (Dog-run)", "prior_observation": "AUROC 0.829 on 500-img test; higher on real"},
    {"id": "L9 #2077", "layer": 9, "neuron": 2077, "group": "Original (Dog-run)", "prior_observation": "AUROC 0.852 overall (0.919 animals, 0.836 unrelated); high on DALL-E 3"},
]


def _get_encoder_layers(backbone: VisionBackboneWrapper):
    vm = backbone.vision_model
    return vm.vision_model.encoder.layers if hasattr(vm, "vision_model") else vm.encoder.layers


def inspect_backbone_mlp_structure(backbone: VisionBackboneWrapper) -> List[Dict[str, Any]]:
    """Inspect actual per-layer MLP intermediate neuron counts and module paths."""
    layers = _get_encoder_layers(backbone)
    info: List[Dict[str, Any]] = []
    for idx, layer in enumerate(layers):
        n_neurons = int(layer.mlp.fc1.out_features)
        info.append(
            {
                "layer": idx,
                "module_path": f"vision_model.encoder.layers[{idx}].mlp.activation_fn",
                "activation_fn": type(layer.mlp.activation_fn).__name__,
                "num_neurons": n_neurons,
            }
        )
    return info


@dataclass
class ImageActivationRecord:
    image_hash: str
    label: str
    image: Image.Image
    grid_hw: Tuple[int, int]
    layer_patches: List[np.ndarray]  # len = num_layers, each (N_patches, D_L) float32
    cache_status: str                # "freshly_computed" or "cached"


class ActivationCache:
    """In-memory activation extractor & cache keyed by image content hash."""

    def __init__(self, backbone: VisionBackboneWrapper, device: torch.device):
        self.backbone = backbone
        self.device = device
        self._store: Dict[str, ImageActivationRecord] = {}
        self.layer_info = inspect_backbone_mlp_structure(backbone)

    @staticmethod
    def _hash_image(img: Image.Image) -> str:
        rgb = img.convert("RGB")
        return hashlib.sha1(rgb.tobytes()).hexdigest()[:16]

    @torch.no_grad()
    def get_or_extract(self, img: Image.Image, label: str = "uploaded") -> ImageActivationRecord:
        rgb = img.convert("RGB")
        h = self._hash_image(rgb)
        if h in self._store:
            rec = self._store[h]
            return ImageActivationRecord(
                image_hash=rec.image_hash,
                label=label or rec.label,
                image=rec.image,
                grid_hw=rec.grid_hw,
                layer_patches=rec.layer_patches,
                cache_status="cached",
            )

        encoder_layers = _get_encoder_layers(self.backbone)
        captured: List[Optional[np.ndarray]] = [None] * len(encoder_layers)
        handles = []

        def _make_hook(l_idx: int):
            def _hook(_mod, _inp, out):
                captured[l_idx] = out[0].detach().float().cpu().numpy()
            return _hook

        for idx, layer in enumerate(encoder_layers):
            handles.append(layer.mlp.activation_fn.register_forward_hook(_make_hook(idx)))

        model_dtype = next(self.backbone.vision_model.parameters()).dtype
        try:
            inputs = self.backbone.processor(images=[rgb], return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=self.device, dtype=model_dtype)
            self.backbone.vision_model(pixel_values=pixel_values)
        finally:
            for handle in handles:
                handle.remove()

        layer_patches = [arr for arr in captured if arr is not None]
        n_patches = layer_patches[0].shape[0]
        side = int(math.isqrt(n_patches))
        grid_hw = (side, side) if side * side == n_patches else (1, n_patches)

        rec = ImageActivationRecord(
            image_hash=h,
            label=label,
            image=rgb,
            grid_hw=grid_hw,
            layer_patches=layer_patches,
            cache_status="freshly_computed",
        )
        self._store[h] = rec
        return rec


def build_dataset_catalog(
    samples: Optional[Sequence[VisionSample]] = None,
    stress_dir: str | Path = "outputs/stress_test_2000",
) -> Tuple[List[str], Dict[str, Image.Image]]:
    """Collect reusable images from existing notebook samples and saved failure-gallery items."""
    choices: List[str] = []
    img_map: Dict[str, Image.Image] = {}

    # 1. Saved 12 failure-gallery cases from run_2000_stress_test if present
    fg_json = Path(stress_dir) / "failure_gallery_items.json"
    if fg_json.exists():
        items = load_json(fg_json)
        for item in items:
            p = Path(item["path"])
            if p.exists():
                key = f"[FailureGallery] {item['label']}"
                choices.append(key)
                img_map[key] = Image.open(p).convert("RGB")

    # 2. Existing dog/dataset samples in memory
    if samples:
        for idx, s in enumerate(samples):
            tag = "REAL" if s.label_a == 0 else "AI"
            gen = DEFACTIFY_GENERATOR_NAMES[s.label_b] if s.label_b < len(DEFACTIFY_GENERATOR_NAMES) else str(s.label_b)
            key = f"[Dataset #{idx}] {tag} | {gen} | {s.caption[:40]}"
            choices.append(key)
            img_map[key] = s.image.convert("RGB")

    return choices, img_map


def _aggregate_layer_vectors(layer_patches: Sequence[np.ndarray], agg_mode: str = "max") -> List[np.ndarray]:
    vecs: List[np.ndarray] = []
    for arr in layer_patches:
        vecs.append(arr.max(axis=0) if agg_mode == "max" else arr.mean(axis=0))
    return vecs


def _scale_vectors(
    raw_vecs: Sequence[np.ndarray],
    norm_mode: str = "raw",
    scale_scope: str = "global",
    clip_pct: float = 100.0,
) -> List[np.ndarray]:
    """Scale activations purely for display without mutating raw_vecs."""
    if clip_pct < 100.0:
        if scale_scope == "global":
            all_vals = np.concatenate(raw_vecs)
            lo, hi = np.percentile(all_vals, [100.0 - clip_pct, clip_pct])
            clipped = [np.clip(v, lo, hi) for v in raw_vecs]
        else:
            clipped = [np.clip(v, *np.percentile(v, [100.0 - clip_pct, clip_pct])) for v in raw_vecs]
    else:
        clipped = [v.copy() for v in raw_vecs]

    if norm_mode == "raw":
        return clipped
    if scale_scope == "global":
        all_v = np.concatenate(clipped)
        if norm_mode == "z_score":
            mu, sd = float(all_v.mean()), max(float(all_v.std()), 1e-6)
            return [(v - mu) / sd for v in clipped]
        lo, hi = float(all_v.min()), float(all_v.max())
        denom = max(hi - lo, 1e-6)
        return [(v - lo) / denom for v in clipped]

    scaled: List[np.ndarray] = []
    for v in clipped:
        if norm_mode == "z_score":
            scaled.append((v - float(v.mean())) / max(float(v.std()), 1e-6))
        else:
            lo, hi = float(v.min()), float(v.max())
            scaled.append((v - lo) / max(hi - lo, 1e-6))
    return scaled


def render_neuron_atlas_figure(
    rec: ImageActivationRecord,
    selected_layer: int,
    selected_neuron: int,
    agg_mode: str = "max",
    norm_mode: str = "raw",
    scale_scope: str = "per_layer",
    clip_pct: float = 99.5,
    colorscale: str = "Inferno",
):
    """Build a performant Plotly heatmap atlas across all layers with varying column heights."""
    import plotly.graph_objects as go

    raw_vecs = _aggregate_layer_vectors(rec.layer_patches, agg_mode=agg_mode)
    disp_vecs = _scale_vectors(raw_vecs, norm_mode=norm_mode, scale_scope=scale_scope, clip_pct=clip_pct)

    n_layers = len(raw_vecs)
    max_d = max(v.shape[0] for v in raw_vecs)
    z_mat = np.full((max_d, n_layers), np.nan, dtype=np.float32)
    custom = np.empty((max_d, n_layers), dtype=object)

    for l_idx in range(n_layers):
        d_l = raw_vecs[l_idx].shape[0]
        z_mat[:d_l, l_idx] = disp_vecs[l_idx]
        for n_idx in range(d_l):
            custom[n_idx, l_idx] = (
                f"Layer {l_idx} | Neuron #{n_idx}<br>"
                f"Raw ({agg_mode}): {raw_vecs[l_idx][n_idx]:.4f}<br>"
                f"Display ({norm_mode}/{scale_scope}): {disp_vecs[l_idx][n_idx]:.4f}"
            )

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            z=z_mat,
            x=[f"L{i}" for i in range(n_layers)],
            y=list(range(max_d)),
            colorscale=colorscale,
            hoverongaps=False,
            text=custom,
            hoverinfo="text",
            colorbar=dict(title=f"{norm_mode} ({agg_mode})"),
        )
    )

    # Highlight the 8 preloaded investigation neurons
    fig.add_trace(
        go.Scatter(
            x=[f"L{item['layer']}" for item in PRELOADED_NEURONS if item["layer"] < n_layers],
            y=[item["neuron"] for item in PRELOADED_NEURONS if item["layer"] < n_layers],
            mode="markers",
            marker=dict(symbol="diamond-open", size=11, color="#22d3ee", line=dict(width=2)),
            name="Preloaded 8 Neurons",
            text=[f"{item['id']} ({item['group']})" for item in PRELOADED_NEURONS if item["layer"] < n_layers],
            hoverinfo="text",
        )
    )

    # Highlight currently selected neuron
    if 0 <= selected_layer < n_layers:
        fig.add_trace(
            go.Scatter(
                x=[f"L{selected_layer}"],
                y=[selected_neuron],
                mode="markers",
                marker=dict(symbol="circle-open", size=16, color="#4ade80", line=dict(width=3)),
                name=f"Selected L{selected_layer} #{selected_neuron}",
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        title=f"SigLIP 2 MLP Neuron Activation Atlas — {rec.label} ({rec.cache_status})",
        xaxis_title="Transformer Layer",
        yaxis_title="MLP Neuron Index",
        height=760,
        margin=dict(l=60, r=20, t=50, b=40),
        template="plotly_dark",
    )
    return fig


def render_patch_inspector_figure(
    rec: ImageActivationRecord,
    layer: int,
    neuron: int,
    view_mode: str = "Overlay",
    colorscale: str = "Inferno",
):
    """Render patch-level spatial activation for a single (layer, neuron) with exact hover coordinates."""
    import plotly.graph_objects as go

    patch_vals = rec.layer_patches[layer][:, neuron]  # (N_patches,)
    gh, gw = rec.grid_hw
    grid = patch_vals.reshape(gh, gw) if gh * gw == patch_vals.size else patch_vals[None, :]

    img_resized = rec.image.resize((224, 224), Image.Resampling.BILINEAR)
    img_arr = np.asarray(img_resized, dtype=np.uint8)

    fig = go.Figure()
    if view_mode in {"Original Image", "Overlay"}:
        fig.add_trace(go.Image(z=img_arr))

    if view_mode != "Original Image":
        if view_mode == "Overlay":
            hm_img = Image.fromarray(grid.astype(np.float32)).resize((224, 224), Image.Resampling.BILINEAR)
            z_disp = np.asarray(hm_img, dtype=np.float32)
            fig.add_trace(
                go.Heatmap(
                    z=z_disp,
                    colorscale=colorscale,
                    opacity=0.52,
                    showscale=True,
                    hovertemplate="x=%{x}, y=%{y}<br>Interp Act=%{z:.4f}<extra></extra>",
                )
            )
        else:
            hover_txt = np.empty_like(grid, dtype=object)
            for r in range(grid.shape[0]):
                for c in range(grid.shape[1]):
                    hover_txt[r, c] = f"Patch ({r},{c})<br>Raw Act: {grid[r, c]:.4f}"
            fig.add_trace(
                go.Heatmap(
                    z=grid,
                    colorscale=colorscale,
                    text=hover_txt,
                    hoverinfo="text",
                    xgap=1 if view_mode == "Patch Grid" else 0,
                    ygap=1 if view_mode == "Patch Grid" else 0,
                )
            )

    fig.update_yaxes(autorange="reversed", showticklabels=False)
    fig.update_xaxes(showticklabels=False)
    fig.update_layout(
        title=f"L{layer} MLP #{neuron} — {view_mode} | max={patch_vals.max():.4f}, mean={patch_vals.mean():.4f}",
        height=660,
        margin=dict(l=10, r=10, t=45, b=10),
        template="plotly_dark",
    )
    return fig


def render_comparison_figure(
    rec_a: ImageActivationRecord,
    rec_b: ImageActivationRecord,
    layer: int,
    neuron: int,
    colorscale: str = "Inferno",
):
    """Compare Image A vs Image B patch maps, B - A difference, and patch distribution for the same neuron."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    va = rec_a.layer_patches[layer][:, neuron]
    vb = rec_b.layer_patches[layer][:, neuron]
    gh_a, gw_a = rec_a.grid_hw
    gh_b, gw_b = rec_b.grid_hw
    ga = va.reshape(gh_a, gw_a) if gh_a * gw_a == va.size else va[None, :]
    gb = vb.reshape(gh_b, gw_b) if gh_b * gw_b == vb.size else vb[None, :]
    diff = gb - ga if ga.shape == gb.shape else gb

    vmin = float(min(ga.min(), gb.min()))
    vmax = float(max(ga.max(), gb.max()))

    fig = make_subplots(
        rows=1,
        cols=4,
        subplot_titles=(
            f"Image A (max={va.max():.2f})",
            f"Image B (max={vb.max():.2f})",
            "Diff (B - A)",
            "Patch Distribution",
        ),
    )
    fig.add_trace(go.Heatmap(z=ga, zmin=vmin, zmax=vmax, colorscale=colorscale, showscale=False), row=1, col=1)
    fig.add_trace(go.Heatmap(z=gb, zmin=vmin, zmax=vmax, colorscale=colorscale, showscale=False), row=1, col=2)
    fig.add_trace(go.Heatmap(z=diff, colorscale="RdBu", zmid=0.0, showscale=True), row=1, col=3)
    fig.add_trace(go.Histogram(x=va, name="Image A", opacity=0.65), row=1, col=4)
    fig.add_trace(go.Histogram(x=vb, name="Image B", opacity=0.65), row=1, col=4)

    for c in (1, 2, 3):
        fig.update_yaxes(autorange="reversed", showticklabels=False, row=1, col=c)
        fig.update_xaxes(showticklabels=False, row=1, col=c)

    fig.update_layout(
        title=f"Image A vs Image B Comparison — L{layer} MLP #{neuron} (diff max={vb.max() - va.max():+.4f}, mean={vb.mean() - va.mean():+.4f})",
        barmode="overlay",
        height=560,
        margin=dict(l=20, r=20, t=55, b=20),
        template="plotly_dark",
    )
    return fig


def build_preloaded_table(rec_a: ImageActivationRecord, rec_b: Optional[ImageActivationRecord] = None) -> List[List[Any]]:
    """Build rows for the 8 preloaded investigation neurons with raw activations on Image A & B."""
    rows: List[List[Any]] = []
    for item in PRELOADED_NEURONS:
        li, ni = item["layer"], item["neuron"]
        if li >= len(rec_a.layer_patches) or ni >= rec_a.layer_patches[li].shape[1]:
            continue
        va = rec_a.layer_patches[li][:, ni]
        a_max, a_mean = float(va.max()), float(va.mean())
        if rec_b is not None:
            vb = rec_b.layer_patches[li][:, ni]
            b_max, b_mean = float(vb.max()), float(vb.mean())
            diff_str = f"{b_max - a_max:+.3f}"
            b_str = f"{b_max:.3f} / {b_mean:.3f}"
        else:
            b_str = "-"
            diff_str = "-"
        rows.append([item["id"], li, ni, item["prior_observation"], f"{a_max:.3f} / {a_mean:.3f}", b_str, diff_str])
    return rows


def create_gradio_atlas_app(
    backbone: VisionBackboneWrapper,
    samples: Optional[Sequence[VisionSample]] = None,
    stress_dir: str | Path = "outputs/stress_test_2000",
    device: Optional[torch.device] = None,
):
    """Build the Gradio Blocks Interactive Neuron Activation Atlas & Live Image Experiment UI."""
    import gradio as gr

    dev = device or next(backbone.vision_model.parameters()).device
    cache = ActivationCache(backbone, device=dev)
    choices, img_map = build_dataset_catalog(samples=samples, stress_dir=stress_dir)
    default_a = img_map[choices[0]] if choices else Image.new("RGB", (224, 224), color=(120, 120, 120))
    default_b = img_map[choices[min(1, len(choices) - 1)]] if choices else default_a

    def _resolve_image(uploaded: Optional[Image.Image], choice: Optional[str], fallback: Image.Image, tag: str) -> Tuple[Image.Image, str]:
        if uploaded is not None:
            return uploaded.convert("RGB"), f"Uploaded {tag}"
        if choice and choice in img_map:
            return img_map[choice], choice
        return fallback, tag

    def _update_all(
        up_a, choice_a, up_b, choice_b,
        layer, neuron,
        agg_mode, norm_mode, scale_scope, clip_pct, colorscale, view_mode,
    ):
        img_a, lbl_a = _resolve_image(up_a, choice_a, default_a, "Image A")
        img_b, lbl_b = _resolve_image(up_b, choice_b, default_b, "Image B")

        rec_a = cache.get_or_extract(img_a, label=lbl_a)
        rec_b = cache.get_or_extract(img_b, label=lbl_b)

        l_idx = max(0, min(int(layer), len(rec_a.layer_patches) - 1))
        n_idx = max(0, min(int(neuron), rec_a.layer_patches[l_idx].shape[1] - 1))

        atlas_fig = render_neuron_atlas_figure(rec_a, l_idx, n_idx, agg_mode, norm_mode, scale_scope, float(clip_pct), colorscale)
        patch_fig = render_patch_inspector_figure(rec_a, l_idx, n_idx, view_mode=view_mode, colorscale=colorscale)
        comp_fig = render_comparison_figure(rec_a, rec_b, l_idx, n_idx, colorscale=colorscale)
        table_rows = build_preloaded_table(rec_a, rec_b)

        va = rec_a.layer_patches[l_idx][:, n_idx]
        vb = rec_b.layer_patches[l_idx][:, n_idx]
        mod_path = cache.layer_info[l_idx]["module_path"]
        stats_md = (
            f"**Selected:** `Layer {l_idx} — Neuron #{n_idx}` | **Module:** `{mod_path}`  \n"
            f"**Image A ({rec_a.cache_status}):** max=`{va.max():.4f}`, mean=`{va.mean():.4f}`, min=`{va.min():.4f}`, std=`{va.std():.4f}`, active(>0)=`{int((va > 0).sum())}/{va.size}`  \n"
            f"**Image B ({rec_b.cache_status}):** max=`{vb.max():.4f}`, mean=`{vb.mean():.4f}`, min=`{vb.min():.4f}`, **Diff (B - A) max=`{vb.max() - va.max():+.4f}`**"
        )
        return img_a, img_b, stats_md, atlas_fig, patch_fig, comp_fig, table_rows

    def _on_table_select(evt, table_data):
        row = table_data.iloc[evt.index[0]] if hasattr(table_data, "iloc") else table_data[evt.index[0]]
        return int(row[1]), int(row[2])

    _on_table_select.__annotations__ = {"evt": gr.SelectData}

    with gr.Blocks(title="LatentTrace — SigLIP 2 Interactive Neuron Atlas") as demo:
        gr.Markdown("# LatentTrace: Interactive SigLIP 2 Neuron Activation Atlas")
        with gr.Row():
            choice_a = gr.Dropdown(choices=choices, value=choices[0] if choices else None, label="Image A (Dataset / Failure Gallery)", scale=2)
            choice_b = gr.Dropdown(choices=choices, value=choices[min(1, len(choices) - 1)] if choices else None, label="Image B (Dataset / Failure Gallery)", scale=2)
            layer_in = gr.Number(value=7, precision=0, label="Layer (0..11)", scale=1)
            neuron_in = gr.Number(value=1077, precision=0, label="MLP Neuron (0..3071)", scale=1)
            run_btn = gr.Button("Extract & Update", variant="primary", scale=1)

        stats_out = gr.Markdown()

        with gr.Tabs():
            with gr.Tab("1. Full Neuron Atlas"):
                with gr.Row():
                    agg_mode = gr.Radio(["max", "mean"], value="max", label="Patch Aggregation")
                    norm_mode = gr.Radio(["raw", "z_score", "min_max"], value="raw", label="Activation Scaling")
                    scale_scope = gr.Radio(["per_layer", "global"], value="per_layer", label="Scaling Scope")
                    clip_pct = gr.Slider(95.0, 100.0, value=99.5, step=0.5, label="Percentile Clipping")
                    colorscale = gr.Dropdown(["Inferno", "Viridis", "Plasma", "RdBu"], value="Inferno", label="Colorscale")
                atlas_plot = gr.Plot(label="Full Layer-by-Layer MLP Neuron Activation Atlas")

            with gr.Tab("2. Patch Spatial Inspector"):
                view_mode = gr.Radio(["Overlay", "Heatmap", "Patch Grid", "Original Image"], value="Overlay", label="Patch Inspector View")
                patch_plot = gr.Plot(label="Patch-Level Spatial Inspector (Image A)")

            with gr.Tab("3. Image A vs B Comparison"):
                comp_plot = gr.Plot(label="Image A vs Image B Comparison & Distribution")

            with gr.Tab("4. Upload Images & Preloaded 8 Neurons"):
                with gr.Row():
                    with gr.Column():
                        up_a = gr.Image(type="pil", label="Upload Custom Image A")
                        prev_a = gr.Image(label="Active Image A", height=220)
                    with gr.Column():
                        up_b = gr.Image(type="pil", label="Upload Custom Image B")
                        prev_b = gr.Image(label="Active Image B", height=220)
                gr.Markdown("### Preloaded Investigation Neurons (Click any row to jump to that neuron)")
                preloaded_df = gr.Dataframe(
                    headers=["ID", "Layer", "Neuron", "Prior Observation", "Image A (max / mean)", "Image B (max / mean)", "Diff (B - A)"],
                    interactive=False,
                )

        all_inputs = [up_a, choice_a, up_b, choice_b, layer_in, neuron_in, agg_mode, norm_mode, scale_scope, clip_pct, colorscale, view_mode]
        all_outputs = [prev_a, prev_b, stats_out, atlas_plot, patch_plot, comp_plot, preloaded_df]

        run_btn.click(_update_all, inputs=all_inputs, outputs=all_outputs)
        for ctrl in [choice_a, choice_b, layer_in, neuron_in, agg_mode, norm_mode, scale_scope, clip_pct, colorscale, view_mode]:
            ctrl.change(_update_all, inputs=all_inputs, outputs=all_outputs)
        preloaded_df.select(_on_table_select, inputs=[preloaded_df], outputs=[layer_in, neuron_in])
        demo.load(_update_all, inputs=all_inputs, outputs=all_outputs)

    return demo
