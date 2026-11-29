from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score

from .data import DEFACTIFY_GENERATOR_NAMES
from .utils import clip_text


_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "with", "for", "by", "is", "are", "was", "were",
    "it", "its", "this", "that", "as", "from", "into", "over", "under", "near", "up", "down",
}


def pool_patch_latents(
    flat_latents: torch.Tensor,
    sample_ids: torch.Tensor,
    num_samples: int,
    strategy: str = "topk_mean",
    top_k_patches: int = 4,
) -> torch.Tensor:
    """Pool patch-level SAE latents (N_tokens, M) into image-level vectors (num_samples, M)."""
    m = flat_latents.size(-1)
    pooled = torch.zeros(num_samples, m, dtype=torch.float32)
    lat_f = flat_latents.float()
    for sid in range(num_samples):
        mask = sample_ids == sid
        if not mask.any():
            continue
        p_vecs = lat_f[mask]
        if strategy == "max":
            pooled[sid] = p_vecs.max(dim=0).values
        elif strategy == "topk_mean":
            k = min(top_k_patches, p_vecs.size(0))
            pooled[sid] = torch.topk(p_vecs, k=k, dim=0).values.mean(dim=0)
        else:
            pooled[sid] = p_vecs.mean(dim=0)
    return pooled


def train_forensic_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    eval_x: torch.Tensor,
    eval_y: torch.Tensor,
    num_labels: int,
    class_names: Sequence[str],
    device: torch.device,
    epochs: int = 25,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
) -> Tuple[nn.Linear, Dict[str, Any]]:
    """Train a linear detector head on pooled SAE latents and report forensic metrics."""
    probe = nn.Linear(train_x.size(-1), num_labels).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_x.float(), train_y.long()),
        batch_size=64,
        shuffle=True,
    )

    for _ in range(epochs):
        probe.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            loss = loss_fn(probe(bx), by)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    probe.eval()
    with torch.no_grad():
        train_logits = probe(train_x.float().to(device)).cpu()
        eval_logits = probe(eval_x.float().to(device)).cpu()
        train_acc = float((train_logits.argmax(dim=-1) == train_y).float().mean().item())
        eval_preds = eval_logits.argmax(dim=-1)
        eval_acc = float((eval_preds == eval_y).float().mean().item())
        eval_probs = torch.softmax(eval_logits, dim=-1).numpy()

    y_np = eval_y.numpy()
    p_np = eval_preds.numpy()
    metrics: Dict[str, Any] = {
        "train_accuracy": train_acc,
        "eval_accuracy": eval_acc,
        "weight_norm": float(probe.weight.norm().item()),
        "bias_norm": float(probe.bias.norm().item()) if probe.bias is not None else 0.0,
    }

    if num_labels == 2:
        has_both = len(np.unique(y_np)) > 1
        metrics["eval_auroc"] = float(roc_auc_score(y_np, eval_probs[:, 1])) if has_both else 0.5
        metrics["eval_ap"] = float(average_precision_score(y_np, eval_probs[:, 1])) if has_both else 0.0
        metrics["eval_f1"] = float(f1_score(y_np, p_np, zero_division=0))
    else:
        metrics["eval_macro_f1"] = float(f1_score(y_np, p_np, average="macro", zero_division=0))
        labels_idx = list(range(num_labels))
        prec, rec, f1_arr, sup = precision_recall_fscore_support(y_np, p_np, labels=labels_idx, zero_division=0)
        per_class = {}
        for idx, cname in enumerate(class_names):
            per_class[cname] = {
                "precision": float(prec[idx]),
                "recall": float(rec[idx]),
                "f1": float(f1_arr[idx]),
                "support": int(sup[idx]),
            }
        metrics["per_class"] = per_class
        metrics["confusion_matrix"] = confusion_matrix(y_np, p_np, labels=labels_idx).tolist()

    return probe.cpu(), metrics


def _caption_pmi(
    captions: Sequence[str],
    active_sample_mask: np.ndarray,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Compute top enriched caption words via Pointwise Mutual Information when a feature fires."""
    total_docs = len(captions)
    n_pos = int(active_sample_mask.sum())
    if total_docs == 0 or n_pos == 0:
        return []

    bg_counts: Counter[str] = Counter()
    fg_counts: Counter[str] = Counter()
    for idx, cap in enumerate(captions):
        words = {w for w in re.findall(r"[a-z]{3,}", cap.lower()) if w not in _STOPWORDS}
        bg_counts.update(words)
        if active_sample_mask[idx]:
            fg_counts.update(words)

    scored: List[Tuple[float, str, int]] = []
    for word, fg_c in fg_counts.items():
        if fg_c < 2 and n_pos >= 5:
            continue
        p_w_fg = fg_c / max(n_pos, 1)
        p_w_bg = bg_counts[word] / max(total_docs, 1)
        pmi = math.log2((p_w_fg + 1e-6) / (p_w_bg + 1e-6))
        scored.append((pmi, word, fg_c))
    scored.sort(reverse=True)
    return [{"word": w, "pmi": round(p, 3), "count": c} for p, w, c in scored[:top_k]]


def build_forensic_taxonomy_and_dossiers(
    flat_latents: torch.Tensor,
    pooled_latents: torch.Tensor,
    sample_ids: torch.Tensor,
    patch_coords: torch.Tensor,
    patch_stats: torch.Tensor,
    label_a: torch.Tensor,
    label_b: torch.Tensor,
    captions: Sequence[str],
    thumbnail_paths: Sequence[Optional[str]],
    probe_bin: Optional[nn.Linear],
    w_dec: torch.Tensor,
    w_enc: torch.Tensor,
    drift: Optional[torch.Tensor] = None,
    pre_ft_real_freq: Optional[torch.Tensor] = None,
    generator_names: Sequence[str] = DEFACTIFY_GENERATOR_NAMES,
    top_dossiers: int = 60,
    top_examples: int = 8,
    drift_threshold: float = 0.05,
) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Classify every active SAE feature into semantic vs. forensic taxonomy and build rich dossiers."""
    m = pooled_latents.size(-1)
    y_a = label_a.numpy()
    y_b = label_b.numpy()
    pooled_np = pooled_latents.float().numpy()

    real_mask = y_a == 0
    fake_mask = y_a == 1
    mean_real = pooled_np[real_mask].mean(axis=0) if real_mask.any() else np.zeros(m)
    mean_fake = pooled_np[fake_mask].mean(axis=0) if fake_mask.any() else np.zeros(m)

    if probe_bin is not None:
        w_diff = (probe_bin.weight[1] - probe_bin.weight[0]).detach().cpu().numpy()
    else:
        w_diff = np.sign(mean_fake - mean_real)
    attribution = w_diff * (mean_fake - mean_real)

    # Global patch-stats z-score baseline for relative forensic characterization
    ps_np = patch_stats.float().numpy() if patch_stats.numel() else np.zeros((flat_latents.size(0), 4))
    ps_mean = ps_np.mean(axis=0) if len(ps_np) else np.zeros(4)
    ps_std = np.maximum(ps_np.std(axis=0), 1e-6) if len(ps_np) else np.ones(4)

    # Generator-level mean activations (num_gens, M)
    n_gens = len(generator_names)
    gen_means = np.zeros((n_gens, m), dtype=np.float32)
    for g_idx in range(n_gens):
        g_m = y_b == g_idx
        if g_m.any():
            gen_means[g_idx] = pooled_np[g_m].mean(axis=0)

    has_both_a = len(np.unique(y_a)) > 1
    w_dec_cpu = w_dec.detach().cpu().float()
    w_enc_cpu = w_enc.detach().cpu().float()

    taxonomy: Dict[int, Dict[str, Any]] = {}
    counts = Counter()

    for j in range(m):
        col = pooled_np[:, j]
        fire_rate = float((col > 0).mean())
        if fire_rate == 0.0:
            taxonomy[j] = {"feature_index": j, "category": "dead", "dominant_generator": "none", "attribution": 0.0, "auroc": 0.5, "drift": 0.0}
            counts["dead"] += 1
            continue

        auc = float(roc_auc_score(y_a, col)) if has_both_a and col.std() > 1e-8 else 0.5
        fake_auroc = auc
        drift_j = float(drift[j].item()) if drift is not None else 0.0
        pre_freq_j = float(pre_ft_real_freq[j].item()) if pre_ft_real_freq is not None else float((col[real_mask] > 0).mean() if real_mask.any() else 0.0)

        # Generator specificity on fake generators (indices 1..)
        fake_gen_vals = gen_means[1:, j] if n_gens > 1 else np.zeros(1)
        sorted_g = np.sort(fake_gen_vals)[::-1]
        best_g_idx = int(np.argmax(fake_gen_vals)) + 1 if n_gens > 1 else 0
        spec_ratio = float(sorted_g[0] / max(sorted_g[1], 1e-6)) if len(sorted_g) > 1 and sorted_g[0] > 0 else 1.0
        dom_gen = generator_names[best_g_idx] if best_g_idx < len(generator_names) else str(best_g_idx)

        is_forensic_selective = abs(fake_auroc - 0.5) >= 0.12 or abs(attribution[j]) > 0.02
        if is_forensic_selective and spec_ratio >= 1.8 and fake_gen_vals[best_g_idx - 1] > mean_real[j] * 1.2:
            category = "generator_signature"
        elif is_forensic_selective and (drift_j >= drift_threshold or pre_freq_j < 0.05):
            category = "repurposed_forensic"
        elif is_forensic_selective:
            category = "repurposed_forensic"
        else:
            category = "retained_semantic"
            dom_gen = "real_coco" if mean_real[j] >= mean_fake[j] else "shared_semantic"

        counts[category] += 1
        taxonomy[j] = {
            "feature_index": j,
            "category": category,
            "dominant_generator": dom_gen,
            "specificity_ratio": round(spec_ratio, 3),
            "attribution": float(attribution[j]),
            "auroc": float(fake_auroc),
            "drift": drift_j,
            "pre_ft_real_freq": pre_freq_j,
            "fire_rate": fire_rate,
            "mean_real": float(mean_real[j]),
            "mean_fake": float(mean_fake[j]),
        }

    # Select top dossiers across forensic, generator_signature, and retained_semantic
    active_ids = [j for j, info in taxonomy.items() if info["category"] != "dead"]
    by_attr = sorted(active_ids, key=lambda j: abs(taxonomy[j]["attribution"]), reverse=True)
    by_sem = sorted(
        [j for j in active_ids if taxonomy[j]["category"] == "retained_semantic"],
        key=lambda j: taxonomy[j]["fire_rate"],
        reverse=True,
    )
    selected: List[int] = []
    for j in by_attr[: max(1, (top_dossiers * 3) // 4)] + by_sem[: max(1, top_dossiers // 4)]:
        if j not in selected:
            selected.append(j)
        if len(selected) >= top_dossiers:
            break

    dossiers: List[Dict[str, Any]] = []
    flat_f = flat_latents.float()
    for j in selected:
        info = taxonomy[j]
        vals = flat_f[:, j]
        k_ex = min(top_examples, int((vals > 0).sum().item()))
        examples = []
        patch_z = np.zeros(4, dtype=np.float32)
        if k_ex > 0:
            top_v, top_pos = torch.topk(vals, k=k_ex)
            patch_z = ((ps_np[top_pos.numpy()] - ps_mean) / ps_std).mean(axis=0)
            for v, pos in zip(top_v.tolist(), top_pos.tolist()):
                sid = int(sample_ids[pos].item())
                rc = patch_coords[pos].tolist() if patch_coords.numel() else [0, 0]
                la = int(label_a[sid].item())
                lb = int(label_b[sid].item())
                examples.append(
                    {
                        "sample_id": sid,
                        "patch_row": int(rc[0]),
                        "patch_col": int(rc[1]),
                        "label_a": "fake" if la == 1 else "real",
                        "generator": generator_names[lb] if lb < len(generator_names) else str(lb),
                        "caption": clip_text(captions[sid], 120) if sid < len(captions) else "",
                        "thumbnail_path": thumbnail_paths[sid] if sid < len(thumbnail_paths) else None,
                        "activation": float(v),
                    }
                )

        # Caption PMI on samples where pooled feature > 0
        concepts = _caption_pmi(captions, pooled_np[:, j] > 0)
        info["top_concepts"] = [c["word"] for c in concepts]

        # Top raw SigLIP neurons linked to this SAE latent
        dec_col = w_dec_cpu[:, j].abs()
        enc_row = w_enc_cpu[j, :].abs()
        top_n_vals, top_n_idx = torch.topk(dec_col, k=min(5, dec_col.size(0)))
        neuron_lineage = [
            {
                "neuron_index": int(n_idx),
                "decoder_weight": float(w_dec_cpu[n_idx, j].item()),
                "encoder_weight": float(w_enc_cpu[j, n_idx].item()),
                "abs_decoder": float(n_val),
            }
            for n_val, n_idx in zip(top_n_vals.tolist(), top_n_idx.tolist())
        ]

        dossiers.append(
            {
                **info,
                "top_concepts": concepts,
                "patch_signal_zscore": {
                    "high_freq_fft": round(float(patch_z[0]), 3),
                    "laplacian_sharpness": round(float(patch_z[1]), 3),
                    "rgb_channel_corr": round(float(patch_z[2]), 3),
                    "edge_density": round(float(patch_z[3]), 3),
                },
                "generator_means": {
                    generator_names[g]: round(float(gen_means[g, j]), 4) for g in range(n_gens)
                },
                "neuron_lineage": neuron_lineage,
                "top_examples": examples,
            }
        )

    summary = {
        "counts": dict(counts),
        "active_features": len(active_ids),
        "total_features": m,
        "top_forensic_features": [j for j in by_attr[:10] if taxonomy[j]["category"] in {"repurposed_forensic", "generator_signature"}],
    }
    return taxonomy, dossiers, summary


@torch.no_grad()
def run_causal_intervention(
    probe: nn.Linear,
    pooled_eval: torch.Tensor,
    eval_label_a: torch.Tensor,
    ranked_forensic_features: Sequence[int],
    device: torch.device,
    k_list: Sequence[int] = (1, 3, 5, 10, 25),
    n_random_trials: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure Fake->Real flip rate and AUROC drop under targeted vs. random ablation, plus Real->Fake steering."""
    probe = probe.to(device).eval()
    x = pooled_eval.float().to(device)
    y = eval_label_a.numpy()
    has_both = len(np.unique(y)) > 1

    base_logits = probe(x).cpu()
    base_probs = torch.softmax(base_logits, dim=-1)[:, 1].numpy()
    base_preds = base_logits.argmax(dim=-1).numpy()
    base_acc = float((base_preds == y).mean())
    base_auroc = float(roc_auc_score(y, base_probs)) if has_both else 0.5

    fake_tp_mask = (y == 1) & (base_preds == 1)
    real_tn_mask = (y == 0) & (base_preds == 0)

    active_pool = [int(i) for i in torch.nonzero((pooled_eval > 0).any(dim=0), as_tuple=False).squeeze(-1).tolist()]
    rng = np.random.default_rng(seed)

    sweep: List[Dict[str, Any]] = []
    for k in k_list:
        k_eff = min(int(k), len(ranked_forensic_features))
        if k_eff == 0:
            continue
        target_idx = list(ranked_forensic_features[:k_eff])
        x_abl = x.clone()
        x_abl[:, target_idx] = 0.0
        logits_abl = probe(x_abl).cpu()
        probs_abl = torch.softmax(logits_abl, dim=-1)[:, 1].numpy()
        preds_abl = logits_abl.argmax(dim=-1).numpy()
        acc_abl = float((preds_abl == y).mean())
        auroc_abl = float(roc_auc_score(y, probs_abl)) if has_both else 0.5
        flip_rate = float((preds_abl[fake_tp_mask] == 0).mean()) if fake_tp_mask.any() else 0.0
        logit_shift = float((base_logits - logits_abl).abs().mean().item())

        # Random-feature control
        rand_flips, rand_aurocs = [], []
        if len(active_pool) >= k_eff:
            for _ in range(n_random_trials):
                r_idx = rng.choice(active_pool, size=k_eff, replace=False).tolist()
                x_r = x.clone()
                x_r[:, r_idx] = 0.0
                l_r = probe(x_r).cpu()
                p_r = torch.softmax(l_r, dim=-1)[:, 1].numpy()
                pr_r = l_r.argmax(dim=-1).numpy()
                rand_flips.append(float((pr_r[fake_tp_mask] == 0).mean()) if fake_tp_mask.any() else 0.0)
                rand_aurocs.append(float(roc_auc_score(y, p_r)) if has_both else 0.5)

        sweep.append(
            {
                "k_ablated": k_eff,
                "targeted_fake_to_real_flip_rate": flip_rate,
                "targeted_auroc": auroc_abl,
                "targeted_auroc_drop": base_auroc - auroc_abl,
                "targeted_accuracy": acc_abl,
                "mean_logit_shift": logit_shift,
                "random_flip_rate_mean": float(np.mean(rand_flips)) if rand_flips else 0.0,
                "random_flip_rate_std": float(np.std(rand_flips)) if rand_flips else 0.0,
                "random_auroc_mean": float(np.mean(rand_aurocs)) if rand_aurocs else base_auroc,
            }
        )

    # Steering (clamping top forensic features onto Real images)
    steering_flip_rate = 0.0
    steer_k = min(10, len(ranked_forensic_features))
    if steer_k > 0 and real_tn_mask.any() and (y == 1).any():
        steer_idx = list(ranked_forensic_features[:steer_k])
        fake_vals = pooled_eval[y == 1][:, steer_idx]
        clamp_vals = torch.quantile(fake_vals.float(), 0.95, dim=0).to(device)
        x_steer = x.clone()
        x_steer[:, steer_idx] = torch.maximum(x_steer[:, steer_idx], clamp_vals.unsqueeze(0))
        preds_steer = probe(x_steer).cpu().argmax(dim=-1).numpy()
        steering_flip_rate = float((preds_steer[real_tn_mask] == 1).mean())

    return {
        "base_accuracy": base_acc,
        "base_auroc": base_auroc,
        "num_fake_true_positives": int(fake_tp_mask.sum()),
        "ablation_sweep": sweep,
        "steering_top10_real_to_fake_flip_rate": steering_flip_rate,
    }
