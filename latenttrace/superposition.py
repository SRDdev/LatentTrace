from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def _gini_coefficient(vec: np.ndarray) -> float:
    arr = np.sort(np.abs(vec.ravel()))
    n = arr.size
    if n == 0 or arr.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * (idx * arr).sum()) / (n * arr.sum()) - (n + 1.0) / n)


def _shannon_entropy(probs: Sequence[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    return float(h)


@torch.no_grad()
def compute_neuron_superposition(
    w_dec: torch.Tensor,
    w_enc: torch.Tensor,
    latents: torch.Tensor,
    feature_taxonomy: Dict[int, Dict[str, Any]],
    top_neurons: int = 30,
    top_latents_per_neuron: int = 8,
) -> Dict[str, Any]:
    """Decompose raw backbone neurons (D) into weighted SAE latents (M) to measure
    polysemanticity (Participation Ratio) and semantic-forensic mixing.
    """
    w_dec_f = w_dec.detach().cpu().float()  # (D, M)
    w_enc_f = w_enc.detach().cpu().float()  # (M, D)
    lat_rms = torch.sqrt((latents.float() ** 2).mean(dim=0) + 1e-12)  # (M,)

    contrib = (w_dec_f * lat_rms.unsqueeze(0)) ** 2  # (D, M)
    total_e = contrib.sum(dim=1, keepdim=True).clamp(min=1e-12)
    probs = contrib / total_e  # (D, M)
    pr = 1.0 / (probs ** 2).sum(dim=1).clamp(min=1e-12)  # (D,)

    # Semantic vs. Forensic energy share per raw neuron
    is_forensic = torch.tensor(
        [
            1.0 if feature_taxonomy.get(j, {}).get("category") in {"repurposed_forensic", "generator_signature"} else 0.0
            for j in range(w_dec_f.size(1))
        ],
        dtype=torch.float32,
    )
    forensic_share = (probs * is_forensic.unsqueeze(0)).sum(dim=1)
    semantic_share = 1.0 - forensic_share

    neuron_rows: List[Dict[str, Any]] = []
    for n in range(w_dec_f.size(0)):
        p_forensic = float(forensic_share[n].item())
        p_sem = float(semantic_share[n].item())
        mix_entropy = _shannon_entropy([p_sem, p_forensic])
        pr_val = float(pr[n].item())

        top_vals, top_idx = torch.topk(probs[n], k=min(top_latents_per_neuron, probs.size(1)))
        components = []
        for share, j_tensor in zip(top_vals.tolist(), top_idx.tolist()):
            j = int(j_tensor)
            tax = feature_taxonomy.get(j, {})
            components.append(
                {
                    "feature_index": j,
                    "energy_share": float(share),
                    "decoder_weight": float(w_dec_f[n, j].item()),
                    "encoder_weight": float(w_enc_f[j, n].item()),
                    "category": tax.get("category", "unknown"),
                    "dominant_generator": tax.get("dominant_generator", "none"),
                    "top_concepts": tax.get("top_concepts", [])[:3],
                }
            )
        neuron_rows.append(
            {
                "neuron_index": n,
                "participation_ratio": pr_val,
                "semantic_energy_share": p_sem,
                "forensic_energy_share": p_forensic,
                "semantic_forensic_entropy": mix_entropy,
                "score": mix_entropy * math.log1p(pr_val),
                "decomposes_into": components,
            }
        )

    neuron_rows.sort(key=lambda r: r["score"], reverse=True)
    mixed_count = sum(
        1 for r in neuron_rows if r["semantic_energy_share"] >= 0.15 and r["forensic_energy_share"] >= 0.15
    )

    return {
        "num_raw_neurons": int(w_dec_f.size(0)),
        "num_sae_latents": int(w_dec_f.size(1)),
        "mean_participation_ratio": float(pr.mean().item()),
        "median_participation_ratio": float(pr.median().item()),
        "max_participation_ratio": float(pr.max().item()),
        "mixed_polysemantic_neurons": mixed_count,
        "all_pr_values": [round(float(v), 3) for v in pr.tolist()],
        "top_polysemantic_neurons": neuron_rows[:top_neurons],
    }


@torch.no_grad()
def compute_dictionary_geometry(
    w_dec_after: torch.Tensor,
    w_dec_before: Optional[torch.Tensor] = None,
    split_cos_threshold: float = 0.55,
    max_pairs: int = 20,
) -> Dict[str, Any]:
    """Analyze pairwise atom alignment, antipodal pairs, and seed->finetuned feature splitting."""
    d_after = F.normalize(w_dec_after.detach().cpu().float(), dim=0)  # (D, M)
    m = d_after.size(1)
    nn_cos = torch.empty(m)
    antipodal_pairs: List[Dict[str, Any]] = []

    chunk = 512
    for start in range(0, m, chunk):
        end = min(m, start + chunk)
        sim = d_after[:, start:end].T @ d_after  # (chunk, M)
        for local_i in range(end - start):
            global_i = start + local_i
            sim[local_i, global_i] = 0.0
        nn_cos[start:end] = sim.abs().max(dim=1).values
        neg_vals, neg_idx = sim.min(dim=1)
        for local_i, (val, j) in enumerate(zip(neg_vals.tolist(), neg_idx.tolist())):
            if val < -0.7 and (start + local_i) < j:
                antipodal_pairs.append({"feature_a": start + local_i, "feature_b": int(j), "cosine": float(val)})

    antipodal_pairs.sort(key=lambda r: r["cosine"])
    result: Dict[str, Any] = {
        "mean_nearest_neighbor_abs_cos": float(nn_cos.mean().item()),
        "max_nearest_neighbor_abs_cos": float(nn_cos.max().item()),
        "antipodal_pairs": antipodal_pairs[:max_pairs],
    }

    if w_dec_before is not None and w_dec_before.shape == w_dec_after.shape:
        d_before = F.normalize(w_dec_before.detach().cpu().float(), dim=0)
        cross_sim = d_before.T @ d_after  # (M_seed, M_ft)
        splits: List[Dict[str, Any]] = []
        for seed_idx in range(m):
            matches = torch.nonzero(cross_sim[seed_idx] >= split_cos_threshold, as_tuple=False).squeeze(-1).tolist()
            if len(matches) >= 2:
                splits.append(
                    {
                        "seed_feature": seed_idx,
                        "split_children": [
                            {"feature_index": int(c), "cosine": float(cross_sim[seed_idx, c].item())}
                            for c in sorted(matches, key=lambda c: float(cross_sim[seed_idx, c].item()), reverse=True)[:6]
                        ],
                    }
                )
        splits.sort(key=lambda r: len(r["split_children"]), reverse=True)
        result["feature_splits_count"] = len(splits)
        result["top_feature_splits"] = splits[:max_pairs]

    return result


@torch.no_grad()
def compute_feature_circuits(
    flat_latents: torch.Tensor,
    sample_ids: torch.Tensor,
    label_b: torch.Tensor,
    generator_names: Sequence[str],
    top_k_features: int = 64,
    top_pairs: int = 20,
) -> Dict[str, Any]:
    """Identify co-activating SAE feature circuits at the image level and per generator."""
    num_samples = int(label_b.size(0))
    m = flat_latents.size(-1)
    if num_samples == 0 or m == 0:
        return {"global_pairs": [], "per_generator_pairs": {}}

    # Image-level binary presence matrix (num_samples, M)
    img_max = torch.zeros(num_samples, m, dtype=torch.float32)
    for sid in range(num_samples):
        mask = sample_ids == sid
        if mask.any():
            img_max[sid] = flat_latents[mask].max(dim=0).values
    active_bin = (img_max > 0).float()

    freq = active_bin.mean(dim=0)
    cand = torch.argsort(freq, descending=True)[: min(top_k_features, m)]
    sub = active_bin[:, cand]  # (S, K)
    co = sub.T @ sub  # (K, K)
    counts = sub.sum(dim=0)

    pairs: List[Dict[str, Any]] = []
    k = cand.size(0)
    for i in range(k):
        for j in range(i + 1, k):
            c_ij = float(co[i, j].item())
            if c_ij < 2.0:
                continue
            union = float((counts[i] + counts[j] - c_ij).item())
            jaccard = c_ij / max(union, 1e-8)
            p_i = float(counts[i].item()) / max(num_samples, 1)
            p_j = float(counts[j].item()) / max(num_samples, 1)
            p_ij = c_ij / max(num_samples, 1)
            npmi = math.log(max(p_ij / max(p_i * p_j, 1e-12), 1e-12)) / max(-math.log(max(p_ij, 1e-12)), 1e-8)
            pairs.append(
                {
                    "feature_a": int(cand[i].item()),
                    "feature_b": int(cand[j].item()),
                    "co_occurrence": int(c_ij),
                    "jaccard": float(jaccard),
                    "npmi": float(npmi),
                }
            )
    pairs.sort(key=lambda r: r["npmi"], reverse=True)

    per_gen: Dict[str, List[Dict[str, Any]]] = {}
    for g_idx, g_name in enumerate(generator_names):
        g_mask = label_b == g_idx
        n_g = int(g_mask.sum().item())
        if n_g < 2:
            continue
        sub_g = active_bin[g_mask][:, cand]
        co_g = sub_g.T @ sub_g
        cnt_g = sub_g.sum(dim=0)
        g_pairs: List[Dict[str, Any]] = []
        for i in range(k):
            for j in range(i + 1, k):
                c_ij = float(co_g[i, j].item())
                if c_ij < 2.0:
                    continue
                union = float((cnt_g[i] + cnt_g[j] - c_ij).item())
                g_pairs.append(
                    {
                        "feature_a": int(cand[i].item()),
                        "feature_b": int(cand[j].item()),
                        "co_occurrence": int(c_ij),
                        "jaccard": float(c_ij / max(union, 1e-8)),
                    }
                )
        g_pairs.sort(key=lambda r: (r["jaccard"], r["co_occurrence"]), reverse=True)
        per_gen[g_name] = g_pairs[:10]

    return {"global_pairs": pairs[:top_pairs], "per_generator_pairs": per_gen}


def _fit_probe_and_score(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    eval_x: torch.Tensor,
    eval_y: torch.Tensor,
    device: torch.device,
    epochs: int = 25,
    lr: float = 0.01,
) -> Dict[str, float]:
    probe = nn.Linear(train_x.size(-1), 2).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    ds = torch.utils.data.TensorDataset(train_x.float(), train_y.long())
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)

    for _ in range(epochs):
        probe.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            loss = loss_fn(probe(bx), by)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    probe.eval()
    with torch.no_grad():
        logits = probe(eval_x.float().to(device)).cpu()
        probs = torch.softmax(logits, dim=-1)[:, 1].numpy()
        preds = logits.argmax(dim=-1)
        acc = float((preds == eval_y).float().mean().item())
        y_np = eval_y.numpy()
        auroc = float(roc_auc_score(y_np, probs)) if len(np.unique(y_np)) > 1 else 0.5
        w_diff = (probe.weight[1] - probe.weight[0]).detach().cpu().numpy()
        gini = _gini_coefficient(w_diff)

        # Max single-unit AUROC across all dimensions
        eval_np = eval_x.float().numpy()
        max_unit_auc = 0.5
        if len(np.unique(y_np)) > 1:
            for j in range(eval_np.shape[1]):
                col = eval_np[:, j]
                if col.std() > 1e-8:
                    auc = roc_auc_score(y_np, col)
                    max_unit_auc = max(max_unit_auc, float(max(auc, 1.0 - auc)))

    return {
        "eval_accuracy": acc,
        "eval_auroc": auroc,
        "probe_weight_gini": gini,
        "max_single_unit_auroc": max_unit_auc,
    }


def compare_raw_vs_sae(
    raw_train: torch.Tensor,
    raw_eval: torch.Tensor,
    sae_train: torch.Tensor,
    sae_eval: torch.Tensor,
    train_labels: torch.Tensor,
    eval_labels: torch.Tensor,
    device: torch.device,
    epochs: int = 25,
    lr: float = 0.01,
) -> Dict[str, Any]:
    """Benchmark raw SigLIP neurons vs. disentangled SAE latents on binary forensics."""
    raw_metrics = _fit_probe_and_score(raw_train, train_labels, raw_eval, eval_labels, device, epochs=epochs, lr=lr)
    sae_metrics = _fit_probe_and_score(sae_train, train_labels, sae_eval, eval_labels, device, epochs=epochs, lr=lr)
    return {
        "raw_neurons": raw_metrics,
        "sae_latents": sae_metrics,
        "sparsity_gain_gini": sae_metrics["probe_weight_gini"] - raw_metrics["probe_weight_gini"],
        "single_unit_auroc_gain": sae_metrics["max_single_unit_auroc"] - raw_metrics["max_single_unit_auroc"],
    }
