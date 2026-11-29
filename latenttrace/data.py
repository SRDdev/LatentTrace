from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


BINARY_LABEL_NAMES = ["real", "fake"]
DEFACTIFY_GENERATOR_NAMES = [
    "real_coco",       # 0
    "sd_2_1",          # 1
    "sdxl",            # 2
    "sd_3",            # 3
    "dalle_3",         # 4
    "midjourney_v6",   # 5
]


@dataclass
class VisionSample:
    """Single image sample with binary veracity (label_a) and generator attribution (label_b)."""

    sample_id: int
    image: Image.Image
    label_a: int
    label_b: int
    caption: str = ""
    image_path: Optional[str] = None


_SEMANTIC_CAPTIONS = [
    "a serene landscape photo with soft sunlight",
    "a bright street scene with pedestrians",
    "a close-up portrait in natural daylight",
    "a wooden table with coffee and a book",
    "a coastal cliff overlooking calm blue water",
    "a quiet forest path during autumn",
]


def _inject_generator_artifact(arr: np.ndarray, label_b: int, patch_size: int, rng: np.random.Generator) -> np.ndarray:
    """Inject a localized high-frequency artifact into one patch based on generator class."""
    h, w, _ = arr.shape
    rows = max(1, h // patch_size)
    cols = max(1, w // patch_size)
    r = int(rng.integers(0, rows))
    c = int(rng.integers(0, cols))
    y0, y1 = r * patch_size, min(h, (r + 1) * patch_size)
    x0, x1 = c * patch_size, min(w, (c + 1) * patch_size)
    ph, pw = y1 - y0, x1 - x0
    yy, xx = np.mgrid[0:ph, 0:pw]

    patch = arr[y0:y1, x0:x1].astype(np.float32)
    if label_b == 1:  # sd_2_1: checkerboard
        pattern = (((yy + xx) % 2) * 2 - 1)[..., None] * 48.0
        patch = patch + pattern
    elif label_b == 2:  # sdxl: diagonal stripes
        pattern = np.sin((yy + xx) * 1.4)[..., None] * 50.0
        patch = patch + pattern
    elif label_b == 3:  # sd_3: RGB channel phase fringe
        patch[:, :, 0] += np.sin(xx * 1.8) * 55.0
        patch[:, :, 2] -= np.sin(xx * 1.8) * 55.0
    elif label_b == 4:  # dalle_3: sharp block step
        patch[: ph // 2, : pw // 2] += 45.0
        patch[ph // 2 :, pw // 2 :] -= 45.0
    else:  # midjourney_v6: concentric high-freq ring
        dist = np.sqrt((yy - ph / 2.0) ** 2 + (xx - pw / 2.0) ** 2)
        patch = patch + np.cos(dist * 2.2)[..., None] * 50.0

    out = arr.copy()
    out[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)
    return out


def _make_synthetic_image(label_b: int, image_size: int, patch_size: int, rng: np.random.Generator) -> Image.Image:
    """Create a smooth natural-like base image, optionally with a localized forensic artifact."""
    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)
    freq_x = float(rng.uniform(0.03, 0.08))
    freq_y = float(rng.uniform(0.03, 0.08))
    phase = float(rng.uniform(0, 2 * np.pi))
    base_r = 128 + 60 * np.sin(xx * freq_x + phase) * np.cos(yy * freq_y)
    base_g = 128 + 60 * np.cos(xx * freq_x * 0.8) * np.sin(yy * freq_y + phase)
    base_b = 128 + 50 * np.sin((xx + yy) * freq_x * 0.5 + phase)
    arr = np.stack([base_r, base_g, base_b], axis=-1)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    if label_b > 0:
        arr = _inject_generator_artifact(arr, label_b, patch_size=patch_size, rng=rng)
    return Image.fromarray(arr, mode="RGB")


def _build_synthetic_split(n_samples: int, seed: int, image_size: int, patch_size: int, start_id: int = 0) -> List[VisionSample]:
    rng = np.random.default_rng(seed)
    samples: List[VisionSample] = []
    # Balance ~50% real (label_b=0) and ~50% fake spread across generators 1..5
    n_real = max(1, n_samples // 2)
    n_fake = max(0, n_samples - n_real)
    labels_b = [0] * n_real + [((i % 5) + 1) for i in range(n_fake)]
    rng_py = random.Random(seed)
    rng_py.shuffle(labels_b)

    for idx, label_b in enumerate(labels_b):
        img = _make_synthetic_image(label_b, image_size=image_size, patch_size=patch_size, rng=rng)
        caption = _SEMANTIC_CAPTIONS[idx % len(_SEMANTIC_CAPTIONS)]
        samples.append(
            VisionSample(
                sample_id=start_id + idx,
                image=img,
                label_a=0 if label_b == 0 else 1,
                label_b=label_b,
                caption=caption,
            )
        )
    return samples


def load_synthetic_forensic_samples(
    max_train_samples: int,
    max_eval_samples: int,
    seed: int,
    image_size: int = 64,
    patch_size: int = 16,
) -> Tuple[List[VisionSample], List[VisionSample], str]:
    """Generate deterministic offline synthetic real/fake images with localized patch artifacts."""
    train_samples = _build_synthetic_split(max_train_samples, seed=seed, image_size=image_size, patch_size=patch_size, start_id=0)
    eval_samples = _build_synthetic_split(max_eval_samples, seed=seed + 1000, image_size=image_size, patch_size=patch_size, start_id=0)
    return train_samples, eval_samples, "synthetic_forensic"


def _stream_stratified_defactify(
    dataset_name: str,
    split: str,
    target_total: int,
    seed: int,
    image_col: str = "Image",
    label_a_col: str = "Label_A",
    label_b_col: str = "Label_B",
    caption_col: str = "Caption",
    skip_first: int = 0,
) -> List[VisionSample]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split, streaming=True)
    # Shuffle streaming buffer for class mixing without scanning the entire dataset
    ds = ds.shuffle(seed=seed, buffer_size=min(2000, max(256, target_total * 2)))
    if skip_first > 0:
        ds = ds.skip(skip_first)

    # Target ~50% real (class 0) and ~10% per generator (classes 1..5), or uniform if small
    real_quota = max(1, target_total // 2)
    fake_total = max(0, target_total - real_quota)
    per_gen = max(1, fake_total // 5)
    quotas = {0: real_quota, 1: per_gen, 2: per_gen, 3: per_gen, 4: per_gen, 5: max(1, fake_total - 4 * per_gen)}
    counts = {k: 0 for k in quotas}
    collected: List[VisionSample] = []

    for row in ds:
        lb = int(row[label_b_col])
        la = int(row[label_a_col])
        if lb not in quotas or counts[lb] >= quotas[lb]:
            if sum(counts.values()) >= sum(quotas.values()):
                break
            continue
        img = row[image_col]
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        img = img.convert("RGB")
        caption = str(row.get(caption_col) or "")
        collected.append(
            VisionSample(
                sample_id=len(collected),
                image=img,
                label_a=la,
                label_b=lb,
                caption=caption,
            )
        )
        counts[lb] += 1
        if sum(counts.values()) >= sum(quotas.values()):
            break
    return collected


def load_image_folder_samples(
    root_dir: str | Path,
    max_train_samples: int,
    max_eval_samples: int,
    seed: int,
) -> Tuple[List[VisionSample], List[VisionSample], str]:
    """Load images from a local directory with 'real/' and 'fake/' (or generator-named) subfolders."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Image folder '{root}' does not exist")

    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    raw_items: List[Tuple[Path, int, int]] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        name = sub.name.lower()
        if "real" in name or "coco" in name:
            la, lb = 0, 0
        else:
            la = 1
            lb = 1
            for idx, gen in enumerate(DEFACTIFY_GENERATOR_NAMES):
                if gen in name:
                    lb = idx
                    break
        for p in sorted(sub.rglob("*")):
            if p.suffix.lower() in exts:
                raw_items.append((p, la, lb))

    rng = random.Random(seed)
    rng.shuffle(raw_items)
    train_items = raw_items[:max_train_samples]
    eval_items = raw_items[max_train_samples : max_train_samples + max_eval_samples]

    def _materialize(items: Sequence[Tuple[Path, int, int]]) -> List[VisionSample]:
        out: List[VisionSample] = []
        for idx, (p, la, lb) in enumerate(items):
            out.append(
                VisionSample(
                    sample_id=idx,
                    image=Image.open(p).convert("RGB"),
                    label_a=la,
                    label_b=lb,
                    caption=p.stem.replace("_", " "),
                    image_path=str(p),
                )
            )
        return out

    return _materialize(train_items), _materialize(eval_items), f"folder:{root}"


def load_vision_samples(dataset_cfg: Dict[str, Any], seed: int) -> Tuple[List[VisionSample], List[VisionSample], str]:
    """Load train and eval VisionSamples from Hugging Face Defactify, local folder, or synthetic fallback."""
    source = str(dataset_cfg.get("source", "hf_defactify"))
    allow_download = bool(dataset_cfg.get("allow_hf_download", True))
    max_train = int(dataset_cfg["max_train_samples"])
    max_eval = int(dataset_cfg["max_eval_samples"])
    image_size = int(dataset_cfg.get("synthetic_image_size", 64))
    patch_size = int(dataset_cfg.get("patch_size", 16))

    if source == "image_folder" and dataset_cfg.get("local_dir"):
        return load_image_folder_samples(dataset_cfg["local_dir"], max_train, max_eval, seed)

    if source == "synthetic_forensic" or not allow_download:
        return load_synthetic_forensic_samples(max_train, max_eval, seed, image_size=image_size, patch_size=patch_size)

    dataset_name = str(dataset_cfg.get("name", "Rajarshi-Roy-research/Defactify_Image_Dataset"))
    image_col = str(dataset_cfg.get("image_field", "Image"))
    label_a_col = str(dataset_cfg.get("label_a_field", "Label_A"))
    label_b_col = str(dataset_cfg.get("label_b_field", "Label_B"))
    caption_col = str(dataset_cfg.get("caption_field", "Caption"))

    try:
        from datasets import get_dataset_split_names

        splits = get_dataset_split_names(dataset_name)
        train_split = "train" if "train" in splits else splits[0]
        eval_split = "validation" if "validation" in splits else ("test" if "test" in splits else train_split)
        skip_eval = max_train * 2 if eval_split == train_split else 0

        train_samples = _stream_stratified_defactify(
            dataset_name, train_split, max_train, seed, image_col, label_a_col, label_b_col, caption_col, skip_first=0
        )
        eval_samples = _stream_stratified_defactify(
            dataset_name, eval_split, max_eval, seed + 1, image_col, label_a_col, label_b_col, caption_col, skip_first=skip_eval
        )
        return train_samples, eval_samples, f"hf:{dataset_name}"
    except Exception as exc:
        print(f"[warn] Falling back to synthetic_forensic dataset because '{dataset_name}' failed: {exc}")
        return load_synthetic_forensic_samples(max_train, max_eval, seed, image_size=image_size, patch_size=patch_size)


def save_eval_thumbnails(samples: Sequence[VisionSample], thumb_dir: str | Path, size: int = 224) -> List[str]:
    """Persist resized RGB thumbnails for eval images so visual feature cards can overlay heatmaps."""
    out_dir = Path(thumb_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    for sample in samples:
        p = out_dir / f"eval_{sample.sample_id:05d}.jpg"
        if not p.exists():
            sample.image.resize((size, size), Image.Resampling.BILINEAR).save(p, quality=88)
        sample.image_path = str(p)
        paths.append(str(p))
    return paths
