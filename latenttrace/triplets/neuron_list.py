"""Loading and validating the fixed SigLIP2 MLP neuron coordinate list."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Any, Sequence

def load_fixed_neurons(path: str | Path, encoder: Any) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    raw = data.get("neurons") if isinstance(data, dict) else data
    if not isinstance(raw, list):
        raise ValueError(f"{p} must contain a JSON object with a 'neurons' list")
    pairs = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Invalid neuron coordinate {item!r}; expected [layer, neuron]")
        if any(isinstance(x, bool) or not isinstance(x, int) for x in item):
            raise ValueError(f"Invalid neuron coordinate {item!r}; coordinates must be integers")
        pairs.append((item[0], item[1]))
    if len(pairs) != 300:
        raise ValueError(f"Expected exactly 300 neurons, got {len(pairs)}")
    if len(set(pairs)) != len(pairs):
        raise ValueError("Neuron list contains duplicate (layer, neuron) coordinates")
    for layer, neuron in pairs:
        if not 0 <= layer < len(encoder.encoder_layers):
            raise ValueError(f"Invalid steering layer {layer}")
        width = int(encoder.encoder_layers[layer].mlp.fc1.out_features)
        if not 0 <= neuron < width:
            raise ValueError(f"Invalid steering neuron {neuron} at layer {layer}; expected [0, {width})")
    canonical = json.dumps([[l, n] for l, n in pairs], separators=(",", ":"))
    return pairs, {"neurons_file": str(p.resolve()), "neuron_count": 300,
                   "neuron_list_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
                   "selected_neurons": [[l, n] for l, n in pairs]}
