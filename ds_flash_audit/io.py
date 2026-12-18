"""Safetensors / index helpers (header-only and memmap-friendly)."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict

import numpy as np

from . import DEFAULT_REPO_NAMES


def resolve_roots(root: Path, repo_names=None):
    repo_names = repo_names or DEFAULT_REPO_NAMES
    return {tag: Path(root) / name for tag, name in repo_names.items()}


def load_weight_maps(roots):
    out = {}
    for tag, path in roots.items():
        index = path / "model.safetensors.index.json"
        out[tag] = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    return out


def read_safetensors_header(path: Path):
    with path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    header.pop("__metadata__", None)
    return header


def tensor_payload_offset(path: Path, key: str):
    with path.open("rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    info = header[key]
    return 8 + length + info["data_offsets"][0], info


def memmap_u8(path: Path, key: str):
    offset, info = tensor_payload_offset(path, key)
    arr = np.memmap(path, mode="r", dtype=np.uint8, offset=offset, shape=tuple(info["shape"]))
    return arr, info


def load_numpy(path: Path, key: str):
    """Load one tensor via safetensors (requires ml_dtypes for BF16/FP8)."""
    import ml_dtypes  # noqa: F401
    from safetensors import safe_open

    with safe_open(str(path), framework="np") as handle:
        return handle.get_tensor(key)


def dtype_catalog(root: Path, weight_map: Dict[str, str]):
    """Map tensor name -> safetensors dtype string using headers only."""
    out = {}
    for shard in sorted(set(weight_map.values())):
        header = read_safetensors_header(root / shard)
        for key, info in header.items():
            if key in weight_map:
                out[key] = info["dtype"]
    return out


def group_of(key: str) -> str:
    """DeepSeek-V4.1-Flash tensor grouping (first case)."""
    if key.startswith("vision."):
        return "vision"
    if "engram" in key:
        return "engram"
    if ".experts." in key or "shared_experts" in key:
        return "expert"
    if key.startswith("aligner."):
        return "aligner"
    if key.startswith("layers."):
        return "backbone"
    if key in ("embed.weight", "head.weight") or key.startswith("embed"):
        return "embed_out"
    if key.startswith("mtp."):
        return "mtp"
    return "other"


def qwen27b_group_of(key: str) -> str:
    """Qwen3.5/3.6/3.8-27B tensor grouping (HF Transformers layout)."""
    if key.startswith("model.visual.") or key.startswith("visual."):
        return "vision"
    if key.startswith("mtp."):
        return "mtp"
    if key == "lm_head.weight":
        return "lm_head"
    if "embed_tokens" in key:
        return "embed"
    if key.startswith("model.language_model.layers."):
        if ".linear_attn." in key:
            return "lang_linear_attn"
        if ".self_attn." in key:
            return "lang_full_attn"
        if ".mlp." in key:
            return "lang_mlp"
        return "lang_norm_other"
    if key.startswith("model.language_model."):
        return "lang_other"
    return "other"


def qwen27b_layer_id(key: str):
    """Return language-model layer index, or None."""
    prefix = "model.language_model.layers."
    if not key.startswith(prefix):
        return None
    rest = key[len(prefix) :]
    layer = rest.split(".", 1)[0]
    if layer.isdigit():
        return int(layer)
    return None
