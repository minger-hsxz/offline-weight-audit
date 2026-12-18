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
