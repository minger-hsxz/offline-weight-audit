"""DeepSeek V4.1 Flash expert FP4 (E2M1 + E8M0 block scale) helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

from .io import memmap_u8

# Squared magnitudes for E2M1 codes 0..7 (sign bit handled separately for energy).
_SQUARED = np.square(np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]))
BYTE_ENERGY = _SQUARED[np.arange(256) & 7] + _SQUARED[(np.arange(256) >> 4) & 7]
_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def open_expert_pair(model_dir: Path, weight_map, key: str):
    """Return memmaps for ``*.weight`` (I8) and matching ``*.scale`` (F8_E8M0)."""
    weight, w_info = memmap_u8(model_dir / weight_map[key], key)
    scale_key = key[: -len(".weight")] + ".scale"
    scale, s_info = memmap_u8(model_dir / weight_map[scale_key], scale_key)
    if w_info["dtype"] != "I8" or s_info["dtype"] != "F8_E8M0":
        raise ValueError("unexpected dtypes for %s: %s / %s" % (key, w_info["dtype"], s_info["dtype"]))
    return weight, scale


def squared_norm(weight, scale) -> float:
    """Dequantized Frobenius energy without materializing the full float matrix."""
    rows, blocks = scale.shape
    if weight.shape != (rows, blocks * 16):
        raise ValueError("weight/scale shape mismatch: %s vs %s" % (weight.shape, scale.shape))
    if np.any(np.asarray(scale) == 255):
        raise ValueError("non-finite E8M0 scale code 255 present")
    energy = BYTE_ENERGY[np.asarray(weight)].reshape(rows, blocks, 16).sum(axis=-1)
    return float(np.sum(np.ldexp(energy, 2 * (scale.astype(np.int32) - 127))))


def decode_nibbles(packed_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lo = packed_u8 & 15
    hi = (packed_u8 >> 4) & 15
    lo_v = _MAG[lo & 7] * np.where(lo & 8, -1.0, 1.0)
    hi_v = _MAG[hi & 7] * np.where(hi & 8, -1.0, 1.0)
    return lo_v, hi_v


def delta_squared_norm(weight_a, scale_a, weight_b, scale_b, row_chunk: int = 128) -> float:
    """||dequant(B) - dequant(A)||_F^2 with row chunking."""
    rows, blocks = scale_a.shape
    total = 0.0
    for start in range(0, rows, row_chunk):
        stop = min(rows, start + row_chunk)
        wa = np.asarray(weight_a[start:stop])
        wb = np.asarray(weight_b[start:stop])
        sa = np.asarray(scale_a[start:stop], dtype=np.int32)
        sb = np.asarray(scale_b[start:stop], dtype=np.int32)
        lo_a, hi_a = decode_nibbles(wa)
        lo_b, hi_b = decode_nibbles(wb)
        va = np.stack([lo_a, hi_a], axis=-1).reshape(stop - start, blocks, 32)
        vb = np.stack([lo_b, hi_b], axis=-1).reshape(stop - start, blocks, 32)
        scale1 = np.power(2.0, sa - 127).astype(np.float32)[:, :, None]
        scale2 = np.power(2.0, sb - 127).astype(np.float32)[:, :, None]
        diff = vb * scale2 - va * scale1
        total += float(np.sum(diff * diff, dtype=np.float64))
    return total
