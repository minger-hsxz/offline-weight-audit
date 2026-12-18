"""Small numeric helpers shared by audits."""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np


FLOAT_DTYPES = ("F32", "BF16", "F16")


def to_f64(arr: np.ndarray) -> np.ndarray:
    return arr.astype(np.float64, copy=False)


def frobenius(arr: np.ndarray) -> float:
    x = to_f64(arr)
    return float(np.sqrt(np.sum(x * x)))


def contraction_pct(before: float, after: float) -> Optional[float]:
    if before <= 0:
        return None
    return 100.0 * (1.0 - after / before)


def step_ratio(delta_a: float, delta_b: float) -> Optional[float]:
    if delta_a <= 0:
        return None
    return delta_b / delta_a


def cosine_from_dots(dot_ab: float, norm_a: float, norm_b: float) -> Optional[float]:
    """Cosine similarity from pre-aggregated Frobenius dots/norms."""
    denom = norm_a * norm_b
    if denom <= 0:
        return None
    return float(dot_ab / denom)


def summarize(values: Iterable[float]) -> Optional[Dict[str, float]]:
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return None
    arr = np.asarray(xs, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def effective_rank_fraction(
    delta: np.ndarray, max_side: Optional[int] = None, seed: int = 0
) -> Dict[str, float]:
    """Entropy-based effective rank / min(m, n).

    If ``max_side`` is set and either dimension exceeds it, randomly subsample
    rows/cols (fixed seed) before SVD so large dense MLP / attn matrices stay tractable.
    """
    arr = np.asarray(delta)
    if arr.ndim != 2:
        raise ValueError("effective_rank_fraction expects a 2D array")
    subsampled = False
    if max_side is not None:
        rows, cols = arr.shape
        if rows > max_side or cols > max_side:
            rng = np.random.RandomState(seed)
            row_idx = (
                rng.choice(rows, size=max_side, replace=False)
                if rows > max_side
                else np.arange(rows)
            )
            col_idx = (
                rng.choice(cols, size=max_side, replace=False)
                if cols > max_side
                else np.arange(cols)
            )
            arr = arr[np.ix_(row_idx, col_idx)]
            subsampled = True
    singular = np.linalg.svd(arr.astype(np.float64, copy=False), compute_uv=False)
    total = float(singular.sum())
    if total <= 0:
        out = {"effective_rank": 0.0, "rank_fraction": 0.0}
    else:
        mass = singular[singular > 0] / total
        eff = float(np.exp(-np.dot(mass, np.log(mass))))
        out = {"effective_rank": eff, "rank_fraction": eff / float(len(singular))}
    if subsampled:
        out["subsampled_to"] = list(arr.shape)
    return out
