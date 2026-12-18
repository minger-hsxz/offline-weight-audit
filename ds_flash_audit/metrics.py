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


def effective_rank_fraction(delta: np.ndarray) -> Dict[str, float]:
    """Entropy-based effective rank / min(m, n)."""
    singular = np.linalg.svd(delta.astype(np.float64), compute_uv=False)
    total = float(singular.sum())
    if total <= 0:
        return {"effective_rank": 0.0, "rank_fraction": 0.0}
    mass = singular[singular > 0] / total
    eff = float(np.exp(-np.dot(mass, np.log(mass))))
    return {"effective_rank": eff, "rank_fraction": eff / float(len(singular))}
