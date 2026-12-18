"""Offline audits for Qwen3.5 / 3.6 / 3.8 dense 27B (second adapter).

Hypothesis under test (community rumor, not an official claim):
3.8 continued from 3.5 rather than from 3.6. We only measure checkpoint
geometry (distances, delta cosine, ranks); we do not claim genealogy proof.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Optional

import gc
import json
import sys

import numpy as np

from .cases import case_chain, case_repo_names
from .io import (
    dtype_catalog,
    load_numpy,
    load_weight_maps,
    qwen27b_group_of,
    qwen27b_layer_id,
    read_safetensors_header,
    resolve_roots,
)
from .metrics import (
    FLOAT_DTYPES,
    contraction_pct,
    cosine_from_dots,
    effective_rank_fraction,
    step_ratio,
    summarize,
)

TAGS = ("35", "36", "38")
CASE = "qwen27b"
# Chunked float32 math keeps peak RAM bounded on large embed/lm_head tensors.
_CHUNK = 1 << 20


def _roots(root: Path):
    return resolve_roots(root, case_repo_names(CASE))


def audit_structure(root: Path) -> dict:
    roots = _roots(root)
    maps = load_weight_maps(roots)
    equal = set(maps["35"]) == set(maps["36"]) == set(maps["38"])
    dtypes = {tag: dtype_catalog(roots[tag], maps[tag]) for tag in TAGS}
    dtype_mismatches = []
    for key in sorted(maps["35"]):
        triple = {tag: dtypes[tag].get(key) for tag in TAGS}
        if len(set(triple.values())) > 1:
            dtype_mismatches.append({"key": key, "dtypes": triple})
    return {
        "case": CASE,
        "tensor_count": len(maps["35"]),
        "keysets_equal": equal,
        "shard_counts": {tag: len(set(wm.values())) for tag, wm in maps.items()},
        "dtype_mismatch_count": len(dtype_mismatches),
        "dtype_mismatches_sample": dtype_mismatches[:20],
    }


def _bit_identical(a: np.ndarray, b: np.ndarray) -> bool:
    """True if storage bits match (no full tobytes() copy)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(np.array_equal(a, b))


def _accumulate_one_tensor(raw35, raw36, raw38):
    """Chunked float32 stats for one tensor; returns l2sq, dsq, dots."""
    flat35 = np.ravel(raw35)
    flat36 = np.ravel(raw36)
    flat38 = np.ravel(raw38)
    l2sq = {"35": 0.0, "36": 0.0, "38": 0.0}
    dsq = {"35_36": 0.0, "36_38": 0.0, "35_38": 0.0}
    dots = {"d35_36__d36_38": 0.0, "d35_36__d35_38": 0.0}
    n = flat35.size
    for start in range(0, n, _CHUNK):
        stop = min(n, start + _CHUNK)
        a = flat35[start:stop].astype(np.float32, copy=False)
        b = flat36[start:stop].astype(np.float32, copy=False)
        c = flat38[start:stop].astype(np.float32, copy=False)
        # BF16/F32 inputs always materialize a float32 buffer above.
        if a.dtype != np.float32:
            a = a.astype(np.float32, copy=False)
        if b.dtype != np.float32:
            b = b.astype(np.float32, copy=False)
        if c.dtype != np.float32:
            c = c.astype(np.float32, copy=False)
        d1 = b - a
        d2 = c - b
        d3 = c - a
        l2sq["35"] += float(np.dot(a, a))
        l2sq["36"] += float(np.dot(b, b))
        l2sq["38"] += float(np.dot(c, c))
        dsq["35_36"] += float(np.dot(d1, d1))
        dsq["36_38"] += float(np.dot(d2, d2))
        dsq["35_38"] += float(np.dot(d3, d3))
        dots["d35_36__d36_38"] += float(np.dot(d1, d2))
        dots["d35_36__d35_38"] += float(np.dot(d1, d3))
    return l2sq, dsq, dots


def _accumulate_tensor_stats(root: Path) -> dict:
    """One pass over all float tensors: norms, pairwise deltas, successive dots."""
    roots = _roots(root)
    maps = load_weight_maps(roots)
    # Prefer 38 catalog; cast handles F32/BF16 mixes on 3.5.
    dtypes = dtype_catalog(roots["38"], maps["38"])
    items = [(k, dt) for k, dt in dtypes.items() if dt in FLOAT_DTYPES]
    skipped = len(dtypes) - len(items)

    group_l2sq = {tag: defaultdict(float) for tag in TAGS}
    pair_dsq = {
        "35_36": defaultdict(float),
        "36_38": defaultdict(float),
        "35_38": defaultdict(float),
    }
    pair_dot = {"d35_36__d36_38": 0.0, "d35_36__d35_38": 0.0}
    layer_dsq = {
        "35_36": defaultdict(float),
        "36_38": defaultdict(float),
        "35_38": defaultdict(float),
    }
    layer_dot = defaultdict(float)
    identical = {"35_36": 0, "36_38": 0, "35_38": 0}

    for n_float, (key, _dtype) in enumerate(items, start=1):
        raw35 = load_numpy(roots["35"] / maps["35"][key], key)
        raw36 = load_numpy(roots["36"] / maps["36"][key], key)
        raw38 = load_numpy(roots["38"] / maps["38"][key], key)

        if _bit_identical(raw35, raw36):
            identical["35_36"] += 1
        if _bit_identical(raw36, raw38):
            identical["36_38"] += 1
        if _bit_identical(raw35, raw38):
            identical["35_38"] += 1

        l2sq, dsq, dots = _accumulate_one_tensor(raw35, raw36, raw38)
        del raw35, raw36, raw38

        g = qwen27b_group_of(key)
        for tag in TAGS:
            group_l2sq[tag][g] += l2sq[tag]
        for pair in pair_dsq:
            pair_dsq[pair][g] += dsq[pair]
        pair_dot["d35_36__d36_38"] += dots["d35_36__d36_38"]
        pair_dot["d35_36__d35_38"] += dots["d35_36__d35_38"]

        layer = qwen27b_layer_id(key)
        if layer is not None:
            for pair in layer_dsq:
                layer_dsq[pair][layer] += dsq[pair]
            layer_dot[layer] += dots["d35_36__d36_38"]

        if n_float % 25 == 0 or n_float == len(items):
            print(
                json.dumps(
                    {"progress_float_tensors": n_float, "total": len(items), "key": key},
                    ensure_ascii=False,
                ),
                flush=True,
                file=sys.stderr,
            )
            gc.collect()

    return {
        "group_l2sq": group_l2sq,
        "pair_dsq": pair_dsq,
        "pair_dot": pair_dot,
        "layer_dsq": layer_dsq,
        "layer_dot": layer_dot,
        "identical": identical,
        "n_float": len(items),
        "skipped_nonfloat": skipped,
    }


def _rel_delta(dsq: float, ref_l2sq: float) -> Optional[float]:
    if ref_l2sq <= 0:
        return None
    return float(np.sqrt(dsq) / np.sqrt(ref_l2sq))


def audit_geometry(root: Path) -> dict:
    """Pairwise relative L2, successive-step cosine, layer profiles."""
    stats = _accumulate_tensor_stats(root)
    group_l2sq = stats["group_l2sq"]
    pair_dsq = stats["pair_dsq"]
    pair_dot = stats["pair_dot"]

    groups = {}
    all_groups = sorted(
        set(group_l2sq["35"]) | set(group_l2sq["36"]) | set(group_l2sq["38"])
    )
    total_l2sq = {tag: 0.0 for tag in TAGS}
    total_dsq = {pair: 0.0 for pair in pair_dsq}
    for g in all_groups:
        l2 = {tag: group_l2sq[tag][g] ** 0.5 for tag in TAGS}
        d = {pair: pair_dsq[pair][g] ** 0.5 for pair in pair_dsq}
        for tag in TAGS:
            total_l2sq[tag] += group_l2sq[tag][g]
        for pair in pair_dsq:
            total_dsq[pair] += pair_dsq[pair][g]
        # Cosine for this group needs per-group dots — recompute only pooled below;
        # group-level cosine omitted unless we store per-group dots. Keep distances.
        groups[g] = {
            "l2": l2,
            "rel_delta": {
                "35_36_over_35": _rel_delta(pair_dsq["35_36"][g], group_l2sq["35"][g]),
                "36_38_over_36": _rel_delta(pair_dsq["36_38"][g], group_l2sq["36"][g]),
                "35_38_over_35": _rel_delta(pair_dsq["35_38"][g], group_l2sq["35"][g]),
                "35_38_over_36": _rel_delta(pair_dsq["35_38"][g], group_l2sq["36"][g]),
            },
            "contraction_pct_36_to_38": contraction_pct(l2["36"], l2["38"]),
            "contraction_pct_35_to_38": contraction_pct(l2["35"], l2["38"]),
            "step_ratio_36_38_over_35_36": step_ratio(d["35_36"], d["36_38"]),
        }

    pooled_l2 = {tag: total_l2sq[tag] ** 0.5 for tag in TAGS}
    pooled_d = {pair: total_dsq[pair] ** 0.5 for pair in total_dsq}
    cos_succ = cosine_from_dots(
        pair_dot["d35_36__d36_38"], pooled_d["35_36"], pooled_d["36_38"]
    )
    cos_branch = cosine_from_dots(
        pair_dot["d35_36__d35_38"], pooled_d["35_36"], pooled_d["35_38"]
    )

    # Layer profile: relative deltas + successive cosine per layer
    layers = []
    layer_ids = sorted(stats["layer_dsq"]["35_36"])
    layer_cos = []
    for layer in layer_ids:
        d1 = stats["layer_dsq"]["35_36"][layer] ** 0.5
        d2 = stats["layer_dsq"]["36_38"][layer] ** 0.5
        d13 = stats["layer_dsq"]["35_38"][layer] ** 0.5
        c = cosine_from_dots(stats["layer_dot"][layer], d1, d2)
        if c is not None:
            layer_cos.append(c)
        layers.append(
            {
                "layer": layer,
                "delta_35_36": d1,
                "delta_36_38": d2,
                "delta_35_38": d13,
                "step_ratio": step_ratio(d1, d2),
                "cos_d35_36__d36_38": c,
            }
        )

    rumor_readout = {
        "note": (
            "If 3.8 were a pure continuation of 3.6, expect "
            "rel(35,38) > rel(36,38) and often cos(Δ35→36, Δ36→38) > 0. "
            "If 3.8 continued mainly from 3.5 (or both branched from a shared "
            "ancestor), expect rel(35,38) ≲ rel(36,38) and/or negative successive cosine. "
            "These are geometric hints only."
        ),
        "pooled_rel_35_38_over_35": _rel_delta(total_dsq["35_38"], total_l2sq["35"]),
        "pooled_rel_36_38_over_36": _rel_delta(total_dsq["36_38"], total_l2sq["36"]),
        "pooled_rel_35_36_over_35": _rel_delta(total_dsq["35_36"], total_l2sq["35"]),
        "closer_to_35_than_36": None,
        "successive_delta_cosine": cos_succ,
    }
    a = rumor_readout["pooled_rel_35_38_over_35"]
    b = rumor_readout["pooled_rel_36_38_over_36"]
    if a is not None and b is not None:
        rumor_readout["closer_to_35_than_36"] = bool(a < b)

    return {
        "case": CASE,
        "float_tensors": stats["n_float"],
        "skipped_nonfloat": stats["skipped_nonfloat"],
        "bit_identical_tensor_counts": stats["identical"],
        "pooled": {
            "l2": pooled_l2,
            "delta_l2": pooled_d,
            "rel_delta": {
                "35_36_over_35": _rel_delta(total_dsq["35_36"], total_l2sq["35"]),
                "36_38_over_36": _rel_delta(total_dsq["36_38"], total_l2sq["36"]),
                "35_38_over_35": _rel_delta(total_dsq["35_38"], total_l2sq["35"]),
            },
            "cos_d35_36__d36_38": cos_succ,
            "cos_d35_36__d35_38": cos_branch,
            "step_ratio_36_38_over_35_36": step_ratio(
                pooled_d["35_36"], pooled_d["36_38"]
            ),
        },
        "groups": groups,
        "layer_profile": layers,
        "layer_successive_cosine_stats": summarize(layer_cos),
        "rumor_readout": rumor_readout,
    }


def _qwen_rank_eligible(shape) -> bool:
    """Looser than DeepSeek: Qwen dense MLP/DeltaNet often has min side 5120.

    Still skips embed/lm_head-scale matrices (prod > ~1e8).
    """
    if len(shape) != 2:
        return False
    m, n = int(shape[0]), int(shape[1])
    mn = min(m, n)
    prod = m * n
    if mn < 32:
        return False
    if prod > 100_000_000:
        return False
    return True


def audit_update_rank(root: Path, per_group: int = 8, svd_max_side: int = 2048) -> dict:
    roots = _roots(root)
    maps = load_weight_maps(roots)
    dtypes = dtype_catalog(roots["38"], maps["38"])
    bucket_names = (
        "lang_mlp",
        "lang_linear_attn",
        "lang_full_attn",
        "vision",
        "mtp",
    )
    candidates = {name: [] for name in bucket_names}
    for key, dtype in dtypes.items():
        g = qwen27b_group_of(key)
        if g not in candidates or dtype not in FLOAT_DTYPES:
            continue
        header = read_safetensors_header(roots["38"] / maps["38"][key])
        shape = header[key]["shape"]
        if not _qwen_rank_eligible(shape):
            continue
        candidates[g].append((key, shape))

    results = {}
    for group, mats in candidates.items():
        if not mats:
            results[group] = {"eligible": 0, "selected": []}
            continue
        count = min(per_group, len(mats))
        idxs = np.linspace(0, len(mats) - 1, count, dtype=int)
        selected = []
        for i in idxs:
            key, shape = mats[int(i)]
            # float32 deltas; large mats get row/col subsample inside effective_rank_fraction
            w35 = load_numpy(roots["35"] / maps["35"][key], key).astype(np.float32, copy=False)
            w36 = load_numpy(roots["36"] / maps["36"][key], key).astype(np.float32, copy=False)
            w38 = load_numpy(roots["38"] / maps["38"][key], key).astype(np.float32, copy=False)
            selected.append(
                {
                    "key": key,
                    "shape": list(shape),
                    "35_to_36": effective_rank_fraction(
                        w36 - w35, max_side=svd_max_side, seed=0
                    ),
                    "36_to_38": effective_rank_fraction(
                        w38 - w36, max_side=svd_max_side, seed=0
                    ),
                    "35_to_38": effective_rank_fraction(
                        w38 - w35, max_side=svd_max_side, seed=0
                    ),
                }
            )
            del w35, w36, w38
            gc.collect()
            print(
                json.dumps(
                    {"update_rank_done": key, "group": group, "shape": list(shape)},
                    ensure_ascii=False,
                ),
                flush=True,
                file=sys.stderr,
            )
        results[group] = {
            "eligible": len(mats),
            "selected": selected,
            "svd_max_side": svd_max_side,
        }
    return {"case": CASE, "groups": results}


def audit_all_light(root: Path, per_group: int = 8) -> dict:
    return {
        "case": CASE,
        "chain": list(case_chain(CASE)),
        "structure": audit_structure(root),
        "geometry": audit_geometry(root),
        "update_rank": audit_update_rank(root, per_group=per_group),
    }
