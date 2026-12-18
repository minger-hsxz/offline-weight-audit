"""Concrete offline audits for the DeepSeek-V4.1-Flash case (first adapter)."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import fp4
from .io import (
    dtype_catalog,
    group_of,
    load_numpy,
    load_weight_maps,
    memmap_u8,
    read_safetensors_header,
    resolve_roots,
)
from .metrics import FLOAT_DTYPES, contraction_pct, effective_rank_fraction, step_ratio, summarize, to_f64


def audit_structure(root: Path) -> dict:
    roots = resolve_roots(root)
    maps = load_weight_maps(roots)
    keys = sorted(maps["0910"])
    equal = set(maps["0910"]) == set(maps["1017"]) == set(maps["1214"])
    return {
        "tensor_count": len(keys),
        "keysets_equal": equal,
        "shard_counts": {tag: len(set(wm.values())) for tag, wm in maps.items()},
    }


def audit_gate_bias(root: Path) -> dict:
    roots = resolve_roots(root)
    maps = load_weight_maps(roots)
    bias_keys = [
        k
        for k in maps["1214"]
        if k.endswith("ffn.gate.bias") or k.endswith("ffn.gate.bias_vl")
    ]
    same = {"0910_1017": 0, "1017_1214": 0, "0910_1214": 0}
    maxabs_ab = []
    for key in bias_keys:
        arrs = {
            tag: load_numpy(roots[tag] / maps[tag][key], key)
            for tag in ("0910", "1017", "1214")
        }
        ab = arrs["0910"].tobytes() == arrs["1017"].tobytes()
        bc = arrs["1017"].tobytes() == arrs["1214"].tobytes()
        ac = arrs["0910"].tobytes() == arrs["1214"].tobytes()
        same["0910_1017"] += int(ab)
        same["1017_1214"] += int(bc)
        same["0910_1214"] += int(ac)
        maxabs_ab.append(
            float(np.max(np.abs(to_f64(arrs["0910"]) - to_f64(arrs["1017"]))))
        )
    return {
        "n": len(bias_keys),
        "bit_identical": same,
        "maxabs_0910_1017": summarize(maxabs_ab),
    }


def audit_float_norms(root: Path) -> dict:
    roots = resolve_roots(root)
    maps = load_weight_maps(roots)
    dtypes = dtype_catalog(roots["1214"], maps["1214"])
    group_l2sq = {tag: defaultdict(float) for tag in roots}
    group_dsq = {"0910_1017": defaultdict(float), "1017_1214": defaultdict(float)}
    layer_dsq = {"0910_1017": defaultdict(float), "1017_1214": defaultdict(float)}
    n = 0
    for key, dtype in dtypes.items():
        if dtype not in FLOAT_DTYPES or "engram.embed.weight" in key:
            continue
        a = to_f64(load_numpy(roots["0910"] / maps["0910"][key], key))
        b = to_f64(load_numpy(roots["1017"] / maps["1017"][key], key))
        c = to_f64(load_numpy(roots["1214"] / maps["1214"][key], key))
        g = group_of(key)
        group_l2sq["0910"][g] += float(np.sum(a * a))
        group_l2sq["1017"][g] += float(np.sum(b * b))
        group_l2sq["1214"][g] += float(np.sum(c * c))
        d1 = a - b
        d2 = b - c
        group_dsq["0910_1017"][g] += float(np.sum(d1 * d1))
        group_dsq["1017_1214"][g] += float(np.sum(d2 * d2))
        if key.startswith("layers."):
            layer = int(key.split(".")[1])
            layer_dsq["0910_1017"][layer] += float(np.sum(d1 * d1))
            layer_dsq["1017_1214"][layer] += float(np.sum(d2 * d2))
        n += 1
    groups = {}
    for g in sorted(set(group_l2sq["1017"]) | set(group_l2sq["1214"])):
        l1 = group_l2sq["1017"][g] ** 0.5
        l2 = group_l2sq["1214"][g] ** 0.5
        groups[g] = {
            "l2_1017": l1,
            "l2_1214": l2,
            "contraction_pct": contraction_pct(l1, l2),
            "step_ratio": step_ratio(
                group_dsq["0910_1017"][g] ** 0.5, group_dsq["1017_1214"][g] ** 0.5
            ),
        }
    ratios = []
    for layer in sorted(layer_dsq["0910_1017"]):
        r = step_ratio(
            layer_dsq["0910_1017"][layer] ** 0.5, layer_dsq["1017_1214"][layer] ** 0.5
        )
        if r is not None:
            ratios.append(r)
    in_band = sum(1 for r in ratios if 1.5 <= r <= 2.5)
    return {
        "float_tensors": n,
        "groups": groups,
        "layer_step_ratio_stats": summarize(ratios),
        "layer_step_ratio_in_1_5_2_5": {"count": in_band, "n": len(ratios)},
    }


def audit_fp4_experts(root: Path, stride: int = 1) -> dict:
    roots = resolve_roots(root)
    maps = load_weight_maps(roots)
    pattern = re.compile(r"layers\.\d+\.ffn\.experts\.(\d+)\.w[123]\.weight$")
    totals = np.zeros(2, dtype=np.float64)
    contractions = []
    n = 0
    for key in sorted(maps["1017"], key=lambda k: (maps["1017"][k], k)):
        match = pattern.fullmatch(key)
        if match is None or int(match.group(1)) % stride:
            continue
        norms_sq = []
        for tag in ("1017", "1214"):
            weight, scale = fp4.open_expert_pair(roots[tag], maps[tag], key)
            norms_sq.append(fp4.squared_norm(weight, scale))
        totals += np.asarray(norms_sq)
        before, after = np.sqrt(norms_sq)
        c = contraction_pct(before, after)
        if c is not None:
            contractions.append(c)
        n += 1
        if n % 500 == 0:
            print(json.dumps({"progress_matrices": n}), flush=True)
    pooled = contraction_pct(float(np.sqrt(totals[0])), float(np.sqrt(totals[1])))
    return {
        "stride": stride,
        "matrices": len(contractions),
        "pooled_contraction_pct": pooled,
        "contraction_stats": summarize(contractions),
        "in_3_8_to_4_3": sum(1 for c in contractions if 3.8 <= c <= 4.3),
    }


def audit_engram_tables(root: Path, row_chunk: int = 131072) -> dict:
    roots = resolve_roots(root)
    maps = load_weight_maps(roots)
    out = {}
    for key in sorted(maps["1017"]):
        if not key.endswith("engram.embed.weight"):
            continue
        left, info = memmap_u8(roots["1017"] / maps["1017"][key], key)
        right, info2 = memmap_u8(roots["1214"] / maps["1214"][key], key)
        if info["dtype"] != "F8_E4M3" or info["shape"] != info2["shape"]:
            raise ValueError("unexpected engram meta for %s" % key)
        rows, cols = info["shape"]
        changed_rows = changed_entries = 0
        for start in range(0, rows, row_chunk):
            stop = min(rows, start + row_chunk)
            changed = left[start:stop] != right[start:stop]
            changed_rows += int(np.count_nonzero(changed.any(axis=1)))
            changed_entries += int(np.count_nonzero(changed))
        nbytes = info["data_offsets"][1] - info["data_offsets"][0]
        out[key] = {
            "shape": list(info["shape"]),
            "gb": nbytes / 1e9,
            "changed_row_fraction": changed_rows / float(rows),
            "changed_entry_fraction": changed_entries / float(rows * cols),
            "changed_rows": changed_rows,
            "changed_entries": changed_entries,
        }
        print(json.dumps({"key": key, **out[key]}, ensure_ascii=False), flush=True)
    return out


def audit_update_rank(root: Path, per_group: int = 8) -> dict:
    roots = resolve_roots(root)
    maps = load_weight_maps(roots)
    dtypes = dtype_catalog(roots["1214"], maps["1214"])
    candidates = {"backbone": [], "vision": [], "aligner": []}
    for key, dtype in dtypes.items():
        g = group_of(key)
        if g not in candidates or dtype not in FLOAT_DTYPES:
            continue
        header = read_safetensors_header(roots["1214"] / maps["1214"][key])
        shape = header[key]["shape"]
        if len(shape) != 2:
            continue
        if not (128 <= min(shape) <= 2048 and int(np.prod(shape)) <= 8388608):
            continue
        candidates[g].append((key, shape))
    results = {}
    for group, mats in candidates.items():
        selected = []
        if not mats:
            results[group] = {"eligible": 0, "selected": []}
            continue
        count = min(per_group, len(mats))
        idxs = np.linspace(0, len(mats) - 1, count, dtype=int)
        for i in idxs:
            key, shape = mats[int(i)]
            weights = [
                to_f64(load_numpy(roots[tag] / maps[tag][key], key))
                for tag in ("0910", "1017", "1214")
            ]
            selected.append(
                {
                    "key": key,
                    "shape": list(shape),
                    "0910_to_1017": effective_rank_fraction(weights[1] - weights[0]),
                    "1017_to_1214": effective_rank_fraction(weights[2] - weights[1]),
                }
            )
        results[group] = {"eligible": len(mats), "selected": selected}
    return results
