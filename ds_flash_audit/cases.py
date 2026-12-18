"""Named checkpoint cases (directory layouts + tags)."""
from __future__ import annotations

from typing import Dict, Tuple

# tag -> subdirectory under --root
CASES = {
    "deepseek-flash": {
        "0910": "DeepSeek-V4.1-Flash",
        "1017": "DeepSeek-V4.1-Flash-1017",
        "1214": "DeepSeek-V4.1-Flash-1214",
    },
    # Qwen3.5 / 3.6 / 3.8 dense 27B post-trained releases (same arch keys).
    "qwen27b": {
        "35": "Qwen3.5-27B",
        "36": "Qwen3.6-27B",
        "38": "Qwen3.8-27B",
    },
}

# Ordered release chain used for successive deltas (A->B, B->C).
CASE_CHAIN = {
    "deepseek-flash": ("0910", "1017", "1214"),
    "qwen27b": ("35", "36", "38"),
}


def case_repo_names(case: str) -> Dict[str, str]:
    if case not in CASES:
        raise KeyError("unknown case %r; choose from %s" % (case, sorted(CASES)))
    return CASES[case]


def case_chain(case: str) -> Tuple[str, str, str]:
    if case not in CASE_CHAIN:
        raise KeyError("unknown case %r" % case)
    return CASE_CHAIN[case]
