"""Offline isomorphic-checkpoint weight audits.

Adapters (``--case``):
  - ``deepseek-flash``: DeepSeek-V4.1-Flash (0910 / 1017 / 1214)
  - ``qwen27b``: Qwen3.5 / 3.6 / 3.8 dense 27B

Shared metrics: ``metrics``. Layout registry: ``cases``.
CLI: ``weight-audit`` / ``ds-flash-audit``.
"""

__version__ = "0.2.0"

from .cases import CASES, case_chain, case_repo_names

# Backward-compatible aliases for the DeepSeek adapter.
DEFAULT_TAGS = ("0910", "1017", "1214")
DEFAULT_REPO_NAMES = case_repo_names("deepseek-flash")

__all__ = [
    "CASES",
    "DEFAULT_REPO_NAMES",
    "DEFAULT_TAGS",
    "__version__",
    "case_chain",
    "case_repo_names",
]
