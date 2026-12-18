"""Offline checkpoint weight audits.

DeepSeek-V4.1-Flash (0910 / 1017 / 1214) is the first shipped adapter;
shared metrics live here and can be reused for later model cases.
"""

__version__ = "0.1.0"

DEFAULT_TAGS = ("0910", "1017", "1214")
DEFAULT_REPO_NAMES = {
    "0910": "DeepSeek-V4.1-Flash",
    "1017": "DeepSeek-V4.1-Flash-1017",
    "1214": "DeepSeek-V4.1-Flash-1214",
}
