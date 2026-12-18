"""Command-line entry: ``ds-flash-audit`` / ``python -m ds_flash_audit``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .audits import (
    audit_engram_tables,
    audit_float_norms,
    audit_fp4_experts,
    audit_gate_bias,
    audit_structure,
    audit_update_rank,
)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="ds-flash-audit",
        description=(
            "Offline checkpoint weight audits "
            "(current adapter: DeepSeek-V4.1-Flash 0910/1017/1214). "
            "Does not deploy or run the model."
        ),
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory that contains DeepSeek-V4.1-Flash{,-1017,-1214}/",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write JSON summary to this path (default: stdout only for small audits)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("structure", help="Compare tensor-name inventories")
    sub.add_parser("gate-bias", help="Bit-identical checks on MoE gate biases")
    sub.add_parser("float-norms", help="Float tensor L2 norms / layer step ratios")
    p_fp4 = sub.add_parser("fp4-experts", help="Dequantized FP4 expert contractions")
    p_fp4.add_argument("--stride", type=int, default=1, help="Keep experts with id %% stride == 0")
    sub.add_parser("engram", help="Full FP8 Engram table change fractions")
    p_rank = sub.add_parser("update-rank", help="Effective-rank sampling of float updates")
    p_rank.add_argument("--per-group", type=int, default=8)
    p_all = sub.add_parser(
        "all-light",
        help="structure + gate-bias + float-norms + update-rank (skips multi-hour FP4/engram)",
    )
    p_all.add_argument("--per-group", type=int, default=8)
    return parser


def _dump(obj, out=None):
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    print(text)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print("wrote %s" % out, file=sys.stderr)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root
    if not root.is_dir():
        parser.error("root not found: %s" % root)

    if args.cmd == "structure":
        _dump(audit_structure(root), args.out)
    elif args.cmd == "gate-bias":
        _dump(audit_gate_bias(root), args.out)
    elif args.cmd == "float-norms":
        _dump(audit_float_norms(root), args.out)
    elif args.cmd == "fp4-experts":
        _dump(audit_fp4_experts(root, stride=args.stride), args.out)
    elif args.cmd == "engram":
        _dump(audit_engram_tables(root), args.out)
    elif args.cmd == "update-rank":
        _dump(audit_update_rank(root, per_group=args.per_group), args.out)
    elif args.cmd == "all-light":
        result = {
            "structure": audit_structure(root),
            "gate_bias": audit_gate_bias(root),
            "float_norms": audit_float_norms(root),
            "update_rank": audit_update_rank(root, per_group=args.per_group),
        }
        _dump(result, args.out)
    else:
        parser.error("unknown command")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
