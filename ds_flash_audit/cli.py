"""Command-line entry: ``ds-flash-audit`` / ``python -m ds_flash_audit``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from . import audits as deepseek_audits
from . import qwen_audits
from .cases import CASES


def build_parser():
    parser = argparse.ArgumentParser(
        prog="weight-audit",
        description=(
            "Offline checkpoint weight audits "
            "(aliases: weight-audit, ds-flash-audit). "
            "Cases: deepseek-flash (default), qwen27b. "
            "Does not deploy or run the model."
        ),
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument(
        "--case",
        choices=sorted(CASES),
        default="deepseek-flash",
        help="Which multi-checkpoint case to audit (default: deepseek-flash)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help=(
            "Parent directory of case checkpoints. "
            "deepseek-flash: DeepSeek-V4.1-Flash{,-1017,-1214}/; "
            "qwen27b: Qwen3.{5,6,8}-27B/"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write JSON summary to this path (default: stdout only for small audits)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("structure", help="Compare tensor-name inventories")
    sub.add_parser(
        "gate-bias",
        help="Bit-identical checks on MoE gate biases (deepseek-flash only)",
    )
    sub.add_parser(
        "float-norms",
        help="Float tensor L2 norms / layer step ratios (deepseek-flash)",
    )
    sub.add_parser(
        "geometry",
        help="Pairwise distances + successive-delta cosine (qwen27b)",
    )
    p_fp4 = sub.add_parser(
        "fp4-experts", help="Dequantized FP4 expert contractions (deepseek-flash)"
    )
    p_fp4.add_argument("--stride", type=int, default=1, help="Keep experts with id %% stride == 0")
    sub.add_parser("engram", help="Full FP8 Engram table change fractions (deepseek-flash)")
    p_rank = sub.add_parser("update-rank", help="Effective-rank sampling of float updates")
    p_rank.add_argument("--per-group", type=int, default=8)
    p_all = sub.add_parser(
        "all-light",
        help="Case light suite (skips multi-hour DeepSeek FP4/engram)",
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


def _run_deepseek(args):
    root = args.root
    if args.cmd == "structure":
        _dump(deepseek_audits.audit_structure(root), args.out)
    elif args.cmd == "gate-bias":
        _dump(deepseek_audits.audit_gate_bias(root), args.out)
    elif args.cmd == "float-norms":
        _dump(deepseek_audits.audit_float_norms(root), args.out)
    elif args.cmd == "fp4-experts":
        _dump(deepseek_audits.audit_fp4_experts(root, stride=args.stride), args.out)
    elif args.cmd == "engram":
        _dump(deepseek_audits.audit_engram_tables(root), args.out)
    elif args.cmd == "update-rank":
        _dump(deepseek_audits.audit_update_rank(root, per_group=args.per_group), args.out)
    elif args.cmd == "all-light":
        result = {
            "case": "deepseek-flash",
            "structure": deepseek_audits.audit_structure(root),
            "gate_bias": deepseek_audits.audit_gate_bias(root),
            "float_norms": deepseek_audits.audit_float_norms(root),
            "update_rank": deepseek_audits.audit_update_rank(
                root, per_group=args.per_group
            ),
        }
        _dump(result, args.out)
    elif args.cmd == "geometry":
        raise SystemExit("geometry is for --case qwen27b")
    else:
        raise SystemExit("unknown command")


def _run_qwen(args):
    root = args.root
    if args.cmd == "structure":
        _dump(qwen_audits.audit_structure(root), args.out)
    elif args.cmd == "geometry":
        _dump(qwen_audits.audit_geometry(root), args.out)
    elif args.cmd == "update-rank":
        _dump(qwen_audits.audit_update_rank(root, per_group=args.per_group), args.out)
    elif args.cmd == "all-light":
        _dump(qwen_audits.audit_all_light(root, per_group=args.per_group), args.out)
    elif args.cmd in ("gate-bias", "float-norms", "fp4-experts", "engram"):
        raise SystemExit(
            "%s is DeepSeek-specific; for qwen27b use structure|geometry|update-rank|all-light"
            % args.cmd
        )
    else:
        raise SystemExit("unknown command")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root
    if not root.is_dir():
        parser.error("root not found: %s" % root)

    if args.case == "deepseek-flash":
        _run_deepseek(args)
    elif args.case == "qwen27b":
        _run_qwen(args)
    else:
        parser.error("unknown case")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
