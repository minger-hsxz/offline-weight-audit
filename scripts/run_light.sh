#!/usr/bin/env bash
# Light audits only (no multi-hour FP4 / Engram full scans).
set -euo pipefail
ROOT="${1:?usage: run_light.sh /path/to/models/deepseek-ai}"
OUT="${2:-./out_light.json}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
python -m ds_flash_audit all-light --root "$ROOT" --out "$OUT" --per-group 8
