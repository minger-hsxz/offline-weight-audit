#!/usr/bin/env bash
# Light Qwen3.5/3.6/3.8-27B geometry audits (no generation / no deploy).
set -euo pipefail
ROOT="${1:?usage: run_qwen27b_light.sh /path/to/models/Qwen}"
OUT="${2:-./out_qwen27b_light.json}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
python -m ds_flash_audit --case qwen27b --root "$ROOT" --out "$OUT" all-light --per-group 8
# same as: weight-audit --case qwen27b --root "$ROOT" --out "$OUT" all-light
