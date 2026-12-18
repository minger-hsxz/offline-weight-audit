# Offline Checkpoint Weight Audit

[中文](README.md)

Compare **isomorphic (or near-isomorphic) public checkpoints** offline: structure, scale, update step size, effective rank, and related geometry. **No deploy, no generation.**

This repo is a small measurement toolkit plus reproducible case reports. Shared metrics stay fixed; each model case supplies directory layout, tensor grouping, and (if needed) dequant layouts.

Case writeups under `docs/` are primarily in Chinese (`METHOD.md`, `REPORT.md`, `QWEN27B.md`).

## Note on provenance

The measurement approach starts from reproducing the **offline-checkable technical claims** in a [community post](https://linux.do/t/topic/3362238) (isomorphic checkpoints, norm contraction, update step size, effective rank, Engram changes, etc.). The original post is emotionally charged; this work does **not** discuss that framing—only weight-side checks.

We implement that post’s operable ideas and then extend them—both in **analysis dimensions** (e.g. three-point relative displacement, successive-delta cosine) and in **model cases** (Qwen3.5/3.6/3.8-27B beyond DeepSeek-V4.1-Flash). **Validity remains tied to that post’s theory and operationalization**; we do not independently guarantee correctness or completeness. Where our numbers disagree with the post (or other claims), that **may** only reflect a mismatch with this implementation’s measurement choices—not that the source is necessarily wrong. Geometry alone does not prove training genealogy.

The public code is mainly so others can reproduce these cases and adapt paths, tensor names, and quant layouts to more models.

## Cases

| Case (`--case`) | Checkpoints | What it stresses |
|-----------------|-------------|------------------|
| `deepseek-flash` (default) | DeepSeek-V4.1-Flash 0910 / 1017 / 1214 | MoE gate bias, float norms, **FP4 experts**, Engram tables |
| `qwen27b` | Qwen3.5 / 3.6 / 3.8 dense 27B | Pairwise relative L2, successive-delta **cosine**, rank sampling |

- Case 1: [`docs/REPORT.md`](docs/REPORT.md)
- Case 2: [`docs/QWEN27B.md`](docs/QWEN27B.md)
- Metrics: [`docs/METHOD.md`](docs/METHOD.md)

## Install

- Python **≥ 3.9**
- Dependencies: `numpy`, `safetensors`, `ml_dtypes`

```bash
pip install -e .
# or: pip install -r requirements.txt
```

CLI entry points (same program): `weight-audit` / `ds-flash-audit`.

Put `--root` / `--case` / `--out` **before** the subcommand.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
weight-audit --case deepseek-flash --root /path/to/deepseek-ai --out out_light.json all-light
weight-audit --case qwen27b --root /path/to/Qwen --out out_qwen.json all-light
```

## Layout

```text
docs/           METHOD + per-case reports (Chinese)
ds_flash_audit/ Python package
examples/       Compact summaries + full Qwen JSON
scripts/        Thin all-light wrappers
```

| Path | Role |
|------|------|
| [`examples/deepseek_flash_summary.json`](examples/deepseek_flash_summary.json) | DeepSeek snapshot |
| [`examples/qwen27b_summary.json`](examples/qwen27b_summary.json) | Qwen snapshot |
| [`examples/qwen27b_results.json`](examples/qwen27b_results.json) | Full Qwen `all-light` JSON |

Weights are **not** shipped. Download from Hugging Face or ModelScope; obey each model’s license.

---

## Case 1 — DeepSeek-V4.1-Flash

**Disk:** three checkpoints ≈ **1.5TB** total.

```text
<root>/
  DeepSeek-V4.1-Flash/            # 0910
  DeepSeek-V4.1-Flash-1017/
  DeepSeek-V4.1-Flash-1214/
```

```bash
modelscope download --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local_dir /data/models/deepseek-ai/DeepSeek-V4.1-Flash-1214

weight-audit --root /data/models/deepseek-ai --out out_light.json all-light
# Heavy: fp4-experts / engram
```

Subcommands: `structure` · `gate-bias` · `float-norms` · `fp4-experts` · `engram` · `update-rank` · `all-light`.

**Headline (this implementation):** isomorphic **96085** tensors; 1017↔1214 gate biases frozen; backbone step-ratio median ≈ **1.62**; FP4 experts pooled contraction ≈ **4.05%**. Full table in [`docs/REPORT.md`](docs/REPORT.md).

---

## Case 2 — Qwen3.5 / 3.6 / 3.8 27B

**Disk:** ≈ **3×52GB** BF16. Official text claims an **architectural** Qwen3.5 foundation, not a documented weight lineage 3.5→3.8 vs 3.5→3.6→3.8.

```text
<root>/
  Qwen3.5-27B/
  Qwen3.6-27B/
  Qwen3.8-27B/
```

```bash
modelscope download --model Qwen/Qwen3.5-27B --local_dir /data/models/Qwen/Qwen3.5-27B
modelscope download --model Qwen/Qwen3.6-27B --local_dir /data/models/Qwen/Qwen3.6-27B
modelscope download --model Qwen/Qwen3.8-27B --local_dir /data/models/Qwen/Qwen3.8-27B

weight-audit --case qwen27b --root /data/models/Qwen --out out_qwen.json all-light
```

Subcommands: `structure` · `geometry` · `update-rank` · `all-light`.

**Headline geometry (ModelScope, 2026-12-18):** rel. steps 3.5→3.6 ≈ **0.265**, 3.6→3.8 ≈ **0.465**, 3.5→3.8 ≈ **0.451**; \(\cos(\Delta_{3.5\to3.6},\Delta_{3.6\to3.8})\approx\mathbf{-0.317}\). Suggests not a clean serial path through 3.6—still only a geometric hint. See [`docs/QWEN27B.md`](docs/QWEN27B.md).

---

## Adding another model

1. Register tag → dirs in [`cases.py`](ds_flash_audit/cases.py).  
2. Add grouping (`io.group_of` / `io.qwen27b_group_of`).  
3. If quantized, follow vendor convert scripts (`fp4.py`, Engram audits).  
4. Add a case doc under `docs/`; keep shared definitions in `METHOD.md`.  
5. Wire `--case` in [`cli.py`](ds_flash_audit/cli.py).

## Method (one line)

On matched checkpoints, compare **parameter displacement** and **parameter scale**. Details: [`docs/METHOD.md`](docs/METHOD.md).

## License

MIT. No model weights in this repository. Follow each model’s weight license and download-source terms.
