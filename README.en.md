# Offline Checkpoint Weight Audit

[中文](README.md)

Compare **isomorphic (or near-isomorphic) public checkpoints** offline: structure, scale, update step size, effective rank, and related geometry. **No deploy, no generation.**

This repo is a small measurement toolkit plus reproducible case reports. Shared metrics stay fixed; each model case supplies directory layout, tensor grouping, and (if needed) dequant layouts.

Case writeups under `docs/` are primarily in Chinese (`METHOD.md`, `REPORT.md`, `QWEN27B.md`).

## Note on provenance

The measurement approach starts from reproducing the **offline-checkable technical claims** in a [community post](https://linux.do/t/topic/3362238) (isomorphic checkpoints, norm contraction, update step size, effective rank, Engram changes, etc.). The original post is emotionally charged; this work does **not** discuss that framing—only weight-side checks.

We implement that post’s operable ideas and then extend them—both in **analysis dimensions** (e.g. three-point relative displacement, successive-delta cosine) and in **model cases** (Qwen3.5/3.6/3.8-27B beyond DeepSeek-V4.1-Flash). **Validity remains tied to that post’s theory and operationalization**; we do not independently guarantee correctness or completeness. Where our numbers disagree with the post (or other claims), that **may** only reflect a mismatch with this implementation’s measurement choices—not that the source is necessarily wrong. Geometry alone does not prove training genealogy.

The public code is mainly so others can reproduce these cases and adapt paths, tensor names, and quant layouts to more models.

## Method (brief)

On matched checkpoints we compare **how far parameters moved** and **whether scale changed**.

- **L2 / Frobenius norm**: treat a tensor (or group) as one big vector—“how large”; the norm of the difference is update **step size**. Shrinkage means the norm got smaller. Step size is displacement only—**not** FLOPs or optimizer steps.

- **Rank → LoRA → effective rank**: in linear algebra, a matrix’s **rank** is the number of independent rows/columns—how many independent directions the map really uses; much smaller than $\min(m,n)$ means low-rank. **LoRA** assumes a fine-tune update $\Delta W$ factors into two thin matrices (small rank $r$), so few parameters are trained. Conversely, a nearly full-rank $\Delta W$ looks like broad motion, not a narrow LoRA patch. Our **effective rank** is a soft singular-spectrum version (then divided by the full-rank ceiling): near 1 ≈ many directions move; very low ≈ narrow low-rank patch. Large matrices are subsampled first.

We also use three-point relative displacement, successive-delta cosine, and (when present) quant energy / table codeword change. Formal defs: [`docs/METHOD.md`](docs/METHOD.md).

## Cases

| Case (`--case`) | Checkpoints | What it stresses |
|-----------------|-------------|------------------|
| `deepseek-flash` (default) | DeepSeek-V4.1-Flash 0910 / 1017 / 1214 | MoE gate bias, float norms, **FP4 experts**, Engram tables |
| `qwen27b` | Qwen3.5 / 3.6 / 3.8 dense 27B | Community-hypothesis geometry; **portability** of shared metrics |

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

Findings and comparison table: [`docs/REPORT.md`](docs/REPORT.md).

---

## Case 2 — Qwen3.5 / 3.6 / 3.8 27B

**Disk:** ≈ **3×52GB** BF16. Two roles: (1) check the community hypothesis that **3.8 continues from 3.5 (not from 3.6)** via offline geometry; (2) a second, dense checkpoint family to show shared metrics and `--case` adapters are **portable** beyond DeepSeek. Official text only claims an **architectural** Qwen3.5 foundation, not a weight lineage. Numbers and caveats: [`docs/QWEN27B.md`](docs/QWEN27B.md).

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

---

## Adding another model

1. Register tag → dirs in [`cases.py`](ds_flash_audit/cases.py).  
2. Add grouping (`io.group_of` / `io.qwen27b_group_of`).  
3. If quantized, follow vendor convert scripts (`fp4.py`, Engram audits).  
4. Add a case doc under `docs/`; keep shared definitions in `METHOD.md`.  
5. Wire `--case` in [`cli.py`](ds_flash_audit/cli.py).

## License

MIT. No model weights in this repository. Follow each model’s weight license and download-source terms.
