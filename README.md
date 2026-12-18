# 离线 Checkpoint 权重审计

[English](README.en.md)

离线对比**同构（或近似同构）公开 checkpoint**：结构、尺度、更新步长、有效秩及相关几何量。**不部署、不跑生成。**

本仓库是小型量测工具 + 可复现案例报告：通用指标固定；每个模型案例各自提供目录约定、张量分组，以及（如有）反量化布局。

## 说明

方法起点是复现 [社区帖](https://linux.do/t/topic/3362238) 里**可离线检验**的技术说法（同构 checkpoint、范数收缩、更新步长、有效秩、Engram 变更等）。原帖情绪非常饱满；这里**不讨论情绪与价值判断**，只做权重侧核对。

我们按该帖的思路实现，并在其上做了扩展——包括**分析维度**（例如三点相对位移、连续差分夹角）和**模型案例**（在 DeepSeek-V4.1-Flash 之外增加 Qwen3.5/3.6/3.8-27B）。**有效性仍受原帖理论与口径约束**：我们不另行担保这套分析一定正确或完备。与帖子（或其他来源说法）不一致的条目，**可能**只是与本次实现下的测量不符（口径/操作化未对齐），而不等于来源必然有误。几何量本身也不能证明训练谱系。

公开代码主要方便他人复现这些案例，并改路径、张量命名与量化布局后，在其他模型上做同类离线审计。

## 原理（极简）

在同构 checkpoint 上比两件事：**参数走了多远**、**尺度变没变**。

- **L2 / Frobenius 范数**：把一张（或一组）权重当成大向量，量「有多大」；两版之差的范数就是「更新走了多远」（步长）。范数变小叫收缩。步长只能说明位移大小，**不能**直接换算成算力或训练步数。

- **秩 → LoRA → 有效秩**：线性代数里，矩阵的**秩**是独立行/列的个数，也就是这个变换真正占了多少个独立方向；秩远小于 $\min(m,n)$ 就是低秩。常见的 **LoRA** 正是假定微调更新 $\Delta W$ 可写成两个瘦矩阵之积（秩 $r$ 很小），所以只训很少参数。反过来，若真实 $\Delta W$ 几乎满秩，就更像全身在动，而不像一个窄 LoRA 补丁。我们报的**有效秩**是奇异值谱的软版本（再除以满秩上界）：接近 1 ≈ 很多方向都在动；很低 ≈ 更像窄低秩补丁。大矩阵会先子采样再估。

此外还可看三点相对位移、连续差分夹角，以及量化能量 / 大表码字变更等。定义与边界见 [`docs/METHOD.md`](docs/METHOD.md)。

## 案例

| `--case` | Checkpoint | 侧重点 |
|----------|------------|--------|
| `deepseek-flash`（默认） | DeepSeek-V4.1-Flash 0910 / 1017 / 1214 | MoE gate bias、浮点范数、**FP4 专家**、Engram |
| `qwen27b` | Qwen3.5 / 3.6 / 3.8 dense 27B | 社区假说几何旁证；**工具可迁移**（相对 L2 / 夹角 / 有效秩） |

- 案例 1 报告：[`docs/REPORT.md`](docs/REPORT.md)
- 案例 2 报告：[`docs/QWEN27B.md`](docs/QWEN27B.md)
- 指标定义：[`docs/METHOD.md`](docs/METHOD.md)

## 安装

- Python **≥ 3.9**
- 依赖：`numpy`、`safetensors`、`ml_dtypes`

```bash
pip install -e .
# 或: pip install -r requirements.txt
```

命令入口（同一程序）：`weight-audit` / `ds-flash-audit`。

`--root` / `--case` / `--out` 写在子命令**之前**（argparse 父级选项）。

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
weight-audit --case deepseek-flash --root /path/to/deepseek-ai --out out_light.json all-light
weight-audit --case qwen27b --root /path/to/Qwen --out out_qwen.json all-light
```

## 仓库结构

```text
docs/           方法说明 + 分案例报告
ds_flash_audit/ Python 包（案例登记、指标、适配器、CLI）
examples/       摘要 JSON + Qwen 全量结果
scripts/        all-light 薄封装
```

| 路径 | 内容 |
|------|------|
| [`ds_flash_audit/cases.py`](ds_flash_audit/cases.py) | tag → 目录名 |
| [`ds_flash_audit/metrics.py`](ds_flash_audit/metrics.py) | 共用 L2 / 收缩 / 步长比 / 夹角 / 有效秩 |
| [`ds_flash_audit/audits.py`](ds_flash_audit/audits.py) | DeepSeek 适配器 |
| [`ds_flash_audit/qwen_audits.py`](ds_flash_audit/qwen_audits.py) | Qwen 27B 适配器 |
| [`examples/deepseek_flash_summary.json`](examples/deepseek_flash_summary.json) | DeepSeek 实测摘要 |
| [`examples/qwen27b_summary.json`](examples/qwen27b_summary.json) | Qwen 实测摘要 |
| [`examples/qwen27b_results.json`](examples/qwen27b_results.json) | Qwen `all-light` 全量 JSON |

**不含模型权重**；请从 Hugging Face 或 ModelScope（魔搭）自行下载，并遵守各模型许可证。

---

## 案例 1 — DeepSeek-V4.1-Flash

**磁盘：** 三版合计约 **1.5TB**。

```text
<root>/
  DeepSeek-V4.1-Flash/            # 0910
  DeepSeek-V4.1-Flash-1017/
  DeepSeek-V4.1-Flash-1214/
```

```bash
# 魔搭示例（HF 亦可）
modelscope download --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local_dir /data/models/deepseek-ai/DeepSeek-V4.1-Flash-1214
```

```bash
weight-audit --root /data/models/deepseek-ai --out out_light.json all-light
# bash scripts/run_light.sh /data/models/deepseek-ai out_light.json

# 重活（数小时）：FP4 专家 + Engram
weight-audit --root /data/models/deepseek-ai --out out_fp4.json fp4-experts --stride 1
weight-audit --root /data/models/deepseek-ai --out out_engram.json engram
```

子命令：`structure` · `gate-bias` · `float-norms` · `fp4-experts` · `engram` · `update-rank` · `all-light`。

测量结论与对照表见 [`docs/REPORT.md`](docs/REPORT.md)。

---

## 案例 2 — Qwen3.5 / 3.6 / 3.8 27B

**磁盘：** 三版 BF16 约 **3×52GB**。一是用离线几何核对社区假说「**3.8 基于 3.5 续训（而非从 3.6 接着来）**」；二是作为 DeepSeek 案之外的第二套 checkpoint，验证共用指标与 `--case` 适配是否可迁移到 dense 模型。官方只明确架构底座是 Qwen3.5，**没有**声明权重谱系。读数与边界见 [`docs/QWEN27B.md`](docs/QWEN27B.md)。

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
# bash scripts/run_qwen27b_light.sh /data/models/Qwen out_qwen.json
```

子命令：`structure` · `geometry` · `update-rank` · `all-light`  
（DeepSeek 专用子命令在本案会报错。）

---

## 想加下一个模型时改什么

1. 在 [`cases.py`](ds_flash_audit/cases.py) 登记 tag→目录。  
2. 补分组规则（见 `io.group_of` / `io.qwen27b_group_of`）。  
3. 若有量化，按厂商 convert 写反量化 / memmap（`fp4.py`、Engram 审计）。  
4. 在 `docs/` 写案例说明；通用定义仍放 `METHOD.md`。  
5. 在 [`cli.py`](ds_flash_audit/cli.py) 用 `--case` 挂上适配器。

## 许可

MIT。本仓库**不包含**模型权重；请遵守各模型权重许可证与下载源条款。量化/布局以各模型官方脚本为准。
