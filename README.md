# Offline Checkpoint Weight Audit

离线对比**同构（或近似同构）公开 checkpoint** 的小工具与案例报告：读权重文件做结构 / 尺度 / 更新步长 / 有效秩等统计，**不部署模型、不跑生成**。

当前已落地的案例是 **DeepSeek-V4.1-Flash（0910 / 1017 / 1214）**；仓库定位是可扩展的权重量测框架，后续会按同样口径补其他模型（需各自适配张量命名与量化布局）。

---

## 说明

第一案对照 [社区帖](https://linux.do/t/topic/3362238)。原帖情绪非常饱满；这里**只核对其中可离线检验的技术说法**（同构 checkpoint、范数收缩、更新步长、有效秩、Engram 变更等），并在复用其测量逻辑之外做了若干扩展，不讨论情绪与价值判断。

有效性仍受原帖理论与口径约束：我们按该思路实现并扩展，并不另行担保这套分析一定正确或完备。表中与帖子不一致的条目，**可能**只是与本次实现下的测量不符（口径/操作化未对齐），而不等于原帖必然有误。

公开代码主要方便他人复现本案例，并改路径、张量命名与量化布局后，在其他模型上做同类离线审计。

---

## 仓库结构

| 路径 | 内容 |
|------|------|
| [`docs/METHOD.md`](docs/METHOD.md) | 通用指标：收缩、步长比、有效秩、量化能量等 |
| [`docs/REPORT.md`](docs/REPORT.md) | **案例**：DeepSeek-V4.1-Flash 对社区帖的复现结论 |
| [`ds_flash_audit/`](ds_flash_audit/) | 当前可跑的 Python 实现（第一案适配器；CLI：`ds-flash-audit`） |
| [`examples/results_summary.json`](examples/results_summary.json) | DeepSeek 案一次实测摘要 |
| [`scripts/run_light.sh`](scripts/run_light.sh) | DeepSeek 案轻量复跑示例 |

通用部分（范数、差分、有效秩、safetensors 读法）可复用；模型相关部分（目录约定、专家 FP4、Engram 名）按案例改。

---

## 案例速览：DeepSeek-V4.1-Flash

- **与本次实现一致**：张量清单同构（96085）；1017↔1214 路由偏置冻结；主干浮点更新步长比中位约 **1.62**；**FP4 专家合计缩约 4.05%**（约 95% 矩阵在 3.8%～4.3%）。  
- **与本次实现不一致**（也可能是复现口径未对齐原意）：「记忆表几乎不动」「全体参数整齐缩 4%」、投机解码「2.5～3.5×」、写回「约 8%」等。  

完整对照表见 [`docs/REPORT.md`](docs/REPORT.md)。

### 环境与安装

- Python **≥ 3.9**
- DeepSeek 三版合计约 **1.5TB** 磁盘（视下载源略有差异）
- 依赖：`numpy`、`safetensors`、`ml_dtypes`

```bash
pip install -e .
# 仅装依赖、不装命令入口时：
# pip install -r requirements.txt
```

### 数据布局（DeepSeek 案）

```text
<root>/
  DeepSeek-V4.1-Flash/
  DeepSeek-V4.1-Flash-1017/
  DeepSeek-V4.1-Flash-1214/
```

权重可从 **Hugging Face** 或 **ModelScope（魔搭）** 下载；本案例复现用的是魔搭。

```bash
# Hugging Face
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-ai/DeepSeek-V4.1-Flash-1214
# 同样下载 DeepSeek-V4.1-Flash-1017 与 DeepSeek-V4.1-Flash

# ModelScope（魔搭）
modelscope download --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local_dir /data/models/deepseek-ai/DeepSeek-V4.1-Flash-1214
```

### 快速跑 / 重活

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
ds-flash-audit all-light --root /data/models/deepseek-ai --out out_light.json
# bash scripts/run_light.sh /data/models/deepseek-ai out_light.json

# 全量 FP4 / Engram 耗时长，建议先 all-light
ds-flash-audit fp4-experts --root /data/models/deepseek-ai --stride 1 --out out_fp4.json
ds-flash-audit engram --root /data/models/deepseek-ai --out out_engram.json
```

子命令：`structure` · `gate-bias` · `float-norms` · `fp4-experts` · `engram` · `update-rank` · `all-light`。

---

## 想加下一个模型时改什么

1. **目录与 index**：多版本 checkpoint 的本地布局、`weight_map` 是否同构。  
2. **分组规则**：哪些键算主干 / 专家 / 视觉等（现见 `ds_flash_audit.io.group_of`）。  
3. **量化布局**：若有 FP4/FP8 专家或大表，按官方 convert 写反量化与 memmap（现见 `fp4.py`、Engram 审计）。  
4. **案例报告**：在 `docs/` 增加该模型的结论表；通用指标定义仍放 `METHOD.md`。  

当前 CLI 入口名 `ds-flash-audit` 仍绑定第一案；通用化入口会随新案例再拆。

---

## 方法（一句话）

在同构 checkpoint 上比较 **参数位移** 与 **参数尺度**：小张量可逐字节比对；浮点用 Frobenius 范数与差分步长；量化块按公开布局做能量统计；大表用 memmap 做码字变更。详见 [`docs/METHOD.md`](docs/METHOD.md)。

## 许可

MIT。本仓库**不包含**模型权重；请遵守各模型权重许可证与下载源条款。量化/布局以各模型官方脚本为准。
