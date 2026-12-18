# 权重分析方法说明

在**不部署、不跑生成**的前提下对比公开 checkpoint。

**指标定义是通用的**（收缩、步长比、相对位移、差分夹角、有效秩、量化能量、大表码字变更）。目录名与 FP4/Engram 细节以案例 **DeepSeek-V4.1-Flash** 为例；**Qwen 27B** 用同一套 L2 口径，并使用三点相对距离与 \(\cos(\Delta_{a\to b},\Delta_{b\to c})\)（见 [`QWEN27B.md`](QWEN27B.md)）。换模型时保留指标口径，替换路径、键名与反量化布局。

方法起点是复现社区帖里可操作的技术思路（原帖情绪另论）；随后扩展了分析维度（如相对位移、差分夹角）并加了其他模型案例。有效性仍随该口径，不另做完备性担保。不一致时，可能是原意未被完全对齐，而不等于来源必然有误。

## 1. 输入

每个案例在 `--root` 下放置若干同构（或近似同构）目录，见 [`cases.py`](../ds_flash_audit/cases.py)。每个目录含 `model.safetensors.index.json` 与分片权重。分析只读权重与配置。

DeepSeek 例：

```text
<root>/
  DeepSeek-V4.1-Flash/           # 0910
  DeepSeek-V4.1-Flash-1017/
  DeepSeek-V4.1-Flash-1214/
```

Qwen 例：

```text
<root>/
  Qwen3.5-27B/
  Qwen3.6-27B/
  Qwen3.8-27B/
```

## 2. 总体流程

```text
下载多版权重
    │
    ├─ index 对照（张量名、结构；可选 dtype 差异）
    ├─ 小张量精确 / 比特比较
    ├─ 浮点：L2、差分步长、（可选）差分夹角、有效秩抽样
    ├─ 若有量化专家：按块反量化后的范数与收缩
    └─ 若有大表：memmap 字节级变更统计
```

原则：

- **能 header 解决的不 load 整表**（dtype、shape、字节偏移）。
- **能量化还原再比范数**（专家 FP4），避免把打包码字直接当浮点。
- **大表优先 memmap + 分块**。
- **「更新步长」默认是 Frobenius \(\|W_t-W_{t-1}\|_2\)**，不是训练步数或 GPU 小时。
- 大矩阵有效秩可对边长做有上限的**固定种子子采样**后再 SVD（见 3.3）。

## 3. 指标定义

### 3.1 收缩（contraction）

\[
\mathrm{contraction}=1-\frac{\|W_{\mathrm{new}}\|_2}{\|W_{\mathrm{old}}\|_2}
\]

常写成百分比。组级范数先对各张量累加平方和再开方。

### 3.2 步长比（step ratio）

\[
\mathrm{step\_ratio}=\frac{\|W_{c}-W_{b}\|_2}{\|W_{b}-W_{a}\|_2}
\]

只说明参数位移大小，**不能**单独推出算力或数据量。

### 3.3 相对位移与差分夹角

相对位移（相对某一版范数）：

\[
\mathrm{rel}(a,b)=\frac{\|W_b-W_a\|_2}{\|W_a\|_2}
\]

连续两段更新的夹角：

\[
\cos(\Delta_{a\to b},\,\Delta_{b\to c})
=\frac{\langle W_b-W_a,\,W_c-W_b\rangle}{\|W_b-W_a\|_2\,\|W_c-W_b\|_2}
\]

负夹角表示后一段在 Frobenius 内积意义下部分撤回前一段位移。这是几何旁证，不是训练谱系证明。

### 3.4 有效秩（抽样）

对 \(\Delta W\) 做奇异值分解，用归一化奇异值的熵取指数得到有效秩，再除以 \(\min(m,n)\)（子采样后则除以子矩阵的 \(\min\)）。用于粗看更新是否「挤在少数方向」。边长超过 `max_side`（Qwen 案默认 2048）时先随机子采样行列再 SVD。

### 3.5 FP4 专家反量化（DeepSeek）

专家主体多为 `I8` 打包 + `F8_E8M0` 块缩放。按常见 E2M1 布局：每字节两个 4bit 值，每 32 个值一个 E8M0 scale。范数在块能量上累加，避免构造完整浮点矩阵。若与官方 convert 不一致，数字会整体偏移。

### 3.6 Engram 变更率（DeepSeek）

对 `engram.embed.weight`（FP8）做逐元素 `!=`：

- `changed_entry_fraction`：变了的存储格占比  
- `changed_row_fraction`：至少变一个元素的行占比  

这是**存储码字**变更，不是语义记忆的直接测量。

## 4. 推荐复跑命令

父级选项（`--case` / `--root` / `--out`）写在子命令**之前**：

```bash
pip install -e .
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2

weight-audit --root /path/to/deepseek-ai --out out_light.json all-light
weight-audit --root /path/to/deepseek-ai --out out_fp4.json fp4-experts --stride 1
weight-audit --root /path/to/deepseek-ai --out out_engram.json engram

weight-audit --case qwen27b --root /path/to/Qwen --out out_qwen.json all-light
```

`ds-flash-audit` 与 `weight-audit` 等价。

## 5. 方法边界

| 覆盖 | 留意 |
|------|------|
| 同构权重上的尺度 / 位移 / 夹角 / 有效秩等离线量 | 换模型要改键名与分组 |
| DeepSeek：FP4 / Engram 按公开布局 | 与官方 convert 不一致 → 可能偏差 |
| Qwen：三点几何 + 秩抽样 | 不证明续训谱系；大矩阵秩为子采样估计 |
| 便于复跑与改代码适配 | 各案独立报告；本库不含权重 |
