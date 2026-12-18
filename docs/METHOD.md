# 权重分析方法说明

本文说明本仓库如何在**不部署、不跑生成**的前提下对比公开 checkpoint。  
**指标定义是通用的**（收缩、步长比、有效秩、量化能量、大表码字变更）；下文的目录名与 FP4/Engram 细节以第一案 **DeepSeek-V4.1-Flash** 为例。换模型时保留指标口径，替换路径、键名与反量化布局即可。

第一案复用社区帖里可操作的技术思路（原帖情绪另论），并做了扩展测量；有效性随原帖口径，我们不另做完备性担保。不一致时，可能是原意未被完全对齐。

## 1. 输入是什么

DeepSeek 案默认本地已有三个同构目录（可用 Hugging Face 或 ModelScope / 魔搭下载；该案复现用的是魔搭）：

```text
<root>/
  DeepSeek-V4.1-Flash/           # 社区常称 0910
  DeepSeek-V4.1-Flash-1017/
  DeepSeek-V4.1-Flash-1214/
```

每个目录含 `model.safetensors.index.json` 与分片 `model-*-of-00048.safetensors`。分析只读权重与配置，不启动推理服务。

## 2. 总体流程

```text
下载三版权重
    │
    ├─ index / config 对照（张量名、结构）
    ├─ 小张量精确比较（如 gate bias）
    ├─ 浮点张量 L2 / 差分步长 / 有效秩抽样
    ├─ FP4 专家按块反量化后的范数与收缩
    └─ Engram 等大表用 memmap 做字节级变更统计
```

原则：

- **能 header 解决的不 load 整表**（dtype、shape、字节偏移）。
- **能量化还原再比范数**（专家 FP4），避免把 I8 码字直接当浮点。
- **大表优先 memmap + 分块**，避免一次性装入约 98GB 的 Engram。
- **所有「更新步长」默认是 Frobenius 意义下的 \(\|W_t-W_{t-1}\|_2\)**，不是训练步数或 GPU 小时。

## 3. 指标定义

### 3.1 收缩（contraction）

对同一张量或同一组张量：

\[
\mathrm{contraction}=1-\frac{\|W_{1214}\|_2}{\|W_{1017}\|_2}
\]

报告时常写成百分比。组级范数先对各张量累加平方和再开方，避免「先平均再范数」的口径漂移。

### 3.2 步长比（step ratio）

\[
\mathrm{step\_ratio}=\frac{\|W_{1214}-W_{1017}\|_2}{\|W_{1017}-W_{0910}\|_2}
\]

若社区帖声称「后一轮更新是前一轮的 1.5～2.5 倍」，本仓库用该比值在**主干浮点层**上核对。它只说明参数位移大小，**不能**单独推出算力或数据量。

### 3.3 有效秩（抽样）

对 \(\Delta W=W_b-W_a\) 做奇异值分解，用归一化奇异值的熵取指数得到有效秩，再除以 \(\min(m,n)\)。用于粗看更新是否「挤在少数方向」（低秩）还是铺得很开。默认只在形状受限的二维浮点矩阵上抽样，避免全模型 SVD。

### 3.4 FP4 专家反量化

公开权重里专家主体多为 `I8` 打包 + `F8_E8M0` 块缩放。本仓库按常见 E2M1 布局：每字节两个 4bit 值，每 32 个值对应一个 E8M0 scale。范数在**块能量**上用

\[
\sum \mathrm{ldexp}(\mathrm{energy},\, 2(\mathrm{scale}-127))
\]

累加，避免构造完整浮点矩阵。若官方 convert 脚本与此布局不一致，数字会整体偏移——这是方法风险，不是「模型对错」。

### 3.5 Engram 变更率

对 `engram.embed.weight`（FP8）做逐元素 `!=` 统计：

- `changed_entry_fraction`：变了的存储格占比  
- `changed_row_fraction`：至少变一个元素的行占比  

这是**存储码字**变更，不是语义「忘没忘知识」的直接测量。

## 4. 推荐复跑命令

```bash
pip install -e .
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2

# 轻量：结构 / bias / 浮点范数 / 有效秩抽样
ds-flash-audit all-light --root /path/to/deepseek-ai --out out_light.json

# 重活（数小时～更久，视磁盘而定）
ds-flash-audit fp4-experts --root /path/to/deepseek-ai --stride 1 --out out_fp4.json
ds-flash-audit engram --root /path/to/deepseek-ai --out out_engram.json
```

## 5. 方法边界

| 本实现覆盖 | 需要留意 |
|------------|----------|
| 通用：同构权重上的尺度 / 位移 / 有效秩等离线量 | 换模型要改键名与分组 |
| 第一案：复用社区帖技术逻辑并扩展；公开 FP4 / FP8 统计 | 有效性随原帖；与官方 convert 不一致 → 可能偏差 |
| 便于复跑，并改代码适配其他模型 | 张量命名、量化布局通常要改；各案独立报告 |

不同范数、反量化细节与抽样会改变百分比。报告里与帖子不一致的条目，可能是原意未被完全对齐，而不只是原帖错误。
