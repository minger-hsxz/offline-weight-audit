# 案例：Qwen3.5 / 3.6 / 3.8 dense 27B

第二案。对照社区传言「**3.8 是在 3.5 上续训，而不是从 3.6 接着来**」。

官方公开口径只明确 **架构底座是 Qwen3.5**（`Built on the architectural foundation of Qwen3.5`，config 仍为 `qwen3_5`），**没有**官方声明权重谱系是 3.5→3.8 还是 3.5→3.6→3.8。

本案只做离线 checkpoint 几何（同构、相对步长、差分夹角、有效秩抽样），**不部署、不跑生成**，也不把 L2 近远当成谱系铁证。

通用指标见 [`METHOD.md`](METHOD.md)。CLI：`--case qwen27b`。

---

## 输入布局

```text
<root>/
  Qwen3.5-27B/
  Qwen3.6-27B/
  Qwen3.8-27B/
```

三版 `weight_map` 键名一致（各 1199 张量），BF16 标称合计约 3×52GB。Hugging Face 或 ModelScope 均可；复现用魔搭：

```bash
modelscope download --model Qwen/Qwen3.5-27B --local_dir /data/models/Qwen/Qwen3.5-27B
modelscope download --model Qwen/Qwen3.6-27B --local_dir /data/models/Qwen/Qwen3.6-27B
modelscope download --model Qwen/Qwen3.8-27B --local_dir /data/models/Qwen/Qwen3.8-27B
```

---

## 跑什么

```bash
pip install -e .
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
weight-audit --case qwen27b --root /data/models/Qwen --out out_qwen.json all-light
# bash scripts/run_qwen27b_light.sh /data/models/Qwen out_qwen.json
```

子命令：`structure` · `geometry` · `update-rank` · `all-light`。  
DeepSeek 专用的 `gate-bias` / `fp4-experts` / `engram` 对本案无效。

---

## 几何读数

`geometry.rumor_readout` 汇总：

| 量 | 偏「从 3.6 串行续到 3.8」 | 偏「更贴近 3.5 / 分支」 |
|----|--------------------------|------------------------|
| `pooled_rel_35_38` vs `pooled_rel_36_38` | 通常 35↔38 更远 | 35↔38 ≲ 36↔38 |
| `successive_delta_cosine` = cos(Δ35→36, Δ36→38) | 多为正 | 明显为负（后一步部分撤掉前一步） |

公开权重是各代最终后训练产物，不是训练中间快照；全身高秩大位移时，近远不能单独证明「就是从某版接着训」。

---

## 实测摘要（魔搭，2026-12-18）

- 摘要：[`examples/qwen27b_summary.json`](../examples/qwen27b_summary.json)  
- 全量 JSON：[`examples/qwen27b_results.json`](../examples/qwen27b_results.json)

| 量 | 数值 |
|----|------|
| 张量同构 | 是（1199）；3.5 有 96 个小张量为 F32，后两版为 BF16 |
| 相对位移 $\|\Delta\|_2/\|W\|_2$ | 3.5→3.6：**0.265**；3.6→3.8：**0.465**；3.5→3.8：**0.451** |
| `closer_to_35_than_36` | **true**（3.8 相对更近 3.5） |
| $\cos(\Delta_{3.5\to3.6},\,\Delta_{3.6\to3.8})$ | **-0.317** |
| 层间该夹角 | 64 层均值 **-0.314**，全部为负 |
| 逐步长比 (3.6→3.8)/(3.5→3.6) | 约 **1.73** |
| 比特级全同张量 | 3.5↔3.6：4；与 3.8：0 |

**有效秩抽样：** `lang_mlp` / `lang_linear_attn` / `lang_full_attn` / `vision` / `mtp` 均可采样；大矩阵边长 ≤2048 子采样后 SVD。抽样 `rank_fraction` 多在 **0.75～0.90**（部分小投影更高），两段更新剖面接近，**不像窄 LoRA 式低秩补丁**。

**读数：** 不像干净的 3.5→3.6→3.8 串行续训；更接近「3.6 与 3.8 从共同祖先分叉，或 3.8 大幅改写并部分抵消 3.5→3.6 位移」。与第三方权重普查（约 cos≈−0.317）同向。仍是几何旁证。
