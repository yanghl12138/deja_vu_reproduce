# MLP 与 Attention Head 原生稀疏性实验分析

## 执行摘要

本实验是 DejaVu 复现链路中的**实验 0**。它只运行 dense forward，不做 sparse rerun，也不训练 predictor，目的是验证 OPT 模型内部 MLP neurons 和 attention heads 的 importance 是否天然集中。

结论：

1. **MLP neurons 存在强原生稀疏性**：在 1.3B/6.7B 上，保留 5% MLP neurons 已覆盖约 97.6%/98.9% importance。
2. **Attention heads 也有集中趋势，但明显弱于 MLP**：保留 50% heads 覆盖约 74.9%-78.1% importance。
3. **OPT-350M 是 MLP 稀疏性弱点**：MLP keep=1% 只覆盖 37.5%，明显低于 125M/1.3B/6.7B。
4. **规模增大总体增强 MLP 集中度**：1.3B 和 6.7B 的 MLP effective_fraction 更低，gini 更高。
5. **该实验只说明 importance 集中，不说明端到端 loss 保持**：端到端影响需要结合 `experiments/contextual_sparsity/` 的 oracle sparse forward。

---

## 1. 实验设置

- 数据集：`wikitext-103-raw-v1`, `validation`
- 模型：
  - `opt-125m`
  - `opt-350m`
  - `opt-1.3b`
  - `opt-6.7b`
- 输出目录：`outputs/component_sparsity/{model}`

| 模型 | seq_len | num_sequences | tokens/layer |
|------|---------|---------------|--------------|
| opt-125m | 256 | 64 | 16,384 |
| opt-350m | 256 | 64 | 16,384 |
| opt-1.3b | 256 | 64 | 16,384 |
| opt-6.7b | 128 | 32 | 4,096 |

6.7B 因显存约束使用更短序列和更少样本，横向比较时应视为趋势参考。

---

## 2. 指标口径

MLP importance：

```text
activation(fc1_output).abs()
```

Attention importance：

```text
norm(head_output), head_output 位于 out_proj 前
```

核心指标：

- `coverage`：top-k importance 占总 importance 的比例。
- `top1_share`：最大单元占总 importance 的比例。
- `normalized_entropy`：越低表示分布越集中。
- `effective_fraction`：等效活跃单元比例，越低表示稀疏性越强。
- `gini`：越高表示分布越集中。
- `zero_ratio` / `near_zero_ratio`：仅 MLP 统计。

---

## 3. MLP 原生稀疏性

| 模型 | keep=1% coverage | keep=2.5% coverage | keep=5% coverage | keep=10% coverage | effective_fraction | gini | zero_ratio |
|------|------------------|--------------------|------------------|-------------------|--------------------|------|------------|
| opt-125m | 51.1% | 76.3% | 92.9% | 99.4% | 4.39% | 0.966 | 93.8% |
| opt-350m | 37.5% | 63.2% | 84.8% | 98.1% | 6.45% | 0.950 | 90.8% |
| opt-1.3b | 68.1% | 86.9% | 97.6% | 99.9% | 2.65% | 0.980 | 96.0% |
| opt-6.7b | 72.9% | 90.9% | 98.9% | 100.0% | 2.15% | 0.983 | 96.8% |

MLP 的 importance 分布非常集中。尤其在 1.3B 和 6.7B 中，5% neurons 已覆盖几乎全部 activation mass。这为后续 MLP oracle sparse forward 和 MLP predictor 训练提供了直接依据。

OPT-350M 是明显异常点。它的 MLP keep=1% coverage 只有 37.5%，effective_fraction 也最高，说明 MLP activation 分布比其他模型更均匀。这与 oracle sparse forward 中 350M 在极端 MLP 稀疏下退化更大的现象一致。

---

## 4. Attention Head 原生稀疏性

| 模型 | keep=25% coverage | keep=50% coverage | effective_fraction | gini |
|------|-------------------|-------------------|--------------------|------|
| opt-125m | 48.5% | 74.9% | 80.4% | 0.348 |
| opt-350m | 49.3% | 75.1% | 79.8% | 0.355 |
| opt-1.3b | 54.1% | 78.1% | 74.2% | 0.408 |
| opt-6.7b | 54.6% | 77.2% | 73.4% | 0.404 |

Attention heads 的 importance 也不是完全均匀，但集中度远弱于 MLP。保留 25% heads 只能覆盖约 48.5%-54.6% importance，保留 50% heads 才到约 75%-78%。

这解释了 oracle sparse forward 中的结果：attention 压到 25% 通常损失明显，而 50% 是更现实的初始预算。

---

## 5. 与 Oracle Contextual Sparsity 的关系

实验 0 只证明“重要性是否集中”，不直接证明“稀疏后模型输出是否保持”。两组实验应这样衔接：

1. `component_sparsity`：dense forward 里 top-k 是否覆盖足够 importance。
2. `contextual_sparsity`：使用 oracle top-k mask 后，LM loss 是否保持。
3. `predictor`：低秩 predictor 是否能预测接近 oracle 的 mask。

当前结果与 oracle 报告高度一致：

- MLP concentration 强，因此 MLP keep=5%-10% 的 oracle sparse loss 通常较低。
- Attention concentration 弱，因此 attn keep=25% 的 oracle sparse loss 退化明显。
- 350M MLP concentration 弱，因此 350M 在极端 MLP 稀疏下是异常点。
- 1.3B/6.7B MLP concentration 最强，因此后续 predictor 主实验更应优先选择 1.3B。

---

## 6. 后续建议

1. Predictor 先做 MLP-only，再做 Attention-only。
2. 125M 用于 debug pipeline，1.3B 作为主实验模型。
3. 350M 保留为反例，不建议用极端 MLP keep=1%/2.5% 做主目标。
4. Attention predictor 先用 `attn_keep=0.50`，不要直接压到 0.25。
5. 后续 C4 复核应同时跑 component sparsity 和 oracle sparsity，确认 wikitext 结论是否稳定。
