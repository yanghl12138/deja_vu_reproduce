# DejaVu Oracle Contextual Sparsity 实验结果分析

## 执行摘要

本实验验证的问题是：**DejaVu 论文中提出的 contextual sparsity 是否也存在于本地 OPT 小模型系列中**。实验采用 oracle 方式：先用 dense forward 观察真实中间激活，再用这些真实激活选择每层 top-k MLP neurons 和 attention heads，最后 rerun sparse forward 并比较输出质量。

结论很明确：

1. **Oracle 上下文稀疏性存在**：OPT-125M/350M/1.3B/6.7B 都能在 oracle top-k mask 下承受明显稀疏化。
2. **MLP 比 attention 稀疏得多**：MLP 保留 5%-10% neurons 通常已经足够；attention 保留 25% heads 退化明显，保留 50% 才相对稳。
3. **1.3B 和 6.7B 的可稀疏空间最大**：`mlp_keep=0.05, attn_keep=0.50` 时，两个模型的 `ppl_ratio` 都约为 1.04。
4. **OPT-350M 是异常点**：深层 MLP activation 重要性分布更均匀，极端 MLP 稀疏下退化显著。
5. **本实验不证明真实推理加速**：当前实现是 hook + mask 的 oracle 模拟，只验证“存在可选的重要子集”，不包含 predictor 误差，也不包含稀疏 kernel 的 wall-clock speedup。

---

## 0. 前置实验：组件原生稀疏性

在解读 oracle sparse forward 之前，已运行 `experiments/component_sparsity/` 作为“实验 0”。该实验只做 dense forward，测量 MLP neurons 和 attention heads 的 importance 是否天然集中：

- MLP importance：`activation(fc1_output).abs()`。
- Attention importance：`out_proj` 前每个 head output 的 L2 norm。
- 核心指标：`coverage@keep_frac`、`top1_share`、`normalized_entropy`、`effective_fraction`、`gini`；MLP 额外看 `zero_ratio` 和 `near_zero_ratio`。

输出目录：`outputs/component_sparsity/{model}`。完整分析见 `experiments/component_sparsity/report/analysis.md`。

MLP 原生稀疏性结果：

| 模型 | MLP keep=1% coverage | MLP keep=5% coverage | MLP effective_fraction | MLP gini |
|------|----------------------|----------------------|------------------------|----------|
| opt-125m | 51.1% | 92.9% | 4.39% | 0.966 |
| opt-350m | 37.5% | 84.8% | 6.45% | 0.950 |
| opt-1.3b | 68.1% | 97.6% | 2.65% | 0.980 |
| opt-6.7b | 72.9% | 98.9% | 2.15% | 0.983 |

Attention 原生稀疏性结果：

| 模型 | Attn keep=25% coverage | Attn keep=50% coverage | Attn effective_fraction | Attn gini |
|------|------------------------|------------------------|-------------------------|-----------|
| opt-125m | 48.5% | 74.9% | 80.4% | 0.348 |
| opt-350m | 49.3% | 75.1% | 79.8% | 0.355 |
| opt-1.3b | 54.1% | 78.1% | 74.2% | 0.408 |
| opt-6.7b | 54.6% | 77.2% | 73.4% | 0.404 |

该前置实验给出的判断是：MLP neurons 的 importance 高度集中，attention heads 的 importance 也有集中趋势但弱得多。这正好解释了本报告主体中的 oracle sparse forward 现象：MLP keep=5%-10% 通常可行，而 attention keep=25% 退化明显，50% 更现实。OPT-350M 的 MLP concentration 弱，也解释了它在极端 MLP 稀疏下的异常退化。

---

## 1. 实验设置

### 1.1 数据与模型

- 数据集：`wikitext-103-raw-v1`, `validation`
- 模型权重：
  - `~/models/opt-125m`
  - `~/models/opt-350m`
  - `~/models/opt-1.3b`
  - `~/models/opt-6.7b`
- 精度与设备：`float16`, RTX 4090 24GB
- 输出目录：
  - `outputs/contextual_sparsity_125m`
  - `outputs/contextual_sparsity_350m`
  - `outputs/contextual_sparsity_1.3b`
  - `outputs/contextual_sparsity_6.7b`

### 1.2 序列配置

| 模型 | seq_len | num_sequences | token 数量 |
|------|---------|---------------|------------|
| opt-125m | 256 | 64 | 16,320 |
| opt-350m | 256 | 64 | 16,320 |
| opt-1.3b | 256 | 64 | 16,320 |
| opt-6.7b | 128 | 32 | 4,064 |

注意：6.7B 因显存约束使用了更短序列和更少样本，因此和前三个模型的横向比较应视为趋势参考，而不是严格同等预算评估。

### 1.3 Oracle 稀疏方式

每个 batch 执行两次 forward：

1. **Dense pass**：记录每层真实激活并生成 oracle mask。
   - MLP：在 `fc1` 输出后经过 activation，按绝对激活值选择 top-k neurons。
   - Attention：在 `out_proj` 前将输出 reshape 为 per-head，按每个 head 的 output norm 选择 top-k heads。
2. **Sparse pass**：应用 dense pass 记录的同一组 mask。
   - 未选 MLP neurons 置零。
   - 未选 attention heads 对应 chunk 置零。

这对应 DejaVu 中“先证明上下文相关稀疏路径存在”的 oracle 分析，而不是 predictor 推理。

### 1.4 指标定义

- `loss_delta = sparse_loss - dense_loss`：越接近 0 越好。
- `ppl_ratio = sparse_ppl / dense_ppl = exp(loss_delta)`：越接近 1 越好。
- `top1_agreement`：dense/sparse logits 的 top-1 token 一致率。
- `logit_mse`：dense/sparse logits 的均方误差。
- `coverage`：oracle top-k mask 保留的重要性占比。
  - MLP coverage：保留 neurons 的 activation 重要性占总 activation 重要性的比例。
  - Attention coverage：保留 heads 的 output norm 占全部 heads output norm 的比例。
- `keep_frac`：模块级保留预算，不等同于真实 wall-clock 加速比例。

---

## 2. 正确性基线

四个模型在 `mlp_keep_frac=1.0`, `attn_keep_frac=1.0` 时全部通过：

| 模型 | loss_delta | top1_agreement | logit_mse |
|------|------------|----------------|-----------|
| opt-125m | 0.0 | 1.0 | 0.0 |
| opt-350m | 0.0 | 1.0 | 0.0 |
| opt-1.3b | 0.0 | 1.0 | 0.0 |
| opt-6.7b | 0.0 | 1.0 | 0.0 |

这说明 hook 注入机制在无稀疏化时不会改变模型输出，后续差异来自 oracle mask，而不是实验框架误差。

---

## 3. 核心结果：Oracle 上下文稀疏性存在

### 3.1 `loss_delta` 热力图

| mlp_keep | attn_keep | opt-125m | opt-350m | opt-1.3b | opt-6.7b |
|----------|-----------|----------|----------|----------|----------|
| 0.010 | 0.25 | 1.0555 | 1.4882 | 0.8558 | 1.2602 |
| 0.010 | 0.50 | 0.8107 | 1.8247 | 0.5478 | 0.6277 |
| 0.010 | 1.00 | 1.2249 | 2.8943 | 0.6042 | 0.6097 |
| 0.025 | 0.25 | 0.6166 | 0.8622 | 0.5530 | 0.6102 |
| 0.025 | 0.50 | 0.3067 | 0.7744 | 0.1400 | 0.1251 |
| 0.025 | 1.00 | 0.2446 | 0.8839 | 0.1131 | 0.1096 |
| 0.050 | 0.25 | 0.5066 | 0.5739 | 0.4926 | 0.4981 |
| 0.050 | 0.50 | 0.1760 | 0.3184 | **0.0368** | **0.0397** |
| 0.050 | 1.00 | 0.0389 | 0.2014 | **0.0135** | **0.0134** |
| 0.100 | 0.25 | 0.5051 | 0.4737 | 0.4958 | 0.5269 |
| 0.100 | 0.50 | 0.1441 | 0.1445 | **0.0215** | **0.0255** |
| 0.100 | 1.00 | **0.0045** | 0.0223 | 0.0008 | 0.0019 |

从结果看，MLP 单独稀疏到 5%-10% 时损失很小；attention 若压到 25%，所有模型都明显退化。大模型在同时开启 `mlp_keep=0.05, attn_keep=0.50` 时仍保持较低 loss delta。

### 3.2 MLP 与 Attention 分量对比

| 配置 | opt-125m | opt-350m | opt-1.3b | opt-6.7b |
|------|----------|----------|----------|----------|
| attn_only 25% (`mlp=1.0`) | 1.1678 | 0.6185 | 0.8792 | 1.2451 |
| attn_only 50% (`mlp=1.0`) | 0.1956 | 0.1242 | 0.0271 | 0.0258 |
| mlp_only 1% (`attn=1.0`) | 1.2249 | 2.8943 | 0.6042 | 0.6097 |
| mlp_only 5% (`attn=1.0`) | 0.0389 | 0.2014 | 0.0135 | 0.0134 |
| mlp_only 10% (`attn=1.0`) | 0.0045 | 0.0223 | 0.0008 | 0.0019 |

**结论：MLP 稀疏性强于 attention 稀疏性。** MLP 的重要性高度集中，top 5%-10% neurons 可以覆盖大部分有效激活；attention heads 的重要性分布更平，25% heads 通常不够。

---

## 4. 规模效应

在 `mlp_keep=0.05, attn_keep=0.50` 下：

| 模型 | 参数量 | 层数 | loss_delta | top1_agree | ppl_ratio |
|------|--------|------|------------|------------|-----------|
| opt-125m | 125M | 12 | 0.1760 | 75.5% | 1.19 |
| opt-350m | 350M | 24 | 0.3184 | 63.5% | 1.37 |
| opt-1.3b | 1.3B | 24 | **0.0368** | 85.7% | 1.04 |
| opt-6.7b | 6.7B | 32 | **0.0397** | 88.1% | 1.04 |

1.3B 和 6.7B 明显更耐受同时 MLP+attention 稀疏。350M 没有呈现单调规模收益，主要受深层 MLP coverage 异常影响。

更准确地说，本实验支持以下判断：

- **从 125M 到 1.3B/6.7B，oracle 稀疏空间增大。**
- **350M 是结构/激活分布异常点，不能简单纳入“越大越稀疏”的单调趋势。**
- **6.7B 的结论较强，但样本数较少，需要后续用更大评估集复核。**

---

## 5. 可接受稀疏预算

### 5.1 严格阈值：`loss_delta < 0.05`

| 模型 | mlp_keep | attn_keep | loss_delta | top1_agree | ppl_ratio | 模块保留预算 |
|------|----------|-----------|------------|------------|-----------|--------------|
| opt-125m | 5% | 100% | 0.0389 | 86.1% | 1.040 | 仅 MLP 稀疏 |
| opt-350m | 10% | 100% | 0.0223 | 89.3% | 1.023 | 仅 MLP 稀疏 |
| opt-1.3b | 5% | 50% | 0.0368 | 85.7% | 1.037 | MLP+Attn 稀疏 |
| opt-6.7b | 5% | 50% | 0.0397 | 88.1% | 1.041 | MLP+Attn 稀疏 |

严格阈值下，小模型更适合先只做 MLP 稀疏；1.3B 和 6.7B 可以同时压缩 MLP 与 attention。

这里的“保留预算”不是实际 FLOPs 或延迟收益。真实加速还取决于 predictor 成本、kernel 实现、batch size、序列长度和硬件调度。

### 5.2 放宽阈值：`loss_delta < 0.15`

| 模型 | mlp_keep | attn_keep | loss_delta | top1_agree | ppl_ratio |
|------|----------|-----------|------------|------------|-----------|
| opt-125m | 10% | 50% | 0.1441 | 79.4% | 1.155 |
| opt-350m | 10% | 50% | 0.1445 | 77.3% | 1.156 |
| opt-1.3b | 2.5% | 50% | 0.1400 | 74.8% | 1.150 |
| opt-6.7b | 2.5% | 50% | 0.1251 | 78.2% | 1.133 |

若允许约 15% perplexity ratio 级别的退化，则四个模型都可以纳入 attention 50% 稀疏；但 top-1 agreement 已明显下降，是否可接受取决于后续任务目标。

---

## 6. OPT-350M 异常分析

OPT-350M 在极端 MLP 稀疏下退化显著：

- `mlp=0.01, attn=1.0` 时 `loss_delta=2.8943`
- `mlp=0.025, attn=1.0` 时 `loss_delta=0.8839`
- `mlp=0.05, attn=1.0` 时仍有 `loss_delta=0.2014`

最直接的解释来自 layer coverage：350M 深层 MLP 的 activation 重要性更均匀，少量 top neurons 无法覆盖足够多的 activation mass。

| 层段 | `mlp_keep=0.01` coverage |
|------|--------------------------|
| L0-L7 | 0.37-0.65 |
| L8-L21 | 0.26-0.31 |
| L22 | 0.22 |
| L23 | 0.18 |

对比整体均值：

| 模型 | MLP keep=1% mean coverage | MLP keep=5% mean coverage |
|------|----------------------------|----------------------------|
| opt-125m | 48.6% | 90.9% |
| opt-350m | **34.2%** | **82.7%** |
| opt-1.3b | 65.8% | 96.8% |
| opt-6.7b | 70.9% | 98.5% |

350M 的 top-k oracle 信号弱，说明它不适合极端 MLP sparsity。后续如果训练 predictor，应避免用 350M 的 `mlp_keep=0.01/0.025` 作为主目标。

---

## 7. 层级 Coverage 规律

### 7.1 MLP coverage

`mlp_keep=0.01` 时观察到跨模型规律：

- **浅层 coverage 高，深层 coverage 低**：浅层少数 neurons 往往支配 activation。
- **深层更均匀**：125M L10-L11、350M L22-L23、6.7B L28-L30 的 coverage 明显降低。
- **模型越大，平均 coverage 越高**：1.3B/6.7B 在 1% 和 5% MLP keep 下都比 125M/350M 更集中。

这意味着 predictor 训练不应只看全局平均 recall。深层需要单独评估，必要时按层提高 keep_frac。

### 7.2 Attention coverage

`attn_keep=0.25` 时：

- coverage 多集中在 0.40-0.55；
- 层间差异比 MLP 小；
- 中间层略高，但没有 MLP 那种极强的少数元素支配现象。

这解释了为什么 attention 更难压缩：head 重要性不像 MLP activation 那样高度集中。

### 7.3 Coverage 与 keep_frac

| keep_frac | 125m MLP | 350m MLP | 1.3b MLP | 6.7b MLP | 125m Attn | 350m Attn | 1.3b Attn | 6.7b Attn |
|-----------|----------|----------|----------|----------|-----------|-----------|-----------|-----------|
| 0.01 / 0.25 | 48.6% | 34.2% | 65.8% | 70.9% | 47.5% | 48.6% | 53.8% | 55.0% |
| 0.025 | 73.6% | 60.0% | 85.1% | 89.6% | - | - | - | - |
| 0.05 / 0.50 | 90.9% | 82.7% | 96.8% | 98.5% | 74.3% | 74.8% | 78.3% | 78.0% |
| 0.10 | 98.8% | 97.6% | 99.8% | 100.0% | - | - | - | - |

MLP coverage 随 keep_frac 增长很快；attention coverage 增长较慢。这是后续系统设计中最重要的差异。

---

## 8. 异常现象：极端 MLP 稀疏下 attention mask 有时改善 loss

当 `mlp_keep=0.01` 时，125M 和 350M 上 `attn_keep=0.25` 反而比 `attn_keep=1.0` loss 更低：

| 模型 | `attn=1.0` loss_delta | `attn=0.25` loss_delta | 差异 |
|------|------------------------|------------------------|------|
| opt-125m | 1.2249 | 1.0555 | -0.1694 |
| opt-350m | 2.8943 | 1.4882 | -1.4061 |
| opt-1.3b | 0.6042 | 0.8558 | +0.2516 |
| opt-6.7b | 0.6097 | 1.2602 | +0.6504 |

这个现象可以解释为：极端 MLP 稀疏已经严重破坏表示，小模型中部分弱 attention heads 可能继续传播被破坏后的噪声；mask 掉一部分 heads 后反而降低了噪声传播。但这只是 oracle 观察，不应被解读为“attention sparsity 会稳定提升性能”。该效应在 `mlp_keep=0.025` 后明显减弱。

---

## 9. 局限与风险

1. **Oracle 结果是上界**：真实 DejaVu predictor 只能近似预测 oracle mask，实际 loss_delta 会更差。
2. **当前没有真实加速**：hook mask 仍执行 dense matmul，只验证稀疏路径存在。
3. **样本规模较小**：前三个模型 16k tokens，6.7B 约 4k tokens，需要在 C4 和更多 tokens 上复核。
4. **只评估 language modeling loss**：尚未覆盖 downstream few-shot 任务。
5. **attention mask 是按 head 输出 norm 的 oracle**：这和真实可提前预测的 head 重要性之间仍有差距。
6. **未按层调 keep_frac**：当前 sweep 使用全层统一 keep_frac，可能低估了按层自适应策略的效果。

---

## 10. 下一步建议

### 10.1 Predictor 训练优先级

建议先做 MLP predictor，再做 attention predictor：

1. **MLP predictor 优先**：oracle 信号强，稀疏空间大，5%-10% keep 已经有稳定收益空间。
2. **目标模型优先选 1.3B**：比 6.7B 更易迭代，稀疏性明显强于 125M/350M。
3. **6.7B 作为验证目标**：oracle 结果最好，但训练和评估成本高。
4. **350M 不适合作为极端 MLP 稀疏主目标**：如果使用，建议 `mlp_keep>=0.10`。

### 10.2 推荐初始配置

| 模型 | MLP keep | Attention keep | 用途 |
|------|----------|----------------|------|
| opt-125m | 0.10 | 1.00 或 0.50 | 快速 debug predictor pipeline |
| opt-350m | 0.10 | 1.00 或 0.50 | 异常模型对照 |
| opt-1.3b | 0.05 | 0.50 | 主实验目标 |
| opt-6.7b | 0.05 | 0.50 | 放大验证 |

### 10.3 后续实验路线

1. 扩大 oracle 验证：在 C4 上复跑 125M/1.3B，确认 wikitext 结论是否稳定。
2. 保存训练数据：收集每层 hidden state、MLP oracle mask、attention oracle mask。
3. 训练 per-layer low-rank predictor：先复现 DejaVu 的两层线性 predictor。
4. 比较 oracle vs predictor：用相同 keep_frac 比较 recall、coverage、loss_delta。
5. 再考虑真实稀疏 kernel：在 predictor 有效后才评估 wall-clock latency。

---

## 11. 总结

这组实验完成了第一阶段目标：**本地 OPT 系列中确实存在 oracle contextual sparsity**。最重要的工程判断是：

- MLP 是优先突破点；
- attention 不宜压到 25%，50% 是更现实的初始预算；
- 1.3B 是最合适的 predictor 主实验模型；
- 6.7B 用于验证大模型趋势；
- 350M 是有价值的反例，提醒我们不要假设所有规模都单调受益。

下一阶段应从 oracle 验证转向 predictor 数据收集与训练，并始终把 predictor 结果与本报告中的 oracle 上界进行对照。

---

## 12. LLaMA2-7B 扩展实验

本节验证 `Llama-2-7b-chat-hf` 的 oracle contextual sparsity。该实验保留原有 OPT 实验口径不变；LLaMA2 使用单独的 SwiGLU/o_proj hook 路径。

权重路径：

```text
/home/yang/models/Llama-2-7b-chat-hf
```

输出目录：

```text
outputs/contextual_sparsity_llama2
```

实验设置：

| 模型 | 数据集 | seq_len | num_sequences | 统计 token 数 |
|------|--------|---------|---------------|---------------|
| Llama-2-7b-chat-hf | wikitext validation | 256 | 64 | 16,320 |

LLaMA2 的 MLP 是 SwiGLU，因此 MLP oracle 不使用 OPT 的 `fc1` 口径，而是记录和 mask `down_proj` 输入：

```text
silu(gate_proj(x)) * up_proj(x)
```

Attention oracle 记录和 mask `self_attn.o_proj` 输入的 per-head output。

### 12.1 正确性基线

`mlp_keep=1.0, attn_keep=1.0` 时：

| loss_delta | ppl_ratio | top1_agreement | logit_mse |
|------------|-----------|----------------|-----------|
| 0.0 | 1.0 | 1.0 | 0.0 |

这说明 LLaMA2 hook 在不稀疏时不会改变模型输出。

### 12.2 Oracle sparse forward 结果

| mlp_keep | attn_keep | loss_delta | ppl_ratio | top1_agreement |
|----------|-----------|------------|-----------|----------------|
| 0.20 | 0.50 | 0.1510 | 1.1630 | 76.2% |
| 0.20 | 0.75 | 0.0944 | 1.0990 | 80.0% |
| 0.20 | 1.00 | 0.1290 | 1.1377 | 79.9% |
| 0.30 | 0.50 | 0.0920 | 1.0964 | 78.8% |
| 0.30 | 0.75 | 0.0296 | 1.0300 | 85.7% |
| 0.30 | 1.00 | 0.0580 | 1.0598 | 86.8% |
| 0.50 | 0.50 | 0.0599 | 1.0617 | 79.5% |
| 0.50 | 0.75 | -0.0122 | 0.9879 | 89.8% |
| 0.50 | 1.00 | 0.0153 | 1.0154 | 94.2% |
| 1.00 | 0.50 | 0.0536 | 1.0551 | 79.3% |
| 1.00 | 0.75 | -0.0332 | 0.9673 | 90.9% |
| 1.00 | 1.00 | 0.0000 | 1.0000 | 100.0% |

负的 `loss_delta` 表示该有限样本上 sparse logits 对真实 next token 的 CE 略低，不应解读为稀疏模型普遍更强；更稳妥的解释是该配置基本无损。

### 12.3 Coverage 与敏感层

| 配置 | MLP coverage | Attention coverage | 最弱层 |
|------|--------------|--------------------|--------|
| mlp=0.20, attn=1.00 | 59.6% | 100.0% | MLP layer 11: 57.1% |
| mlp=0.30, attn=1.00 | 72.5% | 100.0% | MLP layer 11: 70.6% |
| mlp=0.50, attn=1.00 | 88.6% | 100.0% | MLP layer 17: 87.7% |
| mlp=1.00, attn=0.50 | 100.0% | 78.8% | Attn layer 12: 73.7% |
| mlp=1.00, attn=0.75 | 100.0% | 92.3% | Attn layer 1: 89.4% |

### 12.4 结论

LLaMA2-7B 存在 oracle contextual sparsity，但形态不同于 OPT：

1. **Attention 稀疏性可用**：`attn_keep=0.50` 单独使用时 `ppl_ratio=1.055`；`attn_keep=0.75` 基本无损。
2. **SwiGLU MLP 需要更高 keep_frac**：`mlp_keep=0.20` 仍有 `ppl_ratio=1.138`；`mlp_keep=0.30` 降到 `1.060`；`mlp_keep=0.50` 才接近无损。
3. **组合稀疏的合理起点是 `mlp_keep=0.30, attn_keep=0.75`**：该配置 `loss_delta=0.0296`, `ppl_ratio=1.030`。
4. **更保守且近似无损的组合是 `mlp_keep=0.50, attn_keep=0.75`**：该配置在当前样本上 `ppl_ratio=0.988`，top1 agreement 为 89.8%。

因此，LLaMA2 不能直接沿用 OPT 的 `mlp_keep=0.05/0.10` 配置。后续若训练 LLaMA2 predictor，建议先从 `mlp_keep=0.30/0.50` 和 `attn_keep=0.75` 开始。
