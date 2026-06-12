# DejaVu Predictor 复现实验结果

## 实验目的

本实验验证 DejaVu 风格 predictor 是否能从当前层 hidden state 预测稀疏 mask，并在端到端 sparse forward 中接近 oracle mask 的效果。

这里不是再次证明 oracle 上下文稀疏性，而是验证 predictor 本身是否有效：

1. MLP predictor 是否能预测 top-k MLP neurons。
2. Attention predictor 是否能预测 top-k attention heads。
3. 用 predictor mask 做 sparse forward 后，LM loss 是否接近 dense/oracle sparse forward。

## 实验设置

- 数据集：`wikitext` validation。
- 模型：`opt-125m`, `opt-350m`, `opt-1.3b`, `opt-6.7b`。
- Predictor：两层低秩线性结构 `Linear(hidden, rank, bias=False) -> Linear(rank, target, bias=False)`，`rank=1000`。
- MLP keep fraction：`0.10`。
- Attention keep fraction：`0.50`。
- 125M/350M/1.3B：`seq_len=256`, `num_sequences=64`。
- 6.7B：`seq_len=128`, `num_sequences=32`，用于控制显存和运行成本。

训练数据和评估输出：

- `outputs/predictor_data/{model}/wikitext/`
- `outputs/predictors/{model}/`
- `outputs/predictor_eval/{model}_mlp/`
- `outputs/predictor_eval/{model}_attn/`
- `outputs/predictor_eval/{model}/`

## 闭环完成情况

四个模型均已完成数据收集、MLP predictor 训练、Attention predictor 训练、MLP-only 评估、Attention-only 评估、Combined 评估。

| 模型 | MLP checkpoints | Attention checkpoints | 评估配置 |
| --- | ---: | ---: | --- |
| opt-125m | 12 | 12 | 64 x 256 |
| opt-350m | 24 | 24 | 64 x 256 |
| opt-1.3b | 24 | 24 | 64 x 256 |
| opt-6.7b | 32 | 32 | 32 x 128 |

## 端到端结果

`oracle_delta` 表示 oracle sparse loss - dense loss。`predictor_delta` 表示 predictor sparse loss - dense loss。数值越小越好。

| 模型 | 模式 | dense loss | oracle_delta | oracle PPL ratio | oracle top1 | predictor_delta | predictor PPL ratio | predictor top1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| opt-125m | MLP-only | 3.9415 | 0.0044 | 1.004 | 0.958 | 2.7640 | 15.863 | 0.151 |
| opt-125m | Attn-only | 3.9415 | 0.1956 | 1.216 | 0.769 | 0.3603 | 1.434 | 0.700 |
| opt-125m | Both | 3.9415 | 0.1443 | 1.155 | 0.793 | 3.1454 | 23.229 | 0.123 |
| opt-350m | MLP-only | 3.7232 | 0.0222 | 1.022 | 0.893 | 1.8001 | 6.051 | 0.347 |
| opt-350m | Attn-only | 3.7232 | 0.1242 | 1.132 | 0.802 | 0.1935 | 1.213 | 0.754 |
| opt-350m | Both | 3.7232 | 0.1440 | 1.155 | 0.772 | 1.7017 | 5.483 | 0.348 |
| opt-1.3b | MLP-only | 3.2860 | 0.0008 | 1.001 | 0.991 | 4.3617 | 78.391 | 0.213 |
| opt-1.3b | Attn-only | 3.2860 | 0.0271 | 1.027 | 0.875 | 0.0496 | 1.051 | 0.839 |
| opt-1.3b | Both | 3.2860 | 0.0234 | 1.024 | 0.877 | 4.1821 | 65.501 | 0.214 |
| opt-6.7b | MLP-only | 3.3420 | 0.0019 | 1.002 | 0.996 | 4.0718 | 58.660 | 0.155 |
| opt-6.7b | Attn-only | 3.3420 | 0.0258 | 1.026 | 0.897 | 0.3912 | 1.479 | 0.765 |
| opt-6.7b | Both | 3.3420 | 0.0250 | 1.025 | 0.898 | 4.2378 | 69.258 | 0.123 |

## 分类指标

下表是 per-layer 指标均值。MLP 随机 top-k baseline 约为 `mlp_keep_frac=0.10`，Attention 随机 top-k baseline 约为 `attn_keep_frac=0.50`。

| 模型 | 组件 | layers | recall@k | oracle coverage | predictor coverage | coverage recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| opt-125m | MLP | 12 | 0.383 | 0.988 | 0.674 | 0.677 |
| opt-125m | Attention | 12 | 0.800 | 0.743 | 0.685 | 0.827 |
| opt-350m | MLP | 24 | 0.463 | 0.976 | 0.648 | 0.657 |
| opt-350m | Attention | 24 | 0.848 | 0.748 | 0.716 | 0.886 |
| opt-1.3b | MLP | 24 | 0.321 | 0.998 | 0.770 | 0.771 |
| opt-1.3b | Attention | 24 | 0.860 | 0.783 | 0.753 | 0.906 |
| opt-6.7b | MLP | 32 | 0.240 | 0.999 | 0.660 | 0.660 |
| opt-6.7b | Attention | 32 | 0.851 | 0.780 | 0.747 | 0.899 |

## 主要结论

1. Oracle MLP 稀疏路径非常强，但当前 MLP predictor 无法端到端复现 oracle 效果。

MLP-only 下，四个模型的 oracle loss delta 都很小，尤其 1.3B 和 6.7B 分别只有 `0.0008` 和 `0.0019`。这说明从真实 MLP activation 构造 top-k mask 时，保留 10% neurons 基本可以维持 dense 输出。

但 predictor mask 的 loss delta 很大：125M 为 `2.7640`，350M 为 `1.8001`，1.3B 为 `4.3617`，6.7B 为 `4.0718`。因此当前复现中的 MLP predictor 不能直接用于端到端稀疏推理。

2. Attention predictor 明显更有效。

Attention-only 下，predictor loss delta 分别为：

- 125M：`0.3603`
- 350M：`0.1935`
- 1.3B：`0.0496`
- 6.7B：`0.3912`

Attention predictor 的 `recall@k` 稳定在 `0.80` 到 `0.86`，明显高于随机 baseline `0.50`。端到端上，1.3B 最接近 oracle，6.7B 在当前较小样本设置下退化更明显，但仍远好于 MLP predictor。

3. Combined 结果主要被 MLP predictor 拖垮。

Combined 模式中，oracle loss delta 仍然很小或可接受，但 predictor loss delta 和 MLP-only 基本同量级。说明 attention predictor 的收益被 MLP predictor 的错误 mask 覆盖，当前不应把 combined predictor 作为有效稀疏推理方案。

4. 模型变大没有自动修复 MLP predictor 问题。

MLP predictor 的分类 `recall@k` 在 350M 达到 `0.463`，但 1.3B 和 6.7B 分别降到 `0.321` 和 `0.240`。这说明问题不是单纯模型规模不足，更可能来自训练目标和推理目标不一致。

## 对 MLP predictor 失败的判断

当前 MLP 训练标签是 DejaVu 风格的 `importance > 0`，而推理时使用 predictor logits 的 top-k neurons。这个设置存在明显错配：

- 对 GELU/ReLU 后非零 activation 来说，positive label 可能非常密集。
- BCE 训练目标鼓励区分正负，但推理真正需要的是 top-k 排序质量。
- `importance > 0` 没有直接表达“大 activation 比小 activation 更重要”。
- sparse forward 中 predictor 使用的是被前面 sparse mask 改变后的 hidden state，存在分布漂移和错误累积。

因此，MLP oracle 很好但 MLP predictor 端到端很差是合理结果，不应解读为 MLP 本身没有可利用稀疏性。

## MLP 训练轮数消融

为验证“MLP predictor 失败是否只是 epoch 不够”，补充了 `opt-125m` 的 MLP-only 20 epoch 训练。新 checkpoint 和日志保存在：

- `outputs/predictors_epoch20/opt-125m/`
- `outputs/predictors_epoch20/opt-125m/mlp/logs/`
- `outputs/predictor_eval_epoch20/opt-125m_mlp/`

训练日志新增每 epoch 的 `train_loss`, `val_loss`, `train_weighted_loss`, `val_weighted_loss`, `recall_at_k`, `coverage_recall`，可直接比较 train/val 曲线。

| 设置 | mean best recall@k | mean val loss | mean val weighted loss | predictor loss delta | predictor PPL ratio | predictor top1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 epochs | 0.384 | - | - | 2.764 | 15.863 | 0.151 |
| 20 epochs | 0.457 | 0.271 | 0.488 | 3.453 | 31.599 | 0.167 |

20 epoch 下，训练和验证 loss 基本同步下降，最后一轮均值为：

- `train_loss=0.273`, `val_loss=0.271`
- `train_weighted_loss=0.489`, `val_weighted_loss=0.488`
- `recall_at_k=0.457`, `coverage_recall=0.825`

这说明训练轮数增加确实提升了分类指标，并且没有明显 train/val 过拟合。但端到端 sparse forward 反而更差：`predictor_loss_delta` 从 `2.764` 增加到 `3.453`。

因此，当前证据不支持“主要是 epoch 不够”。更合理的解释仍然是：`importance > 0` BCE 训练目标和 top-k sparse forward 推理目标不一致。继续单纯加 epoch 可能提升 recall 或 coverage，但不保证改善端到端 LM loss。

## 后续建议

优先修复 MLP predictor，而不是继续做真实 sparse kernel：

1. 增加 MLP top-k label 训练：把 label 改成每 token 的 top-k importance，而不是 `importance > 0`。
2. 增加 ranking loss 或 weighted BCE：让大 importance neuron 的排序权重更高。
3. 做 teacher-forcing 与 sparse-forward distribution shift 对比：分别用 dense hidden state 和 sparse hidden state 生成 predictor mask。
4. 单独验证 decode 场景：用 KV cache 下的 `[batch, 1, hidden]` hidden state 收集和评估 predictor。
5. 扩大训练数据量，尤其 6.7B 当前只用了 `32 x 128` token，分类结果可能受样本量影响。

当前结论是：Attention predictor 已有复现价值；MLP predictor 在当前训练方案下未通过端到端有效性验证。
