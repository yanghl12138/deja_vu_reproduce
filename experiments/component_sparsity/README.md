# MLP 与 Attention Head 原生稀疏性测量

这是 DejaVu 复现链路中的**实验 0**，放在 oracle contextual sparsity 和 predictor 训练之前。

本实验只运行 dense forward，不应用 sparse mask，也不训练 predictor。目标是先回答一个更基础的问题：decoder-only LM 内部的 MLP neurons 和 attention heads 的重要性分布是否天然集中，是否存在可利用的结构化稀疏性。

实验结果与阶段结论见 [组件原生稀疏性分析](<../../discussion/component_sparsity.md>)。

## 测量口径

MLP importance：

- hook 每层 MLP 输出投影前的 intermediate。
- OPT/ReLU FFN 中对应 `fc2` 输入，即 `activation(fc1_output).abs()`。
- LLaMA/SwiGLU 中对应 `down_proj` 输入，即 `abs(silu(gate_proj(x)) * up_proj(x))`。
- 在每个 token 的 `ffn_dim` neurons 上计算集中度。
- 额外统计 `zero_ratio` 和 `near_zero_ratio`，默认 near-zero 阈值为 `1e-6`。

Attention importance：

- hook 每层 attention 输出投影的输入，OPT 为 `self_attn.out_proj`，LLaMA 为 `self_attn.o_proj`。
- 默认 `--attn-granularity query_head`：reshape 为 `[batch, seq, num_heads, head_dim]`，每个 head 的 importance 定义为该 head output 的 L2 norm。
- 可选 `--attn-granularity kv_group`：对 GQA 模型按共享 KV head 分组，每个 group 的 importance 为组内 query head output norm 之和。
- 不使用 attention weights 判断 head 稀疏性，因为 DejaVu 关注的是 head output 对后续投影的贡献。

## 指标解释

- `coverage`：top-k importance 占总 importance 的比例，越高表示少数单元覆盖越多贡献。
- `top1_share`：最大单元占总 importance 的比例。
- `normalized_entropy`：归一化熵，越低表示分布越集中。
- `effective_count`：由 entropy 得到的等效活跃单元数量。
- `effective_fraction`：`effective_count / num_units`，越低表示有效活跃比例越小。
- `gini`：越高表示越集中。
- `zero_ratio`：MLP 中严格为 0 的 importance 比例。
- `near_zero_ratio`：MLP 中小于等于阈值的 importance 比例。

判断标准：`coverage@keep_frac` 高、`normalized_entropy` 低、`gini` 高、`effective_fraction` 低，说明该组件的重要性更集中，潜在稀疏性更强。

## 运行命令

快速 CPU smoke test：

```bash
uv run python experiments/component_sparsity/analyze_components.py \
  --models opt-125m \
  --dataset wikitext \
  --seq-len 64 \
  --num-sequences 2 \
  --batch-size 1 \
  --device cpu \
  --dtype float32 \
  --output-dir outputs/component_sparsity_smoke
```

默认正式配置：

```bash
uv run python experiments/component_sparsity/analyze_components.py \
  --models opt-125m opt-350m \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --output-dir outputs/component_sparsity
```

LLaMA2-7B 配置：

```bash
uv run python experiments/component_sparsity/analyze_components.py \
  --models /home/yang/models/Llama-2-7b-chat-hf \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --mlp-keep-fracs 0.01 0.025 0.05 0.10 0.20 0.30 0.50 1.0 \
  --attn-keep-fracs 0.25 0.50 0.75 1.0 \
  --device cuda \
  --dtype float16 \
  --output-dir outputs/component_sparsity_llama2
```

LLaMA3-8B GQA KV-group 配置：

```bash
scripts/component_sparsity_llama3_8b_kv_group.sh
```

该模式下 Llama3-8B 的 attention `num_units_mean` 为 8，即 KV heads/groups 数量，而不是 32 个 query heads。

也可以只测一个组件：

```bash
uv run python experiments/component_sparsity/analyze_components.py \
  --models opt-125m \
  --mode mlp
```

```bash
uv run python experiments/component_sparsity/analyze_components.py \
  --models opt-125m \
  --mode attn
```

## 输出

每个模型写入独立目录：`outputs/component_sparsity/{model}`。

- `summary.json`：运行参数、模型配置和全局聚合结果。
- `results.csv`：按 `model/kind/keep_frac` 聚合的均值，便于横向比较和画图。
- `layer_stats.jsonl`：每层、每种 keep fraction 的统计。

## 推荐顺序

1. 先运行本实验，确认 MLP neurons 和 attention heads 的原生重要性是否集中。
2. 再运行 `experiments/contextual_sparsity/` 的 oracle sparse forward，验证 top-k 子集是否能保持 LM loss。
3. 最后运行 `experiments/predictor/`，验证 DejaVu predictor 是否能预测接近 oracle 的 mask。
