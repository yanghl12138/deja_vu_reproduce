# Contextual Sparsity Oracle Experiments

This directory contains a lightweight oracle experiment for checking whether
Deja Vu-style contextual sparsity exists in local decoder-only checkpoints.

The experiment does not train a sparsity predictor. Instead, it runs dense
inference and uses the current token's true intermediate activations to choose
the top-k MLP neurons and attention heads. It then reruns the same batch with
those oracle masks and compares the sparse output with the dense output.

实验结果与阶段结论见 [Oracle 分析](<../../discussion/contextual_sparsity.md>) 和 [LLaMA3/GQA 比较](<../../discussion/llama3_gqa.md>)。

## What Is Measured

- `dense_loss` / `dense_ppl`: baseline language modeling loss and perplexity.
- `sparse_loss` / `sparse_ppl`: loss and perplexity with oracle sparse masks.
- `loss_delta`: `sparse_loss - dense_loss`.
- `kl_dense_to_sparse`: average token-level KL from dense logits to sparse logits.
- `logit_mse`: average squared logit difference.
- `top1_agreement`: fraction of positions where dense and sparse top-1 tokens match.
- `coverage`: per-layer fraction of activation/head norm kept by the oracle top-k mask.
- `retained_fraction`: actual fraction of neurons or heads retained.
- `attn_granularity`: attention sparse unit, either `query_head` or `kv_group`.

High coverage with low loss delta suggests that contextual sparse paths exist
for that model and sparsity budget.

## Quick Smoke Test

```bash
uv run python experiments/contextual_sparsity/run_oracle_sparsity.py \
  --models opt-125m \
  --dataset wikitext \
  --seq-len 64 \
  --num-sequences 2 \
  --batch-size 1 \
  --device cpu \
  --dtype float32 \
  --mlp-keep-fracs 1.0 \
  --attn-keep-fracs 1.0 \
  --output-dir outputs/contextual_sparsity_smoke
```

全保留正确性基线应满足：`loss_delta=0.0`、`logit_mse=0.0`、`top1_agreement=1.0`。

## Default Run

```bash
uv run python experiments/contextual_sparsity/run_oracle_sparsity.py \
  --models opt-125m opt-350m \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --output-dir outputs/contextual_sparsity
```

The same CLI supports `opt-1.3b` and `opt-6.7b`, but those are not default
because they are more sensitive to GPU memory availability.

## LLaMA2-7B Run

OPT keeps the original experiment semantics:

- MLP oracle records `activation(fc1_output).abs()` and applies the mask at `fc1` output.
- Attention oracle records head output norms at `self_attn.out_proj` input.

LLaMA/SwiGLU uses the corresponding output-projection inputs:

- MLP oracle records and masks `down_proj` input, i.e. `silu(gate_proj(x)) * up_proj(x)`.
- Attention oracle records and masks `self_attn.o_proj` input.
- `--attn-granularity query_head` is the default and masks individual query heads.
- `--attn-granularity kv_group` groups query heads by shared KV head for GQA models.

Run:

```bash
uv run python experiments/contextual_sparsity/run_oracle_sparsity.py \
  --models /home/yang/models/Llama-2-7b-chat-hf \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --mode both \
  --mlp-keep-fracs 0.20 0.30 0.50 1.0 \
  --attn-keep-fracs 0.50 0.75 1.0 \
  --device cuda \
  --dtype float16 \
  --output-dir outputs/contextual_sparsity_llama2
```

## LLaMA3-8B GQA KV-group Run

Llama3-8B has 32 query heads and 8 KV heads. The KV-group mode scores each
shared-KV group by summing the output norms of its 4 query heads, then masks or
keeps whole groups.

```bash
scripts/contextual_sparsity_llama3_8b_kv_group.sh
```

Equivalent direct command:

```bash
uv --cache-dir /tmp/uv-cache run python experiments/contextual_sparsity/run_oracle_sparsity.py \
  --models /home/yang/models/Meta-Llama-3-8B \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --mode attn \
  --attn-granularity kv_group \
  --attn-keep-fracs 0.25 0.50 0.75 1.0 \
  --device cuda \
  --dtype float16 \
  --output-dir outputs/contextual_sparsity_llama3_8b_kv_group_attn
```

## Outputs

The script writes:

- `summary.json`: full run metadata and aggregate metrics.
- `results.csv`: one row per model and sparsity setting.
- `layer_stats.jsonl`: per-layer MLP/attention retained fraction and coverage.
