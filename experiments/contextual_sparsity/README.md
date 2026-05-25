# OPT Contextual Sparsity Oracle Experiments

This directory contains a lightweight oracle experiment for checking whether
Deja Vu-style contextual sparsity exists in local OPT checkpoints.

The experiment does not train a sparsity predictor. Instead, it runs dense
inference and uses the current token's true intermediate activations to choose
the top-k MLP neurons and attention heads. It then reruns the same batch with
those oracle masks and compares the sparse output with the dense output.

## What Is Measured

- `dense_loss` / `dense_ppl`: baseline language modeling loss and perplexity.
- `sparse_loss` / `sparse_ppl`: loss and perplexity with oracle sparse masks.
- `loss_delta`: `sparse_loss - dense_loss`.
- `kl_dense_to_sparse`: average token-level KL from dense logits to sparse logits.
- `logit_mse`: average squared logit difference.
- `top1_agreement`: fraction of positions where dense and sparse top-1 tokens match.
- `coverage`: per-layer fraction of activation/head norm kept by the oracle top-k mask.
- `retained_fraction`: actual fraction of neurons or heads retained.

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
  --dtype float32
```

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

## Outputs

The script writes:

- `summary.json`: full run metadata and aggregate metrics.
- `results.csv`: one row per model and sparsity setting.
- `layer_stats.jsonl`: per-layer MLP/attention retained fraction and coverage.

