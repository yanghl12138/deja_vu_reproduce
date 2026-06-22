# KV-Cache Decode Sparsity Experiments

This experiment checks whether DejaVu-style sparsity still works during
teacher-forced autoregressive decode with KV cache.

It is intentionally split into two stages:

1. Oracle decode sparsity: dense decode records true current-token importance,
   then sparse reruns use oracle masks.
2. Predictor decode sparsity: existing predictors predict the decode masks, and
   sparse reruns compare predictor masks against oracle masks and dense logits.

The first implementation uses `dense_cache_current_token` evaluation. For each
continuation token, the prefix KV cache is dense and shared across dense,
oracle-sparse, and predictor-sparse current-token reruns. This isolates whether
the current decode token has useful sparsity. It does not yet measure stateful
sparse-cache drift.

## Outputs

Each run writes:

- `summary.json`: arguments, aggregate metrics, layer means.
- `results.csv`: one-row aggregate result for plotting.
- `step_metrics.jsonl`: per decode step loss/KL/top-k metrics.
- `layer_metrics.jsonl`: oracle coverage or predictor classification metrics.

Important aggregate metrics:

- `oracle_loss_delta`: oracle sparse decode loss minus dense cached decode loss.
- `predictor_loss_delta`: predictor sparse decode loss minus dense cached decode loss.
- `*_ppl_ratio`: `exp(loss_delta)`.
- `*_kl_dense_to_sparse`: dense-to-sparse KL on decode logits.
- `*_top1_agreement`: sparse top-1 token agrees with dense top-1.
- `*_topk_overlap`: average dense/sparse top-k overlap.
- `cache_check_loss_delta`: cached dense decode loss minus full-forward loss for
  the same continuation tokens. This should be close to zero.

Predictor runs also report per-layer:

- `recall_at_k`
- `precision_at_k`
- `oracle_coverage`
- `predictor_coverage`
- `coverage_recall`

## Oracle First

MLP-only oracle decode:

```bash
uv run python experiments/decode_sparsity/run_decode_sparsity.py \
  --model opt-1.3b \
  --dataset c4 \
  --split validation \
  --prompt-len 256 \
  --decode-len 64 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --kinds mlp \
  --mlp-keep-frac 0.20 \
  --output-dir outputs/decode_sparsity/oracle_opt-1.3b_mlp_keep_0p20
```

Attention-only oracle decode:

```bash
uv run python experiments/decode_sparsity/run_decode_sparsity.py \
  --model opt-1.3b \
  --dataset c4 \
  --split validation \
  --prompt-len 256 \
  --decode-len 64 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --kinds attn \
  --attn-keep-frac 0.50 \
  --output-dir outputs/decode_sparsity/oracle_opt-1.3b_attn_keep_0p50
```

## Predictor Second

Only run predictor decode after oracle decode shows a viable sparse path.

MLP predictor decode using the 1.3B C4/1024 10-epoch checkpoints:

```bash
uv run python experiments/decode_sparsity/run_decode_sparsity.py \
  --model opt-1.3b \
  --predictor-dir outputs/predictors_c4_1024_epochs10/opt-1.3b \
  --eval-predictor \
  --dataset c4 \
  --split validation \
  --prompt-len 256 \
  --decode-len 64 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --kinds mlp \
  --mlp-keep-frac 0.20 \
  --output-dir outputs/decode_sparsity/predictor_opt-1.3b_mlp_keep_0p20
```

Attention predictor decode:

```bash
uv run python experiments/decode_sparsity/run_decode_sparsity.py \
  --model opt-1.3b \
  --predictor-dir outputs/predictors_attn_c4_1024_epochs10/opt-1.3b \
  --eval-predictor \
  --dataset c4 \
  --split validation \
  --prompt-len 256 \
  --decode-len 64 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --kinds attn \
  --layer-start 1 \
  --layer-end 24 \
  --attn-keep-frac 0.50 \
  --output-dir outputs/decode_sparsity/predictor_opt-1.3b_attn_keep_0p50
```

## Smoke Test

```bash
uv run python experiments/decode_sparsity/run_decode_sparsity.py \
  --model opt-125m \
  --dataset wikitext \
  --split validation \
  --prompt-len 16 \
  --decode-len 4 \
  --num-sequences 1 \
  --batch-size 1 \
  --device cpu \
  --dtype float32 \
  --kinds mlp \
  --mlp-keep-frac 1.0 \
  --output-dir outputs/decode_sparsity_smoke/oracle_opt-125m_keep1
```

With `mlp_keep_frac=1.0`, oracle sparse logits should align with dense cached
decode logits. `cache_check_loss_delta` should also be close to zero.

## Current Limitations

- This is not stateful sparse-cache decode. Sparse KV drift is intentionally
  deferred to a follow-up experiment.
- It does not measure wall-clock latency.
- Predictor quality is evaluated zero-shot from existing prefill-trained
  checkpoints unless new decode-specific predictor checkpoints are supplied.
