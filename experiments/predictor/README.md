# DejaVu Predictor Experiments

This directory reproduces the DejaVu sparsity predictor training loop for OPT.
It trains per-layer low-rank linear predictors for:

- MLP neurons: predict important `fc1` activation neurons.
- Attention heads: predict important attention heads from head output norms.

MLP and attention experiments can be run independently. This is useful because
MLP sparsity is much stronger in the oracle experiments, while attention heads
usually need a more conservative keep fraction.

Each predictor is evaluated in two ways:

- Classification quality against oracle masks: recall@k, precision@k, coverage.
- End-to-end sparse forward quality: dense vs oracle sparse vs predictor sparse loss.

The first supported target is `opt-125m`; the CLIs accept other local OPT
checkpoints as long as GPU memory is sufficient.

Current four-model results are summarized in
`experiments/predictor/report/analysis.md`.

## 1. Collect Data

Collect both MLP and attention data once:

```bash
uv run python experiments/predictor/collect_data.py \
  --model opt-125m \
  --dataset wikitext \
  --split train \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --output-dir outputs/predictor_data/opt-125m/wikitext_train
```

Or collect only one branch:

```bash
# MLP only
uv run python experiments/predictor/collect_data.py ... --collect-kinds mlp

# Attention only
uv run python experiments/predictor/collect_data.py ... --collect-kinds attn
```

The collector writes one directory per layer:

- `mlp_features.pt`
- `mlp_importance.pt`
- `attn_features.pt`
- `attn_importance.pt`
- `metadata.json`

## 2. Train Predictors

Train MLP and attention separately. For a single MLP layer:

```bash
uv run python experiments/predictor/train_predictor.py \
  --kind mlp \
  --model opt-125m \
  --layer 0 \
  --data-dir outputs/predictor_data/opt-125m/wikitext_train \
  --rank 1000 \
  --epochs 5 \
  --batch-size 512 \
  --lr 1e-4 \
  --output-dir outputs/predictors/opt-125m
```

The default MLP label strategy is the DejaVu-style nonzero label:

```text
--mlp-label-strategy nonzero
```

For the top-k label ablation, align training labels with sparse inference:

```bash
uv run python experiments/predictor/train_predictor.py \
  --kind mlp \
  --model opt-125m \
  --layer 0 \
  --data-dir outputs/predictor_data/opt-125m/wikitext_train \
  --rank 1000 \
  --epochs 5 \
  --batch-size 512 \
  --lr 1e-4 \
  --mlp-keep-frac 0.10 \
  --mlp-label-strategy topk \
  --output-dir outputs/predictors_mlp_topk/opt-125m
```

For a single attention layer, switch `--kind attn` and use
`--attn-keep-frac 0.50`.

Predictor training data should be collected from `train`, while end-to-end
LM evaluation should stay on `validation`. This avoids training the predictor
and evaluating sparse forward loss on the same token blocks.

All-layer scripts:

```bash
bash scripts/predictor_train_125m_mlp.sh
bash scripts/predictor_train_125m_attn.sh
bash scripts/predictor_train_125m_mlp_topk.sh
```

These can be run independently. You do not need attention checkpoints to
evaluate the MLP-only experiment, and vice versa.

For the MLP epoch ablation, use a separate output directory so the original
5-epoch checkpoints are preserved:

```bash
bash scripts/predictor_train_125m_mlp_epochs20.sh
```

Per-epoch logs are written as CSV and JSONL under:

```text
outputs/predictors_epoch20/opt-125m/mlp/logs/
```

The logs include both unweighted and weighted BCE:

- `train_loss`, `val_loss`
- `train_weighted_loss`, `val_weighted_loss`
- `recall_at_k`, `coverage_recall`

The train script uses sequence-level validation splitting by default:

```text
--split-unit sequence
```

This keeps adjacent tokens from the same token block in the same split. Use
`--split-unit token` only to reproduce the older token-level behavior.

Checkpoint selection is configurable:

```text
--selection-metric recall_at_k|coverage_recall|val_loss|val_weighted_loss
```

Each layer writes `layer_<idx>.pt` for eval compatibility, plus explicit
`layer_<idx>_best.pt` and `layer_<idx>_last.pt` checkpoints.

For the top-k label epoch ablation:

```bash
bash scripts/predictor_train_125m_mlp_topk_epochs20.sh
```

## 3. Evaluate

MLP-only:

```bash
uv run python experiments/predictor/eval_predictor.py \
  --model opt-125m \
  --predictor-dir outputs/predictors/opt-125m \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --kinds mlp \
  --mlp-keep-frac 0.10 \
  --output-dir outputs/predictor_eval/opt-125m_mlp
```

Attention-only:

```bash
uv run python experiments/predictor/eval_predictor.py \
  --model opt-125m \
  --predictor-dir outputs/predictors/opt-125m \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --kinds attn \
  --attn-keep-frac 0.50 \
  --output-dir outputs/predictor_eval/opt-125m_attn
```

Combined MLP + attention:

```bash
uv run python experiments/predictor/eval_predictor.py \
  --model opt-125m \
  --predictor-dir outputs/predictors/opt-125m \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --kinds mlp attn \
  --mlp-keep-frac 0.10 \
  --attn-keep-frac 0.50 \
  --output-dir outputs/predictor_eval/opt-125m
```

For smoke tests with only layer 0 checkpoints, pass `--allow-missing-layers`.

Top-k MLP label eval:

```bash
bash scripts/predictor_eval_125m_mlp_topk.sh
bash scripts/predictor_eval_125m_mlp_topk_epochs20.sh
```

## Notes

- Predictor architecture is intentionally DejaVu-style low-rank linear:
  `Linear(hidden, rank, bias=False) -> Linear(rank, target, bias=False)`.
- This is still hook-based sparse simulation. It does not implement sparse
  kernels or measure wall-clock speedup.
- Do not modify `models/opt/modeling_opt.py` for these experiments.
