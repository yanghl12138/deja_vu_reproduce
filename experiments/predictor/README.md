# DejaVu Predictor Experiments

This directory reproduces the DejaVu sparsity predictor training loop for
decoder-only LMs. The OPT path keeps the original ReLU FFN semantics; LLaMA2 is
supported through separate SwiGLU hooks.
It trains per-layer low-rank linear predictors for:

- MLP neurons: predict important FFN intermediate units.
- Attention heads: predict important attention heads from head output norms.

MLP and attention experiments can be run independently. This is useful because
MLP sparsity is much stronger in the oracle experiments, while attention heads
usually need a more conservative keep fraction.

Predictors can also be trained in same-layer or cross-layer mode. Same-layer is
the default: layer `l` uses features from layer `l` to predict layer `l`
importance. Cross-layer mode is enabled with `--feature-kind` and
`--feature-layer`, for example using `attn@(l-1)` features to predict MLP
importance at layer `l`.

Each predictor is evaluated in two ways:

- Classification quality against oracle masks: recall@k, precision@k, coverage.
- End-to-end sparse forward quality: dense vs oracle sparse vs predictor sparse loss.

The first supported target was `opt-125m`; the CLIs also accept local OPT
checkpoints and the local LLaMA2-7B checkpoint at
`/home/yang/models/Llama-2-7b-chat-hf` as long as GPU memory is sufficient.

实验结果、消融和阶段性结论统一记录在 [Predictor 分析](<../../discussion/predictor.md>)；阅读时区分早期 wikitext 小样本与后续 C4 大样本配置。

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

### LLaMA2-7B Data Collection

For LLaMA2, the collector uses different hook points:

- MLP feature: hidden state entering the MLP block, captured before
  `post_attention_layernorm`.
- MLP importance: `abs(down_proj input)`, i.e.
  `abs(silu(gate_proj(x)) * up_proj(x))`.
- Attention feature: hidden state entering the attention block, captured before
  `input_layernorm`.
- Attention importance: per-head norm at `self_attn.o_proj` input.

The default LLaMA2 collect script uses C4 train and flushes shards during
collection to limit host memory:

```bash
bash scripts/predictor_collect_llama2_7b.sh
```

Useful overrides:

```bash
NUM_SEQUENCES=64 SEQ_LEN=128 FLUSH_EVERY=1 bash scripts/predictor_collect_llama2_7b.sh
```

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

### Optional signed pre-ReLU labels (OPT only)

The historical OPT-125M comparison supports a separate signed fc1 sidecar. Collect
one layer at a time, preserving the original cache; feature and post-ReLU
importance must match it exactly after the historical float16 storage conversion:

```bash
uv run python experiments/predictor/collect_data.py \
  --model opt-125m --dataset wikitext --split train \
  --seq-len 256 --num-sequences 64 --batch-size 1 --dtype bfloat16 \
  --device cuda --collect-kinds mlp --layer 0 \
  --preactivation-reference-dir outputs/predictor_data/opt-125m/wikitext_train \
  --output-dir outputs/pre_relu_topk_20261105/preactivation

uv run python experiments/predictor/train_predictor.py \
  --kind mlp --model opt-125m --layer 0 \
  --data-dir outputs/predictor_data/opt-125m/wikitext_train \
  --preactivation-dir outputs/pre_relu_topk_20261105/preactivation \
  --mlp-label-strategy pre_relu_topk --loss-type pos_weighted_bce \
  --rank 1000 --epochs 100 --save-epochs 5 20 50 100 \
  --batch-size 512 --lr 1e-4 --weight-decay 0.01 \
  --valid-ratio 0.05 --split-unit sequence --seed 0 --device cuda \
  --mlp-keep-frac 0.10 --selection-metric recall_at_k \
  --output-dir outputs/pre_relu_topk_20261105/predictors
```

The sidecar stores signed float32 values in `layer_N/mlp_preactivation.pt` plus
metadata; labels use descending signed values (not absolute values), breaking
exact ties by neuron index. Original features and nonnegative importance remain
the training input and evaluation reference. Both `pos_weighted_bce` and
`importance_weighted_bce` are supported; the frozen factorial protocol still
rejects this label strategy. For the weighted extension, change only
`--loss-type importance_weighted_bce --importance-weight-max 10` and use a new
output directory. Weights come from original **post-ReLU** importance, never
signed preactivation; pos_weight is retained. Legacy full-cache class weighting
and post-ReLU recall@K selection are unchanged. Already aligned sidecars are
reused without recollection.

`--save-epochs` is optional. It saves compatible best/last checkpoints under
`<output-dir>/epochsE/mlp`, with `epoch_budget`, `best_epoch`, `state_epoch`, and
label provenance. Use `--predictor-dir <output-dir>/epochsE` for evaluation.
Full epoch logs remain under the parent output directory. Existing calls without
these new options retain their original behavior. Experiment scope and results
belong in [Predictor discussion](<../../discussion/predictor.md>).

For the importance-weighted BCE ablation, keep the same top-k labels but weight
elementwise BCE by normalized activation importance:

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
  --loss-type importance_weighted_bce \
  --selection-metric coverage_recall \
  --output-dir outputs/predictors_mlp_importance_weighted/opt-125m
```

The importance weights are clipped by `--importance-weight-max`, default `10.0`.

For a single attention layer, switch `--kind attn` and use
`--attn-keep-frac 0.50`.

### LLaMA2-7B Predictor Training

LLaMA2/SwiGLU MLP activations are usually not exactly zero, so the original
DejaVu MLP label `importance > 0` can become nearly all-positive. Keep it as the
paper-consistent baseline, and run a separate top-k label baseline for a usable
SwiGLU comparison:

```bash
bash scripts/predictor_train_llama2_7b_mlp_nonzero.sh
bash scripts/predictor_train_llama2_7b_mlp_topk.sh
bash scripts/predictor_train_llama2_7b_attn.sh
```

Defaults:

- MLP keep fraction: `0.30`
- Attention keep fraction: `0.75`
- Rank: `1000`
- Epochs: `5`
- Data dir: `outputs/predictor_data/Llama-2-7b-chat-hf/c4_train_256`

For a quick layer-0 smoke train:

```bash
LAYERS=1 EPOCHS=1 BATCH_SIZE=128 bash scripts/predictor_train_llama2_7b_mlp_topk.sh
LAYERS=1 EPOCHS=1 BATCH_SIZE=128 bash scripts/predictor_train_llama2_7b_attn.sh
```

For cross-layer MLP prediction, keep `--kind mlp` as the target and pass an
explicit feature source. The following predicts target MLP layer 1 from the
previous attention block input, layer 0:

```bash
uv run python experiments/predictor/train_predictor.py \
  --kind mlp \
  --model opt-1.3b \
  --layer 1 \
  --feature-kind attn \
  --feature-layer 0 \
  --data-dir outputs/predictor_data/opt-1.3b/c4_train_1024 \
  --rank 1000 \
  --epochs 10 \
  --batch-size 512 \
  --lr 1e-4 \
  --mlp-label-strategy nonzero \
  --output-dir outputs/predictors_cross_layer_c4_1024_epochs10/opt-1.3b
```

The checkpoint records both target and feature source metadata, so
`eval_predictor.py` can apply the same mapping during dense mask recording and
sparse forward.

For cross-layer attention prediction, keep `--kind attn` as the target and use
the previous attention block input as the feature source. The following predicts
target attention layer 1 from attention layer 0 features:

```bash
uv run python experiments/predictor/train_predictor.py \
  --kind attn \
  --model opt-1.3b \
  --layer 1 \
  --feature-kind attn \
  --feature-layer 0 \
  --data-dir outputs/predictor_data/opt-1.3b/c4_train_1024 \
  --rank 1000 \
  --epochs 10 \
  --batch-size 512 \
  --lr 1e-4 \
  --attn-keep-frac 0.50 \
  --output-dir outputs/predictors_attn_cross_layer_c4_1024_epochs10/opt-1.3b
```

Predictor training data should be collected from `train`, while end-to-end
LM evaluation should stay on `validation`. This avoids training the predictor
and evaluating sparse forward loss on the same token blocks.

All-layer scripts:

```bash
bash scripts/predictor_train_125m_mlp.sh
bash scripts/predictor_train_125m_attn.sh
bash scripts/predictor_train_125m_mlp_topk.sh
bash scripts/predictor_train_125m_mlp_topk_coverage.sh
bash scripts/predictor_train_125m_mlp_importance_weighted.sh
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
--selection-metric recall_at_k|coverage_recall|val_loss|val_weighted_loss|val_objective_loss
```

Each layer writes `layer_<idx>.pt` for eval compatibility, plus explicit
`layer_<idx>_best.pt` and `layer_<idx>_last.pt` checkpoints.

For the top-k label epoch ablation:

```bash
bash scripts/predictor_train_125m_mlp_topk_epochs20.sh
bash scripts/predictor_train_125m_mlp_topk_coverage_epochs20.sh
bash scripts/predictor_train_125m_mlp_importance_weighted_epochs20.sh
bash scripts/predictor_train_125m_mlp_importance_weighted_epochs50.sh
bash scripts/predictor_train_125m_mlp_importance_weighted_epochs100.sh
```

The `topk_coverage` variants keep the same top-k BCE training labels but choose
`layer_<idx>.pt` by validation `coverage_recall` instead of `recall_at_k`.
The `importance_weighted` variants additionally change the training objective
to importance-weighted BCE and keep `coverage_recall` checkpoint selection.
The 50/100 epoch scripts are long-epoch ablations for checking whether the
importance-weighted objective continues to improve end-to-end sparse forward.

For the original-method cross-layer validation on the strongest 1.3B baseline:

```bash
bash scripts/predictor_train_1.3b_mlp_cross_layer_c4_1024_epochs10.sh
```

This trains target layers 1..23 only, because target layer 0 has no previous
layer feature source in this setup.

For attention same-layer vs cross-layer validation on the same 1.3B C4/1024
baseline:

```bash
bash scripts/predictor_train_1.3b_attn_same_layer_c4_1024_epochs10.sh
bash scripts/predictor_train_1.3b_attn_cross_layer_c4_1024_epochs10.sh
```

These train attention target layers 1..23. The cross-layer variant predicts
target attention layer `l` from `attn@(l-1)` features.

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

For LLaMA2-7B, evaluate MLP and attention separately first:

```bash
bash scripts/predictor_eval_llama2_7b_mlp_nonzero.sh
bash scripts/predictor_eval_llama2_7b_mlp_topk.sh
bash scripts/predictor_eval_llama2_7b_attn.sh
```

For layer-0 smoke eval after a one-layer train:

```bash
LAYER_END=1 NUM_SEQUENCES=1 SEQ_LEN=64 bash scripts/predictor_eval_llama2_7b_mlp_topk.sh
LAYER_END=1 NUM_SEQUENCES=1 SEQ_LEN=64 bash scripts/predictor_eval_llama2_7b_attn.sh
```

The eval outputs are unchanged from the OPT path: `summary.json`,
`layer_metrics.jsonl`, and `results.csv`.

For fair same-layer vs cross-layer comparison, restrict eval to the same target
layer range with `--layer-start` and `--layer-end`. The 1.3B C4/1024 scripts run
the MLP keep sweep for target layers 1..23:

```bash
bash scripts/predictor_eval_1.3b_mlp_same_layer_c4_1024_layer1_23_sweep.sh
bash scripts/predictor_eval_1.3b_mlp_cross_layer_c4_1024_sweep.sh
bash scripts/predictor_compare_1.3b_mlp_cross_layer_c4_1024.sh
```

The compare script writes:

```text
outputs/predictor_eval_cross_layer_c4_1024_epochs10/opt-1.3b_mlp_same_vs_cross_layer_compare.csv
```

The attention cross-layer scripts run `attn_keep_frac=0.25,0.30,0.50` for the
same target layer range:

```bash
bash scripts/predictor_eval_1.3b_attn_same_layer_c4_1024_layer1_23_sweep.sh
bash scripts/predictor_eval_1.3b_attn_cross_layer_c4_1024_sweep.sh
bash scripts/predictor_compare_1.3b_attn_cross_layer_c4_1024.sh
```

The attention compare script writes:

```text
outputs/predictor_eval_attn_cross_layer_c4_1024_epochs10/opt-1.3b_attn_same_vs_cross_layer_compare.csv
```

Top-k MLP label eval:

```bash
bash scripts/predictor_eval_125m_mlp_topk.sh
bash scripts/predictor_eval_125m_mlp_topk_epochs20.sh
bash scripts/predictor_eval_125m_mlp_topk_coverage.sh
bash scripts/predictor_eval_125m_mlp_topk_coverage_epochs20.sh
bash scripts/predictor_compare_125m_mlp_topk_selection.sh
bash scripts/predictor_eval_125m_mlp_importance_weighted.sh
bash scripts/predictor_eval_125m_mlp_importance_weighted_epochs20.sh
bash scripts/predictor_eval_125m_mlp_importance_weighted_epochs50.sh
bash scripts/predictor_eval_125m_mlp_importance_weighted_epochs100.sh
bash scripts/predictor_compare_125m_mlp_importance_weighted.sh
bash scripts/predictor_compare_125m_mlp_importance_weighted_long_epochs.sh
```

## Notes

- Predictor architecture is intentionally DejaVu-style low-rank linear:
  `Linear(hidden, rank, bias=False) -> Linear(rank, target, bias=False)`, default `rank=1000`.
- OPT retains the `fc1` output importance and pre-`out_proj` head-output norm semantics; LLaMA2 uses the SwiGLU `down_proj` input and pre-`o_proj` head-output norm described above. Keep both the original nonzero-label and top-k-label MLP baselines for LLaMA2.
- This is still hook-based sparse simulation. It does not implement sparse
  kernels or measure wall-clock speedup.
- Do not modify `models/opt/modeling_opt.py` for these experiments.
