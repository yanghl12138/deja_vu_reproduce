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

## System Goal: Predictor-Driven Prefetch and Hot/Cold Weight Caching

本实验研究激活需求的时间局部性与权重驻留，为 predictor 预取和冷热权重缓存协同设计提供依据。缓存对象是权重块，不是旧激活或 KV cache；现有 oracle 模拟不代表已实现预取或端到端加速，在线策略不得使用未来信息。

研究路线、讨论与评估目标见 [Decode 与权重缓存讨论](<../../discussion/decode_weight_caching.md>)；候选策略与证据见 [缓存调研](<../../discussion/cache_hot_cold_survey.md>) 和 [来源索引](<../../discussion/cache_hot_cold_sources.md>)。

## Temporal Locality

This experiment prepares the demand characterization for the prefetch/cache
co-design above; its primary purpose is not to reuse a previous token's mask.

`run_temporal_locality.py` is an OPT-only observation experiment. It checks
whether decode-time oracle top-k components are locally stable across adjacent
decode steps and globally concentrated within a decode window. It only runs
dense teacher-forced decode and records masks; it does not apply sparse masks or
evaluate mask reuse.

For each decode step, the script records:

- MLP neurons: top-k of `activation(fc1_output).abs()`.
- Attention heads: top-k of the L2 norm of each head at `out_proj` input.

It reports two views:

- Local overlap: `M_t` vs. `M_{t-lag}` overlap, Jaccard, mask agreement, and
  overlap lift over the random keep-frac baseline.
- Global frequency: within `decode_len` steps, how often each neuron/head is
  selected, including always-on, never-on, entropy, and gini statistics.

For cache design, lag overlap characterizes short-term reuse, selection frequency
motivates hot/cold separation, and the window union estimates the cumulative
working set. Always-on/never-on statistics are retrospective observations, not
online-known hot/cold labels. Mask overlap is neither a measured cache hit rate
nor evidence that stale masks preserve model quality. Fixed-budget top-k can
also include tied zero-importance MLP neurons; this must be checked before
interpreting selected components as useful weight demand.

### ReLU selection-rule comparison

The default remains the historical `post_relu_topk` path. Opt into the
MLP-only comparison with `--selection-modes post_relu_topk positive_only pre_relu_topk`:

- `post_relu_topk`: CPU `torch.topk(ReLU(z), k)`, including its unspecified tied-index behavior.
- `positive_only`: all `z > 0`, without a budget or zero filling (`keep_frac=null`).
- `pre_relu_topk`: descending raw `fc1` output `z`, **not absolute value**;
  exact ties favor the lower neuron index via stable sorting. It retains all
  positive units when fewer than k are positive, then fills from nonpositive
  values closest to zero. Both budgeted modes use the historical
  `max(1, min(D, round(D * keep_frac)))`.

All rules observe identical dense trajectories; no sparse masks are applied.
The recorder's existing CPU `scores` interface is unchanged. The comparison
requires OPT/ReLU and fails on nonfinite activations. CUDA requests fail rather
than silently falling back to CPU.

The comparison reports actual versus within-sequence time-shuffled overlap
(`--shuffle-repeats 20 --seed 42`). Permutations are shared across rules/layers.
Shuffling preserves each neuron's frequency but breaks original adjacency;
compare the actual-minus-shuffled difference rather than using a fixed
keep-fraction baseline for variable-sized positive sets. Current-empty recall
and empty-union Jaccard are undefined (`null`), with explicit valid/empty pair
counts in the sequence outputs. The intersection is decomposed into units
positive at both endpoints and units zero-filled at either endpoint.

Schema-2 outputs include `sequence_local_metrics.jsonl`,
`sequence_frequency_metrics.jsonl`, `local_overlap_metrics.jsonl`,
`global_frequency_metrics.jsonl`, `results.csv`, `summary.json`, and
`progress.json`. Results remain separated by rule, keep fraction, layer, and lag.
Layer `all` first averages layers within each sequence window. The summary uses
1000 window-bootstrap samples for descriptive 95% intervals; contiguous text
windows need not be statistically independent. No zero-filled unit should be
interpreted as current nonzero output contribution or measured cache benefit.
New comparison runs refuse to overwrite existing sequence outputs.

After a completed run, [analyze_temporal_relu.py](<analyze_temporal_relu.py>)
checks the sequence/mode/layer/lag matrix and intersection/count invariants,
then produces `comparison.csv` and a dependency-free `comparison.svg`:

```bash
uv run python experiments/decode_sparsity/analyze_temporal_relu.py outputs/decode_temporal_relu/opt-1.3b_c4_128
```

The comparison CSV's zero-involved intersection fraction pools intersection
counts over all layer/windows (a ratio of sums); the main summary instead
reports the equal-window mean of per-window fractions. These are different
weightings and must not be interchanged. The CSV also decomposes
actual-minus-shuffled intersection counts into positive-positive and
zero-involved parts. A high zero-involved share of **raw** intersections does
not imply that the **above-shuffle** signal is caused by zero filling.

Completed OPT-1.3B/C4 results and their interpretation are recorded in the
[ReLU locality recheck](<../../discussion/decode_weight_caching.md#2026-11-05relu-零补位与时间局部性正式复核>).

Formal comparison (same MLP matrix as the historical C4/OPT-1.3B run):

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python experiments/decode_sparsity/run_temporal_locality.py \
  --model opt-1.3b --dataset c4 --split validation --c4-shards 1 \
  --prompt-len 256 --decode-len 128 --num-sequences 128 --batch-size 1 \
  --device cuda --dtype float16 --kinds mlp \
  --selection-modes post_relu_topk positive_only pre_relu_topk \
  --mlp-keep-fracs 0.05 0.10 0.20 0.30 --lags 1 2 4 8 16 \
  --shuffle-repeats 20 --seed 42 \
  --output-dir outputs/decode_temporal_relu/opt-1.3b_c4_128
```

### Positive-only sliding-window frequency

Activation locality is characterized using actual positive activations only;
nonactivated weight residency belongs to the separate cache-policy question.
Window length W is distinct from pairwise lag. The dedicated frequency mode
skips all top-k, overlap, shuffle, and bootstrap calculations:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python experiments/decode_sparsity/run_temporal_locality.py \
  --model opt-1.3b --dataset c4 --split validation --c4-shards 1 \
  --prompt-len 256 --decode-len 128 --num-sequences 128 --batch-size 1 \
  --device cuda --dtype float16 --kinds mlp --selection-modes positive_only \
  --frequency-windows 1 2 4 8 16 128 \
  --output-dir outputs/decode_temporal_frequency/opt-1.3b_c4_128
```

Within each sequence and layer, every complete stride-one W-step window is
used: N=128-W+1. The count histogram covers **all neurons**, including count=0;
normalization is D*N. Always-on means count=W, high-frequency means
count>=ceil(0.8W). At small W this threshold is discrete (e.g., W=1/2/4 makes
80% and 100% equivalent). Rates first average windows within a sequence, then
sequences; layer `all` first averages layers within each sequence.

Hot 1%/5%/10% coverage is the fraction of activation events covered by the
max(1,round(D*q)) most frequently activated neurons, **reselected in each
window**. Empty-demand windows are excluded, not assigned coverage zero or one;
valid counts are recorded. This is retrospective/oracle coverage, not a fixed
cross-window hot set or measured cache hit rate. Separate per-neuron identity
statistics describe whether the same (layer,neuron_id) stays hot across sequences.

Schema-3 outputs: `sequence_window_frequency.jsonl`,
`window_frequency_summary.csv`, `frequency_histograms.csv`,
`neuron_identity_frequency.csv`, `summary.json`, and `progress.json`.
Packed masks in `masks/sequence_*.npz` contain `positive_bits` of shape
[layer,time,ceil(D/8)], `num_neurons`, `sequence_id`, and `bitorder="little"`.
The formal 128x24x128x8192 mask payload is 384 MiB; no floating activations
are archived. Collection refuses nonempty output directories.

Replay saved masks without a model or GPU, writing a new directory:

```bash
uv run python experiments/decode_sparsity/temporal_frequency.py \
  outputs/decode_temporal_frequency/opt-1.3b_c4_128 \
  --windows 1 2 4 8 16 128 --output-dir outputs/decode_temporal_frequency/replay
```

[plot_temporal_frequency.py](<plot_temporal_frequency.py>) validates the complete
sequence/layer/window and histogram matrices, then creates overview and full
frequency-distribution SVGs. Optionally check W=128 against the previous
positive-only statistics and input-token checksum:

```bash
uv run python experiments/decode_sparsity/plot_temporal_frequency.py \
  outputs/decode_temporal_frequency/opt-1.3b_c4_128 \
  --reference-dir outputs/decode_temporal_relu/opt-1.3b_c4_128_20261105
```

Pass the actual prior comparison directory; the reference must contain matching
token blocks and `sequence_frequency_metrics.jsonl`. Distribution plots use a
0.001% log-axis floor; all bins remain available in the CSV. It also validates
neuron identity keys and creates `persistent_neurons.csv` (always active in
every sequence) and `frequent_neurons.csv` (high-frequency in at least 80% of
sequences). These are retrospective candidates, not an evaluated cache policy.
Exact frequencies can be recomputed from masks with
[temporal_frequency.py](<temporal_frequency.py>). Completed results and their
interpretation are maintained in the
[positive-frequency discussion](<../../discussion/decode_weight_caching.md>).

Example historical OPT-1.3B run:

```bash
uv run python experiments/decode_sparsity/run_temporal_locality.py \
  --model opt-1.3b \
  --dataset c4 \
  --split validation \
  --prompt-len 256 \
  --decode-len 128 \
  --num-sequences 128 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --kinds mlp attn \
  --mlp-keep-fracs 0.05 0.10 0.20 0.30 \
  --attn-keep-fracs 0.25 0.50 0.75 \
  --lags 1 2 4 8 16 \
  --output-dir outputs/decode_temporal_locality/opt-1.3b_mlp_attn
```

CPU smoke:

```bash
uv run python experiments/decode_sparsity/run_temporal_locality.py \
  --model opt-125m \
  --dataset wikitext \
  --split validation \
  --prompt-len 16 \
  --decode-len 4 \
  --num-sequences 2 \
  --batch-size 1 \
  --device cpu \
  --dtype float32 \
  --kinds mlp attn \
  --mlp-keep-fracs 0.5 \
  --attn-keep-fracs 0.5 \
  --lags 1 2 \
  --output-dir outputs/decode_temporal_locality_smoke/opt-125m
```

Outputs:

- `summary.json`
- `results.csv`
- `local_overlap_metrics.jsonl`
- `global_frequency_metrics.jsonl`

## Weight Residency Simulator

`run_weight_residency_sim.py` is an OPT-only, MLP-only simulator for the
LLM-swap question: if decode uses only contextual-sparse MLP neurons, how much
of the MLP weights must stay resident, and how often would missing weight blocks
be loaded? It is the cache-policy baseline for the predictor/prefetch and
hot/cold weight-cache co-design, using oracle demand to isolate residency
behavior from prediction errors.

It does not yet integrate DejaVu predictor-driven lookahead prefetch. In
particular, the current `prefetch_bytes_per_token` field accounts for installing
the warmup-derived hot set, not for predictive prefetch of upcoming layer demand.
Transfer/stall estimates are models, not measured asynchronous execution speedups.

The simulator runs dense teacher-forced decode, records current-step oracle MLP
top-k neurons, maps neurons to weight blocks, and feeds the block demand stream
to several per-layer residency policies:

- `hot`: build a static hot block set from the warmup decode steps.
- `recent`: keep blocks used in the latest K decode steps.
- `hot_recent`: reserve part of the budget for warmup-hot blocks, use the rest
  for recent blocks.
- `lru`: demand-load missing blocks and evict least-recently-used blocks.

The weight model treats one MLP neuron as its `fc1` row, `fc2` column, and
`fc1` bias:

```text
neuron_bytes = (2 * hidden_dim + 1) * bytes_per_weight
```

Main metrics:

- `hit_rate` / `miss_rate`: requested active blocks already resident vs. absent.
- `demand_bytes_per_token`: bytes loaded on misses after warmup.
- `prefetch_bytes_per_token`: hot blocks loaded when the warmup-derived set is
  installed.
- `total_load_bytes_per_token`: demand plus prefetch traffic.
- `resident_ratio_actual`: peak resident bytes divided by one layer's full MLP
  weight bytes.
- `overfetch_ratio`: loaded neurons in requested blocks divided by requested
  top-k neurons; this captures block granularity waste.
- `estimated_stall_ms_per_token`: simple transfer plus read-latency estimate
  from `--bandwidth-gbps` and `--read-latency-us`.

Example OPT-1.3B run:

```bash
uv run python experiments/decode_sparsity/run_weight_residency_sim.py \
  --model opt-1.3b \
  --dataset c4 \
  --split validation \
  --prompt-len 256 \
  --decode-len 128 \
  --num-sequences 128 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --mlp-keep-fracs 0.05 0.10 0.20 0.30 \
  --block-neurons 1 8 32 128 \
  --resident-ratios 0.10 0.20 0.30 0.50 \
  --policies hot recent hot_recent lru \
  --recent-windows 1 4 8 16 \
  --warmup-steps 16 \
  --output-dir outputs/weight_residency_sim/opt-1.3b_c4
```

CPU smoke:

```bash
uv run python experiments/decode_sparsity/run_weight_residency_sim.py \
  --model opt-125m \
  --dataset wikitext \
  --split validation \
  --prompt-len 16 \
  --decode-len 8 \
  --num-sequences 2 \
  --batch-size 1 \
  --device cpu \
  --dtype float32 \
  --mlp-keep-fracs 0.2 \
  --block-neurons 1 8 \
  --resident-ratios 0.2 0.5 \
  --policies hot recent hot_recent lru \
  --recent-windows 1 4 \
  --warmup-steps 2 \
  --output-dir outputs/weight_residency_sim_smoke/opt-125m
```

Outputs:

- `summary.json`
- `results.csv`
- `layer_stats.jsonl`
- `step_stats.jsonl`

## Current Limitations

- This is not stateful sparse-cache decode. Sparse KV drift is intentionally
  deferred to a follow-up experiment.
- It does not measure wall-clock latency.
- Predictor quality is evaluated zero-shot from existing prefill-trained
  checkpoints unless new decode-specific predictor checkpoints are supplied.
