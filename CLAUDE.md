# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

Lightweight reproduction of the DejaVu paper (Liu et al., 2023) — verifying that contextual sparsity exists in small OPT models. Phase 1 is oracle validation (no predictor training): use the dense forward's own activations to pick top-k MLP neurons / attention heads, then rerun with those oracle masks and compare outputs.

See `AGENTS.md` for the Chinese-language project brief and detailed conventions.

## Environment & Package Management

- Python 3.14 via `uv`
- Install: `uv sync`
- Run scripts: `uv run python <script>`

Key dependencies: torch, transformers, numpy, datasets, pyarrow.

## Common Commands

**Smoke test (CPU, tiny — verifies correctness baseline):**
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

**Default experiment run (GPU):**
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

**Correctness baseline:** When `mlp_keep_frac=1.0` and `attn_keep_frac=1.0`, sparse output must match dense output exactly: `loss_delta=0.0`, `logit_mse=0.0`, `top1_agreement=1.0`.

## Architecture

### Two-pass oracle pattern (`experiments/contextual_sparsity/run_oracle_sparsity.py`)

1. **Tokenize & block:** `data.py` loads wikitext or C4 via `datasets`, tokenizes, and concatenates into fixed-length `seq_len` blocks (no padding, no document boundary handling).
2. **Dense pass:** `OracleMaskRecorder` (in `hooks.py`) attaches forward hooks to each decoder layer — `fc1` post-forward for MLP masks, `out_proj` pre-forward for attention head masks. Records top-k oracle masks based on activation magnitude / head output norm.
3. **Sparse pass:** `OracleMaskApplier` applies the recorded masks — zeros out non-selected MLP neurons after activation, zeros out non-selected attention heads before the output projection.
4. **Metrics:** `metrics.py` compares dense vs. sparse logits: cross-entropy loss, perplexity, KL divergence, logit MSE, top-1 token agreement.

### Key design decisions

- Hooks are the mechanism for sparsity injection. **Do NOT modify `models/opt/modeling_opt.py`** or any other model code to implement experiments.
- The experiment script directly imports `OPTForCausalLM` from the local `models/opt/` copy — it does not use `AutoModelForCausalLM`. This means the experiment currently only supports OPT.
- `OracleMaskApplier` and `OracleMaskRecorder` share the same hook attachment pattern: MLP hooks on `layer.fc1` (post-forward), attention hooks on `layer.self_attn.out_proj` (pre-forward). Any new model architecture must expose equivalent hook points.
- `models/` contains extracted copies of HuggingFace model code for GPT-2, LLaMA, Mistral, OPT, Phi, Qwen3. Only OPT is wired up so far; the others are scaffolding for future experiments.

### Data locations (outside repo)

- Datasets: `~/datasets/wikitext` (wikitext-103-raw-v1 parquet), `~/datasets/c4` (json.gz shards under `en/`)
- Model weights: `~/models/opt-125m`, `~/models/opt-350m`, `~/models/opt-1.3b`, `~/models/opt-6.7b`

### Output structure

- `summary.json`: run metadata + per-config aggregate metrics
- `results.csv`: one row per (model, sparsity setting) combination
- `layer_stats.jsonl`: per-layer retained fraction and importance coverage

## Constraints

- **Do NOT modify any source code** — this includes model code, experiment code, and library code. Analyze and report issues, do not fix them.
- You **may** write or modify run scripts (shell scripts, job scripts) and configuration files.
- `outputs/` is gitignored — experimental artifacts go there.
- Prefer `--dataset wikitext` for default experiments; C4 is a secondary validation dataset.
- Default models are `opt-125m` and `opt-350m`; larger models require GPU memory awareness.
