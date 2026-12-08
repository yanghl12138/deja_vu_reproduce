# OPT predictor factorial v1 interface

This opt-in entry implements the [frozen protocol](<../../discussion/opt_predictor_factorial_protocol.md>).
Legacy CLI defaults and historical metrics are unchanged. New artifacts carry
`schema_version=1` and `protocol_id=opt-predictor-factorial-v1`; do not merge legacy
coverage or zero-denominator values with them. This implementation is **not an
independent review/admission**, and no full-model GPU result is claimed here.

## CPU preparation (no implicit GPU execution)

Use `bash scripts/predictor_factorial.sh --help` and each subcommand's `--help`.
First create a source inventory JSON with **explicit** shard lists:

```json
{
  "wikitext": {
    "train": ["/absolute/train-00000.parquet"],
    "validation": ["/absolute/validation-00000.parquet"],
    "test": ["/absolute/test-00000.parquet"]
  },
  "c4": {
    "train": ["/absolute/c4-train.00000-of-01024.json.gz"],
    "validation": ["/absolute/c4-validation.00000-of-00008.json.gz"]
  }
}
```

Supply enough shards: insufficient unique content fails, never repeats/fills.
Paths sort lexicographically; every shard is content-hashed before processing.
WikiText parquet is streamed in row batches; JSON/JSON.gz is read line by line.
A row is not called an article. Normalized content and complete token blocks are
deduplicated across all six pools in the protocol priority order. Every source
record contributes an EOS with its own source span; pools never concatenate
across boundaries. Connected source-row/document clusters are stored for bootstrap.

```bash
bash scripts/predictor_factorial.sh pools --sources sources.json \
  --tokenizer-path ~/models/opt-125m --output-dir outputs/opt_predictor_factorial_v1/pools
bash scripts/predictor_factorial.sh plan \
  --pool-root outputs/opt_predictor_factorial_v1/pools --model-root ~/models \
  --extensions --output-dir outputs/opt_predictor_factorial_v1/RUN_ID
```

The plan freezes all 288 main / 192 extension configurations and both evaluation
domains, including best/last. No models are loaded onto GPU. Model weights,
tokenizer files/settings, local experiment/common/model source, protocol and
entry-script hashes are pinned. A changed fingerprint requires a new run, not an
implicit resume. All four model tokenizers must match the frozen pool tokenizer.

## Runner operations and admission

**Only the assigned GPU runner** may set `FACTORIAL_GPU_OWNER=gpu-runner`.
The wrapper sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`; GPU operations also require an
exclusive kernel-managed `flock`. No CUDA-to-CPU fallback exists in v1.

`collect`, `train`, `evaluate` expose one explicit stage/config for calibration or
recovery. `collect --layer L --pool train|valid` collects one layer, one sequence
at a time. `train --layer L --microbatch 128` unloads no model itself: it never
loads an LM. The automatic executor unloads the LM before each layer's training.
The evaluator reads one layer predictor at a time via mmap and executes its mask
inside the current sparse forward, before that layer's post-ReLU fc2 input. It
never substitutes dense teacher-forced masks for online predictor rollout.
Dense teacher-forced mechanism metrics are separately labeled.

The importable `factorial_lm.full_retention_check(model, valid_tokens, rank=1000)`
executes real predictor/oracle hooks on every layer at k=1 and repeats dense to
check exact determinism. It fails rather than automatically applying tolerance.
CPU tiny tests cover both OPT pre-/post-LN feature sources, actual online feature
changes, and the full collection→training→all-layer evaluation path. GPU runner
must still calibrate the **real four models**, complete full-retention checks,
measure disk/I/O/step/full-valid/closed-loop costs and process-tree RSS/GPU peaks,
and obtain independent admission before a long run.

`execute` requires an independently produced admission JSON:

```json
{
  "schema_version": 1,
  "protocol_id": "opt-predictor-factorial-v1",
  "code_hash": "CURRENT_CODE_HASH",
  "independent_verification": "pass",
  "independent_code_review": "pass",
  "resource_calibration": "pass",
  "models": ["opt-125m", "opt-350m", "opt-1.3b", "opt-6.7b"],
  "required_free_bytes": 0,
  "required_free_inodes": 0
}
```

The two resource thresholds above are schema placeholders, **not acceptable
calibration estimates**; the runner/reviewer must replace them using measured
budgets, including optimizer states and transient checkpoint copies. Obtain the
code hash with `uv run python -c 'from experiments.predictor.factorial_core import
code_fingerprint; print(code_fingerprint())'`. Do not fabricate a pass/admission.

```bash
# GPU runner only, after external admission:
FACTORIAL_GPU_OWNER=gpu-runner bash scripts/predictor_factorial.sh execute \
  --run-dir outputs/opt_predictor_factorial_v1/RUN_ID \
  --admission admission.json --confirm-execute --microbatch 128
# Explicit recovery, same run/code/config/data, optionally smaller microbatch:
# ... execute ... --resume --microbatch 64
```

The executor orders main before extension, then model/corpus/layer/config. It
trains the complete frozen list and evaluates best/last in both domains; it does
not implement bootstrap/statistical claims (the independent statistics stage
consumes the raw per-block numerators/counts). OOM is recorded and other eligible
configurations continue; non-OOM correctness/data failures block execution.
Resource retries are explicit `--resume`, at most two after the initial attempt.
Failed evaluation attempts keep separate attempt directories. Failed collection
OOM evidence is archived before at most two deterministic recollections.

## Memory, artifacts and recovery

- Layer shards are float16 `.npy` mmap files with explicit block IDs and token
  positions, checksums, dimensions, hook source and provenance. Only the requested
  minibatch becomes float32; labels/weights are generated per minibatch. There is
  no full-layer float32 concatenation or resident label tensor.
- `p=min(100,Q/max(1,P))` uses only the selected training prefix. Four paired
  methods share initialization and sampler streams. Importance accumulation uses
  a **single effective-batch denominator**, even with unequal microbatch masses.
- Each complete validation atomically commits model/AdamW/RNG/sampler state.
  `save_steps` also commits recoverable milestones; interruption recovery never
  counts a partial update. Best ties keep the earlier valid step, never step0.
  All-zero valid oracle mass is null/`selection_undefined`, not a fake best.
- Two **mutable operational** recovery slots are rotated until finalization;
  this is the protocol's atomic recovery state, not historical result overwrite.
  At completion, immutable `last.pt` includes full optimizer/RNG/sampler state and
  references immutable `best.pt`; redundant operational slots are removed only
  after both final hashes and the recovery pointer commit. Final files are never
  overwritten. Training logs are a deduplicated view of the committed history.
- By default, after all current-phase layer references complete and their final
  recovery/best/last checksums validate, only reconstructible raw `.npy` cache is
  pruned. Source and layer manifests/checksums survive. Future extensions rebuild
  the same layer and **must reproduce its manifest hash exactly**. A failed or
  incomplete current-phase layer retains raw cache for recovery. `--retain-cache`
  opts out and requires additional calibrated disk. Four models' full raw pools
  are not silently retained as the default resource assumption.
- Final optimizer state means disk is larger than the protocol's *weights-only*
  estimates. Admission must include it; insufficient disk/inodes fail preflight.
  No 6.7B feasibility or runtime promise follows from passing CPU tests.
- `eval_blocks.jsonl` includes dense/oracle/predictor per-block causal NLL sums,
  target counts, KL/MSE/top1 numerators/counts. Mechanism rows contain all masses,
  intersections, zero counts, source cluster and teacher-forced labeling. Summary
  coverage is equal-weight layer macro with valid-layer counts; micro is explicit.
  Nulls replace undefined ratios; JSON never permits NaN/Infinity.

Original CLIs also accept `--protocol-id opt-predictor-factorial-v1`:
collection adds `--token-blocks POOL --layer L --output-dir CACHE_ROOT`; training
adds independent `--valid-data-dir`, `--n-blocks`, `--max-steps`, `--valid-every`,
`--save-steps`, `--microbatch`, `--resume`; evaluation adds `--token-blocks`,
`--config-json` and `--checkpoint-kind`. The dedicated matrix entry is canonical.
`--diagnostic` on the opt-in training CLI permits short/tiny CPU tests and marks
them non-formal; diagnostic outputs cannot satisfy the frozen matrix.

## execution-opt-v1 (explicit, new run identity only)

The [frozen optimization contract](<../../discussion/opt_predictor_factorial_optimization.md>)
limits this profile to four local changes. It does not authorize a campaign.
The old default entry remains unoptimized; existing old-code manifests/checkpoints
must not be edited to accept the new code hash. The specification now includes
an appended durability clarification; its original188-line copy/hash and the
immutable61426760 baseline are preserved.

```bash
bash scripts/predictor_factorial.sh plan --pool-root FROZEN_POOLS --extensions \
  --execution-profile opt-predictor-factorial-execution-opt-v1 \
  --execution-options measured_options.json \
  --output-dir outputs/opt_predictor_factorial_v1/NEW_RUN_ID
```

The options JSON contains `execution` and `space_policy` objects. Explicit
execution fields are `cache_backend` (`device` or `mmap`), `bank_backend`
(`device` or `buffer`), and measured positive `train_workspace_bound_bytes` /
`eval_workspace_bound_bytes` for GPU allocation. Plan adds fixed micro128,
native FP16 storage, both reuse flags, unique gpu-runner owner, authoritative
model/tokenizer/pool hashes and the frozen policy hash. The profile never
changes effective512,4096 successful updates, FP32, stable argsort,32 full
validations or any original logging field. Micro64/512 examples from the
unoptimized entry above do **not** apply to this profile.

Device data lives only while the LM is unloaded and for one layer's train/valid
pair. Allocation checks both22GiB and2GiB physical-device headroom using the
measured workspace allowance. A failed allocation/capacity check releases only
reconstructible device copies; selecting mmap requires an explicit new execution
identity and recorded reason, not a silent CPU training fallback. The mmap window
is shared across train/valid: at most8 shard pairs/16 FP16 array mappings and
128MiB mapped payload. Every returned micro is an independent FP32 copy;
metadata/subset views are read-only, source fstat/path bindings are checked and
changed/replaced/truncated data is rejected. No complete FP32 layer/labels/weights
is materialized. Per-validation execution metadata reports the actual detached
x/a/labels/weights/oracle bytes; this is not allocator peak or GPU calibration.

The real FP32 bank caches weights once per config/k/kind/product/code/pool session;
`buffer` explicitly keeps CPU FP32 predictors and one device buffer. Both preserve
online current-layer features, input dtype and two-linear layout. RNG is saved /
restored around construction; the approved legacy unused eval initializer draw
is not re-enacted. Product/status/source bindings are checked during reuse and all
product hashes/code are checked at job exit. Only current-block CPU metric terms
are reused; all raw rows, original FP32→FP64 arithmetic and block flushes remain.

`space_policy` must supply measured positive `B_final_upper`, `A_peak_bound`,
`R_peak_bound`, `inode_headroom`, and transaction bounds for `metadata`,
`collect_shard`, `checkpoint`, `finalization`, `eval_block`, `prune`. Each bound
contains `bytes_max`, `inodes_max`, `failure_F`, `orphan_O`, `metadata_M`; these
must include internal staging/directories/logs and possible failure/orphan growth,
not just tensor lengths. Plan freezes registered roots (new run plus operational
GPU-lock files) and owner. Production caps are fixed F256GiB/O64GiB/M128GiB and
E64GiB; test-only tiny policies cannot run formal training/evaluation. Diagnostics
outside the480 formal IDs must be explicitly registered by config hash when using
a real resource owner. Bounds/options are inputs for independent calibration and
review, **not** self-certified passes.

The controller uses physical(dev,ino)/st_blocks accounting, full census at
startup/resume/config/layer/eval boundaries, incremental known-file transactions,
exclusive owner lock, pre-reserved composite writes and≤0.5s free/inode monitoring.
Its complete-payload/failure/orphan/log headroom formula is the contract's original
H expression, not a lowered preflight threshold. Nested writes inherit one
reservation. Registered payload writers also bound new file extents before each
write (including temporary files that later replace an old slot), rather than
checking only net size after rename. Actual S/A/R allocations are checked against
the frozen full-product/raw/recovery bounds. Unique profile JSON temporaries keep
failed metadata; known binary magic is not reclassified as metadata merely by a
JSON suffix. Unexpected objects are charged conservatively, cap/bound violations
pause the whole campaign, and no failure payload is deleted or compressed.

A safe boundary returns `resource_paused` (`space_status=space_paused`) and retains
full state. The pause record is prepared before the atomic resume pointer; its
`pending_reference` and `pause_commit_phase=prepared_before_pointer` are intent,
not a false durability acknowledgement. The **confirmed pointer** contains the
pause's successful/durable step; returned status acknowledges it only after
fsync. Crash recovery reconciles the record against the visible pointer/hash.
Only dedicated operational spare may be shrunk for one emergency attempt;
ordinary writes never consume E. Reserve consumption or I/O uncertainty requires
external review/replenishment and explicit resume, not another optimizer update.

New pointer commits retain prior pointer bytes/hash and prepared evidence.
Rename-before-fsync EIO is `commit_durability_unknown`, nonzero, never an assertion
that names rolled back or the new step completed. Both candidate payloads are
preserved, then an independent approval binding intent/code/policy is required
before resume. Commit-preparation failures cannot silently overwrite a newer
uncommitted inactive slot: its bytes are retained before slot reuse. Normal
confirmed old operational slots retain the original two-slot lifecycle.

Optimized `execute` additionally requires admission bound to the new
`execution_profile_id`, `execution_hash`, `policy_hash`, plus actual
`evidence.{verification,review,calibration}.{path,sha256}`. `--resource-review`
supplies independent I/O/reserve-replenishment approval; `--resume-review` supplies
pointer-uncertainty approval. Neither option changes scientific config or erases
an incident. CPU tests use tiny real preallocation/injected faults, never a full
host disk or an64GiB allocation per unit test. Actual reserve extents/workspace
peaks and production throughput remain the unique GPU runner's later validation.

## experiment-v1: supervised batches, unchanged scientific protocol

The user-approved [recovery revision](<../../discussion/opt_predictor_factorial_optimization.md#8-用户批准的-experiment-first-恢复修订2026-11-04>) adds
`opt-predictor-factorial-experiment-v1`. It retains O1–O3 and scientific checks,
but does not instantiate SpaceController or require its ledger, reserve, or legacy
admission JSON. This does **not** turn any old FAIL into PASS. Old runs and caches
cannot be relabeled with a new code/profile identity. Verified frozen token pools
may be reused read-only; new feature caches must be collected under the new code.

Options contain `execution` only, with explicit `cache_backend`, `bank_backend`,
measured positive `train_workspace_bound_bytes`, `eval_workspace_bound_bytes`,
and `disk_floor_bytes` (at least 107374182400 = 100GiB). Allocation safety remains
22GiB GPU / 27GiB process-tree RSS. A capacity error stops; no implicit backend,
microbatch, dtype or CUDA-to-CPU fallback occurs.

```bash
bash scripts/predictor_factorial.sh plan --extensions \
  --pool-root FROZEN_POOLS --execution-profile opt-predictor-factorial-experiment-v1 \
  --execution-options measured_options.json \
  --output-dir outputs/opt_predictor_factorial_v1/NEW_RUN_ID
# Only after the measured budget and batch have been approved by the user:
FACTORIAL_GPU_OWNER=gpu-runner bash scripts/predictor_factorial.sh execute \
  --run-dir outputs/opt_predictor_factorial_v1/NEW_RUN_ID \
  --config-ids ID_A ID_B ID_C ID_D --budget-report batch_budget.json \
  --confirm-execute --microbatch 128
```

The plan always contains 480 configurations. `--config-ids` rejects unknown or
duplicate IDs and selects a batch without changing configs, IDs, expected counts,
or unselected pending rows. A completed batch normally leaves the campaign `partial`.
The caller setting `FACTORIAL_GPU_OWNER=gpu-runner` is the sole operator, not a
requirement to recreate an AgentTeams member. The same canonical kernel flock is used.

The budget JSON has current `code_hash`, `execution_hash`, exact selected
`config_ids`, positive `expected_seconds`, `peak_additional_bytes`,
`required_free_inodes`, and `evidence: [{path, sha256}, ...]` referencing actual
calibration/review results. It is **not** a fabricated independent pass or a
long-run authorization. `--confirm-execute` is the operator's explicit confirmation
after user approval; this recovery implementation itself does not grant that
approval. A `diagnostic_only` budget cannot run formal configs.

Before a batch and at collection shards, training validation/save/finalization,
and evaluation blocks, check actual free space against the next write plus the
floor. Retain the latest confirmed checkpoint if stopping before a write; there
is no promise to save an uncommitted in-memory update after ENOSPC. Checks reduce
risk, not a guarantee against unrelated external disk writers. Use one supervised
operator, fixed inputs, and no concurrent edits or mutation of campaign files.

All OOM, I/O, identity and nonfinite failures stop execution; there is no automatic
retry or status failed→pending conversion. Ordinary `--resume` permits only
identity-consistent normal interruptions. Failed/unknown durability states require
manual diagnosis and a separately agreed new attempt, not an unlock flag.
Interrupted evaluation attempts remain separate and are fully recomputed in a
new directory. Revalidation errors leave the run failed even if old completed
scientific files still exist. The legacy recovery defect remains a legacy failure,
not a claim of repaired old behavior. Undefined validation retains last/null;
it does not repeatedly retrain the layer or fabricate best.

Raw-cache pruning verifies completed references and also protects started,
incomplete configurations outside the selected batch. Not-yet-started jobs may
rebuild identical caches later. Best/last, unique recovery state, manifests and
failure evidence are never deleted by batch selection.

## Verification (CPU only)

```bash
CUDA_VISIBLE_DEVICES='' uv run python -m unittest discover -s tests -p 'test_*.py'
uv run python experiments/predictor/train_predictor.py --help
uv run python experiments/predictor/collect_data.py --help
uv run python experiments/predictor/eval_predictor.py --help
```
