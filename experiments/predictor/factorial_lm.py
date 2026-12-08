"""OPT-only versioned collection and true online sparse rollout via hooks."""
from __future__ import annotations

import gc
import errno
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from experiments.predictor.factorial_core import (
    MODEL_SPECS, aggregate_blocks, atomic_json, block_metrics, code_fingerprint,
    configure, digest, file_hash, finite, mechanism, mechanism_summary, model_fingerprint,
    read_json, require_version, stable_topk, versioned, write_jsonl,
)
from experiments.predictor.factorial_data import load_pool, write_layer_shard
from experiments.predictor.models import build_predictor
from experiments.predictor.factorial_space import SpacePaused, budget_open, current, operation
from experiments.predictor.factorial_execution import check_resources, experiment_mode


def load_opt(model_path, model_id, device):
    from transformers import AutoConfig
    from models.opt.modeling_opt import OPTForCausalLM
    device = configure(device)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if config.model_type != "opt" or getattr(config, "activation_function", None) != "relu":
        raise ValueError("Factorial v1 requires OPT/ReLU")
    if (config.num_hidden_layers, config.hidden_size, config.ffn_dim) != MODEL_SPECS[model_id]:
        raise ValueError("Local model layer/dimension mismatch")
    # Specify dtype at construction; never create a full float32 6.7B copy.
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    from experiments.predictor.factorial_execution import assert_no_device_cache, register_lm
    assert_no_device_cache()
    model = OPTForCausalLM.from_pretrained(model_path, local_files_only=True,
        torch_dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
    return register_lm(model)


@torch.no_grad()
def full_retention_check(model, tokens, rank=1000):
    """Runner calibration: execute real predictor and oracle hooks at k=1."""
    class Bank:
        def __init__(self):
            self.predictor = build_predictor(model.config.hidden_size, model.config.ffn_dim, rank).float().to(next(model.parameters()).device).eval()
            self.called = set()

        def predict(self, layer, features, source):
            self.called.add(layer)
            return stable_topk(self.predictor(features.float()), 1.)

    bank = Bank()
    layers = list(range(len(model.model.decoder.layers)))
    results = []
    for block in tokens:
        ids = block[None].to(next(model.parameters()).device)
        dense = model(input_ids=ids, use_cache=False).logits[0].detach().cpu()
        repeat = model(input_ids=ids, use_cache=False).logits[0].detach().cpu()
        if not torch.equal(dense, repeat):
            raise ValueError("Dense determinism exact check failed")
        with OPTHooks(model, layers, "record", 1., bank=bank) as recorder:
            recorded = model(input_ids=ids, use_cache=False).logits[0].detach().cpu()
        if not torch.equal(dense, recorded):
            raise ValueError("Dense recording hook changed output")
        for mode in ("oracle", "predictor"):
            with OPTHooks(model, layers, mode, 1., bank=bank, masks=recorder.oracle):
                logits = model(input_ids=ids, use_cache=False).logits[0].detach().cpu()
            stats = block_metrics(dense, logits, block)
            if not torch.equal(dense, logits):
                raise ValueError(f"{mode} full-retention exact check failed; no automatic tolerance")
            results.append({"path": mode, **stats})
    if bank.called != set(layers):
        raise ValueError("Full-retention predictor hooks were not executed")
    return versioned(mode="exact", passed=True, blocks=len(tokens), layers=layers, metrics=results)


class CheckpointBank:
    """One layer on the accelerator at a time; checkpoints mmap on CPU."""
    def __init__(self, folders, kind, config, fingerprint, execution=None, device="cpu", pool_hashes=None, eval_pool_hash=None):
        self.paths = {}
        self.execution = execution
        self.eval_pool_hash = eval_pool_hash
        self._predictors = {}
        self._bindings = []
        self._buffer = None
        self._sources = {}
        self._closed = False
        self.checksums = {}
        self._status_identities = {}
        self.config = config
        self.fingerprint = fingerprint
        self.kind = kind
        for layer in config["layers"]:
            folder = Path(folders) / f"layer_{layer}"
            if execution is not None:
                from experiments.predictor.factorial_execution import FileBinding
                binding=FileBinding(folder/"status.json")
                try:
                    status=read_json(folder/"status.json");binding.check()
                    self._status_identities[layer]=binding.identity
                finally:binding.close()
            else:status = read_json(folder / "status.json")
            path = folder / f"{kind}.pt"
            if (status["status"] != "completed" or path.name not in status.get("products",{})
                or execution is None and file_hash(path) != status["products"][path.name]):
                raise ValueError("Missing/incomplete/corrupt predictor layer")
            self.paths[layer] = path
            self.checksums[layer] = status["products"][path.name]
        if execution is not None:
            self._initialize_cache(device, pool_hashes)

    def _initialize_cache(self, device, pool_hashes):
        from experiments.predictor.factorial_execution import FileBinding, assert_no_device_cache, device_capacity, enabled, execution_device
        from experiments.predictor.factorial_core import rng_state, restore_rng
        enabled(self.execution)
        assert_no_device_cache()
        if not pool_hashes:
            raise ValueError("Authoritative train/valid pool identities required by optimized bank")
        if not self.config.get("diagnostic",False) and self.eval_pool_hash not in pool_hashes.values():
            raise ValueError("Actual evaluation pool must be part of the bank session key")
        self._code_hash = code_fingerprint()
        self._device = execution_device(device)
        self._backend = self.execution["bank_backend"]
        self._config_hash = digest(self.config)
        self._execution_hash = digest(self.execution)
        self._public_identity = digest(dict(kind=self.kind,fingerprint=self.fingerprint,eval_pool=self.eval_pool_hash,
            paths={str(k):str(v) for k,v in self.paths.items()},products=self.checksums))
        self.session_key = digest(dict(config=self.config, kind=self.kind, execution=self.execution,
            products=self.checksums,pools=pool_hashes,eval_pool_hash=self.eval_pool_hash,
            dtype="float32",device=str(self._device),code_hash=self._code_hash))
        state_rng = rng_state()
        try:
            total = len(self.paths)*4*self.config["rank"]*(self.config["input_dim"]+self.config["output_dim"])
            device_capacity(self._device, total if self._backend == "device" else total//len(self.paths),
                            self.execution.get("eval_workspace_bound_bytes"))
            for layer, path in self.paths.items():
                binding = FileBinding(path, self.checksums[layer])
                self._bindings.append(binding)
                self._bindings.append(FileBinding(path.parent / "status.json"))
                if self._bindings[-1].identity!=self._status_identities[layer]:
                    raise ValueError("Predictor status changed during bank construction")
                state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
                require_version(state)
                if (state["config"] != self.config or state["identity"]["config"] != self.config
                    or state["layer"] != layer or state["model_hash"] != self.fingerprint["model_hash"]
                    or state["tokenizer_hash"] != self.fingerprint["tokenizer_hash"]
                    or state["identity"]["code_hash"] != self._code_hash
                    or state["identity"].get("execution") != self.execution
                    or (state["input_dim"],state["output_dim"],state["rank"]) !=
                       (self.config["input_dim"],self.config["output_dim"],self.config["rank"])):
                    raise ValueError("Predictor execution/config/model identity mismatch")
                if (state.get("selection_status")!="completed" or state.get("selection_source")!="independent_valid"
                    or self.kind=="best" and state["step"]!=state.get("best_step")
                    or self.kind=="last" and (state["step"]!=self.config["max_steps"] or any(name not in state for name in ("optimizer","sampler","rng")))):
                    raise ValueError("Predictor best/last checkpoint-kind identity mismatch")
                for pool in ("train", "valid"):
                    key = self.config["corpus"]+"/"+pool
                    if state["identity"].get(pool+"_pool_hash") != pool_hashes[key]:
                        raise ValueError("Predictor source pool identity mismatch")
                expected_weights={"net.0.weight":(state["rank"],state["input_dim"]),
                                  "net.1.weight":(state["output_dim"],state["rank"])}
                if set(state["state_dict"])!=set(expected_weights):raise ValueError("Predictor parameter layout mismatch")
                for name,shape in expected_weights.items():
                    tensor=state["state_dict"][name]
                    if tensor.dtype!=torch.float32 or tuple(tensor.shape)!=shape:
                        raise ValueError("Predictor must contain original FP32 parameter tensors")
                    finite(tensor,"cached predictor parameter")
                self._sources[layer] = state["feature_source"]
                target = self._device if self._backend == "device" else torch.device("cpu")
                predictor = build_predictor(state["input_dim"],state["output_dim"],state["rank"]).float().to(target)
                predictor.load_state_dict(state["state_dict"])
                predictor.requires_grad_(False).eval()
                self._predictors[layer] = predictor
                binding.check()
            from experiments.predictor.factorial_core import code_paths
            for path in code_paths(): self._bindings.append(FileBinding(path))
            if self._backend == "buffer":
                self._buffer = build_predictor(self.config["input_dim"],self.config["output_dim"],self.config["rank"]).float().to(self._device)
                self._buffer.requires_grad_(False).eval()
        except BaseException:
            self.close()
            raise
        finally:
            # The waived legacy eval initializer side effect is not re-enacted.
            restore_rng(state_rng)

    def check(self, full=False, layer=None):
        if self._closed:
            raise ValueError("Closed predictor bank")
        if (digest(self.config) != self._config_hash or digest(self.execution) != self._execution_hash
            or digest(dict(kind=self.kind,fingerprint=self.fingerprint,eval_pool=self.eval_pool_hash,
                paths={str(k):str(v) for k,v in self.paths.items()},products=self.checksums))!=self._public_identity):
            raise ValueError("Mutated bank configuration/product/kind identity")
        bindings = self._bindings if layer is None else self._bindings[2*list(self.paths).index(layer):2*list(self.paths).index(layer)+2]
        for binding in bindings:
            binding.check()
        if full:
            if code_fingerprint() != self._code_hash:
                raise ValueError("Changed bank code identity")
            for layer, path in self.paths.items():
                if file_hash(path) != self.checksums[layer]:
                    raise ValueError("Changed bank product checksum")

    def close(self):
        self._predictors.clear()
        self._buffer = None
        for binding in self._bindings: binding.close()
        self._bindings.clear()
        self._closed = True

    def predict(self, layer, features, feature_source):
        if self.execution is not None:
            self.check(layer=layer)
            if feature_source != self._sources[layer] or features.device != self._device:
                raise ValueError("Predictor feature source/device mismatch")
            predictor = self._predictors[layer]
            if self._backend == "buffer":
                self._buffer.load_state_dict(predictor.state_dict())
                predictor = self._buffer
            with torch.no_grad():
                logits = predictor(features.float())
                finite(logits, "online predictor logits")
                return stable_topk(logits, self.config["k"])
        state = torch.load(self.paths[layer], map_location="cpu", mmap=True, weights_only=False)
        require_version(state)
        if state["config"] != self.config or state["layer"] != layer:
            raise ValueError("Predictor configuration mismatch")
        if state["model_hash"] != self.fingerprint["model_hash"] or state["tokenizer_hash"] != self.fingerprint["tokenizer_hash"]:
            raise ValueError("Predictor model/tokenizer mismatch")
        if state["identity"]["code_hash"] != code_fingerprint() or state["feature_source"] != feature_source:
            raise ValueError("Predictor code/feature mismatch")
        predictor = build_predictor(state["input_dim"], state["output_dim"], state["rank"]).to(features.device)
        predictor.load_state_dict(state["state_dict"])
        predictor.eval()
        with torch.no_grad():
            logits = predictor(features.float())
            finite(logits, "online predictor logits")
            mask = stable_topk(logits, self.config["k"])
        del predictor, state, logits
        return mask


class OPTHooks:
    """Current sparse-path features are consumed before that layer's fc2.

    Modes: collect a single layer, record dense oracle/teacher metrics, apply
    static dense oracle, or predict online. Masks act on fc2 input (post-ReLU).
    """
    def __init__(self, model, layers, mode, k=.3, bank=None, masks=None):
        self.model, self.layers, self.mode, self.k = model, list(layers), mode, k
        self.bank, self.static = bank, masks
        self.handles = []
        self.features, self.importance, self.oracle, self.pred, self.stats = {}, {}, {}, {}, {}
        self.executed = set()

    def feature_source(self):
        return "final_layer_norm_input" if self.model.config.do_layer_norm_before else "fc1_input"

    def __enter__(self):
        layers = self.model.model.decoder.layers
        if not self.layers or any(i < 0 or i >= len(layers) for i in self.layers):
            raise ValueError("Invalid/missing layer range")
        for i in self.layers:
            layer = layers[i]
            if self.mode in {"collect", "record", "predictor"}:
                module = layer.final_layer_norm if self.model.config.do_layer_norm_before else layer.fc1
                self.handles.append(module.register_forward_pre_hook(self.feature_hook(i)))
            if self.mode in {"collect", "record"}:
                self.handles.append(layer.fc1.register_forward_hook(self.importance_hook(i)))
            if self.mode in {"oracle", "predictor"}:
                self.handles.append(layer.fc2.register_forward_pre_hook(self.apply_hook(i)))
        return self

    def feature_hook(self, i):
        def hook(module, inputs):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            finite(x, "LM feature")
            if self.mode == "collect":
                self.features[i] = x.float().cpu()
            else:
                # This call executes INSIDE the current forward, not on a dense replay cache.
                self.pred[i] = self.bank.predict(i, x, self.feature_source())
        return hook

    def importance_hook(self, i):
        def hook(module, inputs, output):
            a = output.detach().float().relu().reshape(-1, output.shape[-1])
            finite(a, "LM importance")
            if self.mode == "collect":
                self.importance[i] = a.cpu()
            else:
                oracle=stable_topk(a,self.k)
                self.oracle[i] = oracle.cpu()
                if getattr(self.bank,"execution",None) is not None:
                    self.stats[i] = mechanism(a,self.pred.pop(i),self.k,oracle=oracle)
                else:
                    self.stats[i] = mechanism(a,self.pred.pop(i),self.k)
            self.executed.add(i)
        return hook

    def apply_hook(self, i):
        def hook(module, inputs):
            x = inputs[0]
            mask = self.static[i].to(x.device) if self.mode == "oracle" else self.pred.pop(i)
            expected = max(1, round(x.shape[-1] * self.k))
            if mask.shape != (x.numel() // x.shape[-1], x.shape[-1]) or not (mask.sum(-1) == expected).all():
                raise ValueError("Mask count/shape mismatch")
            self.executed.add(i)
            return (x * mask.reshape_as(x).to(x.dtype), *inputs[1:])
        return hook

    def __exit__(self, typ, exc, tb):
        for handle in self.handles:
            handle.remove()
        if typ is None and self.executed != set(self.layers):
            raise ValueError("Missing executed MLP hooks")
        return False


@torch.no_grad()
def collect_layer(model, pool_dir, output, layer, fingerprint, execution=None):
    tokens, pool = load_pool(pool_dir)
    if pool["tokenizer_hash"] != fingerprint["tokenizer_hash"]:
        raise ValueError("Pool/model tokenizer mismatch")
    output = Path(output)
    identity = versioned(pool_hash=pool["pool_hash"], layer=layer, model_hash=fingerprint["model_hash"],
                         tokenizer_hash=fingerprint["tokenizer_hash"], code_hash=code_fingerprint(),
                         lm_dtype=str(next(model.parameters()).dtype),lm_device=next(model.parameters()).device.type)
    if execution is not None:
        from experiments.predictor.factorial_execution import enabled
        enabled(execution)
        identity["execution"]=execution
    status_path = output / "status.json"
    reconstruct_hash = None
    if output.exists():
        status = read_json(status_path) if status_path.exists() else {}
        if status.get("identity") == identity and status.get("status") == "completed":
            from experiments.predictor.factorial_data import LayerShards
            LayerShards(output)
            return status
        if status.get("identity") == identity and status.get("status") == "pruned":
            old_manifest = read_json(output / "layer_manifest.json")
            reconstruct_hash = status["manifest_hash"]
            # A crash during cleanup can leave verified raw files behind.
            leftovers = []
            for shard in old_manifest["shards"]:
                for kind in ("features", "importance"):
                    info = shard[kind]
                    path = (output / info["file"]).resolve()
                    if path.parent != output.resolve() or path.suffix != ".npy":
                        raise ValueError("Unsafe cache reconstruction path")
                    if path.exists():
                        if file_hash(path) != info["sha256"]:
                            raise ValueError("Partially pruned cache changed")
                        leftovers.append(path)
            with operation("prune",leftovers):
                for path in leftovers: path.unlink()
        elif status.get("identity") == identity and (status.get("status") == "resource_paused" or
                experiment_mode(execution) and status.get("status") == "interrupted"):
            import uuid
            destination=output.with_name(output.name+"."+status["status"]+"."+uuid.uuid4().hex)
            with operation("collect_shard",[output,destination],recursive=True):
                output.rename(destination)
        elif status.get("identity") == identity and status.get("status") == "oom":
            failed = sorted(output.parent.glob(output.name + ".failed_attempt_*"))
            if len(failed) >= 2:
                raise RuntimeError("Cache exhausted initial attempt + two resource retries")
            destination = output.with_name(output.name + f".failed_attempt_{len(failed) + 1}")
            if destination.exists() or destination.parent.resolve() != output.parent.resolve():
                raise FileExistsError("Unsafe cache retry destination")
            with operation("collect_shard",[output,destination],recursive=True):
                output.rename(destination)  # Preserve failed evidence; never overwrite it.
        else:
            raise FileExistsError("Cache attempt exists; retain it and use a new cache attempt directory")
    with operation("metadata",[output],recursive=True):
        output.mkdir(parents=True, exist_ok=reconstruct_hash is not None)
    atomic_json(status_path, versioned(status="running", identity=identity, reconstruct_hash=reconstruct_hash))
    shards = []
    try:
        for index, block in enumerate(tokens):
            check_resources(execution, output, pool["seq_len"]*(model.config.hidden_size+model.config.ffn_dim)*2+1024**2)
            with OPTHooks(model, [layer], "collect") as hooks:
                logits = model(input_ids=block[None].to(next(model.parameters()).device), use_cache=False).logits
                finite(logits, "collection logits")
                del logits
            shards.append(write_layer_shard(output, hooks.features[layer], hooks.importance[layer],
                [pool["blocks"][index]], pool["seq_len"], index * pool["seq_len"], index))
        manifest = versioned(**{k: v for k, v in identity.items() if k not in {"schema_version", "protocol_id"}},
            input_dim=model.config.hidden_size, output_dim=model.config.ffn_dim, seq_len=pool["seq_len"],
            feature_source=hooks.feature_source(), importance_source="float32_relu_fc1_output",
            do_layer_norm_before=model.config.do_layer_norm_before, storage_dtype="float16",
            pool_manifest=pool, shards=shards, importance_underflows=sum(s["importance_underflows"] for s in shards))
        manifest["manifest_hash"] = digest(manifest)
        if reconstruct_hash is not None:
            if manifest["manifest_hash"] != reconstruct_hash:
                raise ValueError("Reconstructed cache differs from retained provenance/fingerprints")
        else:
            atomic_json(output / "layer_manifest.json", manifest)
        result = versioned(status="completed", identity=identity, manifest_hash=manifest["manifest_hash"])
        atomic_json(status_path, result)
        return result
    except BaseException as error:
        if current() is not None and (isinstance(error,SpacePaused) or isinstance(error,OSError) and error.errno in {errno.ENOSPC,errno.EIO}):
            from experiments.predictor.factorial_space import pause_output
            pause_output(status_path,error,identity=identity)
        atomic_json(status_path, versioned(status=("interrupted" if experiment_mode(execution) and isinstance(error,KeyboardInterrupt)
            else "oom" if isinstance(error, torch.OutOfMemoryError) else "failed"),
            identity=identity, error=f"{type(error).__name__}: {error}"))
        raise


@contextmanager
def evaluation_files(output, optimized):
    with ExitStack() as stack:
        with operation("metadata",[output],recursive=True):
            bf=stack.enter_context(budget_open(output/"eval_blocks.jsonl","xb",buffering=0 if optimized else -1))
            lf=stack.enter_context(budget_open(output/"layer_metrics.jsonl","xb",buffering=0 if optimized else -1))
        yield bf,lf


@torch.no_grad()
def evaluate_config(model, pool_dir, predictors, output, config, kind, fingerprint, correctness=False,
                    *, execution=None, pool_hashes=None):
    tokens, pool = load_pool(pool_dir)
    if pool["pool"] != "eval" and not correctness:
        raise ValueError("Final evaluation requires frozen eval pool")
    if pool["tokenizer_hash"] != fingerprint["tokenizer_hash"]:
        raise ValueError("Evaluation tokenizer mismatch")
    if not config.get("diagnostic", False) and not correctness and (len(tokens), pool["seq_len"]) != (512, 256):
        raise ValueError("Formal evaluation requires 512x256 blocks")
    if config["layers"] != list(range(len(model.model.decoder.layers))):
        raise ValueError("Full-layer evaluation required")
    output = Path(output)
    optimized = execution is not None
    if optimized:
        from experiments.predictor.factorial_execution import enabled
        enabled(execution)
        if not pool_hashes or pool_hashes.get(pool["corpus"]+"/"+pool["pool"]) != pool["pool_hash"]:
            raise ValueError("Evaluation source pool binding mismatch")
        if not config.get("diagnostic",False) and not experiment_mode(execution) and (current() is None or current().testing):
            raise ValueError("Optimized formal eval requires campaign resource owner")
    bank = CheckpointBank(predictors, kind, config, fingerprint, execution=execution,
                          device=next(model.parameters()).device,pool_hashes=pool_hashes,eval_pool_hash=pool["pool_hash"])
    identity = versioned(config_id=config["config_id"], config_hash=digest(config), checkpoint_kind=kind,
        pool_hash=pool["pool_hash"], model_hash=fingerprint["model_hash"], code_hash=code_fingerprint(),
        checkpoints={str(i): bank.checksums[i] if optimized else file_hash(p) for i,p in bank.paths.items()}, correctness=correctness)
    if optimized:
        identity.update(execution=execution, bank_session_key=bank.session_key,
                        legacy_unused_eval_initializer_rng_not_replayed=True)
    if output.exists():
        status = read_json(output / "status.json")
        if status["identity"] == identity and status["status"] in {"completed", "coverage_undefined"}:
            for name, sha in status["products"].items():
                if file_hash(output / name) != sha:
                    raise ValueError("Evaluation product fingerprint mismatch")
            if optimized: bank.check(full=True)
            result=read_json(output/"summary.json")
            bank.close()
            return result
        bank.close()
        raise FileExistsError("Evaluation history exists; use a new attempt directory")
    with operation("metadata", [output], recursive=True):
        output.mkdir(parents=True)
    atomic_json(output / "status.json", versioned(status="running", identity=identity))
    blocks, layer_rows = [], []
    last_flushed=-1
    try:
        # JSONL flushed per block: failed attempts still retain completed raw evidence.
        with evaluation_files(output,optimized) as (bf,lf):
            from experiments.predictor.factorial_core import canonical
            for index, block in enumerate(tokens):
                check_resources(execution, output, 1024**2)
                with operation("eval_block", [output], recursive=True):
                    if optimized: bank.check()
                    ids = block[None].to(next(model.parameters()).device)
                    with OPTHooks(model, config["layers"], "record", config["k"], bank=bank) as recorder:
                        dense = model(input_ids=ids, use_cache=False).logits[0].detach().cpu()
                    if optimized:
                        from experiments.predictor.factorial_execution import BlockMetrics
                        block_workspace=BlockMetrics(dense,block)
                    if correctness:
                        repeat = model(input_ids=ids, use_cache=False).logits[0].detach().cpu()
                        if not torch.equal(dense, repeat):
                            raise ValueError("Dense determinism exact check failed")
                    for path in ("oracle", "predictor"):
                        with OPTHooks(model, config["layers"], path, config["k"], bank=bank, masks=recorder.oracle):
                            sparse = model(input_ids=ids, use_cache=False).logits[0].detach().cpu()
                        stats = block_workspace.compare(sparse) if optimized else block_metrics(dense,sparse,block)
                        if correctness and config["k"] == 1 and not torch.equal(dense, sparse):
                            raise ValueError("Full-retention exact check failed; tolerance requires independent approval")
                        base = versioned(config_id=config["config_id"], checkpoint_kind=kind, eval_domain=pool["corpus"],
                            block_id=pool["blocks"][index]["block_id"], source_cluster=pool["blocks"][index]["source_cluster"])
                        row = {**base, "path": path, **stats}
                        blocks.append(row)
                        bf.write(canonical(row) + b"\n")
                        del sparse
                    dense_stats=block_workspace.identity() if optimized else block_metrics(dense,dense,block)
                    dense_row = {**base, "path": "dense", **dense_stats}
                    blocks.append(dense_row)
                    bf.write(canonical(dense_row) + b"\n")
                    for layer, stats in recorder.stats.items():
                        row = {**base, "layer": layer, "K": max(1, round(model.config.ffn_dim * config["k"])),
                               "feature_path": "dense_teacher_forced", **stats,
                               "zero_oracle_sequences": int(stats["I_oracle"] == 0),
                               "zero_all_sequences": int(stats["I_all"] == 0)}
                        layer_rows.append(row)
                        lf.write(canonical(row) + b"\n")
                    if optimized:
                        bank.check()
                        del block_workspace
                    bf.flush()
                    lf.flush()
                    last_flushed=index
        summaries = {path: aggregate_blocks([r for r in blocks if r["path"] == path]) for path in ("dense", "oracle", "predictor")}
        layers = {str(i): mechanism_summary([r for r in layer_rows if r["layer"] == i]) for i in config["layers"]}
        values = [r["coverage_recall"] for r in layers.values() if r["coverage_recall"] is not None]
        if optimized: bank.check(full=True)
        completion_status = "completed" if len(values) == len(config["layers"]) else "coverage_undefined"
        summary = versioned(identity=identity, status=completion_status, paths=summaries, layers=layers,
            macro_coverage_recall=sum(values) / len(values) if values else None, valid_layers=len(values),
            expected_layers=len(config["layers"]),
            micro_coverage_recall=mechanism_summary(layer_rows)["coverage_recall"],
            coverage_undefined=len(values) != len(config["layers"]), exact_correctness=correctness)
        atomic_json(output / "summary.json", summary)
        products = {name: file_hash(output / name) for name in ["summary.json", "eval_blocks.jsonl", "layer_metrics.jsonl"]}
        atomic_json(output / "status.json", versioned(status=completion_status, identity=identity, products=products))
        return summary
    except BaseException as error:
        owner=current() if optimized else None
        if owner is not None and (isinstance(error,SpacePaused) or isinstance(error,OSError) and error.errno in {errno.ENOSPC,errno.EIO}):
            owner.request_stop(str(error))
            value=versioned(status="resource_paused",space_status="space_paused",identity=identity,
                error=str(error),last_flushed_block=last_flushed,
                evaluation_complete=False)
            def paused_metadata():
                atomic_json(output/"status.json",value)
                fd=os.open(output,os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(fd)
                finally:os.close(fd)
            if isinstance(error,OSError) and error.errno==errno.ENOSPC:
                owner.emergency_submit(paused_metadata,last_successful_step=None,last_durable_step=None)
            elif isinstance(error,OSError) and error.errno==errno.EIO:
                owner.record_fault("io_fault",str(error),None,None)
                raise
            else:
                with owner.pause_writes(): paused_metadata()
            raise SpacePaused("Evaluation resource-paused; raw failed attempt retained") from error
        atomic_json(output / "status.json", versioned(status=("interrupted" if experiment_mode(execution) and isinstance(error,KeyboardInterrupt)
            else "oom" if isinstance(error, torch.OutOfMemoryError) else "failed"),
            identity=identity, error=f"{type(error).__name__}: {error}"))
        raise
    finally:
        bank.close()
        gc.collect()
