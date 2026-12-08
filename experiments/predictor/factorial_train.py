"""Fixed-update training, train-only statistics, exact sampler/RNG resume."""
from __future__ import annotations

import copy
import errno
import os
import random
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.predictor.factorial_core import (
    METHODS, MODEL_SPECS, TokenSampler, atomic_json, code_fingerprint, configure, derive_seed,
    digest, file_hash, finite, labels, loss_parts, mechanism, mechanism_summary,
    nested_subset, read_json, restore_rng, rng_state, stable_topk, tensor_hash,
    versioned, weights, write_jsonl,
)
from experiments.predictor.factorial_data import LayerShards, audit_pools
from experiments.predictor.models import build_predictor
from experiments.predictor.factorial_space import SpacePaused, StorageFault, budget_open, current, guarded, operation
from experiments.predictor.factorial_execution import check_resources, experiment_mode


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def class_statistics(data, strategy, k, batch_size=128, device="cpu", reuse=False):
    positive, count, weight_sum = 0, 0, 0.
    minimum, maximum = 10., 1.
    histogram = [0] * 5
    for start in range(0, len(data), batch_size):
        _, a = data.fetch(range(start, min(start + batch_size, len(data))))
        a = a.to(device)
        if reuse:
            from experiments.predictor.factorial_execution import prepared_targets
            y, w, _ = prepared_targets(a, strategy, k)
        else:
            y = labels(a, strategy, k)
        positive += int(y.sum())
        count += y.numel()
        if not reuse:w = weights(a,k)
        weight_sum += float(w.double().sum())
        minimum, maximum = min(minimum, float(w.min())), max(maximum, float(w.max()))
        bucket = sum((w >= bound).long() for bound in (2, 4, 8, 10))
        for i in range(5):
            histogram[i] += int((bucket == i).sum())
    negative = count - positive
    return {"P": positive, "Q": negative, "pos_weight": min(100., negative / max(1, positive)),
            "degenerate": "no_positives" if positive == 0 else "no_negatives" if negative == 0 else None,
            "train_partition_weight_mean": weight_sum / count,
            "train_partition_weight_min": minimum, "train_partition_weight_max": maximum,
            "train_partition_weight_cap_fraction": histogram[-1] / count,
            "train_partition_weight_histogram": dict(zip(["[1,2)", "[2,4)", "[4,8)", "[8,10)", "{10}"], histogram))}


def effective_update(model, optimizer, data, indices, method, k, pos_weight, microbatch, device, reuse=False):
    """Use ONE effective-batch denominator, never mean(microbatch weighted means)."""
    if reuse:
        return reused_update(model, optimizer, data, indices, method, k, pos_weight, microbatch, device)
    denominator = 0.
    weighted = METHODS[method][1] == "importance_weighted_bce"
    if weighted:
        for start in range(0, len(indices), microbatch):
            _, a = data.fetch(indices[start:start + microbatch])
            denominator += float(weights(a.to(device), k).double().sum())
    else:
        denominator = len(indices) * data.meta["output_dim"]
    if denominator <= 0:
        raise ValueError("Empty effective batch")
    optimizer.zero_grad(set_to_none=True)
    numerator, plain, posbce, cap, weight_total, elements = 0., 0., 0., 0, 0., 0
    strategy = METHODS[method][0]
    for start in range(0, len(indices), microbatch):
        x, a = data.fetch(indices[start:start + microbatch])
        x, a = x.to(device), a.to(device)
        logits = model(x)
        num, _ = loss_parts(logits, a, method, k, pos_weight)
        loss = num / denominator
        finite(loss, "training loss")
        loss.backward()
        numerator += float(num.detach())
        with torch.no_grad():
            y = labels(a, strategy, k)
            plain += float(F.binary_cross_entropy_with_logits(logits, y, reduction="sum"))
            posbce += float(F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="sum"))
            w = weights(a, k)
            cap += int((w == 10).sum())
            weight_total += float(w.double().sum())
            elements += w.numel()
    for parameter in model.parameters():
        finite(parameter.grad, "gradient")
    optimizer.step()
    for parameter in model.parameters():
        finite(parameter, "updated parameter")
    return {"train_objective_loss": numerator / denominator, "train_loss": plain / elements,
            "train_posBCE": posbce / elements, "objective_numerator": numerator,
            "objective_denominator": denominator, "weight_mean": weight_total / elements,
            "weight_cap_fraction": cap / elements}


def reused_update(model, optimizer, data, indices, method, k, pos_weight, microbatch, device):
    from experiments.predictor.factorial_execution import prepared_targets
    if microbatch != 128 or len(indices) > 512:
        raise ValueError("execution-opt-v1 requires micro128 and at most effective512")
    strategy, loss_type = METHODS[method]
    weighted = loss_type == "importance_weighted_bce"
    prepared = []
    denominator = 0. if weighted else len(indices)*data.meta["output_dim"]
    for start in range(0, len(indices), microbatch):
        x, a = data.fetch(indices[start:start+microbatch])
        x, a = x.to(device), a.to(device)
        y, w, oracle = prepared_targets(a, strategy, k)
        if weighted:
            # Keep each original micro's FP64 sum -> Python float -> sequential add.
            denominator += float(w.double().sum())
        prepared.append((x, a, y, w, oracle))
    if denominator <= 0:
        raise ValueError("Empty effective batch")
    reused_update.last_detached_workspace=[{name:tensor.numel()*tensor.element_size()
        for name,tensor in zip(("x","importance","labels","weights","oracle"),micro)} for micro in prepared]
    optimizer.zero_grad(set_to_none=True)
    numerator = plain = posbce = weight_total = 0.
    cap = elements = 0
    for x, a, y, w, _ in prepared:
        logits = model(x)
        finite(logits, "logits")
        bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
        objective_weight = w if weighted else torch.ones_like(bce)
        num = (bce * objective_weight).sum()
        loss = num / denominator
        finite(loss, "training loss")
        loss.backward()
        numerator += float(num.detach())
        with torch.no_grad():
            plain += float(F.binary_cross_entropy_with_logits(logits, y, reduction="sum"))
            posbce += float(F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="sum"))
            cap += int((w == 10).sum())
            weight_total += float(w.double().sum())
            elements += w.numel()
    for parameter in model.parameters(): finite(parameter.grad, "gradient")
    optimizer.step()
    for parameter in model.parameters(): finite(parameter, "updated parameter")
    return {"train_objective_loss": numerator/denominator, "train_loss": plain/elements,
            "train_posBCE": posbce/elements, "objective_numerator": numerator,
            "objective_denominator": denominator, "weight_mean": weight_total/elements,
            "weight_cap_fraction": cap/elements}


@torch.no_grad()
def validate(model, data, method, k, pos_weight, microbatch, device, reuse=False):
    model.eval()
    rows = []
    numerator = denominator = plain = posbce = 0.
    for start in range(0, len(data), microbatch):
        x, a = data.fetch(range(start, min(start + microbatch, len(data))))
        x, a = x.to(device), a.to(device)
        logits = model(x)
        if reuse:
            from experiments.predictor.factorial_execution import prepared_targets
            y, importance_weight, oracle = prepared_targets(a, METHODS[method][0], k)
            w = importance_weight if METHODS[method][1] == "importance_weighted_bce" else torch.ones_like(a)
            d = w.double().sum()
        else:
            n, d = loss_parts(logits, a, method, k, pos_weight)
            y = labels(a, METHODS[method][0], k)
            w = weights(a, k) if METHODS[method][1] == "importance_weighted_bce" else torch.ones_like(a)
            oracle = None
        # BCE element values computed in float32; all validation accumulation is float64.
        b = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
        numerator += float((b.double() * w.double()).sum())
        denominator += float(d)
        plain += float(F.binary_cross_entropy_with_logits(logits, y, reduction="none").double().sum())
        posbce += float(b.double().sum())
        if reuse:
            rows.append(mechanism(a, stable_topk(logits, k), k, oracle=oracle))
        else:
            rows.append(mechanism(a, stable_topk(logits, k), k))
    metrics = mechanism_summary(rows)
    if metrics["coverage_recall"] is not None and metrics["coverage_recall"] > 1 + 1e-8:
        raise ValueError("Coverage exceeds oracle bound")
    return {**metrics, "valid_objective_loss": numerator / denominator,
            "valid_loss": plain / (len(data) * data.meta["output_dim"]),
            "valid_posBCE": posbce / (len(data) * data.meta["output_dim"])}


class CommitDurabilityUnknown(StorageFault):
    def __init__(self, evidence, reference):
        super().__init__("commit_durability_unknown: pointer rename visible but directory fsync not confirmed")
        self.evidence, self.reference = Path(evidence), reference


@guarded("checkpoint")
def commit_pointer(folder, reference):
    folder = Path(folder)
    pointer = folder/"resume.json"
    old = pointer.read_bytes() if pointer.exists() else b""
    evidence = folder/"pointer_commits"/uuid.uuid4().hex
    evidence.mkdir(parents=True,exist_ok=False)
    old_path=evidence/"old_pointer.json"
    with budget_open(old_path,"xb") as f:
        f.write(old);f.flush();os.fsync(f.fileno())
    atomic_json(evidence/"intent.json", versioned(old_pointer_sha256=file_hash(old_path),
        old_reference=read_json(pointer) if old else None, new_reference=reference,
        code_hash=code_fingerprint(), phase="prepared_before_rename"))
    fsync_directory(evidence)
    fsync_directory(evidence.parent)
    tmp=evidence/"new_pointer.json"
    with budget_open(tmp,"xb") as f:
        from experiments.predictor.factorial_core import canonical
        f.write(canonical(reference)+b"\n");f.flush();os.fsync(f.fileno())
    renamed=False
    try:
        os.replace(tmp,pointer)
        renamed=True
        fsync_directory(folder)
        owner=current()
        if owner is not None: owner.confirm_pointer(folder,reference)
    except BaseException as error:
        visible=False
        try: visible=pointer.exists() and read_json(pointer)==reference
        except BaseException: pass
        if renamed or visible:
            raise CommitDurabilityUnknown(evidence,reference) from error
        raise
    return reference


@guarded("checkpoint")
def save_resume(folder, state, *, commit=True):
    """Two operational slots: keep previous good state until pointer commits.

    These are mutable recovery slots, NOT historical result checkpoints. Final
    best/last products are exclusive-created and never overwritten.
    """
    pointer = folder / "resume.json"
    old = read_json(pointer) if pointer.exists() else None
    slot = 1 - old["slot"] if old else 0
    path = folder / f"recovery_slot_{slot}.pt"
    if state.get("identity", {}).get("execution") is not None:
        if path.exists() and old is not None:
            candidate=torch.load(path,map_location="cpu",mmap=True,weights_only=False)
            if candidate.get("identity")!=state["identity"]:
                raise ValueError("Inactive recovery identity changed; do not overwrite evidence")
            if candidate["step"]>=old["step"]:
                retained=folder/"recovery_failures"/uuid.uuid4().hex
                retained.mkdir(parents=True,exist_ok=False)
                os.link(path,retained/path.name)
                atomic_json(retained/"retention.json",versioned(reason="uncommitted_or_same_step_candidate_before_slot_reuse",
                    step=candidate["step"],sha256=file_hash(path),old_reference=old))
                fsync_directory(retained)
                fsync_directory(retained.parent)
                fsync_directory(folder)
            del candidate
        tmp = path.with_name(path.name+".tmp."+uuid.uuid4().hex)
    else:
        tmp = path.with_suffix(".pt.tmp")
    with budget_open(tmp,"xb" if state.get("identity",{}).get("execution") is not None else "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    # Read back before replacing the inactive slot.
    checked = torch.load(tmp, map_location="cpu", weights_only=False)
    if checked["step"] != state["step"] or checked["identity"] != state["identity"]:
        raise ValueError("Recovery write verification failed")
    del checked
    checksum = file_hash(tmp)
    os.replace(tmp, path)
    reference=versioned(slot=slot, file=path.name, sha256=checksum, step=state["step"])
    if commit:
        if state.get("identity", {}).get("execution") is not None:
            commit_pointer(folder,reference)
        else:
            atomic_json(pointer,reference)
    return reference


def load_resume(folder, identity):
    pointer = read_json(folder / "resume.json")
    path = folder / pointer["file"]
    if file_hash(path) != pointer["sha256"]:
        raise ValueError("resume_mismatch: recovery checksum")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["identity"] != identity:
        raise ValueError("resume_mismatch: config/data/code/model/hyperparameters")
    if identity.get("execution") is not None:
        matched=False
        for evidence in (folder/"pointer_commits").glob("*/intent.json"):
            intent=read_json(evidence)
            if intent.get("new_reference")==pointer and intent.get("code_hash")==identity["code_hash"]:
                old_bytes=evidence.parent/"old_pointer.json"
                if file_hash(old_bytes)!=intent["old_pointer_sha256"]:
                    raise ValueError("resume_mismatch: old pointer evidence corrupted")
                matched=True;break
        if not matched:raise ValueError("resume_mismatch: visible pointer lacks prepared commit evidence")
    return state


@guarded("checkpoint")
def audit_resume_commit(folder, execution, approval):
    marker=Path(folder)/"commit_durability_unknown.json"
    if not marker.exists():
        return
    incident=read_json(marker)
    evidence=Path(incident["evidence"])
    if evidence.parent.resolve() != (Path(folder)/"pointer_commits").resolve():
        raise ValueError("Escaping pointer audit evidence")
    intent_hash=file_hash(evidence/"intent.json")
    prior=Path(folder)/"resume_audit.json"
    if prior.exists() and read_json(prior).get("intent_hash")==intent_hash:
        return
    if (not approval or approval.get("verdict")!="pass" or not approval.get("reviewer")
        or approval.get("intent_hash")!=intent_hash or approval.get("code_hash")!=code_fingerprint()
        or approval.get("policy_hash")!=execution.get("space_policy_hash")):
        raise ValueError("Independent pointer-durability audit required before explicit resume")
    intent=read_json(evidence/"intent.json")
    visible=read_json(Path(folder)/"resume.json")
    if visible not in [intent["old_reference"],intent["new_reference"]]:
        raise ValueError("Visible pointer conflicts with preserved commit evidence")
    target=Path(folder)/visible["file"]
    if target.parent!=Path(folder) or file_hash(target)!=visible["sha256"]:
        raise ValueError("Visible pointer payload is invalid")
    # Incident recovery must not later recycle the only old/new payload bytes.
    for label,reference in [("old",intent["old_reference"]),("candidate",intent["new_reference"])]:
        if reference is None:continue
        payload=Path(folder)/reference["file"]
        if payload.parent!=Path(folder) or file_hash(payload)!=reference["sha256"]:
            raise ValueError("Incident payload no longer matches preserved commit evidence")
        kept=evidence/(label+"_payload.pt")
        if kept.exists():
            if file_hash(kept)!=reference["sha256"]:raise ValueError("Conflicting retained recovery payload")
        else:os.link(payload,kept)
    fsync_directory(evidence)
    atomic_json(prior,versioned(intent_hash=intent_hash,approval_hash=digest(approval),
                               actual_reference=visible,assessment="recoverable_visible_point_not_retroactive_durability"))


def fsync_directory(folder):
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def checkpoint_equal(a, b):
    """Validate every serialized parameter, optimizer/RNG value and metadata."""
    if torch.is_tensor(a):
        return (torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a.detach().cpu(), b.detach().cpu()))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(checkpoint_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(checkpoint_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


@guarded("finalization", parent=True)
def publish_checkpoint(path, checkpoint):
    """Publish a fully verified inode without ever replacing a committed file.

    Unique stage directories (including partial/failed stages) are retained as
    evidence. Successful stages share the final inode, not a second weight copy.
    A crash after link but before its acknowledgement is resolved by full-state
    comparison with the committed recovery point, never by overwriting history.
    """
    path = Path(path)
    if path.exists():
        existing = torch.load(path, map_location="cpu", weights_only=False)
        if not checkpoint_equal(checkpoint, existing):
            raise FileExistsError("Refusing to overwrite historical checkpoint")
        fsync_directory(path.parent)
        return file_hash(path)
    stage_dir = path.parent / "exports" / uuid.uuid4().hex
    stage_dir.mkdir(parents=True, exist_ok=False)
    fsync_directory(stage_dir.parent)
    fsync_directory(path.parent)
    stage = stage_dir / (path.name + ".stage")
    intent = versioned(file=path.name, identity_hash=digest(checkpoint["identity"]), step=checkpoint["step"])
    atomic_json(stage_dir / "intent.json", intent)
    with budget_open(stage,"xb") as f:
        torch.save(checkpoint, f)
        f.flush()
        os.fsync(f.fileno())
    checked = torch.load(stage, map_location="cpu", weights_only=False)
    if not checkpoint_equal(checkpoint, checked):
        raise ValueError("Final checkpoint read-back verification failed")
    del checked
    checksum = file_hash(stage)
    atomic_json(stage_dir / "verified.json", {**intent, "sha256": checksum})
    fsync_directory(stage_dir)
    try:
        os.link(stage, path)  # Atomic no-clobber: a final path is never partial.
    except FileExistsError:
        existing = torch.load(path, map_location="cpu", weights_only=False)
        if not checkpoint_equal(checkpoint, existing):
            raise FileExistsError("Refusing to overwrite historical checkpoint")
        checksum = file_hash(path)
    fsync_directory(path.parent)
    atomic_json(stage_dir / "published.json", {**intent, "sha256": checksum})
    fsync_directory(stage_dir)
    return checksum


@guarded("metadata", parent=True)
def write_status(path, value):
    """Keep immutable transition evidence before updating the operational view."""
    path = Path(path)
    attempt = path.parent / "attempts" / uuid.uuid4().hex
    attempt.mkdir(parents=True, exist_ok=False)
    atomic_json(attempt / "transition.json", versioned(
        previous=read_json(path) if path.exists() else None, current=value,
        command=getattr(sys, "orig_argv", sys.argv), code_hash=code_fingerprint(), time=time.time()))
    fsync_directory(attempt)
    atomic_json(path, value)
    fsync_directory(path.parent)


def train_layer(train_dir, valid_dir, output, config, layer, device="cuda", microbatch=128,
                resume=False, stop_after=None, *, execution=None, cache=None, resume_review=None):
    from experiments.predictor.factorial_execution import LayerStore, enabled
    from experiments.predictor.factorial_space import current
    optimized = enabled(execution)
    if not optimized:
        return _train_layer(train_dir, valid_dir, output, config, layer, device, microbatch, resume, stop_after)
    config,execution=copy.deepcopy(config),copy.deepcopy(execution)
    if microbatch != 128:
        raise ValueError("execution-opt-v1 fixes microbatch at128")
    if not config.get("diagnostic", False) and (config["effective_batch"] != 512 or
            not experiment_mode(execution) and (current() is None or current().testing)):
        raise ValueError("Formal optimized training requires effective512 and campaign space owner")
    if resume:
        if experiment_mode(execution) and (Path(output)/"commit_durability_unknown.json").exists():
            raise ValueError("Uncertain commit requires manual diagnosis; experiment profile cannot unlock it")
        audit_resume_commit(output,execution,resume_review)
    check_resources(execution, output, 20*config["rank"]*(config["input_dim"]+config["output_dim"])+64*1024**2)
    owner = current()
    if owner is not None:
        if execution.get("space_policy_hash") != owner.policy_hash:
            raise ValueError("Execution/space policy identity mismatch")
        owner.set_active(job=Path(output))
    status_path = Path(output)/"status.json"
    if status_path.exists() and read_json(status_path)["status"] == "resource_paused" and owner is None:
        raise ValueError("Space-paused training requires the campaign resource owner for resume")
    if status_path.exists() and read_json(status_path)["status"] == "completed":
        return _train_layer(train_dir, valid_dir, output, config, layer, device, microbatch, resume, stop_after,
                            execution=execution)
    owned = cache is None
    stores = []
    try:
        if owned:
            for folder,pool in zip((train_dir,valid_dir),("train","valid")):
                expected=None if config.get("diagnostic",False) else dict(
                    layer=layer,model_hash=execution.get("model_hashes",{}).get(config["model"]),
                    tokenizer_hash=execution.get("tokenizer_hashes",{}).get(config["model"]),
                    pool_hash=execution.get("pool_hashes",{}).get(config["corpus"]+"/"+pool),execution=execution)
                stores.append(LayerStore(folder,execution["cache_backend"],device,
                    execution.get("train_workspace_bound_bytes"),expected=expected))
        else:
            stores = list(cache)
            if len(stores) != 2 or [s.folder for s in stores] != [Path(train_dir).resolve(),Path(valid_dir).resolve()]:
                raise ValueError("Layer cache pair identity mismatch")
        for store in stores:
            store.check()
            if store.backend != execution["cache_backend"]:
                raise ValueError("Execution/backend identity mismatch")
        return _train_layer(train_dir, valid_dir, output, config, layer, device, microbatch, resume, stop_after,
                            execution=execution, cache=stores)
    finally:
        if owned:
            for store in stores: store.close()


def _train_layer(train_dir, valid_dir, output, config, layer, device="cuda", microbatch=128,
                 resume=False, stop_after=None, *, execution=None, cache=None):
    """stop_after is a CPU-test interruption injection, never a shortened completion."""
    device = configure(device)
    if microbatch < 1:
        raise ValueError("microbatch must be positive")
    existing_status = Path(output) / "status.json"
    if existing_status.exists() and read_json(existing_status)["status"] == "completed":
        status = read_json(existing_status)
        saved = torch.load(Path(output) / "best.pt", map_location="cpu", mmap=True, weights_only=False)
        train_meta = read_json(Path(train_dir) / "layer_manifest.json")
        valid_meta = read_json(Path(valid_dir) / "layer_manifest.json")
        if (saved["config"] != config or saved["layer"] != layer
            or saved["identity"]["code_hash"] != code_fingerprint()
            or saved["identity"]["train_hash"] != train_meta["manifest_hash"]
            or saved["identity"]["valid_hash"] != valid_meta["manifest_hash"]
            or saved["identity"]["torch_version"] != torch.__version__
            or saved["identity"]["numpy_version"] != np.__version__
            or saved["identity"]["device_type"] != device.type
            or saved["identity"].get("execution") != execution
            or any(digest({k:v for k,v in m.items() if k != "manifest_hash"}) != m["manifest_hash"] for m in (train_meta, valid_meta))):
            raise ValueError("resume_mismatch: completed run/config/data/code")
        for name, sha in status["products"].items():
            if file_hash(Path(output) / name) != sha:
                raise ValueError("Completed product fingerprint mismatch")
        return status
    subset = nested_subset(len(read_json(Path(train_dir) / "layer_manifest.json")["pool_manifest"]["blocks"]),
                           config["n_blocks"], config["seed"], config["corpus"])
    train = cache[0].view(subset) if cache is not None else LayerShards(train_dir, subset)
    valid = cache[1].view() if cache is not None else LayerShards(valid_dir)
    tm, vm = train.meta, valid.meta
    audit_pools([tm["pool_manifest"], vm["pool_manifest"]])
    if tm["pool_manifest"]["pool"] != "train" or vm["pool_manifest"]["pool"] != "valid":
        raise ValueError("Independent train/valid pools required")
    for key in ("model_hash", "tokenizer_hash", "input_dim", "output_dim", "layer", "feature_source", "code_hash"):
        if tm[key] != vm[key]:
            raise ValueError(f"Train/valid fingerprint mismatch: {key}")
    if tm["layer"] != layer or tm["code_hash"] != code_fingerprint():
        raise ValueError("Layer/code fingerprint mismatch")
    if tm["input_dim"] != config["input_dim"] or tm["output_dim"] != config["output_dim"]:
        raise ValueError("Config/cache dimension mismatch")
    if tm["pool_manifest"]["corpus"] != config["corpus"] or vm["pool_manifest"]["corpus"] != config["corpus"]:
        raise ValueError("Config/cache corpus mismatch")
    if config["max_steps"] < 1 or config["effective_batch"] < 1 or config["valid_interval"] < 1:
        raise ValueError("Invalid update/validation budget")
    if METHODS[config["method"]] != (config["label_strategy"], config["loss_type"]):
        raise ValueError("Method/label/loss semantic mismatch")
    if not config.get("diagnostic", False):
        if execution is not None and (tm.get("execution")!=execution or vm.get("execution")!=execution
            or tm.get("lm_dtype")!="torch.float16" or vm.get("lm_dtype")!="torch.float16"
            or tm.get("lm_device")!="cuda" or vm.get("lm_device")!="cuda"
            or tm["pool_hash"]!=execution.get("pool_hashes",{}).get(config["corpus"]+"/train")
            or vm["pool_hash"]!=execution.get("pool_hashes",{}).get(config["corpus"]+"/valid")
            or tm["model_hash"]!=execution.get("model_hashes",{}).get(config["model"])):
            raise ValueError("Optimized formal cache must bind this execution and non-quantized CUDA FP16 LM")
        model_layers, h, d = MODEL_SPECS[config["model"]]
        if (config["layers"] != list(range(model_layers)) or (config["input_dim"], config["output_dim"]) != (h, d)
            or config["n_blocks"] not in {64, 256, 1024} or config["seed"] not in {0, 1, 2}
            or config["k"] not in {.1, .3, .5} or (config["k"] != .3 and config["n_blocks"] != 256)
            or config["lr"] != 1e-4 or config["weight_decay"] != .01
            or config["save_steps"] != [128, 512, 2048, 4096]):
            raise ValueError("Formal configuration differs from frozen matrix")
        if (len(tm["pool_manifest"]["blocks"]), len(vm["pool_manifest"]["blocks"]), tm["seq_len"],
            config["rank"], config["max_steps"], config["effective_batch"], config["valid_interval"]) != (1024, 128, 256, 1000, 4096, 512, 128):
            raise ValueError("Formal training budget differs from frozen protocol")
    batch = config["effective_batch"]
    if len(train) % batch:
        raise ValueError("Train token count must be divisible by effective batch")
    init_seed = derive_seed(config["seed"], config["model"], config["corpus"], layer, "init")
    sampler_seed = derive_seed(config["seed"], config["model"], config["corpus"], layer, "sampler")
    identity = versioned(config=config, layer=layer, train_hash=tm["manifest_hash"], valid_hash=vm["manifest_hash"],
                         subset=subset, subset_hash=digest(subset),
                         block_sequence_hash=digest([train.blocks[i]["token_ids_hash"] for i in subset]),
                         valid_sequence_hash=digest([b["token_ids_hash"] for b in valid.blocks]),
                         code_hash=code_fingerprint(),
                         model_hash=tm["model_hash"], tokenizer_hash=tm["tokenizer_hash"],
                         init_seed=init_seed, sampler_seed=sampler_seed,
                         subset_seed=derive_seed(config["seed"], None, config["corpus"], None, "subset"),
                         rng_initial_state_hashes={purpose: tensor_hash(torch.Generator().manual_seed(value).get_state())
                             for purpose, value in [("init", init_seed), ("sampler", sampler_seed),
                                 ("subset", derive_seed(config["seed"], None, config["corpus"], None, "subset"))]},
                         torch_version=torch.__version__,
                         numpy_version=np.__version__, rng_algorithm="torch.Generator/MT19937-CPU",
                         device_type=device.type)
    if execution is not None:
        identity.update(execution=execution, train_pool_hash=tm["pool_manifest"]["pool_hash"],
                        valid_pool_hash=vm["pool_manifest"]["pool_hash"])
    folder = Path(output)
    status_path = folder / "status.json"
    resource_attempt = 1
    if folder.exists():
        if not status_path.exists():
            raise FileExistsError("Nonempty/unrecognized output; use a new attempt directory")
        status = read_json(status_path)
        if status["identity_hash"] != digest(identity):
            raise ValueError("resume_mismatch: run identity")
        if status["status"] == "completed":
            for name, checksum in status["products"].items():
                if file_hash(folder / name) != checksum:
                    raise ValueError("Completed product fingerprint mismatch")
            return status
        if not resume:
            raise FileExistsError("Existing incomplete attempt requires explicit --resume")
        resource_attempt = status.get("resource_attempt", 1)
        if status["status"] in {"failed", "resume_mismatch"} or (experiment_mode(execution) and
                status["status"] not in {"running", "interrupted", "finalizing", "finalization_interrupted"}):
            raise ValueError("Failed/uncertain attempts require manual diagnosis and a new attempt directory")
        if status["status"] == "oom":
            if resource_attempt >= 3:
                raise RuntimeError("Training exhausted initial attempt + two resource retries")
            resource_attempt += 1
    else:
        with operation("metadata",[folder],recursive=True):
            folder.mkdir(parents=True)
    write_status(status_path, versioned(status="running", identity_hash=digest(identity),
                                      resource_attempt=resource_attempt, microbatch=microbatch))
    random.seed(init_seed)
    np.random.seed(init_seed % 2**32)
    torch.manual_seed(init_seed)
    try:
        model = build_predictor(tm["input_dim"], tm["output_dim"], config["rank"]).float().to(device)
        initial_hash = digest({k: tensor_hash(v) for k, v in model.state_dict().items()})
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"],
                                      betas=(.9, .999), eps=1e-8, foreach=False)
        sampler = TokenSampler(len(train), sampler_seed)
        stats = class_statistics(train, METHODS[config["method"]][0], config["k"], microbatch, device,
                                 reuse=execution is not None)
        pos_weight = torch.tensor(stats["pos_weight"], device=device)
    except BaseException as error:
        write_status(status_path, versioned(status="oom" if isinstance(error, torch.OutOfMemoryError) else "failed",
            step=0, identity_hash=digest(identity), resource_attempt=resource_attempt,
            microbatch=microbatch, error=f"{type(error).__name__}: {error}"))
        raise
    step, best_metric, best_step, best_state, history, sample_hash = 0, None, None, None, [], digest([])
    if resume and (folder / "resume.json").exists():
        try:
            state = load_resume(folder, identity)
            model.load_state_dict(state["state_dict"])
            optimizer.load_state_dict(state["optimizer"])
            sampler.load_state_dict(state["sampler"])
            restore_rng(state["rng"])
            step, best_metric, best_step = state["step"], state["best_metric"], state["best_step"]
            best_state, history, sample_hash = state["best_state"], state["history"], state["sample_order_hash"]
            if best_state is None and state.get("best_ref"):
                ref = state["best_ref"]
                if file_hash(folder / ref["file"]) != ref["sha256"]:
                    raise ValueError("resume_mismatch: best reference checksum")
                best_state = torch.load(folder / ref["file"], map_location="cpu", weights_only=False)["state_dict"]
            if state["statistics"] != stats or state["initial_hash"] != initial_hash:
                raise ValueError("resume_mismatch: training statistics/initialization")
        except BaseException as error:
            write_status(status_path, versioned(status="resume_mismatch", identity_hash=digest(identity),
                resource_attempt=resource_attempt, microbatch=microbatch, error=f"{type(error).__name__}: {error}"))
            raise
    owner = current() if execution is not None else None
    last_successful_step = step

    def snapshot():
        return versioned(identity=identity, step=last_successful_step, state_dict=cpu_state(model),
            optimizer=optimizer.state_dict(), sampler=sampler.state_dict(), rng=rng_state(),
            best_metric=best_metric, best_step=best_step, best_state=best_state, history=history,
            statistics=stats, initial_hash=initial_hash, sample_order_hash=sample_hash,
            input_dim=tm["input_dim"], output_dim=tm["output_dim"], rank=config["rank"],
            feature_source=tm["feature_source"], model_hash=tm["model_hash"],
            tokenizer_hash=tm["tokenizer_hash"], config=config, layer=layer)

    def record_unknown(error):
        marker=folder/"commit_durability_unknown.json"
        value=versioned(status="commit_durability_unknown",evidence=str(error.evidence),
            candidate_reference=error.reference,identity_hash=digest(identity),
            code_hash=code_fingerprint(),policy_hash=execution.get("space_policy_hash"),
            last_durable_step=None,not_a_completed_commit=True)
        try:
            from contextlib import nullcontext
            with (owner.pause_writes() if owner is not None else nullcontext()):
                atomic_json(marker,value)
                write_status(status_path,value)
            if owner is not None:
                owner.record_fault("commit_durability_unknown",str(error),last_successful_step,None)
        except BaseException as failure:
            print(f"commit_durability_unknown; evidence={error.evidence}; metadata error={failure}",file=sys.stderr)

    def pause_boundary(force_emergency=False):
        if owner is None: raise SpacePaused("No resource owner")
        old = read_json(folder/"resume.json") if (folder/"resume.json").exists() else None
        durable = old["step"] if old else None
        state = snapshot()
        result = versioned(status="resource_paused", space_status="space_paused", step=last_successful_step,
            last_successful_step=last_successful_step, last_durable_step=durable,
            identity_hash=digest(identity), resource_attempt=resource_attempt, microbatch=microbatch,
            reason=owner.reason, reserve_consumed=owner.reserve_consumed)
        def submit():
            with operation("checkpoint", [folder], recursive=True):
                reference=save_resume(folder,state,commit=False)
                write_jsonl(folder/"layer_train.jsonl",history)
                # Evidence is prepared before the last atomic pointer commit.
                # Durable step is derived from that pointer on read/recovery.
                reference["pause"]=dict(status="resource_paused",last_successful_step=last_successful_step,
                    last_durable_step=last_successful_step,reason=owner.reason,
                    authoritative_only_after_confirmed_pointer=True)
                result["pending_reference"]=reference
                result["pause_commit_phase"]="prepared_before_pointer"
                write_status(status_path,result)
                try: commit_pointer(folder,reference)
                except CommitDurabilityUnknown as error:
                    record_unknown(error)
                    raise
        if force_emergency:
            owner.emergency_submit(submit,last_successful_step=last_successful_step,last_durable_step=durable)
        else:
            try:
                with owner.pause_writes(): submit()
            except (SpacePaused,OSError) as error:
                if isinstance(error,OSError) and error.errno not in {errno.ENOSPC}: raise
                owner.emergency_submit(submit,last_successful_step=last_successful_step,last_durable_step=durable)
        result["last_durable_step"]=last_successful_step
        result["pause_commit_phase"]="pointer_confirmed"
        result["reserve_consumed"]=owner.reserve_consumed
        return result

    start_time = time.monotonic()
    phase = "training"
    try:
        for step in range(step + 1, config["max_steps"] + 1):
            if owner is not None and not owner.before_update():
                return pause_boundary()
            model.train()
            indices = sampler.take(batch)
            sample_hash = digest([sample_hash, indices])
            update_options = {"reuse": True} if execution is not None else {}
            metrics = effective_update(model, optimizer, train, indices, config["method"], config["k"],
                                       pos_weight, microbatch, device, **update_options)
            last_successful_step = step
            if owner is not None: owner.after_update()
            do_valid = step % config["valid_interval"] == 0 or step == config["max_steps"]
            if do_valid:
                check_resources(execution, folder, 20*config["rank"]*(config["input_dim"]+config["output_dim"])+64*1024**2)
                vmets = validate(model, valid, config["method"], config["k"], pos_weight, microbatch, device, **update_options)
                score = vmets["coverage_recall"]
                if score is not None and (best_metric is None or score > best_metric):
                    best_metric, best_step, best_state = score, step, cpu_state(model)
                history.append(versioned(config_id=config["config_id"], layer=layer, step=step,
                    samples_seen=step * batch, **metrics, **vmets, **stats, best_step=best_step,
                    initial_hash=initial_hash, sample_order_hash=sample_hash, elapsed=time.monotonic() - start_time))
                if execution is not None:
                    history[-1]["execution_metrics"]=dict(detached_micro_tensor_bytes=reused_update.last_detached_workspace,
                        detached_total_bytes=sum(sum(m.values()) for m in reused_update.last_detached_workspace))
            if owner is not None and owner._stop.is_set():
                return pause_boundary()
            if do_valid or step in config["save_steps"] or step == stop_after:
                check_resources(execution, folder, 20*config["rank"]*(config["input_dim"]+config["output_dim"])+64*1024**2)
                state = snapshot()
                save_resume(folder, state)
                write_jsonl(folder / "layer_train.jsonl", history)
            if step == stop_after and step < config["max_steps"]:
                result = versioned(status="interrupted", step=step, identity_hash=digest(identity),
                                   resource_attempt=resource_attempt, microbatch=microbatch)
                write_status(status_path, result)
                return result
        phase = "finalizing"
        check_resources(execution, folder, 20*config["rank"]*(config["input_dim"]+config["output_dim"])+64*1024**2)
        if cache is not None:
            for store in cache: store.check()
        with operation("finalization", [folder], recursive=True):
            write_status(status_path, versioned(status="finalizing", step=step, identity_hash=digest(identity),
                                              resource_attempt=resource_attempt, microbatch=microbatch))
            selection_status = "selection_undefined" if best_state is None else "completed"
            products = {}
            exports = [("last", cpu_state(model), step)]
            if best_state is not None:
                exports.insert(0, ("best", best_state, best_step))
            for kind, params, selected_step in exports:
                path = folder / f"{kind}.pt"
                checkpoint = versioned(state_dict=params, input_dim=tm["input_dim"], output_dim=tm["output_dim"],
                    rank=config["rank"], layer=layer, step=selected_step, best_step=best_step,
                    selection_metric="coverage_recall", selection_source="independent_valid", best_metric=best_metric,
                    selection_status=selection_status,
                    model_hash=tm["model_hash"], tokenizer_hash=tm["tokenizer_hash"], config=config,
                    identity=identity, feature_source=tm["feature_source"], statistics=stats,
                    initial_hash=initial_hash, sample_order_hash=sample_hash)
                if kind == "last":
                    recovery = load_resume(folder, identity)
                    checkpoint = {**recovery, **checkpoint, "best_state": None}
                    if best_state is not None:
                        checkpoint["best_ref"] = {"file": "best.pt", "sha256": products["best.pt"]}
                products[path.name] = publish_checkpoint(path, checkpoint)
            reference=versioned(slot=0, file="last.pt", sha256=products["last.pt"], step=step, final=True)
            if execution is not None:
                commit_pointer(folder,reference)
            else:
                atomic_json(folder/"resume.json",reference)
                fsync_directory(folder)
            if cache is not None:
                for store in cache: store.check()
            result = versioned(status=selection_status, step=step, best_step=best_step, best_metric=best_metric,
                               identity_hash=digest(identity), products=products, validations=len(history),
                               resource_attempt=resource_attempt, microbatch=microbatch)
            write_status(status_path, result)
            # Only redundant operational slots, never unique recovery/history.
            for slot in (0, 1):
                redundant = folder / f"recovery_slot_{slot}.pt"
                if redundant.exists():
                    if redundant.resolve().parent != folder.resolve():
                        raise ValueError("Unsafe recovery cleanup path")
                    redundant.unlink()
        return result
    except BaseException as error:
        if isinstance(error,CommitDurabilityUnknown):
            record_unknown(error)
            raise
        latest_status = read_json(status_path)
        committed = (phase == "finalizing" and latest_status.get("status") in {"completed", "selection_undefined"}
                     and latest_status.get("identity_hash") == digest(identity)
                     and latest_status.get("step") == step and latest_status.get("products")
                     and all(file_hash(folder / name) == sha for name, sha in latest_status["products"].items()))
        if owner is not None and not committed:
            if isinstance(error,SpacePaused) or str(owner.reason).startswith('safety_bound_breached:write_extent'):
                return pause_boundary()
            if isinstance(error,OSError) and error.errno in {errno.ENOSPC,errno.EIO}:
                durable=read_json(folder/"resume.json")["step"] if (folder/"resume.json").exists() else None
                owner.record_fault("io_fault",str(error),last_successful_step,durable)
                if error.errno==errno.ENOSPC and (step==last_successful_step or phase=="finalizing"):
                    return pause_boundary(force_emergency=True)
                raise StorageFault("I/O fault; no complete new optimizer update is asserted; independent audit required") from error
        if committed:
            # An interrupt after the commit must not turn a complete product
            # into a failed attempt or invalidate the already-final resume point.
            fsync_directory(folder)
            incident = folder / "attempts" / uuid.uuid4().hex
            incident.mkdir(parents=True, exist_ok=False)
            atomic_json(incident / "post_commit_interrupt.json", versioned(
                identity_hash=digest(identity), step=step, error=f"{type(error).__name__}: {error}"))
            fsync_directory(incident)
        else:
            if isinstance(error, torch.OutOfMemoryError):
                reason = "oom"
            elif phase == "finalizing":
                reason = "resume_mismatch" if isinstance(error, (FileExistsError, ValueError)) else "finalization_interrupted"
            else:
                reason = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            write_status(status_path, versioned(status=reason, step=step, identity_hash=digest(identity),
                                              resource_attempt=resource_attempt, microbatch=microbatch,
                                              error=f"{type(error).__name__}: {error}"))
        raise
