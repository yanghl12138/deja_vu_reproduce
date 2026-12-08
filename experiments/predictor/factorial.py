"""Explicit v1 entry. No command implicitly launches a GPU matrix.

Use ``--help`` and subcommand help. GPU work is exclusively locked.
Legacy profiles require admission; experiment-v1 uses explicit measured batches.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import gc
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from experiments.predictor.factorial_core import (
    MODEL_SPECS, PROTOCOL, atomic_json, canonical, code_fingerprint, configure, digest,
    environment, file_hash, matrix, model_fingerprint, read_json, require_version, versioned, write_jsonl,
)
from experiments.predictor.factorial_data import audit_pools, build_pools, load_pool
from experiments.predictor.factorial_lm import collect_layer, evaluate_config, load_opt
from experiments.predictor.factorial_train import CommitDurabilityUnknown, train_layer
from experiments.predictor.factorial_execution import (
    PROFILE, EXPERIMENT_PROFILE, LayerStore, enabled, experiment_mode, check_resources,
)
from experiments.predictor.factorial_space import SpaceController, SpacePaused, budget_open, current, operation

DEFAULT_ROOT = ROOT / "outputs/opt_predictor_factorial_v1"


def event(run, kind, **fields):
    path=Path(run)/"events.jsonl"
    with operation("metadata",[path]):
        with budget_open(path,"ab") as f:
            f.write(canonical(versioned(event=kind,time=time.time(),pid=os.getpid(),**fields))+b"\n")
            f.flush();os.fsync(f.fileno())


@contextlib.contextmanager
def gpu_lock(run, device, resource_review=None):
    if torch.device(device).type != "cuda":
        yield
        return
    configure(device)
    DEFAULT_ROOT.mkdir(parents=True, exist_ok=True)
    # flock is released by the kernel on process exit. An old owner JSON is
    # evidence, not a lock that can be stolen by deleting a file.
    with (DEFAULT_ROOT / ".gpu.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("Factorial GPU runner already holds the exclusive lock") from e
        space=None
        acquired_logged=False
        try:
            manifest_path=Path(run)/"run_manifest.json"
            if manifest_path.exists():
                manifest=read_json(manifest_path)
                if experiment_mode(manifest.get("execution")) and manifest["status"] not in {"planned","partial","completed","running","interrupted"}:
                    raise ValueError("Failed/uncertain experiment requires manual diagnosis before another GPU stage")
                if enabled(manifest.get("execution")) and not experiment_mode(manifest.get("execution")):
                    if manifest["execution"]["space_policy_hash"]!=digest(manifest["space_policy"]):
                        raise ValueError("Changed frozen space policy")
                    space=SpaceController(Path(run),manifest["space_policy"])
                    space.open(resource_review)
            atomic_json(DEFAULT_ROOT/"gpu_lock_owner.json",versioned(owner="gpu-runner",pid=os.getpid(),run=str(run),start=time.time()))
            if manifest_path.exists():
                event(run,"lock_acquired",owner="gpu-runner")
                acquired_logged=True
            try:
                yield space
            except BaseException as error:
                if manifest_path.exists():
                    latest=read_json(manifest_path)
                    if experiment_mode(latest.get("execution")):
                        latest["status"]=("commit_durability_unknown" if isinstance(error,CommitDurabilityUnknown) else
                            "interrupted" if isinstance(error,KeyboardInterrupt) else "oom" if isinstance(error,torch.OutOfMemoryError) else "failed")
                        latest["error"]=f"{type(error).__name__}: {error}"
                        atomic_json(manifest_path,latest)
                raise
        finally:
            try:
                if acquired_logged:
                    if space is not None:
                        with space.pause_writes(): event(run,"lock_released",owner="gpu-runner")
                    else: event(run,"lock_released",owner="gpu-runner")
            finally:
                if space is not None: space.close()
                fcntl.flock(lock,fcntl.LOCK_UN)


def load_run(run):
    run = Path(run).expanduser().resolve()
    manifest = read_json(run / "run_manifest.json")
    require_version(manifest)
    if manifest["environment"]["code_hash"] != code_fingerprint():
        raise ValueError("Run/code fingerprint mismatch: create a new run after code changes")
    configs = [json.loads(line) for line in (run / "configs.jsonl").read_text().splitlines()]
    immutable = [{k: v for k, v in c.items() if k not in {"status", "attempt", "error"}} for c in configs]
    if digest(immutable) != manifest["config_list_hash"]:
        raise ValueError("Configuration list fingerprint mismatch")
    return run, manifest, configs


def find_config(configs, config_id):
    matches = [c for c in configs if c["config_id"] == config_id]
    if len(matches) != 1:
        raise ValueError("Unknown/duplicate config ID")
    # Mutable scheduling fields never affect checkpoint identity.
    return {k: v for k, v in matches[0].items() if k not in {"status", "attempt", "error"}}


def frozen_config(config):
    return {k: v for k, v in config.items() if k not in {"status", "attempt", "error"}}


def select_configs(configs, config_ids=None):
    if config_ids is None:
        return configs
    if not config_ids or len(set(config_ids)) != len(config_ids):
        raise ValueError("Configuration IDs must be nonempty and unique")
    if not set(config_ids) <= {c["config_id"] for c in configs}:
        raise ValueError("Unknown configuration ID")
    return [c for c in configs if c["config_id"] in set(config_ids)]


def experiment_preflight(args, run, manifest, configs):
    """Explicit batch confirmation, not a fabricated legacy admission."""
    allowed={"planned", "partial", "completed", "running", "interrupted"}
    if manifest["status"] not in allowed or any(c["status"] not in
            {"pending", "running", "interrupted", "completed", "selection_undefined", "coverage_undefined"} for c in configs):
        raise ValueError("Failed/uncertain experiment requires manual diagnosis; ordinary resume is disabled")
    if (manifest["status"] in {"running", "interrupted"} or any(c["status"] in {"running", "interrupted"} for c in configs)) and not args.resume:
        raise ValueError("Interrupted experiment requires explicit --resume")
    path=getattr(args,"budget_report",None)
    if not path or not args.confirm_execute:
        raise ValueError("Experiment execution requires --budget-report and --confirm-execute after user budget approval")
    report=read_json(path)
    if (report.get("code_hash")!=code_fingerprint() or report.get("execution_hash")!=digest(manifest["execution"])
        or sorted(report.get("config_ids",[]))!=sorted(c["config_id"] for c in configs)):
        raise ValueError("Budget report code/execution/batch identity mismatch")
    if report.get("diagnostic_only") and any(not c.get("diagnostic",False) for c in configs):
        raise ValueError("Diagnostic budget cannot authorize formal configurations")
    for key in ("expected_seconds", "peak_additional_bytes", "required_free_inodes"):
        if not isinstance(report.get(key),(int,float)) or not 0 < report[key] < float("inf"):
            raise ValueError("Budget report requires measured positive "+key)
    if not report.get("evidence"):
        raise ValueError("Budget report needs actual calibration/review evidence")
    for record in report["evidence"]:
        if file_hash(record["path"])!=record["sha256"]:
            raise ValueError("Changed budget evidence")
    check_resources(manifest["execution"],run,report["peak_additional_bytes"])
    if os.statvfs(run).f_favail < report["required_free_inodes"]:
        raise ValueError("Insufficient batch inode budget")
    return report


def plan(args):
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError("Run directory exists; never overwrite a historical run")
    if output.parent != DEFAULT_ROOT.resolve():
        raise ValueError(f"Canonical run root is {DEFAULT_ROOT}; choose <root>/<run_id>")
    pool_root = Path(args.pool_root).expanduser().resolve()
    pools = {f"{c}/{p}": load_pool(pool_root / c / p)[1] for c in ("wikitext", "c4") for p in ("train", "valid", "eval")}
    audit_pools(list(pools.values()))
    for key, p in pools.items():
        if len(p["blocks"]) != {"train": 1024, "valid": 128, "eval": 512}[p["pool"]] or p["seq_len"] != 256:
            raise ValueError(f"Formal pool budget mismatch: {key}")
    fingerprints = {model: model_fingerprint(Path(args.model_root).expanduser() / model) for model in MODEL_SPECS}
    if {p["tokenizer_hash"] for p in pools.values()} != {m["tokenizer_hash"] for m in fingerprints.values()}:
        raise ValueError("All model and pool tokenizers must match")
    if getattr(args, "execution_profile", None) == EXPERIMENT_PROFILE and not args.extensions:
        raise ValueError("Experiment profile freezes all 480 configs; pass --extensions")
    configs = sorted(matrix(args.extensions), key=lambda c: c["matrix"] != "main")
    manifest = versioned(run_id=output.name, status="planned", environment=environment(),
        pool_root=str(pool_root), pool_hashes={key: p["pool_hash"] for key, p in pools.items()},
        models=fingerprints, config_list_hash=digest([frozen_config(c) for c in configs]),
        expected_configs=len(configs), expected_main=288, expected_extensions=len(configs) - 288,
        expected_layer_configs=sum(len(c["layers"]) for c in configs),
        dtype={"lm": "float16", "predictor": "float32", "cache": "float16", "validation_accumulator": "float64"},
        deterministic=True, tf32=False, scheduling="main-before-extension/model/corpus/layer/config; eval after all layers",
        state_policy="final artifacts immutable; configs/status/log views mutable; two atomic operational recovery slots")
    if getattr(args,"execution_profile",None):
        if not getattr(args,"execution_options",None):
            raise ValueError("Execution profile requires an explicit options/policy JSON")
        options=read_json(args.execution_options)
        execution=dict(options["execution"])
        execution["execution_profile_id"]=args.execution_profile
        execution.update(microbatch=128,native_cache_dtype="float16",targets_reuse=True,block_metrics_reuse=True)
        enabled(execution)
        policy=None
        execution["resource_owner"]="gpu-runner"
        if not experiment_mode(execution):
            policy=dict(options["space_policy"])
            if policy.get("owner","gpu-runner")!="gpu-runner":raise ValueError("Only gpu-runner can own campaign resources")
            policy["owner"]="gpu-runner"
            expected_roots=[str(output),str(DEFAULT_ROOT/".gpu.lock"),str(DEFAULT_ROOT/"gpu_lock_owner.json"),str(DEFAULT_ROOT/"gpu_lock_owner.json.tmp")]
            if "roots" in policy and policy["roots"]!=expected_roots:
                raise ValueError("Campaign roots must match this new run and shared operational lock files")
            policy["roots"]=expected_roots
            execution["space_policy_hash"]=digest(policy)
        execution["pool_hashes"]=manifest["pool_hashes"]
        execution["model_hashes"]={name:fp["model_hash"] for name,fp in fingerprints.items()}
        execution["tokenizer_hashes"]={name:fp["tokenizer_hash"] for name,fp in fingerprints.items()}
        manifest.update(execution=execution,space_policy=policy,execution_options_sha256=file_hash(args.execution_options),
                        optimization_spec_sha256=file_hash(ROOT/"discussion/opt_predictor_factorial_optimization.md"))
    output.mkdir(parents=True)
    atomic_json(output / "run_manifest.json", manifest)
    write_jsonl(output / "configs.jsonl", configs)
    event(output, "planned", expected=len(configs))
    return manifest


def ensure_sources(manifest):
    # Check actual local files at every process admission, not just their paths.
    for model, old in manifest["models"].items():
        if model_fingerprint(old["path"]) != old:
            raise ValueError(f"Local model/tokenizer changed: {model}")
    pools = []
    checked_sources = set()
    for key, old_hash in manifest["pool_hashes"].items():
        _, pool = load_pool(Path(manifest["pool_root"]) / key)
        if pool["pool_hash"] != old_hash:
            raise ValueError("Frozen pool changed")
        for inventory in pool["inventory"].values():
            for source in inventory:
                key = (source["path"], source["sha256"])
                if key not in checked_sources:
                    if file_hash(source["path"]) != source["sha256"]:
                        raise ValueError("Frozen source shard changed")
                    checked_sources.add(key)
        pools.append(pool)
    audit_pools(pools)


def cache_path(run, model, corpus, pool, layer):
    return run / "cache" / model / corpus / pool / f"layer_{layer}"


def predictor_path(run, config):
    return run / "checkpoints" / config["config_id"]


def train_config(run, manifest, config, layer, device, microbatch, resume, cache=None, resume_review=None):
    return train_layer(cache_path(run, config["model"], config["corpus"], "train", layer),
        cache_path(run, config["model"], config["corpus"], "valid", layer),
        predictor_path(run, config) / f"layer_{layer}", config, layer, device=device,
        microbatch=microbatch, resume=resume, execution=manifest.get("execution"),cache=cache,resume_review=resume_review)


@contextlib.contextmanager
def layer_training_cache(run, manifest, config, layer, device):
    execution=manifest.get("execution")
    if not enabled(execution):
        yield None
        return
    stores=[]
    try:
        for pool in ("train","valid"):
            stores.append(LayerStore(cache_path(run,config["model"],config["corpus"],pool,layer),
                execution["cache_backend"],device,execution.get("train_workspace_bound_bytes"),
                expected=dict(model_hash=manifest["models"][config["model"]]["model_hash"],
                    tokenizer_hash=manifest["models"][config["model"]]["tokenizer_hash"],layer=layer,
                    pool_hash=manifest["pool_hashes"][config["corpus"]+"/"+pool],execution=execution)))
        yield stores
    finally:
        for store in stores: store.close()
        gc.collect()
        if torch.device(device).type=="cuda": torch.cuda.empty_cache()


def layer_done(run, config, layer):
    status = predictor_path(run, config) / f"layer_{layer}" / "status.json"
    if not status.exists():
        return False
    result = read_json(status)
    if result["status"] != "completed":
        return False
    for name, sha in result["products"].items():
        if file_hash(status.parent / name) != sha:
            raise ValueError("Completed predictor corrupted")
    return True


def cache_prune_references(run, configs, selected, layer):
    """None means a started job outside this batch still owns the raw data."""
    first=selected[0]
    started=[c for c in configs if all(c[key]==first[key] for key in ("model","corpus","matrix"))
        and (predictor_path(run,c)/f"layer_{layer}").exists()]
    if not started or not all(layer_done(run,c,layer) for c in started):
        return None
    return [predictor_path(run,c)/f"layer_{layer}" for c in started]


class EvaluationReviewRequired(RuntimeError):
    pass


def evaluation_fault(error,inputs,attempt_id):
    chain=[];pending=[error];seen=set()
    while pending:
        current_error=pending.pop(0)
        if id(current_error) in seen:continue
        seen.add(id(current_error))
        chain.append(dict(type=type(current_error).__name__,message=str(current_error)))
        if current_error.__cause__ is not None:pending.append(current_error.__cause__)
        if current_error.__context__ is not None:pending.append(current_error.__context__)
    substantive=[item for item in chain if item['type'] not in {'SpacePaused','KeyboardInterrupt','OutOfMemoryError'}]
    if substantive:
        text=' '.join(item['message'].lower() for item in substantive)
        category=('nonfinite' if any(word in text for word in ('non-finite','nonfinite','nan','infinite')) else
                  'mask' if 'mask' in text or 'feature source' in text else
                  'identity_or_data' if any(word in text for word in ('identity','mismatch','config','tokenizer','corrupt','fingerprint')) else
                  'unclassified')
        review=True
    elif any(item['type']=='OutOfMemoryError' for item in chain):category='oom';review=False
    elif any(item['type']=='KeyboardInterrupt' for item in chain):category='interrupted';review=False
    else:category='resource_paused';review=False
    return versioned(category=category,requires_review=review,chain=chain,attempt_id=attempt_id,
        code_hash=inputs['code_hash'],execution_hash=digest(inputs['execution']),
        policy_hash=(inputs['execution'] or {}).get('space_policy_hash'),config_hash=inputs['config_hash'],inputs_hash=digest(inputs))


def evaluation_review(fault,review):
    if (not review or review.get('verdict')!='pass' or not review.get('reviewer')
        or any(review.get(key)!=fault[key] for key in ('code_hash','execution_hash','policy_hash','config_hash'))
        or digest(fault) not in review.get('eval_fault_hashes',[])):
        raise EvaluationReviewRequired('Independent review required for evaluation fault '+digest(fault))
    return digest(review)


def verify_evaluation_retries(run,manifest,config,review):
    indexes=list((run/'eval'/config['config_id']/'jobs').glob('*/*/index.json'))
    if not indexes:
        path=run/'eval'/config['config_id']/'unclassified_fault.json'
        if path.exists():fault=read_json(path)
        else:
            inputs=dict(config_hash=digest(config),code_hash=code_fingerprint(),execution=manifest.get('execution'))
            fault=evaluation_fault(RuntimeError('Failed evaluation has no classified attempt index'),inputs,'unclassified')
            atomic_json(path,fault)
        evaluation_review(fault,review)
        return
    for path in indexes:
        index=read_json(path)
        for record in index['attempts']:
            fault=record.get('fault')
            if fault is None and record.get('status') not in {'running','resource_paused','interrupted','oom','unreconciled','completed','coverage_undefined'}:
                fault=evaluation_fault(RuntimeError(record.get('error','Unclassified failed evaluation')),index['inputs'],record['id'])
                record['fault']=fault;atomic_json(path,index)
            if fault is not None and fault['requires_review']:
                if (fault['code_hash']!=code_fingerprint() or fault['config_hash']!=digest(config)
                    or fault['execution_hash']!=digest(manifest.get('execution'))):
                    raise EvaluationReviewRequired('Evaluation fault input binding changed')
                evaluation_review(fault,review)


def evaluate_attempt(run, manifest, model, config, kind, domain, resume, legacy_attempt, review=None):
    """One selected full result per kind/domain; partial attempts are immutable."""
    job=run/'eval'/config['config_id']/'jobs'/kind/domain
    index_path=job/'index.json'
    fingerprint=manifest['models'][config['model']]
    products={str(layer):read_json(predictor_path(run,config)/f'layer_{layer}'/'status.json')['products'][kind+'.pt']
              for layer in config['layers']}
    inputs=versioned(config_id=config['config_id'],config_hash=digest(config),checkpoint_kind=kind,domain=domain,
        pool_hash=manifest['pool_hashes'][domain+'/eval'],model_hash=fingerprint['model_hash'],
        tokenizer_hash=fingerprint['tokenizer_hash'],checkpoints=products,code_hash=code_fingerprint(),
        execution=manifest.get('execution'))
    if index_path.exists():
        index=read_json(index_path)
        require_version(index)
        if index['inputs']!=inputs:raise ValueError('Evaluation attempt input identity changed')
        if index.get('selected') is not None and sum(r['id']==index['selected'] for r in index['attempts'])!=1:
            raise ValueError('Invalid selected evaluation attempt reference')
    else:
        index=versioned(inputs=inputs,attempts=[],selected=None)
        legacy=run/'eval'/config['config_id']/f'attempt_{legacy_attempt}'/kind/domain
        if legacy.exists():index['attempts'].append(dict(id='legacy',path=str(legacy.relative_to(run)),status='unreconciled'))
    def persist_index():
        atomic_json(index_path,index)
        for directory in [job,*[p for p in job.parents if p==run or run in p.parents]]:
            fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
    def evaluate(folder):
        return evaluate_config(model,Path(manifest['pool_root'])/domain/'eval',predictor_path(run,config),folder,
            config,kind,fingerprint,execution=manifest.get('execution'),pool_hashes=manifest['pool_hashes'])
    def completed(record):
        folder=run/record['path']
        if not folder.resolve().is_relative_to((run/'eval'/config['config_id']).resolve()):
            raise ValueError('Evaluation attempt path escaped its configuration')
        status_path=folder/'status.json'
        if not status_path.exists():
            if 'products' in record:raise ValueError('Completed evaluation status disappeared')
            return None
        status=read_json(status_path)
        identity=status.get('identity',{})
        for key in ('config_id','config_hash','checkpoint_kind','pool_hash','model_hash','code_hash','checkpoints'):
            if identity.get(key)!=inputs[key]:raise ValueError('Existing evaluation identity mismatch: '+key)
        if identity.get('execution')!=inputs['execution']:raise ValueError('Existing evaluation execution mismatch')
        if 'products' in record and (status['status'] not in {'completed','coverage_undefined'}
                or record['products']!=status.get('products') or record['identity']!=identity
                or record['status_sha256']!=file_hash(status_path)):
            raise ValueError('Selected completed evaluation binding changed')
        if status['status'] not in {'completed','coverage_undefined'}:
            if record.get('fault') is None and status['status']=='failed':
                record['fault']=evaluation_fault(RuntimeError(status.get('error','Unclassified failed evaluator status')),inputs,record['id'])
                record['status']='review_required';persist_index()
            return None
        for name,sha in status['products'].items():
            if (folder/name).parent!=folder or file_hash(folder/name)!=sha:raise ValueError('Evaluation product checksum mismatch')
        summary=evaluate(folder)  # Production evaluator verifies the complete current identity, not only inputs above.
        if summary['identity']!=identity or summary['status']!=status['status']:raise ValueError('Evaluation summary identity mismatch')
        record.update(status=status['status'],identity=identity,products=status['products'],status_sha256=file_hash(status_path))
        index['selected']=record['id'];persist_index()
        return summary,dict(path=record['path'],identity=identity,products=status['products'],status_sha256=record['status_sha256'])
    for record in reversed(index['attempts']):
        result=completed(record)
        if result is not None:return result
    reviewed=[]
    oom_count=0
    for previous in index['attempts']:
        fault=previous.get('fault')
        if fault is None and previous.get('status') not in {'running','interrupted','resource_paused','oom','unreconciled'}:
            fault=evaluation_fault(RuntimeError(previous.get('error','Unclassified incomplete evaluation')),inputs,previous['id'])
            previous['fault']=fault;persist_index()
        if fault is not None and fault['category']=='oom':oom_count+=1
        if fault is not None and fault['requires_review']:
            reviewed.append(dict(fault_hash=digest(fault),review_hash=evaluation_review(fault,review)))
    if oom_count>=3:raise EvaluationReviewRequired('Evaluation exhausted initial attempt plus two actual OOM retries')
    if index['attempts'] and not resume:raise FileExistsError('Partial evaluation history requires explicit --resume')
    attempt_id=uuid.uuid4().hex
    folder=job/'attempts'/attempt_id
    if folder.exists():raise FileExistsError('Exclusive evaluation attempt collision')
    record=dict(id=attempt_id,path=str(folder.relative_to(run)),status='running',reviewed_faults=reviewed)
    index['attempts'].append(record)
    persist_index()  # Persist intent before evaluate creates its exclusive directory.
    try:
        evaluate(folder)
    except BaseException as error:
        if experiment_mode(manifest.get('execution')) and isinstance(error,KeyboardInterrupt):
            record.update(status='interrupted',error=f'{type(error).__name__}: {error}')
            persist_index()
            raise
        fault=evaluation_fault(error,inputs,record['id'])
        record.update(status='review_required' if fault['requires_review'] else fault['category'],
                      fault=fault,error=f'{type(error).__name__}: {error}')
        owner=current()
        with (owner.pause_writes() if owner is not None else contextlib.nullcontext()):persist_index()
        if fault['requires_review']:
            raise EvaluationReviewRequired('Evaluation '+fault['category']+' fault '+digest(fault)+'; '+str(fault['chain'])) from error
        raise
    result=completed(record)
    if result is None:raise ValueError('Evaluator returned without a complete kind/domain result')
    return result


def progress_counts(run, configs):
    failures = []
    def count(statuses):
        pending = {"pending", "running", "interrupted", "resource_paused"}
        return {"expected": len(statuses), "completed": statuses.count("completed"),
                "pending": sum(s in pending for s in statuses),
                "failed": sum(s != "completed" and s not in pending for s in statuses)}
    layer_statuses = []
    for c in configs:
        if c["status"] not in {"pending", "running", "completed"}:
            failures.append({"config_id": c["config_id"], "status": c["status"], "error": c.get("error")})
        for layer in c["layers"]:
            path = predictor_path(run, c) / f"layer_{layer}" / "status.json"
            status = read_json(path) if path.exists() else {"status": "pending"}
            layer_statuses.append(status["status"])
            if status["status"] not in {"pending", "running", "completed"}:
                failures.append({"config_id": c["config_id"], "layer": layer, "status": status["status"],
                                 "error": status.get("error")})
    return {"full_configs": count([c["status"] for c in configs]), "layer_configs": count(layer_statuses), "failures": failures}


def hardware_info(device):
    info = {"cpu_count": os.cpu_count(), "system_ram_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if torch.device(device).type == "cuda":
        import subprocess
        props = torch.cuda.get_device_properties(device)
        info.update(gpu_name=props.name, gpu_total_bytes=props.total_memory,
                    compute_capability=[props.major, props.minor])
        info["nvidia_smi_inventory"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            timeout=10).decode().strip()
    return info


def resource_snapshot(device):
    import resource
    pending, pids, rss = [os.getpid()], [], 0
    while pending:
        pid = pending.pop()
        try:
            status = Path(f"/proc/{pid}/status").read_text()
            rss += next(int(line.split()[1]) * 1024 for line in status.splitlines() if line.startswith("VmRSS:"))
            pending.extend(int(p) for p in Path(f"/proc/{pid}/task/{pid}/children").read_text().split())
            pids.append(pid)
        except (FileNotFoundError, ProcessLookupError, StopIteration):
            continue
    # ru_maxrss is a process high-water mark; tree RSS is an actual snapshot,
    # not misrepresented as a simultaneously observed tree peak.
    return {"process_tree_rss_bytes": rss, "process_tree_pids": pids,
            "maxrss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "cuda_max_allocated": torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else 0,
            "cuda_max_reserved": torch.cuda.max_memory_reserved(device) if torch.device(device).type == "cuda" else 0,
            "disk_free": shutil.disk_usage(DEFAULT_ROOT).free,
            "inodes_free": os.statvfs(DEFAULT_ROOT).f_favail}


def execute(args):
    run,manifest,configs=load_run(args.run_dir)
    if experiment_mode(manifest.get("execution")):
        enabled(manifest["execution"])
        if args.microbatch!=128 or torch.device(args.device).type!="cuda":
            raise ValueError("Formal experiment requires CUDA and micro128")
        experiment_preflight(args,run,manifest,select_configs(configs,getattr(args,"config_ids",None)))
        with gpu_lock(run,args.device):
            return _execute(args)
    if not getattr(args,"admission",None):
        raise ValueError("Legacy execution requires --admission")
    if getattr(args,"config_ids",None):
        raise ValueError("Batch selection requires the experiment profile")
    admission=read_json(args.admission)
    if manifest.get("execution") is not None:
        execution=manifest["execution"]
        enabled(execution)
        if args.microbatch!=128 or torch.device(args.device).type!="cuda":
            raise ValueError("Optimized formal campaign requires explicit CUDA and fixed micro128")
        if (admission.get("execution_profile_id")!=PROFILE or admission.get("execution_hash")!=digest(execution)
            or admission.get("policy_hash")!=execution["space_policy_hash"]
            or admission.get("code_hash")!=code_fingerprint()
            or any(admission.get(k)!="pass" for k in ("independent_verification","independent_code_review","resource_calibration"))):
            raise ValueError("New code/profile/policy-specific independent admission required")
        for kind in ("verification","review","calibration"):
            record=admission["evidence"][kind]
            if file_hash(record["path"])!=record["sha256"]:
                raise ValueError("Changed admission evidence")
        if manifest["status"] in {"resource_paused","commit_durability_unknown"} and not args.resume:
            raise ValueError("Paused/uncertain campaign requires explicit audited --resume")
    resource_review=read_json(args.resource_review) if getattr(args,"resource_review",None) else None
    with gpu_lock(run,args.device,resource_review=resource_review):
        return _execute(args)


def _execute(args):
    run, manifest, configs = load_run(args.run_dir)
    light=experiment_mode(manifest.get("execution"))
    selected_rows=select_configs(configs,getattr(args,"config_ids",None))
    selected_ids={c["config_id"] for c in selected_rows}
    if light and any(c["matrix"]=="extension" for c in selected_rows) and any(
            c["matrix"]=="main" and c["status"]!="completed" and c["config_id"] not in selected_ids for c in configs):
        raise ValueError("Finish the main matrix before scheduling extension-only batches")
    if light:
        experiment_preflight(args,run,manifest,selected_rows)
    else:
        admission = read_json(args.admission)
        require_version(admission)
        if admission.get("code_hash") != code_fingerprint() or any(admission.get(k) != "pass" for k in
                ("independent_verification", "independent_code_review", "resource_calibration")):
            raise ValueError("Independent verification/review/resource admission required")
        if set(admission.get("models", [])) != set(MODEL_SPECS):
            raise ValueError("Resource admission must cover all four models")
        if not args.confirm_execute:
            raise ValueError("Explicit --confirm-execute is required")
        if admission.get("required_free_bytes", 0) <= 0 or admission.get("required_free_inodes", 0) <= 0:
            raise ValueError("Admission must specify positive measured disk/inode budgets")
        if shutil.disk_usage(run).free < admission["required_free_bytes"]:
            raise RuntimeError("Insufficient calibrated disk budget")
        if os.statvfs(run).f_favail < admission["required_free_inodes"]:
            raise RuntimeError("Insufficient calibrated inode budget")
    configure(args.device)
    ensure_sources(manifest)
    eval_review=read_json(args.resource_review) if getattr(args,'resource_review',None) else None
    if args.resume and not light:
        for row in configs:
            if row['status']=='failed' and all(layer_done(run,row,layer) for layer in row['layers']):
                verify_evaluation_retries(run,manifest,frozen_config(row),eval_review)
    manifest["status"] = "running"
    manifest["hardware"] = hardware_info(args.device)
    if light:
        manifest["budget_report_hash"] = file_hash(args.budget_report)
        manifest["last_batch_ids"] = [c["config_id"] for c in selected_rows]
    else:
        manifest["admission_hash"] = file_hash(args.admission)
    atomic_json(run / "run_manifest.json", manifest)
    event(run, "execution_start", budget_report_hash=manifest.get("budget_report_hash"),
        admission_hash=manifest.get("admission_hash"), config_ids=sorted(selected_ids), microbatch=args.microbatch)
    mutable = {c["config_id"]: c for c in configs}
    if args.resume:
        for c in configs:
            if light:
                if c["config_id"] in selected_ids and c["status"] in {"running","interrupted"}:
                    c["status"]="pending"
                    c.pop("error",None)
                continue
            if c['status'] in {'resource_paused','oom','interrupted','failed'} and all(layer_done(run,c,layer) for layer in c['layers']):
                c['status']='pending'  # Only classified/reviewed eval faults reach a new attempt.
                continue
            if c["status"]=="resource_paused":
                c["status"]="pending"
            if c["status"] in {"oom", "interrupted"} and c["attempt"] < 3:
                c["attempt"] += 1
                c["status"] = "pending"
                c.pop("error", None)
                event(run, "resource_retry", config_id=c["config_id"], attempt=c["attempt"], microbatch=args.microbatch)
    active = None
    def update_config(config, status, error=None):
        row = mutable[config["config_id"]]
        row["status"] = status
        if error:
            row["error"] = str(error)
        write_jsonl(run / "configs.jsonl", configs)
    try:
        # Finish the main matrix before any extension. Within a phase, collect
        # one layer's train/valid cache, unload the LM, then train all its jobs.
        for phase in ("main", "extension"):
            for model_id in MODEL_SPECS:
                for corpus in ("wikitext", "c4"):
                    selected = [frozen_config(c) for c in configs if c["config_id"] in selected_ids and c["model"] == model_id and c["corpus"] == corpus and c["matrix"] == phase]
                    if not selected:
                        continue
                    fingerprint = manifest["models"][model_id]
                    for layer in selected[0]["layers"]:
                        pending = [c for c in selected if mutable[c["config_id"]]["status"] in {"pending", "running", "completed"} and not layer_done(run, c, layer)]
                        if not pending:
                            continue
                        if current() is not None:
                            current().set_active(job=None,raw=[cache_path(run,model_id,corpus,p,layer) for p in ("train","valid")])
                        check_resources(manifest.get("execution"),run,
                            1152*256*(selected[0]["input_dim"]+selected[0]["output_dim"])*2+64*1024**2)
                        lm = None
                        try:
                            lm = load_opt(fingerprint["path"], model_id, args.device)
                            for pool in ("train", "valid"):
                                collect_layer(lm, Path(manifest["pool_root"]) / corpus / pool,
                                    cache_path(run, model_id, corpus, pool, layer), layer, fingerprint,
                                    execution=manifest.get("execution"))
                        except torch.OutOfMemoryError as error:
                            for config in pending:
                                update_config(config, "oom", error)
                            event(run, "collection_oom", model=model_id, corpus=corpus, layer=layer,
                                  resources=resource_snapshot(args.device))
                            if light: raise
                            del lm
                            gc.collect()
                            if torch.device(args.device).type == "cuda":
                                torch.cuda.empty_cache()
                            continue
                        del lm
                        gc.collect()
                        if torch.device(args.device).type == "cuda":
                            torch.cuda.empty_cache()
                        with layer_training_cache(run,manifest,pending[0],layer,args.device) as cache:
                            for config in pending:
                                active = config
                                update_config(config, "running")
                                event(run, "layer_train_start", config_id=config["config_id"], layer=layer)
                                try:
                                    result = train_config(run,manifest,config,layer,args.device,args.microbatch,args.resume,cache=cache,
                                        resume_review=read_json(args.resume_review) if getattr(args,"resume_review",None) else None)
                                except torch.OutOfMemoryError as error:
                                    update_config(config, "oom", error)
                                    event(run, "training_oom", config_id=config["config_id"], layer=layer,
                                          resources=resource_snapshot(args.device))
                                    if light: raise
                                    gc.collect()
                                    if torch.device(args.device).type == "cuda": torch.cuda.empty_cache()
                                    active = None
                                    continue
                                if result["status"]=="resource_paused":
                                    raise SpacePaused("Successful update safely paused; stop entire campaign")
                                event(run, "layer_train_end", config_id=config["config_id"], layer=layer,
                                      status=result["status"], resources=resource_snapshot(args.device))
                                if result["status"] != "completed": update_config(config,result["status"])
                                active = None
                        if not args.retain_cache and all(layer_done(run, c, layer) for c in selected):
                            from experiments.predictor.factorial_cache import prune_layer_cache
                            refs = [predictor_path(run, c) / f"layer_{layer}" for c in selected]
                            if light:
                                refs=cache_prune_references(run,configs,selected,layer)
                                if refs is None:
                                    continue  # A different batch still needs this raw cache for recovery.
                            for pool in ("train", "valid"):
                                result = prune_layer_cache(cache_path(run, model_id, corpus, pool, layer), refs)
                                event(run, "cache_pruned", model=model_id, corpus=corpus, pool=pool, layer=layer, **result)
                    ready = [c for c in selected if mutable[c["config_id"]]["status"] in {"pending", "running", "completed"} and all(layer_done(run, c, layer) for layer in c["layers"])]
                    if not ready:
                        continue
                    if current() is not None: current().set_active(job=None,raw=[])
                    try:
                        lm = load_opt(fingerprint["path"], model_id, args.device)
                    except torch.OutOfMemoryError as error:
                        for config in ready:
                            update_config(config, "oom", error)
                        event(run, "evaluation_model_load_oom", model=model_id, corpus=corpus,
                              resources=resource_snapshot(args.device))
                        if light: raise
                        gc.collect()
                        if torch.device(args.device).type == "cuda":
                            torch.cuda.empty_cache()
                        continue
                    for config in ready:
                        active = config
                        attempt = mutable[config["config_id"]]["attempt"]
                        try:
                            evaluation_complete = True
                            for kind in config["checkpoint_kinds"]:
                                for domain in config["eval_domains"]:
                                    if current() is not None: current().census(boundary=True)
                                    evaluation,reference=evaluate_attempt(run,manifest,lm,config,kind,domain,args.resume,attempt,review=eval_review)
                                    manifest.setdefault('evaluation_results',{}).setdefault(config['config_id'],{})[kind+'/'+domain]=reference
                                    evaluation_complete = evaluation_complete and evaluation["status"] == "completed"
                        except torch.OutOfMemoryError as error:
                            update_config(config, "oom", error)
                            event(run, "evaluation_oom", config_id=config["config_id"], resources=resource_snapshot(args.device))
                            if light: raise
                            gc.collect()
                            if torch.device(args.device).type == "cuda":
                                torch.cuda.empty_cache()
                            active = None
                            continue
                        update_config(config, "completed" if evaluation_complete else "coverage_undefined")
                        active = None
                    del lm
                    gc.collect()
                    if torch.device(args.device).type == "cuda":
                        torch.cuda.empty_cache()
        manifest["status"] = "completed" if all(c["status"] == "completed" for c in configs) else "partial"
    except BaseException as error:
        if isinstance(error,CommitDurabilityUnknown): manifest["status"]="commit_durability_unknown"
        elif isinstance(error,SpacePaused): manifest["status"]="resource_paused"
        else: manifest["status"]="oom" if isinstance(error,torch.OutOfMemoryError) else "interrupted" if isinstance(error,KeyboardInterrupt) else "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        owner=current()
        with (owner.pause_writes() if owner is not None else contextlib.nullcontext()):
            if active: update_config(active,manifest["status"],manifest["error"])
            event(run,"execution_failure",error=manifest["error"],resources=resource_snapshot(args.device))
        raise
    finally:
        manifest["progress"] = progress_counts(run, configs)
        manifest["completed_configs"] = manifest["progress"]["full_configs"]["completed"]
        manifest["pending_configs"] = manifest["progress"]["full_configs"]["pending"]
        manifest["failed_configs"] = manifest["progress"]["full_configs"]["failed"]
        owner=current()
        with (owner.pause_writes() if owner is not None else contextlib.nullcontext()):
            atomic_json(run/"run_manifest.json",manifest)
            atomic_json(run/"progress.json",versioned(**manifest["progress"]))
            event(run,"execution_end",status=manifest["status"],resources=resource_snapshot(args.device))
    return manifest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    pools = sub.add_parser("pools", help="Build six isolated pools from an explicit shard inventory (CPU)")
    pools.add_argument("--sources", required=True, help="JSON {wikitext:{train:[],validation:[],test:[]},c4:{train:[],validation:[]}}")
    pools.add_argument("--tokenizer-path", required=True)
    pools.add_argument("--output-dir", required=True)
    pl = sub.add_parser("plan", help="Freeze 288 main (+192 extension) configs; no GPU execution")
    pl.add_argument("--pool-root", required=True)
    pl.add_argument("--model-root", default="~/models")
    pl.add_argument("--output-dir", required=True, help="outputs/opt_predictor_factorial_v1/<run_id>")
    pl.add_argument("--extensions", action="store_true")
    pl.add_argument("--execution-profile", choices=[PROFILE,EXPERIMENT_PROFILE],default=None)
    pl.add_argument("--execution-options",help="JSON with explicit execution backends/workspace bounds and space_policy")
    for command in ("collect", "train", "evaluate", "execute"):
        sp = sub.add_parser(command)
        sp.add_argument("--run-dir", required=True)
        sp.add_argument("--device", default="cuda")
        sp.add_argument("--resource-review",help="Independent approval for reserve replenishment/I/O audit")
        sp.add_argument("--resume-review",help="Independent pointer-durability audit approval")
        if command != "execute":
            sp.add_argument("--config-id", required=True)
        if command in ("collect", "train"):
            sp.add_argument("--layer", type=int, required=True)
        if command == "collect":
            sp.add_argument("--pool", choices=["train", "valid"], required=True)
        if command in ("train", "execute"):
            sp.add_argument("--microbatch", type=int, default=128)
            sp.add_argument("--resume", action="store_true")
        if command == "evaluate":
            sp.add_argument("--domain", choices=["wikitext", "c4"], required=True)
            sp.add_argument("--checkpoint-kind", choices=["best", "last"], default="best")
        if command == "execute":
            sp.add_argument("--admission", help="Required for legacy profiles only")
            sp.add_argument("--budget-report", help="Measured batch budget/evidence for the experiment profile")
            sp.add_argument("--config-ids", nargs="+", help="Execute only these IDs; preserve the complete matrix")
            sp.add_argument("--confirm-execute", action="store_true")
            sp.add_argument("--retain-cache", action="store_true", help="Opt out of audited per-layer raw-cache pruning (requires extra disk)")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "pools":
        from transformers import AutoTokenizer
        fp = model_fingerprint(args.tokenizer_path)
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
        result = build_pools(tokenizer, read_json(args.sources), args.output_dir, fp["tokenizer_hash"])
    elif args.command == "plan":
        result = plan(args)
    elif args.command == "execute":
        result=execute(args)
    else:
        resource_review=read_json(args.resource_review) if args.resource_review else None
        with gpu_lock(args.run_dir,args.device,resource_review=resource_review):
            if args.command != "execute":
                run, manifest, configs = load_run(args.run_dir)
                configure(args.device)
                ensure_sources(manifest)
                config = find_config(configs, args.config_id)
                fp = manifest["models"][config["model"]]
                if args.command == "train":
                    if args.layer not in config["layers"]:
                        raise ValueError("Layer not in config")
                    result = train_config(run,manifest,config,args.layer,args.device,args.microbatch,args.resume,
                        resume_review=read_json(args.resume_review) if args.resume_review else None)
                else:
                    if current() is not None:
                        raw=[cache_path(run,config["model"],config["corpus"],p,args.layer) for p in ("train","valid")] if args.command=="collect" else []
                        current().set_active(job=None,raw=raw)
                    lm = load_opt(fp["path"], config["model"], args.device)
                    if args.command == "collect":
                        if args.layer not in config["layers"]:
                            raise ValueError("Layer not in config")
                        result = collect_layer(lm, Path(manifest["pool_root"]) / config["corpus"] / args.pool,
                            cache_path(run, config["model"], config["corpus"], args.pool, args.layer), args.layer, fp,
                            execution=manifest.get("execution"))
                    else:
                        result = evaluate_config(lm, Path(manifest["pool_root"]) / args.domain / "eval",
                            predictor_path(run, config), run / "eval" / config["config_id"] / args.checkpoint_kind / args.domain,
                            config,args.checkpoint_kind,fp,execution=manifest.get("execution"),pool_hashes=manifest["pool_hashes"])
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
