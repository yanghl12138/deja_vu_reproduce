"""execution-opt-v1 physical accounting and synchronous space-pause transactions.

No history reclamation/compression. Only the dedicated operational spare can be
shrunk in the one-shot emergency path. Bounds are measured inputs, not defaults
that could accidentally admit a campaign.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import errno
import fcntl
import functools
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import threading
import time
import uuid

from experiments.predictor.factorial_core import canonical, code_fingerprint, digest, file_hash, read_json, versioned

ACTIVE = ContextVar("factorial_space_owner", default=None)
GiB = 1024**3
CAPS = {"F": 256*GiB, "O": 64*GiB, "M": 128*GiB, "E": 64*GiB}
KINDS = ("metadata", "collect_shard", "checkpoint", "finalization", "eval_block", "prune")


class SpacePaused(RuntimeError):
    pass


class StorageFault(RuntimeError):
    pass


def current():
    return ACTIVE.get()


def _mutation_audit(event,args):
    """Observe actual owner-process intent, never grant a whole recursive tree."""
    owner=current()
    if owner is None or not owner._tracking_ready or owner._audit_busy:return
    if event=='factorial.owner_probe':owner._audit_seen=True;return
    paths=[];resolved=[]
    if event=='open':
        if len(args)<3 or not isinstance(args[2],int) or not args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):return
        paths=[(args[0],None)]
    elif event in {'os.rename','os.link'}:
        paths=[(args[0],args[2] if len(args)>2 else None),(args[1],args[3] if len(args)>3 else None)]
    elif event in {'os.remove','os.rmdir'}:paths=[(args[0],args[1] if len(args)>1 else None)]
    elif event=='os.mkdir':paths=[(args[0],args[2] if len(args)>2 else None)]
    elif event=='os.truncate':paths=[(args[0],None)]
    else:return
    owner._audit_busy=True
    try:
        for ordinal,(raw,dir_fd) in enumerate(paths):
            try:
                if isinstance(raw,int):path=Path(os.readlink(f'/proc/self/fd/{raw}'))
                else:
                    path=Path(os.fsdecode(raw))
                    if not path.is_absolute() and dir_fd not in {None,-1}:
                        path=Path(os.readlink(f'/proc/self/fd/{dir_fd}'))/path
                    path=Path(os.path.abspath(path))
            except (TypeError,OSError):continue
            if any(path==root or root in path.parents for root in owner.roots):
                resolved.append(path)
                delta=(1 if event=='os.link' and ordinal==0 else
                       -1 if event in {'os.remove','os.rmdir'} or event=='os.rename' and ordinal==1 else
                       0 if event=='os.rename' and ordinal==0 else None)
                owner._declare_owner_mutation(path,event,link_delta=delta)
        owner._predict_namespace_result(event,resolved,args)
        if event=='os.rename' and paths:
            source=Path(os.path.abspath(os.fsdecode(args[0])))
            target=Path(os.path.abspath(os.fsdecode(args[1])))
            if source.is_dir():
                for name in owner._existing_scope(source,True):
                    owner._owned_mutations.add(name)
                    owner._owned_mutations.add(str(target/Path(name).relative_to(source)))
    finally:owner._audit_busy=False


sys.addaudithook(_mutation_audit)


def _control_writer(function):
    @functools.wraps(function)
    def wrapped(self,*args,**kwargs):
        self._control_depth+=1
        try:return function(self,*args,**kwargs)
        finally:
            self._control_depth-=1
            if self._tracking_ready and not self._depth and not self._control_depth:
                try:self._refresh_controls()
                finally:self._owned_mutations.clear();self._owned_directories.clear();self._inode_metadata_expected.clear()
    return wrapped


@contextmanager
def operation(kind, paths, recursive=False):
    owner = current()
    if owner is None:
        yield
    else:
        try:
            with owner.transaction(kind, paths, recursive):yield
        finally:
            if not owner._depth:
                owner._owned_mutations.clear();owner._owned_directories.clear();owner._inode_metadata_expected.clear()


class BudgetFile:
    def __init__(self,file,owner):
        self.file,self.owner=file,owner
        self.path=Path(file.name).absolute()
        value=identity(os.fstat(file.fileno()))
        if identity(self.path.lstat())[:2]!=value[:2]:raise StorageFault('Writer binding changed while opening')
        self.hasher=owner._prefix_hasher(self.path,value)
        self.size=value[3]
        owner._expect_file(self.path,value,self.hasher,active=True)
    def __getattr__(self,name):return getattr(self.file,name)
    def flush(self):
        self.file.flush()
        self.owner._verify_file(self.path)
    def finish(self):
        self.flush()
        self.owner._expect_file(self.path,identity(os.fstat(self.file.fileno())),self.hasher,active=False,size=self.size)
        self.owner._verify_file(self.path)
    def write(self,data):
        if not (self.owner._depth or self.owner._control_depth):raise RuntimeError('Write escaped its reserved transaction')
        self.owner._declare_owner_mutation(Path(self.file.name).absolute(),'write')
        size=memoryview(data).nbytes
        inode=os.fstat(self.file.fileno())
        key=(inode.st_dev,inode.st_ino)
        end=self.file.tell()+size
        prior=self.owner._write_extents.get(key,inode.st_size)
        extra=max(0,end-prior)
        if self.owner._depth:
            if self.owner._write_bytes+extra>self.owner.bounds[self.owner._write_kind]['bytes_max']:
                self.owner.request_stop('safety_bound_breached:write_extent')
                raise SpacePaused(self.owner.reason)
            self.owner._write_bytes+=extra;self.owner._write_extents[key]=max(prior,end)
        if self.file.tell()!=self.size:raise StorageFault('Non-sequential output needs an explicit content forecast')
        planned=self.hasher.copy();planned.update(data)
        count=self.file.write(data)
        if count!=size:raise OSError(errno.EIO,'Short budgeted file write')
        self.hasher=planned;self.size+=count
        self.owner._expect_file(self.path,identity(os.fstat(self.file.fileno())),self.hasher,active=True,size=self.size)
        return count


@contextmanager
def budget_open(path,mode,**kwargs):
    owner=current()
    if owner is not None and not (owner._depth or owner._control_depth):raise RuntimeError('Output writer has no reserved transaction')
    if owner is not None:kwargs['buffering']=0
    with Path(path).open(mode,**kwargs) as file:
        if owner is None:yield file
        else:
            writer=BudgetFile(file,owner)
            try:yield writer
            finally:writer.finish()


def guarded(kind, parent=False):
    def decorate(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            path = Path(args[0] if args else kwargs[next(iter(kwargs))])
            if parent: path = path.parent
            with operation(kind, [path], recursive=True):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def pause_output(path, error, **fields):
    """Non-training writer pause: preserve partial files; never call it complete."""
    owner=current()
    if owner is None: raise error
    owner.request_stop(str(error))
    value=versioned(status="resource_paused",space_status="space_paused",error=str(error),**fields)
    def submit():
        from experiments.predictor.factorial_core import atomic_json
        atomic_json(path,value)
        fd=os.open(Path(path).parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    if isinstance(error,OSError) and error.errno==errno.EIO:
        owner.record_fault("io_fault",str(error),None,None)
        raise StorageFault("EIO requires independent review; partial output retained") from error
    if isinstance(error,OSError) and error.errno==errno.ENOSPC:
        owner.record_fault("io_fault",str(error),None,None)
        owner.emergency_submit(submit,last_successful_step=None,last_durable_step=None)
    else:
        with owner.pause_writes():submit()
    raise SpacePaused("Output safely paused; full campaign must stop") from error


def disk_probe(path):
    value = os.statvfs(path)
    return value.f_bavail*value.f_frsize, value.f_favail


def identity(value):
    return (value.st_dev,value.st_ino,value.st_mode,value.st_size,value.st_blocks,
            value.st_mtime_ns,value.st_ctime_ns,value.st_nlink)


class SpaceController:
    def __init__(self, root, policy, *, testing=False, probe=disk_probe, allocator=os.posix_fallocate):
        self.root = Path(root).absolute()
        self.policy = json.loads(canonical(policy))
        self.policy_hash = digest(self.policy)
        self.testing, self.probe, self.allocator = testing, probe, allocator
        if not testing and self.policy.get("owner")!="gpu-runner":
            raise ValueError("Campaign policy must freeze its unique gpu-runner owner")
        self.caps = self.policy.get("caps", CAPS)
        if set(self.caps)!=set(CAPS) or any(type(v) is not int or v<=0 for v in self.caps.values()):
            raise ValueError("F/O/M/E caps must be positive integer byte counts")
        if not testing and self.caps != CAPS:
            raise ValueError("Production F/O/M/E caps are frozen")
        for field in ("B_final_upper", "A_peak_bound", "R_peak_bound", "inode_headroom"):
            if not isinstance(self.policy.get(field), int) or self.policy[field] <= 0:
                raise ValueError(f"Measured positive resource bound required: {field}")
        self.bounds = self.policy["transactions"]
        for kind in KINDS:
            for field in ("bytes_max", "inodes_max", "failure_F", "orphan_O", "metadata_M"):
                if not isinstance(self.bounds[kind].get(field),int) or self.bounds[kind][field] < 0:
                    raise ValueError(f"Missing transaction bound {kind}/{field}")
            if self.bounds[kind]["bytes_max"] <= 0 or self.bounds[kind]["inodes_max"] <= 0:
                raise ValueError("Write transactions need nonzero measured work bounds")
        roots = self.policy.get("roots", [str(self.root)])
        self.roots = [Path(p).absolute() for p in roots]
        if str(self.root) not in [str(p) for p in self.roots]:
            raise ValueError("Campaign root must be registered")
        def root_device(path):
            while not path.exists(): path=path.parent
            return path.stat().st_dev
        if len({root_device(p) for p in self.roots}) != 1:
            raise ValueError("Multiple filesystems require independent frozen budgets; cannot pool free space")
        self.control = self.root / ".space"
        self._lock = threading.RLock()
        self._records = {}
        self._inode_paths = {}
        self._children = {}
        self._S,self._R=set(),set()
        self._nested_targets=[]
        self._write_extents={};self._write_bytes=0;self._write_kind=None
        self._verified = {}
        self._headers = {}
        self._recovery_headers = {}
        self._recovery_dependencies = {}
        self._code_hash = code_fingerprint()
        self._status_cache = {}
        self._text_cache = {}
        self._active_job = None
        self._active_raw = []
        self._depth = 0
        self._tx_new = set()
        self._stop = threading.Event()
        self._monitor_exit = threading.Event()
        self._emergency = False
        self._pause_mode = False
        self._emergency_attempted = False
        self.reason = None
        self.counts = {c:0 for c in "SRAOFME"}
        self._token = self._thread = None
        self._owner_fd = self._log_fd = self._spare_fd = None
        self._log_offset = 0
        self.reserve_consumed = False
        self._confirmed = {}
        self._fs_device = self.root.stat().st_dev
        self._owner_thread = threading.get_ident()
        self._tracking_ready=False;self._audit_busy=False;self._audit_seen=False
        self._control_depth=0
        self._owned_mutations=set();self._owned_directories=set();self._inode_metadata_expected={}
        self._expected_results={};self._hash_states={};self._result_verified={}
        self._forensic_paths=set()
        self._unknown_pending=False;self._unknown_evidence=[]
        config_file=self.root/"configs.jsonl"
        self._configs={}
        if config_file.exists():
            for line in config_file.read_text().splitlines():
                item=json.loads(line)
                scientific={k:v for k,v in item.items() if k not in {"status","attempt","error"}}
                self._configs[scientific["config_id"]]=scientific
        if not testing and not self._configs and not self.policy.get("diagnostic_config_hashes"):
            raise ValueError("Space owner needs frozen scientific configs or explicit diagnostic config hashes")
        if not testing and self._configs:
            nominal=sum(len(cfg['layers'])*16*cfg['rank']*(cfg['input_dim']+cfg['output_dim'])
                        for cfg in self._configs.values())
            if self.policy['B_final_upper']<=nominal:
                raise ValueError('Full-campaign upper bound must exceed the weights-only nominal lower bound')
        if any(p.is_symlink() for root in self.roots for p in [root]+list(root.parents)):
            raise ValueError("Registered output roots must not traverse symlinks")
        self._safe(self.root)

    def _safe(self, path):
        path = Path(os.path.abspath(path))
        roots = [r for r in self.roots if path == r or r in path.parents]
        if not roots:
            raise ValueError(f"Unregistered output path: {path}")
        base = max(roots, key=lambda p:len(p.parts))
        for candidate in [base]+list(reversed([p for p in path.parents if p != base and base in p.parents]))+[path]:
            if candidate.exists() or candidate.is_symlink():
                value = candidate.lstat()
                if stat.S_ISLNK(value.st_mode) or value.st_dev != self._fs_device:
                    raise ValueError(f"Escaping symlink/filesystem: {candidate}")
        return path

    def _walk(self, path, recursive=True):
        path = self._safe(path)
        if not path.exists(): return {}
        value = path.lstat()
        if stat.S_ISLNK(value.st_mode): raise ValueError("Output symlink refused")
        answer = {str(path):identity(value)}
        if recursive and stat.S_ISDIR(value.st_mode):
            for child in path.iterdir(): answer.update(self._walk(child, True))
        return answer

    def _scan(self):
        result = {}
        for root in self.roots: result.update(self._walk(root))
        return result

    def _hash_verified(self, path, checksum):
        path = self._safe(path)
        info = identity(path.lstat())
        if self._verified.get(str(path)) != (info,checksum):
            if file_hash(path) != checksum: raise ValueError(f"Invalid protected product: {path}")
            self._verified[str(path)] = (info,checksum)
        return info[:2]

    def _validate_state_header(self, state, final=False):
        ident=state.get("identity",{});execution=ident.get("execution",{})
        if (ident.get("code_hash")!=self._code_hash or execution.get("space_policy_hash")!=self.policy_hash
            or execution.get("execution_profile_id")!="opt-predictor-factorial-execution-opt-v1"):
            raise ValueError("Protected checkpoint execution/policy identity mismatch")
        config=state.get("config",ident.get("config"))
        if not config or ident.get("config")!=config:
            raise ValueError("Protected checkpoint config is not bound")
        if not self.testing:
            if self._configs.get(config.get("config_id"))!=config:
                if not config.get("diagnostic") or digest(config) not in self.policy.get("diagnostic_config_hashes",[]):
                    raise ValueError("Unregistered scientific/diagnostic checkpoint cannot be classified S/R")
            if state.get("layer") not in config["layers"] or (state["input_dim"],state["output_dim"],state["rank"])!=(config["input_dim"],config["output_dim"],config["rank"]):
                raise ValueError("Protected checkpoint dimensions/layer mismatch")
        if not 0<=state.get("step",-1)<=config["max_steps"]:
            raise ValueError("Invalid protected optimizer step")
        if final and state.get("selection_source")!="independent_valid":
            raise ValueError("Unselected/uncommitted payload cannot be classified successful")

    def _validate_eval_metadata(self,path,status):
        folder=path.parent
        parts=folder.relative_to(self.root/'eval').parts
        ident=status['identity'];require={'summary.json','eval_blocks.jsonl','layer_metrics.jsonl'}
        if set(status.get('products',{}))!=require:raise ValueError('Invalid evaluation metadata product set')
        if len(parts)==6 and parts[1]=='jobs' and parts[4]=='attempts':config_id,kind,domain=parts[0],parts[2],parts[3]
        elif len(parts)==4 and parts[1].startswith('attempt_'):config_id,kind,domain=parts[0],parts[2],parts[3]
        elif len(parts)==3:config_id,kind,domain=parts
        else:raise ValueError('Invalid evaluation metadata location')
        if (kind not in {'best','last'} or domain not in {'wikitext','c4'} or ident.get('config_id')!=config_id
            or ident.get('checkpoint_kind')!=kind or ident.get('code_hash')!=self._code_hash):
            raise ValueError('Evaluation metadata path/identity mismatch')
        cfg=self._configs.get(config_id)
        if cfg is None and not self.testing:raise ValueError('Unregistered evaluation configuration')
        if cfg is not None and (ident.get('config_hash')!=digest(cfg) or kind not in cfg['checkpoint_kinds'] or domain not in cfg['eval_domains']):
            raise ValueError('Evaluation metadata scientific configuration mismatch')
        if cfg is not None:
            checkpoints={str(layer):read_json(self.root/'checkpoints'/config_id/f'layer_{layer}'/'status.json')['products'][kind+'.pt']
                         for layer in cfg['layers']}
            if ident.get('checkpoints')!=checkpoints:raise ValueError('Evaluation metadata checkpoint identity mismatch')
        execution=ident.get('execution',{})
        if (execution.get('space_policy_hash')!=self.policy_hash
            or execution.get('execution_profile_id')!='opt-predictor-factorial-execution-opt-v1'):
            raise ValueError('Evaluation metadata execution/policy mismatch')
        run_manifest=self.root/'run_manifest.json'
        if run_manifest.exists():
            frozen=read_json(run_manifest)
            if (ident.get('execution')!=frozen.get('execution')
                or ident.get('pool_hash')!=frozen['pool_hashes'][domain+'/eval']):
                raise ValueError('Evaluation metadata frozen source mismatch')
            if cfg is not None and ident.get('model_hash')!=frozen['models'][cfg['model']]['model_hash']:
                raise ValueError('Evaluation metadata model mismatch')
        signature=(identity(path.lstat()),tuple((name,sha,identity((folder/name).lstat())) for name,sha in sorted(status['products'].items())))
        if self._headers.get(str(path))==signature:return
        for name,checksum in status['products'].items():self._hash_verified(folder/name,checksum)
        summary=read_json(folder/'summary.json')
        if summary.get('identity')!=ident or summary.get('status')!=status['status']:
            raise ValueError('Evaluation summary identity mismatch')
        for name in ('eval_blocks.jsonl','layer_metrics.jsonl'):
            with (folder/name).open() as file:
                for line in file:
                    row=json.loads(line)
                    if (row.get('config_id')!=config_id or row.get('checkpoint_kind')!=kind or row.get('eval_domain')!=domain):
                        raise ValueError('Evaluation row identity mismatch')
        self._headers[str(path)]=signature

    def _references(self, records):
        products, recovery = set(), set()
        for name, value in records.items():
            path = Path(name)
            if path.name != "status.json" or not stat.S_ISREG(value[2]): continue
            if self._status_cache.get(name, (None,None))[0] == value:
                status = self._status_cache[name][1]
            else:
                status = read_json(path)
                self._status_cache[name] = value,status
            if status.get('status') in {'completed','coverage_undefined'} and path.is_relative_to(self.root/'eval'):
                self._validate_eval_metadata(path,status)
                continue  # Verified eval text products remain M, never checkpoint S.
            if status.get("status") in {"completed","selection_undefined"}:
                for relative, checksum in status.get("products",{}).items():
                    target = path.parent/relative
                    if target.name not in {"best.pt","last.pt"} or target.parent != path.parent:
                        raise ValueError("Invalid committed product reference")
                    inode = self._hash_verified(target,checksum)
                    # A trusted status cannot invent S: inspect the submitted identity.
                    signature = (identity(target.lstat()),checksum)
                    if self._headers.get(str(target)) != signature:
                        import torch
                        state = torch.load(target,map_location="cpu",mmap=True,weights_only=False)
                        self._validate_state_header(state,final=True)
                        self._headers[str(target)] = signature
                    products.add(inode)
        if self._active_job:
            pointer = self._active_job/"resume.json"
            if pointer.exists():
                reference = read_json(pointer)
                target = self._active_job/reference["file"]
                if target.parent != self._active_job: raise ValueError("Escaping recovery reference")
                recovery.add(self._hash_verified(target,reference["sha256"]))
                signature=(identity(target.lstat()),reference["sha256"],reference["step"])
                if self._recovery_headers.get(str(target))!=signature:
                    import torch
                    state=torch.load(target,map_location="cpu",mmap=True,weights_only=False)
                    self._validate_state_header(state)
                    if state["step"]!=reference["step"] or any(k not in state for k in ("optimizer","sampler","rng")):
                        raise ValueError("Live pointer is not a complete recovery point")
                    self._recovery_headers[str(target)]=signature
                    self._recovery_dependencies[str(target)]=state.get("best_ref")
                dependency=self._recovery_dependencies.get(str(target))
                if dependency:
                    best=self._active_job/dependency["file"]
                    if best.parent!=self._active_job: raise ValueError("Escaping best recovery reference")
                    recovery.add(self._hash_verified(best,dependency["sha256"]))
                # Previous complete operational slot stays protected. Its bytes
                # are independently readable, not merely inferred from a suffix.
                import torch
                for slot in (0,1):
                    candidate = self._active_job/f"recovery_slot_{slot}.pt"
                    if candidate.exists():
                        signature=identity(candidate.lstat())
                        if self._headers.get(str(candidate))!=signature:
                            state=torch.load(candidate,map_location="cpu",mmap=True,weights_only=False)
                            self._validate_state_header(state)
                            self._headers[str(candidate)]=signature
                        recovery.add(signature[:2])
        return products,recovery

    def _text_metadata(self,path,value):
        cached=self._text_cache.get(str(path))
        if cached and cached[0]==value:return cached[1]
        try:
            import codecs
            with path.open('rb') as file:head=file.read(4096)
            valid=not (b'\x00' in head or head.startswith((b'PK\x03\x04',b'\x93NUMPY')))
            if valid:codecs.getincrementaldecoder('utf-8')().decode(head,final=False)
            if valid and ('.json' in path.name):valid=not head.strip() or head.lstrip().startswith((b'{',b'['))
        except (OSError,UnicodeError):valid=False
        self._text_cache[str(path)]=(value,valid)
        return valid

    def _classify(self, records, references=None):
        products,recovery = self._references(records) if references is None else references
        groups = {}
        for name,value in records.items(): groups.setdefault(value[:2],[]).append((Path(name),value))
        counts = {c:0 for c in "SRAOFME"}
        classes = {}
        priority = {c:i for i,c in enumerate("SRAOFME")}
        for inode,entries in groups.items():
            choices=[]
            for path,value in entries:
                if path in {self.control/"emergency.log",self.control/"spare.bin"}: role="E"
                elif inode in products: role="S"
                elif inode in recovery: role="R"
                elif stat.S_ISDIR(value[2]): role="M"
                elif str(path) in self._tx_new and (".pt" in path.name or path.suffix==".stage"): role="R"
                elif path.suffix==".npy" and any(path==p or p in path.parents for p in self._active_raw): role="A"
                elif path.suffix==".npy" and self.root/"cache" in path.parents: role="O"
                elif ((path.suffix in {".json",".jsonl",".log",".txt",".md",".csv",".lock"}
                       or '.json.tmp' in path.name or '.jsonl.tmp' in path.name)
                      and self._text_metadata(path,value)): role="M"
                else: role="F"
                choices.append(role)
            # E is reserved operational capacity, not a higher-priority alias of
            # an evidence file; aliases to E are rejected rather than reclassified.
            if "E" in choices and len(entries)>1: raise ValueError("Reserve must not alias historical data")
            role=min(choices,key=priority.get)
            counts[role]+=entries[0][1][4]*512
            classes["/".join(map(str,inode))]=dict(role=role,bytes=entries[0][1][4]*512,
                paths=[str(p) for p,_ in entries],nlink=entries[0][1][7])
        return counts,classes

    def census(self, boundary=False):
        with self._lock:
            records=self._scan()
            if boundary and self._records:
                # Owner writes are reconciled in transaction postscans. Anything
                # else is an external/unknown change, not silently adopted.
                changed={p for p in set(records)|set(self._records) if records.get(p)!=self._records.get(p)}
                if changed:self._flag_unknown({p:(self._records.get(p),records.get(p)) for p in changed})
            if code_fingerprint()!=self._code_hash:
                raise ValueError("Changed resource controller code identity")
            self._records=records
            self._S,self._R=self._references(records)
            self.counts,self.classes=self._classify(records,(self._S,self._R))
            self._inode_paths={};self._children={}
            for name,value in records.items():
                self._inode_paths.setdefault(value[:2],set()).add(name)
                self._children.setdefault(str(Path(name).parent),set()).add(name)
            return dict(self.counts)

    def _existing_scope(self, path, recursive):
        name=str(path)
        result={name} if name in self._records else set()
        if recursive:
            pending=list(self._children.get(name,()))
            while pending:
                child=pending.pop();result.add(child)
                pending.extend(self._children.get(child,()))
        return result

    def _parents(self, path):
        return [p for p in Path(path).parents if p==self.root or self.root in p.parents]

    def _apply_records(self, updates, refresh_refs=False):
        """O(changed objects) reconciliation; full-tree census remains at boundaries."""
        impacted=set()
        for name,value in updates.items():
            old=self._records.get(name)
            if old is not None:
                impacted.add(old[:2]);self._inode_paths[old[:2]].discard(name)
                if not self._inode_paths[old[:2]]:self._inode_paths.pop(old[:2])
                self._children.get(str(Path(name).parent),set()).discard(name)
            if value is None:self._records.pop(name,None)
            else:
                self._records[name]=value;impacted.add(value[:2])
                self._inode_paths.setdefault(value[:2],set()).add(name)
                self._children.setdefault(str(Path(name).parent),set()).add(name)
        if refresh_refs:
            statuses={name:value for name,value in updates.items() if value is not None and Path(name).name=='status.json'}
            newS,newR=self._references(statuses)
            impacted.update(newS-self._S);impacted.update(newR^self._R)
            self._S.update(newS);self._R=newR
        local={name:self._records[name] for inode in impacted for name in self._inode_paths.get(inode,())}
        _,replacement=self._classify(local,(self._S,self._R))
        for inode in impacted:
            key='/'.join(map(str,inode))
            old=self.classes.pop(key,None)
            if old:self.counts[old['role']]-=old['bytes']
            new=replacement.get(key)
            if new:
                self.classes[key]=new;self.counts[new['role']]+=new['bytes']

    def _prefix_hasher(self,path,value):
        cached=self._hash_states.get(value[:2])
        if cached and cached[0]==value:return cached[1].copy()
        hasher=hashlib.sha256()
        with path.open('rb') as file:
            for chunk in iter(lambda:file.read(1024**2),b''):hasher.update(chunk)
        if identity(path.lstat())!=value:
            self._flag_unknown({str(path):(value,identity(path.lstat()))});raise SpacePaused(self.reason)
        return hasher

    def _expect_file(self,path,value,hasher,active=False,size=None):
        value=list(value)
        if size is not None:value[3]=size
        value=tuple(value)
        self._expected_results[str(path)]=dict(stat=value,sha256=hasher.hexdigest(),active=active,strict=True)
        self._hash_states[value[:2]]=(value,hasher.copy())
        if len(self._hash_states)>4096:self._hash_states.pop(next(iter(self._hash_states)))

    def _result_matches(self,name,value):
        if name not in self._expected_results:return False
        expected=self._expected_results[name]
        if expected is None:return value is None
        if value is None:return False
        before=expected['stat']
        if expected.get('truncate'):return before[:4]==value[:4] and before[7]==value[7]
        if value!=before:
            if expected['strict'] and not self._declared_link_metadata(before,value):return False
            if before[:6]!=value[:6]:return False
            if self._inode_metadata_expected.get(value[:2],before[7])!=value[7]:return False
        if expected.get('sha256') is not None and not expected.get('active'):
            key=(name,value,expected['sha256'])
            if key not in self._result_verified:
                if file_hash(name)!=expected['sha256']:return False
                if identity(Path(name).lstat())!=value:return False
                self._result_verified[key]=True
                if len(self._result_verified)>4096:self._result_verified.pop(next(iter(self._result_verified)))
        return True

    def _verify_file(self,path):
        value=identity(path.lstat()) if path.exists() else None
        if not self._result_matches(str(path),value):
            expected=self._expected_results.get(str(path))
            self._flag_unknown({str(path):(expected.get('stat') if expected else self._records.get(str(path)),value)})
            raise SpacePaused(self.reason)

    def _predict_namespace_result(self,event,paths,args=()):
        if event=='os.truncate' and paths:
            value=list(identity(paths[0].lstat()));value[3]=args[1]
            self._expected_results[str(paths[0])]=dict(stat=tuple(value),sha256=None,active=False,strict=False,truncate=True)
            return
        if event not in {'os.rename','os.link','os.remove','os.rmdir'}:return
        if event in {'os.remove','os.rmdir'}:
            if paths:self._expected_results[str(paths[0])]=None
            return
        if len(paths)!=2:return
        source,target=paths
        if source.is_dir() and event=='os.rename':
            for name in self._existing_scope(source,True):
                old=Path(name);value=identity(old.lstat())
                sha=None
                if stat.S_ISREG(value[2]):
                    if name in self._expected_results:self._verify_file(old)
                    sha=self._prefix_hasher(old,value).hexdigest()
                self._expected_results[str(target/old.relative_to(source))]=dict(stat=value,sha256=sha,active=False,strict=False)
                self._expected_results[name]=None
            return
        if not source.is_file():return
        value=identity(source.lstat())
        known=self._expected_results.get(str(source))
        if known is not None and not getattr(self,'_preserving_foreign',False):
            self._verify_file(source)
            sha=known.get('sha256')
        else:sha=self._prefix_hasher(source,value).hexdigest()
        self._expected_results[str(target)]=dict(stat=value,sha256=sha,active=False,strict=False)
        if event=='os.rename':self._expected_results[str(source)]=None

    def _flag_unknown(self, differences):
        self.request_stop('unknown_filesystem_change')
        self._unknown_pending=True
        self._unknown_evidence.extend(dict(path=name,before=old,observed=new,
            expected_owner_result=self._expected_results.get(name)) for name,(old,new) in differences.items())

    def _declared_link_metadata(self,old,new):
        return (old is not None and new is not None and old[:6]==new[:6]
                and self._inode_metadata_expected.get(old[:2])==new[7])

    def _scope_differences(self, targets):
        observed={};names=set()
        for path,recurse in targets:
            names.update(self._existing_scope(path,recurse))
            observed.update(self._walk(path,recurse))
            for parent in self._parents(path):
                names.add(str(parent))
                if parent.exists():
                    observed[str(parent)]=identity(parent.lstat())
                    # A changed directory is not authority for its new children.
                    names.update(self._children.get(str(parent),()))
                    for child in parent.iterdir():observed[str(child)]=identity(child.lstat())
        differences={}
        for name in names|set(observed):
            old,new=self._records.get(name),observed.get(name)
            if name in self._expected_results:
                if not self._result_matches(name,new):differences[name]=(old,new)
            elif old!=new and not self._declared_link_metadata(old,new):
                if not (name in self._owned_directories and (new is None or stat.S_ISDIR(new[2]))):
                    differences[name]=(old,new)
        return differences

    def _declare_owner_mutation(self,path,event,link_delta=None):
        if not self._tracking_ready:return
        path=self._safe(path)
        internal=self._control_depth and (path in self._forensic_paths or path.parent==self.control and path.name in {
            'ledger.json','ledger.json.tmp','transactions.jsonl','active.json','active.json.tmp','emergency.log','spare.bin'})
        if not self._depth and not internal:return
        if not internal and not any(path==p or recurse and p in path.parents or event=='os.mkdir' and path in p.parents
                                    for p,recurse in self._nested_targets):
            self._flag_unknown({str(path):(self._records.get(str(path)),identity(path.lstat()) if path.exists() else None)})
            raise SpacePaused(self.reason)
        if not getattr(self,'_resolving_unknown',False):
            targets=self._nested_targets if self._depth else [(path,False)]
            differences=self._scope_differences(targets)
            if differences:
                self._flag_unknown(differences)
                raise SpacePaused(self.reason)
        if link_delta is not None and path.exists():
            value=identity(path.lstat())
            if stat.S_ISREG(value[2]):self._inode_metadata_expected[value[:2]]=value[7]+link_delta
        self._owned_mutations.add(str(path))
        self._owned_directories.update(str(p) for p in self._parents(path))
        if event=='os.mkdir':self._owned_directories.add(str(path))

    def _pause_completion_after_unknown(self):
        job=self._active_job
        if job is None or str(job/'status.json') not in self._owned_mutations:return
        status=read_json(job/'status.json')
        if status.get('status') not in {'completed','selection_undefined'}:return
        reference=read_json(job/'resume.json')
        if file_hash(job/reference['file'])!=reference['sha256']:
            raise StorageFault('Unknown change damaged the completed recovery point; independent audit required')
        # The complete payload already exists, but the current transaction must
        # not advertise completion after an unowned write was observed.
        from experiments.predictor.factorial_train import write_status
        self._resolving_unknown=True
        try:
            with self.pause_writes():
                write_status(job/'status.json',versioned(status='resource_paused',space_status='space_paused',
                    identity_hash=status['identity_hash'],step=reference['step'],last_successful_step=reference['step'],
                    last_durable_step=reference['step'],reason='unknown_filesystem_change',
                    preserved_submitted_products=status.get('products',{})))
        finally:self._resolving_unknown=False

    @_control_writer
    def _retain_unknown_files(self,evidence):
        sources=[]
        for name in dict.fromkeys(item['path'] for item in evidence):
            path=Path(name)
            if path.exists() and stat.S_ISREG(path.lstat().st_mode):sources.append(path)
        if not sources:return
        folder=self.control/'unknown'/uuid.uuid4().hex
        manifest=folder/'manifest.json'
        targets=[folder/f'{i}.retained' for i in range(len(sources))]
        self._forensic_paths=set(sources+targets+[folder,folder.parent,manifest])
        self._preserving_foreign=True
        try:
            folder.mkdir(parents=True,exist_ok=False)
            rows=[]
            for source,target in zip(sources,targets):
                checksum=file_hash(source);value=identity(source.lstat())
                os.link(source,target)
                if file_hash(target)!=checksum:raise StorageFault('Foreign evidence changed while retaining')
                rows.append(dict(original=str(source),retained=str(target),observed=value,sha256=checksum))
            with budget_open(manifest,'xb') as file:
                file.write(canonical(versioned(reason='unknown_filesystem_change',files=rows))+b'\n')
                file.flush();os.fsync(file.fileno())
            for directory in [folder,folder.parent,self.control]:
                fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(fd)
                finally:os.close(fd)
        finally:
            self._preserving_foreign=False;self._forensic_paths.clear()

    def _resolve_unknown_for_pause(self):
        if not self._unknown_pending:return
        if not (self._pause_mode or self._emergency):raise SpacePaused(self.reason)
        self._resolving_unknown=True
        try:
            # The stop/evidence is latched BEFORE adopting this census for
            # conservative accounting of the paused run. Never clear that stop.
            evidence=list(self._unknown_evidence)
            self._retain_unknown_files(evidence)
            self.census(boundary=True)
            self._expected_results.clear()
            self._control_record(dict(event='unknown_filesystem_change',requires_review=True,
                changes=evidence[:128],total_changes=len(evidence),change_identity=digest(evidence)))
            self._unknown_pending=False;self._unknown_evidence.clear()
        finally:self._resolving_unknown=False

    def _remaining(self, kind):
        bound=self.bounds[kind]
        return (max(0,self.policy["B_final_upper"]-self.counts["S"])
                +sum(max(0,self.caps[c]-self.counts[c]) for c in "FOM")
                +self.policy["A_peak_bound"]+self.policy["R_peak_bound"]+bound["bytes_max"])

    def _check(self, kind, before_reserve=False):
        bound=self.bounds[kind]
        breached=(self.counts['A']>self.policy['A_peak_bound'] or self.counts['R']>self.policy['R_peak_bound']
                  or self.counts['S']>self.policy['B_final_upper'])
        if breached:
            self.request_stop('safety_bound_breached:actual_S_A_R')
            if not (self._emergency or self._pause_mode):raise SpacePaused(self.reason)
        if not (self._emergency or self._pause_mode):
            if self._stop.is_set(): raise SpacePaused(self.reason)
            emergency_F=self.bounds["checkpoint"]["failure_F"]
            if self.counts["F"]+bound["failure_F"]+emergency_F > self.caps["F"]: raise SpacePaused("F_cap_projection")
            if self.counts["O"]+bound["orphan_O"] > self.caps["O"]: raise SpacePaused("O_cap_projection")
            if self.counts["M"]+bound["metadata_M"]+self.bounds["metadata"]["metadata_M"] > self.caps["M"]: raise SpacePaused("M_cap_projection")
            if not before_reserve and (self.reserve_consumed or self.counts["E"] < self.caps["E"]):
                raise SpacePaused("emergency_reserve_not_full")
        free,inodes=self.probe(self.root)
        required=bound["bytes_max"] if self._emergency or self._pause_mode else self._remaining(kind)
        if before_reserve: required+=max(0,self.caps["E"]-self.counts["E"])
        if free < required: raise SpacePaused("filesystem_headroom")
        if inodes < self.policy["inode_headroom"]+bound["inodes_max"]: raise SpacePaused("inode_headroom")

    def request_stop(self, reason):
        self.reason=self.reason or str(reason)
        self._stop.set()

    @_control_writer
    def _control_record(self, value):
        payload=canonical(versioned(**value))+b"\n"
        if self._log_fd is None or self._log_offset+len(payload)>self._log_size:
            print("Emergency control log unavailable/full",file=sys.stderr)
            raise StorageFault("Emergency control log unavailable/full")
        self._declare_owner_mutation(self.control/'emergency.log','pwrite')
        old=os.pread(self._log_fd,self._log_size,0)
        planned=old[:self._log_offset]+payload+old[self._log_offset+len(payload):]
        os.pwrite(self._log_fd,payload,self._log_offset)
        os.fsync(self._log_fd)
        self._expect_file(self.control/'emergency.log',identity(os.fstat(self._log_fd)),hashlib.sha256(planned))
        self._log_offset+=len(payload)
        if self._records:
            self._apply_records({str(self.control/"emergency.log"):identity(os.fstat(self._log_fd))})

    @_control_writer
    def _write_control(self, name, value):
        # These two small files are charged to the enclosing transaction's M
        # control allowance; they deliberately do not call guarded atomic_json.
        path=self.control/name
        tmp=path.with_name(path.name+".tmp")
        with budget_open(tmp,"wb") as f:
            f.write(canonical(versioned(**value))+b"\n");f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        fd=os.open(self.control,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)

    @_control_writer
    def _journal(self, value):
        path=self.control/"transactions.jsonl"
        with budget_open(path,"ab") as f:
            f.write(canonical(versioned(**value))+b"\n");f.flush();os.fsync(f.fileno())

    def _refresh_controls(self):
        # Explicit known owner changes, not an excuse to refresh arbitrary paths.
        updates={}
        for path in [self.control,self.root,self.control/"ledger.json",self.control/"transactions.jsonl",
                     self.control/"ledger.json.tmp",self.control/"active.json",self.control/"active.json.tmp",
                     self.control/"emergency.log",self.control/"spare.bin"]:
            updates[str(path)]=identity(path.lstat()) if path.exists() else None
        if self._tracking_ready:
            differences={name:(self._records.get(name),value) for name,value in updates.items()
                if (name in self._expected_results and not self._result_matches(name,value))
                or (name not in self._expected_results and self._records.get(name)!=value
                    and name not in self._owned_directories)}
            if differences:
                self._flag_unknown(differences)
                raise SpacePaused(self.reason)
        self._apply_records(updates)

    def _active_paths(self, raw):
        paths=[self._safe(p) for p in raw]
        if len(paths)>2 or len(set(paths))!=len(paths):
            raise ValueError("Only one layer's train/valid raw pair may be active")
        if not self.testing and paths:
            parts=[p.relative_to(self.root/"cache").parts for p in paths]
            if (len(parts)!=2 or any(len(p)!=4 for p in parts)
                or {p[2] for p in parts}!={"train","valid"}
                or len({(p[0],p[1],p[3]) for p in parts})!=1 or not parts[0][3].startswith('layer_')):
                raise ValueError("Invalid active layer raw scope")
        return paths

    def _load_active(self):
        active=self.control/"active.json"
        if active.exists():
            self._safe(active)
            data=read_json(active)
            self._active_job=self._safe(data["job"]) if data.get("job") else None
            self._active_raw=self._active_paths(data.get("raw",[]))

    def open(self, replenishment_approval=None):
        self._load_active()
        self.census()
        self._check("metadata",before_reserve=True)
        self.control.mkdir(exist_ok=True)
        self._owner_fd=os.open(self.control/"owner.lock",os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        try:
            fcntl.flock(self._owner_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(self._owner_fd);self._owner_fd=None
            raise RuntimeError("Campaign resource owner already active")
        try:
            policy_path=self.control/"policy.json"
            if policy_path.exists():
                if read_json(policy_path)!=self.policy: raise ValueError("Frozen space policy mismatch")
            else:
                with policy_path.open("xb") as f:
                    f.write(canonical(self.policy)+b"\n");f.flush();os.fsync(f.fileno())
            self._load_active()
            self.census()
            self._check("metadata",before_reserve=True)
            self._log_size=4096 if self.testing else 1024**2
            if self.caps["E"]<=self._log_size:raise ValueError("Reserve must include spare and control log")
            for name,size,attribute in [("emergency.log",self._log_size,"_log_fd"),
                                        ("spare.bin",self.caps["E"]-self._log_size,"_spare_fd")]:
                path=self.control/name
                fresh=not path.exists()
                fd=os.open(path,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
                setattr(self,attribute,fd)
                if fresh:self.allocator(fd,0,size)
                if fresh:os.fsync(fd)
            raw=os.pread(self._log_fd,self._log_size,0).split(b"\0",1)[0]
            self._log_offset=len(raw)
            history=[json.loads(line) for line in raw.splitlines() if line]
            needs_review=next((r.get("requires_review") for r in reversed(history) if "requires_review" in r),False)
            if needs_review:
                if (not replenishment_approval or replenishment_approval.get("policy_hash")!=self.policy_hash
                    or replenishment_approval.get("code_hash")!=self._code_hash
                    or replenishment_approval.get("verdict")!="pass" or not replenishment_approval.get("reviewer")):
                    raise SpacePaused("Independent I/O/pointer review required before resource resume")
                self._control_record(dict(event="io_review_accepted",requires_review=False,approval_hash=digest(replenishment_approval)))
            self.reserve_consumed=bool(history and next((r.get("consumed") for r in reversed(history) if "consumed" in r),False))
            available=sum(os.fstat(fd).st_blocks*512 for fd in (self._log_fd,self._spare_fd))
            if self.reserve_consumed or available<self.caps["E"]:
                if (not replenishment_approval or replenishment_approval.get("policy_hash")!=self.policy_hash
                    or replenishment_approval.get("code_hash")!=self._code_hash or not replenishment_approval.get("reviewer")
                    or replenishment_approval.get("verdict")!="pass"):
                    raise SpacePaused("Reserve replenishment and independent approval required")
                self.allocator(self._spare_fd,0,self.caps["E"]-self._log_size)
                os.fsync(self._spare_fd)
                self.reserve_consumed=False
                self._control_record(dict(event="replenished",consumed=False,approval_hash=digest(replenishment_approval)))
            if sum(os.fstat(fd).st_blocks*512 for fd in (self._log_fd,self._spare_fd))<self.caps["E"]:
                raise SpacePaused("Sparse/unallocated emergency reserve refused")
            self.census()
            self._check("metadata")
            self._token=ACTIVE.set(self)
            self._tracking_ready=True
            sys.audit('factorial.owner_probe')
            if not self._audit_seen:raise RuntimeError('Owner mutation audit tracking is unavailable')
            self._owned_mutations.clear();self._owned_directories.clear();self._inode_metadata_expected.clear()
            self._thread=threading.Thread(target=self._monitor,daemon=True)
            self._thread.start()
            return self
        except BaseException:
            self.close()
            raise

    def _monitor(self):
        while not self._monitor_exit.wait(.5):
            try:
                with self._lock:self._check("checkpoint")
            except BaseException as error:self.request_stop(error)

    def close(self):
        self._tracking_ready=False
        self._monitor_exit.set()
        if self._thread:self._thread.join()
        if self._token is not None:ACTIVE.reset(self._token);self._token=None
        for attribute in ("_log_fd","_spare_fd","_owner_fd"):
            fd=getattr(self,attribute)
            if fd is not None:os.close(fd);setattr(self,attribute,None)

    def __enter__(self):return self.open()
    def __exit__(self,*args):self.close()

    def set_active(self, job=None, raw=None):
        with self._lock:
            self.census(boundary=True)
            old_job,old_raw=self._active_job,self._active_raw
            self._active_job=self._safe(job) if job is not None else None
            if raw is not None:self._active_raw=self._active_paths(raw)
            try:
                self._S,self._R=self._references(self._records)
                self.counts,self.classes=self._classify(self._records,(self._S,self._R))
                self._check("metadata")
                self._write_control("active.json",dict(job=str(self._active_job) if self._active_job else None,
                    raw=[str(p) for p in self._active_raw]))
                self._refresh_controls()
            except BaseException as error:
                self._active_job,self._active_raw=old_job,old_raw
                self._S,self._R=self._references(self._records)
                self.counts,self.classes=self._classify(self._records,(self._S,self._R))
                self.request_stop("active_boundary_resource_stop:"+str(error))
                raise

    def before_update(self):
        try:
            with self._lock:self._check("checkpoint")
        except SpacePaused as error:self.request_stop(error)
        return not self._stop.is_set()

    def after_update(self):
        return self.before_update()

    @contextmanager
    def transaction(self, kind, paths, recursive=False):
        try:
            with self._transaction(kind,paths,recursive):yield
        finally:
            if not self._depth:
                self._owned_mutations.clear();self._owned_directories.clear();self._inode_metadata_expected.clear()

    @contextmanager
    def _transaction(self, kind, paths, recursive=False):
        if threading.get_ident()!=self._owner_thread:raise RuntimeError("Only resource owner may write")
        targets=[(self._safe(p),recursive) for p in paths]
        if self._depth:
            self._nested_targets.extend(targets)
            def inflight():
                free,inodes=self.probe(self.root)
                if free<self.bounds["metadata"]["bytes_max"] or inodes<self.bounds["metadata"]["inodes_max"]:
                    self.request_stop("inflight_external_space_pressure")
                    raise SpacePaused(self.reason)
            with self._lock:inflight()
            yield
            with self._lock:inflight()
            return
        with self._lock:
            self._owned_mutations.clear();self._owned_directories.clear();self._inode_metadata_expected.clear()
            self._expected_results.clear()
            self._resolve_unknown_for_pause()
            differences=self._scope_differences(targets)
            if differences:
                self._flag_unknown(differences)
                self._resolve_unknown_for_pause()
            try:self._check(kind)
            except SpacePaused as error:self.request_stop(error);raise
            before_total=sum(self.counts.values());before_inodes=len(self.classes)
            tx=uuid.uuid4().hex
            self._depth=1;self._nested_targets=targets
            self._write_extents={};self._write_bytes=0;self._write_kind=kind
            try:
                self._journal(dict(event="reserve",transaction=tx,kind=kind,bound=self.bounds[kind]))
                self._refresh_controls()
            except BaseException as error:
                self._depth=0;self.request_stop(str(error));raise
        error=None
        try:
            yield
        except BaseException as caught:
            error=caught
            raise
        finally:
            with self._lock:
                differences=self._scope_differences(self._nested_targets)
                if differences:
                    if any(old is None and new is not None and name in self._owned_mutations
                           and new[4]*512>self.bounds[kind]['bytes_max']
                           for name,(old,new) in differences.items()):
                        self.request_stop('safety_bound_breached')
                    self._flag_unknown(differences)
                    self._pause_completion_after_unknown()
                updates={}
                for path,recurse in self._nested_targets:
                    for name in self._existing_scope(path,recurse):updates[name]=None
                    updates.update(self._walk(path,recurse))
                    for parent in self._parents(path):
                        updates[str(parent)]=identity(parent.lstat()) if parent.exists() else None
                changed={name for name,value in updates.items() if self._records.get(name)!=value}
                self._depth=0;self._nested_targets=[];self._tx_new=set()
                authorized={name:updates[name] for name in changed if self._result_matches(name,updates[name])
                    or name not in self._expected_results and self._declared_link_metadata(self._records.get(name),updates[name])
                    or name in self._owned_directories and (updates[name] is None or stat.S_ISDIR(updates[name][2]))}
                self._apply_records(authorized,refresh_refs=True)
                if error is not None:self.request_stop(type(error).__name__+":"+str(error))
                try:
                    self._journal(dict(event="reconcile",transaction=tx,kind=kind,changed=sorted(changed),counts=self.counts,
                                       error=str(error) if error else None))
                    self._write_control("ledger.json",dict(policy_hash=self.policy_hash,counts=self.counts,
                        reservation=None,stop=self._stop.is_set(),reason=self.reason))
                    self._refresh_controls()
                except BaseException as control_error:
                    self.request_stop("control_reconcile_io_fault")
                    if error is None:raise
                    print(f"Preserving original failure {error}; ledger failure={control_error}",file=sys.stderr)
                delta=max(0,sum(self.counts.values())-before_total)
                delta_inodes=max(0,len(self.classes)-before_inodes)
                breached=delta>self.bounds[kind]["bytes_max"] or delta_inodes>self.bounds[kind]["inodes_max"]
                if breached:self.request_stop("safety_bound_breached")
                if error is None:
                    if breached:raise SpacePaused("safety_bound_breached")
                    self._check(kind)

    @contextmanager
    def pause_writes(self):
        previous=self._pause_mode
        self._pause_mode=True
        try:yield
        finally:self._pause_mode=previous

    def confirm_pointer(self, folder, reference):
        self._confirmed[str(Path(folder).absolute())]=dict(reference)

    def record_fault(self, event, error, successful, durable):
        self.request_stop(event)
        try:
            self._control_record(dict(event=event,error=error,last_successful_step=successful,
                last_durable_step=durable,requires_review=event in {"io_fault","commit_durability_unknown"}))
        except BaseException as failure:
            print(f"Resource control log failed: {failure}; original={event}: {error}",file=sys.stderr)
            raise StorageFault("Control log unavailable; nonzero stop and filesystem audit required") from failure

    @_control_writer
    def emergency_submit(self, callback, *, last_successful_step, last_durable_step):
        if self._emergency_attempted:raise StorageFault("Only one emergency submission is allowed")
        self._emergency_attempted=True
        self.request_stop("ENOSPC")
        self._control_record(dict(event="ENOSPC",last_successful_step=last_successful_step,
                                  last_durable_step=last_durable_step,consumed=True))
        need=self.bounds["checkpoint"]["bytes_max"]+self.bounds["metadata"]["bytes_max"]
        size=os.fstat(self._spare_fd).st_size
        if size<need:raise StorageFault("Emergency reserve insufficient; previous pointer remains authoritative")
        # Only this operational spare is released, never a historical payload.
        os.ftruncate(self._spare_fd,size-need);os.fsync(self._spare_fd)
        self.reserve_consumed=True
        self._apply_records({str(self.control/"spare.bin"):identity(os.fstat(self._spare_fd))})
        self._emergency=True
        try:
            self._control_record(dict(event="emergency_submit_prepared",last_successful_step=last_successful_step,
                                      last_durable_step=last_durable_step,consumed=True))
            callback()
        except BaseException as error:
            confirmed=self._confirmed.get(str(self._active_job),{})
            actual=confirmed.get("step") if confirmed.get("step")==last_successful_step else last_durable_step
            try:
                self._control_record(dict(event="emergency_failed_or_postcommit_io_fault",last_successful_step=last_successful_step,
                                          last_durable_step=actual,error=str(error),consumed=True,requires_review=True))
            except BaseException as log_error:
                print(f"Emergency failure log unavailable: {log_error}; original={error}",file=sys.stderr)
                if hasattr(error,"evidence") and hasattr(error,"reference"):raise error
                raise StorageFault("Emergency/control failure; nonzero stop, no fabricated event") from log_error
            if hasattr(error,"evidence") and hasattr(error,"reference"):raise
            raise StorageFault("Emergency save/control failed; audit the actual visible pointer and preserved points") from error
        finally:self._emergency=False
