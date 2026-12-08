"""Opt-in execution-opt-v1: immutable single-layer caches and local target reuse."""
from __future__ import annotations

from collections import OrderedDict
import os
import shutil
from pathlib import Path
import weakref

import numpy as np
import torch
import torch.nn.functional as F

from experiments.predictor.factorial_core import configure, digest, file_hash, finite, read_json, require_version, stable_topk
from experiments.predictor.factorial_data import audit_pools

PROFILE = "opt-predictor-factorial-execution-opt-v1"
EXPERIMENT_PROFILE = "opt-predictor-factorial-experiment-v1"
GiB = 1024**3


def experiment_mode(execution):
    return execution is not None and execution.get("execution_profile_id") == EXPERIMENT_PROFILE


class ResourceStop(KeyboardInterrupt):
    """Stop without claiming that the current in-memory state was saved."""


def check_resources(execution, path, next_bytes=0):
    """Light profile only: reserve the next write plus a floor, not a ledger."""
    if not experiment_mode(execution):
        return
    path = Path(path)
    while not path.exists():
        path = path.parent
    floor = execution.get("disk_floor_bytes", 100*GiB)
    if shutil.disk_usage(path).free < floor + next_bytes or os.statvfs(path).f_favail < 1024:
        raise ResourceStop("Resource boundary: insufficient next-write space/inodes; use last confirmed checkpoint")
    pending, rss = [os.getpid()], 0
    while pending:
        pid = pending.pop()
        try:
            lines = Path(f"/proc/{pid}/status").read_text().splitlines()
            rss += next(int(line.split()[1])*1024 for line in lines if line.startswith("VmRSS:"))
            pending.extend(int(p) for p in Path(f"/proc/{pid}/task/{pid}/children").read_text().split())
        except (FileNotFoundError, ProcessLookupError, StopIteration):
            continue
    if rss > 27*GiB or (torch.cuda.is_initialized() and torch.cuda.memory_reserved() > 22*GiB):
        raise ResourceStop("Resource boundary: RSS/GPU safety line exceeded; use last confirmed checkpoint")
MMAP_PAIR_LIMIT = 8
MMAP_BYTES_LIMIT = 128*1024**2
_LIVE_LMS = weakref.WeakSet()
_LIVE_STORES = weakref.WeakSet()
_MMAP_CLOCK = 0


def mmap_room(size):
    """One process-wide bounded window, shared by train/valid stores."""
    stores=[s for s in _LIVE_STORES if not s.closed and s.backend=="mmap"]
    while (sum(len(s._pairs) for s in stores)>=MMAP_PAIR_LIMIT
           or sum(s._pair_bytes for s in stores)+size>MMAP_BYTES_LIMIT):
        victims=[(s._touch[index],s,index) for s in stores for index in s._pairs]
        if not victims:raise ValueError("Shard pair exceeds mmap window")
        _,store,index=min(victims,key=lambda item:item[0])
        store._release_pair(index)


def enabled(execution):
    if execution is None:
        return False
    if execution.get("execution_profile_id") not in {PROFILE, EXPERIMENT_PROFILE}:
        raise ValueError("Unknown execution profile")
    if experiment_mode(execution) and (type(execution.get("disk_floor_bytes")) is not int or execution["disk_floor_bytes"] < 100*GiB):
        raise ValueError("Experiment profile requires at least 100GiB disk floor")
    if execution.get("cache_backend") not in {"device", "mmap"}:
        raise ValueError("Explicit device/mmap cache backend required")
    if execution.get("bank_backend") not in {"device", "buffer"}:
        raise ValueError("Explicit device/buffer bank backend required")
    for field,value in {"microbatch":128,"native_cache_dtype":"float16","targets_reuse":True,"block_metrics_reuse":True}.items():
        if execution.get(field,value)!=value:
            raise ValueError(f"Execution profile fixes {field}={value}")
    return True


def register_lm(model):
    _LIVE_LMS.add(model)
    return model


def assert_no_device_cache():
    if any(not s.closed and s.device.type == "cuda" for s in _LIVE_STORES):
        raise RuntimeError("Release layer device caches before loading an LM/evaluating")


def execution_device(device):
    device=torch.device(device)
    if device.type=="cuda":
        configure(device)
        if device.index is None:device=torch.device("cuda",torch.cuda.current_device())
    return device


def device_capacity(device, payload, workspace_bound):
    if torch.device(device).type != "cuda":
        return
    configure(device)
    if workspace_bound is None or workspace_bound <= 0:
        raise ValueError("Measured positive workspace bound required for device cache")
    torch.cuda.empty_cache()  # Release only unreferenced/reconstructible allocator blocks.
    total = torch.cuda.get_device_properties(device).total_memory
    limit = min(22 * GiB, total - 2 * GiB)
    used = max(torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device))
    if used + payload + workspace_bound > limit:
        raise RuntimeError("Device cache capacity exceeded; explicitly select mmap/buffer in a new execution identity")


class FileBinding:
    """Read-only fstat/path binding. Never refresh a changed identity in place."""
    def __init__(self, path, expected_hash=None):
        self.path = Path(path)
        self.fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            self.identity = self.stat_tuple(os.fstat(self.fd))
            self.check()
            if expected_hash is not None and file_hash(self.path) != expected_hash:
                raise ValueError(f"File hash mismatch: {self.path}")
            self.check()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def stat_tuple(stat):
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def check(self):
        if self.fd is None:
            raise ValueError("Closed file binding")
        try:
            if (self.stat_tuple(os.fstat(self.fd)) != self.identity
                or self.stat_tuple(self.path.lstat()) != self.identity):
                raise ValueError(f"Changed file binding: {self.path}")
        except OSError as error:
            raise ValueError(f"Changed file binding: {self.path}") from error

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class LayerStore:
    """One immutable layer/pool; views have independent subset mappings.

    mmap owns at most eight pairs/128MiB. device owns only original FP16 data;
    all caller-visible batches are copies converted to FP32 at micro granularity.
    """
    def __init__(self, folder, backend, device="cpu", workspace_bound=None, expected=None):
        self.folder = Path(folder).resolve()
        self.backend = backend
        self.device = execution_device(device if backend == "device" else "cpu")
        self.closed = False
        self._pairs = OrderedDict()
        self._touch = {}
        self._pair_bytes = 0
        self._x = self._a = None
        self._manifest = FileBinding(self.folder / "layer_manifest.json")
        self._files = {}
        try:
            self._meta=read_json(self.folder/"layer_manifest.json")
            require_version(self._meta)
            if digest({k:v for k,v in self._meta.items() if k!="manifest_hash"})!=self._meta["manifest_hash"]:
                raise ValueError("Layer manifest fingerprint mismatch")
            pool = self._meta["pool_manifest"]
            if (pool["pool"] not in {"train", "valid"}
                or digest({k:v for k,v in pool.items() if k != "pool_hash"}) != pool["pool_hash"]
                or self._meta["pool_hash"] != pool["pool_hash"]
                or self._meta["seq_len"] != pool["seq_len"]):
                raise ValueError("Invalid source pool identity")
            for field,value in (expected or {}).items():
                if self._meta.get(field) != value:
                    raise ValueError(f"Authoritative cache identity mismatch: {field}")
            self._manifest.check()
            audit_pools([pool])
            starts={};ends=[];total=0
            self._shards=self._meta["shards"]
            for shard in self._shards:
                if (shard["start"]!=total or shard["count"]!=len(shard["block_ids"])*self._meta["seq_len"]
                    or shard["token_indices"]!=list(range(self._meta["seq_len"]))):
                    raise ValueError("Shard/token alignment mismatch")
                for j,bid in enumerate(shard["block_ids"]):
                    if bid in starts:raise ValueError("Duplicate cached block")
                    starts[bid]=total+j*self._meta["seq_len"]
                total+=shard["count"];ends.append(total)
            if total<=0 or set(starts)!={b["block_id"] for b in pool["blocks"]}:
                raise ValueError("Pool/cache block alignment mismatch")
            self._starts=np.array([starts[b["block_id"]] for b in pool["blocks"]],dtype=np.int64)
            self._ends=np.array(ends,dtype=np.int64)
            self._count=total
            self.key = (self._meta["model_hash"], self._meta["tokenizer_hash"], pool["corpus"],
                        self._meta["layer"], pool["pool_hash"], self._meta["manifest_hash"], "float16", backend)
            if backend not in {"device", "mmap"}:
                raise ValueError("Unknown cache backend")
            if backend == "device":
                if self.device.type == "cuda" and any(next(m.parameters()).device.type == "cuda" for m in _LIVE_LMS):
                    raise RuntimeError("LM still resident; unload it before layer device cache")
                device_capacity(self.device, self._count * (self._meta["input_dim"]+self._meta["output_dim"]) * 2,
                                workspace_bound)
                self._x = torch.empty((self._count, self._meta["input_dim"]), dtype=torch.float16, device=self.device)
                self._a = torch.empty((self._count, self._meta["output_dim"]), dtype=torch.float16, device=self.device)
            for index, shard in enumerate(self._shards):
                size = shard["count"] * (self._meta["input_dim"]+self._meta["output_dim"]) * 2
                if backend == "mmap" and size > MMAP_BYTES_LIMIT:
                    raise ValueError("Shard pair exceeds the 128MiB mmap layout bound")
                for kind in ("features", "importance"):
                    info = shard[kind]
                    path = self.folder / info["file"]
                    if path.parent != self.folder:
                        raise ValueError("Cache shard path escaped layer")
                    with_binding = FileBinding(path, info["sha256"])
                    arr=None
                    try:
                        if backend=="mmap":mmap_room(size)
                        arr = np.load(path, mmap_mode="r")
                        width=self._meta["input_dim"] if kind=="features" else self._meta["output_dim"]
                        if arr.dtype!=np.float16 or arr.shape!=(shard["count"],width):
                            raise ValueError("Invalid raw cache dtype/dimensions")
                        for start in range(0, shard["count"], 128):
                            chunk = arr[start:start+128]
                            if not np.isfinite(chunk).all() or (kind == "importance" and (chunk < 0).any()):
                                raise ValueError("Invalid cached values")
                            if backend == "device":
                                target = self._x if kind == "features" else self._a
                                target[shard["start"]+start:shard["start"]+start+len(chunk)].copy_(
                                    torch.from_numpy(np.array(chunk,copy=True)))
                        with_binding.check()
                        self._files[(index, kind)] = (path, with_binding.identity, info["sha256"])
                        arr._mmap.close()
                    finally:
                        if arr is not None and not arr._mmap.closed:arr._mmap.close()
                        with_binding.close()
            self.check()
            _LIVE_STORES.add(self)
        except BaseException:
            self.close()
            raise

    def check(self):
        if self.closed:
            raise ValueError("Closed layer store")
        self._manifest.check()
        for path, identity, _ in self._files.values():
            if FileBinding.stat_tuple(path.lstat()) != identity:
                raise ValueError(f"Changed cache source: {path}")

    def view(self, block_indices=None):
        self.check()
        return LayerView(self, block_indices)

    def _release_pair(self,index):
        arrays,bindings,size=self._pairs.pop(index)
        for array in arrays:array._mmap.close()
        for binding in bindings:binding.close()
        self._pair_bytes-=size;self._touch.pop(index,None)

    def _pair(self, index):
        global _MMAP_CLOCK
        self._manifest.check()
        _MMAP_CLOCK+=1
        if index in self._pairs:
            arrays, bindings, size = self._pairs.pop(index)
            for binding in bindings:
                binding.check()
            self._pairs[index] = arrays, bindings, size
            self._touch[index]=_MMAP_CLOCK
            return arrays
        shard = self._shards[index]
        size = shard["count"]*(self._meta["input_dim"]+self._meta["output_dim"])*2
        mmap_room(size)
        arrays, bindings = [], []
        try:
            for kind in ("features", "importance"):
                path, identity, _ = self._files[(index, kind)]
                binding = FileBinding(path)
                bindings.append(binding)
                if binding.identity != identity:
                    raise ValueError("Changed source before mmap")
                arrays.append(np.load(path, mmap_mode="r"))
                binding.check()
        except BaseException:
            for array in arrays: array._mmap.close()
            for binding in bindings: binding.close()
            raise
        self._pairs[index] = arrays, bindings, size
        self._touch[index]=_MMAP_CLOCK
        self._pair_bytes += size
        return arrays

    def gather(self, rows):
        if self.closed:
            raise ValueError("Closed layer store")
        self._manifest.check()
        if len(rows) > 128:
            raise ValueError("Execution profile fetch is limited to micro128")
        if self.backend == "device":
            indices = torch.as_tensor(rows, dtype=torch.long, device=self.device)
            return self._x.index_select(0, indices).float(), self._a.index_select(0, indices).float()
        x = torch.empty((len(rows), self._meta["input_dim"]), dtype=torch.float32)
        a = torch.empty((len(rows), self._meta["output_dim"]), dtype=torch.float32)
        shards = np.searchsorted(self._ends, rows, side="right")
        for index in np.unique(shards):
            dst = np.flatnonzero(shards == index)
            src = rows[dst] - self._shards[int(index)]["start"]
            arrays = self._pair(int(index))
            x[dst.tolist()] = torch.from_numpy(arrays[0][src].astype(np.float32))
            a[dst.tolist()] = torch.from_numpy(arrays[1][src].astype(np.float32))
            for binding in self._pairs[int(index)][1]: binding.check()
        return x, a

    def close(self):
        self.closed = True
        self._x = self._a = None
        for arrays, bindings, _ in self._pairs.values():
            for array in arrays: array._mmap.close()
            for binding in bindings: binding.close()
        self._pairs.clear()
        self._touch.clear()
        self._pair_bytes = 0
        self._manifest.close()


class ReadonlyDict(dict):
    def _deny(self,*args,**kwargs): raise TypeError("Read-only cache metadata")
    __setitem__=__delitem__=clear=pop=popitem=setdefault=update=__ior__=_deny


def readonly(value):
    if isinstance(value,dict): return ReadonlyDict({k:readonly(v) for k,v in value.items()})
    if isinstance(value,list): return tuple(readonly(v) for v in value)
    return value


class LayerView:
    def __init__(self, store, block_indices):
        self._store = store
        self._meta_view = readonly(store._meta)
        blocks=self._meta_view["pool_manifest"]["blocks"]
        indices=list(range(len(blocks))) if block_indices is None else list(block_indices)
        if len(set(indices)) != len(indices) or any(i < 0 or i >= len(blocks) for i in indices):
            raise ValueError("Invalid layer subset")
        self._block_indices=tuple(indices)
        self._starts = store._starts[indices].copy()
        self._seq_len=store._meta["seq_len"]
        self.folder = store.folder

    @property
    def meta(self): return self._meta_view

    @property
    def blocks(self): return self._meta_view["pool_manifest"]["blocks"]

    @property
    def block_indices(self): return self._block_indices

    def __len__(self):
        return len(self._starts)*self._seq_len

    def fetch(self, indices):
        indices = np.asarray(list(indices), dtype=np.int64)
        if ((indices < 0) | (indices >= len(self))).any():
            raise IndexError("Cache index out of bounds")
        size = self._seq_len
        rows = self._starts[indices//size] + indices%size
        return self._store.gather(rows)


def prepared_targets(importance, strategy, k):
    """One micro's original FP32 values and exactly the original reductions."""
    finite(importance, "importance")
    if (importance < 0).any():
        raise ValueError("Negative importance")
    oracle = stable_topk(importance, k)
    target = (importance > 0).float() if strategy == "nonzero" else oracle.float()
    mean = (importance * oracle).sum(-1, keepdim=True) / oracle.sum(-1, keepdim=True)
    weight = (1 + importance / mean.clamp_min(1e-8)).clamp(max=10)
    return target.detach(), weight.detach(), oracle.detach()


class BlockMetrics:
    """Only one dense block and the current sparse workspace; original CPU math."""
    def __init__(self, dense, ids):
        finite(dense, "dense logits")
        if (dense.ndim != 2 or ids.shape != (dense.shape[0],) or ids.dtype != torch.long
            or (ids < 0).any() or (ids >= dense.shape[-1]).any()):
            raise ValueError("Invalid causal block targets")
        self.shape = dense.shape
        self.d = dense[:-1].float()
        self.target = ids[1:]
        self.dl = self.d.log_softmax(-1)
        self.dn = F.nll_loss(self.dl, self.target, reduction="none").double().sum().item()
        self.argmax = self.d.argmax(-1)

    def compare(self, sparse):
        finite(sparse, "sparse logits")
        if sparse.shape != self.shape:
            raise ValueError("Mismatched causal block logits")
        s = sparse[:-1].float()
        sl = s.log_softmax(-1)
        sn = F.nll_loss(sl, self.target, reduction="none").double().sum().item()
        return {"dense_NLL_sum": self.dn, "NLL_sum": sn, "target_count": self.target.numel(),
                "KL_sum": float((self.dl.exp().double() * (self.dl.double()-sl.double())).sum()),
                "MSE_sum": float((self.d.double()-s.double()).square().sum()), "MSE_count": s.numel(),
                "top1_match": int((self.argmax == s.argmax(-1)).sum()), "top1_count": self.target.numel()}

    def identity(self):
        return {"dense_NLL_sum": self.dn, "NLL_sum": self.dn, "target_count": self.target.numel(),
                "KL_sum": 0., "MSE_sum": 0., "MSE_count": self.d.numel(),
                "top1_match": self.target.numel(), "top1_count": self.target.numel()}
