"""Versioned OPT factorial primitives. Legacy predictor semantics stay unchanged."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROTOCOL = "opt-predictor-factorial-v1"
SCHEMA = 1
MODEL_SPECS = {"opt-125m": (12, 768, 3072), "opt-350m": (24, 1024, 4096),
               "opt-1.3b": (24, 2048, 8192), "opt-6.7b": (32, 4096, 16384)}
METHODS = {"A": ("nonzero", "pos_weighted_bce"), "B": ("topk", "pos_weighted_bce"),
           "C": ("nonzero", "importance_weighted_bce"), "D": ("topk", "importance_weighted_bce")}
ROOT = Path(__file__).resolve().parents[2]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def atomic_json(path, value):
    from experiments.predictor.factorial_space import current, operation
    path = Path(path)
    tmp=path.with_name(path.name+".tmp"+("."+uuid.uuid4().hex if current() is not None else ""))
    with operation("metadata", [path,tmp]):
        _atomic_json(path,value,tmp)


def _atomic_json(path, value, tmp=None):
    from experiments.predictor.factorial_space import budget_open
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp or path.with_name(path.name + ".tmp")
    from experiments.predictor.factorial_space import current
    with budget_open(tmp,"xb" if current() is not None else "wb") as f:
        f.write(canonical(value) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_jsonl(path, rows):
    from experiments.predictor.factorial_space import current, operation
    path = Path(path)
    tmp=path.with_name(path.name+".tmp"+("."+uuid.uuid4().hex if current() is not None else ""))
    with operation("metadata",[path,tmp]):
        _write_jsonl(path,rows,tmp)


def _write_jsonl(path, rows, tmp=None):
    from experiments.predictor.factorial_space import budget_open
    path = Path(path)
    tmp = tmp or path.with_name(path.name + ".tmp")
    from experiments.predictor.factorial_space import current
    with budget_open(tmp,"xb" if current() is not None else "wb") as f:
        for row in rows:
            f.write(canonical(row) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def versioned(**fields):
    return {"schema_version": SCHEMA, "protocol_id": PROTOCOL, **fields}


def require_version(value):
    if value.get("schema_version") != SCHEMA or value.get("protocol_id") != PROTOCOL:
        raise ValueError("Protocol/schema mismatch")


def finite(tensor, name="tensor"):
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite {name}")


def stable_topk(scores, k):
    finite(scores, "top-k scores")
    if not 0 < k <= 1 or scores.shape[-1] < 1:
        raise ValueError("Invalid keep fraction/dimension")
    count = max(1, min(scores.shape[-1], round(scores.shape[-1] * k)))
    if count == scores.shape[-1]:
        return torch.ones_like(scores, dtype=torch.bool)
    # Stable sort preserves original neuron-index order ONLY for exact ties.
    indices = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :count]
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, True)


def labels(importance, strategy, k):
    finite(importance, "importance")
    if (importance < 0).any():
        raise ValueError("Negative importance")
    if strategy not in {"nonzero", "topk"}:
        raise ValueError("Unknown label strategy")
    return ((importance > 0) if strategy == "nonzero" else stable_topk(importance, k)).float()


def weights(importance, k):
    if (importance < 0).any():
        raise ValueError("Negative importance")
    oracle = stable_topk(importance, k)
    mean = (importance * oracle).sum(-1, keepdim=True) / oracle.sum(-1, keepdim=True)
    return (1 + importance / mean.clamp_min(1e-8)).clamp(max=10)


def loss_parts(logits, importance, method, k, pos_weight):
    strategy, loss_type = METHODS[method]
    finite(logits, "logits")
    target = labels(importance, strategy, k)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction="none")
    w = weights(importance, k) if loss_type == "importance_weighted_bce" else torch.ones_like(bce)
    return (bce * w).sum(), w.double().sum()


def derive_seed(seed, model, corpus, layer, purpose):
    # subset deliberately excludes model/layer; all streams exclude method, n, k.
    value = ([PROTOCOL, seed, corpus, purpose] if purpose == "subset"
             else [PROTOCOL, seed, model, corpus, layer, purpose])
    return int(hashlib.sha256(canonical(value)).hexdigest()[:16], 16) % (2**63 - 1)


def nested_subset(size, n, seed, corpus):
    if not 0 < n <= size:
        raise ValueError("Invalid nested subset size")
    g = torch.Generator().manual_seed(derive_seed(seed, None, corpus, None, "subset"))
    return torch.randperm(size, generator=g)[:n].tolist()


def code_paths():
    paths = sorted((ROOT / "experiments/predictor").glob("*.py"))
    paths += sorted((ROOT / "experiments/common").glob("*.py"))
    paths += [ROOT / "experiments/contextual_sparsity/data.py", ROOT / "models/opt/modeling_opt.py",
              ROOT / "discussion/opt_predictor_factorial_protocol.md", ROOT / "scripts/predictor_factorial.sh",
              ROOT / "discussion/opt_predictor_factorial_optimization.md"]
    return paths


def code_fingerprint():
    return digest({str(p.relative_to(ROOT)): file_hash(p) for p in code_paths()})


def model_fingerprint(model_path):
    path = Path(model_path).expanduser().resolve()
    files = sorted(p for p in path.iterdir() if p.is_file() and (
        p.suffix in {".json", ".bin", ".safetensors", ".txt", ".model"}))
    if not files or not any(p.suffix in {".bin", ".safetensors"} for p in files):
        raise ValueError(f"Missing model weights: {path}")
    hashes = {p.name: file_hash(p) for p in files}
    tokenizer = {k: v for k, v in hashes.items() if k.startswith(("tokenizer", "vocab", "merges", "special_tokens", "added_tokens"))}
    if not tokenizer:
        raise ValueError("Missing tokenizer fingerprint")
    return {"path": str(path), "files": hashes, "model_hash": digest(hashes),
            "tokenizer_hash": digest(tokenizer), "add_special_tokens": False}


def environment():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()
    import importlib.metadata
    versions = {name: importlib.metadata.version(name) for name in ("transformers", "datasets", "pyarrow")}
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "packages": versions, "cpu": platform.processor(), "cpu_count": os.cpu_count(),
            "cuda": torch.version.cuda, "git_commit": git("rev-parse", "HEAD"),
            "git_diff_hash": hashlib.sha256(subprocess.check_output(["git", "diff", "--binary"], cwd=ROOT)).hexdigest(),
            "code_hash": code_fingerprint(), "platform": platform.platform()}


def configure(device):
    device = torch.device(device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device.type == "cuda":
        if os.environ.get("FACTORIAL_GPU_OWNER") != "gpu-runner":
            raise RuntimeError("Only gpu-runner may execute GPU factorial operations")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; CPU fallback is forbidden")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


class TokenSampler:
    def __init__(self, size, seed):
        self.size = size
        self.generator = torch.Generator().manual_seed(seed)
        self.epoch = -1
        self.position = size
        self.order = torch.empty(0, dtype=torch.long)

    def take(self, count):
        result = []
        while count:
            if self.position == self.size:
                self.order = torch.randperm(self.size, generator=self.generator)
                self.position = 0
                self.epoch += 1
            n = min(count, self.size - self.position)
            result.extend(self.order[self.position:self.position + n].tolist())
            self.position += n
            count -= n
        return result

    def state_dict(self):
        return {"size": self.size, "generator": self.generator.get_state(), "epoch": self.epoch,
                "position": self.position, "order": self.order.clone()}

    def load_state_dict(self, state):
        if self.size != state["size"]:
            raise ValueError("Sampler size mismatch")
        self.generator.set_state(state["generator"])
        self.epoch, self.position, self.order = state["epoch"], state["position"], state["order"]


def mechanism(importance, pred, k, oracle=None):
    finite(importance, "mechanism importance")
    if (importance < 0).any():
        raise ValueError("Negative importance")
    if oracle is None:
        oracle = stable_topk(importance, k)
    elif oracle.dtype != torch.bool or oracle.shape != importance.shape:
        raise ValueError("Invalid reused oracle mask")
    a = importance.double()
    ip = (a * pred).sum(-1)
    io = (a * oracle).sum(-1)
    ia = a.sum(-1)
    valid = io > 0
    inter = (pred & oracle).sum(-1)
    return {"intersection": int(inter.sum()), "predicted": int(pred.sum()), "oracle_selected": int(oracle.sum()),
            "nonzero_intersection": int(inter[valid].sum()), "nonzero_selected": int(oracle[valid].sum()),
            "I_pred": float(ip[valid].sum()), "I_oracle": float(io[valid].sum()), "I_all": float(ia.sum()),
            "zero_oracle_tokens": int((~valid).sum()), "zero_all_tokens": int((ia == 0).sum()),
            "tokens": importance.shape[0]}


def ratio(n, d):
    return n / d if d else None


def mechanism_summary(rows):
    fields = ["intersection", "predicted", "oracle_selected", "nonzero_intersection", "nonzero_selected",
              "I_pred", "I_oracle", "I_all", "zero_oracle_tokens", "zero_all_tokens", "tokens"]
    total = {k: sum(r[k] for r in rows) for k in fields}
    return {**total, "coverage_recall": ratio(total["I_pred"], total["I_oracle"]),
            "predictor_coverage": ratio(total["I_pred"], total["I_all"]),
            "oracle_coverage": ratio(total["I_oracle"], total["I_all"]),
            "recall_at_k": ratio(total["intersection"], total["oracle_selected"]),
            "precision_at_k": ratio(total["intersection"], total["predicted"]),
            "nonzero_recall_at_k": ratio(total["nonzero_intersection"], total["nonzero_selected"])}


def block_metrics(dense, sparse, ids):
    """One block; all comparison statistics use causal target positions only."""
    finite(dense, "dense logits")
    finite(sparse, "sparse logits")
    if (dense.shape != sparse.shape or dense.ndim != 2 or ids.shape != (dense.shape[0],)
        or ids.dtype != torch.long or (ids < 0).any() or (ids >= dense.shape[-1]).any()):
        raise ValueError("Invalid causal block logits/targets; ignored or padded tokens are not permitted")
    d, s = dense[:-1].float(), sparse[:-1].float()
    target = ids[1:]
    dl, sl = d.log_softmax(-1), s.log_softmax(-1)
    dn = F.nll_loss(dl, target, reduction="none").double().sum().item()
    sn = F.nll_loss(sl, target, reduction="none").double().sum().item()
    return {"dense_NLL_sum": dn, "NLL_sum": sn, "target_count": target.numel(),
            "KL_sum": float((dl.exp().double() * (dl.double() - sl.double())).sum()),
            "MSE_sum": float((d.double() - s.double()).square().sum()), "MSE_count": s.numel(),
            "top1_match": int((d.argmax(-1) == s.argmax(-1)).sum()), "top1_count": target.numel()}


def aggregate_blocks(rows):
    keys = ["dense_NLL_sum", "NLL_sum", "target_count", "KL_sum", "MSE_sum", "MSE_count", "top1_match", "top1_count"]
    total = {k: sum(r[k] for r in rows) for k in keys}
    nll = ratio(total["NLL_sum"], total["target_count"])
    dense = ratio(total["dense_NLL_sum"], total["target_count"])
    delta = nll - dense if nll is not None else None
    def exp(x):
        return math.exp(x) if x is not None and x < math.log(float.fromhex("0x1.fffffffffffffp1023")) else None
    return {**total, "NLL": nll, "dense_NLL": dense, "loss_delta": delta, "PPL": exp(nll),
            "PPL_ratio": exp(delta), "ppl_overflow": nll is not None and exp(nll) is None,
            "ppl_ratio_overflow": delta is not None and exp(delta) is None,
            "KL": ratio(total["KL_sum"], total["target_count"]),
            "logit_MSE": ratio(total["MSE_sum"], total["MSE_count"]),
            "top1_agreement": ratio(total["top1_match"], total["top1_count"])}


def matrix(include_extensions=False):
    rows = []
    for model, (layers, h, d) in MODEL_SPECS.items():
        for corpus in ("wikitext", "c4"):
            for n in (64, 256, 1024):
                for seed in (0, 1, 2):
                    for method, (strategy, loss_type) in METHODS.items():
                        for k in ([.3, .1, .5] if include_extensions and n == 256 else [.3]):
                            row = versioned(model=model, corpus=corpus, n_blocks=n, seq_len=256, seed=seed,
                                method=method, label_strategy=strategy, loss_type=loss_type, k=k,
                                K=max(1, round(d*k)), rank=1000, layers=list(range(layers)), input_dim=h,
                                output_dim=d, max_steps=4096, effective_batch=512, valid_interval=128,
                                save_steps=[128, 512, 2048, 4096], lr=1e-4, weight_decay=.01,
                                eval_domains=[corpus, "c4" if corpus == "wikitext" else "wikitext"],
                                checkpoint_kinds=["best", "last"], matrix="main" if k == .3 else "extension")
                            row["config_id"] = digest(row)[:20]
                            row["status"], row["attempt"] = "pending", 1
                            rows.append(row)
    return rows
