"""Provenance pools and bounded-memory, explicitly aligned layer shards."""
from __future__ import annotations

import bisect
import gzip
import json
import unicodedata
from pathlib import Path

import numpy as np
import torch

from experiments.predictor.factorial_core import (
    atomic_json, canonical, digest, file_hash, finite, read_json, require_version,
    tensor_hash, versioned, write_jsonl,
)

PRIORITY = [("wikitext", "eval"), ("c4", "eval"), ("wikitext", "valid"),
            ("c4", "valid"), ("wikitext", "train"), ("c4", "train")]


def normalize(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def content_hash(text):
    import hashlib
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def source_rows(paths):
    for name in sorted(paths):
        path = Path(name).expanduser().resolve()
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq
            row = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["text"]):
                for text in batch.column(0).to_pylist():
                    yield str(path), row, text
                    row += 1
        else:
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt", encoding="utf-8") as f:
                for row, line in enumerate(f):
                    yield str(path), row, json.loads(line).get("text", "")


def official_split(corpus, pool):
    return ({"train": "train", "valid": "validation", "eval": "test"} if corpus == "wikitext"
            else {"train": "train", "valid": "train", "eval": "validation"})[pool]


def build_pools(tokenizer, sources, output, tokenizer_hash, counts=None, seq_len=256):
    """sources: {corpus: {official_split: [explicit immutable shard paths]}}."""
    output = Path(output)
    if output.exists():
        raise FileExistsError("Pool output exists; never overwrite historical data")
    counts = counts or {"train": 1024, "valid": 128, "eval": 512}
    if tokenizer.eos_token_id is None:
        raise ValueError("EOS required by protocol")
    inventory = {}
    for corpus in sources:
        for split, paths in sources[corpus].items():
            if not paths:
                raise ValueError("Empty shard inventory")
            inventory[f"{corpus}/{split}"] = [{"path": str(Path(p).expanduser().resolve()),
                "sha256": file_hash(Path(p).expanduser())} for p in sorted(paths)]
    output.mkdir(parents=True)
    seen_content, seen_blocks = set(), set()
    actions, pools, source_manifest = [], {}, []
    for corpus, pool in PRIORITY:
        split = official_split(corpus, pool)
        paths = sources[corpus][split]
        blocks, metadata = [], []
        buffer, spans = [], []
        consumed = 0
        for path, row, raw in source_rows(paths):
            text = normalize(raw) if isinstance(raw, str) else ""
            if not text:
                actions.append({"path": path, "row": row, "pool": pool, "reason": "empty"})
                continue
            ch = content_hash(text)
            if corpus == "c4" and pool != "eval" and ((int(ch, 16) % 10 == 0) != (pool == "valid")):
                continue
            if ch in seen_content:
                actions.append({"path": path, "row": row, "pool": pool, "reason": "duplicate_content", "content_hash": ch})
                continue
            seen_content.add(ch)
            encoded = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            start = consumed + len(buffer)
            spans.append({"path": path, "row_or_document_id": row, "content_hash": ch,
                          "global_start": start, "global_end": start + len(encoded)})
            buffer.extend(encoded)
            while len(buffer) >= seq_len and len(blocks) < counts[pool]:
                tokens = buffer[:seq_len]
                del buffer[:seq_len]
                th = tensor_hash(torch.tensor(tokens, dtype=torch.long))
                block_spans = []
                for s in spans:
                    lo, hi = max(consumed, s["global_start"]), min(consumed + seq_len, s["global_end"])
                    if lo < hi:
                        block_spans.append({"path": s["path"], "row_or_document_id": s["row_or_document_id"],
                            "content_hash": s["content_hash"], "token_start": lo - s["global_start"],
                            "token_end": hi - s["global_start"], "block_token_start": lo - consumed,
                            "block_token_end": hi - consumed, "eos_belongs_to_source": True})
                consumed += seq_len
                spans = [s for s in spans if s["global_end"] > consumed]
                if th in seen_blocks:
                    actions.append({"corpus": corpus, "pool": pool, "reason": "duplicate_block", "token_ids_hash": th})
                    continue
                seen_blocks.add(th)
                block_id = f"{corpus}/{pool}/{len(blocks):04d}"
                blocks.append(tokens)
                metadata.append({"pool": pool, "corpus": corpus, "official_split": split, "block_id": block_id,
                    "token_ids_hash": th, "source_spans": block_spans, "dedup_actions": []})
            if len(blocks) == counts[pool]:
                break
        if len(blocks) != counts[pool]:
            raise ValueError(f"Insufficient unique {corpus}/{pool}: {len(blocks)} != {counts[pool]}")
        # Union-find components linked by any source row/document.
        parent = list(range(len(blocks)))
        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        owners = {}
        for i, block in enumerate(metadata):
            for s in block["source_spans"]:
                h = s["content_hash"]
                if h in owners:
                    parent[root(i)] = root(owners[h])
                else:
                    owners[h] = i
        for i, block in enumerate(metadata):
            block["source_cluster"] = f"{corpus}/{pool}/cluster_{root(i)}"
        artifact = versioned(corpus=corpus, pool=pool, seq_len=seq_len, tokenizer_hash=tokenizer_hash,
            preprocessing="NFC-CRLF-strip-v1", add_special_tokens=False, append_eos=True,
            blocks=metadata, inventory=inventory, tokens_file="tokens.pt")
        folder = output / corpus / pool
        folder.mkdir(parents=True)
        torch.save(torch.tensor(blocks, dtype=torch.long), folder / "tokens.pt")
        artifact["tokens_file_hash"] = file_hash(folder / "tokens.pt")
        artifact["pool_hash"] = digest(artifact)
        atomic_json(folder / "pool.json", artifact)
        pools[f"{corpus}/{pool}"] = artifact["pool_hash"]
        source_manifest.extend(versioned(**block) for block in metadata)
    write_jsonl(output / "dedup_actions.jsonl", actions)
    write_jsonl(output / "source_manifest.jsonl", source_manifest)
    result = versioned(pools=pools, inventory=inventory, priority=PRIORITY,
                       source_manifest_hash=file_hash(output / "source_manifest.jsonl"),
                       dedup_audit_hash=file_hash(output / "dedup_actions.jsonl"))
    atomic_json(output / "pools.json", result)
    # Cross-pool audit is mandatory, not merely a best-effort diagnostic.
    audit_pools([load_pool(output / c / p)[1] for c, p in PRIORITY])
    return result


def load_pool(folder):
    folder = Path(folder)
    meta = read_json(folder / "pool.json")
    require_version(meta)
    if digest({k: v for k, v in meta.items() if k != "pool_hash"}) != meta["pool_hash"]:
        raise ValueError("Pool manifest fingerprint mismatch")
    if file_hash(folder / meta["tokens_file"]) != meta["tokens_file_hash"]:
        raise ValueError("Token file fingerprint mismatch")
    tokens = torch.load(folder / meta["tokens_file"], map_location="cpu", weights_only=True)
    if tokens.dtype != torch.long or tuple(tokens.shape) != (len(meta["blocks"]), meta["seq_len"]):
        raise ValueError("Token block shape/dtype mismatch")
    for t, b in zip(tokens, meta["blocks"]):
        if tensor_hash(t) != b["token_ids_hash"] or not b["source_spans"]:
            raise ValueError("Missing/misaligned block provenance")
        if sum(s["token_end"] - s["token_start"] for s in b["source_spans"]) != meta["seq_len"]:
            raise ValueError("Incomplete source spans")
    return tokens, meta


def audit_pools(manifests):
    seen_tokens, seen_sources = {}, {}
    tokenizer_hashes = {m["tokenizer_hash"] for m in manifests}
    if len(tokenizer_hashes) != 1:
        raise ValueError("Tokenizer mismatch between pools")
    for m in manifests:
        name = (m["corpus"], m["pool"])
        for b in m["blocks"]:
            h = b["token_ids_hash"]
            if h in seen_tokens:
                raise ValueError("Duplicate/leaking token blocks")
            seen_tokens[h] = name
            for s in b["source_spans"]:
                ch = s["content_hash"]
                if ch in seen_sources and seen_sources[ch] != name:
                    raise ValueError("Cross-pool source leakage")
                seen_sources[ch] = name
            if b["corpus"] == "c4" and b["pool"] != "eval":
                if any((int(s["content_hash"], 16) % 10 == 0) != (b["pool"] == "valid") for s in b["source_spans"]):
                    raise ValueError("C4 content partition mismatch")


class LayerShards:
    """Only mmap the requested shard; only fetched minibatches become float32."""
    def __init__(self, folder, block_indices=None):
        self.folder = Path(folder)
        self.meta = read_json(self.folder / "layer_manifest.json")
        require_version(self.meta)
        expected = digest({k: v for k, v in self.meta.items() if k != "manifest_hash"})
        if expected != self.meta["manifest_hash"]:
            raise ValueError("Layer manifest fingerprint mismatch")
        self.shards = self.meta["shards"]
        self.ends, self.block_starts = [], {}
        total = 0
        for shard in self.shards:
            if shard["start"] != total or shard["count"] != len(shard["block_ids"]) * self.meta["seq_len"]:
                raise ValueError("Shard index discontinuity")
            if shard["token_indices"] != list(range(self.meta["seq_len"])):
                raise ValueError("Missing explicit token alignment")
            for j, bid in enumerate(shard["block_ids"]):
                if bid in self.block_starts:
                    raise ValueError("Duplicate block in layer cache")
                self.block_starts[bid] = total + j * self.meta["seq_len"]
            for kind, width in [("features", self.meta["input_dim"]), ("importance", self.meta["output_dim"])]:
                info = shard[kind]
                path = self.folder / info["file"]
                if file_hash(path) != info["sha256"]:
                    raise ValueError("Shard fingerprint mismatch")
                arr = np.load(path, mmap_mode="r")
                if arr.shape != (shard["count"], width) or arr.dtype != np.float16:
                    raise ValueError("Shard shape/dtype mismatch")
            total += shard["count"]
            self.ends.append(total)
        self.blocks = self.meta["pool_manifest"]["blocks"]
        if set(self.block_starts) != {b["block_id"] for b in self.blocks}:
            raise ValueError("Layer block alignment mismatch")
        self.block_indices = list(range(len(self.blocks))) if block_indices is None else list(block_indices)
        if len(set(self.block_indices)) != len(self.block_indices) or any(i < 0 or i >= len(self.blocks) for i in self.block_indices):
            raise ValueError("Invalid block subset")
        self._cached = None
        self._arrays = None

    def __len__(self):
        return len(self.block_indices) * self.meta["seq_len"]

    def fetch(self, indices):
        size = self.meta["seq_len"]
        x = torch.empty((len(indices), self.meta["input_dim"]), dtype=torch.float32)
        a = torch.empty((len(indices), self.meta["output_dim"]), dtype=torch.float32)
        by_shard = {}
        for dst, idx in enumerate(indices):
            if not 0 <= idx < len(self):
                raise IndexError(idx)
            bid = self.blocks[self.block_indices[idx // size]]["block_id"]
            global_idx = self.block_starts[bid] + idx % size
            si = bisect.bisect_right(self.ends, global_idx)
            by_shard.setdefault(si, []).append((dst, global_idx - self.shards[si]["start"]))
        for si, pairs in by_shard.items():
            if self._cached != si:
                self._arrays = [np.load(self.folder / self.shards[si][kind]["file"], mmap_mode="r")
                                for kind in ("features", "importance")]
                self._cached = si
            dst, src = zip(*pairs)
            x[list(dst)] = torch.from_numpy(self._arrays[0][list(src)].astype(np.float32))
            a[list(dst)] = torch.from_numpy(self._arrays[1][list(src)].astype(np.float32))
        finite(x, "features")
        finite(a, "importance")
        if (a < 0).any():
            raise ValueError("Negative cached importance")
        return x, a


def write_layer_shard(folder, x, a, blocks, seq_len, start, index):
    from experiments.predictor.factorial_space import operation
    folder = Path(folder)
    paths=[folder/f"{kind}_{index:06d}.npy" for kind in ("features","importance")]
    with operation("collect_shard",paths):
        return _write_layer_shard(folder,x,a,blocks,seq_len,start,index)


def _write_layer_shard(folder, x, a, blocks, seq_len, start, index):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    finite(x, "collected features")
    finite(a, "collected importance")
    underflows = int(((a != 0) & (a.half() == 0)).sum())
    row = {"start": start, "count": x.shape[0], "block_ids": [b["block_id"] for b in blocks],
           "token_indices": list(range(seq_len)), "importance_underflows": underflows}
    for kind, tensor in [("features", x), ("importance", a)]:
        name = f"{kind}_{index:06d}.npy"
        if (folder / name).exists():
            raise FileExistsError(folder / name)
        arr = tensor.detach().cpu().numpy().astype(np.float16)
        if not np.isfinite(arr).all():
            raise ValueError("Storage overflow")
        from experiments.predictor.factorial_space import budget_open
        with budget_open(folder/name,"xb") as file:np.save(file,arr)
        row[kind] = {"file": name, "sha256": file_hash(folder / name)}
    return row
