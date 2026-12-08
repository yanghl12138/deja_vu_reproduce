from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONTEXT_DIR = REPO_ROOT / "experiments" / "contextual_sparsity"
if str(CONTEXT_DIR) not in sys.path:
    sys.path.insert(0, str(CONTEXT_DIR))

from data import build_token_blocks, make_dataloader  # noqa: E402
from experiments.common import modeling as common_modeling  # noqa: E402
from experiments.decode_sparsity.run_decode_sparsity import (  # noqa: E402
    build_past_before_first_decode_token,
    clone_cache,
)
from experiments.decode_sparsity.run_temporal_locality import OPTDecodeScoreRecorder  # noqa: E402


PolicyName = Literal["hot", "recent", "hot_recent", "lru"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate OPT MLP weight block residency during dense decode.")
    parser.add_argument("--model", default="opt-125m")
    parser.add_argument("--model-root", default="~/models")
    parser.add_argument("--dataset", choices=["wikitext", "c4"], default="wikitext")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--wikitext-root", default="~/datasets/wikitext")
    parser.add_argument("--wikitext-variant", default="wikitext-103-raw-v1")
    parser.add_argument("--c4-root", default="~/datasets/c4")
    parser.add_argument("--c4-shards", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=256)
    parser.add_argument("--decode-len", type=int, default=64)
    parser.add_argument("--num-sequences", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--mlp-keep-fracs", nargs="+", type=float, default=[0.20])
    parser.add_argument("--block-neurons", nargs="+", type=int, default=[1, 8, 32, 128])
    parser.add_argument("--resident-ratios", nargs="+", type=float, default=[0.10, 0.20, 0.30, 0.50])
    parser.add_argument("--policies", nargs="+", choices=["hot", "recent", "hot_recent", "lru"], default=["hot", "recent", "hot_recent", "lru"])
    parser.add_argument("--recent-windows", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--warmup-steps", type=int, default=16)
    parser.add_argument("--include-warmup-metrics", action="store_true")
    parser.add_argument("--hot-budget-frac", type=float, default=0.5, help="Budget fraction reserved for hot blocks under hot_recent.")
    parser.add_argument("--bandwidth-gbps", type=float, default=12.0)
    parser.add_argument("--read-latency-us", type=float, default=50.0)
    parser.add_argument("--output-dir", default="outputs/weight_residency_sim/opt-125m")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.prompt_len < 1:
        raise ValueError("--prompt-len must be at least 1.")
    if args.decode_len < 1:
        raise ValueError("--decode-len must be at least 1.")
    if args.warmup_steps < 0 or args.warmup_steps >= args.decode_len:
        raise ValueError("--warmup-steps must be in [0, decode_len).")
    if any(policy in {"hot", "hot_recent"} for policy in args.policies) and args.warmup_steps < 1:
        raise ValueError("hot and hot_recent policies require --warmup-steps >= 1.")
    if args.hot_budget_frac <= 0.0 or args.hot_budget_frac > 1.0:
        raise ValueError("--hot-budget-frac must be in (0, 1].")
    args.mlp_keep_fracs = sorted(set(float(value) for value in args.mlp_keep_fracs))
    args.block_neurons = sorted(set(int(value) for value in args.block_neurons))
    args.resident_ratios = sorted(set(float(value) for value in args.resident_ratios))
    args.recent_windows = sorted(set(int(value) for value in args.recent_windows))
    for value in args.mlp_keep_fracs:
        if value <= 0.0 or value > 1.0:
            raise ValueError(f"--mlp-keep-fracs values must be in (0, 1], got {value}.")
    for value in args.block_neurons:
        if value < 1:
            raise ValueError(f"--block-neurons values must be positive, got {value}.")
    for value in args.resident_ratios:
        if value <= 0.0 or value > 1.0:
            raise ValueError(f"--resident-ratios values must be in (0, 1], got {value}.")
    for value in args.recent_windows:
        if value < 1:
            raise ValueError(f"--recent-windows values must be positive, got {value}.")


def bytes_per_weight(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 4
    if dtype in {torch.float16, torch.bfloat16}:
        return 2
    raise ValueError(f"Unsupported dtype for byte estimate: {dtype}")


@dataclass(frozen=True)
class SimConfig:
    keep_frac: float
    block_neurons: int
    resident_ratio: float
    policy: PolicyName
    recent_window: int

    @property
    def key(self) -> str:
        if self.policy in {"recent", "hot_recent"}:
            recent = self.recent_window
        else:
            recent = 0
        return (
            f"keep{self.keep_frac:g}_block{self.block_neurons}_"
            f"ratio{self.resident_ratio:g}_{self.policy}_recent{recent}"
        )

    def as_dict(self) -> dict:
        return {
            "keep_frac": self.keep_frac,
            "block_neurons": self.block_neurons,
            "resident_ratio": self.resident_ratio,
            "policy": self.policy,
            "recent_window": self.recent_window if self.policy in {"recent", "hot_recent"} else 0,
        }


def build_sim_configs(args: argparse.Namespace) -> list[SimConfig]:
    configs = []
    for keep_frac in args.mlp_keep_fracs:
        for block_neurons in args.block_neurons:
            for resident_ratio in args.resident_ratios:
                for policy in args.policies:
                    if policy in {"recent", "hot_recent"}:
                        for recent_window in args.recent_windows:
                            configs.append(SimConfig(keep_frac, block_neurons, resident_ratio, policy, recent_window))
                    else:
                        configs.append(SimConfig(keep_frac, block_neurons, resident_ratio, policy, 0))
    return configs


@dataclass
class BlockLayout:
    hidden_dim: int
    ffn_dim: int
    block_neurons: int
    bytes_per_weight: int

    @property
    def neuron_bytes(self) -> int:
        # fc1 row + fc2 column + fc1 bias
        return (2 * self.hidden_dim + 1) * self.bytes_per_weight

    @property
    def num_blocks(self) -> int:
        return math.ceil(self.ffn_dim / self.block_neurons)

    @property
    def layer_bytes(self) -> int:
        return self.ffn_dim * self.neuron_bytes

    @property
    def max_block_bytes(self) -> int:
        return self.block_bytes(0)

    def block_width(self, block_id: int) -> int:
        start = block_id * self.block_neurons
        return max(0, min(self.block_neurons, self.ffn_dim - start))

    def block_bytes(self, block_id: int) -> int:
        return self.block_width(block_id) * self.neuron_bytes

    def blocks_bytes(self, blocks: set[int]) -> int:
        return sum(self.block_bytes(block) for block in blocks)

    def blocks_neurons(self, blocks: set[int]) -> int:
        return sum(self.block_width(block) for block in blocks)


@dataclass
class StatCounter:
    requested_blocks: int = 0
    hit_blocks: int = 0
    miss_blocks: int = 0
    requested_neurons: int = 0
    loaded_neurons: int = 0
    demand_bytes: int = 0
    prefetch_bytes: int = 0
    demand_reads: int = 0
    evictions: int = 0
    tokens: int = 0
    resident_bytes_peak: int = 0

    def add(self, other: "StatCounter") -> None:
        self.requested_blocks += other.requested_blocks
        self.hit_blocks += other.hit_blocks
        self.miss_blocks += other.miss_blocks
        self.requested_neurons += other.requested_neurons
        self.loaded_neurons += other.loaded_neurons
        self.demand_bytes += other.demand_bytes
        self.prefetch_bytes += other.prefetch_bytes
        self.demand_reads += other.demand_reads
        self.evictions += other.evictions
        self.tokens += other.tokens
        self.resident_bytes_peak = max(self.resident_bytes_peak, other.resident_bytes_peak)

    def as_metrics(self, bandwidth_gbps: float, read_latency_us: float) -> dict:
        if self.requested_blocks == 0:
            hit_rate = miss_rate = 0.0
        else:
            hit_rate = self.hit_blocks / self.requested_blocks
            miss_rate = self.miss_blocks / self.requested_blocks
        tokens = max(1, self.tokens)
        bandwidth_bytes_per_ms = bandwidth_gbps * 1e9 / 1000.0
        transfer_ms = self.demand_bytes / bandwidth_bytes_per_ms if bandwidth_bytes_per_ms > 0 else 0.0
        latency_ms = self.demand_reads * read_latency_us / 1000.0
        return {
            "requested_blocks": self.requested_blocks,
            "hit_blocks": self.hit_blocks,
            "miss_blocks": self.miss_blocks,
            "hit_rate": hit_rate,
            "miss_rate": miss_rate,
            "demand_bytes_per_token": self.demand_bytes / tokens,
            "prefetch_bytes_per_token": self.prefetch_bytes / tokens,
            "total_load_bytes_per_token": (self.demand_bytes + self.prefetch_bytes) / tokens,
            "estimated_stall_ms_per_token": (transfer_ms + latency_ms) / tokens,
            "resident_bytes_peak": self.resident_bytes_peak,
            "overfetch_ratio": self.loaded_neurons / self.requested_neurons if self.requested_neurons else 0.0,
            "evictions": self.evictions,
            "tokens": self.tokens,
        }


@dataclass
class LayerStreamState:
    resident: set[int] = field(default_factory=set)
    resident_bytes: int = 0
    last_used: dict[int, int] = field(default_factory=dict)
    hot_counts: Counter[int] = field(default_factory=Counter)
    hot_blocks: set[int] = field(default_factory=set)
    hot_ready: bool = False
    recent_history: deque[set[int]] = field(default_factory=deque)


class WeightResidencySimulator:
    def __init__(
        self,
        config: SimConfig,
        num_layers: int,
        layout: BlockLayout,
        warmup_steps: int,
        include_warmup_metrics: bool,
        hot_budget_frac: float,
        bandwidth_gbps: float,
        read_latency_us: float,
    ):
        self.config = config
        self.num_layers = num_layers
        self.layout = layout
        self.warmup_steps = warmup_steps
        self.include_warmup_metrics = include_warmup_metrics
        self.hot_budget_frac = hot_budget_frac
        self.bandwidth_gbps = bandwidth_gbps
        self.read_latency_us = read_latency_us
        self.budget_bytes = max(1, int(layout.layer_bytes * config.resident_ratio))
        self.hot_budget_bytes = self._hot_budget_bytes()
        self.states: dict[tuple[int, int], LayerStreamState] = {}
        self.total = StatCounter()
        self.by_layer: dict[int, StatCounter] = defaultdict(StatCounter)
        self.by_step: dict[int, StatCounter] = defaultdict(StatCounter)
        self.clock = 0

    def _hot_budget_bytes(self) -> int:
        if self.config.policy == "hot_recent":
            return max(1, int(self.budget_bytes * self.hot_budget_frac))
        return self.budget_bytes

    def reset_window(self) -> None:
        self.states.clear()

    def observe(self, layer: int, stream: int, step: int, active_blocks: set[int], requested_neurons: int) -> None:
        state = self.states.setdefault((layer, stream), LayerStreamState())
        if self.config.policy in {"hot", "hot_recent"} and step < self.warmup_steps:
            state.hot_counts.update(active_blocks)
        counted = self.include_warmup_metrics or step >= self.warmup_steps
        if self.config.policy in {"hot", "hot_recent"} and step == self.warmup_steps and not state.hot_ready:
            self._build_hot_set(state, layer, step, counted)

        self.clock += 1
        resident_before = self._resident_before_use(state)
        resident_before_bytes = state.resident_bytes
        hits = active_blocks & resident_before
        misses = active_blocks - resident_before
        demand_bytes = self.layout.blocks_bytes(misses)
        loaded_neurons = self.layout.blocks_neurons(active_blocks)

        if counted:
            inc = StatCounter(
                requested_blocks=len(active_blocks),
                hit_blocks=len(hits),
                miss_blocks=len(misses),
                requested_neurons=requested_neurons,
                loaded_neurons=loaded_neurons,
                demand_bytes=demand_bytes,
                demand_reads=len(misses),
                tokens=1,
            )
            self.total.add(inc)
            self.by_layer[layer].add(inc)
            self.by_step[step].add(inc)

        if self.config.policy == "lru":
            self._lru_after_use(state, active_blocks, layer, step, counted)
        elif self.config.policy in {"recent", "hot_recent"}:
            self._recent_after_use(state, active_blocks)

        resident_peak = max(resident_before_bytes, state.resident_bytes)
        if counted:
            self.total.resident_bytes_peak = max(self.total.resident_bytes_peak, resident_peak)
            self.by_layer[layer].resident_bytes_peak = max(self.by_layer[layer].resident_bytes_peak, resident_peak)
            self.by_step[step].resident_bytes_peak = max(self.by_step[step].resident_bytes_peak, resident_peak)

    def _build_hot_set(self, state: LayerStreamState, layer: int, step: int, counted: bool) -> None:
        hot_blocks = []
        used_bytes = 0
        for block, _ in state.hot_counts.most_common():
            block_bytes = self.layout.block_bytes(block)
            if hot_blocks and used_bytes + block_bytes > self.hot_budget_bytes:
                continue
            hot_blocks.append(block)
            used_bytes += block_bytes
            if used_bytes >= self.hot_budget_bytes:
                break
        state.hot_blocks = set(hot_blocks)
        state.hot_ready = True
        missing_hot = state.hot_blocks - state.resident
        prefetch_bytes = self.layout.blocks_bytes(missing_hot)
        if prefetch_bytes and counted:
            inc = StatCounter(prefetch_bytes=prefetch_bytes)
            self.total.add(inc)
            self.by_layer[layer].add(inc)
            self.by_step[step].add(inc)
        if self.config.policy == "hot_recent":
            recent_blocks: set[int] = set()
            for blocks in reversed(state.recent_history):
                recent_blocks |= blocks
            budget_for_recent = max(0, self.budget_bytes - self.layout.blocks_bytes(state.hot_blocks))
            kept_recent = self._clip_blocks_by_recency(recent_blocks - state.hot_blocks, state.last_used, budget_for_recent)
            self._assign_resident(state, set(state.hot_blocks) | kept_recent)
        else:
            self._assign_resident(state, self._clip_blocks_by_recency(state.hot_blocks, state.last_used, self.budget_bytes))

    def _resident_before_use(self, state: LayerStreamState) -> set[int]:
        if self.config.policy == "hot":
            return set(state.hot_blocks if state.hot_ready else state.resident)
        if self.config.policy == "lru":
            return set(state.resident)
        if self.config.policy == "recent":
            return set(state.resident)
        if self.config.policy == "hot_recent":
            return set(state.resident | state.hot_blocks)
        raise ValueError(f"Unsupported policy {self.config.policy}")

    def _lru_after_use(
        self,
        state: LayerStreamState,
        active_blocks: set[int],
        layer: int,
        step: int,
        counted: bool,
    ) -> None:
        for block in active_blocks:
            if block not in state.resident:
                state.resident.add(block)
                state.resident_bytes += self.layout.block_bytes(block)
            state.last_used[block] = self.clock
        evicted = self._evict_lru(state, self.budget_bytes)
        if evicted and counted:
            self.total.evictions += evicted
            self.by_layer[layer].evictions += evicted
            self.by_step[step].evictions += evicted

    def _recent_after_use(self, state: LayerStreamState, active_blocks: set[int]) -> None:
        state.recent_history.append(set(active_blocks))
        while len(state.recent_history) > self.config.recent_window:
            state.recent_history.popleft()
        for block in active_blocks:
            state.last_used[block] = self.clock

        recent_blocks: set[int] = set()
        for blocks in reversed(state.recent_history):
            recent_blocks |= blocks

        if self.config.policy == "hot_recent":
            budget_for_recent = max(0, self.budget_bytes - self.layout.blocks_bytes(state.hot_blocks))
            kept_recent = self._clip_blocks_by_recency(recent_blocks - state.hot_blocks, state.last_used, budget_for_recent)
            self._assign_resident(state, set(state.hot_blocks) | kept_recent)
        else:
            self._assign_resident(state, self._clip_blocks_by_recency(recent_blocks, state.last_used, self.budget_bytes))

    def _clip_blocks_by_recency(self, blocks: set[int], last_used: dict[int, int], budget_bytes: int) -> set[int]:
        kept: set[int] = set()
        used = 0
        for block in sorted(blocks, key=lambda item: last_used.get(item, -1), reverse=True):
            block_bytes = self.layout.block_bytes(block)
            if kept and used + block_bytes > budget_bytes:
                continue
            kept.add(block)
            used += block_bytes
            if used >= budget_bytes:
                break
        return kept

    def _evict_lru(self, state: LayerStreamState, budget_bytes: int) -> int:
        if state.resident_bytes <= budget_bytes or len(state.resident) <= 1:
            return 0
        evicted = 0
        for victim in sorted(state.resident, key=lambda block: state.last_used.get(block, -1)):
            if state.resident_bytes <= budget_bytes or len(state.resident) <= 1:
                break
            state.resident.remove(victim)
            state.resident_bytes -= self.layout.block_bytes(victim)
            state.last_used.pop(victim, None)
            evicted += 1
        return evicted

    def _assign_resident(self, state: LayerStreamState, blocks: set[int]) -> None:
        state.resident = blocks
        state.resident_bytes = self.layout.blocks_bytes(blocks)

    def result_row(self, args: argparse.Namespace, model_name: str, model_type: str) -> dict:
        metrics = self.total.as_metrics(self.bandwidth_gbps, self.read_latency_us)
        return {
            "model": model_name,
            "model_type": model_type,
            "dataset": args.dataset,
            "split": args.split,
            "prompt_len": args.prompt_len,
            "decode_len": args.decode_len,
            "num_sequences": args.num_sequences,
            "batch_size": args.batch_size,
            "warmup_steps": self.warmup_steps,
            "include_warmup_metrics": self.include_warmup_metrics,
            **self.config.as_dict(),
            **metrics,
            "budget_bytes_per_layer": self.budget_bytes,
            "resident_ratio_actual": metrics["resident_bytes_peak"] / self.layout.layer_bytes,
        }

    def layer_rows(self, args: argparse.Namespace, model_name: str) -> list[dict]:
        rows = []
        for layer, stats in sorted(self.by_layer.items()):
            metrics = stats.as_metrics(self.bandwidth_gbps, self.read_latency_us)
            rows.append(
                {
                    "model": model_name,
                    "dataset": args.dataset,
                    "split": args.split,
                    "layer": layer,
                    **self.config.as_dict(),
                    **metrics,
                    "budget_bytes_per_layer": self.budget_bytes,
                    "resident_ratio_actual": metrics["resident_bytes_peak"] / self.layout.layer_bytes,
                }
            )
        return rows

    def step_rows(self, args: argparse.Namespace, model_name: str) -> list[dict]:
        rows = []
        for step, stats in sorted(self.by_step.items()):
            metrics = stats.as_metrics(self.bandwidth_gbps, self.read_latency_us)
            rows.append(
                {
                    "model": model_name,
                    "dataset": args.dataset,
                    "split": args.split,
                    "step": step,
                    **self.config.as_dict(),
                    **metrics,
                    "budget_bytes_per_layer": self.budget_bytes,
                }
            )
        return rows


def active_blocks_from_scores(scores: torch.Tensor, keep_frac: float, block_neurons: int) -> tuple[list[set[int]], int]:
    units = scores.shape[-1]
    keep = units if keep_frac >= 1.0 else max(1, min(units, int(round(units * keep_frac))))
    indices = scores.topk(keep, dim=-1).indices
    blocks = indices.div(block_neurons, rounding_mode="floor")
    return [set(int(value) for value in row.tolist()) for row in blocks], keep


@torch.no_grad()
def run_simulation(model, dataloader, args, dtype: torch.dtype, model_name: str) -> tuple[list[WeightResidencySimulator], BlockLayout]:
    config = model.config
    bpe = bytes_per_weight(dtype)
    hidden_dim = getattr(config, "word_embed_proj_dim", getattr(config, "hidden_size", None))
    if hidden_dim is None:
        raise ValueError("Model config must define word_embed_proj_dim or hidden_size.")
    base_layout = BlockLayout(
        hidden_dim=int(hidden_dim),
        ffn_dim=int(config.ffn_dim),
        block_neurons=1,
        bytes_per_weight=bpe,
    )
    sim_configs = build_sim_configs(args)
    simulators = [
        WeightResidencySimulator(
            config=sim_config,
            num_layers=int(config.num_hidden_layers),
            layout=BlockLayout(base_layout.hidden_dim, base_layout.ffn_dim, sim_config.block_neurons, bpe),
            warmup_steps=args.warmup_steps,
            include_warmup_metrics=args.include_warmup_metrics,
            hot_budget_frac=args.hot_budget_frac,
            bandwidth_gbps=args.bandwidth_gbps,
            read_latency_us=args.read_latency_us,
        )
        for sim_config in sim_configs
    ]
    simulators_by_demand: dict[tuple[float, int], list[WeightResidencySimulator]] = defaultdict(list)
    for sim in simulators:
        simulators_by_demand[(sim.config.keep_frac, sim.config.block_neurons)].append(sim)

    device = next(model.parameters()).device
    for (input_ids,) in tqdm(dataloader, desc=f"weight-residency-sim:{model_name}"):
        input_ids = input_ids.to(device)
        for sim in simulators:
            sim.reset_window()
        past, current_input = build_past_before_first_decode_token(model, input_ids, args.prompt_len)
        for step in range(args.decode_len):
            with OPTDecodeScoreRecorder(model, ["mlp"]) as recorder:
                model(input_ids=current_input, past_key_values=clone_cache(past), use_cache=True)
            for (kind, layer), scores in recorder.scores.items():
                if kind != "mlp":
                    continue
                for keep_frac in args.mlp_keep_fracs:
                    for block_neurons in args.block_neurons:
                        active_by_stream, keep = active_blocks_from_scores(scores, keep_frac, block_neurons)
                        for sim in simulators_by_demand[(keep_frac, block_neurons)]:
                            for stream, active_blocks in enumerate(active_by_stream):
                                sim.observe(layer, stream, step, active_blocks, keep)

            dense_next = model(input_ids=current_input, past_key_values=past, use_cache=True)
            past = dense_next.past_key_values
            if step + 1 < args.decode_len:
                current_input = input_ids[:, args.prompt_len + step : args.prompt_len + step + 1]

    return simulators, base_layout


def write_outputs(output_dir: Path, summary: dict, result_rows: list[dict], layer_rows: list[dict], step_rows: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if not result_rows:
        raise RuntimeError("No simulation results were produced.")
    with (output_dir / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result_rows[0].keys()))
        writer.writeheader()
        writer.writerows(result_rows)
    with (output_dir / "layer_stats.jsonl").open("w") as f:
        for row in layer_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    with (output_dir / "step_stats.jsonl").open("w") as f:
        for row in step_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def main() -> None:
    args = parse_args()
    validate_args(args)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    dtype = common_modeling.torch_dtype(args.dtype, device)
    model_root = common_modeling.expand_path(args.model_root)
    model_path = common_modeling.resolve_model_path(model_root, args.model)
    model_name = common_modeling.output_model_name(args.model, model_path)
    output_dir = common_modeling.expand_path(args.output_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    blocks = build_token_blocks(
        tokenizer=tokenizer,
        dataset_name=args.dataset,
        split=args.split,
        seq_len=args.prompt_len + args.decode_len,
        num_sequences=args.num_sequences,
        wikitext_root=args.wikitext_root,
        c4_root=args.c4_root,
        wikitext_variant=args.wikitext_variant,
        c4_shards=args.c4_shards,
    )
    dataloader = make_dataloader(blocks, args.batch_size)

    model, config = common_modeling.load_causal_lm(model_path, dtype)
    if getattr(config, "model_type", None) != "opt":
        raise ValueError(f"This simulator is OPT-only, got model_type={config.model_type!r}.")
    model.to(device)
    model.eval()

    simulators, layout = run_simulation(model, dataloader, args, dtype, model_name)
    result_rows = [sim.result_row(args, model_name, getattr(config, "model_type", "")) for sim in simulators]
    layer_rows = [row for sim in simulators for row in sim.layer_rows(args, model_name)]
    step_rows = [row for sim in simulators for row in sim.step_rows(args, model_name)]
    summary = {
        "args": vars(args),
        "model_path": str(model_path),
        "model_name": model_name,
        "model_type": getattr(config, "model_type", None),
        "effective_dtype": str(dtype).replace("torch.", ""),
        "device": str(device),
        "num_layers": int(config.num_hidden_layers),
        "hidden_dim": layout.hidden_dim,
        "ffn_dim": layout.ffn_dim,
        "bytes_per_weight": layout.bytes_per_weight,
        "neuron_bytes": layout.neuron_bytes,
        "full_mlp_bytes": layout.layer_bytes * int(config.num_hidden_layers),
        "cache_scope": "per_layer",
        "demand_source": "oracle_mlp_topk",
        "results": result_rows,
    }
    write_outputs(output_dir, summary, result_rows, layer_rows, step_rows)
    print(json.dumps({"results": result_rows[: min(8, len(result_rows))], "num_results": len(result_rows)}, indent=2, sort_keys=True))
    print(f"Wrote weight residency simulation to {output_dir}")


if __name__ == "__main__":
    main()
