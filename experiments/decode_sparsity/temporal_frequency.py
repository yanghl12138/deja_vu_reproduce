"""Positive-only mask collection and replayable sliding-window frequency analysis."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.decode_sparsity.temporal_metrics import (
    pack_positive_mask, unpack_positive_mask, window_frequency_stats,
)

RATES = ["mean_frequency", "always_on_rate", "mostly_on_rate", "never_on_rate",
         "unique_selected_fraction", "hot_1pct_coverage", "hot_5pct_coverage", "hot_10pct_coverage"]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_masks(mask_dir: Path, windows: list[int], output_dir: Path, expected_sequences: int | None = None) -> dict:
    """Analyze saved masks without loading a model; window and sequence boundaries stay distinct."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(mask_dir.glob("sequence_*.npz"))
    if not paths or expected_sequences is not None and len(paths) != expected_sequences:
        raise ValueError("Missing packed sequence masks")
    rows = []
    shape = None
    seen = set()
    neuron_sums = neuron_always = neuron_hot = minimum = maximum = None
    with (output_dir / "sequence_window_frequency.jsonl").open("w") as stream:
        for path in tqdm(paths, desc="frequency-replay"):
            with np.load(path, allow_pickle=False) as saved:
                sequence_id = int(saved["sequence_id"])
                d = int(saved["num_neurons"])
                if str(saved["bitorder"]) != "little":
                    raise ValueError("Unknown packed mask bit order")
                mask = unpack_positive_mask(saved["positive_bits"], d)
            if mask.ndim != 3 or sequence_id in seen:
                raise ValueError("Masks must be [layer,time,neuron] with unique sequence IDs")
            seen.add(sequence_id)
            if shape is None:
                shape = mask.shape
                layers, length, d = shape
                neuron_sums = np.zeros((layers, d), dtype=np.int64)
                neuron_always = np.zeros_like(neuron_sums)
                neuron_hot = np.zeros_like(neuron_sums)
                minimum = np.full_like(neuron_sums, length)
                maximum = np.zeros_like(neuron_sums)
            if mask.shape != shape:
                raise ValueError("Sequence mask shapes differ")
            counts = mask.sum(axis=1, dtype=np.int64)
            neuron_sums += counts
            neuron_always += counts == length
            neuron_hot += counts * 5 >= 4 * length
            np.minimum(minimum, counts, out=minimum)
            np.maximum(maximum, counts, out=maximum)
            for layer, local_mask in enumerate(mask):
                for row in window_frequency_stats(local_mask, windows):
                    row.update(sequence_id=sequence_id, layer=layer)
                    rows.append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
    if seen != set(range(len(paths))):
        raise ValueError("Sequence IDs must be contiguous from zero")
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["layer"], row["window_size"])].append(row)
        grouped[("all", row["window_size"])].append(row)
    summaries, histogram_rows = [], []
    for (layer, w), items in grouped.items():
        by_sequence = defaultdict(list)
        for row in items:
            by_sequence[row["sequence_id"]].append(row)
        result = dict(layer=layer, window_size=w, num_sequences=len(paths),
                      windows_per_sequence=shape[1]-w+1, num_neurons=shape[2],
                      layers_averaged=shape[0] if layer == "all" else 1)
        # Average defined layers within a sequence before averaging sequences.
        for metric in RATES:
            values = []
            for observations in by_sequence.values():
                defined = [r[metric] for r in observations if r[metric] is not None]
                if defined:
                    values.append(float(np.mean(defined)))
            result[metric] = float(np.mean(values)) if values else None
            result[metric+"_valid_sequences"] = len(values)
        hist = np.array([r["histogram_counts"] for r in items], dtype=np.int64).sum(axis=0)
        denominator = int(hist.sum())
        for count, population in enumerate(hist):
            histogram_rows.append(dict(layer=layer, window_size=w, activation_count=count,
                                       activation_frequency=count/w, neuron_window_count=int(population),
                                       total_neuron_windows=denominator, fraction=int(population)/denominator))
        result["coverage_valid_windows"] = sum(r["coverage_valid_windows"] for r in items)
        summaries.append(result)
    write_csv(output_dir / "window_frequency_summary.csv", summaries)
    write_csv(output_dir / "frequency_histograms.csv", histogram_rows)
    identity_rows = []
    fields = ["layer", "neuron_id", "mean_frequency", "min_sequence_frequency", "max_sequence_frequency",
              "fraction_sequences_always_on", "fraction_sequences_high_frequency"]
    with (output_dir / "neuron_identity_frequency.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for layer in range(shape[0]):
            for neuron in range(shape[2]):
                writer.writerow(dict(layer=layer, neuron_id=neuron,
                    mean_frequency=neuron_sums[layer,neuron]/(len(paths)*shape[1]),
                    min_sequence_frequency=minimum[layer,neuron]/shape[1],
                    max_sequence_frequency=maximum[layer,neuron]/shape[1],
                    fraction_sequences_always_on=neuron_always[layer,neuron]/len(paths),
                    fraction_sequences_high_frequency=neuron_hot[layer,neuron]/len(paths)))
        for layer in [*range(shape[0]), "all"]:
            idx = slice(None) if layer == "all" else layer
            identity_rows.append(dict(layer=layer,
                always_in_every_sequence_fraction=float(np.mean(neuron_always[idx] == len(paths))),
                high_in_at_least_80pct_sequences_fraction=float(np.mean(neuron_hot[idx]*5 >= 4*len(paths))),
                mean_neuron_frequency=float(np.mean(neuron_sums[idx]/(len(paths)*shape[1])))))
    return dict(schema_version=3, completed_sequences=len(paths), frequency_windows=list(windows),
                mask_shape_per_sequence=list(shape), packed_bitorder="little", results=summaries,
                neuron_identity_results=identity_rows)


@torch.no_grad()
def run_positive_frequency(model, dataloader, args, device: torch.device, output_dir: Path) -> dict:
    from experiments.decode_sparsity.run_temporal_locality import OPTDecodeScoreRecorder
    from experiments.decode_sparsity.run_decode_sparsity import build_past_before_first_decode_token, clone_cache

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite frequency output: {output_dir}")
    mask_dir = output_dir / "masks"
    mask_dir.mkdir(parents=True)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sequence_id = 0
    timings = dict(dense_seconds=0., mask_write_seconds=0., statistics_seconds=0.)
    for (input_ids,) in tqdm(dataloader, desc="positive-frequency-collection"):
        tick = time.perf_counter()
        input_ids = input_ids.to(device)
        past, current_input = build_past_before_first_decode_token(model, input_ids, args.prompt_len)
        steps = defaultdict(list)
        for step in range(args.decode_len):
            with OPTDecodeScoreRecorder(model, ["mlp"], record_pre_activation=True) as recorder:
                model(input_ids=current_input, past_key_values=clone_cache(past), use_cache=True)
            for (_, layer), z in recorder.pre_activation.items():
                raw = z.numpy()
                if not np.isfinite(raw).all():
                    raise ValueError("Nonfinite pre-ReLU activations")
                steps[layer].append(raw > 0)
            dense_next = model(input_ids=current_input, past_key_values=past, use_cache=True)
            past = dense_next.past_key_values
            if step+1 < args.decode_len:
                current_input = input_ids[:, args.prompt_len+step:args.prompt_len+step+1]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings["dense_seconds"] += time.perf_counter()-tick
        tick = time.perf_counter()
        stacked = np.stack([np.stack(steps[layer]) for layer in sorted(steps)])  # [L,T,B,D]
        for batch in range(input_ids.shape[0]):
            positive = stacked[:,:,batch]
            np.savez(mask_dir/f"sequence_{sequence_id:04d}.npz", positive_bits=pack_positive_mask(positive),
                     num_neurons=np.int64(positive.shape[-1]), sequence_id=np.int64(sequence_id), bitorder="little")
            sequence_id += 1
        timings["mask_write_seconds"] += time.perf_counter()-tick
        progress = dict(phase="collecting", completed_sequences=sequence_id, planned_sequences=args.num_sequences,
                        elapsed_seconds=time.perf_counter()-started, timings=timings)
        (output_dir / "progress.json").write_text(json.dumps(progress, indent=2)+"\n")
        print(json.dumps(progress), flush=True)
    tick = time.perf_counter()
    (output_dir / "progress.json").write_text(json.dumps(dict(phase="analyzing", completed_sequences=sequence_id,
        planned_sequences=args.num_sequences, elapsed_seconds=time.perf_counter()-started))+"\n")
    summary = analyze_masks(mask_dir, args.frequency_windows, output_dir, expected_sequences=args.num_sequences)
    timings["statistics_seconds"] = time.perf_counter()-tick
    summary.update(timings=timings, elapsed_seconds=time.perf_counter()-started,
                   peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Recompute frequency statistics from saved positive-only masks; no GPU/model required.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--windows", nargs="+", type=int, default=[1,2,4,8,16,128])
    parser.add_argument("--output-dir", type=Path, required=True, help="New, empty directory for offline analysis")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Offline output directory must be empty")
    summary = analyze_masks(args.run_dir/"masks", args.windows, args.output_dir)
    (args.output_dir/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"completed_sequences":summary["completed_sequences"]}))


if __name__ == "__main__":
    main()
