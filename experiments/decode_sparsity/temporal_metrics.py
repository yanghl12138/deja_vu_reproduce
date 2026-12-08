"""Selection rules and within-window temporal locality; no model or I/O dependencies."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import torch
from torch import Tensor


_METRICS = (
    "overlap_recall", "jaccard", "mask_agreement", "intersection_mean",
    "positive_intersection_mean", "zero_intersection_mean", "zero_intersection_fraction",
)


@torch.no_grad()
def selection_masks(
    z: Tensor, modes: list[str], fracs: list[float]
) -> dict[tuple[str, float | None], Tensor]:
    """Select along the last dimension of finite real activations ``z[..., D]``.

    Return bool masks on z's device, keyed by (mode, fraction). positive_only
    appears once with fraction None and means z > 0. post_relu_topk uses CPU
    torch.topk(ReLU(z)) without changing dtype, tie-breaking, or selected indices.
    pre_relu_topk uses stable descending argsort(z), so ties favor lower indices.
    Fractions are in (0, 1]; k = max(1, min(D, round(D * fraction))).
    """
    allowed = {"post_relu_topk", "positive_only", "pre_relu_topk"}
    if z.ndim < 1 or z.shape[-1] < 1 or not z.is_floating_point():
        raise ValueError("z must be a real floating tensor with a nonempty last dimension")
    if not bool(torch.isfinite(z).all()):
        raise ValueError("z contains nonfinite activations")
    if set(modes) - allowed:
        raise ValueError(f"Unknown selection modes: {set(modes) - allowed}")
    fractions = list(dict.fromkeys(float(frac) for frac in fracs))
    if any(not math.isfinite(frac) or not 0 < frac <= 1 for frac in fractions):
        raise ValueError("fracs must be finite values in (0, 1]")
    result = {}
    cpu_relu = None
    pre_order = None
    for mode in dict.fromkeys(modes):
        if mode == "positive_only":
            result[(mode, None)] = z > 0
            continue
        if mode == "post_relu_topk":
            cpu_relu = torch.relu(z.detach().cpu())
        else:
            pre_order = torch.argsort(z, dim=-1, descending=True, stable=True)
        for frac in fractions:
            k = max(1, min(z.shape[-1], round(z.shape[-1] * frac)))
            indices = (
                torch.topk(cpu_relu, k, dim=-1).indices.to(z.device)
                if mode == "post_relu_topk" else pre_order[..., :k]
            )
            mask = torch.zeros_like(z, dtype=torch.bool)
            mask.scatter_(-1, indices, True)
            result[(mode, frac)] = mask
    return result


def _pairwise_counts(mask: Tensor, positive: Tensor) -> tuple[Tensor, Tensor]:
    """Two exact binary FP32 products, on the mask device, returned as CPU ints."""
    cuda = mask.device.type == "cuda"
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32 if cuda else None
    try:
        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        # Explicitly defeat an outer autocast context as well as CUDA TF32.
        with torch.autocast(device_type=mask.device.type, enabled=False):
            values = mask.float()
            intersections = (values @ values.T).round().to(dtype=torch.int64).cpu()
            values = (mask & positive).float()
            positive_intersections = (values @ values.T).round().to(dtype=torch.int64).cpu()
    finally:
        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    return intersections, positive_intersections


@torch.no_grad()
def analyze_window(
    mask: Tensor, positive: Tensor, lags: list[int], permutations: Tensor
) -> tuple[list[dict], dict]:
    """Analyze one sequence/layer window, never joining different sequences.

    mask and positive are bool [T,D] on the same device; positive means z>0.
    permutations is long [R,T], R>=1, each row a permutation of range(T).
    Each positive lag < T yields actual and shuffled rows; shuffled means pool
    all R*(T-lag) pairs. Recall divides by CURRENT selection size, Jaccard by
    union, and undefined ratios are None. Agreement and intersection means use
    every pair. Counts are num_pairs, valid_recall_pairs, valid_jaccard_pairs,
    empty_current_pairs, empty_previous_pairs, empty_both_pairs.

    Positive intersection requires selection AND positivity at both endpoints;
    zero intersection is the remainder (at least one zero-filled endpoint).
    Its fraction is total zero intersection / total intersection, not a mean
    of pairwise fractions. Pair matrices are formed once, using exact FP32
    binary products (autocast/TF32 disabled), then indexed on CPU: memory is
    O(T*D + T*T + R*T), never O(R*lags*T*D). D must be <= 2**24.

    Frequency diagnostics are per window, with positive_count_mean,
    selected_count_mean, zero_fill_count_mean reporting counts per token.
    zero_fill_fraction is selected nonpositive entries / selected entries
    (None if no selections), and
    zero_fill_tokens_fraction is the fraction of tokens with any such entry.
    Mostly/rarely thresholds are >=0.8/<=0.05. Entropy is selection-mass
    Shannon entropy / log(D); entropy and Gini are None for empty total mass
    (both 0 for nonempty D=1). All outputs are CPU Python numbers or None.
    """
    if mask.ndim != 2 or positive.shape != mask.shape:
        raise ValueError("mask and positive must have the same [T,D] shape")
    if mask.dtype != torch.bool or positive.dtype != torch.bool or mask.device != positive.device:
        raise ValueError("mask and positive must be bool tensors on the same device")
    t, d = mask.shape
    if t < 1 or not 1 <= d <= 2**24:
        raise ValueError("Require T >= 1 and 1 <= D <= 2**24 for exact FP32 counts")
    if any(isinstance(lag, bool) or not isinstance(lag, int) or not 1 <= lag < t for lag in lags):
        raise ValueError("Each lag must be an integer in [1,T)")
    if permutations.dtype != torch.long or permutations.ndim != 2 or permutations.shape[1] != t:
        raise ValueError("permutations must be long [R,T]")
    permutations = permutations.cpu()
    if permutations.shape[0] < 1 or not torch.equal(
        permutations.sort(dim=-1).values,
        torch.arange(t).expand(permutations.shape[0], -1),
    ):
        raise ValueError("Each permutation row must contain every token index exactly once")

    intersection, positive_intersection = _pairwise_counts(mask, positive)
    selected = intersection.diag()
    rows = []
    for lag in dict.fromkeys(lags):
        for condition, current, previous in (
            ("actual", torch.arange(lag, t), torch.arange(t - lag)),
            ("shuffled", permutations[:, lag:].reshape(-1), permutations[:, :-lag].reshape(-1)),
        ):
            inter = intersection[current, previous]
            pos_inter = positive_intersection[current, previous]
            zero_inter = inter - pos_inter
            current_count, previous_count = selected[current], selected[previous]
            union = current_count + previous_count - inter
            valid_recall, valid_jaccard = current_count > 0, union > 0
            empty_current, empty_previous = current_count == 0, previous_count == 0
            rows.append({
                "lag": lag,
                "condition": condition,
                "num_pairs": inter.numel(),
                "valid_recall_pairs": int(valid_recall.sum()),
                "valid_jaccard_pairs": int(valid_jaccard.sum()),
                "empty_current_pairs": int(empty_current.sum()),
                "empty_previous_pairs": int(empty_previous.sum()),
                "empty_both_pairs": int((empty_current & empty_previous).sum()),
                "overlap_recall": float((inter[valid_recall].double() / current_count[valid_recall]).mean())
                if bool(valid_recall.any()) else None,
                "jaccard": float((inter[valid_jaccard].double() / union[valid_jaccard]).mean())
                if bool(valid_jaccard.any()) else None,
                "mask_agreement": float((1 - (current_count + previous_count - 2 * inter).double() / d).mean()),
                "intersection_mean": float(inter.double().mean()),
                "positive_intersection_mean": float(pos_inter.double().mean()),
                "zero_intersection_mean": float(zero_inter.double().mean()),
                "zero_intersection_fraction": float(zero_inter.sum().double() / inter.sum())
                if int(inter.sum()) else None,
            })

    counts = mask.sum(dim=0).cpu().numpy().astype(np.float64)
    frequencies = counts / t
    selected_total = int(selected.sum())
    positive_total = int(positive.sum().item())
    filler = selected - positive_intersection.diag()
    filler_total = int(filler.sum())
    entropy = gini = None
    if selected_total:
        probs = counts[counts > 0] / selected_total
        entropy = float(-(probs * np.log(probs)).sum() / math.log(d)) if d > 1 else 0.0
        index = np.arange(1, d + 1, dtype=np.float64)
        gini = float(((2 * index - d - 1) * np.sort(counts)).sum() / (d * selected_total))
    freq = {
        "num_tokens": t,
        "num_units": d,
        "positive_fraction": positive_total / (t * d),
        "positive_count_mean": positive_total / t,
        "selected_fraction": selected_total / (t * d),
        "selected_count_mean": selected_total / t,
        "zero_fill_count_mean": filler_total / t,
        "zero_fill_fraction": filler_total / selected_total if selected_total else None,
        "zero_fill_tokens_fraction": float((filler > 0).double().mean()),
        "always_on_rate": float(np.mean(frequencies == 1)),
        "never_on_rate": float(np.mean(frequencies == 0)),
        "mostly_on_rate": float(np.mean(frequencies >= 0.8)),
        "rarely_on_rate": float(np.mean(frequencies <= 0.05)),
        "unique_selected_fraction": float(np.mean(frequencies > 0)),
        "mean_frequency": float(frequencies.mean()),
        "frequency_entropy": entropy,
        "frequency_gini": gini,
    }
    return rows, freq


def _mean_defined(values) -> float | None:
    defined = [float(value) for value in values if value is not None]
    if any(not math.isfinite(value) for value in defined):
        raise ValueError("Metric values must be finite or None")
    return float(np.mean(defined)) if defined else None


def _bootstrap_stats(values: np.ndarray, draws: np.ndarray) -> tuple[float | None, float | None, float | None, int]:
    valid = np.isfinite(values)
    count = int(valid.sum())
    if not count:
        return None, None, None, 0
    samples = values[draws]
    sample_counts = np.isfinite(samples).sum(axis=1)
    sums = np.where(np.isfinite(samples), samples, 0).sum(axis=1)
    means = sums[sample_counts > 0] / sample_counts[sample_counts > 0]
    low, high = np.quantile(means, [0.025, 0.975])
    return float(values[valid].mean()), float(low), float(high), count


def summarize_windows(local_rows: list[dict], seed: int = 42) -> list[dict]:
    """Equal-window means and 1000 paired window-bootstrap 95% percentile CIs.

    Input rows are analyze_window rows plus selection_mode, keep_frac, layer,
    sequence_id (the window identity), lag, condition. One row per condition
    and window is required. Group by mode/fraction/layer/lag; pair actual and
    shuffled by sequence_id before differencing. Missing/None metrics remain
    undefined and are excluded per metric. No pooling by token-pair counts.

    Also add layer='all': average available layers WITHIN each sequence and
    condition before aggregation; paired differences require both endpoints
    within a layer before the within-sequence mean. Thus layers are never
    independent bootstrap units. sequence_id must uniquely identify a window.

    Wide output fields: selection_mode,keep_frac,layer,lag,num_windows and,
    for each metric, actual_<metric>, shuffled_<metric>, and
    actual_minus_shuffled_<metric>, each accompanied by _ci_low, _ci_high,
    _num_windows. Counts describe the number of defined window observations.
    All random draws are reproducible from seed; all outputs are Python scalars.
    """
    groups = defaultdict(dict)
    for row in local_rows:
        key = (row["selection_mode"], row["keep_frac"], row["layer"], row["lag"])
        if row["layer"] == "all":
            raise ValueError("Input layer='all' is reserved for within-sequence aggregation")
        condition = row["condition"]
        if condition not in {"actual", "shuffled"}:
            raise ValueError(f"Unknown condition: {condition}")
        window = groups[key].setdefault(row["sequence_id"], {})
        if condition in window:
            raise ValueError("Duplicate row for the same mode/fraction/layer/lag/window/condition")
        window[condition] = row

    # Values are paired before any averaging across layers.
    per_window = {}
    across_layers = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for key, windows in groups.items():
        per_window[key] = {}
        all_key = (key[0], key[1], "all", key[3])
        for sequence_id, conditions in windows.items():
            values = {}
            for metric in _METRICS:
                actual = _mean_defined([conditions.get("actual", {}).get(metric)])
                shuffled = _mean_defined([conditions.get("shuffled", {}).get(metric)])
                for prefix, value in (
                    ("actual", actual), ("shuffled", shuffled),
                    ("actual_minus_shuffled", actual - shuffled if actual is not None and shuffled is not None else None),
                ):
                    name = f"{prefix}_{metric}"
                    values[name] = value
                    across_layers[all_key][sequence_id][name].append(value)
            per_window[key][sequence_id] = values
    for key, windows in across_layers.items():
        per_window[key] = {
            sequence_id: {name: _mean_defined(values) for name, values in metrics.items()}
            for sequence_id, metrics in windows.items()
        }

    rng = np.random.default_rng(seed)
    result = []
    for key in sorted(per_window, key=lambda k: (k[0], -1 if k[1] is None else k[1], str(k[2]), k[3])):
        windows = list(per_window[key].values())
        n = len(windows)
        draws = rng.integers(0, n, size=(1000, n))
        summary = dict(zip(("selection_mode", "keep_frac", "layer", "lag"), key))
        summary["num_windows"] = n
        for name in windows[0]:
            values = np.array([window[name] if window[name] is not None else np.nan for window in windows])
            mean, low, high, count = _bootstrap_stats(values, draws)
            summary.update({name: mean, f"{name}_ci_low": low, f"{name}_ci_high": high,
                            f"{name}_num_windows": count})
        result.append(summary)
    return result


def window_frequency_stats(mask: np.ndarray, windows: list[int]) -> list[dict]:
    """Measure neuron frequencies in every stride-one window of one sequence.

    ``mask`` is a bool NumPy array [T,D], with T,D >= 1. Each requested integer
    window size W must be in [1,T]; duplicate sizes are reported once, in input
    order. Integer prefix sums give counts for N=T-W+1 windows. Each output row
    contains window_size, num_windows=N, num_neurons=D, histogram_counts (W+1
    Python ints, totaling N*D), mean_frequency, always_on_rate, mostly_on_rate
    (count >= ceil(0.8*W)), never_on_rate, and unique_selected_fraction. Rates
    weight every window/neuron observation equally; mean_frequency is count/W.

    hot_1pct_coverage, hot_5pct_coverage, hot_10pct_coverage are the mean fraction
    of activation events covered by the top max(1,round(D*q)) neurons selected
    SEPARATELY inside each window. Empty windows are excluded;
    coverage_valid_windows counts nonempty windows, and all-empty coverage
    is None. Count histograms compute these exact top-count sums without neuron
    sorting or any cross-window/global ranking. Memory is O(T*D + T*W).
    """
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.ndim != 2:
        raise ValueError("mask must be a bool NumPy array [T,D]")
    t, d = mask.shape
    if t < 1 or d < 1:
        raise ValueError("mask must have nonempty time and neuron dimensions")
    if any(isinstance(w, (bool, np.bool_)) or not isinstance(w, (int, np.integer))
           or not 1 <= w <= t for w in windows):
        raise ValueError("Each window size must be an integer in [1,T]")
    prefix = np.empty((t + 1, d), dtype=np.int64)
    prefix[0] = 0
    np.cumsum(mask, axis=0, dtype=np.int64, out=prefix[1:])
    rows = []
    for w in dict.fromkeys(int(w) for w in windows):
        n = t - w + 1
        counts = prefix[w:] - prefix[:-w]
        # Encode the window in each bincount index to retain local rankings.
        counts += (np.arange(n, dtype=np.int64) * (w + 1))[:, None]
        hist = np.bincount(counts.ravel(), minlength=n * (w + 1)).reshape(n, w + 1)
        histogram = hist.sum(axis=0)
        totals = hist @ np.arange(w + 1, dtype=np.int64)
        valid = totals > 0
        valid_windows = int(valid.sum())
        observations = n * d
        mostly_threshold = (4 * w + 4) // 5
        row = {
            "window_size": w,
            "num_windows": n,
            "num_neurons": d,
            "histogram_counts": histogram.tolist(),
            "mean_frequency": int(totals.sum()) / (observations * w),
            "always_on_rate": int(histogram[w]) / observations,
            "mostly_on_rate": int(histogram[mostly_threshold:].sum()) / observations,
            "never_on_rate": int(histogram[0]) / observations,
            "unique_selected_fraction": int(histogram[1:].sum()) / observations,
            "coverage_valid_windows": valid_windows,
        }
        # Sum of top-k counts = sum_{c=1..W} min(k, #neurons with count>=c).
        survival = np.cumsum(hist[:, ::-1], axis=1)[:, ::-1][:, 1:]
        for percent in (1, 5, 10):
            k = max(1, round(d * (percent / 100)))
            covered = np.minimum(survival, k).sum(axis=1)
            row[f"hot_{percent}pct_coverage"] = (
                float(np.mean(covered[valid] / totals[valid])) if valid_windows else None
            )
        rows.append(row)
    return rows


def pack_positive_mask(mask: np.ndarray) -> np.ndarray:
    """Pack bool NumPy ``mask[...,D]`` along D, little-endian within each byte.

    Require at least one dimension and D>=1; arbitrary (possibly empty) leading
    dimensions are preserved. Return uint8 [...,ceil(D/8)], zero-padding the
    unused high bits of the final byte. Store D separately for exact unpacking.
    """
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.ndim < 1:
        raise ValueError("mask must be a bool NumPy array with at least one dimension")
    if mask.shape[-1] < 1:
        raise ValueError("mask must have a nonempty last dimension")
    return np.packbits(mask, axis=-1, bitorder="little")


def unpack_positive_mask(bits: np.ndarray, D: int) -> np.ndarray:
    """Unpack uint8 NumPy ``bits[...,ceil(D/8)]`` to bool ``[...,D]``.

    D is a positive integer; bits must have at least one dimension and exactly
    ceil(D/8) bytes on its last axis. Ignore high padding bits beyond D; preserve
    all leading dimensions and use the same little-endian order as packing.
    """
    if isinstance(D, (bool, np.bool_)) or not isinstance(D, (int, np.integer)) or D < 1:
        raise ValueError("D must be a positive integer")
    if not isinstance(bits, np.ndarray) or bits.dtype != np.uint8 or bits.ndim < 1:
        raise ValueError("bits must be a uint8 NumPy array with at least one dimension")
    if bits.shape[-1] != (D + 7) // 8:
        raise ValueError("bits last dimension must equal ceil(D/8)")
    return np.unpackbits(bits, axis=-1, count=int(D), bitorder="little").astype(np.bool_)
