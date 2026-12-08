"""Weight-free CPU checks for within-sequence positive-activation frequency."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.decode_sparsity.temporal_metrics import (
    pack_positive_mask,
    unpack_positive_mask,
    window_frequency_stats,
)


class WindowFrequencyTests(unittest.TestCase):
    @staticmethod
    def reference(mask, width):
        """Independent direct Python loops, including each local hotspot ranking."""
        time, neurons = mask.shape
        histogram = [0] * (width + 1)
        coverage = {q: [] for q in [.01, .05, .10]}
        for start in range(time - width + 1):
            counts = [sum(bool(mask[token, neuron]) for token in range(start, start + width))
                      for neuron in range(neurons)]
            for count in counts:
                histogram[count] += 1
            events = sum(counts)
            if events:
                ranked = sorted(counts, reverse=True)
                for q in coverage:
                    budget = max(1, round(neurons * q))
                    coverage[q].append(sum(ranked[:budget]) / events)
        observations = neurons * (time - width + 1)
        return dict(window_size=width, num_windows=time - width + 1, num_neurons=neurons,
                    histogram_counts=histogram,
                    mean_frequency=sum(i * count for i, count in enumerate(histogram)) / (observations * width),
                    always_on_rate=histogram[-1] / observations,
                    mostly_on_rate=sum(histogram[math.ceil(.8 * width):]) / observations,
                    never_on_rate=histogram[0] / observations,
                    unique_selected_fraction=1 - histogram[0] / observations,
                    hot_1pct_coverage=sum(coverage[.01]) / len(coverage[.01]) if coverage[.01] else None,
                    hot_5pct_coverage=sum(coverage[.05]) / len(coverage[.05]) if coverage[.05] else None,
                    hot_10pct_coverage=sum(coverage[.10]) / len(coverage[.10]) if coverage[.10] else None,
                    coverage_valid_windows=len(coverage[.01]))

    def assert_reference(self, mask, windows):
        rows = window_frequency_stats(mask, windows)
        self.assertEqual([row["window_size"] for row in rows], list(dict.fromkeys(windows)))
        for row in rows:
            width = row["window_size"]
            expected = self.reference(mask, width)
            self.assertEqual(set(row), set(expected))
            for name, value in expected.items():
                with self.subTest(width=width, metric=name):
                    if value is None:
                        self.assertIsNone(row[name])
                    elif isinstance(value, float):
                        self.assertAlmostEqual(row[name], value, places=12)
                    else:
                        self.assertEqual(row[name], value)
            self.assertEqual(sum(row["histogram_counts"]), mask.shape[1] * (mask.shape[0] - width + 1))
        return rows

    def test_direct_loop_reference_for_every_window_size(self):
        generator = np.random.default_rng(42)
        for shape in [(1, 1), (7, 1), (8, 13), (9, 100)]:
            mask = generator.random(shape) > .7
            original = mask.copy()
            with self.subTest(shape=shape):
                self.assert_reference(mask, list(range(1, shape[0] + 1)))
                np.testing.assert_array_equal(mask, original)

    def test_empty_and_full_have_hand_computed_histograms(self):
        for active in [False, True]:
            mask = np.full((5, 20), active, dtype=bool)
            rows = self.assert_reference(mask, [1, 3, 5])
            for row in rows:
                histogram = [0] * (row["window_size"] + 1)
                histogram[row["window_size"] if active else 0] = 20 * row["num_windows"]
                self.assertEqual(row["histogram_counts"], histogram)
                self.assertEqual(row["mean_frequency"], float(active))
                self.assertEqual(row["always_on_rate"], float(active))
                self.assertEqual(row["mostly_on_rate"], float(active))
                self.assertEqual(row["never_on_rate"], float(not active))
                self.assertEqual(row["coverage_valid_windows"], row["num_windows"] if active else 0)
                if active:
                    self.assertAlmostEqual(row["hot_1pct_coverage"], 1 / 20)
                    self.assertAlmostEqual(row["hot_5pct_coverage"], 1 / 20)
                    self.assertAlmostEqual(row["hot_10pct_coverage"], 2 / 20)
                else:
                    self.assertIsNone(row["hot_1pct_coverage"])
                    self.assertIsNone(row["hot_5pct_coverage"])
                    self.assertIsNone(row["hot_10pct_coverage"])

    def test_single_activation_excludes_empty_windows_from_coverage(self):
        mask = np.zeros((4, 3), dtype=bool)
        mask[1, 0] = True
        row = self.assert_reference(mask, [2])[0]
        self.assertEqual(row["histogram_counts"], [7, 2, 0])
        self.assertAlmostEqual(row["mean_frequency"], 1 / 9)
        self.assertEqual(row["coverage_valid_windows"], 2)
        self.assertEqual(row["hot_1pct_coverage"], 1.)
        self.assertEqual(row["hot_10pct_coverage"], 1.)

    def test_alternating_and_persistent_neurons(self):
        mask = np.array([[1, 1, 0, 0], [1, 0, 1, 0]] * 3, dtype=bool)
        rows = self.assert_reference(mask, [1, 2, 3, 6])
        by_width = {row["window_size"]: row for row in rows}
        self.assertEqual(by_width[2]["histogram_counts"], [5, 10, 5])
        self.assertEqual(by_width[2]["always_on_rate"], .25)
        self.assertEqual(by_width[2]["mean_frequency"], .5)
        self.assertEqual(by_width[6]["histogram_counts"], [1, 0, 0, 2, 0, 0, 1])

    def test_mostly_on_uses_integer_ceiling_not_rounded_threshold(self):
        for width in [3, 6, 7]:
            threshold = math.ceil(.8 * width)
            counts = [0, threshold - 1, threshold, width]
            mask = np.array([[token < count for count in counts] for token in range(width)], dtype=bool)
            row = self.assert_reference(mask, [width])[0]
            self.assertEqual(row["mostly_on_rate"], .5)
            self.assertEqual(row["always_on_rate"], .5 if threshold == width else .25)

    def test_hotspots_are_ranked_in_each_window_not_globally(self):
        mask = np.zeros((4, 100), dtype=bool)
        mask[:2, 0] = True
        mask[2:, 1] = True
        row = self.assert_reference(mask, [2])[0]
        self.assertAlmostEqual(row["hot_1pct_coverage"], 5 / 6)
        self.assertEqual(row["hot_5pct_coverage"], 1.)
        self.assertEqual(row["hot_10pct_coverage"], 1.)

    def test_coverage_is_mean_of_nonempty_window_ratios_not_pooled_counts(self):
        mask = np.zeros((3, 100), dtype=bool)
        mask[0, 0] = True
        mask[2, :4] = True
        row = self.assert_reference(mask, [1])[0]
        self.assertEqual(row["coverage_valid_windows"], 2)
        self.assertEqual(row["hot_1pct_coverage"], .625)  # (1/1 + 1/4)/2, not 2/5.

    def test_budget_rounding_ties_and_small_neuron_dimensions(self):
        for neurons in [1, 3, 10, 15, 25, 50, 150]:
            mask = np.ones((2, neurons), dtype=bool)
            row = self.assert_reference(mask, [1])[0]
            for q, name in [(.01, "hot_1pct_coverage"), (.05, "hot_5pct_coverage"), (.1, "hot_10pct_coverage")]:
                self.assertEqual(row[name], max(1, round(neurons * q)) / neurons)

    def test_window_deduplication_order_and_noncontiguous_mask(self):
        mask = np.arange(60).reshape(6, 10) % 3 == 0
        self.assert_reference(mask[:, ::2], [6, 1, 3, 1, 6])

    def test_sequences_are_analyzed_separately_without_cross_boundary_windows(self):
        first = np.ones((2, 1), dtype=bool)
        second = np.zeros((2, 1), dtype=bool)
        a = window_frequency_stats(first, [2])[0]
        b = window_frequency_stats(second, [2])[0]
        pooled_histogram = [x + y for x, y in zip(a["histogram_counts"], b["histogram_counts"])]
        self.assertEqual(pooled_histogram, [1, 0, 1])
        concatenated = window_frequency_stats(np.concatenate([first, second]), [2])[0]
        self.assertEqual(concatenated["histogram_counts"], [1, 1, 1])  # Forbidden boundary window differs.
        with self.assertRaises(ValueError):
            window_frequency_stats(np.stack([first, second]), [2])

    def test_invalid_windows_shapes_and_dtypes(self):
        mask = np.ones((5, 3), dtype=bool)
        for windows in [[0], [-1], [6], [1.5], [True]]:
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                window_frequency_stats(mask, windows)
        for bad in [mask.astype(np.int64), mask.astype(np.float32), np.ones(3, dtype=bool),
                    np.ones((2, 3, 4), dtype=bool), np.ones((0, 3), dtype=bool), np.ones((3, 0), dtype=bool)]:
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                window_frequency_stats(bad, [1])


class PositiveMaskPackingTests(unittest.TestCase):
    def test_little_endian_layout_and_padding(self):
        mask = np.array([1, 0, 1, 0, 0, 0, 0, 1, 1], dtype=bool)
        packed = pack_positive_mask(mask)
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(packed.tolist(), [133, 1])
        np.testing.assert_array_equal(unpack_positive_mask(packed, 9), mask)
        # Padding is discarded, not interpreted as extra neurons.
        np.testing.assert_array_equal(unpack_positive_mask(np.array([255, 255], dtype=np.uint8), 9), np.ones(9, dtype=bool))

    def test_round_trip_arbitrary_leading_dimensions_and_nonbyte_widths(self):
        generator = np.random.default_rng(17)
        for shape in [(1,), (7,), (8,), (9,), (19,), (3, 13), (2, 3, 17)]:
            mask = generator.random(shape) > .5
            packed = pack_positive_mask(mask)
            restored = unpack_positive_mask(packed, shape[-1])
            with self.subTest(shape=shape):
                self.assertEqual(packed.shape, (*shape[:-1], math.ceil(shape[-1] / 8)))
                self.assertEqual(packed.dtype, np.uint8)
                self.assertEqual(restored.dtype, np.bool_)
                np.testing.assert_array_equal(restored, mask)
                if shape[-1] % 8:
                    padding_mask = 255 ^ ((1 << (shape[-1] % 8)) - 1)
                    self.assertTrue(np.all((packed[..., -1] & padding_mask) == 0))

    def test_noncontiguous_arrays_and_inputs_are_not_modified(self):
        mask = np.arange(60).reshape(3, 20)[:, ::2] % 3 == 0
        original = mask.copy()
        packed = pack_positive_mask(mask)
        original_packed = packed.copy()
        np.testing.assert_array_equal(unpack_positive_mask(packed, mask.shape[-1]), mask)
        np.testing.assert_array_equal(mask, original)
        np.testing.assert_array_equal(packed, original_packed)

    def test_invalid_pack_and_unpack_inputs(self):
        for bad in [np.ones((2, 3), dtype=np.uint8), np.ones((2, 3), dtype=np.float32),
                    np.array(True), np.ones((2, 0), dtype=bool)]:
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                pack_positive_mask(bad)
        for bits, neurons in [(np.ones(2, dtype=bool), 9), (np.ones(2, dtype=np.int64), 9),
                              (np.ones(1, dtype=np.uint8), 9), (np.ones(3, dtype=np.uint8), 9),
                              (np.array(1, dtype=np.uint8), 1), (np.ones(1, dtype=np.uint8), 0),
                              (np.ones(1, dtype=np.uint8), -1), (np.ones(1, dtype=np.uint8), 1.5),
                              (np.ones(1, dtype=np.uint8), True)]:
            with self.subTest(shape=bits.shape, neurons=neurons), self.assertRaises(ValueError):
                unpack_positive_mask(bits, neurons)


class FrequencyRunnerTests(unittest.TestCase):
    def test_tiny_opt_collection_matches_dense_masks_and_batching_and_replay(self):
        import torch
        from transformers import OPTConfig
        from experiments.common import modeling as common_modeling
        from experiments.decode_sparsity.temporal_frequency import analyze_masks, run_positive_frequency

        with torch.random.fork_rng():
            torch.manual_seed(42)
            config = OPTConfig(vocab_size=31, hidden_size=8, ffn_dim=12,
                               num_hidden_layers=2, num_attention_heads=2, word_embed_proj_dim=8,
                               max_position_embeddings=16, dropout=0., attention_dropout=0.,
                               activation_function="relu")
            model = common_modeling.OPTForCausalLM(config).eval()
        blocks = torch.tensor([[2, 5, 7, 4, 8, 6], [4, 9, 6, 2, 3, 7]])
        args = SimpleNamespace(prompt_len=2, decode_len=4, num_sequences=2, frequency_windows=[1, 2, 4])
        captured, handles = {}, []
        for layer, module in enumerate(model.model.decoder.layers):
            def save(module, inputs, output, layer=layer):
                captured[layer] = (output.detach().reshape(2, 6, 12) > 0).numpy().copy()
            handles.append(module.fc1.register_forward_hook(save))
        try:
            with torch.no_grad():
                model(input_ids=blocks, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        expected = np.stack([captured[layer][:, 1:5] for layer in range(2)])
        collected_rows, collected_masks = [], []
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for batch in [1, 2]:
                loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(blocks), batch_size=batch)
                output = folder / str(batch)
                summary = run_positive_frequency(model, loader, args, torch.device("cpu"), output)
                self.assertEqual(summary["schema_version"], 3)
                self.assertEqual(summary["completed_sequences"], 2)
                self.assertEqual(summary["mask_shape_per_sequence"], [2, 4, 12])
                self.assertEqual(len(summary["results"]), 9)
                rows = [json.loads(line) for line in (output / "sequence_window_frequency.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 12)
                self.assertEqual({row["sequence_id"] for row in rows}, {0, 1})
                masks = []
                for sequence in range(2):
                    with np.load(output / "masks" / f"sequence_{sequence:04d}.npz", allow_pickle=False) as saved:
                        self.assertEqual(set(saved.files), {"positive_bits", "num_neurons", "sequence_id", "bitorder"})
                        self.assertEqual(saved["positive_bits"].shape, (2, 4, 2))
                        self.assertEqual(saved["positive_bits"].dtype, np.uint8)
                        self.assertEqual(int(saved["num_neurons"]), 12)
                        self.assertEqual(int(saved["sequence_id"]), sequence)
                        self.assertEqual(str(saved["bitorder"]), "little")
                        restored = unpack_positive_mask(saved["positive_bits"], 12)
                    np.testing.assert_array_equal(restored, expected[:, sequence])
                    masks.append(restored)
                    for layer in range(2):
                        for width in [1, 2, 4]:
                            row = next(row for row in rows if (row["sequence_id"], row["layer"], row["window_size"]) == (sequence, layer, width))
                            reference = WindowFrequencyTests.reference(restored[layer], width)
                            for key, value in reference.items():
                                if isinstance(value, float):
                                    self.assertAlmostEqual(row[key], value, places=12)
                                else:
                                    self.assertEqual(row[key], value)
                replay_dir = folder / f"replay-{batch}"
                replay = analyze_masks(output / "masks", [1, 2, 4], replay_dir, expected_sequences=2)
                self.assertEqual(replay["results"], summary["results"])
                self.assertEqual(replay["neuron_identity_results"], summary["neuron_identity_results"])
                for name in ["sequence_window_frequency.jsonl", "window_frequency_summary.csv",
                             "frequency_histograms.csv", "neuron_identity_frequency.csv"]:
                    self.assertEqual((output / name).read_bytes(), (replay_dir / name).read_bytes())
                with self.assertRaises(FileExistsError):
                    run_positive_frequency(model, loader, args, torch.device("cpu"), output)
                collected_rows.append(sorted(rows, key=lambda row: (row["sequence_id"], row["layer"], row["window_size"])))
                collected_masks.append(np.stack(masks))
            self.assertEqual(collected_rows[0], collected_rows[1])
            np.testing.assert_array_equal(collected_masks[0], collected_masks[1])
        for layer in model.model.decoder.layers:
            self.assertFalse(layer.fc1._forward_hooks)

    def test_offline_summary_and_neuron_identity_respect_sequence_and_layer_units(self):
        from experiments.decode_sparsity.temporal_frequency import RATES, analyze_masks

        masks = np.zeros((2, 2, 4, 3), dtype=bool)  # sequence, layer, time, neuron
        masks[0, 0, :, 0] = True
        masks[0, 1, 0, 1] = True
        masks[1, 1, :2, 2] = True
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            mask_dir = folder / "masks"
            mask_dir.mkdir()
            for sequence in range(2):
                np.savez(mask_dir / f"sequence_{sequence:04d}.npz", positive_bits=pack_positive_mask(masks[sequence]),
                         num_neurons=np.int64(3), sequence_id=np.int64(sequence), bitorder="little")
            output = folder / "analysis"
            summary = analyze_masks(mask_dir, [1, 2, 4], output, expected_sequences=2)
            for row in summary["results"]:
                layers = [0, 1] if row["layer"] == "all" else [row["layer"]]
                self.assertEqual(row["num_sequences"], 2)
                self.assertEqual(row["layers_averaged"], len(layers))
                self.assertEqual(row["windows_per_sequence"], 5 - row["window_size"])
                for metric in RATES:
                    sequence_values = []
                    for sequence in range(2):
                        values = [WindowFrequencyTests.reference(masks[sequence, layer], row["window_size"])[metric] for layer in layers]
                        defined = [value for value in values if value is not None]
                        if defined:
                            sequence_values.append(sum(defined) / len(defined))
                    self.assertEqual(row[metric + "_valid_sequences"], len(sequence_values))
                    if sequence_values:
                        self.assertAlmostEqual(row[metric], sum(sequence_values) / len(sequence_values), places=12)
                    else:
                        self.assertIsNone(row[metric])
            with (output / "frequency_histograms.csv").open() as stream:
                histogram_rows = list(csv.DictReader(stream))
            hist = [int(row["neuron_window_count"]) for row in histogram_rows if row["layer"] == "0" and row["window_size"] == "2"]
            self.assertEqual(hist, [15, 0, 3])
            with (output / "neuron_identity_frequency.csv").open() as stream:
                identity_rows = list(csv.DictReader(stream))
            self.assertEqual(len(identity_rows), 6)
            for row in identity_rows:
                counts = masks[:, int(row["layer"]), :, int(row["neuron_id"])].sum(axis=1)
                self.assertEqual(float(row["mean_frequency"]), float(counts.sum()) / 8)
                self.assertEqual(float(row["min_sequence_frequency"]), float(counts.min()) / 4)
                self.assertEqual(float(row["max_sequence_frequency"]), float(counts.max()) / 4)
                self.assertEqual(float(row["fraction_sequences_always_on"]), float((counts == 4).sum()) / 2)
                self.assertEqual(float(row["fraction_sequences_high_frequency"]), float((counts >= 4).sum()) / 2)
            with self.assertRaises(ValueError):
                analyze_masks(mask_dir, [1], folder / "bad-count", expected_sequences=3)


if __name__ == "__main__":
    unittest.main()
