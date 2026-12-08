"""Small, weight-free CPU checks for OPT temporal-locality measurements."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
from transformers import OPTConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import modeling as common_modeling
from experiments.common.targets import topk_mask_with_keep
from experiments.decode_sparsity import run_temporal_locality as legacy
from experiments.decode_sparsity.temporal_metrics import (
    analyze_window,
    selection_masks,
    summarize_windows,
)

MODES = ["post_relu_topk", "positive_only", "pre_relu_topk"]


class SelectionMaskTests(unittest.TestCase):
    def test_positive_negative_zero_and_fewer_positives_than_k(self):
        z = torch.tensor([[4., 3., 2., 1.], [-4., -3., -2., -1.],
                          [0., 0., 0., 0.], [2., -3., 0., -1.]])
        masks = selection_masks(z, MODES, [.5])
        self.assertEqual(set(masks), {("post_relu_topk", .5),
                                     ("pre_relu_topk", .5), ("positive_only", None)})
        self.assertTrue(torch.equal(masks[("positive_only", None)], z > 0))
        self.assertTrue(torch.equal(masks[("pre_relu_topk", .5)], torch.tensor(
            [[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0]], dtype=torch.bool)))
        for mode in ["post_relu_topk", "pre_relu_topk"]:
            self.assertTrue(torch.equal(masks[(mode, .5)].sum(-1), torch.full((4,), 2)))
        # Selecting k units is not the same operation as selecting positive support.
        self.assertEqual(int(masks[("positive_only", None)][3].sum()), 1)
        self.assertEqual(int(masks[("positive_only", None)][1].sum()), 0)

    def test_pre_relu_ties_use_ascending_neuron_index(self):
        z = torch.tensor([[2., 2., 2., 1., 1., -1.],
                          [-1., -1., -1., -2., -2., -3.]])
        mask = selection_masks(z, ["pre_relu_topk"], [.5])[("pre_relu_topk", .5)]
        self.assertTrue(torch.equal(mask, torch.tensor([[1, 1, 1, 0, 0, 0]] * 2, dtype=torch.bool)))

    def test_post_relu_matches_old_topk_exactly_including_zero_ties(self):
        generator = torch.Generator().manual_seed(17)
        z = torch.randn(3, 7, 11, generator=generator)
        z[0].zero_()
        z[1] = -z[1].abs()
        for frac in [.01, .2, .5, 1.]:
            with self.subTest(frac=frac):
                actual = selection_masks(z, ["post_relu_topk"], [frac])[("post_relu_topk", frac)]
                old_mask, keep = topk_mask_with_keep(z.relu().cpu(), frac)
                direct = torch.zeros_like(z, dtype=torch.bool)
                direct.scatter_(-1, torch.topk(z.relu().cpu(), keep, dim=-1).indices, True)
                self.assertTrue(torch.equal(actual, old_mask))
                self.assertTrue(torch.equal(actual, direct))

    def test_k_one_k_full_and_multiple_leading_dimensions(self):
        for shape in [(4,), (3, 4), (2, 3, 4)]:
            z = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape) - 2
            masks = selection_masks(z, MODES, [.01, 1.])
            self.assertEqual(len(masks), 5)  # positive_only is independent of keep fraction.
            for mode in ["pre_relu_topk", "post_relu_topk"]:
                small, full = masks[(mode, .01)], masks[(mode, 1.)]
                self.assertEqual(small.shape, z.shape)
                self.assertEqual(small.dtype, torch.bool)
                self.assertEqual(small.device.type, "cpu")
                self.assertTrue(torch.all(small.sum(-1) == 1))
                self.assertTrue(full.all())
            self.assertTrue(torch.equal(masks[("positive_only", None)], z > 0))

    def test_nonfinite_inputs_are_rejected_for_every_rule(self):
        for value in [float("nan"), float("inf"), -float("inf")]:
            for mode in MODES:
                with self.subTest(value=value, mode=mode), self.assertRaises(ValueError):
                    selection_masks(torch.tensor([[1., value, 0.]]), [mode], [.5])


class WindowMetricTests(unittest.TestCase):
    @staticmethod
    def fixture():
        mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0],
                             [0, 0, 0, 0], [0, 1, 1, 0]], dtype=torch.bool)
        positive = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0],
                                 [0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.bool)
        permutations = torch.tensor([[0, 1, 2, 3], [3, 1, 0, 2], [2, 0, 3, 1]])
        return mask, positive, permutations

    @staticmethod
    def reference(mask, positive, lag, orders):
        # Deliberately use Python sets, not the implementation's tensor reductions.
        recalls, jaccards, agreements, intersections, pos_intersections = [], [], [], [], []
        empty_current = empty_previous = empty_both = 0
        for order in orders:
            selected = [set(torch.where(mask[index])[0].tolist()) for index in order]
            supported = [set(torch.where(mask[index] & positive[index])[0].tolist()) for index in order]
            for t in range(lag, len(order)):
                current, previous = selected[t], selected[t - lag]
                intersection, union = current & previous, current | previous
                empty_current += not current
                empty_previous += not previous
                empty_both += not union
                if current:
                    recalls.append(len(intersection) / len(current))
                if union:
                    jaccards.append(len(intersection) / len(union))
                agreements.append(1 - len(current ^ previous) / mask.shape[1])
                intersections.append(len(intersection))
                pos_intersections.append(len(supported[t] & supported[t - lag]))
        average = lambda values: sum(values) / len(values) if values else None
        return dict(overlap_recall=average(recalls), jaccard=average(jaccards),
                    mask_agreement=average(agreements), intersection_mean=average(intersections),
                    positive_intersection_mean=average(pos_intersections),
                    zero_intersection_mean=average([a - b for a, b in zip(intersections, pos_intersections)]),
                    num_pairs=len(intersections), valid_recall_pairs=len(recalls),
                    valid_jaccard_pairs=len(jaccards), empty_current_pairs=empty_current,
                    empty_previous_pairs=empty_previous, empty_both_pairs=empty_both)

    def test_hand_computed_metrics_and_empty_current_denominator(self):
        mask, positive, permutations = self.fixture()
        rows, _ = analyze_window(mask, positive, [1, 2], permutations)
        actual = {row["lag"]: row for row in rows if row["condition"] == "actual"}
        self.assertEqual(len(rows), 4)
        row = actual[1]
        self.assertAlmostEqual(row["overlap_recall"], 1 / 3)
        self.assertAlmostEqual(row["jaccard"], 2 / 9)
        self.assertAlmostEqual(row["mask_agreement"], .5)
        self.assertAlmostEqual(row["intersection_mean"], 2 / 3)
        self.assertAlmostEqual(row["positive_intersection_mean"], 1 / 3)
        self.assertAlmostEqual(row["zero_intersection_mean"], 1 / 3)
        self.assertEqual(row["valid_recall_pairs"], 2)
        self.assertEqual(row["empty_current_pairs"], 1)
        self.assertAlmostEqual(actual[2]["overlap_recall"], 1.)
        self.assertAlmostEqual(actual[2]["jaccard"], 1 / 3)
        self.assertAlmostEqual(actual[2]["mask_agreement"], .625)

    def test_shuffle_is_pooled_pair_reference_and_intersection_decomposes(self):
        mask, positive, permutations = self.fixture()
        rows, _ = analyze_window(mask, positive, [1, 2, 3], permutations)
        for row in rows:
            orders = [list(range(len(mask)))] if row["condition"] == "actual" else permutations.tolist()
            expected = self.reference(mask, positive, row["lag"], orders)
            with self.subTest(condition=row["condition"], lag=row["lag"]):
                for key, value in expected.items():
                    if value is None:
                        self.assertIsNone(row[key])
                    else:
                        self.assertAlmostEqual(row[key], value, places=6, msg=key)
                self.assertAlmostEqual(row["intersection_mean"],
                                       row["positive_intersection_mean"] + row["zero_intersection_mean"])

    def test_every_permutation_preserves_frequency_diagnostics(self):
        mask, positive, permutations = self.fixture()
        _, frequency = analyze_window(mask, positive, [1], permutations)
        for order in permutations:
            _, shuffled_frequency = analyze_window(mask[order], positive[order], [1], permutations)
            self.assertEqual(frequency, shuffled_frequency)
        # Explicit nonuniform fixture: counts are [2,3,2,0], seven selected cells.
        self.assertAlmostEqual(frequency["mean_frequency"], 7 / 16)
        self.assertAlmostEqual(frequency["always_on_rate"], 0.)
        self.assertAlmostEqual(frequency["never_on_rate"], .25)
        self.assertAlmostEqual(frequency["zero_fill_fraction"], 4 / 7)
        self.assertAlmostEqual(frequency["zero_fill_tokens_fraction"], .75)

    def test_empty_and_full_masks_have_unambiguous_metrics(self):
        permutations = torch.tensor([[0, 1, 2], [2, 0, 1]])
        for selected in [False, True]:
            mask = torch.full((3, 4), selected, dtype=torch.bool)
            rows, frequency = analyze_window(mask, mask, [1, 2], permutations)
            for row in rows:
                self.assertEqual(row["mask_agreement"], 1.)
                if selected:
                    self.assertEqual(row["overlap_recall"], 1.)
                    self.assertEqual(row["jaccard"], 1.)
                    self.assertEqual(row["positive_intersection_mean"], 4.)
                else:
                    self.assertIsNone(row["overlap_recall"])
                    self.assertIsNone(row["jaccard"])
                    self.assertEqual(row["valid_recall_pairs"], 0)
                    self.assertEqual(row["valid_jaccard_pairs"], 0)
                    self.assertEqual(row["empty_both_pairs"], row["num_pairs"])
                    self.assertEqual(row["intersection_mean"], 0.)
            self.assertEqual(frequency["mean_frequency"], float(selected))
            if not selected:
                self.assertIsNone(frequency["zero_fill_fraction"])
                self.assertIsNone(frequency["frequency_entropy"])
                self.assertIsNone(frequency["frequency_gini"])

    def test_single_unit_and_invalid_pairing_inputs(self):
        mask = torch.ones((3, 1), dtype=torch.bool)
        permutations = torch.tensor([[0, 1, 2]])
        _, frequency = analyze_window(mask, mask, [1], permutations)
        self.assertEqual(frequency["frequency_entropy"], 0.)
        self.assertEqual(frequency["frequency_gini"], 0.)
        for lags in [[0], [-1], [3]]:
            with self.subTest(lags=lags), self.assertRaises(ValueError):
                analyze_window(mask, mask, lags, permutations)
        for bad in [torch.tensor([[0, 0, 2]]), torch.tensor([[0, 1, 3]]), torch.tensor([[0, 1]])]:
            with self.subTest(permutations=bad), self.assertRaises(ValueError):
                analyze_window(mask, mask, [1], bad)


class WindowSummaryTests(unittest.TestCase):
    @staticmethod
    def row(sequence, layer, condition, value, num_pairs=1):
        return dict(sequence_id=sequence, layer=layer, condition=condition,
                    selection_mode="positive_only", keep_frac=None, lag=1,
                    overlap_recall=value, num_pairs=num_pairs)

    def test_equal_window_means_paired_bootstrap_and_layer_aggregation(self):
        rows = []
        for sequence, layer, actual, shuffled, pairs in [
            (0, 0, .9, .4, 1000), (0, 1, .5, .2, 1000), (1, 0, .3, .2, 1)
        ]:
            rows.extend([self.row(sequence, layer, "actual", actual, pairs),
                         self.row(sequence, layer, "shuffled", shuffled, pairs)])
        summaries = summarize_windows(rows, seed=42)
        self.assertEqual(summaries, summarize_windows(rows, seed=42))
        by_layer = {row["layer"]: row for row in summaries}
        self.assertEqual(set(by_layer), {0, 1, "all"})
        layer = by_layer[0]
        self.assertEqual(layer["num_windows"], 2)
        self.assertAlmostEqual(layer["actual_overlap_recall"], .6)
        self.assertAlmostEqual(layer["shuffled_overlap_recall"], .3)
        self.assertAlmostEqual(layer["actual_minus_shuffled_overlap_recall"], .3)
        self.assertAlmostEqual(layer["actual_minus_shuffled_overlap_recall_ci_low"], .1)
        self.assertAlmostEqual(layer["actual_minus_shuffled_overlap_recall_ci_high"], .5)
        combined = by_layer["all"]
        self.assertEqual(combined["num_windows"], 2)  # Windows, not 3 independent layers.
        self.assertAlmostEqual(combined["actual_overlap_recall"], .5)
        self.assertAlmostEqual(combined["shuffled_overlap_recall"], .25)
        self.assertAlmostEqual(combined["actual_minus_shuffled_overlap_recall"], .25)
        self.assertAlmostEqual(combined["actual_minus_shuffled_overlap_recall_ci_low"], .1)
        self.assertAlmostEqual(combined["actual_minus_shuffled_overlap_recall_ci_high"], .4)

    def test_unpaired_undefined_metrics_do_not_become_paired_across_layers(self):
        rows = [self.row(0, 0, "actual", None), self.row(0, 0, "shuffled", .1),
                self.row(0, 1, "actual", .8), self.row(0, 1, "shuffled", None)]
        combined = next(row for row in summarize_windows(rows) if row["layer"] == "all")
        self.assertEqual(combined["actual_overlap_recall"], .8)
        self.assertEqual(combined["shuffled_overlap_recall"], .1)
        self.assertEqual(combined["actual_overlap_recall_num_windows"], 1)
        self.assertIsNone(combined["actual_minus_shuffled_overlap_recall"])
        self.assertIsNone(combined["actual_minus_shuffled_overlap_recall_ci_low"])
        self.assertIsNone(combined["actual_minus_shuffled_overlap_recall_ci_high"])
        self.assertEqual(combined["actual_minus_shuffled_overlap_recall_num_windows"], 0)

    def test_empty_summary_and_duplicate_window_rejection(self):
        self.assertEqual(summarize_windows([]), [])
        row = self.row(0, 0, "actual", .5)
        with self.assertRaises(ValueError):
            summarize_windows([row, row.copy()])


class RecorderCompatibilityTests(unittest.TestCase):
    @staticmethod
    def model():
        with torch.random.fork_rng():
            torch.manual_seed(42)
            config = OPTConfig(vocab_size=31, hidden_size=8, ffn_dim=12,
                               num_hidden_layers=2, num_attention_heads=2,
                               word_embed_proj_dim=8, max_position_embeddings=16,
                               dropout=0., attention_dropout=0., activation_function="relu")
            return common_modeling.OPTForCausalLM(config).eval()

    def test_raw_fc1_capture_preserves_dense_logits_scores_keys_and_device(self):
        model = self.model()
        tokens = torch.tensor([[2, 5, 7], [4, 9, 6]])
        captured = {}
        handles = []
        for index, layer in enumerate(model.model.decoder.layers):
            def save_fc1(module, inputs, output, index=index):
                captured[index] = output.detach().float().reshape(-1, output.shape[-1]).clone()
            handles.append(layer.fc1.register_forward_hook(save_fc1))
        try:
            with torch.no_grad():
                dense = model(input_ids=tokens, use_cache=False).logits
                with legacy.OPTDecodeScoreRecorder(model, ["mlp", "attn"]) as old:
                    old_logits = model(input_ids=tokens, use_cache=False).logits
                self.assertEqual(old.pre_activation, {})
                with legacy.OPTDecodeScoreRecorder(model, ["mlp", "attn"], record_pre_activation=True) as new:
                    new_logits = model(input_ids=tokens, use_cache=False).logits
            self.assertTrue(torch.equal(dense, old_logits))
            self.assertTrue(torch.equal(dense, new_logits))
            expected_keys = {(kind, layer) for kind in ["mlp", "attn"] for layer in range(2)}
            self.assertEqual(set(old.scores), expected_keys)
            self.assertEqual(set(new.scores), expected_keys)
            self.assertEqual(set(new.pre_activation), {("mlp", 0), ("mlp", 1)})
            for key in expected_keys:
                self.assertTrue(torch.equal(old.scores[key], new.scores[key]))
                self.assertEqual(new.scores[key].device.type, "cpu")
                self.assertEqual(new.scores[key].dtype, torch.float32)
                self.assertFalse(new.scores[key].requires_grad)
            for index in range(2):
                z = new.pre_activation[("mlp", index)]
                self.assertTrue(torch.equal(z, captured[index]))
                self.assertTrue(torch.equal(new.scores[("mlp", index)], z.relu()))
                self.assertEqual(z.shape, (6, 12))
                self.assertEqual(z.device.type, "cpu")
                self.assertFalse(z.requires_grad)
        finally:
            for handle in handles:
                handle.remove()
        # Exiting both recorder contexts must remove their hooks.
        for layer in model.model.decoder.layers:
            self.assertFalse(layer.fc1._forward_hooks)
            self.assertFalse(layer.self_attn.out_proj._forward_pre_hooks)

    def test_recording_attention_only_does_not_add_mlp_raw_values(self):
        model = self.model()
        with torch.no_grad(), legacy.OPTDecodeScoreRecorder(model, ["attn"], record_pre_activation=True) as recorder:
            model(input_ids=torch.tensor([[2, 3]]), use_cache=False)
        self.assertEqual(recorder.pre_activation, {})
        self.assertEqual(set(recorder.scores), {("attn", 0), ("attn", 1)})

    def test_comparison_runner_batching_preserves_independent_windows(self):
        model = self.model()
        blocks = torch.tensor([[2, 5, 7, 4, 8, 6], [4, 9, 6, 2, 3, 7]])
        args = SimpleNamespace(prompt_len=2, decode_len=4, num_sequences=2,
                               seed=42, shuffle_repeats=3, selection_modes=MODES,
                               mlp_keep_fracs=[.5], lags=[1, 2])
        runs = []
        with tempfile.TemporaryDirectory() as folder:
            for batch in [1, 2]:
                loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(blocks), batch_size=batch)
                output = Path(folder) / str(batch)
                summary = legacy.run_selection_comparison(model, loader, args, torch.device("cpu"), output)
                self.assertEqual(summary["completed_sequences"], 2)
                self.assertEqual(len(summary["results"]), 3 * 3 * 2)
                self.assertTrue(all(r["num_windows"] == 2 for r in summary["results"]))
                rows = [json.loads(line) for line in (output / "sequence_local_metrics.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 2 * 2 * 3 * 2 * 2)
                self.assertEqual({r["sequence_id"] for r in rows}, {0, 1})
                self.assertTrue(all(r["num_pairs"] == (4-r["lag"])*(3 if r["condition"] == "shuffled" else 1) for r in rows))
                runs.append(sorted(rows, key=lambda r: (r["sequence_id"], r["layer"], r["selection_mode"], r["lag"], r["condition"])))
            self.assertEqual(runs[0], runs[1])

    def test_legacy_tracker_output_interfaces_and_window_reset(self):
        tracker = legacy.TemporalLocalityTracker({"mlp": [.5]}, [1], 2)
        a, b = torch.tensor([[4., 3., 0., 0.]]), torch.tensor([[0., 3., 4., 0.]])
        for first, second in [(a, b), (b, a)]:
            tracker.observe({("mlp", 0): first})
            tracker.observe({("mlp", 0): second})
            tracker.finish_window()
        self.assertFalse(tracker.histories)
        self.assertFalse(tracker.frequency_counts)
        local = [value.as_dict("tiny-opt", "fixture", "validation") for value in tracker.local.values()]
        frequency = [value.as_dict("tiny-opt", "fixture", "validation") for value in tracker.frequency.values()]
        self.assertEqual(len(local), 1)
        self.assertEqual(local[0]["num_samples"], 2)  # No cross-window adjacent pair.
        self.assertEqual(local[0]["overlap_recall"], .5)
        self.assertAlmostEqual(local[0]["jaccard"], 1 / 3)
        self.assertEqual(frequency[0]["num_windows"], 2)
        self.assertEqual(frequency[0]["mean_frequency"], .5)
        args = SimpleNamespace(dataset="fixture", split="validation", prompt_len=2,
                               decode_len=2, num_sequences=2, batch_size=1, lags=[1])
        rows = legacy.result_rows(local, frequency, args, "tiny-opt", "opt")
        self.assertEqual(rows[0]["kind"], "mlp")
        self.assertEqual(rows[0]["keep_frac"], .5)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            legacy.write_outputs(output, {"results": rows}, local, frequency, rows)
            self.assertEqual({path.name for path in output.iterdir()},
                             {"summary.json", "local_overlap_metrics.jsonl", "global_frequency_metrics.jsonl", "results.csv"})
            self.assertEqual(json.loads((output / "summary.json").read_text())["results"], rows)
            self.assertEqual(json.loads((output / "local_overlap_metrics.jsonl").read_text()), local[0])
            self.assertEqual(json.loads((output / "global_frequency_metrics.jsonl").read_text()), frequency[0])
            with (output / "results.csv").open() as stream:
                saved = list(csv.DictReader(stream))
            self.assertEqual(len(saved), 1)
            self.assertEqual(float(saved[0]["overlap_recall"]), .5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
