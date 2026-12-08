"""CPU coverage for signed labels, legacy evaluation, and epoch snapshots."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
PREDICTOR = ROOT / "experiments" / "predictor"
sys.path.insert(0, str(PREDICTOR))
import dataset as data
import train_predictor as train


def fixture(root: Path) -> tuple[Path, Path]:
    cache, sidecar = root / "cache", root / "sidecar"
    metadata = dict(model="opt-125m", layer=0, seq_len=2, num_sequences=4, dtype="bfloat16")
    generator = torch.Generator().manual_seed(42)
    features = torch.randn(8, 3, generator=generator)
    signed = torch.randn(8, 4, generator=generator)
    for folder in (cache / "layer_0", sidecar / "layer_0"):
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(json.dumps(metadata))
    torch.save(features.half(), cache / "layer_0/mlp_features.pt")
    torch.save(signed.relu().half(), cache / "layer_0/mlp_importance.pt")
    torch.save(signed, sidecar / "layer_0/mlp_preactivation.pt")
    return cache, sidecar


def cli(cache: Path, sidecar: Path, output: Path, epochs: int, *extra: str) -> subprocess.CompletedProcess:
    command = [
        sys.executable, str(PREDICTOR / "train_predictor.py"),
        "--kind", "mlp", "--model", "opt-125m", "--layer", "0",
        "--data-dir", str(cache), "--preactivation-dir", str(sidecar),
        "--mlp-label-strategy", "pre_relu_topk", "--mlp-keep-frac", "0.5",
        "--rank", "2", "--epochs", str(epochs), "--batch-size", "3",
        "--valid-ratio", "0.25", "--seed", "0", "--device", "cpu",
        "--output-dir", str(output), *extra,
    ]
    return subprocess.run(
        command, cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True, text=True, timeout=90,
    )


class SignedLabelTests(unittest.TestCase):
    def test_signed_order_ties_rounding_and_full_retention(self):
        signed = torch.tensor([[2., -1., -1., -4.], [-4., -2., -3., -1.]])
        actual = data.labels_from_preactivation(signed, 0.5)
        torch.testing.assert_close(actual, torch.tensor([[1., 1., 0., 0.], [0., 1., 0., 1.]]))
        self.assertTrue((actual.sum(-1) == 2).all())
        self.assertTrue(data.labels_from_preactivation(torch.zeros(2, 3072), 0.1).sum(-1).eq(307).all())
        self.assertTrue(data.labels_from_preactivation(signed, 1).eq(1).all())
        # Raw signed ordering is neither magnitude ordering nor post-ReLU tie ordering.
        self.assertFalse(torch.equal(actual, data.topk_mask(signed.abs(), 0.5).float()))
        for keep in (0, -0.1, 1.1):
            with self.assertRaises(ValueError):
                data.labels_from_preactivation(signed, keep)
        for value in (float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                data.labels_from_preactivation(torch.tensor([[value, 0.]]), 0.5)

    def test_sidecar_validation_and_independent_importance(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache, sidecar = fixture(Path(tmp))
            features, importance, metadata = data.load_paired_tensors(
                cache, feature_layer=0, feature_kind="mlp", target_layer=0, target_kind="mlp",
            )
            signed, provenance = data.load_mlp_preactivation(sidecar, 0, importance, metadata["target_metadata"])
            self.assertEqual(signed.dtype, torch.float32)
            self.assertTrue((signed < 0).any())
            self.assertTrue((importance >= 0).all())
            self.assertEqual(provenance["metadata"]["dtype"], "bfloat16")
            side_meta_path = sidecar / "layer_0/metadata.json"
            original = json.loads(side_meta_path.read_text())
            for field, value in (("model", "llama"), ("layer", 1), ("seq_len", 4), ("dtype", "float16")):
                side_meta_path.write_text(json.dumps({**original, field: value}))
                with self.assertRaises(ValueError):
                    data.load_mlp_preactivation(sidecar, 0, importance, metadata["target_metadata"])
            side_meta_path.write_text(json.dumps(original))
            tensor_path = sidecar / "layer_0/mlp_preactivation.pt"
            for bad in (signed.half(), signed[:1], torch.full_like(signed, float("nan"))):
                torch.save(bad, tensor_path)
                with self.assertRaises(ValueError):
                    data.load_mlp_preactivation(sidecar, 0, importance, metadata["target_metadata"])
            self.assertEqual(tuple(features.shape), (8, 3))

    def test_evaluation_uses_post_relu_importance_not_signed_labels(self):
        class Fixed(torch.nn.Module):
            def forward(self, features):
                return torch.tensor([[-2., 4., 3., -1.]]).expand(len(features), -1)

        signed = torch.tensor([[2., -0.1, -0.2, -3.]])
        labels = data.labels_from_preactivation(signed, 0.5)
        dataset = data.PredictorLayerDataset(torch.zeros(1, 3), signed.relu(), labels)
        metrics = train.evaluate(Fixed(), DataLoader(dataset), torch.device("cpu"), "mlp", 0.5)
        self.assertEqual(metrics["predictor_coverage"], 0)
        self.assertEqual(metrics["coverage_recall"], 0)
        self.assertEqual(metrics["oracle_coverage"], 1)

    def test_importance_loss_uses_post_relu_weights_and_keeps_class_weight(self):
        signed = torch.tensor([[2., -0.1, -0.2, -3.]])
        labels = data.labels_from_preactivation(signed, 0.5)
        importance = signed.relu()
        logits = torch.tensor([[0.4, -0.3, 0.2, -0.7]], requires_grad=True)
        pos_weight = torch.full((4,), 3.)
        weights = train.importance_weight_tensor(importance, 0.5, 10.)
        torch.testing.assert_close(weights, torch.tensor([[3., 1., 1., 1.]]))
        # The selected negative preactivation is a positive label, but weight=1.
        self.assertEqual(labels[0, 1].item(), 1.)
        manual_bce = (3 * labels * torch.nn.functional.softplus(-logits)
                      + (1 - labels) * torch.nn.functional.softplus(logits))
        expected = (manual_bce * weights).sum() / 6
        actual = train.objective_bce_loss(
            logits, labels, importance, pos_weight, 0.5, "importance_weighted_bce", 10.,
        )
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        torch.testing.assert_close(
            train.importance_weight_tensor(importance, 0.5, 1.5),
            torch.tensor([[1.5, 1., 1., 1.]]),
        )
        zero = torch.zeros_like(importance)
        torch.testing.assert_close(train.importance_weight_tensor(zero, 0.5, 10.), torch.ones_like(zero))
        torch.testing.assert_close(
            train.objective_bce_loss(logits, labels, zero, pos_weight, 0.5, "importance_weighted_bce", 10.),
            train.objective_bce_loss(logits, labels, zero, pos_weight, 0.5, "pos_weighted_bce", 10.),
        )

    def test_cpu_best_state_is_a_snapshot(self):
        model = torch.nn.Linear(2, 2)
        before = train.copy_state_dict_to_cpu(model)
        original = before["weight"].clone()
        with torch.no_grad():
            model.weight.add_(1)
        torch.testing.assert_close(before["weight"], original, rtol=0, atol=0)


class TrainingCliTests(unittest.TestCase):
    def assert_ok(self, result):
        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)

    def test_milestone_prefix_equivalence_and_compatible_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache, sidecar = fixture(root)
            self.assert_ok(cli(cache, sidecar, root / "short", 2))
            self.assert_ok(cli(cache, sidecar, root / "long", 3, "--save-epochs", "1", "2", "3"))
            self.assert_ok(cli(cache, sidecar, root / "plain", 3))
            for suffix in ("", "_best", "_last"):
                short = torch.load(root / f"short/mlp/layer_0{suffix}.pt", weights_only=False)
                milestone = torch.load(root / f"long/epochs2/mlp/layer_0{suffix}.pt", weights_only=False)
                self.assertEqual(short["history"], milestone["history"])
                self.assertEqual(milestone["epoch_budget"], 2)
                self.assertLessEqual(milestone["best_epoch"], 2)
                for key in short["state_dict"]:
                    torch.testing.assert_close(short["state_dict"][key], milestone["state_dict"][key], rtol=0, atol=0)
                final = torch.load(root / f"long/mlp/layer_0{suffix}.pt", weights_only=False)
                plain = torch.load(root / f"plain/mlp/layer_0{suffix}.pt", weights_only=False)
                self.assertEqual(final["history"], plain["history"])
                for key in final["state_dict"]:
                    torch.testing.assert_close(final["state_dict"][key], plain["state_dict"][key], rtol=0, atol=0)
            checkpoint = torch.load(root / "long/epochs2/mlp/layer_0_best.pt", weights_only=False)
            self.assertEqual(checkpoint["label_strategy"], "pre_relu_topk")
            self.assertEqual(checkpoint["label_provenance"]["source"], "signed_fc1_output_before_relu")
            self.assertEqual(checkpoint["label_provenance"]["tie_break"], "score_descending_then_neuron_index_ascending")
            self.assertEqual(checkpoint["pos_weight_value"], 1)
            self.assertEqual(checkpoint["pos_weight_scope"], "all_cached_labels_legacy")
            self.assertEqual((checkpoint["train_num_tokens"], checkpoint["valid_num_tokens"]), (6, 2))
            model = train.build_predictor(checkpoint["input_dim"], checkpoint["output_dim"], checkpoint["rank"])
            model.load_state_dict(checkpoint["state_dict"])
            self.assertEqual(tuple(model(torch.zeros(1, 3)).shape), (1, 4))
            last = torch.load(root / "long/epochs2/mlp/layer_0_last.pt", weights_only=False)
            self.assertEqual(last["state_epoch"], 2)
            first = torch.load(root / "long/epochs1/mlp/layer_0_best.pt", weights_only=False)
            self.assertEqual(first["state_epoch"], 1)

    def test_importance_weighted_prefix_and_save_rng_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache, sidecar = fixture(root)
            loss_args = ("--loss-type", "importance_weighted_bce", "--importance-weight-max", "10")
            self.assert_ok(cli(cache, sidecar, root / "short", 2, *loss_args))
            self.assert_ok(cli(cache, sidecar, root / "long", 3, *loss_args, "--save-epochs", "2", "3"))
            self.assert_ok(cli(cache, sidecar, root / "plain", 3, *loss_args))
            for suffix in ("", "_best", "_last"):
                short = torch.load(root / f"short/mlp/layer_0{suffix}.pt", weights_only=False)
                milestone = torch.load(root / f"long/epochs2/mlp/layer_0{suffix}.pt", weights_only=False)
                self.assertEqual(short["history"], milestone["history"])
                self.assertEqual(milestone["loss_type"], "importance_weighted_bce")
                self.assertEqual(milestone["importance_weight_max"], 10.)
                self.assertEqual(milestone["label_strategy"], "pre_relu_topk")
                self.assertEqual(milestone["selection_metric"], "recall_at_k")
                self.assertLessEqual(milestone["best_epoch"], 2)
                for key in short["state_dict"]:
                    torch.testing.assert_close(short["state_dict"][key], milestone["state_dict"][key], rtol=0, atol=0)
                final = torch.load(root / f"long/mlp/layer_0{suffix}.pt", weights_only=False)
                plain = torch.load(root / f"plain/mlp/layer_0{suffix}.pt", weights_only=False)
                self.assertEqual(final["history"], plain["history"])
                for key in final["state_dict"]:
                    torch.testing.assert_close(final["state_dict"][key], plain["state_dict"][key], rtol=0, atol=0)
            self.assertTrue(all(torch.isfinite(torch.tensor(list(row.values()))).all() for row in final["history"]))

    def test_legacy_default_labels_and_weight_scope_are_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache, sidecar = fixture(root)
            result = cli(
                cache, sidecar, root / "legacy", 1,
                "--mlp-label-strategy", "nonzero", "--preactivation-dir", "",
            )
            self.assert_ok(result)
            checkpoint = torch.load(root / "legacy/mlp/layer_0_best.pt", weights_only=False)
            importance = torch.load(cache / "layer_0/mlp_importance.pt").float()
            labels = (importance > 0).float()
            positive = labels.sum().item()
            expected = min(100., (labels.numel() - positive) / max(1., positive))
            self.assertEqual(checkpoint["label_strategy"], "nonzero")
            self.assertIsNone(checkpoint["label_provenance"])
            self.assertEqual(checkpoint["pos_weight_value"], expected)
            self.assertFalse((root / "legacy/epochs1").exists())

    def test_reject_unsupported_cli_combinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache, sidecar = fixture(root)
            cases = (
                ("--kind", "attn"), ("--model", "llama"),
                ("--save-epochs", "0"), ("--save-epochs", "4"),
                ("--protocol-id", "opt-predictor-factorial-v1"),
                ("--mlp-label-strategy", "nonzero"), ("--preactivation-dir", ""),
            )
            for extra in cases:
                with self.subTest(extra=extra):
                    result = cli(cache, sidecar, root / "rejected", 3, *extra)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("ValueError", result.stderr)
            self.assertFalse((root / "rejected").exists())


if __name__ == "__main__":
    unittest.main()
