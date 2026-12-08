"""CPU-only tests for optional signed OPT preactivation collection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import torch
from transformers import OPTConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "predictor"))
sys.path.insert(0, str(ROOT))
from experiments.predictor import collect_data as collect
from models.opt.modeling_opt import OPTForCausalLM


class PreReluCollectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = OPTForCausalLM(OPTConfig(
            vocab_size=20, hidden_size=8, ffn_dim=12, num_hidden_layers=2,
            num_attention_heads=2, word_embed_proj_dim=8, max_position_embeddings=16,
            dropout=0, attention_dropout=0, activation_function="relu",
        )).eval()
        self.ids = torch.tensor([[2, 4, 8, 3], [3, 8, 5, 2]])
        self.batches = [(row.unsqueeze(0),) for row in self.ids]
        self.metadata = dict(model="opt-125m", dataset="wikitext", split="train",
                             seq_len=4, num_sequences=2, dtype="float32", batch_size=1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference = self.root / "reference"
        with torch.no_grad(), collect.PredictorDataCollector(self.model, collect_mlp=True, collect_attn=False) as collector:
            for (ids,) in self.batches:
                self.model(input_ids=ids, use_cache=False)
        for layer in range(2):
            folder = self.reference / f"layer_{layer}"
            folder.mkdir(parents=True)
            torch.save(torch.cat(collector.mlp_features[layer]), folder / "mlp_features.pt")
            torch.save(torch.cat(collector.mlp_importance[layer]), folder / "mlp_importance.pt")
            (folder / "metadata.json").write_text(json.dumps({**self.metadata, "layer": layer}))

    def run_collection(self, output=None, batches=None):
        return collect.collect_preactivation_layer(
            self.model, self.batches if batches is None else batches, torch.device("cpu"), 1,
            self.reference, output or self.root / "sidecar", self.metadata,
        )

    def test_signed_float32_exact_alignment_and_order_hash(self):
        result = self.run_collection()
        path = self.root / "sidecar" / "layer_1"
        raw = torch.load(path / "mlp_preactivation.pt", weights_only=True)
        self.assertEqual(raw.dtype, torch.float32)
        self.assertEqual(tuple(raw.shape), (8, 12))
        self.assertTrue((raw < 0).any())
        self.assertTrue((raw > 0).any())
        self.assertEqual(result["token_ids_sha256"], hashlib.sha256(self.ids.numpy().astype("<i8").tobytes()).hexdigest())
        self.assertTrue(result["alignment"]["features"]["exact"])
        self.assertTrue(result["alignment"]["importance"]["exact"])
        self.assertEqual(json.loads((path / "metadata.json").read_text()), result)
        self.assertFalse((self.root / "sidecar" / "layer_0").exists())
        with self.assertRaises(FileExistsError):
            self.run_collection()

    def test_importance_mismatch_fails_before_sidecar_publication(self):
        path = self.reference / "layer_1" / "mlp_importance.pt"
        reference = torch.load(path, weights_only=True)
        reference[0, 0] += 1
        torch.save(reference, path)
        with self.assertRaisesRegex(ValueError, r"importance alignment failed: mismatches=1, max_abs_diff="):
            self.run_collection()
        self.assertFalse((self.root / "sidecar").exists())
        self.assertEqual(len(self.model.model.decoder.layers[1].fc1._forward_hooks), 0)

    def test_reordered_tokens_fail_feature_alignment(self):
        with self.assertRaisesRegex(ValueError, "features alignment failed"):
            self.run_collection(batches=list(reversed(self.batches)))

    def test_reference_and_nested_output_are_rejected(self):
        for output in (self.reference, self.reference / "nested", self.root):
            with self.assertRaisesRegex(ValueError, "separate, non-nested"):
                self.run_collection(output=output)

    def test_shape_nonfinite_and_reference_metadata_errors(self):
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            collect._check_alignment(torch.zeros(2, 3), torch.zeros(2, 4), "features")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            collect._check_alignment(torch.tensor([float("nan")]), torch.zeros(1), "features")
        self.metadata["dtype"] = "bfloat16"
        with self.assertRaisesRegex(ValueError, "Reference metadata dtype mismatch"):
            self.run_collection()

    def test_sharded_reference_and_original_fp16_storage_conversion(self):
        folder = self.root / "shards_reference"
        (folder / "shards").mkdir(parents=True)
        torch.save(torch.tensor([[1.0]], dtype=torch.float16), folder / "shards" / "mlp_features_00000.pt")
        torch.save(torch.tensor([[2.0]], dtype=torch.float16), folder / "shards" / "mlp_features_00001.pt")
        self.assertEqual(collect._reference_tensor(folder, "features").tolist(), [[1.0], [2.0]])
        result = collect._check_alignment(torch.tensor([1.0001]), torch.tensor([1.0], dtype=torch.float16), "features")
        self.assertTrue(result["exact"])

    def test_optional_mode_requires_historical_configuration(self):
        args = SimpleNamespace(protocol_id=None, layer=0, output_dir=str(self.root / "out"),
            preactivation_reference_dir=str(self.reference), dataset="wikitext", split="train",
            seq_len=256, num_sequences=64, batch_size=1, collect_kinds=["mlp"], flush_every=0, dtype="bfloat16")
        collect._validate_preactivation_args(args, Path("/models/opt-125m"), torch.device("cuda"), torch.bfloat16)
        args.num_sequences = 2
        with self.assertRaisesRegex(ValueError, "num-sequences=64"):
            collect._validate_preactivation_args(args, Path("/models/opt-125m"), torch.device("cpu"), torch.float32)

    def test_optional_mode_accepts_larger_opt_checkpoints(self):
        args = SimpleNamespace(protocol_id=None, layer=0, output_dir=str(self.root / "out"),
            preactivation_reference_dir=str(self.reference), dataset="wikitext", split="train",
            seq_len=256, num_sequences=64, batch_size=1, collect_kinds=["mlp"], flush_every=0, dtype="bfloat16")
        for name in ("opt-125m", "opt-350m", "opt-1.3b", "opt-6.7b"):
            collect._validate_preactivation_args(
                args, Path(f"/models/{name}"), torch.device("cuda"), torch.bfloat16)
        self.assertEqual(collect.PREACTIVATION_MODELS["opt-125m"], (768, 3072, 12))
        self.assertEqual(collect.PREACTIVATION_MODELS["opt-350m"], (1024, 4096, 24))
        self.assertEqual(collect.PREACTIVATION_MODELS["opt-1.3b"], (2048, 8192, 24))
        self.assertEqual(collect.PREACTIVATION_MODELS["opt-6.7b"], (4096, 16384, 32))
        with self.assertRaisesRegex(ValueError, "opt-125m/opt-350m/opt-1.3b/opt-6.7b"):
            collect._validate_preactivation_args(
                args, Path("/models/opt-13b"), torch.device("cuda"), torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "opt-125m/opt-350m/opt-1.3b/opt-6.7b"):
            collect._validate_preactivation_args(
                args, Path("/models/opt-6.7b"), torch.device("cuda"), torch.float32)


if __name__ == "__main__":
    unittest.main()
