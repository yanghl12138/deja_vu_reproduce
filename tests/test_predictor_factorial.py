"""CPU-only protocol contract tests; no model downloads or GPU initialization."""
from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from experiments.predictor.factorial_core import (
    METHODS, TokenSampler, aggregate_blocks, atomic_json, block_metrics, code_fingerprint,
    configure, derive_seed, digest, file_hash, labels, loss_parts, matrix, mechanism,
    mechanism_summary, nested_subset, read_json, stable_topk, tensor_hash, versioned, weights,
)
from experiments.predictor.factorial_cache import prune_layer_cache
from experiments.predictor.factorial_data import (
    LayerShards, audit_pools, build_pools, content_hash, load_pool, normalize, write_layer_shard,
)
from experiments.predictor.factorial_lm import OPTHooks, CheckpointBank, collect_layer, evaluate_config, full_retention_check
from experiments.predictor.factorial_train import (
    class_statistics, effective_update, load_resume, train_layer, validate,
)
from experiments.predictor.models import build_predictor

# Small CPU kernels should not spawn a machine-sized thread pool.
torch.set_num_threads(1)


def pool_meta(pool, n=4, seq=4, corpus="wikitext"):
    blocks = []
    for i in range(n):
        tokens = torch.arange(i * seq, (i + 1) * seq) + (1000 if pool == "valid" else 2000 if pool == "eval" else 0)
        blocks.append({"pool": pool, "corpus": corpus, "official_split": {"train": "train", "valid": "validation", "eval": "test"}[pool],
            "block_id": f"{corpus}/{pool}/{i}", "token_ids_hash": tensor_hash(tokens), "source_cluster": f"{pool}/{i}",
            "source_spans": [{"content_hash": digest([pool, i]), "path": "fixture", "row_or_document_id": i,
                              "token_start": 0, "token_end": seq}], "dedup_actions": []})
    meta = versioned(pool=pool, corpus=corpus, seq_len=seq, tokenizer_hash="tokenizer-fixture", blocks=blocks)
    meta["pool_hash"] = digest(meta)
    return meta


def make_cache(folder, pool, x=None, a=None, layer=0, shard_blocks=1):
    folder = Path(folder)
    meta = pool_meta(pool)
    g = torch.Generator().manual_seed(13 if pool == "train" else 17)
    x = torch.randn(16, 3, generator=g) if x is None else x
    a = torch.rand(16, 5, generator=g) if a is None else a
    a = a.clone()
    a[a < .45] = 0
    shards = []
    for start in range(0, 4, shard_blocks):
        count = min(shard_blocks, 4 - start)
        shards.append(write_layer_shard(folder, x[start*4:(start+count)*4], a[start*4:(start+count)*4],
            meta["blocks"][start:start+count], 4, start*4, len(shards)))
    manifest = versioned(pool_hash=meta["pool_hash"], pool_manifest=meta, layer=layer,
        model_hash="model-fixture", tokenizer_hash="tokenizer-fixture", input_dim=3, output_dim=5,
        seq_len=4, feature_source="final_layer_norm_input", importance_source="float32_relu_fc1_output",
        code_hash=code_fingerprint(), shards=shards)
    manifest["manifest_hash"] = digest(manifest)
    atomic_json(folder / "layer_manifest.json", manifest)
    return LayerShards(folder), x.half().float(), a.half().float()


def tiny_config(method="D", steps=6):
    return versioned(config_id="tiny-fixture-" + method, model="opt-125m", corpus="wikitext", n_blocks=4,
        seq_len=4, seed=0, method=method, label_strategy=METHODS[method][0], loss_type=METHODS[method][1],
        k=.4, rank=2, input_dim=3, output_dim=5, layers=[0], max_steps=steps, effective_batch=8,
        valid_interval=2, save_steps=[1, 3, 6], lr=1e-3, weight_decay=.01, diagnostic=True)


class PrimitiveTests(unittest.TestCase):
    def test_matrix_and_cross_domain_counts(self):
        main = matrix()
        full = matrix(True)
        self.assertEqual(len(main), 288)
        self.assertEqual(sum(len(c["layers"]) for c in main), 6624)
        self.assertEqual(len(full), 480)
        self.assertEqual(sum(len(c["layers"]) for c in full) - 6624, 4416)
        self.assertEqual(sum(len(c["eval_domains"]) * len(c["checkpoint_kinds"]) for c in main), 1152)
        self.assertEqual(len({c["config_id"] for c in full}), 480)

    def test_stable_topk_exact_ties_not_epsilon(self):
        x = torch.tensor([[0., 0., 0., 0.], [1., 1., 1.000000119, 0.]])
        mask = stable_topk(x, .5)
        self.assertEqual(mask.tolist(), [[True, True, False, False], [True, False, True, False]])
        self.assertTrue(stable_topk(x, 1.).all())
        self.assertEqual(int(stable_topk(torch.zeros(1, 5), .5).sum()), 2)  # half even
        self.assertEqual(int(stable_topk(torch.zeros(1, 3), .01).sum()), 1)
        self.assertTrue(torch.equal(mask, torch.cat([stable_topk(row[None], .5) for row in x])))
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                stable_topk(torch.tensor([[bad]]), 1.)
        for k in (0, -1, 1.1):
            with self.assertRaises(ValueError):
                stable_topk(x, k)

    def test_four_losses_hand_calculated(self):
        a = torch.tensor([[0., 2., 1., 0.], [0., 0., 0., 0.]])
        z = torch.tensor([[.2, -.4, .7, 1.], [-1., .5, 0., 2.]])
        p = torch.tensor(3.)
        for method, (strategy, loss_type) in METHODS.items():
            expected_num = expected_den = 0.
            for t in range(2):
                order = sorted(range(4), key=lambda j: (-float(a[t, j]), j))[:2]
                mean = sum(float(a[t, j]) for j in order) / 2
                for j in range(4):
                    y = float(a[t, j] > 0) if strategy == "nonzero" else float(j in order)
                    value = float(z[t, j])
                    b = 3*y*math.log1p(math.exp(-value)) + (1-y)*math.log1p(math.exp(value))
                    w = min(10, 1 + float(a[t, j]) / max(mean, 1e-8)) if loss_type == "importance_weighted_bce" else 1
                    expected_num += w*b
                    expected_den += w
            num, den = loss_parts(z, a, method, .5, p)
            self.assertAlmostEqual(float(num / den), expected_num/expected_den, places=6)
        self.assertTrue(torch.equal(weights(torch.zeros(2, 4), .5), torch.ones(2, 4)))
        rare = torch.zeros(1, 100)
        rare[0, 99] = 100
        self.assertEqual(float(weights(rare, .3).max()), 10.)
        self.assertEqual(int(labels(rare, "nonzero", .3).sum()), 1)

    def test_zero_coverage_is_null_and_mass_not_intersection(self):
        a = torch.tensor([[4., 3., 2., 1.], [0., 0., 0., 0.]])
        pred = torch.tensor([[False, True, True, False], [True, True, False, False]])
        result = mechanism_summary([mechanism(a, pred, .5)])
        self.assertAlmostEqual(result["coverage_recall"], 5/7)  # includes non-oracle mass 2
        self.assertEqual(result["zero_oracle_tokens"], 1)
        zeros = mechanism_summary([mechanism(a*0, pred, .5)])
        self.assertIsNone(zeros["coverage_recall"])
        self.assertIsNone(zeros["predictor_coverage"])
        self.assertEqual(result["nonzero_recall_at_k"], .5)

    def test_nll_counts_reaggregate_and_target_positions(self):
        g = torch.Generator().manual_seed(1)
        d = torch.randn(5, 11, generator=g)
        s = d + torch.randn(5, 11, generator=g)*.1
        ids = torch.tensor([0, 1, 3, 5, 7])
        r1 = block_metrics(d, s, ids)
        r2 = block_metrics(d[:3], s[:3], ids[:3])
        out = aggregate_blocks([r1, r2])
        self.assertEqual(out["target_count"], 6)
        self.assertAlmostEqual(out["NLL"], (r1["NLL_sum"]+r2["NLL_sum"])/6)
        changed = s.clone()
        changed[-1] = 1e5
        self.assertEqual(r1, block_metrics(d, changed, ids))
        identity = aggregate_blocks([block_metrics(d, d, ids)])
        self.assertEqual(identity["loss_delta"], 0)
        self.assertEqual(identity["logit_MSE"], 0)
        self.assertEqual(identity["top1_agreement"], 1)
        self.assertIsNone(aggregate_blocks([])["NLL"])

    def test_seeds_subsets_sampler_resume(self):
        small = nested_subset(1024, 64, 1, "c4")
        medium = nested_subset(1024, 256, 1, "c4")
        large = nested_subset(1024, 1024, 1, "c4")
        self.assertEqual(small, medium[:64])
        self.assertEqual(medium, large[:256])
        self.assertEqual(set(large), set(range(1024)))
        self.assertEqual(derive_seed(1, "x", "c4", 3, "subset"), derive_seed(1, "y", "c4", 5, "subset"))
        s = TokenSampler(16, 123)
        first = s.take(8)
        state = s.state_dict()
        second = s.take(24)
        resumed = TokenSampler(16, 123)
        resumed.load_state_dict(state)
        self.assertEqual(second, resumed.take(24))
        self.assertEqual(set(first+second[:8]), set(range(16)))

    def test_gpu_owner_guard_without_cuda(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "Only gpu-runner"):
                configure("cuda")


class DataTests(unittest.TestCase):
    def test_sparse_positive_class_weight_cap(self):
        class Rare:
            def __len__(self):
                return 2
            def fetch(self,indices):
                indices=list(indices)
                a=torch.zeros(len(indices),1000)
                for j,index in enumerate(indices):
                    if index==0:
                        a[j,999]=1
                return torch.zeros(len(indices),3),a
        stats=class_statistics(Rare(),"nonzero",.3,1)
        self.assertEqual((stats["P"],stats["Q"]),(1,1999))
        self.assertEqual(stats["pos_weight"],100.)
        self.assertEqual(sum(stats["train_partition_weight_histogram"].values()),2000)

    def test_normalization_and_leakage(self):
        self.assertEqual(normalize(" \r\ne\u0301\r X  Y \r"), "é\n X  Y")
        self.assertEqual(content_hash(" e\u0301\r\n"), content_hash("é"))
        train, valid = pool_meta("train"), pool_meta("valid")
        audit_pools([train, valid])
        valid["blocks"][0]["source_spans"] = copy.deepcopy(train["blocks"][0]["source_spans"])
        with self.assertRaisesRegex(ValueError, "leakage"):
            audit_pools([train, valid])
        valid = pool_meta("valid")
        valid["blocks"][0]["token_ids_hash"] = train["blocks"][0]["token_ids_hash"]
        with self.assertRaisesRegex(ValueError, "token blocks"):
            audit_pools([train, valid])

    def test_shard_index_and_subset_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, x, a = make_cache(Path(tmp)/"cache", "train")
            ix = [15, 0, 8, 3, 4, 15]
            xx, aa = data.fetch(ix)
            torch.testing.assert_close(xx, x[ix], atol=0, rtol=0)
            torch.testing.assert_close(aa, a[ix], atol=0, rtol=0)
            sub = LayerShards(data.folder, [3, 1])
            torch.testing.assert_close(sub.fetch([0, 4, 7])[0], x[[12, 4, 7]], atol=0, rtol=0)
            self.assertIsInstance(data._arrays[0], np.memmap)
            with self.assertRaises(IndexError):
                data.fetch([16])
            with self.assertRaises(ValueError):
                LayerShards(data.folder, [0, 0])
            with (data.folder/"features_000000.npy").open("ab") as f:
                f.write(b"corruption")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                LayerShards(data.folder)

    def test_nonfinite_cached_data_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, _, _ = make_cache(Path(tmp)/"cache", "train")
            m = read_json(data.folder/"layer_manifest.json")
            path = data.folder/m["shards"][0]["features"]["file"]
            arr = np.load(path)
            arr[0, 0] = np.nan
            np.save(path, arr)
            m["shards"][0]["features"]["sha256"] = file_hash(path)
            m["manifest_hash"] = digest({k:v for k,v in m.items() if k != "manifest_hash"})
            atomic_json(data.folder/"layer_manifest.json", m)
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                LayerShards(data.folder).fetch([0])

    def test_train_only_class_statistics_degenerate(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, _, a = make_cache(Path(tmp)/"train", "train")
            valid, _, _ = make_cache(Path(tmp)/"valid", "valid", a=torch.ones(16,5))
            stats = class_statistics(train, "nonzero", .4, 3)
            self.assertEqual(stats["P"], int((a>0).sum()))
            self.assertEqual(stats["P"]+stats["Q"], 80)
            self.assertNotEqual(stats, class_statistics(valid, "nonzero", .4))
            zero, _, _ = make_cache(Path(tmp)/"zero", "train", a=torch.zeros(16,5))
            self.assertEqual(class_statistics(zero, "nonzero", .4)["pos_weight"], 80)
            self.assertEqual(class_statistics(zero, "nonzero", .4)["degenerate"], "no_positives")
            self.assertEqual(class_statistics(valid, "nonzero", .4)["pos_weight"], 0)
            self.assertEqual(class_statistics(zero, "topk", .4)["P"], 32)

    def test_build_pools_actual_source_eos_and_provenance(self):
        class Tokenizer:
            eos_token_id = 0
            def encode(self, text, add_special_tokens):
                assert not add_special_tokens
                return [ord(c) for c in text]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sources = {c:{} for c in ("wikitext", "c4")}
            for c, splits in [("wikitext", ["train", "validation", "test"]), ("c4", ["train", "validation"])]:
                for split in splits:
                    path = tmp/f"{c}_{split}.jsonl"
                    with path.open("w") as f:
                        for i in range(200):
                            f.write(json.dumps({"text": f"{c} {split} record number {i} unique payload"})+"\n")
                    sources[c][split] = [str(path)]
            build_pools(Tokenizer(), sources, tmp/"pools", "tok", counts={"train":3,"valid":2,"eval":2}, seq_len=8)
            manifests = []
            for c in sources:
                for p in ("train", "valid", "eval"):
                    tokens, m = load_pool(tmp/"pools"/c/p)
                    self.assertEqual(tokens.shape[1], 8)
                    self.assertEqual(m["tokenizer_hash"], "tok")
                    manifests.append(m)
            audit_pools(manifests)
            self.assertTrue((tmp/"pools"/"dedup_actions.jsonl").exists())
            with self.assertRaises(FileExistsError):
                build_pools(Tokenizer(), sources, tmp/"pools", "tok")


class TrainingTests(unittest.TestCase):
    def test_accumulation_equals_whole_effective_batch_all_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, _, _ = make_cache(Path(tmp)/"data", "train")
            for method in METHODS:
                torch.manual_seed(3)
                whole = build_predictor(3, 5, 2)
                micro = copy.deepcopy(whole)
                opt1 = torch.optim.AdamW(whole.parameters(), lr=.01, foreach=False)
                opt2 = torch.optim.AdamW(micro.parameters(), lr=.01, foreach=False)
                pos = torch.tensor(2.)
                one = effective_update(whole,opt1,data,list(range(8)),method,.4,pos,8,"cpu")
                many = effective_update(micro,opt2,data,list(range(8)),method,.4,pos,3,"cpu")
                self.assertAlmostEqual(one["train_objective_loss"],many["train_objective_loss"],places=6)
                self.assertEqual(one["objective_denominator"],many["objective_denominator"])
                for p,q in zip(whole.parameters(),micro.parameters()):
                    torch.testing.assert_close(p.grad,q.grad,atol=1e-5,rtol=1e-5)
                    torch.testing.assert_close(p,q,atol=1e-5,rtol=1e-5)

    def test_fixed_steps_validation_resume_exact_and_idempotence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            train,_,_ = make_cache(tmp/"train","train")
            valid,_,_ = make_cache(tmp/"valid","valid")
            config = tiny_config()
            full = train_layer(train.folder,valid.folder,tmp/"full",config,0,"cpu",3)
            interrupted = train_layer(train.folder,valid.folder,tmp/"resumed",config,0,"cpu",3,stop_after=3)
            self.assertEqual(interrupted["status"],"interrupted")
            resumed = train_layer(train.folder,valid.folder,tmp/"resumed",config,0,"cpu",3,resume=True)
            self.assertEqual(full["step"],6)
            self.assertEqual(resumed["step"],6)
            self.assertEqual(resumed["validations"],3)
            self.assertEqual(full["best_step"],resumed["best_step"])
            a = torch.load(tmp/"full"/"last.pt",weights_only=False)
            b = torch.load(tmp/"resumed"/"last.pt",weights_only=False)
            self.assertEqual(a["sample_order_hash"],b["sample_order_hash"])
            self.assertEqual(a["initial_hash"],b["initial_hash"])
            self.assertEqual(a["optimizer"]["param_groups"],b["optimizer"]["param_groups"])
            for param, state in a["optimizer"]["state"].items():
                for name, value in state.items():
                    if torch.is_tensor(value):
                        torch.testing.assert_close(value,b["optimizer"]["state"][param][name],atol=0,rtol=0)
                    else:
                        self.assertEqual(value,b["optimizer"]["state"][param][name])
            for key in a["state_dict"]:
                torch.testing.assert_close(a["state_dict"][key],b["state_dict"][key],atol=0,rtol=0)
            ptr = read_json(tmp/"resumed"/"resume.json")
            state = torch.load(tmp/"resumed"/ptr["file"],weights_only=False)
            self.assertEqual([h["step"] for h in state["history"]],[2,4,6])
            self.assertEqual(state["history"][-1]["samples_seen"],48)
            checksum = file_hash(tmp/"resumed"/"last.pt")
            self.assertEqual(train_layer(train.folder,valid.folder,tmp/"resumed",config,0,"cpu",3),resumed)
            self.assertEqual(checksum,file_hash(tmp/"resumed"/"last.pt"))
            wrong = copy.deepcopy(config)
            wrong["lr"] = .2
            with self.assertRaisesRegex(ValueError,"resume_mismatch"):
                train_layer(train.folder,valid.folder,tmp/"resumed",wrong,0,"cpu",3,resume=True)

    def test_oom_is_recorded_retry_is_bounded_and_resume_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            train,_,_=make_cache(tmp/"train","train")
            valid,_,_=make_cache(tmp/"valid","valid")
            config=tiny_config(steps=4)
            train_layer(train.folder,valid.folder,tmp/"full",config,0,"cpu",4)
            calls=0
            def inject(*args,**kwargs):
                nonlocal calls
                calls+=1
                if calls==2:
                    raise torch.OutOfMemoryError("CPU injected OOM")
                return effective_update(*args,**kwargs)
            with patch("experiments.predictor.factorial_train.effective_update",side_effect=inject):
                with self.assertRaises(torch.OutOfMemoryError):
                    train_layer(train.folder,valid.folder,tmp/"resume",config,0,"cpu",4)
            self.assertEqual(read_json(tmp/"resume"/"status.json")["status"],"oom")
            result=train_layer(train.folder,valid.folder,tmp/"resume",config,0,"cpu",4,resume=True)
            self.assertEqual(result["resource_attempt"],2)
            a=torch.load(tmp/"full"/"last.pt",weights_only=False)
            b=torch.load(tmp/"resume"/"last.pt",weights_only=False)
            self.assertEqual(a["sample_order_hash"],b["sample_order_hash"])
            for key in a["state_dict"]:
                torch.testing.assert_close(a["state_dict"][key],b["state_dict"][key],atol=0,rtol=0)
            with patch("experiments.predictor.factorial_train.effective_update",side_effect=torch.OutOfMemoryError("injected")):
                for attempt in (1,2,3):
                    with self.assertRaises(torch.OutOfMemoryError):
                        train_layer(train.folder,valid.folder,tmp/"bounded",config,0,"cpu",4,resume=attempt>1)
                with self.assertRaisesRegex(RuntimeError,"two resource retries"):
                    train_layer(train.folder,valid.folder,tmp/"bounded",config,0,"cpu",4,resume=True)

    def test_corrupt_resume_fails_without_overwriting_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            train,_,_=make_cache(tmp/"train","train")
            valid,_,_=make_cache(tmp/"valid","valid")
            config=tiny_config()
            train_layer(train.folder,valid.folder,tmp/"out",config,0,"cpu",4,stop_after=3)
            ptr=read_json(tmp/"out"/"resume.json")
            with (tmp/"out"/ptr["file"]).open("ab") as f:
                f.write(b"bad")
            with self.assertRaisesRegex(ValueError,"checksum"):
                train_layer(train.folder,valid.folder,tmp/"out",config,0,"cpu",4,resume=True)
            self.assertEqual(read_json(tmp/"out"/"status.json")["status"],"resume_mismatch")
            self.assertFalse((tmp/"out"/"last.pt").exists())

    def test_paired_initialization_order_and_earlier_best_tie(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            train,_,_ = make_cache(tmp/"train","train")
            valid,_,_ = make_cache(tmp/"valid","valid")
            outputs = []
            # zero lr makes all validation predictions identical; best must be step2.
            for method in METHODS:
                config = tiny_config(method)
                config["lr"] = 0.
                result = train_layer(train.folder,valid.folder,tmp/method,config,0,"cpu",4)
                self.assertEqual(result["best_step"],2)
                outputs.append(torch.load(tmp/method/"last.pt",weights_only=False))
            self.assertEqual(len({o["initial_hash"] for o in outputs}),1)
            self.assertEqual(len({o["sample_order_hash"] for o in outputs}),1)

    def test_validation_batch_invariant_and_zero_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            data,_,_ = make_cache(tmp/"data","valid")
            torch.manual_seed(8)
            model=build_predictor(3,5,2)
            a=validate(model,data,"D",.4,torch.tensor(2.),3,"cpu")
            b=validate(model,data,"D",.4,torch.tensor(2.),8,"cpu")
            self.assertEqual(a["I_pred"],b["I_pred"])
            self.assertEqual(a["I_oracle"],b["I_oracle"])
            self.assertAlmostEqual(a["valid_objective_loss"],b["valid_objective_loss"],places=7)
            train,_,_ = make_cache(tmp/"train","train")
            zero,_,_ = make_cache(tmp/"zero","valid",a=torch.zeros(16,5))
            result=train_layer(train.folder,zero.folder,tmp/"out",tiny_config(),0,"cpu",4)
            self.assertEqual(result["status"],"selection_undefined")
            self.assertFalse((tmp/"out"/"best.pt").exists())
            self.assertTrue((tmp/"out"/"resume.json").exists())

    def test_missing_cache_and_bad_alignment_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            train,_,_=make_cache(tmp/"train","train")
            valid,_,_=make_cache(tmp/"valid","valid",layer=1)
            with self.assertRaisesRegex(ValueError,"fingerprint mismatch"):
                train_layer(train.folder,valid.folder,tmp/"out",tiny_config(),0,"cpu")
            with self.assertRaises(FileNotFoundError):
                LayerShards(tmp/"missing")


class HookTests(unittest.TestCase):
    @staticmethod
    def model(pre_ln=True):
        from transformers import OPTConfig
        from models.opt.modeling_opt import OPTForCausalLM
        torch.manual_seed(42)
        config=OPTConfig(vocab_size=31,hidden_size=8,ffn_dim=12,num_hidden_layers=2,
            num_attention_heads=2,word_embed_proj_dim=8,max_position_embeddings=16,
            dropout=0.,attention_dropout=0.,do_layer_norm_before=pre_ln,activation_function="relu")
        return OPTForCausalLM(config).eval()

    class Bank:
        def __init__(self,k):
            self.k=k
            self.features={}
        def predict(self,i,x,feature_source):
            self.features[i]=x.detach().clone()
            scores=torch.cat([x.float(),x.float()[...,:4]],dim=-1)
            return stable_topk(scores,self.k)

    def test_end_to_end_collect_train_evaluate_cpu_and_immutable_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            model=self.model(False)
            fp={"model_hash":"model-fixture","tokenizer_hash":"tokenizer-fixture"}
            for pool in ("train","valid","eval"):
                folder=tmp/"pools"/pool
                folder.mkdir(parents=True)
                tokens=(torch.arange(16).reshape(4,4)+(0 if pool=="train" else 16 if pool=="valid" else 8))%31
                if pool=="eval":
                    tokens=tokens.flip(-1)
                meta=pool_meta(pool)
                for t,b in zip(tokens,meta["blocks"]):
                    b["token_ids_hash"]=tensor_hash(t)
                torch.save(tokens,folder/"tokens.pt")
                meta.update(tokens_file="tokens.pt",tokens_file_hash=file_hash(folder/"tokens.pt"))
                meta["pool_hash"]=digest({k:v for k,v in meta.items() if k!="pool_hash"})
                atomic_json(folder/"pool.json",meta)
            config=tiny_config(steps=2)
            config.update(input_dim=8,output_dim=12,layers=[0,1],valid_interval=1)
            for layer in config["layers"]:
                for pool in ("train","valid"):
                    collect_layer(model,tmp/"pools"/pool,tmp/"cache"/pool/f"layer_{layer}",layer,fp)
                result=train_layer(tmp/"cache"/"train"/f"layer_{layer}",tmp/"cache"/"valid"/f"layer_{layer}",
                    tmp/"predictors"/f"layer_{layer}",config,layer,"cpu",4)
                self.assertEqual(result["status"],"completed")
            # Final last is itself the full training-resume point; redundant slots are gone.
            final=torch.load(tmp/"predictors"/"layer_0"/"last.pt",weights_only=False)
            self.assertIn("optimizer",final)
            self.assertIn("rng",final)
            self.assertFalse(list((tmp/"predictors"/"layer_0").glob("recovery_slot_*.pt")))
            cache=tmp/"cache"/"train"/"layer_0"
            before=read_json(cache/"layer_manifest.json")["manifest_hash"]
            prune_layer_cache(cache,[tmp/"predictors"/"layer_0"])
            self.assertFalse(list(cache.glob("*.npy")))
            self.assertTrue((cache/"layer_manifest.json").exists())
            # Completed training remains idempotent even with audited raw-cache pruning.
            self.assertEqual(train_layer(cache,tmp/"cache"/"valid"/"layer_0",tmp/"predictors"/"layer_0",config,0,"cpu",4)["status"],"completed")
            collect_layer(model,tmp/"pools"/"train",cache,0,fp)
            self.assertEqual(before,read_json(cache/"layer_manifest.json")["manifest_hash"])
            summary=evaluate_config(model,tmp/"pools"/"eval",tmp/"predictors",tmp/"eval",config,"best",fp)
            self.assertEqual(summary["valid_layers"],2)
            rows=[json.loads(line) for line in (tmp/"eval"/"eval_blocks.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows),12)
            self.assertEqual(summary["paths"]["predictor"]["target_count"],12)
            self.assertEqual(summary,evaluate_config(model,tmp/"pools"/"eval",tmp/"predictors",tmp/"eval",config,"best",fp))
            wrong=dict(fp,model_hash="wrong")
            bank=CheckpointBank(tmp/"predictors","best",config,wrong)
            with self.assertRaisesRegex(ValueError,"model/tokenizer"):
                bank.predict(0,torch.randn(4,8),"fc1_input")
            missing=dict(config,layers=[0,1,2])
            with self.assertRaises(FileNotFoundError):
                CheckpointBank(tmp/"predictors","best",missing,fp)
            check=full_retention_check(model,tokens[:1],rank=2)
            self.assertTrue(check["passed"])
            self.assertEqual(check["mode"],"exact")

    def test_online_features_are_sparse_rollout_not_dense_cache(self):
        for pre_ln in (True,False):
            model=self.model(pre_ln)
            ids=torch.tensor([[2,7,4,9]])
            bank=self.Bank(.4)
            with torch.no_grad(), OPTHooks(model,[0,1],"record",.4,bank=bank) as dense:
                model(input_ids=ids,use_cache=False)
            dense_features=copy.deepcopy(bank.features)
            with torch.no_grad(), OPTHooks(model,[0,1],"predictor",.4,bank=bank) as online:
                model(input_ids=ids,use_cache=False)
            torch.testing.assert_close(dense_features[0],bank.features[0],atol=0,rtol=0)
            self.assertFalse(torch.equal(dense_features[1],bank.features[1]))
            self.assertEqual(online.executed,{0,1})
            self.assertEqual(dense.feature_source(),"final_layer_norm_input" if pre_ln else "fc1_input")

    def test_full_retention_exact_both_paths_and_hooks_execute(self):
        model=self.model()
        ids=torch.tensor([[2,7,4,9]])
        bank=self.Bank(1.)
        with torch.no_grad():
            with OPTHooks(model,[0,1],"record",1.,bank=bank) as recorder:
                dense=model(input_ids=ids,use_cache=False).logits
            with OPTHooks(model,[0,1],"oracle",1.,masks=recorder.oracle) as oracle:
                oracle_logits=model(input_ids=ids,use_cache=False).logits
            with OPTHooks(model,[0,1],"predictor",1.,bank=bank) as pred:
                pred_logits=model(input_ids=ids,use_cache=False).logits
        self.assertTrue(torch.equal(dense,oracle_logits))
        self.assertTrue(torch.equal(dense,pred_logits))
        self.assertEqual(oracle.executed,{0,1})
        self.assertEqual(pred.executed,{0,1})
        self.assertEqual(set(bank.features),{0,1})


if __name__ == "__main__":
    unittest.main()
