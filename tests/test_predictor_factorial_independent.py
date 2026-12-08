"""Independent CPU verification against protocol equations, not implementation helpers.

Run with CUDA_VISIBLE_DEVICES='' uv run python -m unittest discover -s tests
-p test_predictor_factorial_independent.py. Evidence is persisted under outputs/.
"""
import atexit
import copy
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments.predictor import factorial_train as training
from experiments.predictor.factorial_core import (
    METHODS, aggregate_blocks, atomic_json, block_metrics, code_fingerprint,
    digest, file_hash, loss_parts, mechanism, mechanism_summary, nested_subset,
    read_json, stable_topk, tensor_hash, versioned,
)
from experiments.predictor.factorial_data import (
    LayerShards, audit_pools, build_pools, content_hash, load_pool, write_layer_shard,
)
from experiments.predictor.factorial_cache import prune_layer_cache
from experiments.predictor.factorial_lm import collect_layer
from experiments.predictor.models import build_predictor

torch.set_num_threads(1)


def immutable_json(path, value):
    with Path(path).open('xb') as f:
        f.write(json.dumps(value, sort_keys=True, allow_nan=False).encode() + b'\n')
        f.flush()
        os.fsync(f.fileno())
    training.fsync_directory(Path(path).parent)


def evidence_attempt(base=None):
    base = Path(base or os.environ.get('FACTORIAL_VERIFICATION_DIR', 'outputs/opt_predictor_factorial/verification'))
    base.mkdir(parents=True, exist_ok=True)
    attempt = base / f'attempt-{time.time_ns()}-{uuid.uuid4().hex}'
    attempt.mkdir(exist_ok=False)
    immutable_json(attempt / 'session_start.json', versioned(
        attempt_id=attempt.name, evidence_dir=str(attempt.resolve()),
        command=getattr(sys, 'orig_argv', sys.argv), unittest_argv=sys.argv,
        code_hash=code_fingerprint(), test_hash=file_hash(__file__),
        python=sys.version, torch_version=str(torch.__version__), numpy_version=np.__version__,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), pid=os.getpid(),
        created_ns=time.time_ns()))
    training.fsync_directory(base)
    return attempt


EVIDENCE = evidence_attempt()
_SESSION_RESULT = None
_SESSION_INTERRUPTED = False
_TEST_RESULTS = []


def finish_evidence():
    # unittest's shared result includes the final discovery-suite outcome, not
    # just this module. A killed process leaves session_start without a fabricated
    # success. Imports used only as fixture helpers explicitly report not_run.
    status = ('interrupted' if _SESSION_INTERRUPTED else 'not_run' if _SESSION_RESULT is None
              else 'passed' if _SESSION_RESULT.wasSuccessful() else 'failed')
    exit_code = None if status in {'not_run', 'interrupted'} else int(status == 'failed')
    hashes = {p.name: file_hash(p) for p in EVIDENCE.iterdir() if p.is_file()}
    immutable_json(EVIDENCE / 'session_result.json', versioned(
        attempt_id=EVIDENCE.name, status=status, exit_code=exit_code, exit_status_source='unittest shared result',
        command=getattr(sys, 'orig_argv', sys.argv), code_hash=code_fingerprint(),
        test_hash=file_hash(__file__), tests_run=_SESSION_RESULT.testsRun if _SESSION_RESULT else 0,
        test_results=_TEST_RESULTS, artifact_hashes=hashes, finished_ns=time.time_ns()))


atexit.register(finish_evidence)


def evidence(name, value):
    if Path(name).name != name:
        raise ValueError('Evidence name must not escape its attempt')
    immutable_json(EVIDENCE / (name + '.json'), versioned(**value))


def cache(root, pool, blocks=2, seq=256, zero=False):
    generator = torch.Generator().manual_seed(707 if pool == 'train' else 808)
    x = torch.randn(blocks * seq, 3, generator=generator)
    a = torch.rand(blocks * seq, 5, generator=generator)
    a[a < .6] = 0
    if zero:
        a.zero_()
    metadata = []
    for i in range(blocks):
        ids = torch.arange(seq) + i * seq + (10000 if pool == 'valid' else 0)
        metadata.append(dict(pool=pool, corpus='wikitext', official_split='train' if pool == 'train' else 'validation',
            block_id=f'{pool}/{i}', token_ids_hash=tensor_hash(ids), source_cluster=f'{pool}/{i}',
            source_spans=[dict(content_hash=digest([pool, i]), path='independent-fixture',
                row_or_document_id=i, token_start=0, token_end=seq)], dedup_actions=[]))
    pm = versioned(pool=pool, corpus='wikitext', seq_len=seq, tokenizer_hash='independent-tokenizer', blocks=metadata)
    pm['pool_hash'] = digest(pm)
    shards = [write_layer_shard(root, x[i*seq:(i+1)*seq], a[i*seq:(i+1)*seq], [metadata[i]], seq, i*seq, i)
              for i in range(blocks)]
    manifest = versioned(pool_manifest=pm, pool_hash=pm['pool_hash'], layer=0, model_hash='independent-model',
        tokenizer_hash='independent-tokenizer', input_dim=3, output_dim=5, seq_len=seq,
        feature_source='final_layer_norm_input', code_hash=code_fingerprint(), shards=shards)
    manifest['manifest_hash'] = digest(manifest)
    atomic_json(Path(root)/'layer_manifest.json', manifest)
    return LayerShards(root)


def config(steps=4096, batch=512, interval=128):
    return versioned(config_id='independent-D', model='opt-125m', corpus='wikitext', n_blocks=2,
        seq_len=256, seed=1, method='D', label_strategy='topk', loss_type='importance_weighted_bce',
        k=.4, rank=2, input_dim=3, output_dim=5, layers=[0], max_steps=steps, effective_batch=batch,
        valid_interval=interval, save_steps=[128,512,2048,4096], lr=1e-4, weight_decay=.01, diagnostic=True)


class IndependentVerification(unittest.TestCase):
    def run(self, result=None):
        global _SESSION_RESULT, _SESSION_INTERRUPTED
        result = result if result is not None else self.defaultTestResult()
        _SESSION_RESULT = result
        failures, errors, skipped = len(result.failures), len(result.errors), len(result.skipped)
        started = time.monotonic()
        interrupted = False
        try:
            return super().run(result)
        except BaseException:
            interrupted = _SESSION_INTERRUPTED = True
            raise
        finally:
            new_errors = result.failures[failures:] + result.errors[errors:]
            status = ('interrupted' if interrupted else 'failed' if new_errors
                      else 'skipped' if len(result.skipped) > skipped else 'passed')
            record = dict(test=self.id(), status=status, exit_code=1 if new_errors else None if interrupted else 0,
                          elapsed=time.monotonic()-started, errors=[text for _, text in new_errors])
            _TEST_RESULTS.append(record)
            immutable_json(EVIDENCE / f'test-{uuid.uuid4().hex}.json', versioned(**record))

    def test_equations_and_effective_512_gradients(self):
        # Deliberately unequal importance mass and an all-zero tied row.
        a = torch.zeros(512, 20)
        a[:170, 19] = .000000001
        a[170:450, 0:3] = torch.tensor([100., 2., 1.])
        z = torch.linspace(-4., 4., a.numel()).reshape_as(a).requires_grad_()
        result = {}
        for method, (strategy, loss_type) in METHODS.items():
            targets, ws = [], []
            for row in a.tolist():
                selected = sorted(range(20), key=lambda j: (-row[j], j))[:6]
                mean = sum(row[j] for j in selected) / 6
                targets.append([float(v > 0) if strategy == 'nonzero' else float(j in selected) for j,v in enumerate(row)])
                ws.append([min(10., 1 + v/max(mean,1e-8)) if loss_type == 'importance_weighted_bce' else 1. for v in row])
            y, w = torch.tensor(targets, dtype=torch.float64), torch.tensor(ws, dtype=torch.float64)
            p = 3.25
            # Reference uses explicit logaddexp in float64, independent of torch BCE helper.
            zz = z.detach().double()
            b = p*y*torch.logaddexp(torch.zeros_like(zz), -zz) + (1-y)*torch.logaddexp(torch.zeros_like(zz), zz)
            expected = float((w*b).sum()/w.sum())
            num, den = loss_parts(z,a,method,.3,torch.tensor(p))
            self.assertAlmostEqual(float(num.detach()/den),expected,places=6)
            grad = torch.autograd.grad(num/den,z,retain_graph=True)[0]
            reference_grad = w * ((1-y)*zz.sigmoid() - p*y*(-zz).sigmoid()) / w.sum()
            torch.testing.assert_close(grad.double(),reference_grad,atol=1e-8,rtol=1e-5)
            wrong = sum(float((w[s:s+128]*b[s:s+128]).sum()/w[s:s+128].sum()) for s in range(0,512,128))/4
            result[method] = dict(expected_loss=expected, implementation_loss=float(num.detach()/den),
                denominator=float(den), naive_microbatch_mean=wrong,
                max_gradient_error=float((grad.double()-reference_grad).abs().max()))
        self.assertGreater(abs(result['D']['expected_loss']-result['D']['naive_microbatch_mean']),.01)
        # Exercise the actual optimizer accumulation, not only loss_parts.
        class Memory:
            meta={'output_dim':20}
            def fetch(self,indices):
                ii=list(indices)
                return torch.arange(1536).reshape(512,3).float()[ii]/1000, a[ii]
        for method in METHODS:
            torch.manual_seed(46)
            full=build_predictor(3,20,2)
            micro=copy.deepcopy(full)
            o1=torch.optim.AdamW(full.parameters(),lr=1e-4,foreach=False)
            o2=torch.optim.AdamW(micro.parameters(),lr=1e-4,foreach=False)
            for m,o,mb in [(full,o1,512),(micro,o2,127)]:
                training.effective_update(m,o,Memory(),list(range(512)),method,.3,torch.tensor(3.25),mb,'cpu')
            for u,v in zip(full.parameters(),micro.parameters()):
                torch.testing.assert_close(u.grad,v.grad,atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(u,v,atol=1e-5,rtol=1e-5)
        evidence('four_losses_512',dict(methods=result,effective_batch=512,microbatch=127))

    def test_actual_4096_updates_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            train=cache(root/'train','train')
            valid=cache(root/'valid','valid',blocks=1)
            cfg=config()
            calls=[]
            real=training.effective_update
            def counted(*args,**kwargs):
                result=real(*args,**kwargs)
                calls.append(len(args[3]))
                return result
            with patch.object(training,'effective_update',side_effect=counted):
                full=training.train_layer(train.folder,valid.folder,root/'full',cfg,0,'cpu',512)
            self.assertEqual(len(calls),4096)
            self.assertEqual(set(calls),{512})
            interrupted=training.train_layer(train.folder,valid.folder,root/'resume',cfg,0,'cpu',512,stop_after=2053)
            self.assertEqual(interrupted['step'],2053)
            random.seed(999); np.random.seed(999); torch.manual_seed(999)
            resumed=training.train_layer(train.folder,valid.folder,root/'resume',cfg,0,'cpu',512,resume=True)
            full_state=torch.load(root/'full'/'last.pt',weights_only=False)
            resumed_state=torch.load(root/'resume'/'last.pt',weights_only=False)
            def equal(a,b):
                if torch.is_tensor(a):
                    self.assertTrue(torch.equal(a,b))
                elif isinstance(a,np.ndarray):
                    self.assertTrue(np.array_equal(a,b))
                elif isinstance(a,dict):
                    self.assertEqual(a.keys(),b.keys())
                    for k in a: equal(a[k],b[k])
                elif isinstance(a,(tuple,list)):
                    self.assertEqual(len(a),len(b))
                    for x,y in zip(a,b): equal(x,y)
                else: self.assertEqual(a,b)
            for key in ['state_dict','optimizer','sampler','rng','sample_order_hash','best_state','best_step','initial_hash']:
                equal(full_state[key],resumed_state[key])
            steps=[h['step'] for h in full_state['history']]
            self.assertEqual(steps,list(range(128,4097,128)))
            self.assertEqual(full_state['history'][-1]['samples_seen'],2097152)
            self.assertEqual(full['validations'],32)
            self.assertEqual(full['step'],4096)
            self.assertEqual(resumed['step'],4096)
            self.assertEqual({int(s['step']) for s in full_state['optimizer']['state'].values()},{4096})
            best=torch.load(root/'full'/'best.pt',weights_only=False)
            resumed_best=torch.load(root/'resume'/'best.pt',weights_only=False)
            equal(best['state_dict'],resumed_best['state_dict'])
            self.assertEqual(best['step'],resumed_best['step'])
            self.assertEqual(best['step'],full['best_step'])
            sizes={k:(root/'full'/f'{k}.pt').stat().st_size for k in ['best','last']}
            parameters=sum(p.numel() for p in full_state['state_dict'].values())*4
            optimizer_bytes=sum(v.numel()*v.element_size() for s in full_state['optimizer']['state'].values() for v in s.values() if torch.is_tensor(v))
            evidence('4096_resume',dict(successful_optimizer_updates=len(calls),batch_sizes=sorted(set(calls)),
                validations=steps,samples_seen=2097152,interruption_step=2053,all_parameters_optimizer_sampler_rng_bitwise_equal=True,
                best_step=full['best_step'],sample_order_hash=full_state['sample_order_hash'],
                checkpoint_file_bytes=sizes,parameter_bytes=parameters,optimizer_tensor_bytes=optimizer_bytes))

    def test_nll_aggregation_255_targets_and_zero_ratios(self):
        records=[]
        reference=[]
        for seed,length in [(2,256),(3,7)]:
            g=torch.Generator().manual_seed(seed)
            d=torch.randn(length,9,generator=g)
            s=torch.randn(length,9,generator=g)
            ids=torch.arange(length)%9
            r=block_metrics(d,s,ids)
            self.assertEqual(r['target_count'],length-1)
            records.append(r)
            for i in range(length-1):
                def nll(logits):
                    vals=logits.double().tolist()
                    mx=max(vals)
                    return mx+math.log(sum(math.exp(v-mx) for v in vals))-vals[int(ids[i+1])]
                reference.append((nll(d[i]),nll(s[i])))
        agg=aggregate_blocks(records)
        dense=sum(x for x,y in reference)/len(reference)
        sparse=sum(y for x,y in reference)/len(reference)
        self.assertAlmostEqual(agg['NLL'],sparse,places=6)
        self.assertAlmostEqual(agg['PPL_ratio'],math.exp(sparse-dense),places=6)
        a=torch.tensor([[10.,9.,1.,0.],[1.,0.,0.,0.],[0.,0.,0.,0.]])
        pred=torch.tensor([[1,0,1,0],[0,1,1,0],[1,1,0,0]],dtype=torch.bool)
        ms=mechanism_summary([mechanism(a,pred,.5)])
        self.assertAlmostEqual(ms['coverage_recall'],11/20)
        self.assertNotAlmostEqual(ms['coverage_recall'],(11/19+0)/2)
        self.assertEqual(ms['zero_oracle_tokens'],1)
        zero=mechanism_summary([mechanism(a*0,pred,.5)])
        self.assertIsNone(zero['coverage_recall'])
        self.assertIsNone(aggregate_blocks([])['PPL_ratio'])
        overflow=aggregate_blocks([dict(records[0],NLL_sum=1e6)])
        self.assertIsNone(overflow['PPL'])
        self.assertTrue(overflow['ppl_overflow'])
        evidence('aggregation',dict(aggregate=agg,independent_dense_NLL=dense,independent_sparse_NLL=sparse,
            mechanism=ms,zero_mechanism=zero,overflow_checked=True))

    def test_source_priority_c4_partition_and_nested_subsets(self):
        class Tokenizer:
            eos_token_id=0
            def encode(self,text,add_special_tokens):
                assert not add_special_tokens
                return [ord(c) for c in text]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            sources={c:{} for c in ['wikitext','c4']}
            # Same exact normalized source appears in all splits/domains.
            shared='  repeated e\u0301 record payload\r\n'
            for corpus,splits in [('wikitext',['train','validation','test']),('c4',['train','validation'])]:
                for split in splits:
                    path=root/f'{corpus}_{split}.jsonl'
                    with path.open('w') as f:
                        for text in [shared]+[f'{corpus} {split} unique long record {i}' for i in range(500)]:
                            f.write(json.dumps({'text':text})+'\n')
                    sources[corpus][split]=[str(path)]
            build_pools(Tokenizer(),sources,root/'pools','tok-independent',counts={'train':5,'valid':3,'eval':3},seq_len=16)
            manifests=[load_pool(root/'pools'/c/p)[1] for c in sources for p in ['train','valid','eval']]
            audit_pools(manifests)
            holders=[]
            for m in manifests:
                for b in m['blocks']:
                    self.assertEqual(sum(s['token_end']-s['token_start'] for s in b['source_spans']),16)
                    for s in b['source_spans']:
                        if s['content_hash']==content_hash(shared): holders.append((m['corpus'],m['pool']))
                        if m['corpus']=='c4' and m['pool']!='eval':
                            self.assertEqual(int(s['content_hash'],16)%10==0,m['pool']=='valid')
            self.assertEqual(set(holders),{('wikitext','eval')})
            dup=[json.loads(x) for x in (root/'pools'/'dedup_actions.jsonl').read_text().splitlines()]
            self.assertGreaterEqual(sum(r['reason']=='duplicate_content' for r in dup),4)
            for seed in [0,1,2]:
                subset=nested_subset(1024,1024,seed,'c4')
                self.assertEqual(nested_subset(1024,64,seed,'c4'),subset[:64])
                self.assertEqual(nested_subset(1024,256,seed,'c4'),subset[:256])
            evidence('source_isolation',dict(pool_count=len(manifests),shared_source_retained_in=[list(x) for x in set(holders)],
                duplicate_actions=len(dup),c4_hash_partition_verified=True,complete_source_spans=True,nested_seeds=[0,1,2]))

    def test_train_only_statistics_shards_and_nan_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            train=cache(root/'train','train',blocks=4,seq=8)
            valid=cache(root/'valid','valid',blocks=1,seq=8,zero=True)
            subset=LayerShards(train.folder,[3,1])
            _,a=subset.fetch(list(range(16)))
            expected_p=int((a>0).sum()); expected_q=a.numel()-expected_p
            stats=training.class_statistics(subset,'nonzero',.4,batch_size=3)
            self.assertEqual((stats['P'],stats['Q']),(expected_p,expected_q))
            self.assertEqual(stats['pos_weight'],min(100,expected_q/max(1,expected_p)))
            self.assertEqual(training.class_statistics(valid,'nonzero',.4)['P'],0)
            self.assertIsInstance(subset._arrays[0],np.memmap)
            self.assertEqual(subset.fetch([15,0,4,15])[0].shape,(4,3))
            model=build_predictor(3,5,2)
            original=copy.deepcopy(model.state_dict())
            optimizer=torch.optim.AdamW(model.parameters())
            real_fetch=subset.fetch
            def poison(indices):
                x,a=real_fetch(indices); x[0,0]=float('nan'); return x,a
            with patch.object(subset,'fetch',side_effect=poison):
                with self.assertRaisesRegex(ValueError,'Non-finite'):
                    training.effective_update(model,optimizer,subset,list(range(8)),'A',.4,torch.tensor(1.),4,'cpu')
            self.assertFalse(optimizer.state)
            for key in original: self.assertTrue(torch.equal(original[key],model.state_dict()[key]))
            evidence('train_statistics_shards',dict(P=stats['P'],Q=stats['Q'],pos_weight=stats['pos_weight'],
                selected_blocks=[3,1],fetched_float32_shape=[4,3],mmap_only=True,nan_prevents_optimizer_step=True))

    def test_interrupted_cache_prune_rebuild_and_reference_safety(self):
        from transformers import OPTConfig
        from models.opt.modeling_opt import OPTForCausalLM
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            torch.manual_seed(22)
            model=OPTForCausalLM(OPTConfig(vocab_size=64,hidden_size=8,ffn_dim=12,num_hidden_layers=2,
                num_attention_heads=2,word_embed_proj_dim=8,max_position_embeddings=16,dropout=0.,attention_dropout=0.)).eval()
            fp={'model_hash':'independent-model','tokenizer_hash':'independent-tokenizer'}
            for pool in ['train','valid']:
                fixture=cache(root/f'fixture_{pool}',pool,blocks=2,seq=4)
                pm=fixture.meta['pool_manifest']
                tokens=torch.arange(8).reshape(2,4)+(0 if pool=='train' else 16)
                for b,t in zip(pm['blocks'],tokens): b['token_ids_hash']=tensor_hash(t)
                folder=root/'pools'/pool; folder.mkdir(parents=True)
                torch.save(tokens,folder/'tokens.pt')
                pm.update(tokens_file='tokens.pt',tokens_file_hash=file_hash(folder/'tokens.pt'))
                pm['pool_hash']=digest({k:v for k,v in pm.items() if k!='pool_hash'})
                atomic_json(folder/'pool.json',pm)
                collect_layer(model,folder,root/'cache'/pool,0,fp)
            cfg=config(steps=2,batch=4,interval=1)
            cfg.update(seq_len=4,input_dim=8,output_dim=12)
            train=root/'cache'/'train'; valid=root/'cache'/'valid'
            references=[]
            for method in ['A','D']:
                cf=dict(cfg,config_id='independent-'+method,method=method,label_strategy=METHODS[method][0],loss_type=METHODS[method][1])
                out=root/method; references.append(out)
                if method=='A':
                    training.train_layer(train,valid,out,cf,0,'cpu',4,stop_after=1)
                    with self.assertRaisesRegex(ValueError,'incomplete'):
                        prune_layer_cache(train,[out])
                    training.train_layer(train,valid,out,cf,0,'cpu',4,resume=True)
                else: training.train_layer(train,valid,out,cf,0,'cpu',4)
            manifest=read_json(train/'layer_manifest.json')
            before={p.name:file_hash(p) for p in train.glob('*.npy')}
            original_unlink=Path.unlink
            removed=[]
            def interrupt_unlink(path,*args,**kwargs):
                original_unlink(path,*args,**kwargs)
                removed.append(path.name)
                raise KeyboardInterrupt('independent partial prune injection')
            with patch.object(Path,'unlink',interrupt_unlink):
                with self.assertRaises(KeyboardInterrupt): prune_layer_cache(train,references)
            self.assertEqual(read_json(train/'status.json')['status'],'pruned')
            collect_layer(model,root/'pools'/'train',train,0,fp)
            self.assertEqual(read_json(train/'layer_manifest.json')['manifest_hash'],manifest['manifest_hash'])
            self.assertEqual(before,{p.name:file_hash(p) for p in train.glob('*.npy')})
            evidence('cache_prune_rebuild',dict(method_references=['A','D'],incomplete_reference_rejected=True,
                partial_prune_removed=removed,reconstructed_shards_sha256=before,manifest_hash=manifest['manifest_hash'],
                all_shards_byte_identical=True))

    def assert_state_exact(self, a, b):
        if torch.is_tensor(a):
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, np.ndarray):
            self.assertTrue(np.array_equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_state_exact(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_state_exact(x, y)
        else:
            self.assertEqual(a, b)

    def check_export_faults(self, kind):
        reports = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = cache(root/'train', 'train', seq=4)
            valid = cache(root/'valid', 'valid', seq=4)
            cfg = config(steps=3, batch=4, interval=1)
            expected = training.train_layer(train.folder, valid.folder, root/'full', cfg, 0, 'cpu', 4)
            full = torch.load(root/'full'/'last.pt', weights_only=False)
            best = torch.load(root/'full'/'best.pt', weights_only=False)
            for boundary in ['serialize', 'before_publish', 'after_publish', 'after_pointer', 'after_status']:
                with self.subTest(kind=kind, boundary=boundary):
                    out = root/boundary
                    real_save, real_link, real_json = torch.save, os.link, training.atomic_json
                    fired = False
                    calls = []
                    real_update = training.effective_update
                    def update(*args, **kwargs):
                        answer = real_update(*args, **kwargs)
                        calls.append(len(args[3]))
                        return answer
                    def save(value, destination, *args, **kwargs):
                        nonlocal fired
                        if (not fired and boundary == 'serialize'
                            and Path(getattr(destination, 'name', '')).name == kind+'.pt.stage'):
                            fired = True
                            destination.write(b'partial checkpoint evidence')
                            destination.flush()
                            raise KeyboardInterrupt('injected partial '+kind)
                        return real_save(value, destination, *args, **kwargs)
                    def link(source, destination, *args, **kwargs):
                        nonlocal fired
                        if not fired and Path(destination).name == kind+'.pt' and boundary in {'before_publish', 'after_publish'}:
                            fired = True
                            if boundary == 'after_publish':
                                real_link(source, destination, *args, **kwargs)
                            raise KeyboardInterrupt('injected publication '+kind)
                        return real_link(source, destination, *args, **kwargs)
                    def commit(path, value):
                        nonlocal fired
                        selected = ((boundary == 'after_pointer' and Path(path).name == 'resume.json' and value.get('final'))
                                    or (boundary == 'after_status' and Path(path).name == 'status.json' and value.get('status') == 'completed'))
                        result = real_json(path, value)
                        if selected and not fired:
                            fired = True
                            raise KeyboardInterrupt('injected commit boundary')
                        return result
                    with patch.object(training, 'effective_update', side_effect=update):
                        with patch.object(torch, 'save', side_effect=save), patch.object(os, 'link', side_effect=link), patch.object(training, 'atomic_json', side_effect=commit):
                            with self.assertRaises(KeyboardInterrupt):
                                training.train_layer(train.folder, valid.folder, out, cfg, 0, 'cpu', 4)
                        self.assertTrue(fired)
                        preserved = {str(p.relative_to(out)): file_hash(p) for p in out.glob('exports/*/*') if p.is_file()}
                        committed = {p.name: file_hash(p) for p in out.glob('*.pt') if p.name in {'best.pt','last.pt'}}
                        if boundary == 'serialize':
                            self.assertFalse((out/(kind+'.pt')).exists(), 'Partial serialization must never acquire a final name')
                        if boundary == 'after_status':
                            self.assertEqual(read_json(out/'status.json')['status'], 'completed')
                        resumed = training.train_layer(train.folder, valid.folder, out, cfg, 0, 'cpu', 4, resume=True)
                    self.assertEqual(len(calls), 3, 'Finalization recovery must not repeat an optimizer update')
                    self.assertEqual({k:v for k,v in resumed.items() if k != 'products'},
                                     {k:v for k,v in expected.items() if k != 'products'})
                    actual = torch.load(out/'last.pt', weights_only=False)
                    actual_best = torch.load(out/'best.pt', weights_only=False)
                    for key in ['state_dict','optimizer','sampler','rng','identity','sample_order_hash','best_step','best_metric','initial_hash','selection_status']:
                        self.assert_state_exact(full[key], actual[key])
                    self.assert_state_exact(best, actual_best)
                    self.assertEqual([h['step'] for h in actual['history']], [1,2,3])
                    self.assertEqual(actual['best_ref']['sha256'], file_hash(out/'best.pt'))
                    self.assertEqual(read_json(out/'resume.json')['sha256'], file_hash(out/'last.pt'))
                    for name, checksum in committed.items():
                        self.assertEqual(file_hash(out/name), checksum)
                    for name, checksum in preserved.items():
                        self.assertEqual(file_hash(out/name), checksum)
                    transitions = [read_json(p) for p in out.glob('attempts/*/transition.json')]
                    self.assertTrue(any(t['current'].get('error') for t in transitions)
                                    or list(out.glob('attempts/*/post_commit_interrupt.json')))
                    reports.append(dict(boundary=boundary, successful_updates=len(calls),
                        step=actual['step'], all_parameters_optimizer_sampler_rng_exact=True,
                        old_stage_and_committed_hashes_unchanged=True, status=resumed['status']))
            # A conflicting complete product is rejected, not overwritten.
            path = root/'full'/'best.pt'
            original_hash = file_hash(path)
            conflict = copy.deepcopy(best)
            conflict['step'] += 1
            with self.assertRaises(FileExistsError):
                training.publish_checkpoint(path, conflict)
            self.assertEqual(file_hash(path), original_hash)
        evidence(kind+'_export_faults', dict(cases=reports, conflicting_product_not_overwritten=True))

    def test_best_export_fault_recovery(self):
        self.check_export_faults('best')

    def test_last_export_fault_recovery(self):
        self.check_export_faults('last')

    def test_evidence_attempts_preserve_previous_runs(self):
        records = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = Path(__file__).resolve().parents[1]
            command = [sys.executable, '-m', 'unittest', 'discover', '-s', str(repo/'tests'),
                       '-p', Path(__file__).name, '-k', 'test_nll_aggregation_255_targets_and_zero_ratios']
            for mode in ['default', 'explicit']:
                working = root/mode
                working.mkdir()
                base = working/'outputs/opt_predictor_factorial/verification' if mode == 'default' else working/'evidence'
                base.mkdir(parents=True)
                legacy = base/'original_failure.json'
                legacy.write_text('{"status":"failed","do_not_overwrite":true}\n')
                legacy_hash = file_hash(legacy)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(repo)+os.pathsep+str(repo/'tests'))
                if mode == 'explicit':
                    env['FACTORIAL_VERIFICATION_DIR'] = str(base)
                else:
                    env.pop('FACTORIAL_VERIFICATION_DIR', None)
                first_hashes = None
                for repeat in range(2):
                    expected_code = 1 if mode == 'explicit' and repeat == 0 else 0
                    actual_command = command
                    if expected_code:
                        # Retain a real failed test transcript/result before a
                        # passing rerun in the same explicitly chosen root.
                        probe = ("import sys, unittest\nfrom unittest.mock import patch\n"
                                 "import test_predictor_factorial_independent as checks\n"
                                 "suite=unittest.defaultTestLoader.loadTestsFromName('IndependentVerification.test_nll_aggregation_255_targets_and_zero_ratios',checks)\n"
                                 "with patch.object(checks,'aggregate_blocks',side_effect=AssertionError('retained prior failure probe')):\n"
                                 " result=unittest.TextTestRunner().run(suite)\n"
                                 "sys.exit(not result.wasSuccessful())\n")
                        actual_command = [sys.executable, '-c', probe]
                    process = subprocess.run(actual_command, cwd=working, env=env, text=True, capture_output=True)
                    self.assertEqual(process.returncode, expected_code, process.stdout+process.stderr)
                    attempts = sorted(p for p in base.glob('attempt-*') if p.is_dir())
                    self.assertEqual(len(attempts), repeat+1)
                    if first_hashes is None:
                        first = attempts[0]
                        first_hashes = {p.name:file_hash(p) for p in first.iterdir() if p.is_file()}
                    else:
                        self.assertEqual(first_hashes, {p.name:file_hash(p) for p in first.iterdir() if p.is_file()})
                    self.assertEqual(file_hash(legacy), legacy_hash)
                    newest = next(p for p in attempts if p != first) if repeat else first
                    start = read_json(newest/'session_start.json')
                    finish = read_json(newest/'session_result.json')
                    self.assertEqual(start['test_hash'], file_hash(__file__))
                    self.assertEqual(start['code_hash'], code_fingerprint())
                    self.assertEqual(finish['exit_code'], process.returncode)
                    self.assertEqual(finish['status'], 'failed' if expected_code else 'passed')
                    if expected_code:
                        self.assertIn('retained prior failure probe', str(finish['test_results']))
                    self.assertIn('unittest', ' '.join(start['command']))
                    records.append(dict(mode=mode, repeat=repeat, returncode=process.returncode,
                                        command=actual_command, stdout=process.stdout, stderr=process.stderr,
                                        previous_artifact_hashes_unchanged=True))
        # Even within an attempt, accidental same-name writes are exclusive.
        evidence('exclusive_evidence_probe', dict(original=True))
        before = file_hash(EVIDENCE/'exclusive_evidence_probe.json')
        with self.assertRaises(FileExistsError):
            evidence('exclusive_evidence_probe', dict(original=False))
        self.assertEqual(before, file_hash(EVIDENCE/'exclusive_evidence_probe.json'))
        evidence('evidence_attempt_isolation', dict(runs=records, legacy_failures_preserved=True,
                                                  duplicate_artifact_rejected=True))

    def test_selection_undefined_still_retains_last_checkpoint(self):
        # Protocol section 5: retain last for diagnosis even when best is undefined.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            train=cache(root/'train','train',seq=4)
            valid=cache(root/'valid','valid',seq=4,zero=True)
            cfg=config(steps=2,batch=4,interval=1)
            out=root/'predictors'/'layer_0'
            result=training.train_layer(train.folder,valid.folder,out,cfg,0,'cpu',4)
            exists=(out/'last.pt').exists()
            self.assertEqual(result['status'],'selection_undefined')
            self.assertFalse((out/'best.pt').exists())
            self.assertTrue(exists,'Protocol requires last checkpoint on selection_undefined; only recovery slots exist')
            saved=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(saved['selection_status'],'selection_undefined')
            self.assertEqual(saved['step'],2)
            self.assertIsNone(saved['best_metric'])
            self.assertIsNone(saved['best_step'])
            self.assertIsNone(saved['best_state'])
            self.assertNotIn('best_ref',saved)
            for key in ['optimizer','sampler','rng','history','statistics','identity','config',
                        'model_hash','tokenizer_hash','feature_source','protocol_id','schema_version']:
                self.assertIn(key,saved)
            self.assertEqual(saved['identity']['train_hash'],train.meta['manifest_hash'])
            self.assertEqual(saved['identity']['valid_hash'],valid.meta['manifest_hash'])
            self.assertEqual({int(s['step']) for s in saved['optimizer']['state'].values()},{2})
            self.assertEqual([h['step'] for h in saved['history']],[1,2])
            pointer=read_json(out/'resume.json')
            self.assertTrue(pointer['final'])
            self.assertEqual(pointer['file'],'last.pt')
            self.assertEqual(pointer['sha256'],file_hash(out/'last.pt'))
            self.assertFalse(list(out.glob('recovery_slot_*.pt')))
            checksum=file_hash(out/'last.pt')
            repeated=training.train_layer(train.folder,valid.folder,out,cfg,0,'cpu',4,resume=True)
            self.assertEqual(repeated,result)
            self.assertEqual(file_hash(out/'last.pt'),checksum)
            from experiments.predictor.factorial_lm import CheckpointBank
            fp={'model_hash':saved['model_hash'],'tokenizer_hash':saved['tokenizer_hash']}
            for kind in ['best','last']:
                with self.assertRaisesRegex(ValueError,'incomplete'):
                    CheckpointBank(root/'predictors',kind,cfg,fp)
            evidence('selection_undefined_last',dict(status=result['status'],step=result['step'],
                last_exists=exists,best_exists=False,recovery_pointer_exists=True,expected_last_exists=True,
                last_sha256=checksum,full_recovery_fields_verified=True,optimizer_step=2,
                idempotent_resume=True,best_and_last_evaluation_banks_reject_incomplete_selection=True,
                no_best_ref=True,redundant_slots_removed=True))


if __name__=='__main__':
    unittest.main()
