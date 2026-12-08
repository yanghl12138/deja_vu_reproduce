"""CPU execution-opt-v1 tests. The old implementation is imported only in a subprocess."""
from __future__ import annotations
import copy
import errno
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

torch.set_num_threads(1)
REPO=Path(__file__).resolve().parents[1]
BASELINE=REPO/'outputs/performance_optimization/t19_attempt1/baseline_61426760'


def fixture(core,data,folder,pool,blocks=4,seq=128,h=3,d=5,zero=False):
    g=torch.Generator().manual_seed(13 if pool=='train' else 17)
    x=torch.randn(blocks*seq,h,generator=g)
    a=torch.rand(blocks*seq,d,generator=g)
    a[a<.45]=0
    if zero:a.zero_()
    rows=[]
    for i in range(blocks):
        ids=torch.arange(seq)+i*seq+(100000 if pool=='valid' else 0)
        rows.append(dict(pool=pool,corpus='wikitext',official_split='train' if pool=='train' else 'validation',
            block_id=f'{pool}/{i}',token_ids_hash=core.tensor_hash(ids),source_cluster=f'{pool}/{i}',
            source_spans=[dict(path='execution-equivalence-fixture',row_or_document_id=i,
                content_hash=core.digest([pool,i]),token_start=0,token_end=seq)],dedup_actions=[]))
    pm=core.versioned(pool=pool,corpus='wikitext',seq_len=seq,tokenizer_hash='opt-fixture-tokenizer',blocks=rows)
    pm['pool_hash']=core.digest(pm)
    shards=[data.write_layer_shard(folder,x[i*seq:(i+1)*seq],a[i*seq:(i+1)*seq],[rows[i]],seq,i*seq,i) for i in range(blocks)]
    meta=core.versioned(pool_hash=pm['pool_hash'],pool_manifest=pm,layer=0,model_hash='opt-fixture-model',
        tokenizer_hash='opt-fixture-tokenizer',input_dim=h,output_dim=d,seq_len=seq,
        feature_source='final_layer_norm_input',code_hash=core.code_fingerprint(),shards=shards)
    meta['manifest_hash']=core.digest(meta)
    core.atomic_json(Path(folder)/'layer_manifest.json',meta)
    return data.LayerShards(folder)


def baseline_worker(tree, output):
    sys.path=[str(Path(tree).resolve())]+[p for p in sys.path if p not in {str(REPO),str(REPO/'tests')}]
    from experiments.predictor import factorial_core as c, factorial_data as d, factorial_train as t
    from experiments.predictor.models import build_predictor
    assert c.code_fingerprint()=='61426760c40a42e8e77b777deb95415ad27a5a3bcfd6dc88311fbae78e852486'
    c.configure('cpu')
    root=Path(output).parent
    train=fixture(c,d,root/'old_train','train'); valid=fixture(c,d,root/'old_valid','valid')
    answer={'baseline_code_hash':c.code_fingerprint(),'pool_hash':train.meta['pool_hash'],'cases':{}}
    for method in c.METHODS:
        for k in [.1,.3,.5]:
            random.seed(32);np.random.seed(32);torch.manual_seed(32)
            model=build_predictor(3,5,2)
            optim=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01,foreach=False)
            sampler=c.TokenSampler(len(train),91)
            states=[];micro_probe=[]
            for step in range(8):
                indices=sampler.take(512)
                if step==0:
                    with torch.no_grad():
                        for start in range(0,512,128):
                            xx,aa=train.fetch(indices[start:start+128])
                            logits=model(xx);num,den=t.loss_parts(logits,aa,method,k,torch.tensor(2.))
                            micro_probe.append(dict(x=xx,a=aa,labels=c.labels(aa,c.METHODS[method][0],k),
                                weights=c.weights(aa,k),oracle=c.stable_topk(aa,k),num=num.clone(),den=den.clone()))
                metrics=t.effective_update(model,optim,train,indices,method,k,torch.tensor(2.),128,'cpu')
                states.append(dict(metrics=metrics,params=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(optim.state_dict()),
                    gradients=[p.grad.detach().clone() for p in model.parameters()],sampler=sampler.state_dict(),rng=c.rng_state()))
            x,a=train.fetch([511,0,128,128,7])
            answer['cases'][f'{method}/{k}']=dict(states=states,micro_probe=micro_probe,x=x,a=a,
                labels=c.labels(a,c.METHODS[method][0],k),weights=c.weights(a,k),oracle=c.stable_topk(a,k),
                statistics=t.class_statistics(train,c.METHODS[method][0],k,128),
                valid=t.validate(model,valid,method,k,torch.tensor(2.),128,'cpu'))
    torch.save(answer,output)
    print('isolated old baseline',c.code_fingerprint())


if __name__=='__main__' and '--baseline-worker' in sys.argv:
    baseline_worker(sys.argv[-2],sys.argv[-1])
    raise SystemExit(0)

sys.path.insert(0,str(REPO))
from experiments.predictor import factorial_core as c, factorial_data as d, factorial_train as t
from experiments.predictor.factorial_execution import PROFILE, FileBinding, LayerStore, BlockMetrics, prepared_targets
from experiments.predictor.factorial_space import SpaceController, SpacePaused, StorageFault, operation
from experiments.predictor.factorial_lm import CheckpointBank
from experiments.predictor.models import build_predictor


def execution(backend='mmap',bank='device',policy_hash='diagnostic-no-space-owner'):
    return dict(execution_profile_id=PROFILE,cache_backend=backend,bank_backend=bank,
        train_workspace_bound_bytes=1024**2,eval_workspace_bound_bytes=1024**2,space_policy_hash=policy_hash)


def cfg(method='D',steps=4,blocks=4,seq=128,interval=2):
    return c.versioned(config_id='opt-'+method,model='opt-125m',corpus='wikitext',n_blocks=blocks,
        seq_len=seq,seed=0,method=method,label_strategy=c.METHODS[method][0],loss_type=c.METHODS[method][1],
        k=.3,rank=2,input_dim=3,output_dim=5,layers=[0],max_steps=steps,effective_batch=512,
        valid_interval=interval,save_steps=[128,512,2048,4096],lr=1e-4,weight_decay=.01,diagnostic=True)


def policy(root):
    return dict(roots=[str(Path(root).absolute())],caps=dict(F=8*1024**2,O=8*1024**2,M=8*1024**2,E=1024*1024),
        B_final_upper=1024**2,A_peak_bound=1024**2,R_peak_bound=1024**2,inode_headroom=64,
        transactions={kind:dict(bytes_max=128*1024,inodes_max=128,failure_F=128*1024,orphan_O=128*1024,metadata_M=128*1024)
            for kind in ['metadata','collect_shard','checkpoint','finalization','eval_block','prune']})


_OPT_EVIDENCE=None


def opt_evidence(name,value=None,binary_source=None):
    global _OPT_EVIDENCE
    if _OPT_EVIDENCE is None:
        import uuid
        parent=Path(os.environ.get('FACTORIAL_OPT_EVIDENCE_DIR',str(REPO/'outputs/performance_optimization/t20_cpu_runs')))
        parent.mkdir(parents=True,exist_ok=True)
        _OPT_EVIDENCE=parent/('attempt-'+uuid.uuid4().hex);_OPT_EVIDENCE.mkdir(exist_ok=False)
        start=dict(code_hash=c.code_fingerprint(),test_sha256=c.file_hash(__file__),
            spec_sha256=c.file_hash(REPO/'discussion/opt_predictor_factorial_optimization.md'),
            baseline_manifest_sha256=c.file_hash(BASELINE/'snapshot_manifest.json'),command=getattr(sys,'orig_argv',sys.argv),
            cuda_initialized=torch.cuda.is_initialized(),torch_version=str(torch.__version__))
        with (_OPT_EVIDENCE/'start.json').open('xb') as f:f.write(c.canonical(start)+b'\n')
    path=_OPT_EVIDENCE/name
    with path.open('xb') as f:
        if binary_source is not None:
            with Path(binary_source).open('rb') as source:
                import shutil
                shutil.copyfileobj(source,f)
        else:f.write(c.canonical(value)+b'\n')
        f.flush();os.fsync(f.fileno())
    return path


class ExactMixin:
    def exact(self,a,b):
        if torch.is_tensor(a):
            self.assertEqual(a.dtype,b.dtype);self.assertEqual(a.shape,b.shape);self.assertTrue(torch.equal(a,b))
            self.assertEqual(a.detach().cpu().contiguous().numpy().tobytes(),b.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(a,np.ndarray):
            self.assertEqual(a.dtype,b.dtype);self.assertTrue(np.array_equal(a,b));self.assertEqual(a.tobytes(),b.tobytes())
        elif isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys())
            for key in a:self.exact(a[key],b[key])
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.exact(x,y)
        else:self.assertEqual(a,b)


class CacheAndMathTests(ExactMixin,unittest.TestCase):
    def test_cache_backends_order_bounds_mutation_and_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'cache'
            old=fixture(c,d,folder,'train',blocks=12,seq=8)
            with self.assertRaises(ValueError):LayerStore(folder,'mmap','cpu',expected={'pool_hash':'wrong'})
            with patch('experiments.predictor.factorial_execution.MMAP_BYTES_LIMIT',100):
                with self.assertRaises(ValueError):LayerStore(folder,'mmap','cpu')
            for backend in ['mmap','device']:
                store=LayerStore(folder,backend,'cpu')
                view=store.view([11,1,4])
                reference=d.LayerShards(folder,[11,1,4])
                indices=[23,0,8,8,3,17]
                with self.assertRaises(TypeError):view.meta['seq_len']=99
                with self.assertRaises(TypeError):view.meta['pool_manifest']['pool']='valid'
                self.exact(view.fetch(indices),reference.fetch(indices))
                x,a=view.fetch(indices);x.fill_(999);a.zero_()
                self.exact(view.fetch(indices),reference.fetch(indices))
                if backend=='mmap':
                    for i in range(12):store.view().fetch([i*8])
                    self.assertLessEqual(len(store._pairs),8)
                    self.assertLessEqual(store._pair_bytes,128*1024**2)
                with self.assertRaises(ValueError):store.view([0,0])
                with self.assertRaises(IndexError):view.fetch([24])
                store.close()
                with self.assertRaises(ValueError):view.fetch([0])
            store=LayerStore(folder,'mmap','cpu')
            store.view().fetch([0])
            path=folder/store._shards[0]['features']['file']
            data=path.read_bytes()
            replacement=path.with_suffix('.replacement')
            replacement.write_bytes(data)
            os.replace(replacement,path)
            with self.assertRaises(ValueError):store.view().fetch([0])
            store.close()

    def test_raw_fp16_edges_and_nonfinite_full_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'cache';fixture(c,d,folder,'train')
            meta=c.read_json(folder/'layer_manifest.json')
            tiny=np.nextafter(np.float16(0),np.float16(1))
            for kind,values in [('features',[-0.,-float(tiny),65504.]),('importance',[float(tiny),0.,65504.,float(tiny),1.])]:
                info=meta['shards'][0][kind];path=folder/info['file'];arr=np.load(path)
                arr[0]=np.asarray(values,dtype=np.float16);np.save(path,arr);info['sha256']=c.file_hash(path)
            meta['manifest_hash']=c.digest({k:v for k,v in meta.items() if k!='manifest_hash'})
            c.atomic_json(folder/'layer_manifest.json',meta)
            reference=d.LayerShards(folder)
            for backend in ['device','mmap']:
                store=LayerStore(folder,backend,'cpu')
                try:self.exact(store.view().fetch([0,0,129]),reference.fetch([0,0,129]))
                finally:store.close()
            info=meta['shards'][0]['importance'];path=folder/info['file'];arr=np.load(path);arr[0,0]=np.inf
            np.save(path,arr);info['sha256']=c.file_hash(path)
            meta['manifest_hash']=c.digest({k:v for k,v in meta.items() if k!='manifest_hash'});c.atomic_json(folder/'layer_manifest.json',meta)
            for backend in ['device','mmap']:
                with self.assertRaises(ValueError):LayerStore(folder,backend,'cpu')

    def test_all_model_cache_shapes_nested_sizes_and_valid(self):
        # Orthogonal CPU-small sequence fixtures cover every real h/d and all
        # block counts without allocating an entire FP32 production layer.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for model,(_,h,width) in c.MODEL_SPECS.items():
                train=fixture(c,d,root/model/'train','train',blocks=1024,seq=2,h=h,d=width)
                valid=fixture(c,d,root/model/'valid','valid',blocks=128,seq=2,h=h,d=width)
                for backend in ['device','mmap']:
                    stores=[LayerStore(train.folder,backend,'cpu'),LayerStore(valid.folder,backend,'cpu')]
                    try:
                        for n in [64,256,1024]:
                            subset=c.nested_subset(1024,n,1,'wikitext')
                            view=stores[0].view(subset);reference=d.LayerShards(train.folder,subset)
                            indices=[0,len(view)-1,1,1]+list(range(4,128))
                            self.exact(view.fetch(indices),reference.fetch(indices))
                        self.exact(stores[1].view().fetch(range(128)),valid.fetch(range(128)))
                    finally:
                        for store in stores:store.close()

    def test_all_model_shapes_and_cap_ties_targets(self):
        for _,(_,h,width) in c.MODEL_SPECS.items():
            a=torch.zeros(128,width)
            a[:,0]=1;a[:,width-1]=1.0009765625
            for k in [.1,.3,.5]:
                for method,(strategy,_) in c.METHODS.items():
                    y,w,oracle=prepared_targets(a,strategy,k)
                    self.exact(y,c.labels(a,strategy,k));self.exact(w,c.weights(a,k));self.exact(oracle,c.stable_topk(a,k))
            a[0,0]=float('nan')
            with self.assertRaises(ValueError):prepared_targets(a,'topk',.3)

    def test_isolated_snapshot_and_both_backends_exact_short_trajectories(self):
        before=c.file_hash(BASELINE/'snapshot_manifest.json')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); output=root/'old.pt'
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
            result=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--baseline-worker',str(BASELINE/'tree'),str(output)],
                cwd=root,env=env,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            baseline=torch.load(output,weights_only=False)
            self.assertEqual(baseline['baseline_code_hash'],'61426760c40a42e8e77b777deb95415ad27a5a3bcfd6dc88311fbae78e852486')
            train=fixture(c,d,root/'train','train');valid=fixture(c,d,root/'valid','valid')
            self.assertEqual(train.meta['pool_hash'],baseline['pool_hash'])
            for backend in ['device','mmap']:
                ts,vs=LayerStore(train.folder,backend,'cpu'),LayerStore(valid.folder,backend,'cpu')
                try:
                    for method in c.METHODS:
                        for k in [.1,.3,.5]:
                            random.seed(32);np.random.seed(32);torch.manual_seed(32)
                            model=build_predictor(3,5,2);optim=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01,foreach=False)
                            sampler=c.TokenSampler(len(train),91);expected=baseline['cases'][f'{method}/{k}']
                            for step in range(8):
                                indices=sampler.take(512)
                                if step==0:
                                    with torch.no_grad():
                                        for micro,start in enumerate(range(0,512,128)):
                                            xx,aa=ts.view().fetch(indices[start:start+128])
                                            y,w,oracle=prepared_targets(aa,c.METHODS[method][0],k)
                                            expected_micro=expected['micro_probe'][micro]
                                            for field,value in [('x',xx),('a',aa),('labels',y),('weights',w),('oracle',oracle)]:
                                                self.exact(value,expected_micro[field])
                                            logits=model(xx)
                                            bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,y,pos_weight=torch.tensor(2.),reduction='none')
                                            objective_w=w if c.METHODS[method][1]=='importance_weighted_bce' else torch.ones_like(bce)
                                            self.exact((bce*objective_w).sum(),expected_micro['num'])
                                            self.exact(objective_w.double().sum(),expected_micro['den'])
                                metrics=t.effective_update(model,optim,ts.view(),indices,method,k,torch.tensor(2.),128,'cpu',reuse=True)
                                self.exact(metrics,expected['states'][step]['metrics'])
                                self.exact(model.state_dict(),expected['states'][step]['params'])
                                self.exact(optim.state_dict(),expected['states'][step]['optimizer'])
                                self.exact([p.grad for p in model.parameters()],expected['states'][step]['gradients'])
                                self.exact(sampler.state_dict(),expected['states'][step]['sampler'])
                                self.exact(c.rng_state(),expected['states'][step]['rng'])
                            x,a=ts.view().fetch([511,0,128,128,7]);self.exact(x,expected['x']);self.exact(a,expected['a'])
                            self.exact(t.class_statistics(ts.view(),c.METHODS[method][0],k,128,reuse=True),expected['statistics'])
                            self.exact(t.validate(model,vs.view(),method,k,torch.tensor(2.),128,'cpu',reuse=True),expected['valid'])
                finally:ts.close();vs.close()
            opt_evidence('isolated_old_baseline.pt',binary_source=output)
            opt_evidence('old_new_exact.json',dict(baseline_manifest_sha256=before,baseline_code_hash=baseline['baseline_code_hash'],
                backends=['device-cpu-reference','bounded-mmap'],methods=list(c.METHODS),k=[.1,.3,.5],
                cases=24,micro128=True,effective512=True,steps_per_case=8,
                raw_fp16_gather_targets_weights_masks_numerators_denominators_gradients_parameters_adam_sampler_rng_exact=True,
                validation_and_train_statistics_exact=True))
        self.assertEqual(c.file_hash(BASELINE/'snapshot_manifest.json'),before)

    def test_four_methods4096_updates32valid_and2053_resume_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);train=fixture(c,d,root/'train','train');valid=fixture(c,d,root/'valid','valid')
            stores=[LayerStore(train.folder,'device','cpu'),LayerStore(valid.folder,'device','cpu')]
            records=[]
            try:
                for method in c.METHODS:
                    config=cfg(method,4096,interval=128)
                    result=t.train_layer(train.folder,valid.folder,root/method,config,0,'cpu',128,execution=execution('device'),cache=stores)
                    state=torch.load(root/method/'last.pt',weights_only=False)
                    self.assertEqual(result['step'],4096);self.assertEqual(result['validations'],32)
                    self.assertEqual([h['step'] for h in state['history']],list(range(128,4097,128)))
                    self.assertEqual({int(s['step']) for s in state['optimizer']['state'].values()},{4096})
                    records.append(dict(method=method,updates=4096,validations=32,best_step=result['best_step'],
                        sample_order_hash=state['sample_order_hash'],initial_hash=state['initial_hash'],
                        final_parameter_hashes={name:c.tensor_hash(value) for name,value in state['state_dict'].items()}))
                    if method=='D':
                        t.train_layer(train.folder,valid.folder,root/'resume',config,0,'cpu',128,execution=execution('device'),cache=stores,stop_after=2053)
                        t.train_layer(train.folder,valid.folder,root/'resume',config,0,'cpu',128,execution=execution('device'),cache=stores,resume=True)
                        resumed=torch.load(root/'resume'/'last.pt',weights_only=False)
                        for key in ['state_dict','optimizer','sampler','rng','sample_order_hash','best_step','best_metric']:
                            self.exact(state[key],resumed[key])
                        with self.assertRaises(ValueError):
                            t.train_layer(train.folder,valid.folder,root/'resume',config,0,'cpu',128,execution=execution('mmap'),resume=True)
            finally:
                for store in stores:store.close()
            opt_evidence('four_methods4096.json',dict(records=records,D_interruption_step=2053,
                D_resume_parameters_optimizer_sampler_rng_exact=True,backend_identity_change_refused=True))


class BankAndMetricsTests(ExactMixin,unittest.TestCase):
    def test_block_workspace_matches_all_old_raw_statistics(self):
        g=torch.Generator().manual_seed(9)
        for length in [4,256]:
            dense=torch.randn(length,37,generator=g);sparse=torch.randn(length,37,generator=g);ids=torch.arange(length)%37
            work=BlockMetrics(dense,ids)
            self.exact(work.compare(sparse),c.block_metrics(dense,sparse,ids))
            self.exact(work.identity(),c.block_metrics(dense,dense,ids))

    def test_actual_online_rollout_and_raw_outputs_pre_post_ln(self):
        from test_predictor_factorial import HookTests
        from experiments.predictor.factorial_lm import collect_layer,evaluate_config
        for before in [True,False]:
            with self.subTest(pre_ln=before),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);model=HookTests.model(before)
                fp={'model_hash':'opt-fixture-model','tokenizer_hash':'opt-fixture-tokenizer'}
                for pool,count,offset in [('train',128,1),('valid',128,1001),('eval',2,2001)]:
                    folder=root/'pools'/pool;folder.mkdir(parents=True)
                    tokens=torch.tensor([[(offset+i)//(31**j)%31 for j in range(4)] for i in range(count)])
                    blocks=[]
                    for i,ids in enumerate(tokens):
                        blocks.append(dict(pool=pool,corpus='wikitext',official_split='train' if pool=='train' else 'validation',
                            block_id=f'{pool}/{i}',token_ids_hash=c.tensor_hash(ids),source_cluster=f'{pool}/{i}',
                            source_spans=[dict(path='actual-opt-fixture',row_or_document_id=i,content_hash=c.digest([pool,i]),token_start=0,token_end=4)],dedup_actions=[]))
                    torch.save(tokens,folder/'tokens.pt')
                    meta=c.versioned(pool=pool,corpus='wikitext',seq_len=4,tokenizer_hash=fp['tokenizer_hash'],blocks=blocks,
                        tokens_file='tokens.pt',tokens_file_hash=c.file_hash(folder/'tokens.pt'))
                    meta['pool_hash']=c.digest(meta);c.atomic_json(folder/'pool.json',meta)
                opts=execution();config=cfg(steps=1,blocks=128,seq=4,interval=1)
                config.update(input_dim=8,output_dim=12,layers=[0,1])
                for layer in [0,1]:
                    for pool in ['train','valid']:
                        collect_layer(model,root/'pools'/pool,root/'cache'/pool/f'layer_{layer}',layer,fp,execution=opts)
                    t.train_layer(root/'cache/train'/f'layer_{layer}',root/'cache/valid'/f'layer_{layer}',root/'predictors'/f'layer_{layer}',
                        config,layer,'cpu',128,execution=opts)
                pools={f'wikitext/{pool}':c.read_json(root/'pools'/pool/'pool.json')['pool_hash'] for pool in ['train','valid','eval']}
                rng=c.rng_state()
                legacy=evaluate_config(model,root/'pools/eval',root/'predictors',root/'legacy',config,'best',fp)
                c.restore_rng(rng)
                optimized=evaluate_config(model,root/'pools/eval',root/'predictors',root/'optimized',config,'best',fp,
                    execution=opts,pool_hashes=pools)
                self.exact(rng,c.rng_state())
                for filename in ['eval_blocks.jsonl','layer_metrics.jsonl']:
                    old=[json.loads(line) for line in (root/'legacy'/filename).read_text().splitlines()]
                    new=[json.loads(line) for line in (root/'optimized'/filename).read_text().splitlines()]
                    self.exact(old,new)
                for field in ['paths','layers','macro_coverage_recall','micro_coverage_recall','valid_layers','status']:
                    self.exact(legacy[field],optimized[field])

    def test_real_bank_cache_rng_identity_corruption_and_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);train=fixture(c,d,root/'train','train');valid=fixture(c,d,root/'valid','valid')
            config=cfg();opts=execution()
            t.train_layer(train.folder,valid.folder,root/'pred/layer_0',config,0,'cpu',128,execution=opts)
            pools={'wikitext/train':train.meta['pool_hash'],'wikitext/valid':valid.meta['pool_hash']}
            fp={'model_hash':'opt-fixture-model','tokenizer_hash':'opt-fixture-tokenizer'}
            x,_=train.fetch(range(128))
            saved=torch.load(root/'pred/layer_0/best.pt',weights_only=False)
            for backend in ['device','buffer']:
                # The bank backend is part of execution identity: train a matching envelope.
                option=execution(bank=backend)
                dest=root/backend
                t.train_layer(train.folder,valid.folder,dest/'layer_0',config,0,'cpu',128,execution=option)
                rng=c.rng_state()
                bank=CheckpointBank(dest,'best',config,fp,execution=option,device='cpu',pool_hashes=pools)
                self.exact(rng,c.rng_state())
                expected=build_predictor(3,5,2);expected.load_state_dict(saved['state_dict']);expected.eval()
                # Isolate the reference constructor's intentionally consumed RNG.
                c.restore_rng(rng)
                with torch.no_grad():mask=c.stable_topk(expected(x),config['k'])
                for _ in range(3):self.exact(bank.predict(0,x,'final_layer_norm_input'),mask)
                self.exact(rng,c.rng_state());bank.check(full=True)
                bank.kind='last'
                with self.assertRaises(ValueError):bank.predict(0,x,'final_layer_norm_input')
                bank.kind='best'
                with self.assertRaises(ValueError):bank.predict(0,x,'fc1_input')
                path=dest/'layer_0/best.pt';original=path.read_bytes();replacement=path.with_suffix('.replacement')
                replacement.write_bytes(original);os.replace(replacement,path)
                with self.assertRaises(ValueError):bank.predict(0,x,'final_layer_norm_input')
                bank.close()
                with self.assertRaises(ValueError):bank.predict(0,x,'final_layer_norm_input')
            wrong=dict(fp,model_hash='wrong')
            with self.assertRaises(ValueError):CheckpointBank(root/'pred','best',config,wrong,execution=opts,pool_hashes=pools)
            for case,kind in [('wrong-kind','last'),('half-parameter','best')]:
                folder=root/case/'layer_0';folder.mkdir(parents=True)
                bad=copy.deepcopy(saved)
                if case=='half-parameter':bad['state_dict']={k:v.half() for k,v in bad['state_dict'].items()}
                torch.save(bad,folder/(kind+'.pt'))
                c.atomic_json(folder/'status.json',c.versioned(status='completed',products={kind+'.pt':c.file_hash(folder/(kind+'.pt'))}))
                with self.assertRaises(ValueError):CheckpointBank(folder.parent,kind,config,fp,execution=opts,pool_hashes=pools)


class SpaceTests(ExactMixin,unittest.TestCase):
    def make_owner(self,root,probe=None):
        root.mkdir(exist_ok=True)
        return SpaceController(root,policy(root),testing=True,probe=probe or (lambda p:(1024**3,100000)))

    def test_physical_caps_hardlinks_unknown_changes_and_owner_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run'
            owner=self.make_owner(root)
            with owner:
                with self.assertRaises(RuntimeError):self.make_owner(root).open()
                with operation('metadata',[root/'note.json']):c.atomic_json(root/'note.json',{'test':True})
                before=owner.census(boundary=True)
                self.assertGreaterEqual(before['E'],owner.caps['E'])
                self.assertEqual(before['F'],0)
                external=root/'unknown.stage';external.write_bytes(b'x'*8192)
                owner.census(boundary=True)
                self.assertGreaterEqual(owner.counts['F'],8192)
                self.assertFalse(owner.before_update())
                self.assertEqual(owner.reason,'unknown_filesystem_change')
                alias=root/'unknown_alias.stage';os.link(external,alias)
                owner.census()
                self.assertEqual(owner.counts['F'],8192)
                item=next(v for v in owner.classes.values() if str(external) in v['paths'])
                self.assertEqual(item['nlink'],2)
            self.assertTrue(external.exists());self.assertTrue(alias.exists())

    def test_write_extent_bound_and_binary_suffix_do_not_escape(self):
        from experiments.predictor.factorial_space import budget_open
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';root.mkdir()
            disguised=root/'renamed.json';disguised.write_bytes(b'PK\x03\x04'+b'\x00'*8192)
            owner=self.make_owner(root)
            with owner:
                self.assertGreaterEqual(owner.counts['F'],8192)
                with self.assertRaises(SpacePaused):
                    with operation('checkpoint',[root/'bounded.stage']):
                        with budget_open(root/'bounded.stage','xb') as file:
                            file.write(b'x'*(120*1024));file.write(b'x'*(16*1024))
                self.assertLessEqual((root/'bounded.stage').stat().st_size,128*1024)
                self.assertTrue(str(owner.reason).startswith('safety_bound_breached'))

    def test_projected_caps_boundaries_and_external_pressure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';free=[1024**3,100000]
            owner=self.make_owner(root,lambda p:tuple(free))
            with owner:
                for category,field in [('F','failure_F'),('O','orphan_O'),('M','metadata_M')]:
                    original=dict(owner.counts)
                    extra=owner.bounds['checkpoint']['failure_F'] if category=='F' else owner.bounds['metadata']['metadata_M'] if category=='M' else 0
                    threshold=owner.caps[category]-owner.bounds['metadata'][field]-extra
                    owner.counts[category]=threshold
                    owner._check('metadata')
                    owner.counts[category]=threshold+1
                    with self.assertRaises(SpacePaused):owner._check('metadata')
                    owner.counts=original
                free[1]=0
                self.assertFalse(owner.before_update())
                self.assertIn('inode',owner.reason)

    def test_space_pause_at_successful_update_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);train=fixture(c,d,root/'train','train');valid=fixture(c,d,root/'valid','valid')
            run=root/'run';run.mkdir();owner=self.make_owner(run);opts=execution(policy_hash=owner.policy_hash)
            config=cfg(steps=4,interval=2)
            # Reference uses identical execution envelope and scientific data.
            reference=t.train_layer(train.folder,valid.folder,root/'reference',config,0,'cpu',128,execution=opts)
            full=torch.load(root/'reference/last.pt',weights_only=False)
            original=t.effective_update;calls=0
            def update(*args,**kwargs):
                nonlocal calls
                result=original(*args,**kwargs);calls+=1
                if calls==1:owner.request_stop('injected capacity alarm during update')
                return result
            with owner:
                with patch.object(t,'effective_update',side_effect=update):
                    paused=t.train_layer(train.folder,valid.folder,run/'job',config,0,'cpu',128,execution=opts)
                self.assertEqual(paused['status'],'resource_paused')
                self.assertEqual(paused['last_successful_step'],1)
                pointer=c.read_json(run/'job/resume.json')
                self.assertEqual(pointer['step'],1)
                self.assertEqual(pointer['pause']['last_durable_step'],1)
            reopened=self.make_owner(run)
            with reopened:
                result=t.train_layer(train.folder,valid.folder,run/'job',config,0,'cpu',128,execution=opts,resume=True)
            self.assertEqual(result['status'],'completed')
            actual=torch.load(run/'job/last.pt',weights_only=False)
            for key in ['state_dict','optimizer','sampler','rng','sample_order_hash','best_step']:
                self.exact(full[key],actual[key])

    def test_emergency_spare_is_real_bounded_and_requires_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';owner=self.make_owner(root)
            with owner:
                owner.emergency_submit(lambda:None,last_successful_step=3,last_durable_step=2)
                self.assertTrue(owner.reserve_consumed)
                self.assertLess(os.fstat(owner._spare_fd).st_blocks*512,owner.caps['E'])
                with self.assertRaises(StorageFault):owner.emergency_submit(lambda:None,last_successful_step=3,last_durable_step=2)
            with self.assertRaises(SpacePaused):self.make_owner(root).open()
            resumed=self.make_owner(root)
            resumed.open(dict(verdict='pass',reviewer='unit-test-only',policy_hash=resumed.policy_hash,code_hash=c.code_fingerprint()))
            self.assertFalse(resumed.reserve_consumed);resumed.close()

    def test_enospc_checkpoint_emergency_preserves_partial_and_resumes_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);train=fixture(c,d,root/'train','train');valid=fixture(c,d,root/'valid','valid')
            run=root/'run';run.mkdir();owner=self.make_owner(run);opts=execution(policy_hash=owner.policy_hash)
            config=cfg(steps=4,interval=1)
            t.train_layer(train.folder,valid.folder,root/'reference',config,0,'cpu',128,execution=opts)
            full=torch.load(root/'reference/last.pt',weights_only=False)
            with owner:t.train_layer(train.folder,valid.folder,run/'job',config,0,'cpu',128,execution=opts,stop_after=1)
            old_pointer=(run/'job/resume.json').read_bytes()
            real_save=torch.save;injected=False
            def fail(value,destination,*args,**kwargs):
                nonlocal injected
                name=Path(getattr(destination,'name','')).name
                if not injected and name.startswith('recovery_slot_') and '.tmp.' in name:
                    injected=True;destination.write(b'ENOSPC partial state retained');destination.flush()
                    raise OSError(errno.ENOSPC,'injected snapshot write')
                return real_save(value,destination,*args,**kwargs)
            resumed_owner=self.make_owner(run)
            with resumed_owner:
                with patch.object(torch,'save',side_effect=fail):
                    paused=t.train_layer(train.folder,valid.folder,run/'job',config,0,'cpu',128,execution=opts,resume=True)
                self.assertTrue(injected);self.assertTrue(resumed_owner.reserve_consumed)
                self.assertEqual(paused['status'],'resource_paused');self.assertEqual(paused['last_durable_step'],2)
                self.assertEqual(c.read_json(run/'job/resume.json')['step'],2)
                partials={p:c.file_hash(p) for p in (run/'job').glob('recovery_slot_*.pt.tmp.*')}
                self.assertEqual(len(partials),1)
                self.assertTrue(any(p.read_bytes()==old_pointer for p in (run/'job/pointer_commits').glob('*/old_pointer.json')))
            with self.assertRaises(SpacePaused):self.make_owner(run).open()
            after=self.make_owner(run)
            after.open(dict(verdict='pass',reviewer='unit-test-only',policy_hash=after.policy_hash,code_hash=c.code_fingerprint()))
            try:t.train_layer(train.folder,valid.folder,run/'job',config,0,'cpu',128,execution=opts,resume=True)
            finally:after.close()
            actual=torch.load(run/'job/last.pt',weights_only=False)
            for key in ['state_dict','optimizer','sampler','rng','sample_order_hash','best_step','best_metric']:
                self.exact(full[key],actual[key])
            for path,checksum in partials.items():self.assertEqual(c.file_hash(path),checksum)

    def test_enospc_final_stage_pointer_and_log_nodes_keep_evidence(self):
        for node in ['stage','pointer','log']:
            with self.subTest(node=node),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);train=fixture(c,d,root/'train','train');valid=fixture(c,d,root/'valid','valid')
                run=root/'run';run.mkdir();owner=self.make_owner(run);opts=execution(policy_hash=owner.policy_hash)
                config=cfg(steps=4,interval=1);folder=run/'job'
                with owner:t.train_layer(train.folder,valid.folder,folder,config,0,'cpu',128,execution=opts,stop_after=1)
                real_save,real_replace,real_log=torch.save,os.replace,t.write_jsonl
                fired=False;failed_files={}
                def save(value,destination,*args,**kwargs):
                    nonlocal fired
                    if node=='stage' and not fired and Path(getattr(destination,'name','')).name=='best.pt.stage':
                        fired=True;destination.write(b'failed final stage');destination.flush();os.fsync(destination.fileno())
                        failed_files[Path(destination.name)]=c.file_hash(destination.name)
                        raise OSError(errno.ENOSPC,'final stage write')
                    return real_save(value,destination,*args,**kwargs)
                def replace(source,destination):
                    nonlocal fired
                    if node=='pointer' and not fired and Path(destination)==folder/'resume.json':
                        fired=True;failed_files[Path(source)]=c.file_hash(source)
                        raise OSError(errno.ENOSPC,'before pointer rename')
                    return real_replace(source,destination)
                def log(path,value):
                    nonlocal fired
                    if node=='log' and not fired and Path(path).name=='layer_train.jsonl':
                        fired=True;raise OSError(errno.ENOSPC,'training log write')
                    return real_log(path,value)
                resumed=self.make_owner(run)
                with resumed:
                    with patch.object(torch,'save',side_effect=save),patch.object(os,'replace',side_effect=replace),patch.object(t,'write_jsonl',side_effect=log):
                        result=t.train_layer(train.folder,valid.folder,folder,config,0,'cpu',128,execution=opts,resume=True)
                    self.assertTrue(fired);self.assertEqual(result['status'],'resource_paused')
                    self.assertTrue(resumed.reserve_consumed)
                    for path,checksum in failed_files.items():self.assertEqual(c.file_hash(path),checksum)
                    pointer=c.read_json(folder/'resume.json')
                    self.assertEqual(pointer['step'],4 if node=='stage' else 2)
                    self.assertEqual(c.file_hash(folder/pointer['file']),pointer['sha256'])
                    self.assertNotEqual(c.read_json(folder/'status.json')['status'],'completed')

    def test_enospc_collect_preserves_partial_raw_and_control_log_failure_is_nonzero(self):
        from test_predictor_factorial import HookTests
        from experiments.predictor.factorial_lm import collect_layer
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'run';run.mkdir();owner=self.make_owner(run)
            folder=run/'cache'/'current';pool=root/'pool';pool.mkdir()
            ids=torch.tensor([[2,3,4,5]])
            torch.save(ids,pool/'tokens.pt')
            meta=c.versioned(pool='train',corpus='wikitext',seq_len=4,tokenizer_hash='opt-fixture-tokenizer',
                blocks=[dict(pool='train',corpus='wikitext',official_split='train',block_id='one',
                    token_ids_hash=c.tensor_hash(ids[0]),source_cluster='one',source_spans=[dict(path='fixture',
                    row_or_document_id=0,content_hash=c.digest('one'),token_start=0,token_end=4)],dedup_actions=[])],
                tokens_file='tokens.pt',tokens_file_hash=c.file_hash(pool/'tokens.pt'))
            meta['pool_hash']=c.digest(meta);c.atomic_json(pool/'pool.json',meta)
            save=np.save
            def fail(path,value,*args,**kwargs):
                if Path(getattr(path,'name',path)).name.startswith('importance_'):
                    path.write(b'partial raw evidence');path.flush();raise OSError(errno.ENOSPC,'raw shard write')
                return save(path,value,*args,**kwargs)
            with owner:
                owner.set_active(raw=[folder])
                with patch.object(np,'save',side_effect=fail):
                    with self.assertRaises(SpacePaused):collect_layer(HookTests.model(),pool,folder,0,
                        {'model_hash':'opt-fixture-model','tokenizer_hash':'opt-fixture-tokenizer'},execution=execution(policy_hash=owner.policy_hash))
                self.assertEqual(c.read_json(folder/'status.json')['status'],'resource_paused')
                self.assertTrue(list(folder.glob('features_*.npy')))
                self.assertTrue(list(folder.glob('importance_*.npy')))
                self.assertFalse((folder/'layer_manifest.json').exists())
                with patch.object(os,'pwrite',side_effect=OSError(errno.EIO,'control log unavailable')):
                    with self.assertRaises(StorageFault):owner.record_fault('io_fault','injected',1,0)

    def test_emergency_save_failure_and_eio_do_not_advance_old_pointer(self):
        for number in [errno.ENOSPC,errno.EIO]:
            with self.subTest(errno=number),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);train=fixture(c,d,root/'train','train');valid=fixture(c,d,root/'valid','valid')
                run=root/'run';run.mkdir();owner=self.make_owner(run);opts=execution(policy_hash=owner.policy_hash)
                config=cfg(steps=4,interval=1)
                with owner:t.train_layer(train.folder,valid.folder,run/'job',config,0,'cpu',128,execution=opts,stop_after=1)
                old=(run/'job/resume.json').read_bytes();old_ref=c.read_json(run/'job/resume.json')
                old_payload=c.file_hash(run/'job'/old_ref['file']);real_save=torch.save;calls=0
                def fail(value,destination,*args,**kwargs):
                    nonlocal calls
                    name=Path(getattr(destination,'name','')).name
                    if name.startswith('recovery_slot_') and '.tmp.' in name:
                        calls+=1;destination.write(b'failed state bytes');destination.flush()
                        raise OSError(number,'injected persistent write fault')
                    return real_save(value,destination,*args,**kwargs)
                resumed=self.make_owner(run)
                with resumed:
                    with patch.object(torch,'save',side_effect=fail):
                        with self.assertRaises(StorageFault):
                            t.train_layer(train.folder,valid.folder,run/'job',config,0,'cpu',128,execution=opts,resume=True)
                self.assertEqual(calls,2 if number==errno.ENOSPC else 1)
                self.assertEqual((run/'job/resume.json').read_bytes(),old)
                self.assertEqual(c.file_hash(run/'job'/old_ref['file']),old_payload)
                self.assertNotEqual(c.read_json(run/'job/status.json')['status'],'completed')
                self.assertEqual(len(list((run/'job').glob('recovery_slot_*.pt.tmp.*'))),calls)

    def test_symlink_sparse_reserve_and_transaction_overrun_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';root.mkdir()
            sparse=self.make_owner(root)
            sparse.allocator=lambda fd,offset,size:os.ftruncate(fd,size)
            with self.assertRaises(SpacePaused):sparse.open()
            other=Path(tmp)/'other';other.mkdir();link=Path(tmp)/'link';link.symlink_to(other,target_is_directory=True)
            with self.assertRaises(ValueError):self.make_owner(link)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';owner=self.make_owner(root)
            with owner:
                with self.assertRaises(SpacePaused):
                    with operation('checkpoint',[root/'oversize.stage']):
                        (root/'oversize.stage').write_bytes(b'x'*(200*1024))
                self.assertTrue((root/'oversize.stage').exists())
                self.assertEqual(owner.reason,'safety_bound_breached')

    def test_training_unknown_commit_blocks_resume_until_actual_pointer_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);train=fixture(c,d,root/'train','train');valid=fixture(c,d,root/'valid','valid')
            run=root/'run';run.mkdir();owner=self.make_owner(run)
            opts=execution(policy_hash=owner.policy_hash);config=cfg(steps=4,interval=2);folder=run/'job'
            with owner:t.train_layer(train.folder,valid.folder,folder,config,0,'cpu',128,execution=opts,stop_after=2)
            old_ref=c.read_json(folder/'resume.json');old_bytes=(folder/'resume.json').read_bytes()
            old_payload=c.file_hash(folder/old_ref['file']);real=t.fsync_directory;injected=False
            def fail(path):
                nonlocal injected
                if not injected and Path(path)==folder and c.read_json(folder/'resume.json')['step']==4:
                    injected=True;raise OSError(errno.EIO,'directory fsync after visible rename')
                return real(path)
            with self.make_owner(run):
                with patch.object(t,'fsync_directory',side_effect=fail):
                    with self.assertRaises(t.CommitDurabilityUnknown):
                        t.train_layer(train.folder,valid.folder,folder,config,0,'cpu',128,execution=opts,resume=True)
            status=c.read_json(folder/'status.json')
            self.assertEqual(status['status'],'commit_durability_unknown');self.assertIsNone(status['last_durable_step'])
            self.assertFalse((folder/'last.pt').exists())
            self.assertEqual(c.file_hash(folder/old_ref['file']),old_payload)
            evidence=Path(status['evidence'])
            self.assertEqual((evidence/'old_pointer.json').read_bytes(),old_bytes)
            self.assertEqual(c.read_json(folder/'resume.json')['step'],4)
            with self.assertRaises(ValueError):
                t.train_layer(train.folder,valid.folder,folder,config,0,'cpu',128,execution=opts,resume=True)
            approval=dict(verdict='pass',reviewer='unit-test-only',intent_hash=c.file_hash(evidence/'intent.json'),
                code_hash=c.code_fingerprint(),policy_hash=opts['space_policy_hash'])
            with self.assertRaises(SpacePaused):self.make_owner(run).open()
            after=self.make_owner(run)
            after.open(approval)
            try:result=t.train_layer(train.folder,valid.folder,folder,config,0,'cpu',128,execution=opts,resume=True,resume_review=approval)
            finally:after.close()
            self.assertEqual(result['status'],'completed')
            self.assertTrue((folder/'commit_durability_unknown.json').exists())
            self.assertTrue((evidence/'old_pointer.json').exists())

    def test_confirmed_final_pointer_interrupt_finishes_without_repeated_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);train=fixture(c,d,root/'train','train');valid=fixture(c,d,root/'valid','valid')
            opts=execution();config=cfg(steps=4,interval=2);folder=root/'job'
            commit=t.commit_pointer;update=t.effective_update;calls=0
            def counted(*args,**kwargs):
                nonlocal calls
                answer=update(*args,**kwargs);calls+=1;return answer
            def interrupt(path,reference):
                answer=commit(path,reference)
                if reference.get('final'):raise KeyboardInterrupt('after confirmed final pointer')
                return answer
            with patch.object(t,'effective_update',side_effect=counted):
                with patch.object(t,'commit_pointer',side_effect=interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        t.train_layer(train.folder,valid.folder,folder,config,0,'cpu',128,execution=opts)
                self.assertTrue(c.read_json(folder/'resume.json')['final'])
                self.assertFalse((folder/'commit_durability_unknown.json').exists())
                old=c.file_hash(folder/'last.pt')
                result=t.train_layer(train.folder,valid.folder,folder,config,0,'cpu',128,execution=opts,resume=True)
            self.assertEqual(calls,4);self.assertEqual(result['status'],'completed')
            self.assertEqual(c.file_hash(folder/'last.pt'),old)

    def test_pointer_pre_rename_and_post_rename_fsync_faults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);train=fixture(c,d,root/'train','train');valid=fixture(c,d,root/'valid','valid')
            opts=execution();config=cfg(steps=4,interval=2)
            t.train_layer(train.folder,valid.folder,root/'job',config,0,'cpu',128,execution=opts,stop_after=2)
            folder=root/'job';old=(folder/'resume.json').read_bytes();old_hash=c.file_hash(folder/'resume.json')
            reference=c.read_json(folder/'resume.json')
            t.train_layer(train.folder,valid.folder,root/'candidate',config,0,'cpu',128,execution=opts,stop_after=3)
            candidate_ref=c.read_json(root/'candidate/resume.json')
            candidate_state=torch.load(root/'candidate'/candidate_ref['file'],weights_only=False)
            new=t.save_resume(folder,candidate_state,commit=False)
            new['pause']={'status':'resource_paused'}
            self.assertNotEqual(reference['file'],new['file'])
            real_replace=os.replace
            def before(src,dst):
                if Path(dst)==folder/'resume.json':raise OSError(errno.ENOSPC,'before rename')
                return real_replace(src,dst)
            with patch.object(os,'replace',side_effect=before):
                with self.assertRaises(OSError):t.commit_pointer(folder,new)
            self.assertEqual((folder/'resume.json').read_bytes(),old)
            self.assertEqual(c.file_hash(folder/'resume.json'),old_hash)
            original=t.fsync_directory
            def failure(path):
                if Path(path)==folder:raise OSError(errno.EIO,'post-rename directory fsync')
                return original(path)
            with patch.object(t,'fsync_directory',side_effect=failure):
                with self.assertRaises(t.CommitDurabilityUnknown) as raised:t.commit_pointer(folder,new)
            self.assertEqual(c.read_json(folder/'resume.json'),new)
            evidence=raised.exception.evidence
            self.assertEqual((evidence/'old_pointer.json').read_bytes(),old)
            self.assertEqual(c.file_hash(evidence/'old_pointer.json'),old_hash)
            self.assertTrue((folder/reference['file']).exists());self.assertTrue((folder/new['file']).exists())
            self.assertEqual(torch.load(folder/reference['file'],weights_only=False)['step'],2)
            self.assertEqual(torch.load(folder/new['file'],weights_only=False)['step'],3)
            # No handler may claim this visible rename is confirmed durable.
            self.assertIn('durability_unknown',str(raised.exception))


def profile_crash_worker(out,mode):
    import signal
    out=Path(out);config=cfg(steps=2,interval=1);opts=execution()
    save,link,replace,atomic=torch.save,os.link,os.replace,t.atomic_json
    def crash_save(value,destination,*args,**kwargs):
        name=Path(getattr(destination,'name','')).name
        if mode in {'best_save','last_save'} and name==mode.split('_')[0]+'.pt.stage':
            destination.write(b'process SIGKILL partial stage');destination.flush();os.fsync(destination.fileno())
            os.kill(os.getpid(),signal.SIGKILL)
        return save(value,destination,*args,**kwargs)
    def crash_link(source,destination,*args,**kwargs):
        answer=link(source,destination,*args,**kwargs)
        if mode in {'best_link','last_link'} and Path(destination).name==mode.split('_')[0]+'.pt':
            os.kill(os.getpid(),signal.SIGKILL)
        return answer
    def crash_replace(source,destination):
        answer=replace(source,destination)
        if mode=='pointer_commit' and Path(destination)==out/'resume.json' and c.read_json(destination).get('final'):
            os.kill(os.getpid(),signal.SIGKILL)
        return answer
    def crash_status(path,value):
        answer=atomic(path,value)
        if mode=='status_commit' and Path(path)==out/'status.json' and value.get('status')=='completed':
            os.kill(os.getpid(),signal.SIGKILL)
        return answer
    with patch.object(torch,'save',side_effect=crash_save),patch.object(os,'link',side_effect=crash_link),patch.object(os,'replace',side_effect=crash_replace),patch.object(t,'atomic_json',side_effect=crash_status):
        t.train_layer(out.parent/'train',out.parent/'valid',out,config,0,'cpu',128,execution=opts)
    raise AssertionError('SIGKILL boundary was not reached')


def space_crash_worker(root):
    import signal
    from experiments.predictor.factorial_space import budget_open
    root=Path(root);root.mkdir(exist_ok=True)
    owner=SpaceController(root,policy(root),testing=True,probe=lambda p:(1024**3,100000))
    with owner:
        with operation('checkpoint',[root/'unreconciled.stage']):
            with budget_open(root/'unreconciled.stage','xb') as file:
                file.write(b'x'*8192);file.flush();os.fsync(file.fileno())
                os.kill(os.getpid(),signal.SIGKILL)


class PublicationProcessTests(ExactMixin,unittest.TestCase):
    def test_resource_owner_sigkill_rebuilds_census_not_stale_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';root.mkdir()
            child=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--space-crash-worker',str(root)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),cwd=root,capture_output=True,text=True)
            self.assertEqual(child.returncode,-9,child.stdout+child.stderr)
            stage=root/'unreconciled.stage';checksum=c.file_hash(stage)
            (root/'.space/ledger.json').write_text('{"counts":{"F":0},"reservation":null}\n')
            with SpaceController(root,policy(root),testing=True,probe=lambda p:(1024**3,100000)) as owner:
                self.assertGreaterEqual(owner.counts['F'],8192)
                self.assertEqual(c.file_hash(stage),checksum)
                self.assertTrue(any(v['role']=='F' and str(stage) in v['paths'] for v in owner.classes.values()))

    def test_profile_real_sigkill_boundaries_preserve_products_and_resume_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);train=fixture(c,d,root/'train','train');valid=fixture(c,d,root/'valid','valid')
            config=cfg(steps=2,interval=1);opts=execution()
            t.train_layer(train.folder,valid.folder,root/'reference',config,0,'cpu',128,execution=opts)
            expected=torch.load(root/'reference/last.pt',weights_only=False)
            for mode in ['best_save','best_link','last_save','last_link','pointer_commit','status_commit']:
                with self.subTest(mode=mode):
                    out=root/mode
                    child=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--profile-crash-worker',str(out),mode],
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),cwd=root,capture_output=True,text=True)
                    self.assertEqual(child.returncode,-9,child.stdout+child.stderr)
                    hashes={p:c.file_hash(p) for p in out.glob('exports/*/*') if p.is_file()}
                    products={p:c.file_hash(p) for p in out.glob('*.pt') if p.name in {'best.pt','last.pt'}}
                    result=t.train_layer(train.folder,valid.folder,out,config,0,'cpu',128,execution=opts,resume=True)
                    self.assertEqual(result['status'],'completed')
                    state=torch.load(out/'last.pt',weights_only=False)
                    for field in ['state_dict','optimizer','sampler','rng','sample_order_hash','best_step','best_metric']:
                        self.exact(state[field],expected[field])
                    for path,checksum in {**hashes,**products}.items():self.assertEqual(c.file_hash(path),checksum)
                    self.assertEqual({int(v['step']) for v in state['optimizer']['state'].values()},{2})


if __name__=='__main__':
    if '--profile-crash-worker' in sys.argv:profile_crash_worker(sys.argv[-2],sys.argv[-1])
    elif '--space-crash-worker' in sys.argv:space_crash_worker(sys.argv[-1])
    else:unittest.main()
