"""Canonical CPU evaluator retry: immutable partials and selected kind/domain results."""
import contextlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
import test_predictor_factorial as _fixtures
from test_predictor_execution_opt import cfg,execution,policy
from experiments.predictor import factorial_core as c,factorial_lm as lm,factorial_train as train,factorial as runner
from experiments.predictor.factorial_execution import BlockMetrics
from experiments.predictor.factorial_space import SpaceController,SpacePaused

torch.set_num_threads(1)

def setup(root):
    run=root/'run';run.mkdir();model=_fixtures.HookTests.model(True)
    torch.save(model.state_dict(),root/'lm.pt')
    fp={'model_hash':'opt-fixture-model','tokenizer_hash':'opt-fixture-tokenizer','path':'CPU-fixture-not-production'}
    resource=policy(run);opts=execution(policy_hash=c.digest(resource))
    for corpus,pool,count,offset in [('wikitext','train',128,1),('wikitext','valid',128,1001),('wikitext','eval',2,2001),('c4','eval',2,3001)]:
        folder=root/'pools'/corpus/pool;folder.mkdir(parents=True)
        tokens=torch.tensor([[(offset+i)//(31**j)%31 for j in range(4)] for i in range(count)])
        blocks=[]
        for i,ids in enumerate(tokens):
            nonce=0;content=c.digest([corpus,pool,i,nonce])
            while corpus=='c4' and int(content,16)%10!=0:
                nonce+=1;content=c.digest([corpus,pool,i,nonce])
            blocks.append(dict(pool=pool,corpus=corpus,official_split='train' if pool=='train' else 'validation',
                block_id=f'{corpus}/{pool}/{i}',token_ids_hash=c.tensor_hash(ids),source_cluster=f'{corpus}/{pool}/{i}',
                source_spans=[dict(path='eval-attempt-fixture',row_or_document_id=i,content_hash=content,token_start=0,token_end=4)],dedup_actions=[]))
        torch.save(tokens,folder/'tokens.pt')
        meta=c.versioned(pool=pool,corpus=corpus,seq_len=4,tokenizer_hash=fp['tokenizer_hash'],blocks=blocks,
            tokens_file='tokens.pt',tokens_file_hash=c.file_hash(folder/'tokens.pt'))
        meta['pool_hash']=c.digest(meta);c.atomic_json(folder/'pool.json',meta)
    config=cfg(steps=1,blocks=128,seq=4,interval=1)
    config.update(input_dim=8,output_dim=12,layers=[0,1],matrix='main',checkpoint_kinds=['best','last'],eval_domains=['wikitext','c4'])
    for layer in config['layers']:
        for pool in ['train','valid']:
            lm.collect_layer(model,root/'pools/wikitext'/pool,root/'cache'/pool/f'layer_{layer}',layer,fp,execution=opts)
        train.train_layer(root/'cache/train'/f'layer_{layer}',root/'cache/valid'/f'layer_{layer}',
            run/'checkpoints'/config['config_id']/f'layer_{layer}',config,layer,'cpu',128,execution=opts)
    pools={f'{corpus}/{pool}':c.read_json(root/'pools'/corpus/pool/'pool.json')['pool_hash']
        for corpus,pool in [('wikitext','train'),('wikitext','valid'),('wikitext','eval'),('c4','eval')]}
    c.write_jsonl(run/'configs.jsonl',[dict(config,status='pending',attempt=1)])
    c.atomic_json(run/'run_manifest.json',c.versioned(status='planned',environment={'code_hash':c.code_fingerprint()},
        config_list_hash=c.digest([config]),models={'opt-125m':fp},pool_root=str(root/'pools'),pool_hashes=pools,execution=opts))
    return config


def execute_fixture(root,mode=None,position=1,resume=False,review=None):
    run=root/'run';model=_fixtures.HookTests.model(True);model.load_state_dict(torch.load(root/'lm.pt',weights_only=False))
    owner=SpaceController(run,policy(run),testing=True,probe=lambda path:(1024**3,100000))
    gate=c.versioned(code_hash=c.code_fingerprint(),independent_verification='pass',independent_code_review='pass',
        resource_calibration='pass',models=list(c.MODEL_SPECS),required_free_bytes=1,required_free_inodes=1)
    args=SimpleNamespace(run_dir=str(run),admission='test-only-in-memory',confirm_execute=True,device='cpu',
        microbatch=128,resume=resume,retain_cache=True,resume_review=None,resource_review=None)
    if review is not None:
        args.resource_review=str(root/'eval_review.json');c.atomic_json(args.resource_review,review)
    read=runner.read_json;hashed=runner.file_hash;evaluate=runner.evaluate_config;compare=BlockMetrics.compare
    fresh_calls=0;fired=False;forwards=0
    def measured(self,sparse):
        nonlocal forwards,fired
        value=compare(self,sparse);forwards+=1
        if fresh_calls==position and not fired:
            fired=True
            if mode=='pause':owner.request_stop('injected eval resource pause')
            elif mode=='kill':os.kill(os.getpid(),signal.SIGKILL)
        return value
    def evaluated(*values,**kwargs):
        nonlocal fresh_calls
        if not Path(values[3]).exists():fresh_calls+=1
        return evaluate(*values,**kwargs)
    owner.open(review)
    try:
        with patch.object(runner,'read_json',lambda path:gate if str(path)==args.admission else read(path)),\
             patch.object(runner,'file_hash',lambda path:c.digest(gate) if str(path)==args.admission else hashed(path)),\
             patch.object(runner,'ensure_sources',lambda manifest:None),patch.object(runner,'load_opt',lambda *args:model),\
             patch.object(runner,'evaluate_config',evaluated),patch.object(BlockMetrics,'compare',measured),\
             patch.object(runner,'train_config',side_effect=AssertionError('Completed training must never rerun')):
            result=runner._execute(args)
        counts=owner.census(boundary=True)
        assert not owner._stop.is_set()
        assert counts['S']>0 and counts['M']>0
    finally:owner.close()
    return result,forwards


def hashes(folder):return {str(p):c.file_hash(p) for p in folder.rglob('*') if p.is_file()}

class EvalAttemptTests(unittest.TestCase):
    def test_canonical_pause_and_running_kill_resume_all_kind_domain(self):
        for mode,position in [('pause',1),('pause',2),('pause',3),('pause',4),('kill',1),('kill',2),('kill',3),('kill',4)]:
            with self.subTest(mode=mode,position=position),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);config=setup(root);run=root/'run'
                before=hashes(run/'checkpoints')
                if mode=='kill':
                    child=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--eval-worker',str(root),str(position)],
                        cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True)
                    self.assertEqual(child.returncode,-signal.SIGKILL,child.stdout+child.stderr)
                else:
                    with self.assertRaises(SpacePaused):execute_fixture(root,mode,position)
                partials=[];complete=[]
                for path in (run/'eval').rglob('status.json'):
                    status=c.read_json(path)
                    (complete if status['status']=='completed' else partials).append(path.parent)
                self.assertTrue(partials)
                if mode=='kill':self.assertTrue(any(c.read_json(p/'status.json')['status']=='running' for p in partials))
                preserved={p:sha for folder in partials+complete for p,sha in hashes(folder).items()}
                result,_=execute_fixture(root,resume=True)
                self.assertEqual(result['status'],'completed')
                self.assertEqual(hashes(run/'checkpoints'),before)
                for path,sha in preserved.items():self.assertEqual(c.file_hash(path),sha)
                row=json.loads((run/'configs.jsonl').read_text().splitlines()[0]);self.assertEqual(row['attempt'],1)
                self.assertEqual(c.digest(runner.frozen_config(row)),c.digest(config))
                refs=c.read_json(run/'run_manifest.json')['evaluation_results'][config['config_id']]
                self.assertEqual(set(refs),{'best/wikitext','best/c4','last/wikitext','last/c4'})
                selected_hashes={p:sha for ref in refs.values() for p,sha in hashes(run/ref['path']).items()}
                for ref in refs.values():
                    folder=run/ref['path'];self.assertEqual(c.read_json(folder/'status.json')['identity'],ref['identity'])
                    for name,sha in ref['products'].items():self.assertEqual(c.file_hash(folder/name),sha)
                    lines=[json.loads(line) for line in (folder/'eval_blocks.jsonl').read_text().splitlines()]
                    self.assertEqual(len(lines),6)  # 2 complete blocks x 3 paths, never old partials.
                again,forwards=execute_fixture(root,resume=True)
                self.assertEqual(again['status'],'completed');self.assertEqual(forwards,0)
                self.assertEqual(hashes(run/'checkpoints'),before)
                for path,sha in {**preserved,**selected_hashes}.items():self.assertEqual(c.file_hash(path),sha)
                for layer in config['layers']:
                    state=torch.load(run/'checkpoints'/config['config_id']/f'layer_{layer}'/'last.pt',weights_only=False)
                    self.assertEqual({int(value['step']) for value in state['optimizer']['state'].values()},{1})
                self.assertFalse(torch.cuda.is_initialized())

    def test_correctness_faults_require_bound_independent_review(self):
        import copy
        for mode in ['bank_finite','block_finite','mask','identity']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);config=setup(root);run=root/'run';before=hashes(run/'checkpoints')
                finite=lm.finite;compare=BlockMetrics.compare;predict=lm.CheckpointBank.predict;initialize=lm.CheckpointBank._initialize_cache
                fired=False
                def bank_finite(value,name='tensor'):
                    nonlocal fired
                    if mode=='bank_finite' and name=='cached predictor parameter' and not fired:
                        fired=True;value=value.clone();value.flatten()[0]=float('nan')
                    return finite(value,name)
                def block(self,sparse):
                    nonlocal fired
                    if mode=='block_finite' and not fired:
                        fired=True;sparse=sparse.clone();sparse.flatten()[0]=float('nan')
                    return compare(self,sparse)
                def masked(self,layer,features,source=None):
                    nonlocal fired
                    if mode=='mask' and not fired:
                        fired=True;source='incorrect-feature-source'
                    return predict(self,layer,features,source)
                def initialized(self,*args,**kwargs):
                    nonlocal fired
                    if mode=='identity' and not fired:
                        fired=True;self.config=copy.deepcopy(self.config);self.config['k']=.9
                    return initialize(self,*args,**kwargs)
                with patch.object(lm,'finite',bank_finite),patch.object(BlockMetrics,'compare',block),\
                     patch.object(lm.CheckpointBank,'predict',masked),patch.object(lm.CheckpointBank,'_initialize_cache',initialized):
                    with self.assertRaises(runner.EvaluationReviewRequired):execute_fixture(root)
                self.assertTrue(fired);self.assertEqual(hashes(run/'checkpoints'),before)
                indexes=list((run/'eval').glob('*/jobs/*/*/index.json'));self.assertEqual(len(indexes),1)
                index=c.read_json(indexes[0]);record=index['attempts'][-1];fault=record['fault']
                self.assertTrue(fault['requires_review']);self.assertTrue(any(item['type']=='ValueError' for item in fault['chain']))
                if mode=='bank_finite':self.assertFalse((run/record['path']).exists())
                preserved=hashes(run/record['path']) if (run/record['path']).exists() else {}
                with self.assertRaises((runner.EvaluationReviewRequired,RuntimeError)):execute_fixture(root,resume=True)
                self.assertEqual(len(c.read_json(indexes[0])['attempts']),1)
                review=dict(verdict='pass',reviewer='unit-test-only-independent-review',
                    code_hash=fault['code_hash'],execution_hash=fault['execution_hash'],policy_hash=fault['policy_hash'],
                    config_hash=fault['config_hash'],eval_fault_hashes=[c.digest(fault)])
                wrong=dict(review,eval_fault_hashes=['wrong'])
                with self.assertRaises((runner.EvaluationReviewRequired,RuntimeError)):execute_fixture(root,resume=True,review=wrong)
                result,_=execute_fixture(root,resume=True,review=review)
                self.assertEqual(result['status'],'completed');self.assertEqual(hashes(run/'checkpoints'),before)
                for path,sha in preserved.items():self.assertEqual(c.file_hash(path),sha)
                restored=c.read_json(indexes[0]);self.assertEqual(restored['attempts'][0]['fault'],fault)
                self.assertEqual(len(restored['attempts']),2)
                self.assertEqual(json.loads((run/'configs.jsonl').read_text().splitlines()[0])['attempt'],1)

    def test_eval_oom_uses_only_two_persistent_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config=setup(root);run=root/'run';before=hashes(run/'checkpoints')
            for attempt in range(3):
                with patch.object(lm.CheckpointBank,'_initialize_cache',side_effect=torch.OutOfMemoryError('injected actual OOM class')):
                    execute_fixture(root,resume=attempt>0)
                index=c.read_json(run/'eval'/config['config_id']/'jobs/best/wikitext/index.json')
                self.assertEqual(len(index['attempts']),attempt+1)
                self.assertEqual(index['attempts'][-1]['fault']['category'],'oom')
            with self.assertRaises(runner.EvaluationReviewRequired):execute_fixture(root,resume=True)
            self.assertEqual(len(c.read_json(run/'eval'/config['config_id']/'jobs/best/wikitext/index.json')['attempts']),3)
            self.assertEqual(hashes(run/'checkpoints'),before)
            self.assertEqual(json.loads((run/'configs.jsonl').read_text().splitlines()[0])['attempt'],1)

    def test_completed_eval_metadata_is_M_and_identity_corruption_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config=setup(root);run=root/'run'
            execute_fixture(root)
            refs=c.read_json(run/'run_manifest.json')['evaluation_results'][config['config_id']]
            with SpaceController(run,policy(run),testing=True,probe=lambda path:(1024**3,100000)) as owner:
                counts=owner.census(boundary=True)
                self.assertGreater(counts['S'],0);self.assertGreater(counts['M'],0)
                for reference in refs.values():
                    for name in reference['products']:
                        value=(run/reference['path']/name).stat();entry=owner.classes[f'{value.st_dev}/{value.st_ino}']
                        self.assertEqual(entry['role'],'M')
            folder=run/next(iter(refs.values()))['path'];status_path=folder/'status.json'
            status=c.read_json(status_path);status['identity']['checkpoint_kind']='wrong-kind'
            c.atomic_json(status_path,status)
            with self.assertRaises(ValueError):SpaceController(run,policy(run),testing=True,probe=lambda path:(1024**3,100000)).open()

if __name__=='__main__':
    if '--eval-worker' in sys.argv:execute_fixture(Path(sys.argv[-2]),'kill',int(sys.argv[-1]),resume=False)
    else:unittest.main()
