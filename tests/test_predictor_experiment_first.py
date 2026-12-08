"""Lightweight scheduling preserves scientific checks and fails closed on errors."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from experiments.predictor import factorial as runner, factorial_core as c, factorial_train as train
from experiments.predictor import factorial_execution as execution
import test_predictor_eval_attempts as fixtures
from test_predictor_execution_opt import cfg, fixture
from experiments.predictor import factorial_data as data


def options():
    return dict(execution_profile_id=execution.EXPERIMENT_PROFILE,cache_backend='mmap',bank_backend='device',
        microbatch=128,native_cache_dtype='float16',targets_reuse=True,block_metrics_reuse=True,
        disk_floor_bytes=100*1024**3,train_workspace_bound_bytes=1024**2,eval_workspace_bound_bytes=1024**2)


def setup(root):
    with patch.object(fixtures,'execution',lambda **kwargs:options()):
        config=fixtures.setup(root)
    manifest=c.read_json(root/'run/run_manifest.json')
    evidence=root/'lm.pt'
    report=c.versioned(code_hash=c.code_fingerprint(),execution_hash=c.digest(manifest['execution']),
        config_ids=[config['config_id']],expected_seconds=1,peak_additional_bytes=1,required_free_inodes=1,
        evidence=[dict(path=str(evidence),sha256=c.file_hash(evidence))],diagnostic_only=True)
    c.atomic_json(root/'budget.json',report)
    return config


def run(root,resume=False,inject=None):
    model=fixtures._fixtures.HookTests.model(True)
    model.load_state_dict(torch.load(root/'lm.pt',weights_only=False))
    args=SimpleNamespace(run_dir=str(root/'run'),admission=None,budget_report=str(root/'budget.json'),
        confirm_execute=True,device='cpu',microbatch=128,resume=resume,retain_cache=True,
        resume_review=None,resource_review=None,config_ids=None)
    original=runner.evaluate_config
    def evaluate(*args,**kwargs):
        if inject:inject(*args,**kwargs)
        return original(*args,**kwargs)
    with patch.object(runner,'ensure_sources',lambda manifest:None),patch.object(runner,'load_opt',lambda *args:model),\
         patch.object(runner,'evaluate_config',evaluate),\
         patch.object(runner,'train_config',side_effect=AssertionError('Completed training must not rerun')):
        return runner._execute(args)


class ExperimentFirstTests(unittest.TestCase):
    def test_batch_selection_keeps_full_matrix_and_rejects_bad_ids(self):
        rows=c.matrix(True)
        ids=[r['config_id'] for r in rows if (r['model'],r['corpus'],r['n_blocks'],r['seed'],r['k'])==('opt-125m','wikitext',256,0,.3)]
        selected=runner.select_configs(rows,ids)
        self.assertEqual(len(selected),4);self.assertEqual(len(rows),480)
        self.assertTrue(all(r['status']=='pending' for r in rows))
        for bad in ([ids[0],ids[0]],['missing']):
            with self.assertRaises(ValueError):runner.select_configs(rows,bad)

    def test_profile_does_not_disable_formal_budget_assertions(self):
        self.assertTrue(execution.enabled(options()))
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as tmp:
            root=Path(tmp)
            td=fixture(c,data,root/'train','train');vd=fixture(c,data,root/'valid','valid')
            config=cfg();config.pop('diagnostic')
            with self.assertRaises(ValueError):
                train.train_layer(td.folder,vd.folder,root/'predictor',config,0,'cpu',128,execution=options())
            self.assertFalse((root/'predictor/last.pt').exists())
        bad=options();bad['microbatch']=64
        with self.assertRaises(ValueError):execution.enabled(bad)

    def test_resource_guard_keeps_next_write_and_floor(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as tmp:
            floor=options()['disk_floor_bytes']
            with patch.object(execution.shutil,'disk_usage',return_value=SimpleNamespace(free=floor+9)):
                with self.assertRaises(execution.ResourceStop):execution.check_resources(options(),Path(tmp),10)
            with patch.object(execution.shutil,'disk_usage',return_value=SimpleNamespace(free=floor+10)):
                execution.check_resources(options(),Path(tmp),10)

    def test_completed_revalidation_failure_cannot_resume(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as tmp:
            root=Path(tmp);setup(root);result=run(root)
            self.assertEqual(result['status'],'completed')
            before=fixtures.hashes(root/'run/checkpoints');eval_before=fixtures.hashes(root/'run/eval')
            def fail(*args,**kwargs):raise ValueError('Non-finite cached predictor parameter')
            with self.assertRaises(ValueError):run(root,resume=True,inject=fail)
            self.assertEqual(c.read_json(root/'run/run_manifest.json')['status'],'failed')
            with self.assertRaises(ValueError):run(root,resume=True)
            self.assertEqual(before,fixtures.hashes(root/'run/checkpoints'))
            # Completed scientific products remain unchanged, even if an operational index changed.
            after=fixtures.hashes(root/'run/eval')
            for path,sha in eval_before.items():
                if not path.endswith('index.json'):self.assertEqual(after[path],sha)

    def test_interrupted_eval_uses_new_attempt_and_preserves_partial(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as tmp:
            root=Path(tmp);setup(root)
            compare=execution.BlockMetrics.compare
            def stop_inside_evaluator(self,sparse):
                compare(self,sparse)
                raise KeyboardInterrupt('normal interruption inside evaluator')
            with patch.object(execution.BlockMetrics,'compare',stop_inside_evaluator):
                with self.assertRaises(KeyboardInterrupt):run(root)
            indexes=list((root/'run/eval').glob('*/jobs/*/*/index.json'))
            self.assertEqual(len(indexes),1)
            prior=c.read_json(indexes[0]);attempt=prior['attempts'][0]['id']
            result=run(root,resume=True)
            self.assertEqual(result['status'],'completed')
            index=c.read_json(indexes[0]);self.assertEqual(index['attempts'][0]['id'],attempt)
            self.assertEqual(len(index['attempts']),2)
            self.assertNotEqual(index['selected'],attempt)

    def test_normal_training_resume_is_exact_under_new_profile(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as tmp:
            root=Path(tmp);td=fixture(c,data,root/'train','train');vd=fixture(c,data,root/'valid','valid')
            config=cfg(steps=6,interval=2)
            for name,stop,resume in [('full',None,False),('resumed',3,False),('resumed',None,True)]:
                train.train_layer(td.folder,vd.folder,root/name,config,0,'cpu',128,
                    execution=options(),stop_after=stop,resume=resume)
            a=torch.load(root/'full/last.pt',weights_only=False);b=torch.load(root/'resumed/last.pt',weights_only=False)
            for key in ('state_dict','optimizer','sampler','rng','sample_order_hash','best_step','best_metric'):
                self.assertTrue(train.checkpoint_equal(a[key],b[key]),key)

    def test_pruning_protects_started_jobs_outside_batch(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as tmp:
            root=Path(tmp);rows=c.matrix(True);selected=[rows[0]];other=rows[1]
            folder=runner.predictor_path(root,selected[0])/'layer_0';folder.mkdir(parents=True)
            (folder/'last.pt').write_bytes(b'test-only-payload')
            c.atomic_json(folder/'status.json',c.versioned(status='completed',products={'last.pt':c.file_hash(folder/'last.pt')}))
            self.assertEqual(runner.cache_prune_references(root,rows,selected,0),[folder])
            interrupted=runner.predictor_path(root,other)/'layer_0';interrupted.mkdir(parents=True)
            c.atomic_json(interrupted/'status.json',c.versioned(status='interrupted'))
            self.assertIsNone(runner.cache_prune_references(root,rows,selected,0))

    def test_oom_stops_without_an_automatic_retry(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as tmp:
            root=Path(tmp);setup(root)
            def oom(*args,**kwargs):raise torch.OutOfMemoryError('diagnostic injection')
            with self.assertRaises(torch.OutOfMemoryError):run(root,inject=oom)
            self.assertEqual(c.read_json(root/'run/run_manifest.json')['status'],'oom')
            with self.assertRaises(ValueError):run(root,resume=True)
            index=c.read_json(next((root/'run/eval').glob('*/jobs/*/*/index.json')))
            self.assertEqual(len(index['attempts']),1)


if __name__=='__main__':unittest.main()
