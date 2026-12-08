"""Resource admission tests; no model loading or GPU work."""
import json
import io
from pathlib import Path
import sys
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import resource_queue as rq


def task(name, **updates):
    value = {
        "id": name, "command": [sys.executable, "-c", "pass"],
        "outputs": [name], "resources": {"ram_mb": 128, "gpu_mb": 0, "cpu_threads": 1},
    }
    value.update(updates)
    return value


class PlanTests(unittest.TestCase):
    def load(self, tasks, settings=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            path.write_text(json.dumps({"tasks": tasks, "settings": settings or {}}))
            return rq.load_plan(path)

    def test_accepts_independent_tasks(self):
        tasks, settings = self.load([task("a"), task("b")])
        self.assertEqual(len(tasks), 2)

    def test_duplicate_ids(self):
        with self.assertRaises(ValueError):
            self.load([task("a"), task("a")])

    def test_missing_dependency(self):
        with self.assertRaises(ValueError):
            self.load([task("a", depends_on=["missing"])])

    def test_cycle(self):
        with self.assertRaises(ValueError):
            self.load([task("a", depends_on=["b"]), task("b", depends_on=["a"])])

    def test_nested_output_conflict(self):
        with self.assertRaises(ValueError):
            self.load([task("a", outputs=["shared"]), task("b", outputs=["shared/nested"])])

    def test_negative_resource(self):
        with self.assertRaises(ValueError):
            self.load([task("a", resources={"ram_mb": -1, "gpu_mb": 0, "cpu_threads": 1})])

    def test_argv_not_shell_string(self):
        with self.assertRaises(ValueError):
            self.load([task("a", command="echo hello")])

    def test_unknown_memory_is_explicit(self):
        tasks, _ = self.load([task("a", resources={"ram_mb": None, "gpu_mb": 0, "cpu_threads": 1})])
        self.assertEqual(len(tasks), 1)


class ReservationTests(unittest.TestCase):
    def test_unloaded_job_reserves_full_peak(self):
        self.assertEqual(rq.reservation_available(20000, [(7000, 0)], 4000), 9000)

    def test_actual_usage_not_subtracted_twice(self):
        # MemAvailable already includes this job's 5000 MB resident footprint.
        self.assertEqual(rq.reservation_available(15000, [(7000, 5000)], 4000), 9000)

    def test_overestimate_correction_not_negative_credit(self):
        self.assertEqual(rq.reservation_available(10000, [(4000, 6000)], 1000), 9000)

    def test_multiple_starting_jobs(self):
        self.assertEqual(rq.reservation_available(20000, [(7000, 1000), (7000, 0)], 4000), 3000)


class PressureTests(unittest.TestCase):
    def test_defaults_do_not_impose_two_worker_limit(self):
        settings = rq.Settings()
        self.assertIsNone(settings.max_parallel)
        self.assertEqual(settings.sample_seconds, 10)
        self.assertEqual(settings.cooldown_seconds, 300)
        self.assertEqual(settings.emergency_samples, 2)

    def test_low_ram_alone_is_not_emergency(self):
        sample = rq.Sample(100, ram_total_mb=32000)
        self.assertEqual(rq.classify_pressure(sample, None, rq.Settings()), "pressure")

    def test_emergency_requires_low_memory_and_pressure(self):
        sample = rq.Sample(100, ram_total_mb=32000, psi_some=20)
        self.assertEqual(rq.classify_pressure(sample, None, rq.Settings()), "emergency")

    def test_normal_sample(self):
        self.assertEqual(rq.classify_pressure(rq.Sample(20000), None, rq.Settings()), "normal")


class AdaptiveTests(unittest.TestCase):
    def make_queue(self, root, count=3, **settings):
        tasks = [rq.Task(str(i), [sys.executable, "-c", "pass"], root,
            [root / str(i)], rq.Resources(ram_mb=128, gpu_mb=0), resource_class="same") for i in range(count)]
        queue = rq.Queue(tasks, rq.Settings(cpu_threads=8, **settings), root / "run")
        queue.events = io.StringIO()
        return queue

    def test_running_padding_does_not_retroactively_fail_capacity(self):
        q = self.make_queue(Path("/tmp"), count=1, ram_headroom_mb=4000)
        t = replace(q.tasks[0], resources=rq.Resources(ram_mb=10000))
        q.tasks = [t]
        q.running[t.id] = rq.Running(t, SimpleNamespace(pid=1), None, 0)
        q.observe(t, "ram_mb", 11000)
        q.check_capacity(rq.Sample(5000, ram_total_mb=16000))
        self.assertEqual(q.estimate(t, "ram_mb"), 13200)

    def test_estimates_share_only_within_class_and_never_shrink(self):
        q = self.make_queue(Path("/tmp"))
        q.observe(q.tasks[0], "ram_mb", 200)
        self.assertEqual(q.estimate(q.tasks[1], "ram_mb"), 240)
        q.observe(q.tasks[0], "ram_mb", 100)
        self.assertEqual(q.estimate(q.tasks[1], "ram_mb"), 240)
        other = replace(q.tasks[2], resource_class="different")
        self.assertEqual(q.estimate(other, "ram_mb"), 128)

    def simulate(self, queue, samples):
        step, clock = [0], [0]
        def sample():
            value = samples[step[0]]
            step[0] += 1
            if isinstance(value, Exception):
                raise value
            return value
        def reap():
            if step[0] == len(samples):
                queue.done.update(t.id for t in queue.tasks)
                queue.running.clear()
        def start(t):
            pid = 100 + int(t.id)
            queue.running[t.id] = rq.Running(t, SimpleNamespace(pid=pid), None, clock[0] + int(t.id) / 10)
            queue.event("started", task=t.id)
        def terminate(ids=None):
            for tid in list(queue.running) if ids is None else ids:
                queue.running.pop(tid)
                queue.event("terminated", task=tid)
        def sleep(seconds):
            clock[0] += seconds
        queue.sampler = sample
        with patch.object(queue, "_reap", reap), patch.object(queue, "_start", start), \
             patch.object(queue, "_terminate", terminate), patch.object(rq.time, "monotonic", lambda: clock[0]), \
             patch.object(rq.time, "sleep", sleep):
            code = queue._loop()
        events = [json.loads(line) for line in queue.events.getvalue().splitlines()]
        return code, events

    def test_pressure_reduces_then_recovers_without_probe_work(self):
        with tempfile.TemporaryDirectory() as directory:
            q = self.make_queue(Path(directory), recovery_seconds=20, cooldown_seconds=40)
            normal = rq.Sample(20000, ram_total_mb=32000)
            pressure = rq.Sample(20000, ram_total_mb=32000, io_some=20)
            code, events = self.simulate(q, [normal, pressure, pressure, pressure] + [normal] * 5)
        self.assertEqual(code, 0)
        self.assertEqual(len([e for e in events if e["event"] == "started"]), 3)
        changes = [e for e in events if e["event"] == "parallel_adjusted"]
        self.assertEqual(changes[0]["new"], 2)
        self.assertIsNone(changes[-1]["new"])
        self.assertTrue(any(e["event"] == "dispatch_resumed" for e in events))

    def test_monitor_failure_pauses_but_does_not_kill_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            q = self.make_queue(Path(directory), recovery_seconds=20)
            normal = rq.Sample(20000)
            _, events = self.simulate(q, [normal] + [RuntimeError("missing telemetry")] * 3 + [normal] * 4)
        errors = [e for e in events if e["event"] == "monitor_error"]
        self.assertEqual([e["alarm"] for e in errors], [False, False, True])
        self.assertFalse(any(e["event"] == "terminated" for e in events))

    def test_emergency_terminates_only_latest_task(self):
        with tempfile.TemporaryDirectory() as directory:
            q = self.make_queue(Path(directory))
            normal = rq.Sample(20000, ram_total_mb=32000)
            emergency = rq.Sample(100, ram_total_mb=32000, psi_some=20)
            code, events = self.simulate(q, [normal, emergency, emergency])
        self.assertEqual(code, 1)
        self.assertEqual([e["task"] for e in events if e["event"] == "terminated"], ["2"])

    def test_unknown_class_waits_for_complete_observation(self):
        q = self.make_queue(Path("/tmp"))
        unknown = replace(q.tasks[0], resources=rq.Resources(ram_mb=None))
        q.tasks[0] = unknown
        q.running[unknown.id] = rq.Running(unknown, SimpleNamespace(pid=1), None, 0)
        q.observe(unknown, "ram_mb", 200)
        self.assertEqual(q.waiting_reason(q.tasks[1], rq.Sample(20000)), "unknown_peak_singleton")
        q.done.add(unknown.id)
        q.running.clear()
        self.assertTrue(q.can_start(q.tasks[1], rq.Sample(20000)))

    def test_ready_exclusive_gpu_task_prevents_backfill_starvation(self):
        with tempfile.TemporaryDirectory() as directory:
            q = self.make_queue(Path(directory))
            q.tasks = [replace(t, resources=replace(t.resources, gpu=True, gpu_mb=100,
                gpu_exclusive=t.id == "1")) for t in q.tasks]
            q.sampler = lambda: rq.Sample(20000, gpu_free_mb=24000, gpu_total_mb=24000)
            active_at_start = []
            def start(t):
                active_at_start.append((t.id, list(q.running)))
                q.running[t.id] = rq.Running(t, SimpleNamespace(pid=100 + int(t.id)), None, 0)
            def reap():
                for tid in list(q.running):
                    q.running.pop(tid)
                    q.done.add(tid)
            with patch.object(q, "_start", start), patch.object(q, "_reap", reap), patch.object(rq.time, "sleep"):
                self.assertEqual(q._loop(), 0)
            self.assertEqual(active_at_start, [("0", []), ("1", []), ("2", [])])

    def test_high_gpu_and_cpu_activity_is_not_pressure(self):
        sample = rq.Sample(20000, gpu_free_mb=20000, gpu_total_mb=24000,
                           gpu_utilization=100, cpu_some=99)
        self.assertEqual(rq.classify_pressure(sample, None, rq.Settings()), "normal")

    def test_disk_accounts_all_pending_then_releases_completed_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            q = self.make_queue(Path(directory), disk_headroom_mb=1)
            q.tasks = [replace(t, resources=replace(t.resources, disk_mb=100)) for t in q.tasks]
            with patch.object(rq.shutil, "disk_usage", return_value=SimpleNamespace(free=250 * 1024**2)):
                with self.assertRaises(RuntimeError):
                    q.check_disk()
                q.done.add("0")
                q.check_disk()


class ExecutionTests(unittest.TestCase):
    def run_queue(self, root, records, **settings):
        plan = root / "plan.json"
        plan.write_text(json.dumps({"tasks": records, "settings": {
            "sample_seconds": 0.02, "ram_headroom_mb": 100, **settings}}))
        tasks, options = rq.load_plan(plan)
        queue = rq.Queue(tasks, options, root / "run", sampler=lambda: rq.Sample(100000))
        code = queue.run()
        events = [json.loads(line) for line in (root / "run/events.jsonl").read_text().splitlines()]
        return code, events

    def output_task(self, name, **kwargs):
        return task(name, command=[sys.executable, "-c",
            f"import pathlib,time; time.sleep(.08); pathlib.Path({name!r}).write_text('ok')"], **kwargs)

    def test_budget_fills_and_dependency_waits(self):
        with tempfile.TemporaryDirectory() as directory:
            code, events = self.run_queue(Path(directory), [self.output_task("a"),
                self.output_task("b"), self.output_task("c", depends_on=["a", "b"])])
        starts = [e["task"] for e in events if e["event"] == "started"]
        self.assertEqual(code, 0)
        self.assertEqual(starts, ["a", "b", "c"])
        relevant = [e for e in events if e["event"] in {"started", "finished"}]
        self.assertEqual([e["event"] for e in relevant[:2]], ["started", "started"])
        self.assertEqual(relevant[-2]["task"], "c")

    def test_nonzero_stops_dispatch_and_does_not_release_downstream(self):
        with tempfile.TemporaryDirectory() as directory:
            code, events = self.run_queue(Path(directory), [task("fail", command=[sys.executable, "-c", "raise SystemExit(3)"]),
                self.output_task("downstream", depends_on=["fail"]), self.output_task("pending")], max_parallel=1)
        self.assertEqual(code, 1)
        self.assertEqual([e["task"] for e in events if e["event"] == "started"], ["fail"])

    def test_missing_output_is_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            code, _ = self.run_queue(Path(directory), [task("missing")])
        self.assertEqual(code, 1)

    def test_refuses_existing_run_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_queue(root, [self.output_task("a")])
            with self.assertRaises(FileExistsError):
                rq.Queue([], rq.Settings(), root / "run").run()


if __name__ == "__main__":
    unittest.main()
