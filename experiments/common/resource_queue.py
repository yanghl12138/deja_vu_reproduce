"""Small Linux/single-GPU experiment queue; no resume, retries, or shell commands.

Plans use argv lists and explicit, initially absent output paths. Resource amounts
are MiB. Relative cwd/output paths are resolved against the plan directory.
Run: python resource_queue.py --plan plan.json --run-dir new-run-directory
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Resources:
    ram_mb: float | None = None
    gpu_mb: float | None = None
    gpu: bool = False
    gpu_exclusive: bool = False
    cpu_threads: int = 1
    disk_mb: float = 0
    estimate_source: str = "unspecified"
    io_heavy: bool = False

    @property
    def unknown(self) -> bool:
        return self.ram_mb is None or (self.gpu and self.gpu_mb is None)


@dataclass(frozen=True)
class Task:
    id: str
    command: list[str]
    cwd: Path
    outputs: list[Path]
    resources: Resources
    depends_on: list[str] = field(default_factory=list)
    resource_class: str = ""


@dataclass
class Settings:
    sample_seconds: float = 10
    cooldown_seconds: float = 300
    recovery_seconds: float = 60
    summary_seconds: float = 60
    max_parallel: int | None = None
    ram_headroom_mb: float | None = None
    gpu_headroom_mb: float | None = None
    cpu_threads: int | None = None
    disk_headroom_mb: float = 1024
    psi_some_limit: float = 10
    psi_full_limit: float = 1
    emergency_samples: int = 2
    pressure_samples: int = 3


@dataclass
class Sample:
    ram_available_mb: float
    gpu_free_mb: float = 0
    gpu_total_mb: float = 0
    psi_some: float = 0
    psi_full: float = 0
    swap_in_pages: int = 0
    swap_out_pages: int = 0
    # Memory aggregated by process group (the spawned task leader's pid).
    process_ram_mb: dict[int, float] = field(default_factory=dict)
    process_gpu_mb: dict[int, float] = field(default_factory=dict)
    ram_total_mb: float = 0
    io_some: float = 0
    io_full: float = 0
    cpu_some: float = 0
    gpu_utilization: float = 0


def reservation_available(available: float, estimated_actual_pairs, headroom: float = 0) -> float:
    """Actual free memory already excludes usage: reserve only unconsumed estimates."""
    return available - headroom - sum(max(estimate - actual, 0)
                                      for estimate, actual in estimated_actual_pairs)


def headroom(sample: Sample, settings: Settings) -> tuple[float, float]:
    ram = settings.ram_headroom_mb
    gpu = settings.gpu_headroom_mb
    return (max(4096, .10 * sample.ram_total_mb) if ram is None else ram,
            max(1024, .05 * sample.gpu_total_mb) if gpu is None else gpu)


def classify_pressure(sample: Sample, previous: Sample | None, settings: Settings) -> str:
    swapping = previous is not None and (
        sample.swap_in_pages > previous.swap_in_pages or
        sample.swap_out_pages > previous.swap_out_pages)
    memory_pressure = (sample.psi_some >= settings.psi_some_limit or
                       sample.psi_full >= settings.psi_full_limit or swapping)
    if sample.ram_available_mb < .03 * sample.ram_total_mb and memory_pressure:
        return "emergency"
    ram, gpu = headroom(sample, settings)
    if (memory_pressure or sample.io_some >= settings.psi_some_limit or
            sample.io_full >= settings.psi_full_limit or sample.ram_available_mb < ram or
            (sample.gpu_total_mb > 0 and sample.gpu_free_mb < gpu)):
        return "pressure"
    return "normal"


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")


def load_plan(path: str | Path) -> tuple[list[Task], Settings]:
    path = Path(path).resolve()
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or set(raw) - {"tasks", "settings"}:
        raise ValueError("plan requires tasks and optional settings")
    settings = Settings(**raw.get("settings", {}))
    optional = {"max_parallel", "ram_headroom_mb", "gpu_headroom_mb", "cpu_threads"}
    integers = {"max_parallel", "emergency_samples", "pressure_samples", "cpu_threads"}
    for name, value in vars(settings).items():
        if value is None and name in optional:
            continue
        _number(value, name, positive=name in integers | {"sample_seconds", "summary_seconds", "psi_some_limit", "psi_full_limit"})
        if name in integers and not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    records = raw.get("tasks")
    if not isinstance(records, list) or not records:
        raise ValueError("tasks must be a nonempty list")
    tasks, ids, outputs = [], set(), []
    for item in records:
        if not isinstance(item, dict) or set(item) - {"id", "command", "cwd", "outputs", "resources", "depends_on", "resource_class"}:
            raise ValueError("invalid task fields")
        task_id = item.get("id")
        if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", task_id) or task_id in ids:
            raise ValueError("task ids must be unique safe filenames")
        ids.add(task_id)
        command = item.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(v, str) and v and "\0" not in v for v in command):
            raise ValueError(f"{task_id}: command must be a nonempty argv list")
        resources = Resources(**item.get("resources", {}))
        for name in ("ram_mb", "gpu_mb"):
            value = getattr(resources, name)
            if value is not None:
                _number(value, name)
        _number(resources.disk_mb, "disk_mb")
        if not isinstance(resources.estimate_source, str) or not isinstance(resources.io_heavy, bool):
            raise ValueError("estimate_source must be text and io_heavy a boolean")
        if not isinstance(resources.gpu, bool) or not isinstance(resources.gpu_exclusive, bool):
            raise ValueError("gpu and gpu_exclusive must be booleans")
        if resources.gpu_exclusive and not resources.gpu:
            raise ValueError("gpu_exclusive requires gpu=true")
        if not isinstance(resources.cpu_threads, int) or isinstance(resources.cpu_threads, bool) or resources.cpu_threads < 1:
            raise ValueError("cpu_threads must be a positive integer")
        paths = item.get("outputs")
        if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p for p in paths):
            raise ValueError(f"{task_id}: declare at least one output path")
        paths = [(path.parent / p).resolve() for p in paths]
        for output in paths:
            if output.exists() or output.is_symlink():
                raise ValueError(f"output already exists: {output}")
            if any(output == other or output in other.parents or other in output.parents for other in outputs):
                raise ValueError(f"overlapping outputs: {output}")
            outputs.append(output)
        cwd = (path.parent / item.get("cwd", ".")).resolve()
        if not cwd.is_dir():
            raise ValueError(f"cwd does not exist: {cwd}")
        deps = item.get("depends_on", [])
        if not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
            raise ValueError("depends_on must be a list of task ids")
        resource_class = item.get("resource_class", task_id)
        if not isinstance(resource_class, str) or not resource_class:
            raise ValueError("resource_class must be nonempty text")
        tasks.append(Task(task_id, command, cwd, paths, resources, deps, resource_class))
    done = set()
    while len(done) < len(tasks):
        ready = {t.id for t in tasks if t.id not in done and set(t.depends_on) <= done}
        if not ready:
            raise ValueError("missing dependency or dependency cycle")
        done.update(ready)
    return tasks, settings


def _proc_groups() -> tuple[dict[int, int], dict[int, float]]:
    groups, memory = {}, {}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
            if stat[0] == 'Z':
                continue
            group = int(stat[2])
            rss = int(stat[21]) * os.sysconf('SC_PAGE_SIZE') / 1024**2
            groups[int(entry.name)] = group
            memory[group] = memory.get(group, 0) + rss
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return groups, memory


def sample_system(gpu: bool = True) -> Sample:
    info = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
    def psi(kind):
        return {line.split()[0]: float(line.split()[1].split('=')[1])
                for line in Path(f'/proc/pressure/{kind}').read_text().splitlines()}
    memory_psi, io_psi, cpu_psi = psi('memory'), psi('io'), psi('cpu')
    vm = dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())
    groups, memory = _proc_groups()
    result = Sample(info['MemAvailable'] / 1024, psi_some=memory_psi['some'], psi_full=memory_psi['full'],
                    ram_total_mb=info['MemTotal'] / 1024, io_some=io_psi['some'], io_full=io_psi['full'],
                    cpu_some=cpu_psi['some'], swap_in_pages=int(vm['pswpin']),
                    swap_out_pages=int(vm['pswpout']), process_ram_mb=memory)
    if gpu:
        def query(option):
            return subprocess.check_output(['nvidia-smi', option, '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
        rows = query('--query-gpu=memory.free,memory.total,utilization.gpu').splitlines()
        if len(rows) != 1:
            raise RuntimeError('resource_queue supports exactly one physical GPU')
        result.gpu_free_mb, result.gpu_total_mb, result.gpu_utilization = map(float, rows[0].split(','))
        for row in query('--query-compute-apps=pid,used_gpu_memory').splitlines():
            pid, used = row.split(',')
            group = groups.get(int(pid.strip()))
            if group is not None:
                result.process_gpu_mb[group] = result.process_gpu_mb.get(group, 0) + float(used)
    return result


@dataclass
class Running:
    task: Task
    process: subprocess.Popen
    log: object
    started: float


class Queue:
    def __init__(self, tasks: list[Task], settings: Settings, run_dir: str | Path,
                 sampler: Callable[[], Sample] | None = None):
        self.tasks, self.settings = tasks, settings
        self.run_dir = Path(run_dir).resolve()
        self.sampler = sampler or (lambda: sample_system(any(t.resources.gpu for t in tasks)))
        self.running: dict[str, Running] = {}
        self.done: set[str] = set()
        self.failed = False
        self.stop_signal = None
        self.events = None
        self.observed: dict[str, dict[str, float]] = {}
        self.class_caps: dict[str, int] = {}
        self.cpu_budget = settings.cpu_threads or max(1, len(os.sched_getaffinity(0)) - 2)
        self.last_wait: dict[str, str] = {}

    def event(self, kind, **fields):
        self.events.write(json.dumps(dict(time=time.time(), event=kind, **fields)) + '\n')
        self.events.flush()

    def estimate(self, task, resource):
        declared = getattr(task.resources, resource)
        measured = self.observed.get(task.resource_class, {}).get(resource)
        if declared is None:
            # An unknown class is calibrated only by a whole successful formal task.
            return measured if any(t.id in self.done and t.resource_class == task.resource_class for t in self.tasks) else None
        return max(declared, measured or 0)

    def observe(self, task, resource, peak):
        values = self.observed.setdefault(task.resource_class, {})
        if peak * 1.2 > values.get(resource, 0):
            old = values.get(resource)
            values[resource] = peak * 1.2
            self.event('estimate_updated', resource_class=task.resource_class, resource=resource,
                       old=old, new=values[resource], reason='observed_peak_plus_20_percent')

    def waiting_reason(self, task: Task, sample: Sample) -> str:
        r, s = task.resources, self.settings
        active = list(self.running.values())
        if not set(task.depends_on) <= self.done:
            return 'dependencies'
        if s.max_parallel is not None and len(active) >= s.max_parallel:
            return 'parallel_limit'
        cap = self.class_caps.get(task.resource_class)
        if cap is not None and sum(v.task.resource_class == task.resource_class for v in active) >= cap:
            return 'pressure_class_limit'
        def unknown(t):
            return self.estimate(t, 'ram_mb') is None or (t.resources.gpu and self.estimate(t, 'gpu_mb') is None)
        if active and (unknown(task) or any(unknown(v.task) for v in active)):
            return 'unknown_peak_singleton'
        if sum(v.task.resources.cpu_threads for v in active) + r.cpu_threads > self.cpu_budget:
            return 'cpu_budget'
        ram_floor, gpu_floor = headroom(sample, s)
        ram = reservation_available(sample.ram_available_mb, [
            (self.estimate(v.task, 'ram_mb') or 0, sample.process_ram_mb.get(v.process.pid, 0)) for v in active], ram_floor)
        if ram < (self.estimate(task, 'ram_mb') or 0):
            return 'ram_budget'
        gpu_active = [v for v in active if v.task.resources.gpu]
        if r.gpu:
            if gpu_active and (r.gpu_exclusive or any(v.task.resources.gpu_exclusive for v in gpu_active)):
                return 'gpu_exclusive'
            if r.gpu_exclusive and sample.gpu_total_mb - sample.gpu_free_mb > 128:
                return 'external_gpu_allocation'
            free = reservation_available(sample.gpu_free_mb, [
                (self.estimate(v.task, 'gpu_mb') or 0, sample.process_gpu_mb.get(v.process.pid, 0)) for v in gpu_active], gpu_floor)
            if free < (self.estimate(task, 'gpu_mb') or 0):
                return 'vram_budget'
        return ''

    def can_start(self, task: Task, sample: Sample) -> bool:
        return not self.waiting_reason(task, sample)

    def check_capacity(self, sample):
        ram_floor, gpu_floor = headroom(sample, self.settings)
        for task in self.tasks:
            if task.id in self.done or task.id in self.running:
                continue
            if task.resources.cpu_threads > self.cpu_budget:
                raise ValueError(f'{task.id}: CPU request exceeds queue capacity')
            for field, capacity in [('ram_mb', sample.ram_total_mb - ram_floor),
                                    ('gpu_mb', sample.gpu_total_mb - gpu_floor)]:
                estimate = self.estimate(task, field)
                if field == 'gpu_mb' and not task.resources.gpu:
                    continue
                if field == 'ram_mb' and not sample.ram_total_mb:  # Injectable CPU-only test sample.
                    continue
                if estimate is not None and estimate > capacity:
                    raise ValueError(f'{task.id}: {field} estimate {estimate:.0f} exceeds capacity {capacity:.0f}')

    def check_disk(self):
        # Charge full remaining estimate on each output filesystem until task completion.
        # This deliberately over-reserves partially written running outputs, not completed ones.
        devices = {}
        for task in self.tasks:
            if task.id in self.done:
                continue
            paths = {}
            for output in task.outputs:
                parent = output.parent
                while not parent.exists():
                    parent = parent.parent
                paths[parent.stat().st_dev] = parent
            for device, parent in paths.items():
                old = devices.get(device, (parent, 0))
                devices[device] = (parent, old[1] + task.resources.disk_mb)
        for parent, remaining in devices.values():
            if shutil.disk_usage(parent).free / 1024**2 < remaining + self.settings.disk_headroom_mb:
                raise RuntimeError(f'insufficient disk space for remaining outputs on {parent}')

    def _start(self, task):
        if any(p.exists() or p.is_symlink() for p in task.outputs):
            raise RuntimeError(f'{task.id}: output appeared before launch')
        log = (self.run_dir / f'{task.id}.log').open('x')
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS=str(task.resources.cpu_threads), MKL_NUM_THREADS=str(task.resources.cpu_threads), LC_ALL='C')
        command = ['/usr/bin/time', '-v', '-o', str(self.run_dir / f'{task.id}.resources.txt'), '--', *task.command]
        try:
            process = subprocess.Popen(command, cwd=task.cwd, stdout=log, stderr=subprocess.STDOUT,
                                       env=env, start_new_session=True)
        except BaseException:
            log.close()
            raise
        self.running[task.id] = Running(task, process, log, time.monotonic())
        self.event('started', task=task.id, pid=process.pid, command=task.command)

    @staticmethod
    def _signal_group(process, sig):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass

    def _terminate(self, task_ids=None):
        victims = list(self.running) if task_ids is None else task_ids
        for task_id in victims:
            self._signal_group(self.running[task_id].process, signal.SIGTERM)
        deadline = time.monotonic() + 10
        for task_id in victims:
            item = self.running[task_id]
            try:
                item.process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        for task_id in victims:
            item = self.running.pop(task_id)
            self._signal_group(item.process, signal.SIGKILL)
            item.process.wait()
            item.log.close()
            self.event('terminated', task=task_id, returncode=item.process.returncode, success=False)

    def _reap(self):
        for task_id, item in list(self.running.items()):
            code = item.process.poll()
            if code is None:
                continue
            # Detached/background work is not supported; never leave our group alive.
            groups, _ = _proc_groups()
            lingering = item.process.pid in groups.values()
            if lingering:
                self._signal_group(item.process, signal.SIGKILL)
            item.log.close()
            missing = [str(p) for p in item.task.outputs if not p.exists()]
            success = code == 0 and not missing and not lingering
            self.event('finished', task=task_id, returncode=code, success=success,
                       missing_outputs=missing, lingering_children=lingering,
                       seconds=time.monotonic() - item.started)
            if success:
                self.done.add(task_id)
                text = (self.run_dir / f'{task_id}.resources.txt').read_text()
                match = re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)', text)
                if match:
                    self.observe(item.task, 'ram_mb', int(match.group(1)) / 1024)
            else:
                self.failed = True
            del self.running[task_id]

    def _loop(self):
        previous, emergency_count, pressure_count, monitor_failures = None, 0, 0, 0
        paused, healthy_since, cap_until, last_summary = False, None, 0, float('-inf')
        while len(self.done) < len(self.tasks):
            self._reap()
            if self.stop_signal is not None:
                self.event('interrupted', signal=self.stop_signal)
                self._terminate()
                return 128 + self.stop_signal
            if self.failed and not self.running:
                return 1
            if len(self.done) == len(self.tasks):
                return 0
            now = time.monotonic()
            try:
                sample = self.sampler()
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                monitor_failures += 1
                # Never dispatch against stale/missing metrics, even before the alarm threshold.
                self.event('monitor_error', error=str(exc), consecutive=monitor_failures,
                           alarm=monitor_failures >= 3)
                if monitor_failures >= 3:
                    paused, healthy_since = True, None
                previous, emergency_count, pressure_count = None, 0, 0
                time.sleep(self.settings.sample_seconds)
                continue
            monitor_failures = 0
            pressure = classify_pressure(sample, previous, self.settings)
            previous = sample
            for item in self.running.values():
                for field, measurements in [('ram_mb', sample.process_ram_mb), ('gpu_mb', sample.process_gpu_mb)]:
                    if measurements.get(item.process.pid, 0) > 0:
                        self.observe(item.task, field, measurements[item.process.pid])
            emergency_count = emergency_count + 1 if pressure == 'emergency' else 0
            pressure_count = pressure_count + 1 if pressure != 'normal' else 0
            if emergency_count >= self.settings.emergency_samples and self.running:
                victim = max(self.running, key=lambda key: self.running[key].started)
                self.event('emergency_stop', task=victim, reason='low_ram_with_memory_pressure')
                self.failed = True
                self._terminate([victim])
                emergency_count = 0
            if pressure != 'normal':
                healthy_since = None
                if pressure_count >= self.settings.pressure_samples:
                    if not paused:
                        self.event('dispatch_paused', reason=pressure)
                    paused = True
                    if now >= cap_until and self.running:
                        latest = max(self.running.values(), key=lambda item: item.started)
                        cls = latest.task.resource_class
                        count = sum(item.task.resource_class == cls for item in self.running.values())
                        old = self.class_caps.get(cls, count)
                        self.class_caps[cls] = max(1, min(old, count) - 1)
                        cap_until = now + self.settings.cooldown_seconds
                        self.event('parallel_adjusted', resource_class=cls, old=old,
                                   new=self.class_caps[cls], reason='sustained_resource_pressure')
            else:
                if healthy_since is None:
                    healthy_since = now
                if now - healthy_since >= self.settings.recovery_seconds:
                    if paused:
                        paused = False
                        self.event('dispatch_resumed', reason='healthy_window')
                    if self.class_caps and now >= cap_until:
                        self.class_caps.clear()
                        self.event('parallel_adjusted', new=None, reason='healthy_after_cooldown')
            if not self.failed:
                try:
                    self.check_capacity(sample)
                    self.check_disk()
                except (ValueError, OSError, RuntimeError) as exc:
                    self.event('resource_failure', error=str(exc))
                    self.failed = True  # Drain; no automatic retries or configuration changes.
            gpu_barrier = False
            for task in self.tasks:
                if task.id in self.done or task.id in self.running:
                    continue
                reason = self.waiting_reason(task, sample)
                if not set(task.depends_on) <= self.done:
                    reason = 'dependencies'
                else:
                    if task.resources.gpu and gpu_barrier:
                        reason = 'waiting_exclusive_task'
                    if task.resources.gpu_exclusive:
                        gpu_barrier = True
                    if self.failed or paused:
                        reason = 'failed_draining' if self.failed else 'resource_pressure'
                if not reason and self.stop_signal is None:
                    try:
                        self._start(task)
                    except (OSError, RuntimeError) as exc:
                        self.event('launch_failed', task=task.id, error=str(exc))
                        self.failed = True
                        break
                    self.last_wait.pop(task.id, None)
                elif self.last_wait.get(task.id) != reason:
                    self.last_wait[task.id] = reason
                    self.event('waiting', task=task.id, reason=reason)
            if now - last_summary >= self.settings.summary_seconds:
                self.event('summary', pressure=pressure, running=list(self.running),
                           completed=len(self.done), total=len(self.tasks),
                           ram_available_mb=sample.ram_available_mb, gpu_free_mb=sample.gpu_free_mb,
                           gpu_utilization=sample.gpu_utilization, cpu_psi=sample.cpu_some,
                           memory_psi=sample.psi_some, io_psi=sample.io_some)
                last_summary = now
            time.sleep(self.settings.sample_seconds)
        return 0

    def run(self) -> int:
        # The persistent inode must never be unlinked: all queues lock the same file.
        lock_path = Path('/tmp/dejavu-resource-queue.lock')
        with lock_path.open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('another resource queue holds the machine lock') from exc
            self.run_dir.mkdir(parents=True, exist_ok=False)
            handlers = {}
            with (self.run_dir / 'events.jsonl').open('x') as self.events:
                code = 1
                try:
                    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                        handlers[sig] = signal.signal(sig, lambda number, frame: setattr(self, 'stop_signal', number))
                    self.event('queue_started', settings=vars(self.settings), cpu_budget=self.cpu_budget,
                               tasks=[dict(id=t.id, depends_on=t.depends_on, resource_class=t.resource_class,
                                           resources=vars(t.resources)) for t in self.tasks])
                    code = self._loop()
                    return code
                except BaseException as exc:
                    self.event('queue_error', error=str(exc))
                    raise
                finally:
                    self._terminate()
                    self.event('queue_finished', returncode=code, completed=sorted(self.done))
                    (self.run_dir / 'exit_code').write_text(f'{code}\n')
                    for sig, handler in handlers.items():
                        signal.signal(sig, handler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    try:
        tasks, settings = load_plan(args.plan)
        run_dir = args.run_dir.resolve()
        if any(run_dir == p or run_dir in p.parents or p in run_dir.parents for t in tasks for p in t.outputs):
            raise ValueError('run-dir and task outputs must not overlap')
        return Queue(tasks, settings, run_dir).run()
    except (ValueError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'resource_queue: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
