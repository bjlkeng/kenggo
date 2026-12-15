"""Run independent Go workloads in CPU processes sharing one batched policy."""

from collections import Counter, deque
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from kenggo.matches import _tree_usage
from kenggo.rank_gap_study import ACTIVE


BATCH_WAIT_S = 0.002


class _RemotePolicy:
    def __init__(self, connection, model_config):
        self.connection = connection
        self.artifacts = SimpleNamespace(model_config=model_config)
        self.sequence = 0

    def predict_raw_batch(self, tensors):
        if not tensors or any(t.device.type != "cpu" or t.ndim < 1 or t.shape[0] != 1
                              for t in tensors.values()):
            raise ValueError("A game worker must submit exactly one CPU-encoded position")
        self.sequence += 1
        # Send plain arrays. Torch's multiprocessing tensor reducer has a separate shared-FD lifetime.
        self.connection.send(("predict", (self.sequence, {k: t.detach().numpy() for k, t in tensors.items()})))
        kind, payload = self.connection.recv()
        if kind != "prediction" or payload[0] != self.sequence:
            raise RuntimeError("GPU response does not match this worker's request")
        return torch.from_numpy(payload[1]), torch.from_numpy(payload[2])


def _cancel_worker(signum, frame):
    raise SystemExit(128 + signum)


def _worker(connection, factory, model_config):
    signal.signal(signal.SIGTERM, _cancel_worker)
    try:
        torch.set_num_threads(1)
        workload = factory(_RemotePolicy(connection, model_config))
        try:
            connection.send(("ready", sorted(os.sched_getaffinity(0))))
            while True:
                kind, payload = connection.recv()
                if kind == "stop":
                    return
                if kind != "run":
                    raise RuntimeError("Invalid CPU worker command")
                index, task = payload
                start_cpu = time.process_time()
                row = workload.run(task)
                connection.send(("result", (index, row, time.process_time() - start_cpu)))
        finally:
            close = getattr(workload, "close", None)
            if close is not None:
                close()
    except (BrokenPipeError, EOFError):
        return
    except BaseException:
        try:
            connection.send(("failed", traceback.format_exc()[-8000:]))
        except (BrokenPipeError, OSError):
            pass
        raise SystemExit(1) from None
    finally:
        connection.close()


def _forward(client, requests):
    first = requests[0][2]
    if any(row.keys() != first.keys() or any(row[k].dtype != t.dtype or row[k].shape != t.shape
           for k, t in first.items()) for _, _, row in requests):
        raise ValueError("GPU batch contains incompatible encoded rows")
    tensors = {k: torch.from_numpy(np.concatenate([row[k] for _, _, row in requests], axis=0))
               for k in first}
    logits, values = client.predict_raw_batch(tensors)
    if (logits.device.type != "cpu" or values.device.type != "cpu" or logits.ndim != 2
            or logits.shape[0] != len(requests) or values.shape != (len(requests),)):
        raise ValueError("GPU client must return one CPU policy and value per request")
    policies, estimates = logits.detach().numpy(), values.detach().numpy()
    for i, (connection, sequence, _) in enumerate(requests):
        connection.send(("prediction", (sequence, policies[i:i+1], estimates[i:i+1])))


def _events(connections, client, max_batch, deadline, histogram):
    pending = deque()
    while True:
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError("GPU pool exceeded its wall-time limit")
        if pending and (len(pending) >= max_batch or now >= pending[0][0] + BATCH_WAIT_S):
            batch = [pending.popleft()[1] for _ in range(min(len(pending), max_batch))]
            _forward(client, batch)
            histogram[len(batch)] += 1
            continue
        until = min(deadline, pending[0][0] + BATCH_WAIT_S) if pending else deadline
        for connection in wait(connections, until - now):
            try:
                kind, payload = connection.recv()
            except EOFError as error:
                raise RuntimeError("CPU worker exited before the pool completed") from error
            if kind == "predict":
                sequence, row = payload
                pending.append((time.monotonic(), (connection, sequence, row)))
            elif kind == "failed":
                raise RuntimeError("CPU worker failed\n" + payload)
            else:
                yield connection, kind, payload


def _start_tick(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


def _abort(processes):
    # Referee children start separate sessions. Retain each identity before terminating its owner.
    descendants = {}
    for p in processes:
        if p.is_alive():
            descendants.update({pid: _start_tick(pid) for pid in _tree_usage(p.pid)[3] - {p.pid}})
            p.terminate()
    grace = time.monotonic() + 1.0
    for p in processes:
        p.join(max(0, grace - time.monotonic()))
    for pid, tick in descendants.items():
        if tick is not None and _start_tick(pid) == tick:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    for p in processes:
        if p.is_alive():
            p.kill()
        p.join(2)
        if p.is_alive():
            raise RuntimeError("CPU worker did not exit after SIGKILL")


def run_pool(client, factory, tasks, *, workers, max_batch, timeout_s=240, on_result=None):
    """Send each task to one warm worker. Time dispatch through the last result.

    The caller owns the single GPU client and supplies a picklable factory. The factory
    receives a synchronous singleton policy client and returns an object with run(task)
    and optional close(). A whole-command timeout must also bound the native GPU forward.
    on_result(index, row, worker_pid, worker_cpu_s) runs before the next task is dispatched.
    """
    if (type(workers) is not int or type(max_batch) is not int or not 1 <= max_batch <= workers <= ACTIVE.workers
            or not isinstance(timeout_s, (float, int)) or not math.isfinite(timeout_s) or timeout_s <= 0):
        raise ValueError(f"Use 1 to {ACTIVE.workers} CPU workers, a fitting batch size and a finite positive timeout")
    tasks = list(tasks)
    if not tasks:
        raise ValueError("A timed pool needs at least one task")
    ctx = mp.get_context("spawn")
    connections, processes, affinities = [], [], {}
    started = time.monotonic()
    deadline = started + timeout_s
    histogram = Counter()
    try:
        for _ in range(workers):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_worker, args=(child, factory, client.artifacts.model_config))
            connections.append(parent)
            try:
                process.start()
                processes.append(process)
            finally:
                child.close()
        events = _events(connections, client, max_batch, deadline, histogram)
        for _ in processes:
            channel, kind, affinity = next(events)
            if kind != "ready" or channel in affinities or affinity != sorted(os.sched_getaffinity(0)):
                raise RuntimeError("Worker failed the startup and CPU affinity check")
            affinities[channel] = affinity
        histogram.clear()
        active, rows = {}, [None] * len(tasks)
        worker_cpu = dict.fromkeys(connections, 0.0)
        remaining = iter(enumerate(tasks))

        def dispatch(channel):
            item = next(remaining, None)
            if item is not None:
                active[channel] = item[0]
                channel.send(("run", item))

        ready = time.monotonic()
        ready_cpu = time.process_time()
        worker_pids = dict(zip(connections, (p.pid for p in processes), strict=True))
        for channel in connections:
            dispatch(channel)
        while active:
            channel, kind, payload = next(events)
            if kind != "result" or channel not in active:
                raise RuntimeError("Unexpected CPU worker response")
            index, row, cpu_s = payload
            if index != active.pop(channel) or not isinstance(row, dict):
                raise RuntimeError("CPU worker returned an invalid or out-of-order task result")
            if on_result is not None:
                on_result(index, row, worker_pids[channel], cpu_s)
            rows[index] = row
            worker_cpu[channel] += cpu_s
            dispatch(channel)
        finished = time.monotonic()
        coordinator_cpu = time.process_time() - ready_cpu
        for channel in connections:
            channel.send(("stop", None))
        for process, channel in zip(processes, connections, strict=True):
            process.join(max(0, deadline - time.monotonic()))
            if process.is_alive():
                raise TimeoutError("CPU worker shutdown exceeded the pool deadline")
            if process.exitcode:
                detail = channel.recv()[1] if channel.poll() and process.exitcode == 1 else process.exitcode
                raise RuntimeError(f"CPU worker shutdown failed: {detail}")
        return {"rows": rows, "startup_s": ready - started, "wall_s": finished - ready,
                "shutdown_s": time.monotonic() - finished, "batch_histogram": dict(sorted(histogram.items())),
                "coordinator_cpu_s": coordinator_cpu, "worker_cpu_s": [worker_cpu[c] for c in connections],
                "worker_pids": [p.pid for p in processes],
                "worker_affinities": [affinities[c] for c in connections]}
    finally:
        try:
            if any(p.is_alive() for p in processes):
                _abort(processes)
        finally:
            for channel in connections:
                channel.close()
            for p in processes:
                if not p.is_alive():
                    p.close()
