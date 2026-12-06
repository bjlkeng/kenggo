import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kyu_gpu_batch as batching


class ArithmeticPolicy:
    artifacts = SimpleNamespace(model_config="fixture")

    def predict_raw_batch(self, tensors):
        numbers = tensors["number"].float()
        return torch.cat([numbers, -numbers], dim=1), numbers[:, 0] + 1


class ArithmeticWorker:
    def __init__(self, client):
        self.client = client
        if client.artifacts.model_config != "fixture":
            raise ValueError("Missing model configuration")
        self.predict(0)

    def predict(self, number):
        logits, values = self.client.predict_raw_batch({"number": torch.tensor([[number]])})
        return [logits[0].tolist(), values.item()]

    def run(self, number):
        return {"number": number, "first": self.predict(number), "second": self.predict(number + 1)}


class BadPolicy(ArithmeticPolicy):
    def predict_raw_batch(self, tensors):
        raise ValueError("synthetic GPU error")


class ChildWorker:
    def __init__(self, policy):
        self.policy = policy
        self.child = None

    def run(self, pidfile):
        self.child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        Path(pidfile).write_text(str(self.child.pid))
        self.policy.predict_raw_batch({"number": torch.tensor([[1]])})
        return {}

    def close(self):
        if self.child is not None:
            self.child.kill()
            self.child.wait(timeout=2)


class PolicyBatchTests(unittest.TestCase):
    def test_ordered_results_two_requests_per_task(self):
        tasks = [7, 3, 8, -3, 9, 2, 1]
        metrics = batching.run_pool(ArithmeticPolicy(), ArithmeticWorker, tasks, workers=2, max_batch=2)
        expected = [{"number": x, "first": [[x, -x], x+1], "second": [[x+1, -(x+1)], x+2]} for x in tasks]
        self.assertEqual(metrics["rows"], expected)
        self.assertEqual(sum(size*n for size, n in metrics["batch_histogram"].items()), 2*len(tasks))
        self.assertTrue(set(metrics["batch_histogram"]) <= {1, 2})
        self.assertEqual(metrics["worker_affinities"], [sorted(os.sched_getaffinity(0))]*2)
        self.assertGreater(metrics["wall_s"], 0)

    def test_ready_positions_share_a_forward_and_return_to_their_sender(self):
        from collections import Counter

        channels = [mp.Pipe() for _ in range(2)]
        try:
            for i, (_, remote) in enumerate(channels):
                remote.send(("predict", (3 + i, {"number": np.array([[10+i]])})))
            channels[0][1].send(("fixture", None))
            counts = Counter()
            events = batching._events([parent for parent, _ in channels], ArithmeticPolicy(), 2,
                                     time.monotonic() + 2, counts)
            self.assertEqual(next(events)[1], "fixture")
            self.assertEqual(counts, {2: 1})
            for i, (_, remote) in enumerate(channels):
                kind, (sequence, logits, values) = remote.recv()
                self.assertEqual((kind, sequence), ("prediction", 3+i))
                self.assertEqual(logits.tolist(), [[10+i, -(10+i)]])
                self.assertEqual(values.tolist(), [11+i])
        finally:
            for parent, remote in channels:
                parent.close()
                remote.close()

    def test_gpu_exception_cleans_worker_and_its_separate_session_child(self):
        with tempfile.TemporaryDirectory() as directory:
            pidfile = Path(directory) / "pid"
            with self.assertRaisesRegex(ValueError, "synthetic GPU error"):
                batching.run_pool(BadPolicy(), ChildWorker, [str(pidfile)], workers=1, max_batch=1)
            pid = int(pidfile.read_text())
            stat = Path(f"/proc/{pid}/stat")
            if stat.exists():
                self.assertEqual(stat.read_text().rsplit(")", 1)[1].split()[0], "Z")

    def test_rejects_unbounded_sizes_and_bounds_startup(self):
        for options in (dict(workers=5, max_batch=1), dict(workers=1, max_batch=2),
                        dict(workers=1, max_batch=1, timeout_s=float("inf"))):
            with self.assertRaises(ValueError):
                batching.run_pool(ArithmeticPolicy(), ArithmeticWorker, [1], **options)
        with self.assertRaises(TimeoutError):
            batching.run_pool(ArithmeticPolicy(), ArithmeticWorker, [1], workers=1, max_batch=1, timeout_s=.005)
