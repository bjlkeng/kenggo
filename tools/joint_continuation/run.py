"""Finish the original joint calibration from its frozen, never-attempted slots."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

from kyu_cross_rank_runtime import clock_identity, create, fingerprint, read
from run_kyu_joint import Window, cost_summary, pair_budget

if __package__ in (None, ""):
    # The original tools and src precede this checkout on the service's PYTHONPATH.
    sys.path.append(str(Path(__file__).resolve().parents[1]))


def protect_attempts(parent, run, slots, *additional_runs):
    from kyu_cross_rank_game import _folder
    for slot in slots:
        if any(os.path.lexists(_folder(directory, slot)) for directory in (parent, run, *additional_runs)):
            raise ValueError(f"Refusing a second attempt for {slot['id']}")


def confirmation_cost(config, slots, rows, gate, lock, seconds_left):
    if gate["boot_id"] != lock["boot_id"] or lock["monotonic_s"] < gate["monotonic_s"]:
        raise ValueError("Cannot join the screening clocks")
    elapsed = gate["elapsed_s"] + (lock["monotonic_s"] - gate["monotonic_s"])
    timings = cost_summary(slots, rows)["worker_s_by_method"]
    methods = config["controls"] + ([lock["selected"]] if lock["selected"] else [])
    seconds = sum(timings.values())
    share = sum(timings.get(m, 0) for m in methods) / seconds if seconds else 0
    weighted = elapsed / lock["screen_pairs"] * share
    pairs = pair_budget(config["confirm_pairs"], 0, seconds_left, weighted,
                        config["cost_safety_factor"]) if share else 0
    return {"methods": methods, "pairs": pairs, "screen_pairs": lock["screen_pairs"],
            "screen_elapsed_s": elapsed, "worker_wall_s": timings, "weighted_s_per_pair": weighted,
            "cost_safety_factor": config["cost_safety_factor"], "game_seconds_left": seconds_left}


def gpu_users(service_group):
    proc = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True,
                          check=True, timeout=8)
    own, other = [], []
    for field in proc.stdout.split():
        pid = int(field)
        try:
            groups = Path(f"/proc/{pid}/cgroup").read_text().splitlines()
        except FileNotFoundError:
            continue
        except PermissionError:
            groups = []
        paths = [g.split(":", 2)[2] for g in groups if g.startswith("0::")]
        belongs = any(p == service_group or p.startswith(service_group + "/") for p in paths)
        (own if belongs else other).append(pid)
    return {"own_compute_pids": sorted(own), "other_compute_pids": sorted(other)}


class GpuMonitor:
    def __init__(self, run, service_group):
        self.log = run / "gpu-observations.jsonl"
        self.group = service_group
        self.finished = threading.Event()
        self.guard = threading.Lock()

    def record(self, trigger):
        with self.guard:
            stamp = clock_identity()
            try:
                result = gpu_users(self.group)
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                result = {"observation_error": str(error)}
            self.stream.write(json.dumps({**stamp, "trigger": trigger, **result}) + "\n")
            return result

    def observe(self):
        while not self.finished.wait(60):
            self.record("sample")

    def __enter__(self):
        self.stream = self.log.open("x", buffering=1)
        self.thread = threading.Thread(target=self.observe, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.finished.set()
        self.thread.join()
        self.stream.close()

    def wait_for_device(self, window, progress):
        while window.left() > 20:
            observed = self.record("before_dispatch")
            if observed.get("observation_error"):
                raise RuntimeError("GPU process inspection failed: " + observed["observation_error"])
            if not observed["other_compute_pids"]:
                return True
            progress("waiting_for_gpu", other_compute_pids=observed["other_compute_pids"])
            time.sleep(min(30, max(0, window.left() - 20)))
        return False


def warm_policy(run, pin, invocation, config):
    import torch
    from kenggo.go import Game
    from kenggo.rollout_search import OneVisitScorer
    from kyu_cross_rank_game import _identity
    from kyu_gpu_engine import gpu_referee
    from kyu_gpu_move_probe import load_gpu_policy
    from kyu_joint_human import make_human

    client = load_gpu_policy()
    device = torch.cuda.get_device_name(client.device)
    if device != config["gpu"]:
        raise ValueError("The joint calibration requires the frozen RTX 3090")
    position = Game.new().play("B", 180)
    ranks = ["12k", "1k"]
    for rank in ranks:
        client.probabilities([position], [rank], validate_history=True)
    torch.cuda.synchronize(client.device)
    with closing(make_human()) as human:
        human.probabilities(position, ranks[0])
        human_identity = human.identity()
        query = dict(human.last_query)
    with gpu_referee() as referee:
        score = OneVisitScorer(referee)(position)
        referee_identity = _identity(referee)
    create(run / "gpu-preflight.json", {**clock_identity(), "freeze_sha256": pin, "invocation": invocation,
           "device": device, "torch": str(torch.__version__), "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "sample_snapshot": position.snapshot, "ranks": ranks,
           "human_identity": human_identity, "human_query": query,
           "referee_identity": referee_identity, "one_visit_score": score})
    return client


class Continuation:
    additional_runs = ()

    def evidence_module(self):
        from joint_continuation import evidence
        return evidence

    def game_deadline(self):
        return self.config["game_cutoff_utc"]

    def selection_inputs(self):
        return {}

    def __init__(self, parent, run, pin, origin, monitor):
        self.parent, self.run, self.pin = parent, run, pin
        self.frozen, self.screen, self.old_rows, self.remaining = self.evidence_module().baseline(
            parent, *self.additional_runs, run, pin)
        self.config = self.frozen["protocol"]
        self.window = Window(self.game_deadline())
        self.invocation = origin["invocation"]
        for folder in ("invocations", "schedules", "blocks", "games"):
            (run / folder).mkdir()
        create(run / "origin.json", origin)
        create(run / "invocations" / (self.invocation + ".json"), origin)
        self.monitor, self.client = monitor, None
        self.block, self.signed, self.verified = 0, 0, 0

    def stamp(self):
        return {**clock_identity(), "freeze_sha256": self.pin, "invocation": self.invocation}

    def progress(self, phase, **details):
        from kenggo.checkpoints import save_json
        save_json(self.run / "progress.json", {**self.stamp(), "phase": phase, "block": self.block,
                  "parent_attempted": len(self.old_rows), "screen_to_play": len(self.remaining),
                  "new_signed": self.signed, "new_verified": self.verified, **details}, replace=True)

    def stop(self, reason):
        create(self.run / "production-stop.json", {**self.stamp(), "reason": reason, "block": self.block,
               "new_signed": self.signed, "new_verified": self.verified})
        self.progress("stopped", reason=reason)

    def play(self, stage, slots, eligible, schedule):
        from joint_continuation.evidence import dispatch_segments
        from kyu_gpu_batch import run_pool
        from kyu_joint_evidence import replay_block, signatures
        from kyu_joint_game import JointGameFactory
        schedule_pin = fingerprint(schedule)
        for offset, segment in dispatch_segments(slots, eligible, self.config["block_size"]):
            if not self.monitor.wait_for_device(self.window, self.progress):
                return False
            protect_attempts(self.parent, self.run, segment, *self.additional_runs)
            self.block += 1
            folder = self.run / "blocks" / f"{self.block:04d}"
            folder.mkdir()
            plan = {**self.stamp(), "stage": stage, "offset": offset, "schedule_sha256": schedule_pin,
                    "slots": [s["id"] for s in segment]}
            create(folder / "plan.json", plan)
            ppin = fingerprint(folder / "plan.json")
            self.progress("playing", stage=stage, offset=offset, slots=len(segment), first=segment[0]["id"])
            batch = run_pool(self.client, JointGameFactory(str(self.run), self.pin, segment), segment,
                             workers=min(self.config["workers"], len(segment)), max_batch=self.config["policy_batch"],
                             timeout_s=max(1, self.window.left() - 15))
            signatures(batch, segment)
            create(folder / "done.json", {**self.stamp(), "plan_sha256": ppin, "execution": batch})
            self.signed += len(segment)
            self.progress("verifying_originals", stage=stage, offset=offset, slots=len(segment))
            rows = replay_block(self.run, self.pin, segment, folder)
            create(folder / "verified.json", {**self.stamp(), "plan_sha256": ppin,
                   "done_sha256": fingerprint(folder / "done.json"), "rows": rows})
            self.verified += sum(row["verified"] for row in rows)
            if any(row.get("error") or row["placement_ok"] is False for row in rows):
                raise ValueError("Native replay or device placement failed in the continued block")
        return True

    def execute(self):
        from kyu_joint_evidence import admit
        from kyu_joint_statistics import select_method
        if not self.monitor.wait_for_device(self.window, self.progress):
            return self.stop("game_deadline")
        self.progress("warming_gpu")
        self.client = warm_policy(self.run, self.pin, self.invocation, self.config)
        remainder = self.run / "remainder.json"
        if not self.play("screen", self.screen, {s["id"] for s in self.remaining}, remainder):
            return self.stop("game_deadline")
        self.progress("selecting")
        slots, rows = self.evidence_module().continued_rows(
            self.parent, *self.additional_runs, self.run, self.pin)
        if slots != self.screen or set(rows) != {s["id"] for s in self.screen}:
            raise ValueError("Original and continued evidence must cover exactly the frozen screen before selection")
        gate = read(self.parent / "cost-checkpoint.json")
        decision = select_method(slots, rows, self.config["candidate_order"])
        lock = {**self.stamp(), **self.selection_inputs(), **decision, "screen_pairs": gate["screen_pairs_total"],
                "screen_verification": self.block, "remainder_sha256": fingerprint(remainder),
                "parent_summary_sha256": fingerprint(self.parent / "publication/summary-v1.json"),
                "original_screen_attempts": len(self.old_rows), "continued_screen_slots": len(self.remaining)}
        create(self.run / "selection.json", lock)
        stamp = self.stamp()
        cost = confirmation_cost(self.config, slots, rows, gate, lock, self.window.left())
        create(self.run / "confirmation-budget.json", {**stamp, **self.selection_inputs(), **cost,
               "selection_sha256": fingerprint(self.run / "selection.json")})
        if not cost["pairs"]:
            return self.stop("no_confirmation_budget")
        spec = {"stage": "confirm", "methods": cost["methods"], "pairs": cost["pairs"], "offset": 0}
        holdout = admit(self.run, self.frozen, self.pin, "03-confirm", spec)
        complete = self.play("confirm", holdout, None, self.run / "schedules/03-confirm.json")
        self.stop("schedule_finished" if complete else "game_deadline")


def execute_study(study):
    try:
        study.execute()
    except Exception as error:
        study.monitor.record("failure")
        create(study.run / "invocations" / (study.invocation + ".error"),
               {**study.stamp(), "error": repr(error), "traceback": traceback.format_exc()})
        study.progress("interrupted", error=repr(error))
        raise


def main():
    from joint_continuation.runtime import production_locks, service_origin
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    parent, run, pin = args.parent.resolve(), args.run.resolve(), args.freeze_sha256
    with production_locks(parent):
        origin = service_origin(parent, run, pin)
        with GpuMonitor(run, origin["process"]["cgroup"]) as monitor:
            study = Continuation(parent, run, pin, origin, monitor)
            execute_study(study)


if __name__ == "__main__":
    main()
