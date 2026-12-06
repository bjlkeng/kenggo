"""Run the predeclared two-panel calibration in its original bounded GPU service."""

import argparse
from collections import Counter
import fcntl
import math
import os
from pathlib import Path
from time import monotonic

from kyu_cross_rank_runtime import CPUS, clock_identity, create, fingerprint, process_identity, read, remaining
from kyu_joint_evidence import admit, replay_block, signatures
from kyu_joint_schedule import CONFIG, ROOT, source_identity


def pair_budget(grid, previous, seconds_left, seconds_per_pair, factor):
    if not math.isfinite(seconds_per_pair) or seconds_per_pair <= 0 or factor < 1:
        raise ValueError("A finite measured cost is required")
    room = max(0, seconds_left)
    return max([previous] + [n for n in grid if n >= previous and
                              (n-previous) * seconds_per_pair * factor <= room])


def cost_summary(slots, rows):
    totals, durations, faults = Counter(), Counter(), Counter()
    for s in slots:
        totals[s["method"]] += 1
        row = rows.get(s["id"])
        if not row or not row["verified"]:
            faults[row["reason"] if row else "not_started"] += 1
        if row is not None and row["worker_wall_s"] is not None:
            durations[s["method"]] += row["worker_wall_s"]
    return {"games": len(slots), "games_by_method": dict(totals), "worker_s_by_method": dict(durations),
            "unverified_reasons": dict(faults), "unverified_fraction": sum(faults.values()) / len(slots),
            "bad_placement": [r["id"] for r in rows.values() if r["placement_ok"] is False]}


class Window:
    def __init__(self, stamp):
        self.stamp = stamp
        self.end = monotonic() + max(0, remaining(stamp))

    def left(self):
        return min(self.end - monotonic(), remaining(self.stamp))


def service_identity(run, pin, frozen):
    from kyu_joint_runtime import UNIT, unit_fields
    import kenggo
    request = read(run / "launch-request.json")
    ident = process_identity(os.getpid())
    unit = unit_fields()
    inv = os.environ.get("INVOCATION_ID")
    if (not inv or unit.get("InvocationID") != inv or unit.get("MainPID") != str(os.getpid())
            or unit.get("Restart") != "no" or unit.get("KillMode") != "control-group"
            or unit.get("CPUQuotaPerSecUSec") != "4s" or unit.get("CPUAccounting") != "yes"
            or unit.get("CPUAffinity") != "0-3 6-9"
            or unit.get("RemainAfterExit") != "yes" or not ident or Path(ident["cgroup"]).name != UNIT
            or request["argv"] != ident["argv"] or request["freeze_sha256"] != pin
            or request["boot_id"] != clock_identity()["boot_id"] or ident["affinity"] != CPUS
            or frozen["source"] != source_identity() or fingerprint(CONFIG) != frozen["config_sha256"]
            or Path(kenggo.__file__).resolve().parent != ROOT / "src/kenggo"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"):
        raise RuntimeError("Original service, frozen source, process identity, affinity or device differs")
    return {**clock_identity(), "freeze_sha256": pin, "invocation": inv, "process": ident, "systemd": unit,
            "launch_request_sha256": fingerprint(run / "launch-request.json"), "source": frozen["source"]}


class Study:
    def __init__(self, run, pin):
        self.run, self.pin = run, pin
        self.frozen = read(run / "freeze.json", pin)
        self.config = self.frozen["protocol"]
        self.origin = service_identity(run, pin, self.frozen)
        for folder in ("invocations", "schedules", "blocks", "games"):
            (run / folder).mkdir()
        create(run / "origin.json", self.origin)
        create(run / "invocations" / (self.origin["invocation"] + ".json"), self.origin)
        self.screen_window = Window(self.config["screen_cutoff_utc"])
        self.game_window = Window(self.config["game_cutoff_utc"])
        self.block = 0
        self.admitted = 0
        self.verified = 0
        self.client = None

    def progress(self, phase, **details):
        from kenggo.checkpoints import save_json
        save_json(self.run / "progress.json", {**clock_identity(), "freeze_sha256": self.pin,
                  "invocation": self.origin["invocation"], "phase": phase, "admitted": self.admitted,
                  "verified": self.verified, "block": self.block, **details}, replace=True)

    def stop(self, reason):
        create(self.run / "production-stop.json", {**clock_identity(), "freeze_sha256": self.pin,
               "invocation": self.origin["invocation"], "reason": reason,
               "admitted": self.admitted, "verified": self.verified})
        self.progress("stopped", reason=reason)

    def play(self, name, stage, methods, pairs, offset=0):
        from kyu_gpu_batch import run_pool
        from kyu_joint_game import JointGameFactory
        spec = {"stage": stage, "methods": methods, "pairs": pairs, "offset": offset}
        slots = admit(self.run, self.frozen, self.pin, name, spec)
        self.admitted += len(slots)
        rows = {}
        size = self.config["block_size"]
        for start in range(0, len(slots), size):
            if self.game_window.left() <= 20:
                break
            self.block += 1
            segment = slots[start:start+size]
            folder = self.run / "blocks" / f"{self.block:04d}"
            folder.mkdir()
            plan = {"freeze_sha256": self.pin, "admission": name, "offset_in_admission": start, "admission_sha256":
                    fingerprint(self.run / "schedules" / (name + ".json")), "invocation": self.origin["invocation"],
                    **clock_identity(), "slots": [s["id"] for s in segment]}
            create(folder / "plan.json", plan)
            self.progress("playing", admission=name, block_size=len(segment), first=segment[0]["id"])
            batch = run_pool(self.client, JointGameFactory(str(self.run), self.pin, segment), segment,
                             workers=min(self.config["workers"], len(segment)), max_batch=self.config["policy_batch"],
                             timeout_s=max(1, self.game_window.left()-15))
            signatures(batch, segment)
            ppin = fingerprint(folder / "plan.json")
            create(folder / "done.json", {"plan_sha256": ppin, **clock_identity(), "execution": batch})
            self.progress("verifying_originals", admission=name, block_size=len(segment))
            verified = replay_block(self.run, self.pin, segment, folder)
            create(folder / "verified.json", {"plan_sha256": ppin, "freeze_sha256": self.pin, **clock_identity(),
                   "done_sha256": fingerprint(folder / "done.json"), "rows": verified})
            self.verified += sum(r["verified"] for r in verified)
            rows.update((r["id"], r) for r in verified)
            if any(r.get("error") or r["placement_ok"] is False for r in verified):
                raise ValueError("A block contains a placement or original-evidence verification error")
        return slots, rows

    def execute(self):
        import torch
        from kenggo.go import Game
        from kyu_gpu_move_probe import load_gpu_policy
        from kyu_joint_statistics import select_method
        cfg = self.config
        if self.screen_window.left() <= 20 or remaining(cfg["start_utc"]) > 0:
            return self.stop("outside_original_screen_window")
        self.progress("warming_gpu")
        self.client = load_gpu_policy()
        if torch.cuda.get_device_name(self.client.device) != cfg["gpu"]:
            raise RuntimeError("The frozen RTX 3090 CUDA device is unavailable")
        self.client.probabilities([Game.new()], ["12k"])
        probe_slots, probe = self.play("00-probe", "probe", [], 2)
        if len(probe) != len(probe_slots) or not all(r["verified"] for r in probe.values()):
            return self.stop("technical_probe_unverified")
        controls = cfg["controls"]
        methods = controls + cfg["candidate_order"]
        if self.screen_window.left() <= 20:
            return self.stop("screen_admissions_closed")
        start = monotonic()
        gate_pairs = min(cfg["screen_pairs"])
        screen, results = self.play("01-screen-gate", "screen", methods, gate_pairs)
        seconds = monotonic() - start
        costs = cost_summary(screen, results)
        safety = cfg["cost_safety_factor"]
        admitted = pair_budget(cfg["screen_pairs"], gate_pairs, self.screen_window.left(), seconds/gate_pairs, safety)
        go = (costs["unverified_fraction"] <= .10 and not costs["bad_placement"]
              and len(results) == len(screen))
        create(self.run / "cost-checkpoint.json", {**clock_identity(), "freeze_sha256": self.pin, **costs,
               "elapsed_s": seconds, "screen_pairs_total": admitted if go else gate_pairs,
               "cost_safety_factor": safety, "continue": go, "screen_admission_seconds_left": self.screen_window.left()})
        if not go:
            return self.stop("gate_fault_or_incomplete")
        if admitted > gate_pairs and self.screen_window.left() > 0:
            extra, extra_rows = self.play("02-screen-tail", "screen", methods, admitted-gate_pairs, gate_pairs)
            screen.extend(extra)
            results.update(extra_rows)
        screen_time = monotonic() - start
        screen_pairs = len(screen) // (len(methods)*46)
        selection = select_method(screen, results, cfg["candidate_order"])
        create(self.run / "selection.json", {**clock_identity(), "freeze_sha256": self.pin, **selection,
               "screen_pairs": screen_pairs, "screen_verification": self.block})
        selected = selection["selected"]
        finalists = controls + ([selected] if selected else [])
        timings = cost_summary(screen, results)["worker_s_by_method"]
        share = sum(timings.get(m, 0) for m in finalists) / sum(timings.values()) if sum(timings.values()) else 0
        per_pair = screen_time / screen_pairs * share
        pairs = pair_budget(cfg["confirm_pairs"], 0, self.game_window.left(), per_pair, safety) if share else 0
        create(self.run / "confirmation-budget.json", {**clock_identity(), "freeze_sha256": self.pin,
               "selection_sha256": fingerprint(self.run / "selection.json"), "methods": finalists, "pairs": pairs,
               "screen_pairs": screen_pairs, "screen_elapsed_s": screen_time, "worker_wall_s": timings,
               "weighted_s_per_pair": per_pair, "cost_safety_factor": safety,
               "game_seconds_left": self.game_window.left()})
        if not pairs:
            return self.stop("no_confirmation_budget")
        holdout, outcomes = self.play("03-confirm", "confirm", finalists, pairs)
        self.stop("schedule_finished" if len(holdout) == len(outcomes) else "game_deadline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    with (run / "controller.lock").open("a") as controller, (run / "gpu.lock").open("a") as gpu:
        for lock in (controller, gpu):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        study = Study(run, args.freeze_sha256)
        try:
            study.execute()
        except Exception as exc:
            create(run / "invocations" / (study.origin["invocation"] + ".error"),
                   {**clock_identity(), "freeze_sha256": study.pin, "error": repr(exc)})
            study.progress("interrupted", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
