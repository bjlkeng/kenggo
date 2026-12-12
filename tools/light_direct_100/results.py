"""Inspect the service and verify the fixed light-direct schedule from saved games."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import study


def snapshot(run):
    from joint_continuation.run import gpu_users
    from kyu_cross_rank_runtime import CPUS, clock_identity, process_identity, read
    from kyu_joint_runtime import _active_pids, unit_fields

    origin = read(run / "origin.json")
    unit = unit_fields(study.UNIT)
    info = {name: unit.get(name) for name in ("ActiveState", "SubState", "InvocationID", "MainPID",
                                               "Result", "CPUUsageNSec", "CPUAffinity", "NRestarts")}
    progress = read(run / "progress.json")
    this_block = run / "blocks" / f"{progress['block']:04d}"
    latest = read(this_block / "plan.json") if (this_block / "plan.json").exists() else {"slots": []}
    games = run / "games"
    receipt_count = sum((g / "receipt.json").is_file() for g in games.iterdir())
    data = {**clock_identity(), "service": info, "progress": progress, "receipts": receipt_count,
            "signed_blocks": len(list((run / "blocks").glob("*/done.json"))),
            "replayed_blocks": len(list((run / "blocks").glob("*/verified.json")))}
    if unit.get("SubState") != "running":
        return data
    ident = process_identity(int(unit["MainPID"]))
    pids = {pid: process_identity(pid) for pid in _active_pids(unit)}
    data["matched_controller"] = (origin["invocation"] == unit["InvocationID"] and
                                  origin["boot_id"] == data["boot_id"] and ident is not None and
                                  all(ident[k] == origin["process"][k] for k in ("pid", "start_ticks", "argv", "cgroup")))
    data["unexpected_affinity"] = [pid for pid, proc in pids.items() if proc and not set(proc["affinity"]) <= set(CPUS)]
    data["gpu"] = gpu_users(unit["ControlGroup"])
    data["workers"] = {}
    for key in latest["slots"]:
        g = games / key
        if (g / "receipt.json").is_file() or not (g / "attempt.json").is_file():
            continue
        a = read(g / "attempt.json")
        if a["invocation_id"] != origin["invocation"]:
            raise ValueError("Game attempt belongs to another service")
        p = read(g / "progress.json") if (g / "progress.json").is_file() else {}
        journal = g / "moves.jsonl"
        data["workers"][key] = {"pid": a["pid"], "in_cgroup": a["pid"] in pids, "plies": p.get("plies"),
                                "journal_bytes": journal.stat().st_size if journal.exists() else 0}
    return data


def status(run, seconds, save):
    from kyu_cross_rank_runtime import create

    a = snapshot(run)
    if not seconds or a["service"]["SubState"] != "running":
        if save:
            raise ValueError("Live evidence requires an observation window and running workers")
        return a
    time.sleep(seconds)
    b = snapshot(run)
    changed = [key for key, worker in a["workers"].items()
               if (run / "games" / key / "receipt.json").exists() or
               b.get("workers", {}).get(key, {}).get("journal_bytes", 0) > worker["journal_bytes"]]
    delta = int(b["service"]["CPUUsageNSec"]) - int(a["service"]["CPUUsageNSec"])
    proof = {"first": a, "last": b, "advancing_games": changed, "cpu_delta_ns": delta}
    if save:
        if not (all(s.get("matched_controller") and not s["unexpected_affinity"] and s["gpu"]["own_compute_pids"]
                    and not s["gpu"]["other_compute_pids"] for s in (a, b)) and delta > 0
                and len({a["workers"][k]["pid"] for k in changed if a["workers"][k]["in_cgroup"]}) == 4):
            raise ValueError("The two samples do not show four workers advancing under the original service")
        create(save, proof)
    return {"utc": b["utc"], "phase": b["progress"]["phase"], "block": b["progress"]["block"],
            "receipts": b["receipts"], "replayed_blocks": b["replayed_blocks"], "service": b["service"],
            "controller_matches": b.get("matched_controller"), "unexpected_affinity": b.get("unexpected_affinity"),
            "gpu": b.get("gpu"), "workers_advanced": len(changed), "cpu_delta_ns": delta}


def settle(run, pin):
    from kyu_cross_rank_runtime import clock_identity, create, fingerprint, read
    from kyu_joint_runtime import _counter, _submitted_argv_matches, unit_fields

    request = read(run / "launch-request.json")
    origin = read(run / "origin.json")
    unit = unit_fields(study.UNIT)
    start, stop, cpu = _counter(unit)
    if (request["inputs_sha256"] != pin or origin["inputs_sha256"] != pin or request["unit"] != unit["Id"]
            or origin["invocation"] != unit["InvocationID"] or origin["process"]["pid"] != int(unit["ExecMainPID"])
            or origin["boot_id"] != clock_identity()["boot_id"] or not _submitted_argv_matches(unit, request["argv"])
            or origin["launch_request_sha256"] != fingerprint(run / "launch-request.json")):
        raise ValueError("The empty service differs from the original launch")
    costs = {**clock_identity(), "inputs_sha256": pin, "invocation": unit["InvocationID"], "systemd": unit,
             "production_cpu_ns": cpu, "gpu_reservation_us": stop-start, "service_elapsed_us": stop-start,
             "scope": "Actual systemd CPU for the GPU service and its children, including startup and block replay. "
                      "GPU hours are elapsed reservation time for the single device."}
    create(run / "service-costs-v1.json", costs)
    return costs


def analyze(run, pin, output):
    from kyu_cross_rank_runtime import create, fingerprint, read
    from kyu_joint_evidence import reduce_all
    from kyu_joint_statistics import _prepare, _samples
    from kyu_joint_schedule import digest

    design = read(run / "inputs-v1.json", pin)
    frozen = read(run / "freeze.json", study.FREEZE)
    costs = read(run / "service-costs-v1.json")
    if costs["inputs_sha256"] != pin:
        raise ValueError("Settled study costs differ")
    planned = study.fixed_slots(frozen)
    frozen_list = read(run / "schedule-v1.json", design["schedule_file_sha256"])
    ids = [s["id"] for s in planned]
    if frozen_list["slots"] != ids or digest(planned) != design["schedule"]["slots_sha256"]:
        raise ValueError("Frozen 2,300 slots do not reproduce")
    dispatched, receipts = reduce_all(run, frozen, study.FREEZE, replay=True)
    if dispatched != planned[:len(dispatched)]:
        raise ValueError("Original admissions differ from their frozen order")
    for archive in sorted((run / "blocks").glob("*/verified.json")):
        saved = read(archive)
        plan = read(archive.with_name("plan.json"), saved["plan_sha256"])
        read(archive.with_name("done.json"), saved["done_sha256"])
        if (saved["freeze_sha256"] != study.FREEZE or plan["invocation"] != costs["invocation"]
                or [r["id"] for r in saved["rows"]] != plan["slots"]):
            raise ValueError("Block verification belongs to a different schedule or invocation")
        for old in saved["rows"]:
            fresh = receipts[old["id"]]
            if old != fresh:
                fresh.update(verified=False, outcome="U", reason="conflicting_original_replay",
                             error="Saved verification and final replay differ")
    # A hard stop can leave some predeclared games outside the controller's last admission.
    for game_id in ids:
        receipts.setdefault(game_id, {"id": game_id, "outcome": "U", "verified": False, "reason": "not_started"})
    stage = _prepare(planned, receipts, (study.METHOD,))
    stats, _ = _samples(stage, "light_direct_100", design["bootstrap_replicates"])
    errors = {k: r["error"] for k, r in receipts.items() if r.get("error")}
    if errors:
        create(output.with_name(output.stem + "-replay-errors.json"), errors)
    reasons = Counter(r["reason"] for r in receipts.values() if r["outcome"] == "U")
    payload = {"schema": "light_direct_100_summary_v1", "inputs_sha256": pin,
               "service_costs_sha256": fingerprint(run / "service-costs-v1.json"),
               "schedule_sha256": design["schedule_file_sha256"], "method": study.METHOD,
               "admitted": len(dispatched), "scheduled": len(planned), "outcome_reasons": dict(reasons),
               "replay_errors": errors,
               "verified_games": sum(r["verified"] for r in receipts.values()),
               "original_sha256": {str(p.relative_to(run)): fingerprint(p) for p in sorted((run / "blocks").glob("*/*.json"))},
               "analysis": stats, "rows": [receipts[k] for k in ids]}
    create(output, payload)
    return {"summary": str(output), "sha256": fingerprint(output), "scheduled": len(planned),
            "admitted": len(dispatched), "verified": payload["verified_games"], "unresolved": dict(reasons)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "settle", "analyze"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--seconds", type=int, default=0, choices=range(0, 61), metavar="0..60")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    study.pinned_tools(run)
    from kyu_cross_rank_runtime import read

    read(run / "inputs-v1.json", args.inputs_sha256)
    if args.action == "status":
        result = status(run, args.seconds, args.output)
    elif args.action == "settle":
        result = settle(run, args.inputs_sha256)
    elif args.output is None:
        parser.error("Analyze requires a fresh output path")
    else:
        result = analyze(run, args.inputs_sha256, args.output)
    print(json.dumps(result, indent=2))
