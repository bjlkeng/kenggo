"""Run a pinned scratch-policy calibration and verify the original games."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import signal
from time import monotonic
import traceback

from kenggo.checkpoints import save_json
from kenggo.rank_gap_study import ACTIVE, CONFIRM, FINE, LIGHT, STEP, WIDE, placement_for, study_for
from joint_continuation.run import GpuMonitor
from kyu_cross_rank_runtime import clock_identity, create, fingerprint, read, remaining
from kyu_gpu_batch import run_pool
from kyu_joint_evidence import signatures
from kyu_joint_runtime import unit_fields
from rank_gap_retrain_games import replay_block, save_result, service_origin, session_lock
from rank_gap_retrain_gpu import RetrainedFactory, warm
from run_kyu_joint import Window
from run_rank_gap_retrain import auxiliary, await_settlement, frozen_root, settled, snapshot, submit
import scratch_light_study
from scratch_light_study import BLOCK, ROOT, totals


def protocol(run):
    if study_for(run) == STEP:
        import step_tune_study
        return step_tune_study
    if study_for(run) == WIDE:
        import wide_search_study
        return wide_search_study
    if study_for(run) == CONFIRM:
        import confirm_12k_study
        return confirm_12k_study
    if study_for(run) == FINE:
        import fine_search_study
        return fine_search_study
    return scratch_light_study


def dispatch(run, stage, slots, client, monitor, window, origin, broker, preflight_pin, pin, progress):
    matches = run / "matches"
    blocks = matches / "blocks" / stage
    blocks.mkdir()
    schedule_pin = fingerprint(run / "schedules" / f"{stage}.json")
    rows = []
    for offset in range(0, len(slots), BLOCK):
        block = 1 + offset // BLOCK
        update = partial(progress, stage=stage, block=block, checked=offset, scheduled=len(slots))
        if not monitor.wait_for_device(window, update):
            raise TimeoutError("Game admission window ended")
        segment = slots[offset:offset + BLOCK]
        if any(os.path.lexists(matches / "games" / s["id"]) for s in segment):
            raise ValueError("A scheduled slot was already attempted")
        folder = blocks / f"{block:04d}"
        folder.mkdir()
        (folder / "receipts").mkdir()
        plan = {**clock_identity(), "stage": stage, "schedule_sha256": schedule_pin, "freeze_sha256": pin,
                "invocation": origin["invocation"], "preflight_sha256": preflight_pin, "offset": offset,
                "slots": [s["id"] for s in segment]}
        create(folder / "plan.json", plan)
        plan_pin = fingerprint(folder / "plan.json")
        update("playing")
        batch = run_pool(client, RetrainedFactory(str(matches), pin, segment, broker), segment, workers=ACTIVE.workers,
                         max_batch=1, timeout_s=max(1, window.left() - 15),
                         on_result=partial(save_result, folder, plan_pin, segment))
        signatures(batch, segment)
        create(folder / "done.json", {**clock_identity(), "plan_sha256": plan_pin, "execution": batch})
        update("checking_block")
        fresh = replay_block(matches, folder, segment, offset, pin, origin["invocation"], broker, preflight_pin)
        create(folder / "verified.json", {"plan_sha256": plan_pin, "done_sha256": fingerprint(folder / "done.json"),
                                           "rows": fresh})
        if (any(r.get("error") or r["placement_ok"] is False for r in fresh)
                or sum(not r["verified"] for r in fresh) > len(fresh) / 10):
            raise ValueError("Block verification or placement failed, or over 10% of games are unverified")
        rows.extend(fresh)
    return rows


def play(run, pin):
    study = protocol(run)
    frozen, design, slots = study.load_inputs(run, pin)
    matches = run / "matches"
    with session_lock(matches):
        origin = service_origin(run, pin)
        create(matches / "origin.json", origin)
        for part in ("blocks", "games"):
            (matches / part).mkdir()
        window = Window(study.GAME_END)
        started = monotonic()

        def progress(phase, **details):
            save_json(matches / "progress.json", {**clock_identity(), "phase": phase, "freeze_sha256": pin,
                      "invocation": origin["invocation"], **details}, replace=True)

        def stop(reason, **details):
            create(matches / "production-stop.json", {**clock_identity(), "reason": reason, "freeze_sha256": pin,
                   "invocation": origin["invocation"], "wall_s": monotonic() - started, **details})
            progress("stopped", reason=reason)

        def signal_stop(number, frame):
            raise SystemExit(128 + number)

        previous = signal.signal(signal.SIGTERM, signal_stop)
        try:
            with GpuMonitor(matches, origin["process"]["cgroup"]) as monitor:
                if not monitor.wait_for_device(window, progress):
                    return stop("game_deadline")
                progress("warming_gpu")
                client, preflight = warm(frozen, pin, origin)
                create(matches / "gpu-preflight.json", preflight)
                run_stage = partial(dispatch, run, client=client, monitor=monitor, window=window, origin=origin,
                                    broker=preflight["broker"], preflight_pin=fingerprint(matches / "gpu-preflight.json"),
                                    pin=pin, progress=progress)
                reason = study.play_stages(run, pin, frozen, design, slots, run_stage, progress)
            stop(reason)
        except BaseException as exc:
            reason = "game_deadline" if window.left() <= 20 else "interrupted"
            stop(reason, error=repr(exc), traceback=traceback.format_exc())
            if reason != "game_deadline":
                raise
        finally:
            signal.signal(signal.SIGTERM, previous)


def verification_job(run, pin):
    if study_for(run) == STEP:
        from report_step_tune import publish
        print(publish(run, *protocol(run).verify(run, pin)), flush=True)
        return
    if study_for(run) == WIDE:
        from report_wide_search import publish
        print(publish(run, *protocol(run).verify(run, pin)), flush=True)
        return
    if study_for(run) == CONFIRM:
        from report_confirm_12k import publish
        print(publish(run, *protocol(run).verify(run, pin)), flush=True)
        return
    if study_for(run) == FINE:
        from report_fine_search import publish
        print(publish(run, *protocol(run).verify(run, pin)), flush=True)
        return
    from report_scratch_light import publish
    from verify_scratch_light import verify
    design, selection, slots, rows = verify(run, pin)
    print(publish(run, design, selection, slots, rows), flush=True)


def launch(run, phase, pin):
    freeze = read(run / "matches/freeze.json", pin)
    source_pin = freeze["source_sha256"]
    root = frozen_root(run, "matches", source_pin)
    gpu = phase == "matches"
    seconds = int(remaining(protocol(run).GAME_END if gpu else protocol(run).REPORT_END))
    if seconds <= 20:
        raise ValueError("The original study window has ended")
    if not gpu:
        read(run / "operations/started-matches.json")
    python = root / (".cache/venvs/cuda/bin/python" if gpu else ".venv/bin/python")
    args = [python, root / "tools/run_scratch_light.py", "play" if gpu else "queue", run, "--freeze-sha256", pin]
    submit(run, phase, root, source_pin, list(map(str, args)), seconds, pin)


def queue(run, pin):
    frozen = read(run / "matches/freeze.json", pin)
    root = frozen_root(run, "matches", frozen["source_sha256"])
    if root != ROOT or os.environ.get("INVOCATION_ID") != unit_fields(study_for(run).unit("queue")).get("InvocationID"):
        raise ValueError("Use the submitted CPU queue")
    await_settlement(run, "matches")
    command = [root / ".venv/bin/python", root / "tools/run_scratch_light.py", "verify", run, "--freeze-sha256", pin]
    timeout = int(remaining(protocol(run).REPORT_END)) - 30
    if timeout <= 0:
        raise ValueError("Reporting window ended after retaining production costs")
    auxiliary(run, root, "replay-and-publish-v1", command, timeout)


def status(run):
    matches = run / "matches"
    result = {}
    for phase in ("matches", "queue"):
        unit = unit_fields(study_for(run).unit(phase))
        result[phase] = {k: unit.get(k) for k in ("SubState", "MainPID", "InvocationID", "CPUUsageNSec", "Result")}
    for key in ("progress", "production-stop", "service-costs"):
        path = matches / f"{key}.json"
        if path.exists():
            data = read(path)
            result[key] = {k: v for k, v in data.items() if k not in ("systemd", "traceback")}
    for stage in protocol(run).STAGE_COUNTS:
        result[stage + "_verified_blocks"] = sum(1 for _ in (matches / "blocks" / stage).glob("*/verified.json"))
    if study_for(run) in (FINE, WIDE, STEP):
        result["shortlist_exists"] = (run / "shortlist.json").exists()
    if study_for(run) != CONFIRM:
        result["selection_exists"] = (run / "selection.json").exists()
    result["published"] = (run / "publication-v1/manifest.json").exists()
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "freeze", "prepare", "launch-matches", "launch-queue",
                                           "play", "queue", "verify", "status", "settle"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--tree")
    parser.add_argument("--source-sha256")
    parser.add_argument("--freeze-sha256")
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    if (run.name not in (LIGHT.name, FINE.name, CONFIRM.name, WIDE.name, STEP.name) or run.parent != (ROOT / "runs").resolve()
            or tuple(sorted(os.sched_getaffinity(0))) != placement_for(run).cpus
            or args.action in ("play", "queue", "verify") and ACTIVE != placement_for(run)):
        parser.error("Use this study’s own run, service and allocated CPUs")
    if args.action == "snapshot":
        print(snapshot(run, "matches", args.tree))
    elif args.action == "freeze":
        root = frozen_root(run, "matches", args.source_sha256)
        auxiliary(run, root, "freeze-v1", [root / ".venv/bin/python", root / "tools/run_scratch_light.py", "prepare",
                                          run, "--source-sha256", args.source_sha256], 1200)
        print(fingerprint(run / "matches/freeze.json"))
    elif args.action == "prepare":
        print(protocol(run).prepare(run, args.source_sha256))
    elif args.action == "status":
        status(run)
    elif args.action == "settle":
        for phase in ("matches", "queue"):
            record = settled(run, phase)
            print(phase, record["cpu_seconds"] if record else "pending")
    elif not args.freeze_sha256 or len(args.freeze_sha256) != 64:
        parser.error("Supply the independently recorded game freeze SHA-256")
    elif args.action.startswith("launch-"):
        launch(run, args.action.removeprefix("launch-"), args.freeze_sha256)
    else:
        {"queue": queue, "play": play, "verify": verification_job}[args.action](run, args.freeze_sha256)


if __name__ == "__main__":
    main()
