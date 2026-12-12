"""Freeze and run the 100-game evaluation of the existing light direct rule."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


NAME = "e4-light-direct-100-2026-12-11"
UNIT = "kenggo-e4-light-direct-100-20261211.service"
PARENT = "e4-joint-calibration-2026-12-06"
INTERIM = "e4-joint-calibration-2026-12-07-continuation"
LAST = "e4-joint-calibration-2026-12-10-resume"
FREEZE = "8a40057aacf99b1c91320d50b6e49ece2850d77636dca45991ed641b286503c1"
SUMMARY = "54ef62986e777b9196d66669f4d93d3b4808d09aff9ef284a53e3fa00aa204cf"
REQUEST = "d8fdb86c2189e447900f2a9445b57f050e156c52feff476a1350097b7039f8ad"
CUTOFF = "2026-12-12T15:37:00Z"
METHOD = "direct_light"
PAIRS = 50
OFFSET = 4


def pinned_tools(run):
    import hashlib
    import json

    path = run.parent / LAST / "launch-request.json"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != REQUEST:
        raise ValueError("Prior engine launch record differs")
    request = json.loads(data)
    engine = Path(request["working_directory"])
    control = Path(request["resumed_checkout"])
    sys.path[:0] = [str(engine / "tools"), str(engine / "src"), str(control / "tools")]
    from kyu_joint_schedule import CONFIG, ROOT, fingerprint, source_identity

    actual = subprocess.check_output(["git", "-C", str(control), "rev-parse", "HEAD", "HEAD^{tree}"],
                                     text=True).splitlines()
    dirty = subprocess.check_output(["git", "-C", str(control), "status", "--porcelain"], text=True)
    if (engine != ROOT or source_identity() != request["source"] or dirty or
            actual != [request["resumed_source"]["commit"], request["resumed_source"]["tree"]]):
        raise ValueError("Game engine or GPU monitor source differs")
    return request, fingerprint(CONFIG)


def fixed_slots(frozen):
    from kyu_joint_schedule import make_slots

    return make_slots(frozen, "confirm", [METHOD], PAIRS, offset=OFFSET)


def audit(run, frozen):
    from kyu_cross_rank_runtime import read
    from kyu_joint_evidence import admitted
    from kyu_joint_schedule import IDENTITIES, digest
    from kyu_joint_statistics import CELLS

    history = read(run.parent / LAST / "publication/summary-v3.json", SUMMARY)
    old = admitted(run.parent / PARENT, frozen, FREEZE) + admitted(run.parent / LAST, frozen, FREEZE)
    ids = {s["id"] for s in old}
    if (len(ids) != len(old) or ids != {r["id"] for r in history["original_games"]}
            or history["screen_lock"]["selected"] != METHOD):
        raise ValueError("Historical admissions or selected method differ")
    slots = fixed_slots(frozen)
    new_ids = {s["id"] for s in slots}
    previous_openings = {s["opening"] for s in old}
    new_openings = {s["opening"] for s in slots}
    new_seeds = [seed for s in slots for seed in s["seeds"].values()]
    previous_seeds = {seed for s in old for seed in s["seeds"].values()}
    colors = Counter((s["panel"], s["edge"], s["stronger_color"]) for s in slots)
    expected = {(panel, edge, color): PAIRS for panel, edge in CELLS for color in ("B", "W")}
    if (len(new_ids) != 2300 or len(slots) != 2300 or new_ids & ids or colors != expected
            or new_openings != set(range(23, 73)) or previous_openings & new_openings
            or len(set(new_seeds)) != 4600 or previous_seeds.intersection(new_seeds)):
        raise ValueError("Wrong matchup, repeated seed, opening or slot")
    old_deck = [o for o in frozen["openings"] if o["opening"] in previous_openings]
    deck = [o for o in frozen["openings"] if o["opening"] in new_openings]
    cohorts = Counter(o["cohort"] for o in deck)
    if sorted(cohorts.values()) != [25, 25]:
        raise ValueError("Unbalanced opening cohorts")
    for key in IDENTITIES:
        new = {o[key] for o in deck}
        if len(new) != PAIRS or new.intersection(o[key] for o in old_deck):
            raise ValueError(f"Opening overlap for {key}")
    for folder in (PARENT, INTERIM, LAST):
        if new_ids.intersection(d.name for d in (run.parent / folder / "games").iterdir()):
            raise ValueError("New schedule contains a previously attempted game")
    return slots, {"previous_scheduled": len(old), "previous_confirm": sum(s["stage"] == "confirm" for s in old),
                   "method": METHOD, "games": len(slots), "pairs_per_matchup": PAIRS,
                   "opening_first": min(new_openings), "opening_last": max(new_openings), "cohorts": dict(cohorts),
                   "distinct_player_seeds": len(new_seeds), "overlapping_ids_seeds_or_openings": 0,
                   "slots_sha256": digest(slots)}


def copy_new(source, dest):
    with source.open("rb") as inp, dest.open("xb") as out:
        shutil.copyfileobj(inp, out)


def prepare(run):
    previous, config_pin = pinned_tools(run)
    from kyu_cross_rank_runtime import CPUS, clock_identity, create, fingerprint, read
    from kyu_joint_human import human_inputs

    parent = run.parent / PARENT
    frozen = read(parent / "freeze.json", FREEZE)
    if (frozen["config_sha256"] != config_pin or frozen["human_inputs"] != human_inputs()
            or frozen["source"] != previous["source"] or frozen["protocol"]["four_core_affinity"] != CPUS):
        raise ValueError("Frozen network inputs, source or configuration differ")
    engine = Path(previous["working_directory"])
    for path, expected in frozen["human_inputs"]["files"].items():
        if fingerprint(engine / path) != expected:
            raise ValueError(f"Changed Human SL asset {path}")
    for key in ("checkpoint", "gpu_referee"):
        item = frozen[key]
        if fingerprint(engine / item["path"]) != item["sha256"]:
            raise ValueError(f"Changed {key}")
    slots, evidence = audit(run, frozen)
    plan = run.parent.parent / "plan/e4_light_direct_100_v1.md"
    run.mkdir()
    copy_new(parent / "freeze.json", run / "freeze.json")
    copy_new(Path(__file__), run / "study.py")
    create(run / "schedule-v1.json", {"audit": evidence, "slots": [s["id"] for s in slots]})
    design = {**clock_identity(), "schema": "e4_light_direct_100_inputs_v1", "bead": "kenggo-0nb.10",
              "game_engine": previous["source"], "gpu_monitor": previous["resumed_source"],
              "freeze_sha256": FREEZE, "previous_summary_sha256": SUMMARY, "previous_launch_sha256": REQUEST,
              "controller_sha256": fingerprint(run / "study.py"), "plan_sha256": fingerprint(plan),
              "schedule_file_sha256": fingerprint(run / "schedule-v1.json"), "schedule": evidence,
              "config_sha256": config_pin, "checkpoint": frozen["checkpoint"], "gpu_referee": frozen["gpu_referee"],
              "workers": 4, "policy_batch": 1, "cpu_affinity": CPUS, "gpu": frozen["protocol"]["gpu"],
              "precision": "FP32", "game_cutoff_utc": CUTOFF, "bootstrap_replicates": 20000}
    create(run / "inputs-v1.json", design)
    print(fingerprint(run / "inputs-v1.json"))


def launch(run, pin):
    previous, _ = pinned_tools(run)
    from kyu_cross_rank_runtime import clock_identity, create, fingerprint, read, remaining
    from kyu_joint_runtime import PROPERTIES, unit_fields

    design = read(run / "inputs-v1.json", pin)
    if (fingerprint(run / "study.py") != design["controller_sha256"]
            or unit_fields(UNIT).get("LoadState") != "not-found"
            or any((run / name).exists() for name in ("launch-request.json", "origin.json", "games"))):
        raise ValueError("Controller changed or this study was already submitted")
    seconds = int(remaining(CUTOFF))
    if seconds <= 30:
        raise ValueError("Game window has closed")
    argv = [previous["argv"][0], str(run / "study.py"), "play", str(run), "--inputs-sha256", pin]
    cmd = ["systemd-run", "--user", "--unit=" + UNIT, "--working-directory=" + previous["working_directory"],
           *["--property=" + prop for prop in PROPERTIES], f"--property=RuntimeMaxSec={seconds}s",
           *[f"--setenv={k}={v}" for k, v in previous["environment"].items()], *argv]
    create(run / "launch-request.json", {**clock_identity(), "inputs_sha256": pin, "argv": argv,
                                         "unit": UNIT, "command": cmd})
    subprocess.run(cmd, check=True)


@contextmanager
def gpu_lock(run):
    with (run.parent / ".kenggo-gpu.lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def play(run, pin):
    previous, config_pin = pinned_tools(run)
    from kyu_cross_rank_runtime import CPUS, clock_identity, create, fingerprint, process_identity, read
    from kyu_joint_runtime import unit_fields
    from run_kyu_joint import Study, Window
    from joint_continuation.run import GpuMonitor, warm_policy

    design = read(run / "inputs-v1.json", pin)
    schedule = read(run / "schedule-v1.json", design["schedule_file_sha256"])
    frozen = read(run / "freeze.json", FREEZE)
    request = read(run / "launch-request.json")
    unit = unit_fields(UNIT)
    ident = process_identity(os.getpid())
    invocation = os.environ.get("INVOCATION_ID")
    if (not invocation or unit.get("InvocationID") != invocation or unit.get("MainPID") != str(os.getpid())
            or ident["cgroup"] != unit.get("ControlGroup") or Path(ident["cgroup"]).name != UNIT
            or unit.get("Restart") != "no" or unit.get("KillMode") != "control-group"
            or unit.get("CPUQuotaPerSecUSec") != "4s" or unit.get("CPUAffinity") != "0-3 6-9"
            or unit.get("CPUAccounting") != "yes" or unit.get("RemainAfterExit") != "yes"
            or ident["affinity"] != CPUS or request["argv"] != ident["argv"] or request["inputs_sha256"] != pin
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"
            or config_pin != design["config_sha256"] or frozen["source"] != previous["source"]
            or fingerprint(Path(__file__)) != design["controller_sha256"]):
        raise RuntimeError("Service identity, source, resources or launch pin differs")
    slots, evidence = audit(run, frozen)
    if (evidence != design["schedule"] or evidence != schedule["audit"]
            or schedule["slots"] != [s["id"] for s in slots]):
        raise ValueError("Schedule differs from prelaunch freeze")
    origin = {**clock_identity(), "freeze_sha256": FREEZE, "inputs_sha256": pin, "invocation": invocation,
              "process": ident, "systemd": unit, "launch_request_sha256": fingerprint(run / "launch-request.json")}

    class FixedStudy(Study):
        def __init__(self):
            self.run, self.pin, self.frozen, self.config = run, FREEZE, frozen, frozen["protocol"]
            self.origin, self.game_window = origin, Window(CUTOFF)
            self.block = self.admitted = self.verified = 0
            self.client = None

    with gpu_lock(run):
        for name in ("games", "blocks", "schedules", "invocations"):
            (run / name).mkdir()
        create(run / "origin.json", origin)
        create(run / "invocations" / (invocation + ".json"), origin)
        study = FixedStudy()
        with GpuMonitor(run, ident["cgroup"]) as monitor:
            try:
                if not monitor.wait_for_device(study.game_window, study.progress):
                    return study.stop("game_deadline")
                study.progress("warming_gpu")
                study.client = warm_policy(run, FREEZE, invocation, study.config)
                for i in range(0, PAIRS, 2):
                    if not monitor.wait_for_device(study.game_window, study.progress):
                        return study.stop("game_deadline")
                    chunk, rows = study.play(f"pairs-{i+1:02d}-{i+2:02d}", "confirm", [METHOD], 2, OFFSET+i)
                    if [s["id"] for s in chunk] != schedule["slots"][i*46:(i+2)*46]:
                        raise ValueError("Dispatched different slots from the signed design")
                    if len(rows) != len(chunk):
                        return study.stop("game_deadline")
                study.stop("schedule_finished")
            except Exception:
                create(run / "invocations" / (invocation + ".error"), {**clock_identity(),
                       "traceback": traceback.format_exc()})
                study.stop("interrupted")
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "launch", "play"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--inputs-sha256")
    args = parser.parse_args()
    root = args.run.resolve()
    if root.name != NAME or root.parent.name != "runs":
        parser.error("Expected the new study's own run directory")
    if args.stage == "prepare":
        prepare(root)
    elif not args.inputs_sha256 or len(args.inputs_sha256) != 64:
        parser.error("Pass the input manifest SHA256")
    elif args.stage == "launch":
        launch(root, args.inputs_sha256)
    else:
        play(root, args.inputs_sha256)
