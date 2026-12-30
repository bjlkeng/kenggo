"""Play a predeclared schedule and replay every receipt without neural inference."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from multiprocessing.util import Finalize
import os
from pathlib import Path
import time

from kenggo.checkpoints import file_hash, json_hash, save_json
from kenggo.rank_gap_study import ACTIVE, TEN
from kyu_cross_rank_runtime import clock_identity, read, remaining
from kyu_gpu_batch import run_pool
from kyu_gpu_engine import gpu_referee
from kyu_joint_evidence import signatures
from tools import persona_match_gpu as gpu
from tools import persona_matches as design
from tools.persona_play_stats import summarize

CUTOFF = "2026-12-27T17:00:00Z"
BLOCK = 600


def begin_replay():
    global checker
    checker = gpu_referee()
    Finalize(None, checker.close, exitpriority=10)


def verify(path, slot, pin, signature):
    receipt = gpu.replay(path, slot, pin, signature, checker)
    return dict(id=slot["id"], outcome=receipt["result"], verified=receipt["verified"],
                stats=summarize(path, slot, receipt), receipt=signature["receipt_sha256"],
                reason=receipt["reason"], plies=receipt["plies"], status=receipt["status"])


def play_block(path, pin, client, slots, pool, offset, *, cutoff=CUTOFF):
    folder = path / f"block-{offset:05}"
    folder.mkdir()
    batch_start = time.monotonic()
    invocation = os.environ["INVOCATION_ID"]
    plan = dict(**clock_identity(), offset=offset, slots=[s["id"] for s in slots], pin=pin, invocation=invocation)
    block_pin = save_json(folder / "plan.json", plan)
    pending = {}
    rows = {}
    client.calls.clear()

    def collect(wait=False):
        for key, task in list(pending.items()):
            if wait or task.done():
                rows[key] = task.result()
                del pending[key]
        if sum(not r["verified"] for r in rows.values()) > max(3, len(rows) * .05):
            raise ValueError("Too many incomplete games")

    def sign(i, result, pid, cpu):
        collect()
        key = slots[i]["id"]
        if result["id"] != key:
            raise ValueError("Receipt outside the schedule")
        signature = dict(**result, pid=pid, cpu=cpu, plan=block_pin, invocation=invocation)
        save_json(folder / f"{key}.json", signature)
        pending[key] = pool.submit(verify, path, slots[i], pin, signature)
        n = len(rows) + len(pending)
        if n % 10 == 0:
            progress = dict(**clock_identity(), games=offset + n, replayed=offset + len(rows),
                            block_seconds=time.monotonic() - batch_start, failures=sum(not r["verified"] for r in rows.values()))
            save_json(path / "progress.json", progress, replace=True)
            print(progress, flush=True)

    budget = remaining(cutoff) - 90
    if budget < 60:
        raise TimeoutError("No time for another block")
    batch = run_pool(client, gpu.Factory(path, pin, slots), slots, workers=min(TEN.workers, len(slots)),
                     max_batch=1, timeout_s=budget, on_result=sign)
    signs = signatures(batch, slots)
    collect(True)
    for row in slots:
        key = row["id"]
        if read(folder / f"{key}.json")["receipt_sha256"] != signs[key]:
            raise ValueError("Receipt changed since verification")
    if len(rows) != len(slots) or sum(client.calls.values()) != batch["batch_histogram"][1]:
        raise ValueError("Incomplete game or policy accounting")
    data = dict(**clock_identity(), plan=block_pin, execution=batch, controllers=dict(client.calls), rows=rows)
    return save_json(folder / "verified.json", data)


def freeze(stage, slots, settings):
    files = ["tools/persona_matches.py", "tools/persona_match_gpu.py", "tools/run_persona_matches.py",
             "tools/persona_joint_site.py", "tools/persona_full_eval.py", "tools/persona_full.py",
             "tools/persona_scratch.py", "tools/persona_play_stats.py", "tools/persona_data.py", "web/src/wide.json"]
    if stage != "probe":
        files.append("plan/e3_persona_calibration_v1.md")
    return dict(stage=stage, version=1, checkpoint=gpu.site.CHECKPOINT, table=gpu.TABLE,
                profiles=gpu.PROFILES, baseline=gpu.PRIOR_PIN, cpus=list(TEN.cpus), gpu="RTX 3090", cutoff=CUTOFF,
                code={name: file_hash(name) for name in files}, size=len(slots), schedule=json_hash(slots),
                settings=settings, block=BLOCK)


def play(path, stage, slots, settings):
    return execute(path, slots, lambda: freeze(stage, slots, settings))


def execute(path, slots, make_lock):
    started = time.monotonic()
    path.mkdir()
    lock = make_lock()
    stage = lock["stage"]
    pin = save_json(path / "freeze.json", lock)
    save_json(path / "slots.json", slots)
    client, evidence = gpu.preflight(pin)
    save_json(path / "preflight.json", evidence)
    print(stage, "preflight", evidence["references"], evidence["max_logit_error"], pin, flush=True)
    seals, outcomes = {}, {}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"), initializer=begin_replay) as pool:
        for offset in range(0, len(slots), BLOCK):
            if make_lock() != lock or file_hash(path / "freeze.json") != pin:
                raise ValueError("Frozen match code changed")
            block = slots[offset:offset + BLOCK]
            digest = play_block(path, pin, client, block, pool, offset, cutoff=lock["cutoff"])
            name = f"block-{offset:05}/verified.json"
            seals[name] = digest
            outcomes.update({k: r["outcome"] for k, r in read(path / name, digest)["rows"].items()})
    if make_lock() != lock or file_hash(path / "freeze.json") != pin:
        raise ValueError("Frozen match code changed during play")
    if outcomes.keys() != {s["id"] for s in slots} or len(outcomes) != len(slots):
        raise ValueError("Invalid schedule or coverage")
    result = dict(**clock_identity(), pin=pin, preflight=file_hash(path / "preflight.json"),
                  seals=seals, counts=dict(Counter(outcomes.values())), seconds=time.monotonic() - started)
    print(stage, result["seconds"], save_json(path / "complete.json", result), flush=True)
    return outcomes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["probe", "play"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if ACTIVE != TEN or sorted(os.sched_getaffinity(0)) != list(TEN.cpus) or not os.environ.get("INVOCATION_ID"):
        raise RuntimeError("Use the ten-core match service")
    if remaining(CUTOFF) < 600:
        raise TimeoutError("Budget expired")
    if args.action == "probe":
        play(args.directory, "probe", design.probe(), design.BASE)
    else:
        root = args.directory
        root.mkdir()
        slots = design.schedule("screen", 20, 1, design.BASE)
        outcomes = play(root / "screen", "screen", slots, design.BASE)
        settings = design.calibrate(slots, outcomes)
        changed = sum(w != design.BASE[p] for p, w in settings.items())
        screen = root / "screen/complete.json"
        window = remaining(CUTOFF)
        pairs, peers = design.size_holdout(changed, read(screen)["seconds"], window)
        slots = design.holdout(settings, pairs, peers)
        selection = dict(screen=file_hash(screen), settings=settings, changed=changed, pairs=pairs,
                         peer_pairs=peers, window=window, games=len(slots), schedule=json_hash(slots))
        pin = save_json(root / "selection.json", selection)
        print("selection", pin, changed, pairs, peers, len(slots), flush=True)
        play(root / "holdout", "holdout", slots, settings)


if __name__ == "__main__":
    main()
