"""Measure CUDA pass checks and endgame judging while replaying six archived Go games."""

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import multiprocessing
from multiprocessing.util import Finalize
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from sgfmill import sgf

from kenggo.adjudication import adjudicate, adjudicate_empirical, judge_pass
from kenggo.checkpoints import file_hash, read_json
from kenggo.rank_gap_study import ACTIVE
from kenggo.go import Game, PASS, digest
from kenggo.match_sgf import export_match_sgf, replay_match_sgf
from kenggo.rollout_pilot import _native_prefix
from kenggo.rollout_search import OneVisitScorer
from kyu_gpu_engine import PROFILE_SHA256, gpu_referee
from kyu_gpu_route_probe import RANKS, ROOT, sample, save


RELEASE = ROOT / "manifests/e4_cross_rank_preflight_v1.json"
RELEASE_SHA256 = "479e2a4ca3157b9b1c13c4c44bf0bd6f9bf5ed1de3b8a6fc76cba40bad99757e"
BASELINE = Path("runs/e4-cross-rank-preflight-2026-12-05/judge-v1")
AFFINITY = set(ACTIVE.cpus)
END_FIELDS = ("kind", "reason", "winner", "white_minus_black_halfpoints")


def utc():
    return datetime.now(timezone.utc).isoformat()


def pass_result(entry):
    actual = entry["empirical"] or entry["exact"]
    return (entry["ply"], entry["color"], entry["exact"]["snapshot"], entry["exact"]["verdict"],
            entry["exact"]["reason"], actual["verdict"], actual["reason"])


def sources():
    release = read_json(RELEASE, RELEASE_SHA256)
    pins = {item["path"]: item["sha256"] for item in release["evidence_files"]}
    selected = {}
    for row, record in sample():
        rank = row["rank"]
        evidence_path = BASELINE / f"{rank}-evidence.json"
        evidence = read_json(ROOT / evidence_path, pins[str(evidence_path)])
        path = BASELINE / f"{rank}.sgf"
        if file_hash(ROOT / path) != pins[str(path)]:
            raise ValueError("Archived GPU SGF differs from the sealed release")
        root = sgf.Sgf_game.from_bytes((ROOT / path).read_bytes()).get_root()
        serialized = json.loads(base64.b64decode(root.get_raw("KGS"), validate=True))
        moves = record["state"]["moves"]
        if (evidence["native"]["snapshot"] != record["snapshot"] or evidence["native"]["actions"] != len(moves)
                or [entry["ply"] for entry in evidence["passes"]] != [i for i, (_, a) in enumerate(moves) if a == PASS]):
            raise ValueError("Archived pass or native evidence differs from its source")
        ending = serialized["ending"]
        old_result = {key: ending["outcome"][key] for key in END_FIELDS}
        selected[rank] = {
            "rank": rank, "color": row["color"], "record": row["record"], "moves": moves,
            "native": evidence["native"], "passes": [pass_result(p) for p in evidence["passes"]],
            "ending": {"status": ending["status"], **old_result},
        }
    if list(selected) != list(RANKS):
        raise ValueError("Incomplete frozen judge sample")
    return selected


def affinities(pid):
    masks = set()
    for thread in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            mask = tuple(sorted(os.sched_getaffinity(int(thread.name))))
        except ProcessLookupError:
            continue
        if not mask or not set(mask) <= AFFINITY:
            raise ValueError("Judge worker escaped the assigned CPU set")
        masks.add(mask)
    if not masks:
        raise ValueError("Missing live judge process affinity")
    return sorted(masks)


def init_worker(games, barrier):
    global referee, ready_barrier, source_games, identity
    ready_barrier = barrier
    source_games = games
    referee = gpu_referee()
    Finalize(None, referee.close, exitpriority=10)
    empty = Game.new()
    OneVisitScorer(referee)(empty)
    _native_prefix(referee, {"slot": {"candidate_color": None}, "state": {"moves": []}})
    if referee.profile.sha256 != PROFILE_SHA256 or not referee.analysis.cuda_device_verified:
        raise ValueError("The pinned FP32 GPU did not verify")
    pids = {"worker": os.getpid(), "cuda_engine": referee.analysis.process.pid, "native": referee.native.process.pid}
    identity = {"pids": pids, "affinities": {name: affinities(pid) for name, pid in pids.items()},
                "device": referee.settings["cuda_device_name"]}


def ready():
    ready_barrier.wait(timeout=90)
    return identity


def play_saved(rank, output):
    source = source_games[rank]
    started = perf_counter()
    cpu = referee._cpu()
    game = Game.new(candidate_color=source["color"])
    passes = []
    for color, action in source["moves"]:
        if action == PASS:
            before = perf_counter()
            exact = judge_pass(game)
            empirical = referee.judge_pass(game) if exact.verdict == "unjudgeable" else None
            passes.append({"ply": len(game.moves), "color": color, "exact": asdict(exact),
                           "empirical": asdict(empirical) if empirical else None, "wall_s": perf_counter() - before})
        game = game.play(color, action)
    if game.snapshot != source["native"]["snapshot"]:
        raise ValueError("Replay departed from the archived game")

    before = perf_counter()
    judged = game
    if game.status == "pending_adjudication":
        judged, _ = adjudicate(game)
        if judged.status != "resolved":
            judged, _ = adjudicate_empirical(game, referee)
    end_s = perf_counter() - before
    before = perf_counter()
    native = _native_prefix(referee, {"slot": {"candidate_color": source["color"]}, "state": {"moves": source["moves"]}})
    metadata = {"purpose": "timing_only", "archived_record": source["record"]["sha256"]}
    filename = output / f"{rank}.sgf"
    with filename.open("xb") as stream:
        stream.write(export_match_sgf(judged, metadata=metadata))
    allowed = set()
    if judged.outcome and judged.outcome.kind == "empirical_score":
        allowed.add(digest(json.loads(judged.outcome.evidence)))
    encoded = filename.read_bytes()
    replay = replay_match_sgf(encoded, authorized_hashes=allowed, empirical_referee=referee, expected_metadata=metadata)
    if replay != judged or native["actions"] != len(game.moves) or native["snapshot"] != game.snapshot:
        raise ValueError("Archived game failed native or SGF verification")
    verify_s = perf_counter() - before
    ending = {"status": judged.status, **{k: getattr(judged.outcome, k, None) for k in END_FIELDS}}
    same_passes = [pass_result(p) for p in passes] == source["passes"]
    same_native = native == source["native"]
    same_ending = ending == source["ending"]
    evidence = output / f"{rank}-evidence.json"
    save(evidence, {"passes": passes, "native": native, "ending": ending})
    result = {"rank": rank, "pid": os.getpid(), "plies": len(game.moves), "pass_count": len(passes),
              "pass_s": sum(p["wall_s"] for p in passes), "end_s": end_s, "verify_s": verify_s,
              "record": source["record"], "sgf_sha256": sha256(encoded).hexdigest(),
              "evidence_sha256": file_hash(evidence), "ending": ending,
              "same_passes": same_passes, "same_native": same_native, "same_ending": same_ending,
              "wall_s": perf_counter() - started, "cpu_s": referee._cpu() - cpu}
    save(output / f"{rank}-cost.json", result)
    return result


def measured_round(games, order, repeat, workers, directory):
    directory.mkdir()
    ctx = multiprocessing.get_context("spawn")
    start = perf_counter()
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=init_worker,
                             initargs=(games, ctx.Barrier(workers))) as executor:
        futures = [executor.submit(ready) for _ in range(workers)]
        identities = [f.result(timeout=120) for f in futures]
        if len({v["pids"]["worker"] for v in identities}) != workers:
            raise ValueError("Failed to warm each judging worker")
        before = perf_counter()
        futures = [executor.submit(play_saved, rank, directory) for rank in order]
        rows = [f.result(timeout=240) for f in futures]
        finished = perf_counter()
    if ([r["rank"] for r in rows] != order or len(set(order)) != len(order)
            or len({r["pid"] for r in rows}) != workers):
        raise ValueError("Missing, repeated, or undispatched judging work")
    result = {"workers": workers, "repeat": repeat, "order": order, "identities": identities,
              "startup_s": before - start, "wall_s": finished - before, "shutdown_s": perf_counter() - finished,
              "sum_game_wall_s": sum(r["wall_s"] for r in rows), "sum_game_cpu_s": sum(r["cpu_s"] for r in rows),
              "sum_pass_s": sum(r["pass_s"] for r in rows), "pass_count": sum(r["pass_count"] for r in rows),
              "games": rows, "equivalent": all(r["same_passes"] and r["same_native"] and r["same_ending"] for r in rows)}
    save(directory / "receipt.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true", help="Time only the first archived game with one worker")
    args = p.parse_args()
    if set(os.sched_getaffinity(0)) != AFFINITY or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        p.error("Run on CPU 0-3,6-9 with CUDA_VISIBLE_DEVICES=0")
    args.output.mkdir(parents=True, exist_ok=False)
    games = sources()
    plans = []
    for i in range(1 if args.smoke else 5):
        order = list(RANKS[i:] + RANKS[:i]) if not args.smoke else [RANKS[0]]
        modes = (1,) if args.smoke else ((1, 4) if i % 2 == 0 else (4, 1))
        for workers in modes:
            plans.append({"repeat": i + 1, "workers": workers, "order": order})
    save(args.output / "schedule.json", {"start": utc(), "release": RELEASE_SHA256, "referee": PROFILE_SHA256,
          "tool_sha256": file_hash(__file__), "cgroup": Path("/proc/self/cgroup").read_text().strip(),
          "invocation": os.environ.get("INVOCATION_ID"), "affinity": sorted(os.sched_getaffinity(0)), "source_records": {k: v["record"] for k, v in games.items()},
          "schedule": plans, "scope": "Archived moves only. Warm shared-wall time includes dispatch, moves, both players' pass checks, final judging, native verification, SGF/evidence file I/O and return. Startup and shutdown are separate. A game retains one worker and referee while it runs."})
    receipts = []
    try:
        for plan in plans:
            name = f"repeat-{plan['repeat']}-workers-{plan['workers']}"
            result = measured_round(games, directory=args.output / name, **plan)
            receipts.append({"path": name + "/receipt.json", "sha256": file_hash(args.output / name / "receipt.json"),
                             **{k: v for k, v in result.items() if k not in ("games", "identities")}})
            print(name, f"{result['wall_s']:.2f}s", f"equivalent={result['equivalent']}", flush=True)
    except BaseException as exc:
        save(args.output / "failure.json", {"time": utc(), "error": repr(exc), "complete_receipts": receipts})
        raise
    modes = sorted({r["workers"] for r in receipts})
    save(args.output / "result.json", {"completed": True, "end": utc(), "receipts": receipts,
         "median_makespan_s": {n: median(r["wall_s"] for r in receipts if r["workers"] == n) for n in modes},
         "equivalent": all(r["equivalent"] for r in receipts)})


if __name__ == "__main__":
    main()
