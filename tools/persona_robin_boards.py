"""Measure player choice probabilities on identical reference-game positions."""

import argparse
from collections import Counter
import gzip
import json
import os

import numpy as np

from kenggo.checkpoints import file_hash, json_hash, save_json
from kenggo.go import Game
from kenggo.rollout_search import OneVisitScorer, RankedPolicy, SearchBudget, decision_rng, search_move
from kyu_cross_rank_runtime import clock_identity, read
from tools import persona_calibration as calibration
from tools import persona_robin as tournament
from tools import persona_robin_recovery as recovery

RUN = tournament.RUN
PROBES = RUN / "boards"
SCHEDULE = "1d04226eda62632ba26d55c59a8a93230a760b6b43bfeb2856d79ae5924205c3"
PREFIXES = (4, 11, 30, 61, 100, 151)
METRICS = ("policy", "top", "deployed", "standard", "mix_only")
LEFT, RIGHT = np.triu_indices(10, 1)
gpu = tournament.runner.gpu
design = tournament.design


def completion(n):
    folder = recovery.STOP if n == 6 else RUN / f"round-{n}"
    return folder / "complete.json"


def inputs():
    return {str(n): file_hash(completion(n)) for n in tournament.ROUNDS}


def matches(pins):
    record = read(RUN / "schedule.json", SCHEDULE)
    if tournament.manifest() != record or inputs() != pins:
        raise ValueError("The scheduled or completed matches changed")
    for n in tournament.ROUNDS:
        root = RUN / f"round-{n}"
        done = read(completion(n), pins[str(n)])
        slots = tournament.schedule(n, record["settings"])
        lock = tournament.freeze(n, slots, record["settings"])
        if not done["pin"] == record["rounds"][str(n)] == json_hash(lock):
            raise ValueError("Wrong match inputs")
        if n == 6:
            check, rows = recovery.combined(slots, record["settings"], done["hashes"])
            if check != done:
                raise ValueError("Wrong interrupted-round summary")
        else:
            rows = calibration.verified_records(root, slots, lock, done)
        yield n, done, slots, rows


def positions(n, slots, rows):
    for slot in slots:
        if set(slot["players"].values()) != set(design.ANCHORS):
            continue
        key = slot["id"]
        if not rows[key]["verified"]:
            continue
        path = recovery.game_root(n, key) / "games" / key
        receipt = read(path / "receipt.json", rows[key]["receipt"])
        if any(file_hash(path / f) != h for f, h in receipt["artifacts"].items()):
            raise ValueError("Reference game changed")
        with gzip.open(path / "game.json.gz") as stream:
            record = json.load(stream)
        moves = [json.loads(line) for line in (path / "moves.jsonl").read_bytes().splitlines()]
        game = Game.new(candidate_color=slot["stronger_color"])
        for ply, decision in enumerate(record["decisions"]):
            if ply > PREFIXES[-1]:
                break
            if (game.status != "playing" or game.snapshot != decision["snapshot"]
                    or moves[ply] != [decision["color"], decision["action"]]):
                raise ValueError("Reference turn differs from replay")
            if ply in PREFIXES:
                yield f"{key}-{ply}", slot, game
            game = game.play(*moves[ply])


def actions(game, probabilities, leads, scorer=None):
    def cached(state):
        key = state.snapshot
        if key not in leads:
            if scorer is None:
                raise ValueError("Missing one-visit score")
            leads[key] = scorer(state)
        return leads[key]

    picked = [int(np.argmax(probabilities))]
    for width in (5, 8):
        budget = SearchBudget(simulations=width, depth=1, width=width)
        action, trace = search_move(game, lambda _: probabilities, cached, budget, decision_rng(0, game))
        if trace["policy_calls"] != 1 or action != gpu.cross.choose_for_margin(trace, 0):
            raise ValueError("Expected one-ply search with no margin")
        picked.append(action)
    return picked


def distributions(policy, choices, mixes):
    weights = np.broadcast_to(mixes, (len(policy), 4)) / 1000
    result = policy * weights[:, :1]
    np.add.at(result, (np.arange(len(policy))[:, None], choices), weights[:, 1:])
    if not np.allclose(result.sum(axis=1), 1, rtol=0, atol=1e-10) or result.min() < 0:
        raise ValueError("Invalid choice probabilities")
    return result


def distances(p):
    return np.abs(p[LEFT] - p[RIGHT]).sum(axis=1) / 2


def compare(policy, choices, mixes, standard):
    varied = distributions(policy, choices, mixes)
    fixed = distributions(policy, choices, standard)
    only = np.mean([distances(distributions(np.broadcast_to(p, policy.shape), c, mixes))
                    for p, c in zip(policy, choices, strict=True)], axis=0)
    return np.column_stack([distances(policy), choices[LEFT, 0] != choices[RIGHT, 0],
                            distances(varied), distances(fixed), only])


def clear(checker, key):
    command = {"id": key, "action": "clear_cache"}
    limits = dict(checker.settings["limits"], wall_seconds=15, cpu_seconds=8)
    budget = gpu.cross._Budget(limits, checker._cpu)
    if checker._call("analysis", command, budget, {"calls": []}, 0) != command:
        raise RuntimeError("Search cache did not reset")


def freeze(pins):
    return dict(schedule=SCHEDULE, rounds=pins, prefixes=list(PREFIXES), source=file_hash(__file__))


def run(pin):
    start = clock_identity()
    pins = inputs()
    lock = freeze(pins)
    if (json_hash(pins) != pin or not os.environ.get("INVOCATION_ID")
            or set(os.sched_getaffinity(0)) != set(range(10))):
        raise ValueError("Use the pinned ten-core service")
    PROBES.mkdir()
    snapshot = save_json(PROBES / "freeze.json", lock)
    client, evidence = gpu.preflight(snapshot)
    data = {}
    with gpu.cross.gpu_referee() as checker:
        identity = gpu.cross._identity(checker, gpu.site.CHECKPOINT)
        scorer = OneVisitScorer(checker)
        for n, _, slots, rows in matches(pins):
            for key, slot, game in positions(n, slots, rows):
                rank = slot["rank"]
                clear(checker, key)
                leads, policies, picks = {}, [], []
                for code in design.LETTERS:
                    controller = gpu.Controller(client, design.player_id(rank, code))
                    p = RankedPolicy(controller, rank)(game)
                    policies.append(p)
                    picks.append(actions(game, p, leads, scorer))
                row = dict(rank=rank, snapshot=game.snapshot, policies=policies, choices=picks, leads=leads)
                data[key] = save_json(PROBES / f"{key}.json", row)
            print(n, len(data), scorer.sequence, clock_identity()["utc"])
        if identity != gpu.cross._identity(checker, gpu.site.CHECKPOINT) or lock != freeze(inputs()):
            raise ValueError("Change during common-position study")
    result = dict(start=start, end=clock_identity(), freeze=snapshot, identity=identity, preflight=evidence,
                  queries=scorer.sequence, calls={str(k): v for k, v in client.calls.items()}, data=data)
    print(save_json(PROBES / "complete.json", result))


def verify(pin, rounds):
    done = read(PROBES / "complete.json", pin)
    if read(PROBES / "freeze.json", done["freeze"]) != freeze(inputs()):
        raise ValueError("Wrong probe inputs")
    gpu.cross._check_identity(done["identity"], gpu.site.CHECKPOINT)
    check = done["preflight"]
    if (check["freeze_sha256"] != done["freeze"] or check["table"] != gpu.TABLE
            or check["joint"] != gpu.site.CHECKPOINT or check["profiles"] != gpu.PROFILES
            or check["max_logit_error"] >= .001 or check["references"] != 138):
        raise ValueError("Wrong probe preflight")
    settings = read(RUN / "schedule.json", SCHEDULE)["settings"]
    calls, queries, seen = Counter(), 0, set()
    for n, _, slots, rows in rounds:
        for key, slot, game in positions(n, slots, rows):
            row = read(PROBES / f"{key}.json", done["data"][key])
            seen.add(key)
            rank = slot["rank"]
            policy = np.array(row["policies"])
            leads = row["leads"]
            queries += len(leads)
            if (game.snapshot != row["snapshot"] or row["rank"] != rank or policy.shape != (10, 362)
                    or [actions(game, p, leads) for p in policy] != row["choices"]):
                raise ValueError("Common-position decision mismatch")
            calls.update(str(design.player_id(rank, c)) for c in design.LETTERS)
            mixes = np.array([settings[rank + c] for c in design.LETTERS])
            choices = np.array(row["choices"])
            scores = compare(policy, choices, mixes, design.STANDARD[rank])
            yield n, slot, game, scores, choices, distributions(policy, choices, mixes)
    if set(done["data"]) != seen or queries != done["queries"] or calls != done["calls"]:
        raise ValueError("Common-position coverage mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", help="SHA-256 of the completed round list")
    args = parser.parse_args()
    if args.pin:
        run(args.pin)
    else:
        print(json_hash(inputs()))
