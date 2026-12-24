"""Materialize a private, train-only player index on the original rank-gap sampler rows."""

from collections import Counter
from hashlib import file_digest
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from kenggo.canonical_data import digest
from kenggo.continuation_data import read
from kenggo.kgs_eligibility import normalize_handle
from kenggo.rank_gap_retrain import _diagnostics, _new_games
from kenggo.rank_gap_training_data import (BASE_CONFIG, admitted_sources, load_training,
                                           training_membership)
from tools import persona_scratch as small
from tools.persona_groups import DATASET, MEMBERS

ROOT = Path("runs/e3-persona-full-2026-12-23")
CACHE = ROOT / "data"
ORIGINAL = Path("runs/e2-rank-gap-scratch-2026-12-13/training/config.json")
ORIGINAL_SHA = "a6fa798eb63fcbb520cbebe584674f718912899ac15381ea4368d12f2d59926e"
PLAYERS = 3312
TOTAL = 4017837


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, allow_nan=False, indent=2)


def approved_games():
    path = DATASET / "splits/train.parquet"
    if sha(path) != MEMBERS:
        raise ValueError("Changed membership")
    games = pq.read_table(path, use_threads=False).to_pylist()
    more, split, _, _ = admitted_sources()
    for row, decision in more:
        game = training_membership(row, decision, split)
        moves = Counter(m["color"] for m in row["record"]["actions"])
        game.update(actions=len(row["record"]["actions"]), actions_by_color=[moves["B"], moves["W"]])
        games.append(game)
    reserved = set(split["validation_groups"]) | set(split["test_groups"])
    for g in games:
        if (g["role"] != "train" or g["policy_actions"] != g["actions"] or len(set(g["groups"])) != 2
                or any(g["identity_valid"]) or reserved.intersection(g["groups"])):
            raise ValueError("Unexpected role, group or mask")
    if len(games) != 18213 or len({g["source_url"] for g in games}) != len(games):
        raise ValueError("Expected 18,213 distinct training games")
    return games


def groups_for_rows(data, games):
    # Use the pinned row keys, never an inferred alternation of colors or ordering of files.
    index = {key: i for i, key in enumerate(data.row_keys)}
    if len(index) != len(data.row_keys):
        raise ValueError("Duplicate position")
    groups = sorted({group for g in games for group in g["groups"]})
    keys = {name: i for i, name in enumerate(groups)}
    who = np.full(len(index), -1, dtype=np.int32)
    black = data.inputs["scalars"][:, 0]
    if not data.inputs["scalar_valid"][:, 0].all() or not np.isin(black, [0, 1]).all():
        raise ValueError("Missing mover")
    for game in games:
        idx = np.fromiter((index[digest([game["source_url"], ply])] for ply in range(game["actions"])),
                          dtype=np.int64)
        color = 1 - black[idx].astype(int)
        if (who[idx] != -1).any() or list(np.bincount(color, minlength=2)) != game["actions_by_color"]:
            raise ValueError("Mismatched mover counts")
        who[idx] = np.array([keys[g] for g in game["groups"]])[color]
    if (who < 0).any():
        raise ValueError("Unassigned row")
    return who, keys


def check_overlap(groups):
    registry = json.loads(Path("runs/e2-rank-gaps-2026-12-12/history.json").read_text())["groups"]
    handles = [normalize_handle(games[0]["username"]) for _, games in small.source.roster()]
    historical = {registry.get(h, "kgs-handle:" + h) for h in handles}
    if len(historical) != 120 or historical.intersection(groups):
        raise ValueError("Historical profiles must be absent from population training")


def export(name, data, ids):
    folder = CACHE / name
    folder.mkdir()
    arrays = {}
    for k, v in dict(data.inputs, target=data.labels["action"], profile=ids).items():
        if k in ("ranks", "rank_valid"):
            v = v[:, :1]
        if k.startswith("history_"):
            v = v[:, -16:]
        path = folder / (k + ".npy")
        with path.open("xb") as f:
            np.save(f, v, allow_pickle=False)
        arrays[k] = sha(path)
    return arrays


def weighted_rows(diagnostic):
    rows = diagnostic.rows
    counts = Counter((r["source_url"], r["mover"]) for r in rows)
    ranks = {k: set() for k in diagnostic.ranks}
    for r in rows:
        if r["source_rank_mover"] in ranks:
            ranks[r["source_rank_mover"]].add((r["source_url"], r["mover"]))
    weights = np.zeros(len(rows))
    for i, r in enumerate(rows):
        rank = r["source_rank_mover"]
        if rank in ranks:
            weights[i] = 1 / (len(ranks) * len(ranks[rank]) * counts[r["source_url"], r["mover"]])
    if not np.isclose(weights.sum(), 1):
        raise ValueError("Incomplete rank coverage")
    return weights


def prepare():
    if not os.sched_getaffinity(0) <= set(range(10)):
        raise RuntimeError("Pin this process to CPUs 0 through 9")
    small.prior.verify()
    if sha(ORIGINAL) != ORIGINAL_SHA:
        raise ValueError("Original config changed")
    refs = json.loads(ORIGINAL.read_text())["inputs"]
    original = read(BASE_CONFIG)["inputs"]
    additions = refs["additions"]
    extra = _new_games(read(additions))
    games = approved_games()
    check_overlap({g for game in games for g in game["groups"]})
    CACHE.mkdir(parents=True)
    print("Verified disjoint membership. Loading the original sampler.", flush=True)
    data = load_training(original, additions)
    if len(data) != TOTAL or not data.labels["policy_valid"].all():
        raise ValueError("Invalid training rows")
    print("Joining mover labels by position key", flush=True)
    ids, names = groups_for_rows(data, games)
    if len(names) != PLAYERS:
        raise ValueError("Unexpected group count")
    checks = _diagnostics(original, data, extra)
    spec = {"train": export("train", data, ids)}
    stats = {}
    for k, d in checks.items():
        users = np.array([names.get(r["group_mover"], -1) for r in d.rows], dtype=np.int32)
        spec[k] = export(k, d, users)
        weights = weighted_rows(d)
        f = CACHE / k / "weight.npy"
        np.save(f, weights, allow_pickle=False)
        spec[k]["weight"] = sha(f)
        stats[k] = dict(scored=int((weights > 0).sum()), games=len({r["source_url"] for r in d.rows}),
                        ranks=list(d.ranks), rows=len(d.rows), known=int((users >= 0).sum()))
    save(CACHE / "manifest.json", dict(original=ORIGINAL_SHA, source=sha(__file__),
        training_games=len(games), train_positions=len(ids), groups=len(names),
        hidden_ranks=int((~data.inputs["rank_valid"][:, 0]).sum()), normalizer=refs["normalizer"],
        membership=MEMBERS, train_split=data.split_sha256, diagnostics=stats, files=spec))
    print("Finished", len(names), stats)


if __name__ == "__main__":
    os.umask(0o077)
    prepare()
