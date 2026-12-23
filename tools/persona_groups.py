"""Build style labels from approved game sides without reading player identities."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import os
import time
import zipfile

import numpy as np
import pyarrow.parquet as pq
from sgfmill import sgf

from kenggo.encoding import Context, encode
from kenggo.go import PASS
from tools.persona_data import ARCHIVE, OUT, SEED, Replay, observations, roster, save

DATASET = Path("runs/e2-progressive-2026-11-21/tier1-growth/worker/dataset/dataset")
MEMBERS = "61c9b892e0cf75885cace737a1eafb272f0cbe086ab65446d99a8eceb8cf4d63"
CANONICAL = "bc03e9145c0ccb690d6b4e8e08a7294f8ff2228a4c6368244ce8f2b949164f63"
FEATURES = (1, 2, 4, 6, 8)
COUNTS = (5, 10, 20, 35, 40)


def digest(path):
    with path.open("rb") as f:
        from hashlib import file_digest
        return file_digest(f, "sha256").hexdigest()


def sample():
    membership = DATASET / "splits/train.parquet"
    data = DATASET / "canonical.parquet"
    if digest(membership) != MEMBERS or digest(data) != CANONICAL:
        raise ValueError("Expected approved 2025 training data")
    records = pq.read_table(membership, columns=["role", "source_url", "canonical_sha256",
                                                 "actions", "policy_actions"]).to_pylist()
    if any(x["role"] != "train" or x["policy_actions"] != x["actions"] for x in records):
        raise ValueError("Expected unmasked training moves")
    keys = {x["source_url"]: x["canonical_sha256"] for x in records if x["actions"] >= 100}
    batches = pq.ParquetFile(data).iter_batches(batch_size=256)
    samples = defaultdict(list)
    ranks = [f"{i}k" for i in range(12, 0, -1)]
    for batch in batches:
        for item in batch.to_pylist():
            if item["source_url"] not in keys:
                continue
            pin = keys[item["source_url"]]
            raw = item["canonical_json"]
            if pin != item["canonical_sha256"] or sha256(raw.encode()).hexdigest() != pin:
                raise ValueError("Changed canonical game")
            record = json.loads(raw)
            meta = record["metadata"]
            if meta["KM"] != 6.5:
                continue
            if (record["sealed_final"] or not record["replay_validated"] or record["structural_exclusions"]
                    or meta["SZ"] != 19 or meta["RU"] != "Japanese"):
                raise ValueError("Unexpected training game")
            order = sha256(f"{SEED}/{pin}".encode()).hexdigest()
            color = "BW"[int(order[-1], 16) % 2]
            rank = meta[color + "R"]
            if rank in ranks:
                actions = [(m["color"], m["action"]) for m in record["actions"]]
                samples[rank].append((order, color, pin, actions))
    for i, rank in enumerate(ranks):
        yield i, rank, sorted(samples[rank])[:200]


def tally(actions, color, rank=None, rng=None, rows=None, number=None):
    counts = np.zeros((10, 2), dtype=np.int64)
    if rows is not None:
        context = Context(black_rank=rank) if color == "B" else Context(white_rank=rank)
        choices = [i for i, (c, _) in enumerate(actions) if c == color]
        keep = set(rng.choice(choices, min(32, len(choices)), replace=False))
    game = Replay.new()
    for i, (side, action) in enumerate(actions):
        before = game
        game = game.play(side, action)
        if side != color:
            continue
        for j, flag in observations(before, action, game):
            counts[j] += (int(flag), 1)
        if rows is not None and i in keep:
            inputs = encode(before, context, history=64)
            if not inputs["legal"][action] or before.pending_cap:
                raise ValueError("Invalid training action")
            for k, v in inputs.items():
                rows[k].append(v)
            rows["game"].append(number)
            rows["target"].append(action)
    return counts[list(FEATURES)]


def training(job):
    i, rank, games = job
    rng = np.random.default_rng(SEED + i)
    rows = defaultdict(list)
    rates, pins = [], []
    for j, (_, color, pin, actions) in enumerate(games):
        counts = tally(actions, color, rank, rng, rows, j)
        if not counts[:, 1].all():
            raise ValueError("Missing observations")
        rates.append(counts[:, 0] / counts[:, 1])
        pins.append([pin, color])
    values = np.asarray(rates)
    labels = 2 * np.arange(5) + (values < values.mean(0))
    sizes = np.bincount(labels.ravel(), minlength=10)
    if sizes.min() < 3:
        raise ValueError(f"Insufficient training support for {rank} {sizes}")
    path = OUT / "groups" / f"{i}.npz"
    with path.open("xb") as f:
        np.savez(f, **{key: np.asarray(v) for key, v in rows.items()}, tags=labels[rows["game"]])
    return dict(rank=rank, pin=digest(path), games=pins, moves=len(rows["game"]),
                centers=values.mean(0).tolist(), sizes=sizes.tolist())


def prefixes(items):
    total = np.zeros((5, 2), dtype=np.int64)
    rates = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for n, item in enumerate(items, 1):
            if item["phase"] != "history":
                raise ValueError("Only earlier games supply tags")
            source = sgf.Sgf_game.from_bytes(z.read(item["file"]))
            actions = []
            for node in source.get_main_sequence():
                side, p = node.get_move()
                if side:
                    actions.append((side.upper(), PASS if p is None else (18 - p[0]) * 19 + p[1]))
            total += tally(actions, item["color"])
            if n in COUNTS:
                rates.append((total[:, 0] / total[:, 1]).tolist())
    return rates


def select(rates):
    rates = np.asarray(rates).reshape(12, 10, len(COUNTS), 5)
    reference = rates[:, :5, COUNTS.index(35)]
    center = reference.mean(1, keepdims=True)
    scale = (reference - center).std((0, 1))
    if not (scale > 0).all() or not np.isfinite(rates).all():
        raise ValueError("Missing style observations")
    z = (rates - center[:, :, None]) / scale
    strongest = np.abs(z).argmax(-1)
    lower = np.take_along_axis(z, strongest[..., None], axis=-1)[..., 0] < 0
    tags = (2 * strongest + lower).reshape(120, -1)
    return {str(k): tags[:, j].tolist() for j, k in enumerate(COUNTS)}


if __name__ == "__main__":
    os.umask(0o077)
    start = time.monotonic()
    (OUT / "groups").mkdir()
    with ProcessPoolExecutor(8) as workers:
        train = list(workers.map(training, sample()))
        print([(x["rank"], len(x["games"]), x["sizes"]) for x in train], flush=True)
        rates = list(workers.map(prefixes, [games[:40] for _, games in roster()]))
    save("groups.json", dict(training=train, tags=select(rates), rates=rates,
                             seconds=time.monotonic()-start, workers=8))
