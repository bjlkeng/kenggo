"""Prepare a separate retrospective KGS experiment. Never change population masks."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
from sgfmill import sgf

from kenggo.encoding import Context, encode
from kenggo.go import Game, PASS, neighbors, opponent

ARCHIVE = Path("runs/e3-persona-historical-more-2026-12-23/historical-kgs.zip")
PIN = "e59422757b4e73a98b51a3fc0cb73d804db14b80dddc030716b538181a9e6116"
OUT = Path("runs/e3-style-pilot-2026-12-23")
SEED = 231226
ADJ = tuple(neighbors(i) for i in range(PASS))
DIST = np.max(np.abs(np.array([divmod(i, 19) for i in range(PASS)])[:, None] -
                     np.array([divmod(i, 19) for i in range(PASS)])), axis=2)
NEAR = [np.flatnonzero(row <= 3).tolist() for row in DIST]
TRAITS = ("Corner", "4-4", "3-4", "3-3", "Low line", "High line", "Contact", "Invasion", "Tenuki", "Capture")


def save(name, obj):
    with (OUT / name).open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2)


def load(name):
    return json.loads((OUT / name).read_bytes())


class Replay(Game):
    def legal_mask(self):
        """Simple ko and suicide. Only surrounded points need a chain test."""
        if self.status != "playing":
            return super().legal_mask()
        pos = self.position
        board = pos.board
        playable = [False] * PASS + [True]
        chains = {}
        for p, stone in enumerate(board):
            if stone != "." or pos.ko == p:
                continue
            if any(board[q] == "." for q in ADJ[p]):
                playable[p] = True
                continue
            for neighbor in ADJ[p]:
                if neighbor not in chains:
                    seen = {neighbor}
                    todo = [neighbor]
                    liberties = set()
                    for x in todo:
                        for y in ADJ[x]:
                            if board[y] == ".":
                                liberties.add(y)
                            elif board[y] == board[x] and y not in seen:
                                seen.add(y)
                                todo.append(y)
                    for q in seen:
                        chains[q] = len(liberties)
                if (chains[neighbor] == 1) == (board[neighbor] != pos.to_play):
                    playable[p] = True
                    break
        return tuple(playable)


def observations(before, action, after):
    ply = len(after.moves)
    if action == PASS or ply > 180:
        return []
    row, col = divmod(action, 19)
    x, y = sorted((min(row, 18 - row) + 1, min(col, 18 - col) + 1))
    if ply <= 20:
        yield 0, y <= 6
        for j, point in enumerate(((4, 4), (3, 4), (3, 3)), 1):
            yield j, (x, y) == point
    if ply <= 60:
        yield 4, x <= 3
        yield 5, x >= 5
    if ply > 20:
        board = before.position.board
        color = before.position.to_play
        enemy = opponent(color)
        yield 6, any(board[q] == enemy for q in ADJ[action])
        local = [board[q] for q in NEAR[action]]
        yield 7, local.count(enemy) >= 3 and color not in local
        last = before.moves[-1].action
        if last != PASS:
            yield 8, DIST[last, action] >= 7
        yield 9, (after.position.captured_black + after.position.captured_white >
                  before.position.captured_black + before.position.captured_white)


def roster():
    if sha256(ARCHIVE.read_bytes()).hexdigest() != PIN:
        raise ValueError("Use the reviewed historical archive")
    with zipfile.ZipFile(ARCHIVE) as z:
        records = [json.loads(line) for line in z.read("index.jsonl").splitlines()]
    by_user = defaultdict(list)
    for row in records:
        if row["training_enabled"] or row["identity_verified"] or row["opponent_in_training"]:
            raise ValueError("Changed source flags")
        by_user[row["account"]].append(row)
    if len(by_user) != 120 or len({r["sgf_sha256"] for r in records}) != 6000:
        raise ValueError("Unexpected historical roster")
    for rank in range(12, 0, -1):
        players = [v for v in by_user.values() if v[0]["rank"] == f"{rank}k"]
        players.sort(key=lambda v: sha256(f"{SEED}/{v[0]['id']}".encode()).digest())
        if len(players) != 10:
            raise ValueError("Incomplete rank")
        for j, games in enumerate(players):
            dates = [g["date"] for g in games]
            if (dates != sorted(dates) or dates[39] >= dates[40] or
                    [g["phase"] for g in games] != ["history"] * 40 + ["evaluation"] * 10 or
                    any(g["rank"] != f"{rank}k" for g in games)):
                raise ValueError("Invalid chronological split")
            yield (12 - rank) * 10 + j, games


def extract(job):
    player, games = job
    rows = defaultdict(list)
    stats = np.zeros((2, len(TRAITS), 2), dtype=np.int64)
    meta = []
    rng = np.random.default_rng(SEED + player)
    with zipfile.ZipFile(ARCHIVE) as z:
        for number, item in enumerate(games):
            data = z.read(item["file"])
            if sha256(data).hexdigest() != item["sgf_sha256"]:
                raise ValueError("Changed SGF")
            source = sgf.Sgf_game.from_bytes(data)
            root = source.get_root()
            color, rank = item["color"], item["rank"]
            if root.get(color + "R") != rank or root.get("P" + color).lower() != item["username"]:
                raise ValueError("Wrong mover")
            count = item["moves_by_color"][color]
            early = item["phase"] == "history"
            keep = set(rng.choice(count, min(32, count), replace=False)) if early else range(count)
            context = Context(black_rank=rank) if color == "B" else Context(white_rank=rank)
            game = Replay.new()
            moves = 0
            for node in source.get_main_sequence():
                side, point = node.get_move()
                if side is None:
                    continue
                action = PASS if point is None else (18 - point[0]) * 19 + point[1]
                before = game
                game = game.play(side.upper(), action)
                if side.upper() != color:
                    continue
                if early:
                    for j, value in observations(before, action, game):
                        stats[number // 20, j] += (int(value), 1)
                if moves in keep:
                    inputs = encode(before, context, history=64)
                    if not inputs["legal"][action] or before.pending_cap:
                        raise ValueError("Invalid target or pending cap")
                    for key, value in inputs.items():
                        rows[key].append(value)
                    rows["target"].append(action)
                    rows["game"].append(number)
                moves += 1
            if moves != count or not moves:
                raise ValueError("Unexpected action count")
            meta.append(dict(hash=item["sgf_sha256"], color=color, date=item["date"], moves=moves,
                             opponent_rank=root.get(opponent(color) + "R"), main=root.get("TM"),
                             overtime=root.get("OT")))
    with (OUT / games[0]["phase"] / f"{player}.npz").open("xb") as f:
        np.savez(f, **{k: np.asarray(v) for k, v in rows.items()})
    return stats, meta


def signal(tallies):
    totals = np.asarray(tallies).reshape(12, 10, 2, len(TRAITS), 2)
    if (totals[..., 1] == 0).any():
        raise ValueError("Missing observations")
    rates = totals[..., 0] / totals[..., 1]
    centered = rates - rates.mean(axis=1, keepdims=True)
    first, second = centered[:, :, 0], centered[:, :, 1]
    corr = (first * second).sum((0, 1)) / np.sqrt((first**2).sum((0, 1)) * (second**2).sum((0, 1)))
    scale = first.std((0, 1))
    distance = (((second[:, :, None] - first[:, None]) / scale)**2).sum(-1)
    pred = distance.argmin(-1)
    observed = int((pred == np.arange(10)).sum())
    rng = np.random.default_rng(SEED)
    null = (rng.random((10000, 12, 10)).argsort(-1) == pred).sum((1, 2))
    combined = totals.sum(axis=2)
    return dict(correct=observed, p=(1 + int((null >= observed).sum())) / 10001,
                correlations=dict(zip(TRAITS, corr.tolist())),
                rates=(combined[..., 0] / combined[..., 1]).reshape(120, -1).tolist(),
                tallies=totals.tolist())


def prepare(phase):
    start = time.monotonic()
    if phase not in ("history", "evaluation"):
        raise ValueError("Unknown stage")
    if phase == "evaluation" and not (OUT / "freeze.json").is_file():
        raise RuntimeError("Freeze the fitted profiles before evaluation")
    jobs = [(i, [r for r in games if r["phase"] == phase]) for i, games in roster()]
    (OUT / phase).mkdir()
    with ProcessPoolExecutor(8) as pool:
        result = []
        for i, value in enumerate(pool.map(extract, jobs)):
            result.append(value)
            if i % 10 == 9:
                print(phase, i + 1, flush=True)
    if phase == "history":
        save("signal.json", signal([a for a, _ in result]))
    save(phase + ".json", dict(games=[v for _, v in result], seconds=time.monotonic() - start, workers=8,
                               pins=[sha256((OUT / phase / f"{i}.npz").read_bytes()).hexdigest() for i in range(120)]))


if __name__ == "__main__":
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    prepare(sys.argv[1])
