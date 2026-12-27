"""Matched starts, controllers and a one-step search calibration for the private game."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/e3-persona-calibration-2026-12-24"
RANKS = tuple(f"{i}k" for i in range(12, 0, -1))
LETTERS = "ABCDEFGHIJ"
ANCHORS = ("human", "original")
RULES = ("raw", "greedy", "direct5", "direct8")
WIDE = json.loads((ROOT / "web/src/wide.json").read_text())
STANDARD = {**WIDE, "4k": [60, 410, 180, 350]}
BASE = {r + c: STANDARD[r] for r in RANKS for c in LETTERS}


def player_id(rank, code):
    if code == "original":
        return -1
    if len(code) != 1 or code not in LETTERS:
        raise ValueError("Expected one joint profile letter")
    return RANKS.index(rank) * 10 + LETTERS.index(code)


def seed(*key):
    raw = json.dumps(["persona-20261224-v1", *key]).encode()
    return int.from_bytes(sha256(raw).digest()[:8], "big")


def recipe(rank, code, settings):
    if code == "human":
        return None
    rates = STANDARD[rank] if code == "original" else settings[rank + code]
    if len(rates) != 4 or any(type(n) is not int or n < 0 for n in rates) or sum(rates) != 1000:
        raise ValueError("Invalid per-turn mixture")
    return [[arm, count] for arm, count in zip(RULES, rates) if count]


def pair(stage, rank, first, second, repetition, settings):
    if first == second or first not in tuple(LETTERS) or second not in (*ANCHORS, *LETTERS):
        raise ValueError("Invalid opponents")
    key = f"{stage}-{rank}-{first}-{second}-{repetition:03}"
    sides = ("B", "W") if seed(key, "order") % 2 else ("W", "B")
    for color, other in (sides, sides[::-1]):
        players = {color: first, other: second}
        yield dict(id=f"{key}-{color}", pair=key, stage=stage, rank=rank, players=players,
                   stronger_color=color, opening_actions=[], ranks=dict.fromkeys(players, rank),
                   arms={c: "human" if p == "human" else "mixture" for c, p in players.items()},
                   seeds={c: seed(key, p) for c, p in players.items()},
                   recipes={c: recipe(rank, p, settings) for c, p in players.items()})


def schedule(stage, anchor_pairs, peer_pairs, settings):
    if set(settings) != BASE.keys() or not 1 <= peer_pairs <= anchor_pairs:
        raise ValueError("Expected coverage of all players and panels")
    result = []
    for n in range(anchor_pairs):
        matches = [(rank, code, anchor, n) for rank in RANKS for code in LETTERS for anchor in ANCHORS]
        k = n * peer_pairs // anchor_pairs
        if (n + 1) * peer_pairs // anchor_pairs > k:
            matches.extend((r, a, b, k) for r in RANKS for a, b in combinations(LETTERS, 2))
        random.Random(seed(stage, n)).shuffle(matches)
        for row in matches:
            result.extend(pair(stage, *row, settings))
    return result


def probe():
    return [s for i in range(30) for s in pair("probe", RANKS[i % 12], LETTERS[i % 10],
                                              ("human", "original", LETTERS[(i + 1) % 10])[(i // 10 + i) % 3],
                                              i, BASE)]


def sides(slot, outcome):
    opposite = {"W": "L", "L": "W", "D": "D", "U": "U"}
    first = slot["stronger_color"]
    for color, code in slot["players"].items():
        if code not in ANCHORS:
            rival = slot["players"]["W" if color == "B" else "B"]
            yield slot["rank"] + code, rival, color, outcome if color == first else opposite[outcome]


def shift(weights, delta):
    raw, top, five, eight = weights
    change = max(-five - eight, min(top, delta))
    narrow = min(five + eight + change, max(0, five + change))
    return [raw, top - change, narrow, five + eight + change - narrow]


def calibrate(slots, outcomes):
    """Shrink individual anchor deviations and require agreement before changing search."""
    points = defaultdict(list)
    if set(outcomes) != {s["id"] for s in slots}:
        raise ValueError("Missing or extra calibration games")
    for s in slots:
        if s["stage"] != "screen":
            raise ValueError("Only development games can set search rates")
        for player, rival, _, result in sides(s, outcomes[s["id"]]):
            points[player, rival].append(result)

    def gap(records):
        n = len(records)
        low = (records.count("W") + .5 * records.count("D")) / n - .5
        high = low + records.count("U") / n
        return max(0., low) + min(0., high)

    settings = {}
    for rank in RANKS:
        for c in LETTERS:
            player = rank + c
            estimates = []
            for anchor in ANCHORS:
                level = gap([r for letter in LETTERS for r in points[rank + letter, anchor]])
                estimates.append(.65 * level + .35 * gap(points[player, anchor]))
            drift = sum(estimates) / 2
            if min(estimates) * max(estimates) <= 0 or abs(drift) < .05:
                delta = 0
            else:
                delta = -min(100, 10 * round(100 * abs(drift))) * (1 if drift > 0 else -1)
            settings[player] = shift(STANDARD[rank], delta)
    return settings


def size_holdout(changed, seconds, window):
    if not 0 <= changed <= len(BASE) or seconds <= 0:
        raise ValueError("Invalid screen inputs")
    budget = int(.9 * window / max(5., seconds / 10680))
    for peers in (4, 3, 2, 1):
        pairs = min(48, (budget - 1080 * peers) // (480 + 4 * changed))
        if pairs >= 20 or peers == 1 and pairs > 0:
            return pairs, peers
    raise TimeoutError("Insufficient time for a full comparison")


def holdout(settings, pairs, peers):
    locked = schedule("holdout", pairs, peers, settings)
    result = []
    for a, b in zip(locked[::2], locked[1::2], strict=True):
        who, rival, _, _ = next(sides(a, "D"))
        trial = [a, b]
        if rival in ANCHORS and settings[who] != BASE[who]:
            control = [dict(s, id=s["id"].replace("holdout-", "control-"), stage="control",
                            recipes={side: recipe(s["rank"], code, BASE) for side, code in s["players"].items()})
                       for s in trial]
            trial = trial + control if int(a["pair"].split("-")[-1]) % 2 == 0 else control + trial
        result.extend(trial)
    return result
