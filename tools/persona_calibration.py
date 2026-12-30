"""Rebuild both schedules and compute player scores from the replayed games."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
import math

import numpy as np

from kenggo.checkpoints import file_hash, json_hash
from kyu_cross_rank_runtime import read
from kyu_joint_evidence import signatures
from tools import persona_matches as d
from tools.persona_cards import cards
from tools.persona_names import NAMES
from tools.run_persona_matches import BLOCK, freeze

SCREEN = "a71fb2bab68039a7018b11aa303b2282f59ada7a7dc4786df2554e96a53f433e"
SELECTION = "7aa3653d176a00b7623de3a84442ca1ef81fe6d69af71c8aa27afd1bb531886f"
HOLDOUT = "995d829ab2ee4ad4cdaf13f24af9bf7a4fbabd73a66e1646769f55b5940b53b7"
COMPLETE = "1324707c2c2a069c567c36af4430fb73b507f26ea3a7c82d08f3f3a07b12857e"
DRAWS = 10000
PANELS = dict(human="KataGo Human SL", original="KengGo", peers="Nine peers")
POINTS = {"W": (1, 1), "L": (0, 0), "D": (.5, .5), "U": (0, 1)}


def records(folder, slots, settings):
    stage = folder.name
    lock = freeze(stage, slots, settings)
    snapshot = folder.parents[1] / "source"
    for name in lock["code"]:
        original = snapshot / name
        if (name != "tools/run_persona_matches.py" and
                original.read_bytes().rstrip(b"\n") != Path(name).read_bytes().rstrip(b"\n")):
            raise ValueError(f"Match source differs from the archived experiment at {name}")
        lock["code"][name] = file_hash(original)
    expected = COMPLETE if stage == "holdout" else read(folder.parent / "selection.json", SELECTION)["screen"]
    complete = read(folder / "complete.json", expected)
    pin = complete["pin"]
    if pin != {"screen": SCREEN, "holdout": HOLDOUT}[stage]:
        raise ValueError("Wrong initial study")
    return verified_records(folder, slots, lock, complete)


def verified_records(folder, slots, lock, complete):
    pin = complete["pin"]
    if (read(folder / "freeze.json", pin) != lock or file_hash(folder / "slots.json") != json_hash(slots)):
        raise ValueError("Match inputs or schedule changed")
    startup = read(folder / "preflight.json", complete["preflight"])
    if (startup["freeze_sha256"] != pin or startup["references"] != 138 or startup["max_logit_error"] >= .001
            or startup["table"] != lock["table"] or startup["joint"] != lock["checkpoint"]
            or startup["profiles"] != lock["profiles"]):
        raise ValueError("GPU preflight mismatch")
    results = {}
    for offset in range(0, len(slots), BLOCK):
        segment = slots[offset:offset + BLOCK]
        block = folder / f"block-{offset:05}"
        name = block.name + "/verified.json"
        data = read(folder / name, complete["seals"][name])
        plan = read(block / "plan.json", data["plan"])
        if (plan["slots"] != [s["id"] for s in segment] or plan["pin"] != pin
                or plan["invocation"] != startup["invocation"] or plan["offset"] != offset):
            raise ValueError("Replays do not match their assignment")
        batch = data["execution"]
        signs = signatures(batch, segment)
        if sum(data["controllers"].values()) != batch["batch_histogram"]["1"]:
            raise ValueError("GPU dispatch totals differ")
        for slot in segment:
            key = slot["id"]
            row = data["rows"][key]
            directory = folder / "games" / key
            signature = read(block / f"{key}.json")
            receipt = read(directory / "receipt.json", signs[key])
            if (row["id"] != key or key in results or receipt["slot"] != slot or receipt["freeze_sha256"] != pin
                    or signature["id"] != key or signature["plan"] != data["plan"]
                    or signature["receipt_sha256"] != signs[key] or row["receipt"] != signs[key]
                    or receipt["pid"] != signature["pid"] or receipt["pid"] not in batch["worker_pids"]
                    or receipt["invocation_id"] != plan["invocation"] or row["outcome"] != receipt["result"]
                    or any(row[k] != receipt[k] for k in ("status", "verified", "plies", "reason"))
                    or not row["verified"] and row["outcome"] != "U"
                    or file_hash(directory / "attempt.json") != receipt["attempt_sha256"]
                    or any(file_hash(directory / f) != h for f, h in receipt["artifacts"].items())):
                raise ValueError(f"Game evidence changed at {key}")
            results[key] = row
    if Counter(x["outcome"] for x in results.values()) != complete["counts"]:
        raise ValueError("Stage outcome counts differ")
    return results


def load(root):
    screen = d.schedule("screen", 20, 1, d.BASE)
    first = records(root / "screen", screen, d.BASE)
    settings = d.calibrate(screen, {k: r["outcome"] for k, r in first.items()})
    plan = read(root / "selection.json", SELECTION)
    changed = sum(d.BASE[k] != v for k, v in settings.items())
    prior = read(root / "screen/complete.json", plan["screen"])
    pairs, peers = d.size_holdout(changed, prior["seconds"], plan["window"])
    locked = d.holdout(settings, pairs, peers)
    if (plan["settings"] != settings or plan["changed"] != changed or plan["schedule"] != json_hash(locked)
            or (plan["games"], plan["pairs"], plan["peer_pairs"]) != (len(locked), pairs, peers)):
        raise ValueError("Locked rates or sample size do not reproduce")
    final = records(root / "holdout", locked, settings)
    return screen + locked, first | final, settings


def interval(points, draws, width=1):
    n = points.shape[0]
    low, high = np.quantile(draws[:, 0], .025), np.quantile(draws[:, 1], .975)
    bound = width * math.sqrt(math.log(40) / (2 * n))
    if np.ptp(draws[:, 0]) < 1e-12:
        low = points[:, 0].mean() - bound
    if np.ptp(draws[:, 1]) < 1e-12:
        high = points[:, 1].mean() + bound
    return [max(1 - width, float(low)), min(1., float(high))]


def score(groups, rng):
    """Keep color pairs together and fix the weight of every peer."""
    blocks, samples = [], np.zeros((DRAWS, 2))
    outcomes = Counter()
    colors = {s: Counter() for s in "BW"}
    for group in groups:
        rows = []
        for key, sides in sorted(group.items()):
            if set(sides) != {"B", "W"}:
                raise ValueError(f"Incomplete color pair {key}")
            rows.append([POINTS[sides[c]] for c in "BW"])
            for c, result in sides.items():
                outcomes[result] += 1
                colors[c][result] += 1
        pairs = np.mean(rows, axis=1)
        n = len(pairs)
        blocks.append(pairs)
        samples += pairs[rng.integers(n, size=(DRAWS, n))].mean(1) / len(groups)
    if len(set(map(len, blocks))) != 1:
        raise ValueError("Unbalanced opponent panel")
    blocks = np.concatenate(blocks)
    low, high = blocks.mean(0)
    return (dict(n=outcomes.total(), counts=outcomes, colors=colors, low=float(low), high=float(high),
                 interval=interval(blocks, samples)), samples, blocks)


def worst(endpoints):
    return np.maximum(.5 - endpoints[..., 0], endpoints[..., 1] - .5)


def player_scores(slots, rows, settings):
    games = defaultdict(lambda: defaultdict(dict))
    moves = defaultdict(list)
    faults = Counter()
    for s in slots:
        row = rows[s["id"]]
        for who, rival, color, result in d.sides(s, row["outcome"]):
            key = who, s["stage"], rival
            pair = games[key][s["pair"]]
            if color in pair:
                raise ValueError("Duplicate game side")
            pair[color] = result
            if not row["verified"]:
                faults[key] += 1
            elif s["stage"] == "screen":
                moves[who].append(row["stats"]["colors"][color]["counts"])
    report, measurements = {}, {}
    before, after, draws = [], [], []
    for who in d.BASE:
        changed = settings[who] != d.BASE[who]
        panels, scores = {}, []
        for opponent, label in PANELS.items():
            rivals = [c for c in d.LETTERS if c != who[-1]] if opponent == "peers" else [opponent]

            def get(stage):
                groups = [games[who, stage, c] for c in rivals]
                rng = np.random.default_rng(d.seed("bootstrap", who, opponent, stage == "screen"))
                result, samples, blocks = score(groups, rng)
                result["faults"] = sum(faults[who, stage, c] for c in rivals)
                return result, samples, blocks

            screen = get("screen")[0]
            locked, draws_new, new = get("holdout")
            panel = dict(screen=screen, locked=locked)
            if opponent != "peers":
                if changed:
                    control, draws_old, old = get("control")
                    pairs = games[who, "holdout", opponent]
                    if pairs.keys() != games[who, "control", opponent].keys():
                        raise ValueError("Unmatched controls")
                    panel["difference"] = interval(new - old[:, ::-1], draws_new - draws_old[:, ::-1], 2)
                    before.append(float(worst(old.mean(0))))
                    after.append(float(worst(new.mean(0))))
                    draws.append(worst(draws_old) - worst(draws_new))
                else:
                    control = locked
                panel["standard"] = control
            else:
                panel["opponents"] = {
                    stage: {c: Counter(result for pair in games[who, stage, c].values()
                                       for result in pair.values()) for c in rivals}
                    for stage in ("screen", "holdout")
                }
            panels[opponent] = panel
            scores.append(dict(label=label, n=locked["n"], low=round(100 * locked["low"], 1),
                               high=round(100 * locked["high"], 1),
                               interval=[round(100 * p, 1) for p in locked["interval"]]))
        counts = np.sum(moves[who], axis=0)
        if counts.shape != (10, 2) or not (counts[:, 1] > 0).all():
            raise ValueError("Missing observed moves")
        measurements[who] = dict(games=len(moves[who]), rates=(counts[:, 0] / counts[:, 1]).tolist(),
                                 scores=scores, trial=settings[who] if changed else None)
        report[who] = dict(panels=panels, standard=d.BASE[who], locked=settings[who], observations=counts.tolist())
    players = cards(measurements)
    for who, row in report.items():
        row["card"] = players[who]
    comparison = None
    if draws:
        pooled = np.mean(draws, axis=0)
        comparison = dict(changed=len(before) // 2, before=float(np.mean(before)), after=float(np.mean(after)),
                          gain=float(np.mean(before) - np.mean(after)),
                          interval=np.quantile(pooled, [.025, .975]).tolist() if np.ptp(pooled) > 0 else None)
    return report, comparison


def summary(slots, results):
    out = {}
    for stage in ("screen", "control", "holdout"):
        rows = [results[s["id"]] for s in slots if s["stage"] == stage]
        if not rows:
            continue
        costs = [side for row in rows if row["stats"] for side in row["stats"]["colors"].values()]
        turns = sum(sum(side["turns"].values()) for side in costs)

        def lengths(values):
            return np.percentile(values, [50, 90, 99]).tolist() if values else []

        out[stage] = dict(n=len(rows), verified=sum(r["verified"] for r in rows),
                          status=Counter(r["status"] for r in rows),
                          unresolved=Counter(r["reason"] for r in rows if r["outcome"] == "U"),
                          empirical=sum(r["stats"]["empirical"] for r in rows if r["stats"]),
                          all_lengths=lengths([r["plies"] for r in rows]),
                          lengths=lengths([r["plies"] for r in rows if r["status"] == "resolved"]),
                          turns=turns, lead=sum(x["lead"] for x in costs), policy=sum(x["policy"] for x in costs),
                          mean_ms=1000 * sum(x["latency"] for x in costs) / turns,
                          passes=sum((Counter(x["pass_calls"]) for x in costs), Counter()))
    return out


def write_games(path, slots, rows):
    with Path(path).open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "game", "level", "black", "white", "scored_color", "result", "status",
                         "verified", "plies", "white_halfpoints", "reason", "receipt_sha256", "sgf"])
        for slot in slots:
            r = rows[slot["id"]]
            match = "screen" if slot["stage"] == "screen" else "holdout"
            writer.writerow([slot["stage"], slot["id"], slot["rank"],
                             *(NAMES.get(slot["rank"] + slot["players"][c], slot["players"][c]) for c in "BW"),
                             slot["stronger_color"], r["outcome"], r["status"], r["verified"], r["plies"],
                             (r["stats"] or {}).get("white_halfpoints"), r["reason"], r["receipt"],
                             f"../matches/{match}/games/{slot['id']}/match.sgf"])
