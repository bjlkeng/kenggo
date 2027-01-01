"""Publish all checks, shared color-pair uncertainty and a save-compatible private lineup."""

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

from kenggo.checkpoints import save_json, file_hash
from tools import persona_five as t
from tools import persona_five_fit as fit
from tools.persona_cards import build_site, pinned
from tools.persona_names import NAMES

TEMPLATE = Path("tools/persona_five_report.html")
OLD = t.prior.RELEASE / "review.html"
OLD_SHA = "b67278886238dc9cf5824f4c84dd1eab835029b40d2cf4ef4fedbf3ddce994f2"
OUT = t.RUN / "published"
DRAWS = 10000


def draws(k, rival, pairs, label):
    # Both sides of the 8k contest share draw indices, as do the old and new settings.
    seed = t.d.seed("five-bootstrap", label, k[:-1], sorted([k[-1], rival]))
    rng = np.random.default_rng(seed)
    points = np.array([[t.calibration.POINTS[g[c][0]] for c in "BW"] for _, g in sorted(pairs.items())]).mean(1)
    n = len(points)
    return points[rng.integers(n, size=(DRAWS, n))].mean(1)


def measure(k, panel, label):
    row = fit.score(panel)
    samples = np.mean([draws(k, rival, pairs, label) for rival, pairs in sorted(panel.items())], axis=0)
    low, high = np.quantile(samples[:, 0], .025), np.quantile(samples[:, 1], .975)
    # Each color pair against rival i has mass 1 / (number of rivals × pair count i).
    weight = sum(1 / len(g) for g in panel.values()) / len(panel) ** 2
    radius = math.sqrt(math.log(40) * weight / 2)
    if np.ptp(samples[:, 0]) < 1e-12:
        low = max(0., row["low"] - radius)
    if np.ptp(samples[:, 1]) < 1e-12:
        high = min(1., row["high"] + radius)
    row.update(interval=[float(low), float(high)], inside=fit.passes(row),
               overlap=row["low"] <= .6 + 1e-12 and row["high"] >= .4 - 1e-12)
    return row, samples


def attempt(k, cells, lineup, label):
    result = {key: measure(k, games, label)[0] for key, games in fit.panels(cells).items()}
    duels = {q: fit.score({q: series}) for q, series in cells.items()}
    return dict(mix=lineup[k], panels=result, duels=duels, inside=fit.grade(cells))


def error(row):
    return max(.5 - row["low"], row["high"] - .5)


def comparison(data):
    results, changes = {}, []
    for k in fit.ROSTER:
        old, current = fit.matched(data, k)
        before, a = measure(k, old, "matched")
        after, b = measure(k, current, "matched")
        gain = error(before) - error(after)
        delta = t.calibration.worst(a) - t.calibration.worst(b)
        changes.append(delta)
        results[k] = dict(old=before, selected=after, gain=gain,
                          interval=np.quantile(delta, [.025, .975]).tolist())
    mean = float(np.mean([v["gain"] for v in results.values()]))
    interval = np.quantile(np.mean(changes, axis=0), [.025, .975]).tolist()
    return dict(players=results, gain=mean, interval=interval, useful=mean >= .02 and interval[0] > 0)


def accepted(last):
    return {k for level in fit.LEVELS if all(last[k]["inside"] for k in level) for k in level}


def card(before, mix, panels):
    def pct(n):
        return math.floor(1000 * n + .5 + 1e-9) / 10

    def display(cell):
        return dict(n=cell["n"], low=pct(cell["low"]), high=pct(cell["high"]))

    scores = [dict(display(panels[q]), label=t.calibration.PANELS[q],
                   interval=list(map(pct, panels[q]["interval"]))) for q in fit.REFS]
    check = dict(source="Field calibration", inside=True, field=display(panels["field"]))
    updated = dict(before, matched=mix, scores=scores, check=check)
    if mix != before["matched"]:
        updated["previous"] = {key: before[key] for key in ("matched", "scores", "check")}
    return updated


def summarize(history):
    original = t.read(t.prior.RELEASE / "scores.json", t.prior.REPORT)["players"]
    prior = t.read(t.SCORES, t.TALLY)["players"]
    cards = {k: p["card"] for k, p in original.items()}
    checks, stages = {}, []
    for i, entry in enumerate(history):
        plan, slots, rows = entry["plan"], entry["slots"], entry["rows"]
        stage = plan["stage"]
        stats = t.calibration.summary([dict(id=s["id"], stage="holdout") for s in slots], rows)["holdout"]
        stages.append(dict(label=stage, seconds=entry["seconds"], digest=entry["digest"],
                           active=plan["active"], **stats))
        if i == 0:
            continue
        cells, _ = fit.latest(history[:i + 1])
        checks[stage] = {k: attempt(k, cells[k], plan["options"]["selected"], stage)
                         for k in fit.ROSTER if k in entry["data"]["selected"]}
    current = {}
    for stage, records in checks.items():
        for k, record in records.items():
            current[k] = dict(record, stage=stage)
    apply = accepted(current)
    screen = history[0]
    players = {}
    for k in fit.ROSTER:
        original_card = cards[k]
        last = current[k]
        if k in apply:
            cards[k] = card(original_card, last["mix"], last["panels"])
        probes = {label: attempt(k, cells[k], screen["plan"]["options"][label], "screen")
                  for label, cells in screen["data"].items()}
        players[k] = dict(name=NAMES[k], start=original_card["matched"], applied=k in apply, last=last,
                          screen=probes, previous=prior[k[:-1]][k[-1]]["score"])
    return dict(players=players, opponents=NAMES, checks=checks, stages=stages,
                comparison=comparison(history[1]["data"])), cards


def page(report):
    previous = pinned(OLD, OLD_SHA).decode()
    previous = previous.replace('href="./', f'href="{os.path.relpath(OLD.parent, OUT)}/')
    previous = previous.replace("KengGo · Player mix</title>", "KengGo · Five-player calibration</title>")
    begin = previous.index("<header>")
    end = previous.index('<section class="chapter" id="training">')
    old = previous[begin:end].replace("<h1>", "<h2>").replace("</h1>", "</h2>")
    data = json.dumps(report, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return (previous[:begin] + TEMPLATE.read_text().replace("__FIVE__", data) +
            '<details id="five-earlier"><summary class="wrap">Earlier player calibration</summary>' +
            old + '</main></details><main class="wrap">' + previous[end:])


def games(path, history):
    with path.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(["stage", "game", "variant", "pair", "rank", "black", "white", "black_result",
                         "status", "verified", "reason", "plies", "receipt_sha256", "sgf"])
        for entry in history:
            stage = entry["plan"]["stage"]
            for i, s in enumerate(entry["slots"]):
                row = entry["rows"][s["id"]]
                result = row["outcome"] if s["stronger_color"] == "B" else dict(W="L", L="W", D="D", U="U")[row["outcome"]]
                names = [NAMES.get(s["rank"] + s["players"][c], s["players"][c]) for c in "BW"]
                source = t.RUN / stage / f"batch-{i // t.BATCH:03}/games" / s["id"] / "match.sgf"
                writer.writerow([stage, s["id"], s["variant"], s["pair"], s["rank"], *names, result,
                                 row["status"], row["verified"], row["reason"], row["plies"], row["receipt"],
                                 os.path.relpath(source, path.parent) if source.is_file() else ""])


def publish(stage, digest, output):
    if output.resolve().parent != t.RUN.resolve():
        raise ValueError("Use a fresh folder in the calibration run")
    history = fit.chain(stage, digest)
    report, cards = summarize(history)
    output.mkdir()
    save_json(output / "summary.json", report)
    save_json(output / "players.json", dict(players={k: dict(card=v) for k, v in cards.items()}))
    games(output / "games.csv", history)
    (output / "review.html").write_text(page(report))
    build_site(output / "game", cards)
    inputs = [t.PLAN, fit.PLAN, t.__file__, fit.__file__, __file__, TEMPLATE, OLD,
              t.SCORES, t.prior.RELEASE / "scores.json", "tools/persona_cards.py", "tools/persona_site.py",
              "tools/persona_names.py", "web/bundle.py", *sorted(Path("web/src").glob("*.*"))]
    for entry in history:
        root = t.RUN / entry["plan"]["stage"]
        inputs.extend([root / name for name in ("plan.json", "schedule.json", "complete.json")])
    files = list(output.glob("*.*")) + list((output / "game/site").iterdir())
    manifest = dict(inputs={os.path.relpath(p): file_hash(p) for p in inputs if Path(p).is_file()},
                    files={str(f.relative_to(output)): file_hash(f) for f in files if f.is_file()})
    print(save_json(output / "manifest.json", manifest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=t.STAGES[1:])
    p.add_argument("digest")
    p.add_argument("output", nargs="?", type=Path, default=OUT)
    args = p.parse_args()
    os.umask(0o077)
    publish(args.stage, args.digest, args.output)
