"""Publish the checks, matched controls, lineup sensitivity and private player cards."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from kenggo.checkpoints import file_hash, save_json
from tools import persona_eight as e
from tools import persona_eight_fit as fit
from tools import persona_five_fit as paired_fit
from tools import persona_five_report as old
from tools.persona_cards import build_site, pinned
from tools.persona_names import NAMES

TEMPLATE = Path("tools/persona_eight_report.html")
OUT = e.RUN / "published"
ROBIN = e.five.prior.RUN / "published/games.csv"
ROBIN_PIN = "f871760bcd4babb2fee58a324ca2f5d128003e6a240d060715b9b3b4247deb65"
REVERSE = dict(W="L", L="W", D="D", U="U")


def prior_games():
    codes = {name: k[-1] for k, name in NAMES.items()}
    codes.update({"Human SL": "human", "KengGo": "original", "human": "human", "original": "original"})
    table = {k: {} for k in NAMES}
    checks = e.LAST / "games.csv"
    for path, pin in ((ROBIN, ROBIN_PIN), (checks, e.read(e.LAST / "manifest.json", e.RELEASE)["files"]["games.csv"])):
        series = {}
        for row in csv.DictReader(pinned(path, pin).decode().splitlines()):
            if path == checks and (row["stage"] != "check" or row["variant"] != "selected"):
                continue
            rank = row.get("rank", row.get("level"))
            pair = row["game"].rsplit("-", 1)[0] if path == ROBIN else row["pair"]
            for side, color, other in (("B", "black", "white"), ("W", "white", "black")):
                code, rival = codes[row[color]], codes[row[other]]
                if code in e.d.ANCHORS:
                    continue
                group = series.setdefault((rank + code, rival), {}).setdefault(pair, {})
                result = row["black_result"]
                if side in group:
                    raise ValueError("Repeated historical game")
                group[side] = (result if side == "B" else REVERSE[result], row["verified"] == "True")
        for (k, rival), pairs in series.items():
            table[k][rival] = pairs
    if len(table) != 120 or any(len(games) != 11 for games in table.values()):
        raise ValueError("Incomplete field")
    return table


def inverse(pairs):
    return {i: {("W" if c == "B" else "B"): (REVERSE[result], ok)
                for c, (result, ok) in game.items()} for i, game in pairs.items()}


def sensitivity(before, games, accepted):
    after = {k: dict(duels) for k, duels in before.items()}
    for k in accepted:
        after[k] = games[k]
        for code, pairs in games[k].items():
            rival = k[:-1] + code
            if rival in after and rival not in accepted:
                after[rival][k[-1]] = inverse(pairs)
    return {k: dict(old=fit.measure(before[k]), current=fit.measure(duels),
                    refreshed=sum(g is not before[k][q] for q, g in duels.items()))
            for k, duels in after.items()}


def comparison(data):
    results, samples = {}, []
    for k in e.TARGETS:
        original, selected = fit.matched(data, k)
        rows = [fit.measure(group) for group in (original, selected)]
        paired = [np.mean([old.draws(k, q, series, "eight-matched") for q, series in sorted(group.items())], axis=0)
                  for group in (original, selected)]
        delta = e.five.calibration.worst(paired[0]) - e.five.calibration.worst(paired[1])
        samples.append(delta)
        results[k] = dict(old=rows[0], selected=rows[1], gain=old.error(rows[0]) - old.error(rows[1]),
                          interval=np.quantile(delta, [.025, .975]).tolist())
    mean = float(np.mean([r["gain"] for r in results.values()]))
    interval = np.quantile(np.mean(samples, axis=0), [.025, .975]).tolist()
    return dict(players=results, gain=mean, interval=interval, useful=mean >= .02 and interval[0] > 0)


def accepted(current):
    return {k for level in fit.LEVELS if all(current[x]["passed"] for x in level) for k in level}


def card(before, attempt):
    if not attempt["passed"]:
        raise ValueError("Failed check")
    panels = attempt["panels"]
    updated = old.card(before, attempt["mix"], panels)
    updated.pop("previous", None)
    updated["priorMix"] = {key: before[key] for key in ("matched", "scores", "check", "previous") if key in before}
    updated["check"]["source"] = "50% field check"
    updated["check"]["field"]["interval"] = [round(100 * x, 2) for x in panels["field"]["interval"]]
    return updated


def summarize(history):
    cards = e.cards()
    checks, stages, current = {}, [], {}
    for i, entry in enumerate(history):
        plan = entry["plan"]
        stage = plan["stage"]
        stats = e.five.calibration.summary([dict(id=s["id"], stage="holdout") for s in entry["slots"]],
                                          entry["rows"])["holdout"]
        stages.append(dict(label=stage, active=plan["active"], digest=entry["digest"], seconds=entry["seconds"], **stats))
        if i == 0:
            continue
        games, _ = paired_fit.latest(history[:i + 1])
        checks[stage] = {}
        for k in entry["data"]["selected"]:
            row = dict(fit.assess(games[k]), mix=plan["options"]["selected"][k], stage=stage)
            checks[stage][k] = current[k] = row
    apply = accepted(current)
    field = sensitivity(prior_games(), games, apply)
    players = {}
    for k in e.TARGETS:
        last = current[k]
        probes = {label: dict(fit.assess(cells[k]), mix=history[0]["plan"]["options"][label][k])
                  for label, cells in history[0]["data"].items()}
        players[k] = dict(name=NAMES[k], start=cards[k]["matched"], applied=k in apply, last=last,
                          screen=probes, duels={q: paired_fit.score({q: series}) for q, series in games[k].items()})
        if k in apply:
            if field[k]["current"] != last["panels"]["field"]:
                raise ValueError("Wrong released field")
            cards[k] = card(cards[k], last)
    return dict(players=players, names=NAMES, checks=checks, stages=stages, field=field,
                comparison=comparison(history[1]["data"])), cards


def page(report):
    path = e.LAST / "review.html"
    earlier = pinned(path, e.read(e.LAST / "manifest.json", e.RELEASE)["files"]["review.html"]).decode()
    earlier = earlier.replace('href="./', f'href="{os.path.relpath(e.LAST, OUT)}/')
    earlier = earlier.replace("KengGo · Five-player calibration</title>", "KengGo · Centering eight players</title>")
    begin = earlier.index('<div id="five">')
    end = earlier.index('<section class="chapter" id="training">')
    past = earlier[begin:end].replace("<h1>", "<h2>").replace("</h1>", "</h2>")
    data = json.dumps(report, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return (earlier[:begin] + TEMPLATE.read_text().replace("__EIGHT__", data) +
            '<details id="e-past"><summary class="wrap">Earlier calibration runs</summary>' +
            past + '</main></details><main class="wrap">' + earlier[end:])


def export_games(path, history):
    with path.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(["stage", "game", "variant", "pair", "rank", "black", "white", "black_result",
                         "status", "verified", "reason", "plies", "receipt_sha256", "sgf"])
        for entry in history:
            stage = entry["plan"]["stage"]
            for i, s in enumerate(entry["slots"]):
                row = entry["rows"][s["id"]]
                result = row["outcome"] if s["stronger_color"] == "B" else REVERSE[row["outcome"]]
                names = [NAMES.get(s["rank"] + s["players"][c], s["players"][c]) for c in "BW"]
                source = e.RUN / stage / f"batch-{i // e.five.BATCH:03}/games" / s["id"] / "match.sgf"
                writer.writerow([stage, s["id"], s["variant"], s["pair"], s["rank"], *names, result,
                                 row["status"], row["verified"], row["reason"], row["plies"], row["receipt"],
                                 os.path.relpath(source, path.parent) if source.is_file() else ""])


def publish(stage, digest, output):
    if output.resolve().parent != e.RUN.resolve():
        raise ValueError("Use a fresh folder in the run")
    history = fit.chain(stage, digest)
    report, cards = summarize(history)
    output.mkdir()
    save_json(output / "summary.json", report)
    save_json(output / "players.json", dict(players={k: dict(card=v) for k, v in cards.items()}))
    export_games(output / "games.csv", history)
    (output / "review.html").write_text(page(report))
    build_site(output / "game", cards)
    inputs = [e.PLAN, fit.PLAN, e.__file__, fit.__file__, paired_fit.__file__, old.__file__, __file__, TEMPLATE,
              e.five.SCORES, ROBIN, e.five.prior.RELEASE / "scores.json", "tools/persona_cards.py",
              "tools/persona_site.py", "tools/persona_names.py", "web/bundle.py", *sorted(Path("web/src").glob("*.*")),
              *[e.LAST / name for name in ("games.csv", "manifest.json", "review.html", "summary.json",
                                            "players.json", "game/site/index.html")]]
    for entry in history:
        root = e.RUN / entry["plan"]["stage"]
        inputs.extend([root / name for name in ("plan.json", "schedule.json", "complete.json")])
    files = list(output.glob("*.*")) + list((output / "game/site").iterdir())
    manifest = dict(inputs={os.path.relpath(p): file_hash(p) for p in inputs if Path(p).is_file()},
                    files={str(f.relative_to(output)): file_hash(f) for f in files if f.is_file()})
    print(save_json(output / "manifest.json", manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=e.STAGES[1:])
    parser.add_argument("digest")
    parser.add_argument("output", nargs="?", type=Path, default=OUT)
    args = parser.parse_args()
    os.umask(0o077)
    publish(args.stage, args.digest, args.output)
