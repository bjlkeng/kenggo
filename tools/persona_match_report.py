"""Publish the verified match review locally and export the display cards."""

import csv
import json
import os
from pathlib import Path
import re

from kenggo.checkpoints import file_hash, save_json
from kenggo.learning_review import insert, source_pins
from kyu_cross_rank_runtime import read
from tools import persona_calibration as analysis
from tools.persona_cards import build_site, pinned
from tools.persona_matches import ANCHORS, BASE, RUN
from tools.persona_names import NAMES

PRIOR = Path("runs/e3-persona-full-2026-12-23/review.html")
PRIOR_PIN = "93a2d4cf79bc096adf0d1d57e1415e99ca53c177ebf1c192b9a8d5b3895dc29a"
TEMPLATE = Path("tools/persona_match_report.html")


def training():
    earlier = pinned(PRIOR, PRIOR_PIN).decode()
    history = json.loads(re.search(r'id="learning-data" type="application/json">(.*?)</script>', earlier, re.S)[1])
    prior = json.loads(re.search(r'id="measurements">(.*?)</script>', earlier, re.S)[1])["full"]
    runs = {}
    for r in prior["runs"]:
        runs[r["seed"]] = {arm: [dict(round=pt["round"], training=pt["metrics"]["train_monitor"],
                                      validation=pt["metrics"]["epoch_validation"], online=pt["online"])
                                  for pt in rounds] for arm, rounds in r["curves"].items()}
    return history, dict(runs=runs, results={k: v["metrics"] for k, v in prior["results"].items()})


def verdict(players, change):
    def inside(row, method, uncertainty=False):
        for key in ANCHORS:
            cell = row["panels"][key][method]
            lo, hi = cell["interval"] if uncertainty else (cell["low"], cell["high"])
            if lo < .4 or hi > .6:
                return False
        return True

    flags = []
    for who, player in players.items():
        for rival in ANCHORS:
            methods = ["screen", "locked"]
            if player["standard"] != player["locked"]:
                methods.append("standard")
            for method in methods:
                cell = player["panels"][rival][method]
                if cell["faults"] > cell["n"] * .05 or cell["counts"]["U"] > cell["n"] * .20:
                    flags.append([who, rival, method])
    passed = bool(change and change["gain"] >= .02 and change["interval"] and change["interval"][0] > 0
                  and not flags)
    return dict(both=sum(inside(row, "locked") for row in players.values()),
                standard=sum(inside(row, "standard") for row in players.values()),
                precise=sum(inside(row, "locked", True) for row in players.values()), flags=flags, passed=passed)


def write_scores(path, players):
    with path.open("x") as out:
        writer = csv.writer(out)
        writer.writerow(["level", "profile", "name", "opponent", "setting", "n", "wins", "losses", "draws", "U",
                         "black_W_L_D_U", "white_W_L_D_U", "low", "high", "lower95", "upper95", "unverified",
                         "sample", "top", "search5", "search8"])
        for key in BASE:
            row = players[key]
            for panel, result in row["panels"].items():
                for setting in ("screen", "standard", "locked"):
                    if setting not in result:
                        continue
                    cell = result[setting]
                    colors = [" / ".join(str(cell["colors"][c][k]) for k in "WLDU") for c in "BW"]
                    writer.writerow([key[:-1], key[-1], NAMES[key], panel, setting, cell["n"],
                                     *(cell["counts"][k] for k in "WLDU"), *colors, cell["low"], cell["high"],
                                     *cell["interval"], cell["faults"],
                                     *row["locked" if setting == "locked" else "standard"]])


def page(data):
    history, earlier = training()
    raw = json.dumps(dict(data, learning=earlier), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = TEMPLATE.read_text()
    if template.count("__MATCH_DATA__") != 1:
        raise ValueError("Expected one calibration data marker")
    page = insert(template.replace("__MATCH_DATA__", raw), history)
    start = page.index('<section id="learning-review"')
    end = page.index("<main", start)
    return page[:start] + page[end:].replace("<!-- earlier -->", page[start:end])


def publish(output):
    root = RUN / "matches"
    slots, rows, settings = analysis.load(root)
    players, change = analysis.player_scores(slots, rows, settings)
    decision = verdict(players, change)
    plan = read(root / "selection.json", analysis.SELECTION)
    stages = analysis.summary(slots, rows)
    hours = sum(read(root / name / "complete.json")["seconds"] for name in ("screen", "holdout")) / 3600
    data = dict(players=players, comparison=change, verdict=decision, summary=stages, hours=hours,
                games=len(slots), pairs=plan["pairs"], peers=plan["peer_pairs"])
    html = page(data)
    output.mkdir()
    (output / "review.html").write_text(html)
    save_json(output / "scores.json", data)
    write_scores(output / "scores.csv", players)
    analysis.write_games(output / "games.csv", slots, rows)
    build_site(output / "game", {who: row["card"] for who, row in players.items()})
    sources = [TEMPLATE, PRIOR, *[Path("tools") / ("persona_" + f + ".py")
                                 for f in ("match_report", "calibration", "cards", "names")],
               root / "selection.json", root / "screen/complete.json", root / "holdout/complete.json",
               Path("plan/e3_persona_calibration_v1.md")]
    outputs = [p for p in output.iterdir() if p.is_file()] + list((output / "game/site").iterdir())
    manifest = dict(files={str(p.relative_to(output)): file_hash(p) for p in outputs}, history=source_pins(),
                    sources={str(p): file_hash(p) for p in sources})
    print(decision, change, stages, flush=True)
    print(save_json(output / "manifest.json", manifest))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    os.umask(0o077)
    publish(parser.parse_args().output)
