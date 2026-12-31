"""Rebuild the local tournament review from sealed games and GPU observations."""

import argparse
import csv
import json
import os
from pathlib import Path

from kenggo.checkpoints import file_hash, save_json
from tools import persona_robin as t
from tools import persona_robin_boards as boards
from tools import persona_robin_stats as stats
from tools.persona_cards import pinned

TEMPLATE = Path("tools/persona_robin_report.html")
EARLIER = t.RELEASE / "review.html"
EARLIER_SHA = "b67278886238dc9cf5824f4c84dd1eab835029b40d2cf4ef4fedbf3ddce994f2"
PUBLISH = t.RUN / "published"


def games_csv(path, rounds):
    with path.open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "game", "level", "black", "white", "black_result", "status", "verified",
                         "plies", "white_halfpoints", "reason", "receipt_sha256", "sgf"])
        for n, _, slots, rows in rounds:
            for s in slots:
                r = rows[s["id"]]
                black = stats.results(s, r["outcome"])[s["players"]["B"]]
                game = boards.recovery.game_root(n, s["id"]) / "games" / s["id"] / "match.sgf"
                writer.writerow([n, s["id"], s["rank"], *(stats.name(s["rank"], s["players"][c]) for c in "BW"),
                                 black, r["status"], r["verified"], r["plies"],
                                 (r["stats"] or {}).get("white_halfpoints"), r["reason"], r["receipt"],
                                 os.path.relpath(game, path.parent) if r["receipt"] and game.is_file() else ""])


def scores(row):
    return [row["n"], *(row["counts"].get(k, 0) for k in "WLDU"), row["faults"], row["low"], row["high"]]


def tables(folder, report):
    fields = ["games", "wins", "losses", "draws", "undecided", "faults", "lower", "upper"]
    with (folder / "players.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["level", "code", "name", *fields, "ci_low", "ci_high", *t.design.RULES,
                         *[f"{label}_{item}" for label in stats.TRAITS for item in ("rate", "hits", "eligible")]])
        for rank, level in report["players"].items():
            for code, p in level.items():
                traits = [v for x, pair in zip(p["rates"], p["counts"]) for v in (x, *pair)]
                writer.writerow([rank, code, p["name"], *scores(p["score"]), *p["score"]["interval"],
                                 *(p["mix"] or [""] * 4), *traits])
    with (folder / "pairs.csv").open("x") as f:
        writer = csv.writer(f)
        phases = ("all", "opening", "middle")
        columns = [f"{phase}_{k}" for phase in phases for k in boards.METRICS]
        writer.writerow(["level", "scored_player", "rival", *fields, "quality_flag", *columns])
        for r, level in report["players"].items():
            for a, b in t.PAIRS:
                row = level[a]["duels"][b]
                if (a, b) in stats.PAIRS:
                    i = stats.PAIRS.index((a, b))
                    metrics = [v for phase in phases for v in report["boards"]["levels"][r][phase]["pairs"][i]]
                else:
                    metrics = [""] * len(columns)
                writer.writerow([r, level[a]["name"], level[b]["name"], *scores(row), row["quality"], *metrics])


def page(data):
    earlier = pinned(EARLIER, EARLIER_SHA).decode()
    old = earlier.replace('href="./', f'href="{os.path.relpath(EARLIER.parent, PUBLISH)}/')
    old = old.replace("KengGo · Player mix</title>", "KengGo · Same-level round robin</title>")
    start = old.index("<header>")
    end = old.index('<section class="chapter" id="training">')
    history = old[start:end].replace("<h1>", "<h2>").replace("</h1>", "</h2>")
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    new = TEMPLATE.read_text().replace("__ROUND_ROBIN__", raw)
    return (old[:start] + new + '<details id="robin-history"><summary class="wrap">'
            'Previous calibration studies and player cards</summary>' + history +
            '</main></details><main class="wrap">' + old[end:])


def publish(pin, folder):
    if folder.resolve().parent != t.RUN.resolve():
        raise ValueError("Use a new directory in the study folder")
    done = t.read(boards.PROBES / "complete.json", pin)
    sources = t.read(boards.PROBES / "freeze.json", done["freeze"])
    rounds = list(boards.matches(sources["rounds"]))
    data = stats.analyze(rounds, pin)
    data["gpu"] = dict(start=done["start"]["utc"], end=done["end"]["utc"],
                       policies=sum(done["calls"].values()), leads=done["queries"])
    folder.mkdir()
    save_json(folder / "summary.json", data)
    games_csv(folder / "games.csv", rounds)
    tables(folder, data)
    (folder / "review.html").write_text(page(data))
    code = [Path(p) for p in (t.PLAN, t.__file__, boards.__file__, stats.__file__, __file__, TEMPLATE,
                              boards.recovery.PLAN, boards.recovery.FIRST_PLAN, boards.recovery.SECOND_PLAN,
                              boards.recovery.__file__, boards.recovery.STOP / "v2-persona_robin_recovery.py",
                              boards.recovery.STOP / "persona_robin_recovery.py",
                              "tools/persona_names.py", "tools/persona_calibration.py", EARLIER)]
    manifest = dict(inputs=sources, probes=pin, files={p.name: file_hash(p) for p in folder.iterdir()},
                    code={os.path.relpath(p): file_hash(p) for p in code})
    print(save_json(folder / "manifest.json", manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin", help="SHA-256 of boards/complete.json")
    parser.add_argument("folder", nargs="?", type=Path, default=PUBLISH)
    args = parser.parse_args()
    os.umask(0o077)
    publish(args.pin, args.folder)
