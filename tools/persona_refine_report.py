"""Rebuild the private lineup, its first matched comparison and its later checks."""

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

from kenggo.checkpoints import file_hash, save_json
from tools import persona_refine as r
from tools import persona_refit as fit
from tools import persona_resume as restart
from tools.persona_cards import build_site, pinned
from tools.persona_names import NAMES

ANCHORS = r.design.ANCHORS
SOURCE = dict(prior="Earlier check", check="First recheck", repair1="Second recheck", repair2="Third recheck")
TEMPLATE = Path("tools/persona_refine_report.html")
EARLIER = r.BASELINE.with_name("review.html")
EARLIER_SHA = "fdf9792ba9a2d7b18fc69ac73ac04517921da2a8ac70bdf5234dcded1550975e"


def measure(cell, *key):
    rng = np.random.default_rng(r.design.seed("v2-bootstrap", *key))
    score, draws, _ = r.analysis.score([cell["pairs"]], rng)
    if any(score[k] != cell[k] for k in ("low", "high", "n", "counts")):
        raise ValueError("Pair scores differ from the game tally")
    score["faults"] = cell["faults"]
    return score, draws


def average(errors):
    before, after, delta = (np.mean([e[k] for e in errors], axis=0) for k in ("before", "after", "delta"))
    center = float(before - after)
    if all(e["identical"] for e in errors):
        interval = [0., 0.]
    elif np.ptp(delta) < 1e-12:
        n = sum(e["pairs"] for e in errors)
        radius = 2 * math.sqrt(math.log(40) / (2 * n))
        interval = [max(-.5, center - radius), min(.5, center + radius)]
    else:
        interval = np.quantile(delta, [.025, .975]).tolist()
    return dict(before=float(before), after=float(after), gain=center, interval=interval)


def matched(previous, choice, slots, rows):
    """Only the common first 50 pairs. Include a retained rule once with a known zero difference."""
    subset = [s for s in slots if int(s["pair"].split("-")[-1]) < choice["controls"]]
    cells = r.by_match(subset, {s["id"]: rows[s["id"]] for s in subset})
    errors, details = [], {}
    for key, option in choice["options"].items():
        identical = previous[key]["locked"] == option["proposed"]
        old, new, both = {}, {}, []
        for anchor in ANCHORS:
            trial = cells[key, anchor, "proposed"]
            control = trial if identical else cells[key, anchor, "previous"]
            if control["pairs"].keys() != trial["pairs"].keys() or len(trial["pairs"]) != choice["controls"]:
                raise ValueError("Expected identical controls and check starts")
            old[anchor], a = measure(control, "matched", key, anchor)
            new[anchor], b = measure(trial, "matched", key, anchor)
            both.append(dict(anchor=anchor, pairs=choice["controls"], identical=identical,
                             before=max(.5 - control["low"], control["high"] - .5),
                             after=max(.5 - trial["low"], trial["high"] - .5),
                             delta=r.analysis.worst(a) - r.analysis.worst(b)))
        details[key] = dict(old=old, new=new, error=average(both))
        errors.extend(both)
    result = {a: average([e for e in errors if e["anchor"] == a]) for a in ANCHORS}
    pooled = average(errors)
    useful = pooled["gain"] >= .02 and pooled["interval"][0] > 0 and all(result[a]["gain"] >= 0 for a in ANCHORS)
    regressed = [key for key, val in details.items() if val["error"]["gain"] < -1e-12]
    return dict(result, all=pooled, useful=useful, regressed=regressed), details


def attempt(mix, panels):
    return dict(mix=mix, panels=panels, inside=all(r.passed(panels[a]) for a in ANCHORS))


def lineup(players):
    misses, precise = [], 0
    for key, row in players.items():
        stage = row["source"] = next(s for s in reversed(SOURCE) if s in row["attempts"])
        last = row["attempts"][stage]
        if not last["inside"]:
            misses.append(key)
        panels = last["panels"]
        precise += int(last["inside"] and all(.4 <= m["interval"][0] <= m["interval"][1] <= .6
                                              for m in panels.values()))
        scores = [dict(label=r.analysis.PANELS[a], n=m["n"], low=round(100*m["low"], 1),
                       high=round(100*m["high"], 1), interval=[round(100*v, 1) for v in m["interval"]])
                  for a, m in panels.items()]
        row["card"].update(scores=scores, matched=last["mix"], check=dict(source=SOURCE[stage], inside=last["inside"]))
    return dict(passed=len(players) - len(misses), misses=misses, precise=precise)


def collect(stages, history):
    previous, failures = r.prior()
    first, _, games, rows = stages["check"]
    comparison, controls = matched(previous, first, games, rows)
    players = {}
    for key in r.design.BASE:
        original = previous[key]
        prior = attempt(original["locked"], {a: original["panels"][a]["locked"] for a in ANCHORS})
        players[key] = dict(card=original["card"].copy(), attempts=dict(prior=prior), standard=original["standard"])
        if key in failures:
            players[key].update(matched=controls[key], scan={})
    stages_summary = {}
    for stage, (choice, cells, slots, results) in stages.items():
        for key, variants in choice["options"].items():
            for variant, weights in variants.items():
                scores = {a: measure(cells[key, a, variant], stage, key, a)[0] for a in ANCHORS}
                if stage == "scan":
                    players[key]["scan"][variant] = attempt(weights, scores)
                else:
                    players[key]["attempts"][stage] = attempt(weights, scores)
        # Reuse the first study's accounting over every game, including controls and failures.
        cost = r.analysis.summary([dict(id=s["id"], stage="holdout") for s in slots], results)["holdout"]
        stages_summary[stage] = dict(cost, **history[stage], targets=len(choice["options"]), pairs=choice["pairs"])
        if stage != "scan":
            stages_summary[stage]["inside"] = sum(players[k]["attempts"][stage]["inside"] for k in choice["options"])
    return dict(players=players, summary=stages_summary, comparison=comparison, verdict=lineup(players),
                stages=list(stages), sources=SOURCE)


def write_scores(path, players):
    with path.open("x") as f:
        out = csv.writer(f)
        out.writerow(["id", "name", "series", "opponent", "games", "W", "L", "D", "U", "unverified",
                      "black_W_L_D_U", "white_W_L_D_U", "low", "high", "lo95", "hi95", "in_target",
                      "sample", "top", "search5", "search8"])
        for key, player in players.items():
            series = dict(player["attempts"])
            if "matched" in player:
                for code, value in player["scan"].items():
                    series["scan-" + code] = value
                for tag, stage in [("old", "prior"), ("new", "check")]:
                    series["subset-" + tag] = attempt(series[stage]["mix"], player["matched"][tag])
            for tag, value in series.items():
                for a, m in value["panels"].items():
                    colors = [" / ".join(str(m["colors"][c].get(x, 0)) for x in "WLDU") for c in "BW"]
                    out.writerow([key, player["card"]["name"], tag, a, m["n"],
                                  *(m["counts"].get(x, 0) for x in "WLDU"), m["faults"], *colors,
                                  m["low"], m["high"], *m["interval"], r.passed(m), *value["mix"]])


def write_games(path, stages):
    with path.open("x") as f:
        out = csv.writer(f)
        out.writerow(["stage", "game", "pair", "variant", "player", "name", "color", "opponent", "result",
                      "status", "verified", "plies", "reason", "receipt_sha256", "sgf"])
        for stage, (_, _, slots, rows) in stages.items():
            for i, s in enumerate(slots):
                row = rows[s["id"]]
                key, opp, side, result = next(r.design.sides(s, row["outcome"]))
                folder = restart.REST if stage == "check" and i >= restart.START else r.RUN / stage
                sgf = folder / "games" / s["id"] / "match.sgf"
                out.writerow([stage, s["id"], s["pair"], s["variant"], key, NAMES[key], side, opp, result,
                              row["status"], row["verified"], row["plies"], row["reason"], row["receipt"],
                              os.path.relpath(sgf, path.parent) if sgf.is_file() else ""])


def page(data):
    earlier = pinned(EARLIER, EARLIER_SHA).decode()
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    part = TEMPLATE.read_text().replace("__REFINEMENT__", raw)
    prior = os.path.relpath(EARLIER.parent, r.RUN / "release")
    html = earlier.replace('href="./', f'href="{prior}/')
    html = html.replace("KengGo · Personality calibration</title>", "KengGo · Player mix</title>")
    # Keep the original interactive study and shared learning review intact in this new page.
    start = html.index("<header>")
    end = html.index('<section class="chapter" id="training">')
    return (html[:start] + part + html[start:end].replace("<h1>", "<h2>").replace("</h1>", "</h2>") +
            '</main></details><main class="wrap">' + html[end:])


def publish(last, digest, output, summary_only=False):
    context, history, stages = fit.replay(last, digest)
    data = collect(stages, history)
    if sorted(data["verdict"]["misses"]) != sorted(context[2]):
        raise ValueError("Lineup disagrees with selection replay")
    print({k: s.get("inside") for k, s in data["summary"].items() if k != "scan"}, data["verdict"], flush=True)
    print(data["comparison"], flush=True)
    if summary_only:
        return
    if output.resolve().parent != r.RUN.resolve():
        raise ValueError("Use a new directory in the study folder")
    output.mkdir()
    save_json(output / "scores.json", data)
    write_scores(output / "scores.csv", data["players"])
    write_games(output / "games.csv", stages)
    (output / "review.html").write_text(page(data))
    build_site(output / "game", {k: p["card"] for k, p in data["players"].items()})
    sources = [r.BASELINE, EARLIER, TEMPLATE, Path(__file__), Path("tools/persona_cards.py"),
               Path("tools/persona_site.py"), Path("tools/persona_names.py"), Path("web/bundle.py"),
               Path("web/index.html"), Path("web/public/mark.svg"), Path("web/notices.py"), Path("web/sw.js"),
               Path("web/package-lock.json"), *sorted(Path("web/src").iterdir())]
    for stage in stages:
        sources.extend([r.RUN / (stage + ".json"), r.RUN / stage / "freeze.json", r.RUN / stage / "complete.json"])
    sources.extend([Path("tools/persona_recover.py"), Path("tools/persona_resume.py"),
                    Path("plan/e3_persona_recovery_v2.md"), restart.STOP / "inputs.json",
                    restart.STOP / "replayed.json", restart.REST / "freeze.json", restart.REST / "complete.json"])
    files = [p for p in output.iterdir() if p.is_file()] + list((output / "game/site").iterdir())
    manifest = dict(files={str(p.relative_to(output)): file_hash(p) for p in files},
                    sources={os.path.relpath(p): file_hash(p) for p in sources})
    print(save_json(output / "manifest.json", manifest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=r.STAGES[1:])
    p.add_argument("digest")
    p.add_argument("output", type=Path, nargs="?", default=r.RUN / "release")
    p.add_argument("--summary-only", action="store_true")
    os.umask(0o077)
    args = p.parse_args()
    publish(args.stage, args.digest, args.output, args.summary_only)
