"""Export an offline per-matchup chart, counts and report for light direct search."""

import argparse
import csv
from html import escape
import json
import os
from pathlib import Path
import re

import study


PANELS = {"sl": "Same rank against KataGo Human SL", "self": "Adjacent KengGo settings"}
HISTORY_PIN = "21af9f5ee8af389db3f6997fb942ce1b21ac622f2f16cd15d392629bc4ce1b3d"
CSS = """
:root{color-scheme:light;--ink:#172c3b;--muted:#465c66;--teal:#17736e;--target:#a64a16}
*{box-sizing:border-box}body{margin:0;background:#f6f8f7;color:var(--ink);font:16px/1.45 system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:26px clamp(12px,3vw,38px)}h1{font-size:clamp(24px,4vw,36px);line-height:1.13;margin:0 0 .5em}
h2{font-size:21px;margin:0 0 .15em}p{max-width:85ch;margin:.45em 0 1em}small{color:var(--muted)}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,425px),1fr));gap:12px}
.panel,details{background:white;border:1px solid #c9d5d4;border-radius:8px;padding:14px;margin:4px 0}
.row{border-top:1px solid #e2e8e5;padding:6px 0}.labels,.scale{display:flex;justify-content:space-between;gap:6px}
.labels strong{font-size:15px}.labels span{font-variant-numeric:tabular-nums;font-size:14px}
.track{position:relative;height:22px;margin:2px 0;background:linear-gradient(to right,#dfe6e3 1px,transparent 1px) 0 0/25% 100%}
.fill,.unknown,.interval,.goal{position:absolute;display:block}
.fill{top:8px;height:8px;left:0;background:var(--teal)}
.unknown{top:8px;height:8px;background:repeating-linear-gradient(120deg,#18766f 0 1px,#c3e0dc 1px 4px)}
.interval{height:5px;top:4px;border:1px solid var(--ink);border-bottom:0}
.goal{top:1px;bottom:1px;width:2px;background:var(--target)}.scale{font-size:11px;color:var(--muted)}
.row small{display:block;font-size:12px;font-variant-numeric:tabular-nums}summary{cursor:pointer;font-weight:650}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.4em .5em;border-bottom:1px solid #dae4df}
a{color:#075f65}details{margin-top:12px}.scroll{overflow:auto}h3{margin-bottom:.4em}
"""


def percentage(value):
    return f"{value*100:.1f}".rstrip("0").rstrip(".") + "%"


def span(bounds):
    a, b = map(percentage, bounds)
    return a if a == b else f"{a}–{b}"


def matchup(row):
    if row["panel"] == "sl":
        return row["edge"]
    weak, strong = row["edge"].split("-")
    return f"{strong} vs {weak}"


def chart(cells):
    groups = []
    for panel, title in PANELS.items():
        perspective = "KengGo score, starting from the empty board." if panel == "sl" else (
            "Score of the stronger-labelled setting, from move nine.")
        rows = []
        for c in (row for row in cells if row["panel"] == panel):
            low, high = [x*100 for x in c["score_bounds"]]
            ci_low, ci_high = [x*100 for x in c["score_interval_95"]]
            counts = c["counts"]
            numbers = " · ".join(f"{counts[key]}{key}" for key in ("W", "L", "D", "U"))
            rows.append(f'<div class="row" data-matchup="{escape(c["edge"])}"><div class="labels">'
                        f'<strong>{escape(matchup(c))}</strong><span>{span(c["score_bounds"])}</span></div>'
                        '<div class="track" aria-hidden="true">'
                        f'<i class="fill" style="width:{low:.4f}%"></i>'
                        f'<i class="unknown" style="left:{low:.4f}%;width:{high-low:.4f}%"></i>'
                        f'<i class="interval" style="left:{ci_low:.4f}%;width:{ci_high-ci_low:.4f}%"></i>'
                        f'<i class="goal" style="left:{100*c["target"]:.4f}%"></i></div>'
                        f'<small>{numbers} · 95% interval {span(c["score_interval_95"])}'
                        f' · target {percentage(c["target"])}</small></div>')
        groups.append(f'<section class="panel" data-panel="{panel}"><h2>{title}</h2><p>{perspective}</p>'
                      '<div class="scale" aria-hidden="true"><span>0%</span><span>50%</span><span>100%</span></div>'
                      + "".join(rows) + "</section>")
    return ('<p>100 games per matchup, with colors reversed across 50 pairs. The solid bar shows points secured. '
            'Hatching adds games with unresolved outcomes. The bracket shows the pointwise 95% interval. '
            'The orange line marks the comparison target.</p><div class="panels">' + "".join(groups) + "</div>")


def page(body):
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Light direct search across 23 matchups</title><style>' + CSS +
            '</style></head><body><main><h1>Light direct search across 23 matchups</h1>' + body + '</main></body></html>')


def readout(group):
    panels = group["methods"][study.METHOD]["panels"]
    lines = []
    for k, name in PANELS.items():
        cells = [c for c in group["cells"] if c["panel"] == k]
        below = [matchup(c) for c in cells if c["score_interval_95"][1] < c["target"]]
        above = [matchup(c) for c in cells if c["score_interval_95"][0] > c["target"]]
        lo, hi = panels[k]["distance_bounds"]
        err = f"{lo*100:.1f}" if abs(lo-hi) < .000001 else f"{lo*100:.1f}–{hi*100:.1f}"
        lines.append(f"{name} averaged {err} percentage points of absolute error across its matchups. "
                     f"Pointwise intervals fell below target in {len(below)}"
                     + (f" ({', '.join(below)})" if below else "") + f" and above target in {len(above)}"
                     + (f" ({', '.join(above)})" if above else "") + ".")
    return lines


def history(run, frozen):
    from kenggo import learning_review
    from kyu_cross_rank_runtime import fingerprint

    source = run.parent / study.LAST / "publication/review-v3/review-v3.html"
    if fingerprint(source) != HISTORY_PIN:
        raise ValueError("Prior learning history changed")
    match = re.search(rb'<script id="learning-data" type="application/json">(.*?)</script>', source.read_bytes(), re.S)
    h = json.loads(match[1])
    if not any((series.get("checkpoint") or {}).get("sha256") == frozen["checkpoint"]["sha256"]
               for r in h["runs"] for series in r["training"].values()):
        raise ValueError("Prior review does not contain the source checkpoint")
    for r in h["runs"]:
        r["current"] = False
    current = learning_review.normalize({"bundle_id": "light_direct_100", "training": {}, "evaluations": {}},
        {"title": "Light direct search, 100 games per matchup", "short": "Light direct ×100",
         "description": "Zero training updates. One frozen policy and fixed rank mixtures played 2,300 scheduled games."})
    current["current"] = True
    h["runs"].append(current)
    h["history_sources"].append({"path": str(source), "sha256": HISTORY_PIN})
    return learning_review.insert("<main></main>", h).removesuffix("\n<main></main>")


def write_rows(path, rows):
    it = iter(rows)
    first = next(it)
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(it)


def write_text(path, text):
    with path.open("x") as stream:
        stream.write(text)


def publish(run, summary, summary_pin, output, report):
    from kyu_cross_rank_runtime import fingerprint, read
    from kyu_joint_statistics import CELLS
    from review_kyu_joint import cells_csv

    data = read(summary, summary_pin)
    design = read(run / "inputs-v1.json", data["inputs_sha256"])
    frozen = read(run / "freeze.json", study.FREEZE)
    costs = read(run / "service-costs-v1.json", data["service_costs_sha256"])
    group = data["analysis"]
    cells = group["cells"]
    if (data["schema"] != "light_direct_100_summary_v1" or data["method"] != study.METHOD
            or data["scheduled"] != design["schedule"]["games"] or len(data["rows"]) != data["scheduled"]
            or [(c["panel"], c["edge"]) for c in cells] != list(CELLS)
            or any(c["method"] != study.METHOD or c["pairs"] != 50 or c["counts"]["N"] != 100 for c in cells)):
        raise ValueError("Incomplete or mismatched light-direct analysis")
    if output.exists() or report.exists():
        raise FileExistsError("Use fresh export and report paths")
    output.mkdir(parents=True)
    fig = chart(cells)
    notes = readout(group)
    joint = group["methods"][study.METHOD]["minimax_distance_bounds"]
    notes.append(f"The larger of the two mean errors was {joint[0]*100:.1f}–{joint[1]*100:.1f} percentage points, "
                 "depending on how the unresolved games ended.")
    by_matchup = {(c["panel"], c["edge"]): c for c in cells}
    for weak, strong in (("3k", "2k"), ("2k", "1k")):
        edge = by_matchup["self", f"{weak}-{strong}"]
        same_rank = by_matchup["sl", strong]
        notes.append(f"{strong} scored {span(edge['score_bounds'])} against {weak}, with a "
                     f"{span(edge['score_interval_95'])} pointwise 95% interval and a "
                     f"{percentage(edge['target'])} target. Against same-rank Human SL, "
                     f"{strong} scored {span(same_rank['score_bounds'])}.")
    unknown = sum(c["counts"]["U"] for c in cells)
    unverified = sum(c["counts"]["N"] - c["counts"]["verified"] for c in cells)
    notes.append(f"Of {data['scheduled']:,} scheduled games, {unknown} had unresolved outcomes, "
                 f"including {unverified} that could not be verified. The score ranges allow either "
                 "outcome for those games. The wider 95% intervals also reflect variation across pairs.")
    active_cost = (f"The game service used {costs['production_cpu_ns']/3.6e12:.3f} CPU-hours and reserved "
                   f"one RTX 3090 for {costs['gpu_reservation_us']/3.6e9:.3f} elapsed hours. "
                   "These service totals include per-block native replay. Final independent replay and publication are separate.")
    rule = ("Light direct chooses a move using the same fixed rank mixture in both panels. At 12k it takes the top policy move "
            "85% of the time and otherwise samples. At 7k it takes the top move 72% of the time and otherwise scores "
            "five candidates. At 1k it takes the top move 30% of the time and otherwise scores eight candidates. "
            "Each search scores the board one move ahead and chooses the candidate with the highest estimated lead.")
    methods = ("Scores give one point for a win and half a point for a draw. Every scheduled game stays in the denominator. "
               "Each panel gives every matchup equal weight. The adjacent targets come from the EGF rating formula. "
               "Intervals use 20,000 cohort-stratified resamples of entire two-color pairs, with the same sampled blocks "
               "across matchups. Intervals are pointwise across 23 comparisons. A constant endpoint uses the predefined "
               "Hoeffding bound. The results measure play against these engines on the tested starts.")
    earlier = read(run.parent / study.LAST / "publication/summary-v3.json", study.SUMMARY)
    prior = earlier["analysis"]["stages"]["confirm"]["methods"][study.METHOD]["panels"]
    hist = (f"The previous light-direct confirmation used four pairs per matchup. Its absolute-error bounds were "
            f"{span(prior['sl']['distance_bounds'])} against Human SL and {span(prior['self']['distance_bounds'])} "
            "in adjacent self-play. Those games used different blocks and seeds. This follow-up used no training and "
            "evaluates the light-direct rule alone.")
    write_text(output / "chart-v1.html", page(fig))
    extras = ("".join(f'<p>{escape(x)}</p>' for x in notes) + fig +
              '<p><a href="cells-v1.csv">Matchup counts, color splits and intervals (CSV)</a> · '
              '<a href="games-v1.csv">Every scheduled game (CSV)</a></p><h3>How to read the results</h3>'
              f'<p>{escape(rule)}</p><p>{escape(methods)}</p><p>{escape(active_cost)}</p>'
              f'<details><summary>Source checkpoint, training curves and earlier results</summary><p>{escape(hist)}</p>'
              + history(run, frozen) + '</details>')
    write_text(output / "review-v1.html", page(extras))
    write_rows(output / "cells-v1.csv", cells_csv({"stages": {"confirm": group}}))
    slots = study.fixed_slots(frozen)
    def games():
        for s, r in zip(slots, data["rows"], strict=True):
            if s["id"] != r["id"]:
                raise ValueError("Result order differs from the original schedule")
            yield {"id": s["id"], "panel": s["panel"], "matchup": matchup(s), "block": s["opening"],
                   "cohort": s["cohort"], "scored_color": s["stronger_color"], "outcome": r["outcome"],
                   "verified": r["verified"], "reason": r["reason"], "plies": r.get("plies"),
                   "black_seed": s["seeds"]["B"], "white_seed": s["seeds"]["W"],
                   "receipt_sha256": r.get("receipt_sha256"), "sgf_sha256": r.get("sgf_sha256")}
    write_rows(output / "games-v1.csv", games())
    lines = ["# Light direct search, 100 games per matchup", "",
             "One frozen rule played 12 same-rank Human SL matchups and 11 adjacent KengGo matchups.",
             "", *[x+"\n" for x in notes], rule, "", methods, "", hist, "", active_cost, "",
             "| Matchup | W | L | D | U | Scheduled score | Pointwise 95% interval | Target |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in cells:
        counts = c["counts"]
        label = "Human SL " + c["edge"] if c["panel"] == "sl" else matchup(c)
        lines.append(f"| {label} | {counts['W']} | {counts['L']} | {counts['D']} | {counts['U']} | "
                     f"{span(c['score_bounds'])} | {span(c['score_interval_95'])} | {percentage(c['target'])} |")
    rel = os.path.relpath(output, report.parent)
    lines.extend(["", f"[Offline chart and source learning curves]({rel}/review-v1.html) · "
                     f"[Matchup CSV]({rel}/cells-v1.csv) · [All scheduled games]({rel}/games-v1.csv)", ""])
    write_text(report, "\n".join(lines))
    return {p.name: fingerprint(p) for p in sorted(output.iterdir())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--summary-sha256", required=True)
    args = parser.parse_args()
    study.pinned_tools(args.run.resolve())
    print(json.dumps(publish(args.run.resolve(), args.summary, args.summary_sha256,
                             args.output.resolve(), args.report.resolve()), indent=2))
