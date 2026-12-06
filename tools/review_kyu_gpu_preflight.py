"""Publish the GPU timing measurements and proposed cross-rank schedule."""

import argparse
from collections import Counter
from hashlib import sha256
from html import escape
import json
import math
import os
from pathlib import Path
import re

from kenggo import learning_review
from kenggo.checkpoints import read_json
from kyu_gpu_route_probe import sample
from kyu_selfplay_projection import estimate, move_latencies, raw_rate


ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "manifests/e4_kyu_calibration_v1.json"
PREVIOUS_PIN = "734530a7fa40d55efe1650dac2054dcae1c2a9b4444828a0d3061a1cf0de5c9a"
HISTORY_PIN = "32a9b4429eac4c027cc28641f2e46cc49c99f1bb09613519ab300935c747af99"
SAMPLE_PIN = "3b989870a5a3ccfe05623362649cf17569eb11fb331fd8bb729108babd3df821"
NAMES = {"raw": "Raw sampling", "greedy": "Top move", "narrow": "2 candidates",
         "three": "3 simulations", "six": "6 simulations", "twelve": "12 simulations",
         "wider": "5 candidates", "deeper": "5 plies", "exploratory": "More exploration",
         "margin2": "2-point margin", "margin5": "5-point margin"}
PANELS = {"rank_only": "Rank input alone", "rank_and_search": "Rank with selected search", "combined": "Both panels"}


def load(path):
    return json.loads(path.read_bytes())


def ending_comparison(directory, judge, sources):
    passes = Counter()
    ends = []
    for (row, record), cost in zip(sources, judge["games"], strict=True):
        evidence = load(directory / f"{row['rank']}-evidence.json")
        if (cost["rank"] != row["rank"] or evidence["native"]["snapshot"] != record["snapshot"]
                or evidence["native"]["actions"] != record["actual_actions"] or cost["cpu_winner"] != record["winner"]
                or sha256((directory / f"{row['rank']}.sgf").read_bytes()).hexdigest() != cost["sgf_sha256"]):
            raise ValueError("Judging result differs from its original trajectory or verified SGF")
        cpu = {p["move_index"]: p for p in record["candidate_passes"]}
        gpu = {p["ply"]: p for p in evidence["passes"] if p["color"] == row["color"]}
        if set(cpu) != set(gpu) or len(evidence["passes"]) != cost["pass_count"]:
            raise ValueError("Missing a pass on an archived route")
        for ply, old in cpu.items():
            new = gpu[ply]["empirical"] or gpu[ply]["exact"]
            passes["matched"] += 1
            passes["same_verdict"] += new["verdict"] == old["verdict"]
            if new["verdict"] != old["verdict"]:
                passes[f"{old['verdict']} to {new['verdict']}"] += 1
        ends.append({k: cost[k] for k in ("rank", "plies", "pass_count", "cpu_winner", "gpu_winner",
                                          "cpu_reason", "gpu_reason", "route_overhead_seconds")})
    return {"games": ends, "passes": dict(passes)}


def collect(directory):
    history = read_json(directory / "cost-inputs/history-v1.json", HISTORY_PIN)
    prefixes = read_json(directory / "moves/sample.json", SAMPLE_PIN)
    comparison = load(directory / "moves/comparison-v1.json")
    rounds = [read_json(ROOT / item["path"], item["sha256"]) for item in comparison["full"]["jobs"]]
    moves = move_latencies(prefixes, rounds)
    if set(moves) != set(NAMES) or any(m["positions"] != 9 for m in moves.values()):
        raise ValueError("Each of the eleven move rules needs nine distinct positions")
    repetitions = [load(f) for f in sorted((directory / "policy-v1").glob("repeat-*-batch-*.json"))]
    raw = raw_rate(repetitions)
    choices = [{k: sum(v[k] for v in r["ranks"].values())
                for k in ("plies", "archived_choices", "same_choice")} for r in repetitions]
    judge = load(directory / "judge-v1/result.json")
    if not judge.get("completed") or judge["phase"] != "judge" or len(judge["games"]) != 6:
        raise ValueError("The six genuine ending and replay checks must complete")
    openings = load(directory / "openings-v1.json")
    if openings["selected"] != 64 or len(openings["openings"]) != 64:
        raise ValueError("Opening deck did not reach the planned size")
    full = comparison["full"]["by_arm"]["all"]
    archived = comparison["archived-leaves"]["by_arm"]["all"]
    ref = comparison["paired_prefixes"]
    paired = read_json(ROOT / ref["path"], ref["sha256"])["full"]
    shared = [leaf for row in paired for leaf in row.get("shared_leaf_deltas", ())]
    if len(shared) != full["same_path_and_kind_leaves"] or full["errors_all_passes"]:
        raise ValueError("Invalid aligned first-pass leaf evidence or GPU move failures")
    def sign(x):
        return (x > 0) - (x < 0)
    lead_flips = sum(sign(leaf["cpu_white_points"]) != sign(leaf["gpu_white_points"]) for leaf in shared)
    return {"schema": "kyu_cross_rank_preflight_v1", "move_seconds": moves,
            "metered": load(directory / "accounting/timing-v1.json"),
            "mean_cpu_move_s": full["cpu_archive_mean_move_seconds"],
            "mean_gpu_move_s": full["gpu_mean_move_seconds"],
            "policy_only_same": archived["same_selected_action"],
            "policy_prior_max_difference": archived["absolute_root_prior_differences"]["max"],
            "live_same": full["same_selected_action"], "live_flips_between_passes": full["changed_gpu_action_across_passes"],
            "leaf_points": full["abs_score_delta_points_on_shared_leaves"], "lead_flips": lead_flips,
            "raw_route": raw, "plies_per_repeat": choices[0]["plies"],
            "matched_raw_per_repeat": choices[0]["archived_choices"],
            "minimum_raw_agreement_per_repeat": min(c["same_choice"] for c in choices),
            "historical_cpu_raw_game_s": (history["costs_per_game"]["screen/raw"]["game_wall_s"]["mean"]
                                           + history["costs_per_game"]["screen/raw"]["pair_overhead_half_s"]["mean"]),
            "endings": ending_comparison(directory / "judge-v1", judge, sample()),
            "projection": estimate(history, moves, raw, judge), "openings": openings["deck_sha256"],
            "opening_cohorts": {k: v["selected"] for k, v in openings["cohorts"].items()}}


def scenarios(data):
    projection = data["projection"]
    panels = [(PANELS[key], p["games"], p["wall_hours"]) for key, p in projection["panels"].items()]
    return [*panels, (PANELS["combined"], sum(n for _, n, _ in panels), projection["combined_wall_hours"])]


def measurements(data):
    p = data["projection"]
    passes = data["endings"]["passes"]
    games = data["endings"]["games"]
    same = sum(g["cpu_winner"] == g["gpu_winner"] for g in games)
    complete = sum(g["cpu_winner"] is not None and g["gpu_winner"] is not None for g in games)
    agree = sum(g["cpu_winner"] is not None and g["cpu_winner"] == g["gpu_winner"] for g in games)
    gained = sum(g["cpu_winner"] is None and g["gpu_winner"] is not None for g in games)
    lost = sum(g["cpu_winner"] is not None and g["gpu_winner"] is None for g in games)
    leaf = data["leaf_points"]
    raw = data["raw_route"]
    return [
        f"Across 99 saved positions from 33 games at 12k, 6k and 1k, GPU policy inference repeated "
        f"{data['policy_only_same']}/99 original decisions with archived leaf scores. With live GPU leaf scoring, "
        f"the first pass repeated {data['live_same']}/99. On {data['live_flips_between_passes']}/99 positions the GPU "
        f"choice changed between its five passes. All returned moves were legal.",
        f"Across the eleven equally represented rules, complete decisions averaged {data['mean_cpu_move_s']:.3f} seconds "
        f"in the CPU archive and {data['mean_gpu_move_s']:.3f} seconds over five GPU passes, an observed "
        f"{data['mean_cpu_move_s']/data['mean_gpu_move_s']:.2f}× difference between the two worker setups.",
        f"Among {leaf['n']} comparable search leaves in the first pass, the median absolute difference in estimated "
        f"lead was {leaf['median']:.3f} points and the largest was {leaf['max']:.3f} points. "
        f"The sign of White’s lead changed on {data['lead_flips']} of these leaves. A leaf comparison "
        f"requires the same move sequence and scoring method. The largest matched shortlist probability change "
        f"in the archived-score control was {data['policy_prior_max_difference']:.2g}.",
        f"Both players received GPU policy predictions at every one of {data['plies_per_repeat']:,} plies across six "
        f"saved games. Each pass reproduced at least {data['minimum_raw_agreement_per_repeat']:,} of the "
        f"{data['matched_raw_per_repeat']:,} original learned-player choices. The other side originally used Human SL. "
        f"Persistent raw inference, board encoding and play took {1000*raw['1']['seconds_per_move']:.1f} ms/ply "
        f"one board at a time ({raw['1']['n']} repetitions) and {1000*raw['6']['seconds_per_move']:.1f} ms/ply "
        f"in groups of up to six ({raw['6']['n']} repetitions).",
        f"All six endings passed SGF and native replay. CPU and GPU had the same winner or unresolved status "
        f"in {same}/6. A winner existed on both devices for {complete}/6, with agreement on {agree} of those. "
        f"The GPU resolved {gained} former unresolved endings and left {lost} former resolved endings unresolved. "
        f"The judge gave the same verdict on {passes['same_verdict']}/{passes['matched']} comparable passes. "
        f"Auditing both colors cost {p['gpu_seconds_per_audited_pass']:.2f} seconds per pass across "
        f"{sum(g['pass_count'] for g in games)} passes. The other board, final judging and replay work averaged "
        f"{p['other_route_seconds_per_game']:.1f} seconds per game.",
    ]


def markdown(data, directory, review_path):
    rows = scenarios(data)
    cap = 12 * math.ceil(rows[-1][2]["longer"] / 12)
    p = data["projection"]["panels"]
    lines = ["# GPU preflight for cross-rank self-play", "",
             "Eleven adjacent matchups would test whether the checkpoint’s stronger kyu input wins more often. "
             "Five wider matchups would help distinguish a weak one-rank signal from a ladder with little separation. "
             "Both sides would play the same learned checkpoint. The preflight measured saved trajectories. "
             "Cross-rank games played so far: **0**.", "", "## Time to budget on one RTX 3090", "",
             "| Panel | Games | Shorter | Central | Longer |", "|---|---:|---:|---:|---:|"]
    for name, count, h in rows:
        lines.append(f"| {name} | {count:,} | {h['shorter']:.1f} h | {h['central']:.1f} h | {h['longer']:.1f} h |")
    lines.extend(["", "I recommend both panels when the budget allows. Raw sampling isolates the rank input, "
                  "and the second panel checks whether the search rules preserve its ordering. If choosing just one "
                  "panel to diagnose the checkpoint, prioritize rank input alone.", "",
                  f"Both panels would have a proposed hard cap of {cap} elapsed hours on one RTX 3090, "
                  "with at most three physical CPU cores. These are new, proposed resources. "
                  "A costs-only checkpoint after two opening pairs per matchup and panel would catch a bad projection.",
                  "", f"The historical raw games averaged {p['rank_only']['expected_plies']:.1f} plies and the selected-profile "
                  f"games averaged {p['rank_and_search']['expected_plies']:.1f}. The forecast charges the policy from ply nine, "
                  f"{p['rank_only']['expected_passes']:.1f} or {p['rank_and_search']['expected_passes']:.1f} two-sided pass audits per game, "
                  "and measured final judging and replay. Search uses the two opponents’ own measured move-rule times. "
                  "The baseline includes 20% for startup, dispatch, writing and review. The short and long cases scale length by "
                  "0.8× and 1.3×, and the number of passes by 0.65× and 1.75×. These planning scenarios use six saved trajectories. "
                  "A different pass rate, cleanup length, or worker implementation in self-play could move runtime outside this range. "
                  f"The older raw KengGo–Human SL setup took {data['historical_cpu_raw_game_s']:.1f} seconds per game "
                  "including shared job setup. The future matches have two KengGo players and two-sided pass audits, so the older "
                  "time is context for planning only.",
                  "", "## CPU and GPU on the same positions", ""])
    for statement in measurements(data):
        lines += [statement, ""]
    lines += ["Each rule has nine distinct positions. CPU time is the original single move per position. GPU time is the "
              "median of five warm full-move measurements at each position, averaged across its nine positions. Both include "
              "the worker round trip. Six CPU workers shared three cores in the older study. One GPU worker ran here. "
              "These figures compare the two execution setups. They cannot isolate a hardware-only gain.",
              "", "| Move rule | CPU ms/decision | GPU ms/decision | CPU/GPU time | Same move in all five GPU passes |",
              "|---|---:|---:|---:|---:|"]
    for arm, name in NAMES.items():
        m = data["move_seconds"][arm]
        lines.append(f"| {name} | {1000*m['cpu_s']:.1f} | {1000*m['gpu_s']:.1f} | "
                     f"{m['cpu_s']/m['gpu_s']:.2f}× | {m['same_every_repeat']}/9 |")
    lines += ["", "## What the games could establish", "",
              "Play each eight-move opening twice with colors reversed. Use 64 opening pairs per adjacent edge and 24 per "
              "wider edge for raw sampling. Repeat a shared subset of 32 and 16 pairs with the previously selected search rules. "
              "The contrasts separate the rank input from the effect of enabling the profiles’ different searches. "
              "Assess all scheduled games, with draws worth half and unresolved outcomes carried at both extremes. "
              "Shared-start intervals and adjustment across the 11 adjacent tests protect against declaring a ladder on a few lucky wins. "
              "An inconclusive edge stays inconclusive. Results measure internal ordering from move nine onward. Human rank and the size "
              "of a real one-kyu step require separate human evidence.",
              "", f"The preflight used {data['metered']['gpu_reserved_seconds']/3600:.3f} GPU allocation hours and "
              f"{data['metered']['cpu_seconds_in_timed_gpu_operations']/3600:.3f} CPU-hours inside the timed GPU operations. "
              "GPU allocation includes CPU board work while a neural worker was reserved. Data preparation, software checks and "
              "review are outside that CPU figure.", "",
              f"The [match protocol]({os.path.relpath(ROOT/'plan/e4_cross_rank_selfplay_v1.md', directory)}) "
              "specifies the pairings, seeds and decision rule. The [measured inputs and file hashes]"
              f"({os.path.relpath(ROOT/'manifests/e4_cross_rank_preflight_v1.json', directory)}) pin the evidence, including the "
              "opening deck, timing repetitions, pass checks and resource receipts. The [interactive review]"
              f"({os.path.relpath(review_path, directory)}) includes all comparisons and historical learning curves.",
              ""]
    return "\n".join(lines)


STYLE = """
*{box-sizing:border-box}html{color-scheme:light}body{margin:0;color:#173439;background:#f7faf9;
font:16px/1.55 system-ui,sans-serif}main{max-width:880px;margin:auto;padding:24px}
h1,h2,h3{line-height:1.2}h1{font-size:clamp(26px,5vw,38px);margin:0 0 10px}
h2{margin:30px 0 12px;font-size:22px}h3{font-size:17px}p{margin:10px 0}
.chart{padding:18px 20px;background:white;border:1px solid #c7d9d7;border-radius:8px;margin:16px 0}
.chart h2{margin:0 0 8px}.row{padding:8px 0}.line{display:flex;justify-content:space-between;
gap:12px;align-items:baseline;flex-wrap:wrap}.line strong,.value{font-variant-numeric:tabular-nums}
.track{margin:5px 0 2px;height:12px;background:#ecf1ef;position:relative;border-radius:2px}
.span{position:absolute;top:2px;height:8px;background:#8ec8bd}.dot{position:absolute;top:-2px;
width:4px;height:16px;background:#145549;transform:translateX(-2px)}
.note{color:#425d61;font-size:.92rem}a{color:#005a70}label{font-weight:600}select{font:inherit;max-width:100%}
.scroll{overflow-x:auto;background:white}table{width:100%;border-collapse:collapse;font-size:.92rem}
th,td{text-align:right;padding:7px 9px;border-bottom:1px solid #dce7e4;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}th{color:#244b4e;background:#e8f1ee}summary{cursor:pointer;font-weight:650}
@media(max-width:500px){main{padding:16px}.chart{padding:14px}.value{font-size:.91rem}th,td{padding:6px}}
"""


def document(body, *, compact=False):
    style = STYLE
    if compact:
        style += """
html{color-scheme:light dark}body,main,.chart{background:transparent;padding:0;margin:0;border:0}
body{font-family:var(--font-sans,system-ui,sans-serif);color:var(--foreground,CanvasText)}
.chart h2{font-size:20px}.track{background:var(--secondary,#889a9855)}
.span{background:var(--chart-2,#559688)}.dot{background:var(--foreground,CanvasText)}
.note{color:var(--muted-foreground,GrayText)}.chart{border-radius:0}.row{padding:6px 0}
"""
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>GPU time for cross-rank self-play</title>'
            f"<style>{style}</style></head><body><main>{body}</main></body></html>")


def chart(data, per_game=False):
    rows = scenarios(data)
    factor = [(3600 / n if per_game else 1) for _, n, _ in rows]
    limit = max(h["longer"] * f for (_, _, h), f in zip(rows, factor, strict=True))
    unit = "s" if per_game else "h"
    parts = ['<section class="chart" aria-label="Runtime scenarios"><h2>'
             + ("Average seconds per game" if per_game else "Hours on one RTX 3090") + '</h2>',
             '<p class="note">The marker shows the central estimate. The band spans shorter and longer games.</p>']
    for (name, n, h), f in zip(rows, factor, strict=True):
        lo, mid, hi = [h[k]*f for k in ("shorter", "central", "longer")]
        parts += [f'<div class="row"><div class="line"><strong>{name}</strong>'
                  f'<span class="value">{mid:.1f} {unit} ({lo:.1f}–{hi:.1f})</span></div>'
                  f'<div class="track" aria-hidden="true"><i class="span" style="left:{100*lo/limit:.3f}%;'
                  f'width:{100*(hi-lo)/limit:.3f}%"></i><i class="dot" style="left:{100*mid/limit:.3f}%">'
                  f'</i></div><span class="note">{n:,} games</span></div>']
    return "".join(parts) + '<p class="note">Includes a 20% reserve. The range is a planning scenario.</p></section>'


def historical_learning():
    previous = read_json(PREVIOUS, PREVIOUS_PIN)
    ref = previous["publication"]["review-v1.html"]
    raw = (ROOT / ref["path"]).read_bytes()
    if sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError("Previous review differs from the sealed release")
    match = re.search(rb'<script id="learning-data" type="application/json">(.*?)</script>', raw, re.S)
    learning = json.loads(match[1])
    for run in learning["runs"]:
        run["current"] = False
    run = learning_review.normalize({"bundle_id": "e4_cross_rank_preflight_v1", "training": {}, "evaluations": {}},
                                      {"title": "GPU timing on archived positions", "short": "GPU preflight",
                                       "description": "The selected checkpoint was frozen at lifetime update 250008. "
                                       "This preflight timed decisions and judging. It included zero training updates or strength games."})
    run["current"] = True
    learning["runs"].append(run)
    return learning_review.insert("<main></main>", learning).removesuffix("\n<main></main>")


def table(headers, rows):
    header = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def review(data):
    parts = ['<h1 id="replay-title">Testing the order of KengGo’s kyu settings</h1>',
             '<p>Approval proposal for 11 adjacent matchups and five wider checks, from 12k to 1k. '
             'The timing measurements used archived positions. Cross-rank games played so far: <b>0</b>.</p>',
             '<label for="unit">Time scale </label><select id="unit"><option value="total">Whole panel, hours</option>'
             '<option value="game">Per game, seconds</option></select>',
             '<div id="total">' + chart(data) + '</div><div id="game" hidden>' + chart(data, True) + '</div>',
             '<p>The rank-only panel uses raw sampling on both sides. Each wider matchup checks a gap of two '
             'or more levels. The other panel uses the move rule selected for each rank in the earlier Human SL study. '
             'Hold each eight-move opening fixed and reverse colors. The target is internal strength ordering from move nine.</p>',
             '<h2>CPU and GPU decisions</h2>']
    parts.extend(f"<p>{escape(s)}</p>" for s in measurements(data))
    timing = []
    for arm, name in NAMES.items():
        m = data["move_seconds"][arm]
        timing.append((name, f"{m['cpu_s']*1000:.1f}", f"{m['gpu_s']*1000:.1f}",
                       f"{m['cpu_s']/m['gpu_s']:.2f}×", f"{m['same_every_repeat']}/9"))
    parts += [table(("Rule", "CPU ms", "GPU ms", "CPU/GPU time", "Same in all 5 passes"), timing),
              '<p class="note">Each setting has nine saved positions. Full decision time includes board transfer, policy, '
              'search and worker response. Each GPU position contributes its median of five measurements. '
              'Six CPU workers originally shared three physical cores. One GPU worker ran here.</p>',
              '<h2>The same six endings on both devices</h2>']
    ends = [(g["rank"], g["plies"], g["pass_count"], g["cpu_winner"] or "U", g["gpu_winner"] or "U",
             f"{g['route_overhead_seconds']:.1f}") for g in data["endings"]["games"]]
    parts += [table(("Learned rank", "Plies", "Passes", "CPU winner", "GPU winner", "Judge & replay (s)"), ends),
              '<p class="note">B and W denote the winning color. U denotes an unresolved ending. Both colors’ pass checks '
              'and final verification are included in the timing. The original players were KengGo and Human SL.</p>',
              '<h2>How to read the proposed test</h2><p>With 64 paired openings, an adjacent raw matchup has 128 games. '
              'Small one-kyu differences can remain uncertain. Count draws as half a point, keep unresolved games in the '
              'denominator, and report the score under both extreme assignments. Evaluate all 11 primary steps with a '
              'multiple-comparison adjustment. The five wider gaps help interpret ties or reversals in the adjacent results.</p>',
              '<p>The earlier same-rank Human SL panel established its 40–60% target at 0 of 12 settings. '
              'It used a different opponent at every level. These proposed games would place the two KengGo levels on the same board.</p>',
              '<p><a href="../../../plan/e4_cross_rank_selfplay_v1.md">Match plan</a> · '
              '<a href="../../../reports/e4_cross_rank_gpu_preflight_2026-12-05.md">Methods and cost assumptions</a> · '
              '<a href="../../../manifests/e4_cross_rank_preflight_v1.json">Evidence and hashes</a></p>',
              '<details><summary>Training and validation history of the frozen checkpoint</summary>' + historical_learning() + '</details>',
              """<script>document.getElementById('unit').addEventListener('change',function(){
              for(const id of ['total','game']) document.getElementById(id).hidden=(id!==this.value);
              });</script>"""]
    return document("".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path, help="Also write the repository report with links relative to its location")
    args = parser.parse_args()
    data = collect(args.run)
    review_path = args.output / "review-v1.html"
    files = {"summary-v1.json": json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n",
             "review-v1.html": review(data), "report-v1.md": markdown(data, args.output, review_path),
             "chart-v1.html": document(chart(data), compact=True)}
    if args.report is not None and args.report.exists():
        parser.error("The repository report path must be new")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, contents in files.items():
        (args.output / name).write_text(contents)
    if args.report is not None:
        with args.report.open("x") as stream:
            stream.write(markdown(data, args.report.parent, review_path))


if __name__ == "__main__":
    main()
