"""Build the four-core timing report from saved GPU measurements."""

import argparse
from collections import Counter
from hashlib import sha256
from html import escape
import json
import math
import os
from pathlib import Path
import re
from statistics import median

from kenggo import learning_review
from kyu_parallel_judge import pass_result, sources as judge_sources
from kyu_parallel_moves import check_result, prepare
from kyu_parallel_projection import choose_mode, judge_unit_costs, JUDGE_MODES, MOVE_MODES, project
from review_kyu_gpu_preflight import document, table


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PIN = "64ce674fec756c4acf68566c9bbf8c7a85635ee2257b53ca4ea3ffe49d299096"
PREVIOUS = "runs/e4-cross-rank-preflight-2026-12-05"
LABELS = {"serial1x1": "1 worker, single positions", "four1": "4 workers, single positions",
          "four4": "4 workers, batches up to 4", "one": "1 judge worker", "four": "4 judge workers"}
PHASES = {"raw": "Rank input alone", "search": "Selected search rules", "judge": "Judging and replay"}
PANELS = {"rank_only": "Rank input alone", "rank_and_search": "Rank and search", "combined": "Both panels"}


def pinned(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Evidence differs from its SHA256 pin: {path}")
    return json.loads(data)


def timings(rows, verified):
    wall = [row["wall_s"] for row in rows]
    if len(wall) != 5 or not all(math.isfinite(s) and s > 0 for s in wall):
        raise ValueError("Five finite warm timings are required for each configuration")
    return {"wall_s": wall, "median_wall_s": median(wall), "verified": verified,
            "median_setup_s": median(row["startup_s"] for row in rows),
            "median_shutdown_s": median(row["shutdown_s"] for row in rows)}


def move_modes(directory, phase, protocol):
    result = json.loads((directory / "result.json").read_bytes())
    sample = pinned(directory / "sample.json", result["sample_sha256"])
    if sample != prepare(phase, protocol["repeats_per_mode"]):
        raise ValueError("Unexpected move workload")
    jobs = {item["id"]: item for item in sample["jobs"]}
    records = {mode: [] for mode in MOVE_MODES}
    baseline = None
    count = 432 if phase == "raw" else 54
    for index, item in enumerate(result["rounds"]):
        rep = index // 3 + 1
        plan = sample["rounds"][rep - 1]
        mode = plan["modes"][index % 3]
        filename = f"round-{rep}-{mode}.json"
        if item["file"] != filename:
            raise ValueError("Unscheduled move execution")
        row = pinned(directory / filename, item["sha256"])
        if (row["sample_sha256"] != result["sample_sha256"] or row["phase"] != phase or
                row["repeat"] != rep or row["mode"] != mode or row["gpu"] != protocol["gpu"] or
                [row["workers"], row["max_batch"]] != protocol["move_modes"][mode]):
            raise ValueError("Move receipt identity changed")
        tasks = [jobs[key] for key in plan["job_order"]]
        verdict = check_result(sample, row, tasks, baseline)
        if verdict["decisions"] != count or any(row[k] != val for k, val in verdict.items()):
            raise ValueError("Saved decisions or counters differ from the workload")
        if phase == "raw" and baseline is None:
            if mode != "serial1x1":
                raise ValueError("Missing the matched raw reference")
            baseline = {r["id"]: r["actions"] for r in row["rows"]}
        records[mode].append(row)
    modes = {}
    for mode, rows in records.items():
        stats = timings(rows, all(r["ok"] for r in rows))
        histogram = Counter()
        for r in rows:
            histogram.update({int(k): v for k, v in r["batch_histogram"].items()})
        if min(histogram) < 1 or max(histogram) > protocol["move_modes"][mode][1]:
            raise ValueError("Forward pass exceeded the configured batch size")
        total = sum(k*v for k, v in histogram.items())
        stats.update(decisions_per_repeat=count, seconds_per_decision=stats["median_wall_s"]/count,
                     worker_cpu_s_per_wall_s=median(sum(r["worker_cpu_s"])/r["wall_s"] for r in rows),
                     batch_histogram=dict(sorted(histogram.items())), mean_batch=total/sum(histogram.values()),
                     batched_row_fraction=(total-histogram[1])/total,
                     reference_choices=sum(r["reference_choices"] for r in rows),
                     matching_choices=sum(r["same_choices"] for r in rows),
                     score_queries=sum(r["score_queries"] for r in rows),
                     largest_leaf_delta=max(r["max_abs_leaf_score_delta"] for r in rows),
                     mismatches=[m for r in rows for m in r["mismatches"]])
        modes[mode] = stats
    return modes


def judge_modes(directory, protocol):
    result = json.loads((directory / "result.json").read_bytes())
    schedule = json.loads((directory / "schedule.json").read_bytes())
    plans = schedule["schedule"]
    if len(plans) != 10 or len(result["receipts"]) != len(plans):
        raise ValueError("Expected ten paired judging configurations")
    prior = judge_sources()
    groups = {m: [] for m in JUDGE_MODES}
    for plan, item in zip(plans, result["receipts"], strict=True):
        w, rep = item["workers"], item["repeat"]
        expected = f"repeat-{rep}-workers-{w}/receipt.json"
        if item["path"] != expected or w not in (1, 4):
            raise ValueError("Unexpected judging receipt")
        row = pinned(directory / expected, item["sha256"])
        if (any(row[k] != plan[k] for k in ("order", "repeat", "workers")) or
                sorted(g["rank"] for g in row["games"]) != sorted(prior) or (row["repeat"], row["workers"]) != (rep, w) or
                [g["rank"] for g in row["games"]] != plan["order"] or len(row["identities"]) != w or
                len({g["pid"] for g in row["games"]}) != w):
            raise ValueError("Incomplete archived judging block")
        for identity in row["identities"]:
            if identity["device"] != protocol["gpu"] or any(
                    masks != [protocol["cpu_affinity"]] for masks in identity["affinities"].values()):
                raise ValueError("Wrong device or CPU affinity in judging")
        for game in row["games"]:
            rank = game["rank"]
            source = prior[rank]
            folder = (directory / expected).parent
            evidence = pinned(folder / f"{rank}-evidence.json", game["evidence_sha256"])
            same = ([pass_result(e) for e in evidence["passes"]] == source["passes"],
                    evidence["native"] == source["native"], evidence["ending"] == source["ending"])
            if (game["record"] != source["record"] or game["ending"] != evidence["ending"] or
                    (game["plies"], game["pass_count"]) != (len(source["moves"]), len(source["passes"])) or
                    same != tuple(game[k] for k in ("same_passes","same_native","same_ending")) or
                    sha256((folder / f"{rank}.sgf").read_bytes()).hexdigest() != game["sgf_sha256"]):
                raise ValueError("Judge verification differs from the saved evidence")
        if row["equivalent"] != all(g["same_passes"] and g["same_native"] and g["same_ending"] for g in row["games"]):
            raise ValueError("Judge equivalence count differs")
        groups["one" if w == 1 else "four"].append(row)
    modes = {}
    for mode, rows in groups.items():
        if sorted(r["repeat"] for r in rows) != list(range(1, 6)):
            raise ValueError("Missing or repeated judging block")
        stats = timings(rows, all(r["equivalent"] for r in rows))
        stats.update(judge_unit_costs(rows))
        stats.update(routes=sum(len(r["games"]) for r in rows), passes=sum(r["pass_count"] for r in rows),
                     unresolved=sum(g["ending"]["status"] == "unresolved" for r in rows for g in r["games"]),
                     mismatches=[{"rank": g["rank"], "repeat": r["repeat"]} for r in rows for g in r["games"]
                                 if not (g["same_passes"] and g["same_native"] and g["same_ending"])])
        modes[mode] = stats
    return modes


def resource_totals(run):
    entries = []
    for path in sorted((run / "operations").glob("*/receipt.json")):
        row = json.loads(path.read_bytes())
        if row["device"] == "gpu":
            entries.append({"name": row["operation"], "gpu_s": row["reserved_gpu_s"],
                            "cpu_s": row["cpu_s"], "exit": row["exit"]})
    for name in ("smoke", "benchmark"):
        timing = run / "judge-v1" / (name + ".time")
        tokens = dict(re.findall(r"(\w+)=([\d.]+)", timing.read_text()))
        exit_status = json.loads(timing.with_suffix(".exit.json").read_bytes())["status"]
        entries.append({"name": "judge-" + timing.stem, "gpu_s": float(tokens["elapsed_s"]),
                        "cpu_s": float(tokens["user_cpu_s"])+float(tokens["system_cpu_s"]), "exit": exit_status})
    return {"operations": entries, "gpu_hours": sum(x["gpu_s"] for x in entries)/3600,
            "cpu_hours": sum(x["cpu_s"] for x in entries)/3600}


def analyze(run):
    protocol = pinned(run / "protocol-v1.json", PROTOCOL_PIN)
    previous = pinned(ROOT / protocol["previous_release"]["path"], protocol["previous_release"]["sha256"])
    refs = {r["path"]: r["sha256"] for r in previous["evidence_files"]}
    relative = PREVIOUS + "/publication/summary-v1.json"
    prior = pinned(ROOT / relative, refs[relative])["projection"]
    phases = {p: move_modes(run / (p + "-v1"), p, protocol) for p in ("raw", "search")}
    phases["judge"] = judge_modes(run / "judge-v1/benchmark", protocol)
    selected = {p: choose_mode(modes, JUDGE_MODES if p == "judge" else MOVE_MODES)
                for p, modes in phases.items()}
    # Retain the earlier measured rate if the new serial control fails its identity checks.
    prior_rates = {}
    for p, name in (("raw", "rank_only"), ("search", "rank_and_search")):
        edges = prior["panels"][name]["matchups"]
        prior_rates[p] = sum(e["games"]*e["seconds_per_move"] for e in edges)/sum(e["games"] for e in edges)
    rates = {p: phases[p][selected[p]]["seconds_per_decision"] if selected[p] else prior_rates[p]
             for p in ("raw", "search")}
    judge = phases["judge"][selected["judge"]] if selected["judge"] else {
        "seconds_per_pass": prior["gpu_seconds_per_audited_pass"], "other_seconds_per_game": prior["other_route_seconds_per_game"]}
    projection = project(prior, rates["raw"], rates["search"], judge)
    return {"schema": "four_core_selfplay_preflight_v1", "phases": phases, "selected": selected,
            "projection": projection, "prior_hours": prior["combined_wall_hours"],
            "reserve": prior["reserve_fraction"], "resources": resource_totals(run),
            "proposed_wall_cap_h": 12*math.ceil(projection["combined"]["hours"]["longer"]/12)}


def runtime_chart(data):
    cases = data["projection"]
    maximum = max(panel["hours"]["longer"] for panel in cases.values())
    parts = ['<section class="chart" aria-label="Projected time"><h2>Self-play time on one RTX 3090</h2>',
             '<p class="note">Four physical CPU cores. Markers show the central estimate. Bands span shorter and longer games.</p>']
    for key in PANELS:
        panel = cases[key]
        lo, mid, hi = [panel["hours"][case] for case in ("shorter", "central", "longer")]
        parts.append(f'<div class="row" data-panel="{key}"><div class="line"><strong>{PANELS[key]}</strong>'
                     f'<span class="value">{mid:.1f} h ({lo:.1f}–{hi:.1f})</span></div><div class="track" aria-hidden="true">'
                     f'<i class="span" style="left:{100*lo/maximum:.3f}%;width:{100*(hi-lo)/maximum:.3f}%"></i>'
                     f'<i class="dot" style="left:{100*mid/maximum:.3f}%"></i></div>'
                     f'<span class="note">{panel["games"]:,} games</span></div>')
    parts.append('<p class="note">Includes a 20% reserve. Based on archived work. Cross-rank games await approval.</p></section>')
    return "".join(parts)


def mode_lines(data, phase):
    modes = data["phases"][phase]
    order = JUDGE_MODES if phase == "judge" else MOVE_MODES
    serial = modes[order[0]]["median_wall_s"]
    for key in order:
        row = modes[key]
        seconds = row["median_wall_s"]
        yield (LABELS[key], f"{seconds:.2f}", f"{min(row['wall_s']):.2f}–{max(row['wall_s']):.2f}",
               f"{serial/seconds:.2f}×", f"{row['mean_batch']:.2f}" if phase != "judge" else "Separate engines",
               "Passed" if row["verified"] else "Failed")


def recommended(data):
    actions = {"serial1x1": "one worker sending single positions", "four1": "four workers sending single positions",
               "four4": "four workers batching up to four positions", "one": "one judge worker", "four": "four judge workers"}
    return " ".join(f"Use {actions.get(data['selected'][p], 'the prior verified timing')} for {PHASES[p].lower()}."
                    for p in PHASES)


def batching(data, phase):
    m = data["phases"][phase]
    change = (m["four1"]["median_wall_s"] / m["four4"]["median_wall_s"] - 1) * 100
    batch = m["four4"]
    eligible = "" if batch["verified"] else " This batching mode failed its behavior check."
    return (f"With single-position requests the game workers used {m['serial1x1']['worker_cpu_s_per_wall_s']:.2f} "
            f"CPU-seconds per elapsed second with one worker and {m['four1']['worker_cpu_s_per_wall_s']:.2f} with four. "
            f"This excludes the GPU coordinator and KataGo children. {PHASES[phase]} averaged "
            f"{batch['mean_batch']:.2f} positions per GPU call with batching. "
            f"{100*batch['batched_row_fraction']:.1f}% of positions shared a forward pass. "
            f"Throughput with batching was {abs(change):.1f}% {'higher' if change >= 0 else 'lower'} "
            f"than with the same four workers sending single positions.{eligible}")


def behavior(data, phase):
    selected = data["selected"][phase]
    if selected is None:
        return "The serial control failed its behavior check. The projection uses the prior measured rate."
    row = data["phases"][phase][selected]
    if phase == "judge":
        return (f"The selected mode reproduced all {row['passes']} pass decisions and {row['routes']} endings across "
                f"five repetitions. The same saved ending remained unresolved in {row['unresolved']} replays.")
    actions = f"The selected mode matched {row['matching_choices']:,} of {row['reference_choices']:,} archived move choices across five repetitions."
    if phase == "raw":
        return actions + " All 432 decisions per block also matched the serial GPU choices for both colors."
    return actions + f" Its largest difference from the archived GPU leaf estimate was {row['largest_leaf_delta']:.4f} points."


def history():
    release = pinned(ROOT / "manifests/e4_cross_rank_preflight_v1.json",
                     "479e2a4ca3157b9b1c13c4c44bf0bd6f9bf5ed1de3b8a6fc76cba40bad99757e")
    key = PREVIOUS + "/publication/review-v1.html"
    pin = next(r["sha256"] for r in release["evidence_files"] if r["path"] == key)
    raw = (ROOT / key).read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Previous learning page differs")
    match = re.search(rb'<script id="learning-data" type="application/json">(.*?)</script>', raw, re.S)
    learning = json.loads(match[1])
    for run in learning["runs"]:
        run["current"] = False
    current = learning_review.normalize({"bundle_id": "e4_four_core_preflight_v1", "training": {}, "evaluations": {}},
                                        {"title": "Four-core GPU timing", "short": "Four-core timing",
                                         "description": "Timing on archived positions with the frozen checkpoint at lifetime "
                                         "update 250008. This benchmark made zero training updates and played zero strength games."})
    current["current"] = True
    learning["runs"].append(current)
    return learning_review.insert("<main></main>", learning).removesuffix("\n<main></main>")


SAMPLES = {
    "raw": "432 moves per block from 18 early, middle and late windows in six saved games. All proposed moves went through the legality check. The archived learned player supplied 216 matching targets. Both players’ 432 choices were compared with the serial GPU run.",
    "search": "54 decisions per block from 48 distinct positions in 21 games. The seven search rules appear in the same proportions as in the proposed panel. Each tree keeps its own random seed. Checks cover chosen moves, simulated paths, visits, call counts and a 0.02-point tolerance on leaf scores.",
    "judge": "Six complete saved games per block, 2,073 plies and 41 pass checks across both players. The rules check runs first. Endings that need neural judging keep the pinned 32- and 128-visit cleanup checks. Pass verdicts, ending status, winner, score and native replay are compared with the prior GPU evidence. Each saved game is also exported and replayed from SGF.",
}
HEADERS = ("Execution", "Median seconds", "Five-run range", "Speed vs one", "Positions/GPU call", "Checks")
MATCH_PLAN = ROOT / "plan/e4_cross_rank_selfplay_v1.md"
MANIFEST = ROOT / "manifests/e4_four_core_preflight_v1.json"


def choices_text(data):
    combined = data["projection"]["combined"]["hours"]
    return (f"The earlier GPU estimate was {data['prior_hours']['central']:.1f} hours for both panels. "
            f"The four-core estimate is {combined['central']:.1f} hours, with {combined['shorter']:.1f}–"
            f"{combined['longer']:.1f} hours across the planning scenarios. "
            f"Rounding the longer scenario ({combined['longer']:.2f} hours) up to a 12-hour block gives a proposed ceiling "
            f"of {data['proposed_wall_cap_h']} elapsed hours on one RTX 3090 and up to four physical cores. "
            "This updates the resource estimate in the original three-core match plan.")


EXECUTION = ("Each CPU worker owns its board, full move history and random state. One GPU policy serves ready positions "
             "from different games. It may wait up to 2 ms for a batch. Consecutive moves in a game and dependent visits "
             "in a search tree still run in order. Each search or judge worker uses its own CUDA KataGo engine. "
             "Those engines share the GPU and handle their own requests.")
SCHEDULE = ("The proposed test covers all 11 adjacent steps from 12k to 1k and five wider gaps. Each eight-ply opening "
            "is played twice with colors reversed. The first panel isolates the rank input. The second checks what happens "
            "when each rank also uses its selected search rule. Internal ordering is the question these games can answer.")
ESTIMATE = ("The estimate charges moves after the eight-ply opening. Parallel judging time is split between passes "
            "and the rest of the replay in proportion to their measured worker time. Move time and judging time are added. "
            "The 20% reserve covers startup, dispatch, writing and review. Decision rates use warm workers. "
            "Shorter and longer scenarios scale the historical mean game length by 0.8 and 1.3 and pass counts by 0.65 and 1.75. "
            "A different self-play ending pattern, worker occupancy or mix of search depths can move the total outside that range. "
            "Check actual costs after two opening pairs per matchup and panel before admitting more games.")
SELECTION = ("Each configuration ran five times on matched work. A parallel mode needs matching behavior and at least "
             "10% more throughput than one worker. Among qualifying modes within 5% of the fastest median time, "
             "the simpler dispatch is preferred.")


def relative(path, directory):
    return os.path.relpath(path.resolve(), directory.resolve())


def markdown(data, directory, review_path):
    lines = ["# Four-core GPU timing for cross-rank self-play", "", choices_text(data), "",
             "| Proposed panel | Games | Shorter | Central | Longer |", "|---|---:|---:|---:|---:|"]
    for key, name in PANELS.items():
        panel = data["projection"][key]
        values = " | ".join(f"{panel['hours'][case]:.1f} h" for case in ("shorter", "central", "longer"))
        lines.append(f"| {name} | {panel['games']:,} | {values} |")
    lines += ["", SCHEDULE, "", "I recommend both panels, interleaving matchups, colors and panels as planned. If choosing one, "
              "prioritize the rank-input panel. Zero cross-rank games were played in this timing check.", "", "## Measured worker and GPU batch sizes", "",
              EXECUTION, "", SELECTION, "", recommended(data)]
    for p, title in PHASES.items():
        lines += ["", f"### {title}", "", SAMPLES[p], "", "| " + " | ".join(HEADERS) + " |",
                  "|---|---:|---:|---:|---:|---|"]
        lines.extend("| " + " | ".join(row) + " |" for row in mode_lines(data, p))
        lines += ["", behavior(data, p)]
        if p != "judge":
            lines += ["", batching(data, p)]
    cost = data["resources"]
    lines += ["", "## Interpreting the estimate", "", ESTIMATE, "",
              f"The timed GPU operations, including smoke checks, used {cost['gpu_hours']:.3f} GPU allocation hours and "
              f"{cost['cpu_hours']:.3f} CPU-hours. GPU allocation includes time spent on the CPU while the device was reserved. "
              "Separate software checks and review are outside this CPU total.", "",
              f"[Interactive timing and historical learning curves]({relative(review_path, directory)}) · "
              f"[Pairings, seeds and decision rules]({relative(MATCH_PLAN, directory)}) · "
              f"[Evidence and hashes]({relative(MANIFEST, directory)})"]
    return "\n".join(lines) + "\n"


def review(data, directory):
    parts = ['<h1 id="replay-title">Four-core GPU timing for self-play</h1>',
             f'<p>{escape(choices_text(data))}</p>', runtime_chart(data),
             '<p>' + escape(SCHEDULE) + '</p>', '<h2>Measured speed on the same work</h2>',
             '<p>' + escape(EXECUTION) + '</p><p>' + escape(SELECTION) + '</p>',
             '<label for="phase">Workload </label><select id="phase">' +
             "".join(f'<option value="{p}">{title}</option>' for p, title in PHASES.items()) + '</select>']
    for i, (p, title) in enumerate(PHASES.items()):
        parts.append(f'<section id="phase-{p}"' + (' hidden' if i else '') + f'><h3>{escape(title)}</h3>'
                     f'<p>{escape(SAMPLES[p])}</p>' + table(HEADERS, mode_lines(data, p)) +
                     f'<p>{escape(behavior(data, p))}</p>' + (f'<p>{escape(batching(data, p))}</p>' if p != "judge" else "") +
                     '<p><strong>Recommended execution</strong> · ' +
                     escape(LABELS.get(data["selected"][p], "Prior verified timing")) + '</p></section>')
    parts += ['<h2>Budget and approval</h2>', f'<p>{escape(ESTIMATE)}</p>',
              '<p>I recommend both panels with interleaved matchups and colors. If choosing one, prioritize the rank-input panel. The games require owner approval.</p>',
              f'<p><a href="{relative(MATCH_PLAN,directory)}">Pairings and seeds</a> · '
              f'<a href="{relative(MANIFEST,directory)}">Evidence and hashes</a> · '
              '<a href="report-v1.md">Full timing report</a></p>',
              '<details><summary>Training and validation history of the frozen checkpoint</summary>' + history() + '</details>',
              """<script>document.querySelector('#phase').addEventListener('change',function(){
              for(const panel of document.querySelectorAll('[id^="phase-"]')) panel.hidden=panel.id!=='phase-'+this.value;
              });</script>"""]
    return document("".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    data = analyze(args.run)
    page = args.output / "review-v1.html"
    files = {"summary-v1.json": json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
             "review-v1.html": review(data, args.output), "chart-v1.html": document(runtime_chart(data), compact=True),
             "report-v1.md": markdown(data, args.output, page)}
    if args.report and args.report.exists():
        parser.error("The repository report path must be new")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, contents in files.items():
        (args.output / name).write_text(contents)
    if args.report:
        with args.report.open("x") as stream:
            stream.write(markdown(data, args.report.parent, page))


if __name__ == "__main__":
    main()
