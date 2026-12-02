"""Publish the frozen policy-rollout pilot, including both controls and all scheduled games."""

import argparse
from collections import Counter
from contextlib import ExitStack
from html import escape
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from kenggo.checkpoints import file_hash, save_json
from kenggo.continuation_data import path, read, reference
from kenggo.katago_referee import _coordinate
from kenggo.learning_review import build, insert, normalize, read_review, source_pins
from kenggo.own_rank_review import learning_data


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("rollout_pilot_review.html")
ARMS = {"raw": "Raw sampling", "greedy": "Policy top move", "mcts3": "3 simulations",
        "mcts6": "6 simulations", "mcts12": "12 simulations"}
COHORTS = {"overall": "Both cohorts", "population_development_komi13": "Population development",
           "validation_development_komi13": "Unseen-account development"}


def pct(value):
    return "Unavailable" if value is None else f"{100 * value:.1f}%"


def interval(values, *, points=False):
    if points:
        return " to ".join(f"{100 * v:+.1f}" for v in values) + " pp"
    return " to ".join(pct(v) for v in values)


def number(value, decimals=2):
    return "Unavailable" if value is None else f"{value:,.{decimals}f}"


def table(columns, rows):
    headers = "".join(f'<th scope="col">{escape(h)}</th>' for h in columns)
    body = []
    for label, *values in rows:
        cells = "".join(f"<td>{escape(str(v))}</td>" for v in values)
        body.append(f'<tr><th scope="row">{escape(label)}</th>{cells}</tr>')
    return f'<div class="table-scroll"><table><thead><tr>{headers}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def panel(title, rows, note):
    """Plot fractions on one 0–100% scale, including the unresolved-game range."""
    left, right, width = 111, 278, 354
    x = lambda v: left + (right - left) * v
    lines = []
    for tick in (0, .25, .5, .75, 1):
        pos = x(tick)
        lines.append(f'<path class="gridline" d="M{pos} 12 V163"/>'
                     f'<text x="{pos}" y="181" text-anchor="middle">{tick * 100:.0f}%</text>')
    for i, (label, point, bounds, ci) in enumerate(rows):
        y = 26 + 30 * i
        label_value = pct(point)
        if bounds and bounds[0] != bounds[1]:
            label_value = f"{100 * bounds[0]:.1f}–{100 * bounds[1]:.1f}%"
        label_value = escape(label_value)
        lines.append(f'<g><title>{escape(label)} · {label_value} · 95% interval {interval(ci)}</title>'
                     f'<text x="0" y="{y + 4}">{escape(label)}</text>'
                     f'<path class="whisker" d="M{x(ci[0]):.2f} {y} H{x(ci[1]):.2f} '
                     f'M{x(ci[0]):.2f} {y-4} v8 M{x(ci[1]):.2f} {y-4} v8"/>')
        if bounds and bounds[0] != bounds[1]:
            lines.append(f'<path class="pending" d="M{x(bounds[0]):.2f} {y} H{x(bounds[1]):.2f}"/>')
        lines.append(f'<circle class="estimate" cx="{x(point):.2f}" cy="{y}" r="4"/>'
                     f'<text class="value" text-anchor="end" x="{width - 1}" y="{y + 4}">{label_value}</text></g>')
    return (f'<figure class="panel"><h3>{escape(title)}</h3><svg role="img" aria-label="{escape(title)}" '
            f'viewBox="0 0 {width} 190">{"".join(lines)}</svg><figcaption>{escape(note)}</figcaption></figure>')


def figure(stats, imitation):
    scores, agreements = [], []
    for arm, label in ARMS.items():
        score = stats["arms"][arm]
        bounds = score["score_bounds"]
        scores.append((label, bounds[0], bounds, score["interval"]))
        match = imitation["overall"][arm]["agreement"]
        agreements.append((label, match["estimate"], None, match["interval"]))
    n = stats["arms"]["raw"]["counts"]["N"]
    left = panel("Wins against Human SL 12k", scores,
                 f"Each setting was scheduled for {n} games. Dots show wins divided by all {n}. "
                 "Thick segments extend to wins plus unresolved games. Whiskers show 95% color-pair intervals.")
    right = panel("Agreement with recorded human moves", agreements,
                  f"Each setting chose once on {imitation['positions']} positions from {imitation['games']} games. "
                  "Whiskers show 95% intervals from whole-game resampling within cohort.")
    return f'<div class="panels" id="budget-figure">{left}{right}</div>'


def game_evidence(schedule, games, stats):
    entries = {g["slot"]["id"]: g for g in games}
    expected = schedule["slots"]
    if len(entries) != len(games) or len(games) != len(expected) or {s["id"] for s in expected} != set(entries):
        raise ValueError("The review must include every scheduled slot exactly once")
    counts, result = {arm: Counter() for arm in ARMS}, []
    for slot in expected:
        g = entries[slot["id"]]
        if g["slot"] != slot or g["result"] not in ("W", "L", "D", "U"):
            raise ValueError("Unexpected slot or outcome in match evidence")
        counts[slot["arm"]][g["result"]] += 1
        item = {k: g[k] for k in ("slot", "verified", "result", "reason")}
        if not g["verified"]:
            if g["result"] != "U":
                raise ValueError("An unverified game must retain its unresolved outcome")
        else:
            record = read(g["record"])
            sgf = path(g["sgf"])
            fault = record.get("fault") is not None or record.get("behavior", {}).get("runtime_failure") is True
            expected_result = "U" if fault else record["result"]
            if (record["slot"] != slot or g["result"] != expected_result or not fault and record["reason"] != g["reason"]
                    or record["sgf_sha256"] != g["sgf"]["sha256"] or file_hash(sgf) != g["sgf"]["sha256"]):
                raise ValueError("Match record or SGF differs from the verified slot")
            item.update(record=path(g["record"]).as_uri(), sgf=sgf.as_uri(), moves=record["actual_actions"],
                        ending=record["outcome_kind"], native_result=record["result"], changed_move=None)
            for d in record["decisions"]:
                search = d.get("search")
                if (d["color"] == slot["candidate_color"] and search and search["simulations"]
                        and search["candidates"][0]["action"] != d["action"]):
                    item["changed_move"] = {"number": d["move_index"] + 1, "picked": _coordinate(d["action"]),
                        "candidates": [{**c, "coordinate": _coordinate(c["action"])} for c in search["candidates"]],
                        "lines": [{"moves": [_coordinate(a) for a in t["actions"]], "kind": t["kind"],
                                   "tree_plies": t["tree_plies"], "white_score": t["white_score"]}
                                  for t in search["trajectories"]]}
                    break
        result.append(item)
    for arm, observed in counts.items():
        saved = stats["arms"][arm]["counts"]
        if sum(observed.values()) != saved["N"] or any(observed[k] != saved[k] for k in ("W", "L", "D", "U")):
            raise ValueError("Published totals differ from the scheduled game evidence")
    return result


def result_tables(summary):
    stats = summary["stats"]
    outcomes, colors, differences, work = [], [], [], []
    for arm, label in ARMS.items():
        s = stats["arms"][arm]
        c = s["counts"]
        outcomes.append([label, c["N"], c["W"], c["L"], c["D"], c["U"], interval(s["score_bounds"]),
                         interval(s["interval"])])
        for color, side in (("B", "Black"), ("W", "White")):
            totals = s["by_color"][color]
            counts = totals["counts"]
            reasons = ", ".join(f"{reason} ({count})" for reason, count in sorted(totals["reasons"].items()))
            colors.append([label, side, counts["W"], counts["L"], counts["D"], counts["U"], reasons])
        for control, results in (("raw", stats), ("greedy", summary["stats_vs_greedy"])):
            if arm != control and arm != "raw":
                diff = results["comparisons"][arm]
                if diff["control_arm"] != control:
                    raise ValueError("The paired comparison names a different control")
                differences.append([label + " minus " + ARMS[control], interval(diff["gain_bounds"], points=True),
                                    interval(diff["interval"], points=True)])
        m = summary["metrics"][arm]
        work.append([label, m["candidate_moves"], number(m["policy_calls"], 0), number(m["score_queries"], 0),
                     number(m["mean_policy_calls"]), number(m["mean_score_queries"]),
                     number(m["median_decision_seconds"], 3), number(m["p95_decision_seconds"], 3),
                     number(m["mean_decision_cpu_seconds"], 3),
                     pct(m["mean_prior_mass"]), pct(m["changed_greedy_fraction"])])
    return {"OUTCOMES": table(["Setting", "Scheduled", "W", "L", "D", "U", "Win bounds", "95% interval"], outcomes),
            "COLORS": table(["Setting", "Learned color", "W", "L", "D", "U", "Recorded reasons"], colors),
            "DIFFERENCES": table(["Comparison", "Paired difference bounds", "Paired 95% interval"], differences),
            "WORK": table(["Setting", "Decisions", "Policy calls", "Score queries", "Policy calls / move",
                           "Score queries / move", "Median (s)", "95th percentile (s)", "Mean CPU (s)", "Top moves’ prior mass",
                           "Changed policy top move"], work)}


def cohort_tables(imitation):
    groups = {"overall": {"arms": imitation["overall"], "games": imitation["games"],
                          "positions": imitation["positions"]}, **imitation["cohorts"]}
    options, sections = [], []
    for group, data in groups.items():
        key = escape(group, quote=True)
        options.append(f'<option value="{key}">{escape(COHORTS[group])}</option>')
        rows = []
        for arm, label in ARMS.items():
            m = data["arms"][arm]
            agreement, delta = m["agreement"], m["paired_difference_vs_greedy"]
            rows.append([label, pct(agreement["estimate"]), interval(agreement["interval"]),
                         f'{100 * delta["estimate"]:+.1f} pp', interval(delta["interval"], points=True),
                         pct(m["chosen_prior"]["estimate"])])
        raw = data["arms"]["raw"]
        expected = raw["expected_agreement"]
        nll = raw["nll"]
        loss = ("A recorded move received zero probability, giving infinite mean negative log probability."
                if nll is None or nll["estimate"] is None else
                f'Its mean negative log probability was {number(nll["estimate"], 3)} nats.')
        scope = (f'{data["positions"]} positions across {data["games"]} games. The raw policy assigned the human '
                 f'move {pct(expected["estimate"])} probability on average (95% interval '
                 f'{interval(expected["interval"])}). {loss}')
        section = table(["Setting", "Agreement", "95% interval", "Difference from policy top move",
                         "Paired 95% interval", "Probability assigned to chosen move"], rows)
        sections.append(f'<div data-cohort="{key}"' + ("" if group == "overall" else " hidden")
                        + f'><p>{escape(scope)}</p>{section}</div>')
    return {"COHORT_OPTIONS": "".join(options), "COHORT_TABLES": "".join(sections)}


def history(inputs, source):
    parent = read(inputs["source_model"])
    prior = read(inputs["previous_diagnostics"])
    data = learning_data(parent["summary"])
    if (data["trial"]["selected"]["sha256"] != inputs["checkpoint"]["sha256"]
            or prior["inputs"]["checkpoint"]["sha256"] != inputs["checkpoint"]["sha256"]):
        raise ValueError("Historical data must bind the experiment checkpoint")
    learning = build(data, path(parent["history_catalog"]))
    if learning["catalog"]["sha256"] != parent["history_catalog"]["sha256"]:
        raise ValueError("Historical catalog differs from the selected training run")
    trained = learning["runs"][-1]
    trained.update(current=False, title="2 Dec · source checkpoint training", description=data["description"],
                   notes=data["notes"])
    old_page = prior["publication"]["review"]
    old, _ = read_review(old_page)
    learning["runs"].append(normalize(old, {"title": "2 Dec · raw rank diagnostics", "short": "Rank diagnostics",
        "description": "Zero training updates. One target-rank checkpoint, matched fixed-opponent games and two reused development cohorts.",
        "notes": ["These games used their own seeds. The fixed 12k matchup is historical context."], "source": old_page}))
    current = normalize(source, source)
    current["current"] = True
    learning["runs"].append(current)
    learning["history_sources"].extend([parent["publication"], old_page])
    previous = prior["common_opponent"]["arms"]["12k"]
    counts = previous["counts"]
    note = (f'The earlier raw 12k matchup recorded {counts["W"]} wins, {counts["L"]} losses, '
            f'{counts["D"]} draws and {counts["U"]} unresolved in {counts["N"]} games against Human SL 12k '
            f'(95% interval {interval(previous["interval"])}). That independent sample used different seeds.')
    return learning, trained["id"], note


def export(run, output, summary_sha256):
    run, output = Path(run).resolve(), Path(output).resolve()
    compact = output.with_name(output.stem + "-chart.html")
    index = output.with_suffix(".manifest.json")
    if output.suffix != ".html" or any(os.path.lexists(p) for p in (output, compact, index)):
        raise ValueError("Choose unused HTML, compact-chart and manifest paths")
    summary_ref = {"path": str(run / "summary.json"), "sha256": summary_sha256}
    summary = read(summary_ref)
    if summary["schema"] != "rollout_pilot_results_v1":
        raise ValueError("Expected saved rollout search pilot results")
    stats, inputs = summary["stats"], summary["inputs"]
    schedule, imitation = read(summary["schedule"]), read(summary["imitation"])
    if set(schedule["arms"]) != set(ARMS) or imitation["schema"] != "rollout_imitation_v1":
        raise ValueError("Unexpected pilot conditions or imitation evidence")
    games = game_evidence(schedule, summary["games"], stats)
    source = {"bundle_id": summary_sha256, "input": summary_ref, "title": "12k policy-rollout search pilot",
              "short": "Rollout pilot", "description": "Zero training updates. One frozen checkpoint at 12k, "
              "short learned continuations and a one-visit score estimate. Both controls share the same opponent and game seeds.",
              "notes": ["All scheduled games count in the comparison. The human moves came from reused development games."],
              "training": {}, "evaluations": {}}
    learning, trained_id, historical_note = history(inputs, source)
    page_data = {**source, "games": games, "arms": ARMS, "parent_learning_id": trained_id, "summary": summary_ref,
                 "imitation": summary["imitation"], "schedule": summary["schedule"], "checkpoint": inputs["checkpoint"],
                 "config": summary["config"], "source": summary["source"]}
    template = TEMPLATE.read_text()
    styles = template.split('<style id="pilot-style">', 1)[1].split("</style>", 1)[0]
    graph = figure(stats, imitation)
    compact_html = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
                    'content="width=device-width,initial-scale=1"><title>Rollout search budget comparison</title>'
                    f'<style>{styles}</style></head><body class="compact"><main><h1>Search budget and 12k play</h1>'
                    f'{graph}</main></body></html>')
    tokens = {**result_tables(summary), **cohort_tables(imitation), "CHART": graph,
              "BLOCKS": str(sum(stats["block_counts"].values())), "SCHEDULED": str(len(games)),
              "REPLAYED": str(sum(g["verified"] for g in games)), "DECISION": escape(summary["decision"]),
              "HISTORICAL": escape(historical_note), "CHART_URL": compact.as_uri(),
              "REPORT_URL": (ROOT / "reports/e4_rollout_search_2026-12-02.md").as_uri(),
              "MANIFEST_URL": (ROOT / "manifests/e4_rollout_search_v1.json").as_uri(),
              "SUMMARY_URL": path(summary_ref).as_uri(), "CONFIG_URL": path(summary["config"]).as_uri(),
              "PRIOR_URL": path(inputs["previous_diagnostics"]).as_uri(),
              "CPU_HOURS": number(summary["costs"]["cpu_seconds"] / 3600, 3),
              "GPU_HOURS": number(summary["costs"]["gpu_seconds"] / 3600, 3),
              "DATA": json.dumps(page_data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")}
    for key, value in tokens.items():
        template = template.replace("__" + key + "__", value)
    page = insert(template, learning)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder, ExitStack() as cleanup:
        stage = Path(folder)
        for target, content in ((compact, compact_html), (output, page)):
            tmp = stage / target.name
            tmp.write_text(content)
            os.link(tmp, target)
            cleanup.callback(target.unlink)
        save_json(index, {"schema": "rollout_pilot_review_v1", "page": reference(output), "chart": reference(compact),
                          "summary": summary_ref, "sources": [reference(__file__), reference(TEMPLATE), *source_pins()],
                          "history_catalog": learning["catalog"], "historical_reviews": learning["history_sources"]})
        cleanup.pop_all()
    return {"review": reference(output), "chart": reference(compact), "manifest": reference(index)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--summary-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.run, args.output, args.summary_sha256)))
