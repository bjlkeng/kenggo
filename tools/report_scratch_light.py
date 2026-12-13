"""Publish the paired confirmation of rank-specific move rules on the frozen scratch fit."""

from collections import Counter
import argparse
import csv
from html import escape
from itertools import chain
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from kenggo import learning_review
from export_rank_gap_scores import STYLE
from kyu_cross_rank_statistics import SCORES
import report_rank_gap_retrain as paired
import scratch_light_design as study
from scratch_light_study import screening_rows_at_lock


METHODS = ("incumbent", "locked")
COHORTS = {"population_development_komi13": 50, "validation_development_komi13": 50}
SCREEN_GAMES = 10_720
RELEASE = {"path": "manifests/e2_rank_gap_scratch_v1.json",
           "sha256": "35839850ab0148b6a724ecf0fc30e92ec0812ce8918db9e632502ae64ed92205"}
ALPHA = .05 / 3
REGRESSION_LIMIT = .05


def ordered_receipts(slots, rows):
    ids = [s["id"] for s in slots]
    if ([r["id"] for r in rows] != ids or len(set(ids)) != len(ids)
            or any(type(r["verified"]) is not bool or r["outcome"] not in SCORES
                   or (not r["verified"] and r["outcome"] != "U")
                   or not isinstance(r["reason"], str) or not r["reason"] for r in rows)):
        raise ValueError("Each original scheduled ID needs one ordered replay result, with unverified outcomes marked U")
    return dict(zip(ids, rows, strict=True))


def matched(design, ladder, slots, rows):
    receipts = ordered_receipts(slots, rows)
    trials = {}
    if set(ladder) != set(paired.RANKS):
        raise ValueError("The locked ladder must assign a rule to each rank")
    for s in slots:
        method, panel = s["method"], s["panel"]
        if method not in METHODS or s["stage"] != "confirm" or (panel, s["edge"]) not in paired.CELLS:
            raise ValueError("Expected an original confirmation matchup for the incumbent or locked ladder")
        weak, strong = (s["edge"], s["edge"]) if panel == "sl" else s["edge"].split("-")
        color = s["stronger_color"]
        other = {"B": "W", "W": "B"}[color]
        roles = {color: "mixture", other: "human" if panel == "sl" else "mixture"}
        ranks = {color: strong, other: weak}
        arm = {side: ("incumbent" if method == "incumbent" else ladder[rank])
               if roles[side] == "mixture" else None for side, rank in ranks.items()}
        recipes = {side: design["recipes"][rank][arm[side]] if arm[side] else None
                   for side, rank in ranks.items()}
        if (s["kind"] != ("same_rank" if panel == "sl" else "adjacent")
                or (s["stronger"], s["weaker"], s["ranks"], s["arms"]) != (strong, weak, ranks, roles)
                or (s["strong_arm"], s["weak_arm"], s["recipes"]) != (arm[color], arm[other], recipes)
                or set(s["seeds"]) != set(ranks) or len(set(s["seeds"].values())) != 2
                or any(type(n) is not int or n < 0 for n in s["seeds"].values())):
            raise ValueError("Ranks, seeds, player roles and both color recipes must match the frozen ladders")
        trial = trials.setdefault((panel, s["edge"], s["opening"], color), {})
        if method in trial:
            raise ValueError("Duplicate confirmation method in one matched color trial")
        trial[method] = s

    canonical, arms = [], {name: [] for name in METHODS}
    for trial in trials.values():
        if set(trial) != set(METHODS):
            raise ValueError("Every color trial needs both original confirmation methods")
        before, after = (trial[name] for name in METHODS)
        vary = {"id", "method", "recipes", "strong_arm", "weak_arm"}
        if {k: v for k, v in before.items() if k not in vary} != {k: v for k, v in after.items() if k not in vary}:
            raise ValueError("Methods need the same opening, cohort, ranks, colors, roles and player seeds")
        canonical.append(dict(before, method=paired.METHOD))
        for name in METHODS:
            arms[name].append(dict(receipts[trial[name]["id"]], id=before["id"]))
    reduced = [{"scheduled": len(games), "verified_games": sum(g["verified"] for g in games), "rows": games}
               for games in arms.values()]
    return canonical, reduced, paired._prepare(slots, receipts, METHODS)


def shared_bounds(stage, summary, draws):
    """Use the same cohort draws as compare() for the three one-sided promotion bounds."""
    groups = {}
    for index, (cohort, _) in enumerate(stage.blocks.values()):
        groups.setdefault(cohort, []).append(index)
    rng = np.random.default_rng(paired.SEED)
    values = stage.values
    sampled = sum(len(group) / len(values) * paired._resample_means(values[group], rng, draws)
                  for _, group in sorted(groups.items()))
    error_draws = paired.errors(sampled)
    constant = np.logical_and.reduce([np.all(values[g] == values[g[0]], axis=0) for g in groups.values()]).any(axis=-1)
    for i, cell in enumerate(summary["cells"]):
        maximum = max(cell["target"], 1 - cell["target"])
        for j, name in enumerate(paired.ARMS):
            cell[name]["error"] = paired.nonlinear_interval(
                np.asarray(cell[name]["error_bounds"]), error_draws[:, j, i], (0., maximum),
                constant_input=constant[j, i])
    panel_draws = paired.aggregates(error_draws)
    gains = paired._difference_bounds(panel_draws[:, 0], panel_draws[:, 1])
    lower = {}
    for key in ("joint", "sl", "self"):
        metric = summary["overall"][key]["improvement"]
        if metric["methods"][0] == "logical_bound":
            lower[key] = metric["interval95"][0]
        else:
            tail = np.quantile(gains[:, list(paired.METRICS).index(key), 0], ALPHA)
            lower[key] = float(min(tail, metric["bounds"][0]))
    return {"family_alpha": .05, "one_sided_alpha": ALPHA, "joint_improvement_lower": lower["joint"],
            "sl_regression_upper": -lower["sl"], "self_regression_upper": -lower["self"],
            "maximum_panel_regression": REGRESSION_LIMIT}


def confirmation(design, ladder, slots, rows, *, draws=paired.DRAWS):
    canonical, arms, stage = matched(design, ladder, slots, rows)
    result = paired.compare(canonical, *arms, draws=draws)
    limits = shared_bounds(stage, result, draws)
    for record in [*result["cells"], *result["overall"].values(), result["coverage"], result["quality_failures"]]:
        for original, name in zip(paired.ARMS, METHODS, strict=True):
            record[name] = record.pop(original)
    panels = {name: {p: data["counts"] for p, data in stage.summaries[name]["panels"].items()} for name in METHODS}
    return {k: result[k] for k in ("bootstrap_draws", "bootstrap_seed", "cohort_pairs", "coverage", "quality_failures",
                                    "cells", "overall")} | {"promotion_bounds": limits, "panel_counts": panels}


def decide(analysis, identical, all_attempted, finished, replay_conflicts=0):
    reasons = []
    if replay_conflicts:
        reasons.append(f"The first and final native replays disagreed for {replay_conflicts} games. "
                       "Those games count as unresolved and the original control is retained.")
    if not all_attempted or not finished:
        reasons.append("The full screening and confirmation schedules did not finish.")
    if not analysis:
        reasons.append("No independent confirmation schedule was admitted.")
    else:
        if identical:
            reasons.append("The locked and incumbent ladders use identical move recipes at every rank.")
        if any(analysis["quality_failures"].values()):
            reasons.append("Confirmation outcomes failed the prespecified coverage checks.")
        limits = analysis["promotion_bounds"]
        if round(limits["joint_improvement_lower"], 12) <= 0:
            reasons.append("The simultaneous lower bound on joint improvement did not exceed zero.")
        for key, panel in (("sl", "same-rank Human SL"), ("self", "adjacent self-play")):
            if round(limits[key + "_regression_upper"], 12) > REGRESSION_LIMIT:
                reasons.append(f"The simultaneous upper bound on regression exceeded five percentage points for {panel}.")
    return {"recommended": "incumbent" if reasons else "locked", "reasons": reasons,
            "replay_conflicts": replay_conflicts, "identical_recipes": identical, "all_planned_games_attempted": all_attempted,
            "service_finished": finished}


def load_input(run, relative, pins):
    path = run / relative
    pin = paired.fingerprint(path)
    pins[relative] = pin
    return paired.read(path, pin)


def stage_records(run, stage, slots, pins, attempted, native_inputs):
    name = f"schedules/{stage}.json"
    archive = f"matches/verified-{stage}.json"
    if (run / name).exists():
        schedule = load_input(run, name, pins)
        if (schedule["stage"] != stage or schedule["design_sha256"] != pins["design.json"]
                or schedule["selection_sha256"] != (pins.get("selection.json") if stage == "confirm" else None)
                or schedule["slots_sha256"] != paired.digest(slots)
                or schedule["slots"] != [s["id"] for s in slots] or not slots):
            raise ValueError(f"The admitted {stage} schedule differs from its frozen assignments")
    elif slots:
        raise ValueError(f"Missing original {stage} schedule")
    if not slots and not (run / archive).exists():
        return []
    verified = load_input(run, archive, pins)
    if (verified["stage"] != stage or any(verified[k] != v for k, v in native_inputs.items())
            or verified["schedule_sha256"] != pins.get(name)
            or verified["scheduled"] != len(slots)
            or verified["attempted"] != sum(s["id"] in attempted for s in slots)):
        raise ValueError(f"The {stage} verification differs from its schedule, settlement or original attempts")
    rows = verified["rows"]
    ordered_receipts(slots, rows)
    if any(r["verified"] and r["id"] not in attempted or
           "slot_sha256" in r and r["slot_sha256"] != paired.digest(s) for s, r in zip(slots, rows, strict=True)):
        raise ValueError("Native outcomes require an original attempt on the frozen assignment")
    return rows


def original_evidence(run, design, selection, slots, rows):
    pins = {}
    if load_input(run, "design.json", pins) != design:
        raise ValueError("Analysis design differs from the saved study")
    frozen = load_input(run, "matches/freeze.json", pins)
    if frozen["design_sha256"] != pins["design.json"]:
        raise ValueError("Match freeze differs from the original design")
    costs = load_input(run, "matches/service-costs.json", pins)
    stop_path = "matches/production-stop.json"
    stop = load_input(run, stop_path, pins) if (run / stop_path).exists() else {"reason": "process_ended_without_stop"}
    for item in ("operations/source-matches.json", "operations/submit-matches.json", "operations/started-matches.json",
                 "matches/origin.json", "matches/gpu-preflight.json", "operations/submit-queue.json",
                 "operations/started-queue.json"):
        if (run / item).is_file():
            pins[item] = paired.fingerprint(run / item)
    native_inputs = {"checkpoint": frozen["checkpoint"], "freeze_sha256": pins["matches/freeze.json"],
                     "service_costs_sha256": pins["matches/service-costs.json"], "stop_reason": stop["reason"],
                     "stop_sha256": pins.get(stop_path), "origin_sha256": pins.get("matches/origin.json")}
    if (run / "selection.json").exists():
        if load_input(run, "selection.json", pins) != selection:
            raise ValueError("Analysis selection differs from the saved lock")
    elif selection:
        raise ValueError("The proposed selection has no original lock")
    attempted = {p.name for p in (run / "matches/games").glob("*") if p.is_dir()}
    screen = study.screen_slots(design) if (run / "schedules/screen.json").exists() else []
    screen_rows = stage_records(run, "screen", screen, pins, attempted, native_inputs)
    if screen and len(screen) != SCREEN_GAMES:
        raise ValueError("Screening must retain every game across all five rank rules")
    if frozen["screen_schedule_sha256"] != pins.get("schedules/screen.json"):
        raise ValueError("The admitted screening schedule differs from the match freeze")
    rebuilt = study.select(design, screen, screen_rows) if screen else {}
    if selection:
        first_rows = screening_rows_at_lock(screen_rows)
        original_fit = rebuilt if first_rows == screen_rows else study.select(design, screen, first_rows)
        expected_lock = {**original_fit, "freeze_sha256": pins["matches/freeze.json"],
                         "screen_schedule_sha256": pins["schedules/screen.json"],
                         "screen_rows_sha256": paired.digest(first_rows)}
        if not rebuilt or selection != expected_lock:
            raise ValueError("The original screen no longer reproduces the saved lock")
    ladder = (selection or {}).get("ladder")
    if (run / "schedules/confirm.json").exists():
        if not ladder or slots != study.confirm_slots(design, ladder):
            raise ValueError("The original confirmation assignments must reproduce from the screening lock")
    original = stage_records(run, "confirm", slots, pins, attempted, native_inputs)
    if original != rows:
        raise ValueError("Confirmation rows differ from the original native replay")
    if attempted - {s["id"] for s in [*screen, *slots]}:
        raise ValueError("A game directory falls outside the original admitted schedules")
    return pins, frozen, costs, stop["reason"], attempted, screen, screen_rows, rebuilt


def saved_learning(checkpoint):
    release = paired.pinned(RELEASE)
    review = paired.artifact(release["comparisons"]["warm"]["outputs"], "review.html")
    history, curve = paired.previous_learning({"previous_review": review, "old_checkpoint": checkpoint})
    fit = next(r for r in history["runs"] if any(series is curve for series in r["training"].values()))
    if (fit["source"]["sha256"] != release["model"]["sha256"] or len(curve["checkpoints"]) != 13
            or len(curve["points"]) != 12 or curve["selected_lifetime_updates"] != 93_756):
        raise ValueError("The prior publication must contain the selected scratch checkpoint and its full learning curve")
    fit["current"] = True
    diagnostics = {k: curve["checkpoints"][-1][k] for k in ("training_monitor", "validation")}
    earlier = {name: {metric: result["overall"][metric][arm]["bounds"] for metric in ("sl", "self", "joint")}
               for name, result, arm in (("December 11 original", release["comparisons"]["original"], "old"),
                                         ("December 12 warm fit", release["comparisons"]["warm"], "old"),
                                         ("December 13 scratch fit", release["comparisons"]["warm"], "new"))}
    return history, {"source": review, "fit_id": fit["id"], "new_training_updates": 0, "diagnostics": diagnostics,
                     "prior_calibration": earlier, "fit_report": release["report"]}


def recipes_csv(design, ladder, recommendation):
    for rank in paired.RANKS:
        locked = ladder[rank] if ladder else None
        selected = locked if recommendation == "locked" else "incumbent"
        row = {"rank": rank}
        for label, arm in (("incumbent", "incumbent"), ("locked", locked), ("recommended", selected)):
            row[label + "_arm"] = arm
            row[label + "_recipe_per_1000"] = json.dumps(design["recipes"][rank][arm]) if arm else None
        yield row


def cells_csv(cells):
    for cell in cells:
        legacy = {**cell, "old": cell["incumbent"], "new": cell["locked"]}
        flat, = paired.wide_cells([legacy])
        row = {k.replace("old_", "incumbent_").replace("new_", "locked_"): v for k, v in flat.items()}
        for method in METHODS:
            metric = cell[method]["error"]
            row[method + "_error_95_low"], row[method + "_error_95_high"] = metric["interval95"]
            row[method + "_error_interval_methods"] = ",".join(metric["methods"])
        yield row


def screen_csv(cells):
    for cell in cells:
        row = {k: cell[k] for k in ("panel", "edge", "strong_arm", "weak_arm", "pairs", "target", "loss", "eligible")}
        row.update(cell["counts"])
        for color, counts in cell["by_color"].items():
            row.update({color + "_" + k: v for k, v in counts.items()})
        for name in ("score", "distance"):
            row[name + "_low"], row[name + "_high"] = cell[name + "_bounds"]
        row["unresolved_reasons"] = json.dumps(cell.get("unresolved_reasons", {}), sort_keys=True)
        row["quality_failures"] = ",".join(cell["quality_failures"])
        yield row


def games_csv(slots, rows, attempted):
    for s, r in zip(slots, rows, strict=True):
        game = {k: s[k] for k in ("id", "stage", "method", "panel", "edge", "stronger_color", "strong_arm",
                                   "weak_arm", "opening", "cohort", "block_sha256", "opening_sha256")}
        game["slot_sha256"] = paired.digest(s)
        for color, label in (("B", "black"), ("W", "white")):
            for source, field in (("ranks", "rank"), ("arms", "role"), ("seeds", "seed")):
                game[f"{label}_{field}"] = s[source][color]
        game.update({k: r.get(k) for k in ("outcome", "reason", "verified", "plies", "receipt_sha256",
                                              "signature_sha256", "sgf_sha256")})
        game["attempted"] = s["id"] in attempted
        game["original_game_directory"] = "../matches/games/" + s["id"] if game["attempted"] else None
        game["native_archive"] = f"../matches/verified-{s['stage']}.json"
        yield game


def write_rows(path, rows, empty_fields):
    rows = iter(rows)
    first = next(rows, None)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first) if first else empty_fields, lineterminator="\n")
        writer.writeheader()
        if first:
            writer.writerow(first)
            writer.writerows(rows)


def stage_counts(rows):
    counts = Counter(r["outcome"] for r in rows)
    return {"scheduled": len(rows), "verified": sum(r["verified"] for r in rows),
            **{k: counts[k] for k in SCORES},
            "unresolved_reasons": dict(Counter(r["reason"] for r in rows if r["outcome"] == "U"))}


def chart(analysis):
    if not analysis:
        return "<p>No independent confirmation games were admitted.</p>"
    count = analysis["cells"][0]["pairs"] * 2
    cells = [{**c, "old": c["incumbent"], "new": c["locked"]} for c in analysis["cells"]]
    bars = paired.chart(cells).replace(">Old<", ">Incumbent<").replace(">New<", ">Locked<").replace(">Model<", ">Ladder<")
    return (f"<p>{count} scheduled games per ladder at each matchup. The solid bar shows the score with all "
            "unresolved outcomes counted as losses. Hatching extends to the score with all counted as wins. "
            "The bracket marks the pointwise 95% interval and the orange line marks the target. "
            "Scores are from the KengGo side against Human SL and the stronger-labelled side in self-play.</p>"
            f'<div class="panels">{bars}</div>')


def points(value):
    return f"{value * 100:.2f} pp"


def overall_table(analysis):
    rows = []
    for key in ("joint", "sl", "self", "balanced"):
        metric = analysis["overall"][key]
        rows.append([paired.METRICS[key], *(paired.span(metric[method][part], points=True)
                    for method in METHODS for part in ("bounds", "interval95")),
                    *(paired.span(metric["improvement"][part], points=True) for part in ("bounds", "interval95"))])
    return paired.html_table(["Panel error", "Incumbent", "Pointwise 95%", "Locked", "Pointwise 95%", "Improvement",
                              "Paired 95%"], rows)


def decision_section(summary):
    decision, analysis = summary["decision"], summary["confirmation"]
    heading = "Use the locked ladder" if decision["recommended"] == "locked" else "Keep the incumbent ladder"
    body = "".join("<li>" + escape(reason) + "</li>" for reason in decision["reasons"])
    if body:
        body = "<ul>" + body + "</ul>"
    if not analysis:
        return f"<h2>{heading}</h2>{body}"
    joint = analysis["overall"]["joint"]["improvement"]
    lo, hi = joint["interval95"]
    direction = ("The pointwise 95% interval places the locked ladder closer to target." if lo > 0 else
                 "The pointwise 95% interval places the locked ladder farther from target." if hi < 0 else
                 "The pointwise 95% interval includes zero, so the direction of the joint change remains uncertain.")
    for panel, label in (("sl", "Human SL"), ("self", "adjacent self-play")):
        if analysis["overall"][panel]["improvement"]["interval95"][1] < -REGRESSION_LIMIT:
            direction += f" The pointwise interval for {label} indicates worsening beyond five percentage points."
    bounds = analysis["promotion_bounds"]
    return (f"<h2>{heading}</h2><p>Joint improvement was {paired.span(joint['bounds'], points=True)}. "
            f"Its paired 95% interval was {paired.span(joint['interval95'], points=True)}. {direction}</p>"
            + overall_table(analysis)
            + "<p>The replacement rule uses three one-sided bounds with a combined error budget of 5%. "
            f"The joint improvement lower bound was <strong>{points(bounds['joint_improvement_lower'])}</strong>. "
            f"The upper bounds on worsening were <strong>{points(bounds['sl_regression_upper'])}</strong> "
            f"against Human SL and <strong>{points(bounds['self_regression_upper'])}</strong> in self-play. "
            "Replacement requires a positive joint lower bound and both panel upper bounds at or below 5 pp.</p>"
            + body)


def page(title, body):
    css = """
body {max-width: 1200px; margin: 0 auto; padding: clamp(12px,3vw,30px); color:#1c3032}
h1 {font-size:clamp(23px,4vw,34px)} h2 {margin-top:24px; font-size:21px}
p {margin:.6em 0; max-width:95ch} a {color:#096d66} .bar-line {grid-template-columns:58px minmax(30px,1fr) 90px}
.table-scroll {margin:10px 0} th,td {padding:5px 9px; border-bottom:1px solid #d4dbd9}
.match table {font-variant-numeric:tabular-nums} footer {margin-top:15px}
"""
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{title}</title><style>{STYLE}{css}</style></head><body><main><h1>{title}</h1>"
            f"{body}</main></body></html>\n")


def review_page(summary, learning, output):
    screen, analysis, costs = summary["screen"], summary["confirmation"], summary["costs"]
    recipe_rows = []
    for row in summary["recipes"]:
        labels = []
        for name in METHODS:
            recipe = row[name + "_recipe_per_1000"]
            labels.append(", ".join(f"{part} {weight / 10:g}%" for part, weight in json.loads(recipe)) if recipe else "—")
        recipe_rows.append([row["rank"], labels[0], row["locked_arm"] or "—", labels[1], row["recommended_arm"]])
    coverage = [["Screen, all choices", str(screen["scheduled"]), str(screen["attempted"]), str(screen["verified"]),
                 str(screen["U"])]]
    cohort_note = "No confirmation bootstrap ran because the confirmation schedule was never admitted."
    if analysis:
        cohort_note = (f"Confirmation used {analysis['cohort_pairs']['population_development_komi13']} population "
                       f"development pairs and {analysis['cohort_pairs']['validation_development_komi13']} validation "
                       f"development pairs per matchup and ladder, with bootstrap seed {analysis['bootstrap_seed']}.")
        for method in METHODS:
            for panel, label in (("sl", "Human SL"), ("self", "adjacent")):
                counts = analysis["panel_counts"][method][panel]
                coverage.append([f"{method.title()}, {label}", str(counts["N"]),
                                 str(analysis["attempted"][method][panel]), str(counts["verified"]), str(counts["U"])])
    history = summary["history"]
    metrics = []
    for sample, name in (("training_monitor", "52-game training monitor"), ("validation", "577-game validation")):
        d = history["diagnostics"][sample]
        metrics.append([name, f"{d['nll']:.4f}", paired.percent(d["top1"]), f"{d['value_mse']:.4f}",
                        f"{d['policy_count']:,}", f"{d['value_count']:,}"])
    prior = [[name, *(paired.span(record[k], points=True) for k in ("sl", "self", "joint"))]
             for name, record in history["prior_calibration"].items()]
    review = os.path.relpath(paired.scoped_path(history["source"]), output)
    curve = learning_review.insert("<main></main>", learning).removesuffix("\n<main></main>")
    fit_id = json.dumps(history["fit_id"])
    curve_note = f"""<script>
(() => {{
  const explain = () => {{
    if (document.getElementById('lr-run').value === {fit_id})
      document.getElementById('lr-curve-note').textContent = 'Thirteen measurements include initialization. Blue is the fixed training monitor and purple is the separate validation sample. Interval 12 was chosen before training.';
  }};
  document.getElementById('learning-review').addEventListener('change', explain);
  window.addEventListener('resize', () => setTimeout(explain, 180));
  explain();
}})();
</script>"""
    links = ('<a href="matched-scores.html">Compact score chart</a> · <a href="recipes.csv">Rank recipes</a> · '
             '<a href="matchups.csv">Confirmation matchups</a> · <a href="screen.csv">Screening cells</a> · '
             '<a href="games.csv">All admitted games</a> · <a href="summary.json">Summary</a> · '
             '<a href="manifest.json">Reproduction manifest</a>')
    return page("Light move selection on the scratch checkpoint",
        "<p>This study varied how one frozen Go model selects a legal move at each rank from 12k to 1k. "
        "The incumbent is the inherited light-direct ladder. The challenger locks one rule per rank from screening. "
        "Both players in adjacent self-play use the rule for their own assigned rank.</p>"
        + decision_section(summary) + f"<p>{links}</p><h2>Confirmed matchup scores</h2>" + chart(analysis)
        + "<h2>Coverage and uncertainty</h2>" + paired.html_table(
            ["Stage or panel", "Admitted games", "Attempted", "Native verified", "Unresolved"], coverage)
        + f"<p>The game service ended with <code>{escape(summary['stop_reason'])}</code>. Screening planned 10,720 "
          "games. Independent confirmation planned 9,200. Every admitted slot contributes to its panel, including "
          "unplayed games. A win scores one and a draw half. Panel quality requires at most 5% unverified and 20% "
          f"unresolved in each panel and more than half resolved in every cell for each ladder. {cohort_note}</p>"
        + "<p>Human SL plays on the empty board. Adjacent settings share the eight-ply opening. Each matchup counts "
          "equally within its panel. Joint error is the larger panel mean absolute error from its targets. Positive "
          "improvement means a smaller error with the locked rules. Each of 20,000 draws resamples whole color pairs "
          "within each development cohort. Both ladders and all matchups share each draw. The analysis recomputes "
          "score ranges, errors and their paired changes on every draw. Constant linear endpoints use a Hoeffding "
          "bound and constant inputs or nonlinear endpoints use the logical error limit. Matchup intervals are "
          "pointwise. The inferences describe this checkpoint against these engine settings.</p>"
        + "<h2>Rank recipes</h2><p>The percentages apply independently on each KengGo turn. Raw samples the "
          "legal policy and greedy takes its top move. Direct5 and direct8 score the top five or eight legal "
          "candidates and take the best. The same rank recipe applies in both panels.</p>"
        + paired.html_table(["Rank", "Incumbent mixture", "Locked choice", "Locked mixture", "Recommended choice"], recipe_rows)
        + "<h2>Screening</h2><p>Screening scores every rank choice against Human SL and every choice pair at "
          "adjacent ranks. Eligible cells have at most 5% unverified, at most 20% unresolved and more than half "
          "resolved. Selection minimizes the worse panel mean of the farthest possible error at each cell. Ties "
          "use the average of the two panel losses, then fewer changes to the incumbent, then the frozen rule order. "
        + (f"The locked ladder’s worst panel error on the screening games was "
           f"{points(screen['locked_minimax_loss'])}. " if screen["locked_minimax_loss"] is not None else "")
        + 'The <a href="screen.csv">screening table</a> includes each cell and its eligibility.</p>'
        + "<h2>Resource use</h2>"
        + f"<p>The original match service used {costs['cpu_seconds'] / 3600:.3f} CPU-hours and reserved the "
          f"GPU for {costs['gpu_reservation_seconds'] / 3600:.3f} hours. "
          '<a href="../matches/service-costs.json">Game service receipt</a>. The CPU verification and publication '
          'queue records its costs after exit in the <a href="../queue/service-costs.json">queue receipt</a>.</p>'
        + "<h2>Source checkpoint and earlier runs</h2><p>This calibration performed zero training updates. Both "
          "ladders used the same interval-12 scratch fit. It trained for 93,756 updates on 4,017,837 positions "
          "from 18,213 games. Its recorded prediction diagnostics come from the original fit. They average ranks, "
          "then game sides within rank, then valid moves within side, across 12k through 1d. The outcome mask "
          "includes only known winners. The policy-only fit gave its randomly initialized value head zero loss weight.</p>"
        + paired.html_table(["Saved sample", "Move loss", "Top-move agreement", "Outcome MSE", "Policy rows", "Value rows"], metrics)
        + "<p>The earlier fits each played 2,300 games with the inherited move rule. The December 12 warm fit and "
          "the December 13 scratch fit used the expanded data. These target errors describe the earlier schedule.</p>"
        + paired.html_table(["Earlier fit", "Human SL error", "Adjacent error", "Joint error"], prior)
        + f'<p><a href="{escape(review, quote=True)}">Sealed scratch comparison and historical training diagnostics</a></p>'
        + curve + curve_note)


def publish(run: Path, design: dict, selection: dict | None, slots: list, rows: list, *, name="publication-v1"):
    run = Path(run).resolve(strict=True)
    if name in ("", ".", "..") or Path(name).name != name:
        raise ValueError("Provide a new publication directory name within the original run")
    output = run / name
    if os.path.lexists(output):
        raise FileExistsError(output)
    pins, frozen, costs, stop, attempted, screen, screen_rows, rebuilt = original_evidence(
        run, design, selection, slots, rows)
    ladder = (selection or {}).get("ladder")
    analysis = confirmation(design, ladder, slots, rows) if slots else None
    confirm_size = 4 * len(paired.CELLS) * sum(COHORTS.values())
    if analysis:
        if len(slots) != confirm_size or analysis["cohort_pairs"] != COHORTS:
            raise ValueError("Confirmation requires the prescribed number of independent pairs within both cohorts")
        analysis["attempted"] = {method: {panel: sum(s["id"] in attempted for s in slots
                if s["method"] == method and s["panel"] == panel) for panel in ("sl", "self")} for method in METHODS}
    identical = all(design["recipes"][r][ladder[r]] == design["recipes"][r]["incumbent"]
                    for r in paired.RANKS) if ladder else None
    complete = len(attempted) == SCREEN_GAMES + confirm_size
    conflicts = sum(r["reason"] == "conflicting_original_replay" for r in chain(screen_rows, rows))
    decision = decide(analysis, identical, complete, stop == "schedule_finished" and costs["exit_status"] == 0, conflicts)
    recommend = ladder if decision["recommended"] == "locked" else {rank: "incumbent" for rank in paired.RANKS}
    history, fit = saved_learning(frozen["checkpoint"])
    summary = {"schema": "scratch_light_publication_v1", "checkpoint": frozen["checkpoint"], "stop_reason": stop,
               "screen": {**stage_counts(screen_rows), "attempted": sum(s["id"] in attempted for s in screen),
                          "cells": len(rebuilt.get("cells", [])),
                          "locked_minimax_loss": (selection or {}).get("minimax_loss")},
               "locked_ladder": ladder, "decision": decision, "confirmation": analysis,
               "recommended_recipes_per_1000": {rank: design["recipes"][rank][arm] for rank, arm in recommend.items()},
               "recipes": list(recipes_csv(design, ladder, decision["recommended"])), "history": fit,
               "costs": {k: costs[k] for k in ("cpu_seconds", "elapsed_seconds", "gpu_reservation_seconds",
                                                 "exit_status", "result")}}
    with TemporaryDirectory(dir=run, prefix=".publish-scratch-light-") as temp:
        stage = Path(temp) / "publication"
        stage.mkdir()
        write_rows(stage / "matchups.csv", cells_csv(analysis["cells"] if analysis else []),
                   ["panel", "edge", "target", "pairs"])
        write_rows(stage / "screen.csv", screen_csv(rebuilt.get("cells", [])), ["panel", "edge", "strong_arm", "weak_arm"])
        write_rows(stage / "recipes.csv", summary["recipes"], ["rank"])
        write_rows(stage / "games.csv", chain(games_csv(screen, screen_rows, attempted), games_csv(slots, rows, attempted)),
                   ["id", "stage", "method", "panel", "edge", "outcome", "verified", "reason"])
        (stage / "matched-scores.html").write_text(page("Scratch checkpoint matchup scores",
            chart(analysis) + '<footer><a href="review.html">Full report, rank recipes and training curves</a></footer>'))
        (stage / "review.html").write_text(review_page(summary, history, output))
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        sources = ("tools/report_scratch_light.py", "tools/scratch_light_design.py", "tools/scratch_light_study.py",
                   "tools/verify_scratch_light.py", "tools/run_scratch_light.py", "tools/report_rank_gap_retrain.py",
                   "tools/export_rank_gap_scores.py", "tools/kyu_joint_statistics.py", "tools/kyu_joint_schedule.py",
                   "tools/kyu_cross_rank_statistics.py", "src/kenggo/match_statistics.py", "plan/e4_scratch_light_calibration_v1.md")
        manifest = {"schema": "scratch_light_publication_manifest_v1", "bead": "kenggo-0nb.12", "run_inputs": pins,
                    "historical_release": RELEASE, "learning_page": fit["source"],
                    "source": [paired.ref(paired.ROOT / item) for item in sources] + learning_review.source_pins(),
                    "artifacts": [{"path": p.name, "sha256": paired.fingerprint(p)} for p in sorted(stage.iterdir())],
                    "raw_games": "Run-relative matches/games/<original slot ID> contains attempts. Both "
                                 "matches/verified-{screen,confirm}.json archives preserve original rows and block pins.",
                    "queue_settlement": {"path_relative_to_run": "queue/service-costs.json",
                                         "available_after": "The original publication queue exits."},
                    "reproduce": "From the recorded source tree, use its CPU Python environment to run "
                                 "tools/report_scratch_light.py RUN --name publication-check with the pinned local "
                                 "run inputs. Compare the artifact hashes. Each export requires a new name."}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        if os.path.lexists(output):
            raise FileExistsError(output)
        stage.rename(output)
    return paired.ref(output / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--name", default="publication-v1", help="New output directory name within the run")
    args = parser.parse_args()
    design = paired.read(args.run / "design.json")
    lock = args.run / "selection.json"
    selection = paired.read(lock) if lock.exists() else None
    slots = study.confirm_slots(design, selection["ladder"]) if (args.run / "schedules/confirm.json").exists() else []
    native = args.run / "matches/verified-confirm.json"
    rows = paired.read(native)["rows"] if native.exists() else []
    print(json.dumps(publish(args.run, design, selection, slots, rows, name=args.name), indent=2))
