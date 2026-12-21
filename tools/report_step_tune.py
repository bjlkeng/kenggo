"""Evaluate two local rank changes with all repeats clustered by opening."""

from collections import Counter
from html import escape
import json
import os

import numpy as np

from kenggo import learning_review
from kyu_joint_statistics import _difference_bounds, paired_cells, target_score
from kyu_selfplay_openings import SCOPES
from report_confirm_12k import errors
import report_fine_search as fine
import report_rank_gap_retrain as paired
import report_scratch_light as light
import report_wide_search as wide
import step_tune_study as study
from step_tune_study import choices as d


SOURCES = (*wide.SOURCES, "tools/report_confirm_12k.py", "tools/step_tune_design.py", "tools/step_tune_study.py",
           "tools/report_step_tune.py", study.STEP.plan, d.DEFAULT["path"])
PAIRS = d.PAIRS["confirm"] * d.REPEATS


def clustered(slots, rows):
    receipts = light.ordered_receipts(slots, rows)
    blocks, waves, counts = None, [], []
    for repeat in d.repeats("confirm"):
        wave = [s for s in slots if s["id"].endswith(f"--r{repeat}")]
        starts, _, values, details = paired_cells(wave, receipts, light.METHODS, d.MATCHUPS)
        if blocks is None:
            blocks = starts
            counts = [{"counts": Counter(), "by_color": {"B": Counter(), "W": Counter()},
                       "unresolved_reasons": Counter()} for _ in details]
        if starts != blocks:
            raise ValueError("Each repeat must use the same opening clusters")
        waves.append(values)
        for total, cell in zip(counts, details, strict=True):
            total["counts"].update(cell["counts"])
            total["unresolved_reasons"].update(cell["unresolved_reasons"])
            for color, tally in total["by_color"].items():
                tally.update(cell["by_color"][color])
    cohorts = np.array([name for name, _ in blocks.values()])
    groups = [np.flatnonzero(cohorts == name) for name in sorted(SCOPES)]
    if len(cohorts) != d.PAIRS["confirm"] or any(len(g) != len(cohorts) // 2 for g in groups):
        raise ValueError("Expected 60 independent openings in each cohort")
    return np.mean(waves, axis=0), counts, groups


def compare(design, ladder, slots, rows, *, draws=study.DRAWS):
    if slots != d.stage_slots(design, "confirm", ladder):
        raise ValueError("Expected the full locked confirmation schedule")
    values, counts, groups = clustered(slots, rows)
    rng = np.random.default_rng(study.SEED)
    samples = sum(.5 * paired._resample_means(values[g], rng, draws) for g in groups)
    points = values.mean(axis=0)
    constant = np.logical_and.reduce([np.all(values[g] == values[g[0]], axis=0) for g in groups]).any(axis=-1)
    cells = []
    for i, (panel, edge) in enumerate(d.MATCHUPS):
        target = target_score(panel, edge)
        limit = max(target, 1 - target)
        observed, sampled = errors(points[:, i], target), errors(samples[:, :, i], target)
        cell = {"panel": panel, "edge": edge, "pairs": PAIRS, "target": target, "focus": True}
        for j, method in enumerate(light.METHODS):
            cell[method] = dict(counts[j * len(d.MATCHUPS) + i],
                                score=paired.linear_interval(points[j, i], samples[:, j, i], values[:, j, i],
                                                             groups, (0., 1.)),
                                error_bounds=observed[j].tolist(),
                                error=paired.nonlinear_interval(observed[j], sampled[:, j], (0., limit),
                                                                constant_input=constant[j, i]))
        cell["score_change"] = paired.linear_interval(
            _difference_bounds(points[1, i], points[0, i]), _difference_bounds(samples[:, 1, i], samples[:, 0, i]),
            _difference_bounds(values[:, 1, i], values[:, 0, i]), groups, (-1., 1.))
        cell["improvement"] = paired.nonlinear_interval(
            _difference_bounds(observed[0], observed[1]), _difference_bounds(sampled[:, 0], sampled[:, 1]),
            (-limit, limit), constant_input=constant[:, i].any())
        cells.append(cell)

    steps = {}
    for rank, edges in d.EDGES.items():
        a, b = (d.MATCHUPS.index(("self", edge)) for edge in edges)
        imbalances = [_difference_bounds(x[..., a, :], x[..., b, :]) for x in (points, samples, values)]
        step = {m: paired.linear_interval(*(x[..., j, :] for x in imbalances), groups, (-1., 1.))
                for j, m in enumerate(light.METHODS)}
        reductions = [_difference_bounds(x[..., 0, :], x[..., 1, :]) for x in imbalances]
        step["reduction"] = paired.linear_interval(*reductions, groups, (-2., 2.))
        old, new = np.max(abs(imbalances[0]), axis=-1)
        step["worst_size_drop"] = float(old - new)
        steps[rank] = step
    return {"cells": cells, "steps": steps, "resamples": draws, "resample_seed": study.SEED,
            "groups": {name: len(g) for name, g in zip(sorted(SCOPES), groups, strict=True)},
            "repeats_per_opening": d.REPEATS, "one_sided_alpha": .025}


def decide(analysis, finished, conflicts):
    changed, checks = [], {}
    cells = {c["edge"]: c for c in analysis["cells"]} if analysis else {}
    for rank, (a, b) in d.EDGES.items():
        gates = {"complete": finished and bool(analysis), "replays_agree": conflicts == 0}
        if analysis:
            for edge in (rank, a, b):
                cell = cells[edge]
                for method in light.METHODS:
                    n = cell[method]["counts"]
                    gates[f"{edge}_{method}_coverage"] = (n["N"] == 2 * PAIRS and 5 * n["U"] <= n["N"]
                                                          and 20 * (n["N"] - n["verified"]) <= n["N"])
                low, high = cell["locked"]["score"]["bounds"]
                lo, hi = d.BANDS[cell["panel"]]
                gates[edge + "_in_band"] = low >= lo / 10_000 and high <= hi / 10_000
            step = analysis["steps"][rank]
            gates["smoother"] = step["worst_size_drop"] >= study.MIN_GAIN - 1e-12
            focus = cells[a if rank == "6k" else b]
            old, new = (sum(focus[m]["score"]["bounds"]) for m in light.METHODS)
            gates["correct_direction"] = old > new if rank == "6k" else new > old
            gates["paired_reduction"] = step["reduction"]["interval95"][0] > 0
        if all(gates.values()):
            changed.append(rank)
        checks[rank] = gates
    return {"change": changed, "checks": checks, "replay_conflicts": conflicts,
            "bands_bp": d.BANDS, "min_size_drop": study.MIN_GAIN}


def results(design, locks, stages, attempted, stop, costs):
    counts, tables = {}, {}
    for stage, planned in study.STAGE_COUNTS.items():
        slots, rows = stages[stage]
        counts[stage] = {**light.stage_counts(rows), "planned": planned,
                         "attempted": sum(s["id"] in attempted for s in slots),
                         "replay_conflicts": sum(r["reason"] == "conflicting_original_replay" for r in rows)}
        if stage in locks:
            lock = locks[stage] or {}
            table = fine.development(stage, slots, rows, locks[stage], protocol=study)
            fits = lock.get("pooled_cells", lock.get("cells", [{}] * len(table)))
            for row, fit in zip(table, fits, strict=True):
                row["slope_per_100_samples_at_lock"] = fit.get("slope_per_100_samples")
                row["fitted_score_bp_at_lock"] = fit.get("fitted_score_bp")
            tables[stage] = table
            counts[stage].update(lock_reason=lock.get("reason"), ranking=lock.get("ranking"))
    shortlist, ladder = ((locks[k] or {}).get("ladder") for k in fine.LOCKS)
    slots, rows = stages["confirm"]
    analysis = compare(design, ladder, slots, rows) if slots else None
    complete = all(c["attempted"] == c["planned"] == c["scheduled"] for c in counts.values())
    finished = stop == "schedule_finished" and costs["exit_status"] == 0 and costs["result"] == "success"
    decision = decide(analysis, complete and finished, sum(c["replay_conflicts"] for c in counts.values()))
    recipes = list(light.recipes_csv(design, ladder, d.BASE))
    for row in recipes:
        rank = row["rank"]
        row["shortlist"] = json.dumps((shortlist or {}).get(rank, []))
        row["all_recipes_per_1000"] = json.dumps(design["recipes"][rank])
        if rank in decision["change"]:
            row["recommended_arm"] = row["locked_arm"]
            row["recommended_recipe_per_1000"] = row["locked_recipe_per_1000"]
    return {**counts, "shortlist_ladder": shortlist, "locked_ladder": ladder, "decision": decision,
            "confirmation": analysis, "recipes": recipes, "opening_audit": design["opening_audit"],
            "recommended_recipes_per_1000": {r["rank"]: json.loads(r["recommended_recipe_per_1000"]) for r in recipes},
            "stop_reason": stop, "costs": {k: costs[k] for k in ("cpu_seconds", "elapsed_seconds",
                                                              "gpu_reservation_seconds", "exit_status", "result")}}, tables


def chart(analysis):
    if not analysis:
        return light.chart(None)
    bars = light.chart(analysis).replace("Incumbent", "Default").replace("Locked", "Trial")
    bars = bars.replace("the target.", "the historical reference.").replace("Target ", "Reference ")
    return ("<p>Default uses the chosen wide settings. Trial changes 6k and 4k. Look for adjacent scores "
            "between 55% and 70% and Human SL scores between 40% and 60%. The orange marks and reference "
            "errors give context only. The two local decisions use the spacing on both sides of each level.</p>"
            + bars)


def decision_table(summary):
    decision, analysis = summary["decision"], summary["confirmation"]
    rows = []
    for rank, (a, b) in d.EDGES.items():
        checks = decision["checks"][rank]
        verdict = "Use trial" if rank in decision["change"] else "Keep default"
        step = analysis["steps"][rank] if analysis else None
        scores = ([paired.span(step[m]["bounds"], points=True) for m in light.METHODS]
                  + [light.points(step["worst_size_drop"]), paired.span(step["reduction"]["interval95"], points=True)]
                  if step else ["—"] * 4)
        reasons = []
        for key, ok in checks.items():
            if not ok:
                reasons.append({"complete": "Incomplete run", "replays_agree": "Replay conflict",
                                "smoother": "Less than two points of smoothing",
                                "correct_direction": "Focus matchup moved too little or the wrong way",
                                "paired_reduction": "Uncertain direction"}.get(key, key.replace("_", " ")))
        rows.append([rank, verdict, *scores, ", ".join(reasons) or "All passed"])
    return (paired.html_table(["Level", "Decision", "Default gap", "Trial gap", "Worst gap reduction",
                               "Paired 95% for signed reduction", "Checks"], rows)
            + "<p>The gap is the win score against the next weaker level minus the score of the next stronger "
              "level against this one. The two scores should be closer together. A positive reduction in the "
              "signed gap means 6k or 4k got easier. A trial must reduce the largest absolute gap allowed by "
              "unresolved games by at least two percentage points (pp). We also require a lower midpoint for "
              "6k against 7k or a higher one for 3k against 4k, respectively.</p>"
              "<p>Each signed reduction must have a positive lower limit using a one-sided 2.5% test, "
              "allowing for both decisions. Band checks use the full observed trial ranges. "
              "The intervals show sampling uncertainty separately.</p>")


def review_page(summary, learning, output):
    costs, history = summary["costs"], summary["history"]
    coverage = [[stage.title(), *(f"{summary[stage][k]:,}" for k in
                 ("planned", "scheduled", "attempted", "verified", "W", "L", "D", "U", "replay_conflicts"))]
                for stage in study.STAGE_COUNTS]

    def rates(recipe):
        return ", ".join(f"{key} {n / 10:g}%" for key, n in json.loads(recipe)) if recipe else "—"

    recipes = [[r["rank"], *(rates(r[k + "_recipe_per_1000"]) for k in ("incumbent", "locked", "recommended"))]
               for r in summary["recipes"]]
    paths = [("matched-scores.html", "Chart"), ("games.csv", "Games"), ("screen.csv", "Screen"),
             ("refine.csv", "Refinement"), ("matchups.csv", "Matchups"), ("recipes.csv", "Move rules"),
             ("summary.json", "Summary"), ("manifest.json", "Manifest"), ("../design.json", "Design")]
    paths.extend(("../" + path, "Original " + stage + " choice") for stage, path in fine.LOCKS.items()
                 if (output.parent / path).exists())
    paths.append((os.path.relpath(paired.ROOT / study.STEP.plan, output), "Protocol"))
    links = " · ".join(f'<a href="{escape(path)}">{label}</a>' for path, label in paths)
    earlier = history["wide_search"]["overall"]
    previous = [[label, *(paired.span(earlier[k][method]["bounds"], points=True) for k in ("sl", "self", "joint"))]
                for method, label in zip(light.METHODS, ("Earlier rules", "Chosen default"), strict=True)]
    source = escape(os.path.relpath(paired.scoped_path(study.SUMMARY), output))
    return light.page("Smoothing the steps around 6k and 4k",
        "<p>One scratch model trained on 18,213 games for 93,756 updates. No new training. "
        "The study measures engine scores on six matchups. It cannot establish a human rank, predict browser "
        "win rates or measure imitation quality.</p>"
        + decision_table(summary) + f"<p>{links}</p><h2>Fresh confirmation games</h2>"
        + chart(summary["confirmation"])
        + "<h2>Move rules</h2><p>Raw samples a move. Greedy takes the most likely move. Direct5 and direct8 "
          "compare up to five and eight leading candidates. Rates are per turn. The other ten levels stay fixed.</p>"
        + paired.html_table(["Level", "Default", "Trial", "Recommended"], recipes)
        + "<h2>Coverage and uncertainty</h2>"
        + paired.html_table(["Stage", "Planned", "Admitted", "Attempted", "Verified", "Wins", "Losses", "Draws",
                             "Unresolved", "Replay conflicts"], coverage)
        + f"<p>The game service ended with <code>{escape(summary['stop_reason'])}</code>. Draws count half. "
          "Failures and unplayed slots stay unresolved. Any replay conflict or incomplete run keeps both defaults. "
          "Each cell needs at most 5% unverified and 20% unresolved games.</p>"
          "<p>Screening compares 12 choices per level on 24 population starts. We retest the default and "
          "two alternatives on 72 other starts. We choose one trial per level from pooled results using "
          "fitted scores, favoring the bands, smaller gaps and smaller edits in that order. "
          "Columns ending in _at_lock show the original selections. Other counts use the final replay.</p>"
          "<p>Confirmation uses 60 population and 60 unseen-account development openings, four pairs per "
          "opening and both colors per pair. Human SL always starts empty. The adjacent games begin after "
          "eight moves. We resample whole openings within each group 20,000 times, sharing draws across "
          "settings and matchups. Both groups have equal weight.</p>"
          "<h2>Resources</h2>"
        + f"<p>The game service used {summary['workers']} workers, {costs['cpu_seconds']/3600:.3f} CPU hours "
          f"and {costs['gpu_reservation_seconds']/3600:.3f} hours on one RTX 3090 including waits. "
          'See the <a href="../matches/service-costs.json">game receipt</a> and, after publication, the '
          '<a href="../queue/service-costs.json">replay and publication receipt</a>.</p>'
        + f'<h2>Earlier calibration</h2><p>The <a href="{source}">December 18 study</a> varied sampling and '
          "search across 12 levels and tested two ladders on 18,400 games. Its statistical rule kept the earlier "
          "rules. The owner chose its proposal for play, prioritizing approximate spacing. These earlier errors "
          "use different matchups and samples.</p>"
        + paired.html_table(["Wide study", "Human SL error", "Adjacent error", "Joint error"], previous)
        + wide.history_section(history, learning, output))


def publish(run, design, shortlist, selection, stages, *, name="publication-v1"):
    output = fine.destination(run, name)
    locks = {"screen": shortlist, "refine": selection}
    pins, frozen, costs, stop, attempted = fine.evidence(output.parent, design, locks, stages, protocol=study)
    learning, history = light.saved_learning(frozen["checkpoint"])
    previous = {"prior_search": fine.PRIOR, "fine_search": wide.FINE, "confirm_12k": wide.TWELVE,
                "wide_search": study.SUMMARY}
    for key, ref in previous.items():
        prior = paired.pinned(ref)
        if prior["checkpoint"] != frozen["checkpoint"]:
            raise ValueError("Earlier calibration used a different checkpoint")
        history[key] = {"source": ref, "decision": prior["decision"]}
        if key == "confirm_12k":
            history[key]["cells"] = prior["comparison"]["cells"]
        else:
            history[key]["overall"] = prior["confirmation"]["overall"]
    data, tables = results(design, locks, stages, attempted, stop, costs)
    summary = {"schema": "step_tune_publication_v1", "checkpoint": frozen["checkpoint"],
               "workers": frozen["workers"], **data, "history": history}
    manifest = {"schema": "step_tune_publication_manifest_v1", "bead": "kenggo-0nb.16", "run_inputs": pins,
                "historical_release": light.RELEASE, **previous, "learning_page": history["source"],
                "source_commit": frozen.get("source_commit"), "inputs": frozen.get("inputs"),
                "source": [paired.ref(paired.ROOT / path) for path in SOURCES] + learning_review.source_pins(),
                "raw_games": "Game directories live under matches/games. Native records are in matches/verified-*.json.",
                "queue_settlement": {"path_relative_to_run": "queue/service-costs.json",
                                     "available_after": "The original publication queue exits."},
                "reproduce": "In the frozen CPU environment, run step_tune_study.verify(run, freeze_pin). "
                             "Pass the run and unpacked result to report_step_tune.publish with a new name. "
                             "Compare the artifact hashes."}
    return fine.write_publication(output, summary, stages, attempted, tables, manifest,
                                  "Scores around 6k and 4k", review_page(summary, learning, output), chart=chart)
