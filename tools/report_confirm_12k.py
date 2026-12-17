"""Report the two paired comparisons that isolate the 12k search change."""

from html import escape
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from kenggo import learning_review
import confirm_12k_study as study
from kyu_joint_statistics import paired_cells, target_score, _difference_bounds
from kyu_selfplay_openings import SCOPES
import report_fine_search as earlier
import report_rank_gap_retrain as paired
import report_scratch_light as light


def errors(scores, target):
    lo, hi = scores[..., 0], scores[..., 1]
    return np.stack((np.maximum(0., np.maximum(lo - target, target - hi)),
                     np.maximum(abs(lo - target), abs(hi - target))), axis=-1)


def compare(slots, rows, *, draws=study.DRAWS):
    reduced = light.ordered_receipts(slots, rows)
    blocks, _, values, details = paired_cells(slots, reduced, study.METHODS, study.MATCHUPS)
    cohorts = [cohort for cohort, _ in blocks.values()]
    groups = [np.flatnonzero(np.array(cohorts) == name) for name in sorted(SCOPES)]
    if len(cohorts) != study.PAIRS or any(len(group) != study.PAIRS // 2 for group in groups):
        raise ValueError("Expected 300 fresh pairs from each development cohort")
    rng = np.random.default_rng(study.SEED)
    samples = sum(.5 * paired._resample_means(values[g], rng, draws) for g in groups)
    points = values.mean(axis=0)
    constant = np.logical_and.reduce([np.all(values[g] == values[g[0]], axis=0) for g in groups]).any(axis=-1)
    cells = []
    for i, (panel, edge) in enumerate(study.MATCHUPS):
        target = target_score(panel, edge)
        limit = max(target, 1 - target)
        observed, sampled = errors(points[:, i], target), errors(samples[:, :, i], target)
        cell = {"panel": panel, "edge": edge, "pairs": study.PAIRS, "target": target, "focus": True}
        for j, method in enumerate(study.METHODS):
            detail = details[j * len(study.MATCHUPS) + i]
            cell[method] = {k: detail[k] for k in ("counts", "by_color", "unresolved_reasons")}
            cell[method].update(
                score=paired.linear_interval(points[j, i], samples[:, j, i], values[:, j, i], groups, (0., 1.)),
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
    return {"cells": cells, "resamples": draws, "resample_seed": study.SEED, "one_sided_alpha": .025,
            "groups": dict.fromkeys(sorted(SCOPES), study.PAIRS // 2)}


def decide(analysis, attempted, finished, conflicts):
    checks = {"service_complete": finished and attempted == study.STAGE_COUNTS["confirm"],
              "replays_agree": conflicts == 0}
    if [(c["panel"], c["edge"]) for c in analysis["cells"]] != list(study.MATCHUPS):
        raise ValueError("A decision needs both 12k matchups")
    for cell in analysis["cells"]:
        panel = cell["panel"]
        for method in study.METHODS:
            counts = cell[method]["counts"]
            n = counts["N"]
            checks[f"{panel}_{method}_coverage"] = (n == 2 * study.PAIRS and 5 * counts["U"] <= n
                                                    and 20 * (n - counts["verified"]) <= n)
        checks[panel + "_improves"] = cell["improvement"]["interval95"][0] > 0
        checks[panel + "_near_target"] = cell["locked"]["error_bounds"][1] <= study.TOLERANCE + 1e-12
    return {"recommendation": "locked" if all(checks.values()) else "incumbent", "checks": checks,
            "observed_error_limit": study.TOLERANCE, "replay_conflicts": conflicts}


def evidence(run, design, slots, rows):
    pins = {}
    if light.load_input(run, "design.json", pins) != design:
        raise ValueError("Unexpected study design")
    frozen = light.load_input(run, "matches/freeze.json", pins)
    costs = light.load_input(run, "matches/service-costs.json", pins)
    terminal = "matches/production-stop.json"
    stop = (light.load_input(run, terminal, pins)["reason"] if (run / terminal).is_file()
            else "process_ended_without_stop")
    for path in ("operations/source-matches.json", "operations/submit-matches.json", "operations/started-matches.json",
                 "matches/origin.json", "matches/gpu-preflight.json", "operations/submit-queue.json",
                 "operations/started-queue.json"):
        if (run / path).is_file():
            pins[path] = paired.fingerprint(run / path)
    native = {"checkpoint": frozen["checkpoint"], "freeze_sha256": pins["matches/freeze.json"],
              "service_costs_sha256": pins["matches/service-costs.json"], "stop_reason": stop,
              "stop_sha256": pins.get(terminal), "origin_sha256": pins.get("matches/origin.json")}
    attempted = {p.name for p in (run / "matches/games").glob("*") if p.is_dir()}
    saved = light.stage_records(run, "confirm", slots, pins, attempted, native)
    if (saved != rows or frozen["design_sha256"] != pins["design.json"]
            or frozen["confirm_schedule_sha256"] != pins["schedules/confirm.json"]
            or frozen["slots_sha256"] != paired.digest(slots)
            or attempted - {s["id"] for s in slots}):
        raise ValueError("The original assignments, attempts or native replay changed")
    return pins, frozen, costs, stop, attempted


def chart(analysis):
    return (light.chart(analysis).replace("per ladder", "per rule").replace(">Ladder<", ">Rule<")
            .replace(">Incumbent<", ">Current<").replace(">Locked<", ">Search<")
            .replace("Score change", "Score change (points)").replace("Error improvement", "Error improvement (points)"))


def review_page(summary, learning, output):
    analysis, decision = summary["comparison"], summary["decision"]
    recommendation = ("Recommend 10% search at 12k." if decision["recommendation"] == "locked"
                      else "Keep the current 12k rule.")
    failed = [key.replace("_", " ") for key, passed in decision["checks"].items() if not passed]
    verdict = "All checks passed." if not failed else "Checks that did not pass include " + ", ".join(failed) + "."
    totals, costs, fit = summary["confirm"], summary["match_costs"], summary["history"]
    metrics = [[paired.matchup(c), paired.span(c["incumbent"]["error_bounds"], points=True),
                paired.span(c["locked"]["error_bounds"], points=True),
                paired.span(c["improvement"]["interval95"], points=True)] for c in analysis["cells"]]
    prior = fit["fine_search"]
    history = [[name, *(paired.span(prior["overall"][k][method]["bounds"], points=True)
                         for k in ("sl", "self", "joint"))]
               for method, name in zip(study.METHODS, ("Current rules", "Eight changes"), strict=True)]
    body = (
        f'<p><strong>{recommendation}</strong> {escape(verdict)}</p>'
        '<p>Only the 12k rule varies. Both rules sample a legal policy move 15% of the time. Current takes the '
        'top move 85% of the time. Search takes it 75% of the time and compares five candidates 10% of the time. '
        'The fixed 11k rule uses 12% sampling, 82.4% top move and 5.6% search. No settings were deployed.</p>'
        '<p>KengGo 12k plays raw KataGo Human SL from an empty board. The other score is for KengGo 11k '
        'against 12k after eight moves at komi 6.5. A lower 11k score can mean a closer match to the target. '
        'The labels identify engine settings. The results do not establish human ranks.</p>'
        + chart(analysis)
        + '<h2>Distance from target in percentage points</h2>'
        + paired.html_table(["Matchup", "Current error", "Search error", "Improvement 95%"], metrics)
        + '<p>Positive improvement means search brought the score closer to target. Require both lower limits '
          'above zero and both observed search score ranges within five points of target. The one-sided '
          '2.5% tails share a 5% error budget. The five-point check concerns observed scores only.</p>'
          '<p>All 20,000 draws resample 300 groups from each of two exposed development cohorts with replacement. '
          'Each group keeps both colors, both rules and both matchups together. Draws in games count half. '
          'Win, loss, draw and unresolved counts appear as W/L/D/U. Unplayed slots count as unresolved. '
          'Keep the current rule after any incomplete run, replay conflict, over 20% unresolved or over 5% '
          'unverified for either rule in a matchup.</p>'
        + f'<p>Of {totals["scheduled"]:,} scheduled games, {totals["attempted"]:,} were attempted, '
          f'{totals["verified"]:,} verified and {totals["U"]:,} unresolved. '
          f'The match service used {costs["cpu_seconds"]/3600:.2f} CPU hours and reserved one RTX 3090 for '
          f'{costs["gpu_reservation_seconds"]/3600:.2f} hours. Offline checks have separate costs.</p>'
          '<p><a href="matched-scores.html">Standalone chart</a> · <a href="matchups.csv">Matchups</a> · '
          '<a href="games.csv">Game records</a> · <a href="summary.json">Full results</a> · '
          '<a href="manifest.json">File hashes</a></p>'
          '<h2>Why test just 12k?</h2><p>The December 15 study on this checkpoint screened and refined search '
          'frequencies, then tested eight changes together in 9,200 fresh games. It retained the current rules. '
          'The two promising 12k matchups motivated this independent follow-up. The earlier full-panel errors '
          'below use different games and are in percentage points.</p>'
        + paired.html_table(["Fine search study", "Human SL error", "Adjacent error", "Joint error"], history)
        + earlier.history_section(fit, learning, output))
    return light.page("Does 10% search improve both 12k matchups?", body)


def publish(run, design, slots, rows, *, name="publication-v1"):
    run = Path(run).resolve(strict=True)
    output = run / name
    if name in ("", ".", "..") or Path(name).name != name or os.path.lexists(output):
        raise ValueError("Choose a new publication directory inside the run")
    pins, frozen, costs, stop, attempted = evidence(run, design, slots, rows)
    analysis = compare(slots, rows)
    finished = stop == "schedule_finished" and costs["result"] == "success" and costs["exit_status"] == 0
    conflicts = sum(r["reason"] == "conflicting_original_replay" for r in rows)
    decision = decide(analysis, len(attempted), finished, conflicts)
    learning, fit = light.saved_learning(frozen["checkpoint"])
    for key, ref in (("prior_search", earlier.PRIOR), ("fine_search", {
            "path": study.PREVIOUS + "publication-v1/summary.json", "sha256": study.PRIOR["publication-v1/summary.json"]})):
        prior = paired.pinned(ref)
        if prior["checkpoint"] != frozen["checkpoint"]:
            raise ValueError("Previous search study used a different checkpoint")
        fit[key] = {"source": ref, "decision": prior["decision"], "overall": prior["confirmation"]["overall"]}
    summary = {"schema": "confirm_12k_publication_v1", "checkpoint": frozen["checkpoint"],
               "confirm": {**light.stage_counts(rows), "attempted": len(attempted)}, "comparison": analysis,
               "decision": decision, "recipes": design["recipes"], "stop_reason": stop,
               "opening_audit": design["opening_audit"], "seed_audit": design["seed_audit"],
               "match_costs": {k: v for k, v in costs.items() if k != "systemd"}, "history": fit}
    with TemporaryDirectory(dir=run, prefix=".publish-12k-") as temp:
        stage = Path(temp) / "publication"
        stage.mkdir()
        light.write_rows(stage / "matchups.csv", light.cells_csv(analysis["cells"]), [])
        light.write_rows(stage / "games.csv", light.games_csv(slots, rows, attempted), [])
        (stage / "matched-scores.html").write_text(light.page("12k with and without 10% direct search",
            chart(analysis) + '<footer><a href="review.html">Full report and training curves</a></footer>'))
        (stage / "review.html").write_text(review_page(summary, learning, output))
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        sources = (*earlier.SOURCES, study.CONFIRM.plan, "tools/confirm_12k_study.py", "tools/report_confirm_12k.py")
        manifest = {"schema": "confirm_12k_publication_manifest_v1", "bead": "kenggo-0nb.14", "run_inputs": pins,
                    "historical_release": light.RELEASE, "prior_search": earlier.PRIOR, "learning_page": fit["source"],
                    "fine_search": fit["fine_search"]["source"], "source_commit": frozen["source_commit"],
                    "inputs": frozen["inputs"], "source": [paired.ref(study.ROOT / path) for path in sources]
                    + learning_review.source_pins(),
                    "artifacts": [{"path": p.name, "sha256": paired.fingerprint(p)} for p in sorted(stage.iterdir())],
                    "raw_games": "See matches/games/<slot ID> and matches/verified-confirm.json.",
                    "queue_settlement": "See queue/service-costs.json after the CPU queue exits."}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        if os.path.lexists(output):
            raise FileExistsError(output)
        stage.rename(output)
    return paired.ref(output / "manifest.json")
