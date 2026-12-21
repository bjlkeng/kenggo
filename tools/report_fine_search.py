"""Publish verified search-frequency games and the two decisions made before confirmation."""

from html import escape
from itertools import chain
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from kenggo import learning_review
import fine_search_study as study
import report_rank_gap_retrain as paired
import report_scratch_light as light


PRIOR = {"path": "runs/e4-scratch-light-calibration-2026-12-13/publication-v1/summary.json",
         "sha256": "4779ef17c7d02ab8b545db8ec6e894c52a69ba6d7ccebb5af492e7a9bef98e29"}
STAGE_COUNTS = study.STAGE_COUNTS
LOCKS = {"screen": "shortlist.json", "refine": "selection.json"}
SOURCES = ("tools/report_fine_search.py", "tools/fine_search_design.py", "tools/fine_search_study.py",
           "tools/fine_openings.py", study.FINE.plan, "src/kenggo/rank_gap_study.py",
           "tools/run_scratch_light.py", "tools/verify_scratch_light.py", "tools/kyu_cross_rank_runtime.py",
           "tools/report_scratch_light.py", "tools/scratch_light_design.py", "tools/scratch_light_study.py",
           "tools/report_rank_gap_retrain.py", "tools/export_rank_gap_scores.py", "tools/kyu_joint_statistics.py",
           "tools/kyu_joint_schedule.py", "tools/kyu_cross_rank_statistics.py", "src/kenggo/match_statistics.py")


def evidence(run, design, locks, stages, *, protocol=study):
    pins = {}
    if stages.keys() != protocol.STAGE_COUNTS.keys() or light.load_input(run, "design.json", pins) != design:
        raise ValueError("Expected the original design and all three stage records")
    frozen = light.load_input(run, "matches/freeze.json", pins)
    costs = light.load_input(run, "matches/service-costs.json", pins)
    terminal = "matches/production-stop.json"
    stop = (light.load_input(run, terminal, pins)["reason"] if (run / terminal).exists()
            else "process_ended_without_stop")
    for path in ("operations/source-matches.json", "operations/submit-matches.json", "operations/started-matches.json",
                 "operations/submit-queue.json", "operations/started-queue.json", "matches/origin.json",
                 "matches/gpu-preflight.json"):
        if (run / path).is_file():
            pins[path] = paired.fingerprint(run / path)
    native = {"checkpoint": frozen["checkpoint"], "freeze_sha256": pins["matches/freeze.json"],
              "service_costs_sha256": pins["matches/service-costs.json"], "stop_reason": stop,
              "stop_sha256": pins.get(terminal), "origin_sha256": pins.get("matches/origin.json")}
    attempted = {p.name for p in (run / "matches/games").glob("*") if p.is_dir()}
    ids, first_pins, lock_pin = set(), {}, None
    for stage in protocol.STAGE_COUNTS:
        slots, rows = stages[stage]
        schedule = f"schedules/{stage}.json"
        archive = f"matches/verified-{stage}.json"
        if slots or (run / schedule).exists():
            expected = protocol.schedule_record(stage, slots, pins["design.json"], lock_pin)
            if light.load_input(run, schedule, pins) != expected or ids.intersection(expected["slots"]):
                raise ValueError(f"The {stage} schedule differs from the frozen assignments or lock")
        receipts = light.ordered_receipts(slots, rows)
        ids.update(receipts)
        if slots or (run / archive).exists():
            verified = light.load_input(run, archive, pins)
            if (verified["stage"] != stage or verified["schedule_sha256"] != pins.get(schedule)
                    or any(verified[k] != v for k, v in native.items()) or verified["rows"] != rows
                    or verified["scheduled"] != len(rows) or verified["attempted"] != len(attempted & receipts.keys())
                    or any(r["verified"] and r["id"] not in attempted or
                           "slot_sha256" in r and r["slot_sha256"] != paired.digest(s)
                           for s, r in zip(slots, rows, strict=True))):
                raise ValueError(f"The {stage} results differ from the original replay or attempts")
        if stage in LOCKS:
            path, lock = LOCKS[stage], locks[stage]
            saved = light.load_input(run, path, pins) if (run / path).exists() else None
            first_pins[stage] = paired.digest(light.screening_rows_at_lock(rows))
            if saved != lock or lock is not None and (
                    not slots or not receipts.keys() <= attempted or lock["stage"] != stage
                    or lock["freeze_sha256"] != native["freeze_sha256"] or lock["schedule_sha256"] != pins[schedule]
                    or lock["rows_sha256"] != first_pins):
                raise ValueError(f"Missing or inconsistent {stage} lock")
            lock_pin = pins[path] if lock and lock["ladder"] else None
    if (attempted - ids or frozen["design_sha256"] != pins["design.json"]
            or frozen["screen_schedule_sha256"] != pins.get("schedules/screen.json")):
        raise ValueError("Attempted games or screening inputs differ from the original study")
    return pins, frozen, costs, stop, attempted


def development(stage, slots, rows, lock, *, protocol=study):
    if not slots:
        return []
    choices = protocol.choices
    final = choices.tallies(slots, rows)
    games = choices.PAIRS[stage] * 2
    if len(final) * games != protocol.STAGE_COUNTS[stage] or any(c["counts"]["N"] != games for c in final):
        raise ValueError(f"Wrong number of {stage} cells or games per cell")
    original = (lock or {}).get("cells", [None] * len(final))
    fits = (lock or {}).get("pooled_cells", original)
    table = list(light.screen_csv(final))
    for row, before, fit in zip(table, original, fits, strict=True):
        if before and (choices.key(row) != choices.key(before) or choices.key(row) != choices.key(fit)
                       or before["fitted_loss"] != fit["fitted_loss"]):
            raise ValueError(f"The {stage} cells differ from the original lock")
        row.update(loss_at_lock=before["loss"] if before else None, U_at_lock=before["counts"]["U"] if before else None,
                   fit_games_at_lock=fit["counts"]["N"] if fit else None, fit_eligible_at_lock=fit["eligible"] if fit else None,
                   fitted_score_at_lock=(fit or {}).get("fitted_score"), fitted_loss_at_lock=(fit or {}).get("fitted_loss"),
                   slope_per_100_searches_at_lock=(fit or {}).get("slope_per_100_searches"))
    return table


def results(design, locks, stages, attempted, stop, costs, *, protocol=study):
    counts, tables = {}, {}
    for stage, planned in protocol.STAGE_COUNTS.items():
        slots, rows = stages[stage]
        counts[stage] = {**light.stage_counts(rows), "planned": planned,
                         "attempted": sum(s["id"] in attempted for s in slots),
                         "replay_conflicts": sum(r["reason"] == "conflicting_original_replay" for r in rows)}
        if stage in locks:
            lock = locks[stage]
            tables[stage] = development(stage, slots, rows, lock, protocol=protocol)
            optimum = (lock or {}).get("screen_optimum", lock or {})
            counts[stage].update(cells=len(tables[stage]), lock_reason=optimum.get("reason"),
                                 locked_minimax_loss=optimum.get("minimax_loss"))
    shortlist, ladder = ((locks[k] or {}).get("ladder") for k in LOCKS)
    recipes = design["recipes"]
    changed = [r for r in paired.RANKS if recipes[r][ladder[r]] != recipes[r]["incumbent"]] if ladder else []
    slots, rows = stages["confirm"]
    analysis = light.confirmation(design, ladder, slots, rows) if slots else None
    if analysis:
        if analysis["cohort_pairs"] != dict.fromkeys(light.COHORTS, protocol.choices.PAIRS["confirm"] // 2):
            raise ValueError("Confirmation requires the prescribed pairs in both development cohorts")
        analysis["attempted"] = {m: {p: sum(s["id"] in attempted for s in slots if s["method"] == m and s["panel"] == p)
                                     for p in ("sl", "self")} for m in light.METHODS}
        for cell in analysis["cells"]:
            cell["focus"] = any(rank in changed for rank in cell["edge"].split("-"))
    complete = all(c["attempted"] == c["planned"] for c in counts.values())
    finished = stop == "schedule_finished" and costs["exit_status"] == 0 and costs["result"] == "success"
    decision = light.decide(analysis, not changed if ladder else None, complete, finished,
                            sum(c["replay_conflicts"] for c in counts.values()))
    choices = list(light.recipes_csv(design, ladder, decision["recommended"]))
    for row in choices:
        rank = row["rank"]
        options = shortlist[rank] if shortlist else None
        arm = options[0] if isinstance(options, list) else options
        row.update(shortlist_arm=arm, shortlist_recipe_per_1000=json.dumps(recipes[rank][arm]) if arm else None,
                   all_recipes_per_1000=json.dumps(recipes[rank], sort_keys=True))
    return {**counts, "shortlist_ladder": shortlist, "locked_ladder": ladder, "changed_ranks": changed,
            "decision": decision, "confirmation": analysis, "recipes": choices, "opening_audit": design["opening_audit"],
            "recommended_recipes_per_1000": {r["rank"]: recipes[r["rank"]][r["recommended_arm"]] for r in choices},
            "stop_reason": stop, "costs": {k: costs[k] for k in ("cpu_seconds", "elapsed_seconds",
                                                                "gpu_reservation_seconds", "exit_status", "result")}}, tables


def history_section(fit, learning, output):
    rows = []
    for key, label in (("training_monitor", "Training monitor, 52 games"), ("validation", "Validation, 577 games")):
        d = fit["diagnostics"][key]
        rows.append([label, f"{d['nll']:.4f}", paired.percent(d["top1"]), f"{d['value_mse']:.4f}",
                     f"{d['policy_count']:,}", f"{d['value_count']:,}"])
    prior = [[name, *(paired.span(record[k], points=True) for k in ("sl", "self", "joint"))]
             for name, record in fit["prior_calibration"].items()]
    earlier = fit["prior_search"]
    for method in light.METHODS:
        prior.append([f"Earlier search trial, {method}",
                      *(paired.span(earlier["overall"][k][method]["bounds"], points=True) for k in ("sl", "self", "joint"))])
    comparison, source = (escape(os.path.relpath(paired.scoped_path(ref), output)) for ref in (PRIOR, fit["source"]))
    curves = learning_review.insert("<main></main>", learning).removesuffix("\n<main></main>")
    return ("<h2>Earlier results on their own schedules</h2>"
            "<p>The first three fits played 2,300 games each with the inherited rules. The earlier search trial "
            "screened five choices per rank and confirmed two ladders on 4,600 games each with the scratch model. "
            f'It retained the incumbent. See the <a href="{comparison}">saved trial summary</a>. These errors give '
            "historical context only. The samples differ, so use only the current paired games to measure change.</p>"
            + paired.html_table(["Earlier run", "Human SL error", "Adjacent error", "Joint error"], prior)
            + "<h2>Frozen model</h2><p>No training occurred in this study. The original policy learned from "
              "4,017,837 positions in 18,213 KGS games. Training began from random weights and ran for 93,756 "
              "updates. The 13 saved measurements include initialization. The final checkpoint was fixed in advance. "
              "The diagnostics average valid moves within game side, sides within rank and ranks equally from "
              "12k through 1d. Outcome error uses only known winners. The outcome head had zero training weight.</p>"
            + paired.html_table(["Saved sample", "Move loss", "Agreement", "Outcome MSE", "Move labels", "Outcomes"], rows)
            + f'<p><a href="{source}">Original model comparison and training history</a></p>' + curves
            + f"""<script>
(() => {{
  const explain = () => {{
    if (document.getElementById('lr-run').value !== {json.dumps(fit["fit_id"])}) return
    document.getElementById('lr-curve-note').textContent = 'Blue shows the fixed training sample. Purple shows separate validation. The study chose interval 12 before training.'
    document.getElementById('lr-definitions').textContent = 'Green averages learning batches. Fixed samples weight ranks, game sides and valid moves equally at each level. Unknown outcomes are masked. This run started from random weights.'
  }}
  document.getElementById('learning-review').addEventListener('change', explain)
  window.addEventListener('resize', () => setTimeout(explain, 180))
  explain()
}})()
</script>""")


def review_page(summary, learning, output):
    analysis, costs = summary["confirmation"], summary["costs"]
    coverage = [[stage.title(), *(f"{summary[stage][k]:,}" for k in
                 ("planned", "scheduled", "attempted", "verified", "W", "L", "D", "U", "replay_conflicts"))] for stage in STAGE_COUNTS]
    def mixture(recipe):
        return ", ".join(f"{part} {weight / 10:g}%" for part, weight in json.loads(recipe)) if recipe else "—"

    methods = ("incumbent", "shortlist", "locked", "recommended")
    recipes = [[row["rank"], *(mixture(row[k + "_recipe_per_1000"]) for k in methods)] for row in summary["recipes"]]
    context = "No replacement ladder was locked."
    if summary["locked_ladder"]:
        changed = ", ".join(summary["changed_ranks"])
        context = f"The locked ladder changed {changed}." if changed else "Both ladders use the same rules."
    if analysis:
        affected = sum(cell["focus"] for cell in analysis["cells"])
        context += (f" {affected} of 23 confirmation matchups used a changed rule. The two ladders shared player "
                    "seeds, colors and openings. The focus column in the matchup CSV marks these changed matchups.")
    fits = "".join(f" The best eligible {label} ladder had a fitted error of {light.points(loss)}."
                   for key, label in (("screen", "screening"), ("refine", "pooled"))
                   if (loss := summary[key]["locked_minimax_loss"]) is not None)
    audit = summary["opening_audit"]
    overlap = (f"Earlier lists contain {audit['prior_overlap']} of these openings."
               if "prior_overlap" in audit else "See the frozen design for opening reuse.")
    protocol = escape(os.path.relpath(paired.ROOT / study.FINE.plan, output))
    paths = [("matched-scores.html", "Score chart"), ("games.csv", "All admitted games"), ("screen.csv", "Screen"),
             ("refine.csv", "Refinement"), ("matchups.csv", "Confirmation"), ("recipes.csv", "Recipes"),
             ("summary.json", "Summary"), ("manifest.json", "Manifest"), ("../design.json", "Frozen design")]
    paths += [("../" + path, "Original " + Path(path).stem) for path in LOCKS.values() if (output.parent / path).exists()]
    paths.append((protocol, "Protocol"))
    links = " · ".join(f'<a href="{path}">{label}</a>' for path, label in paths)
    return light.page("Finer search choices on the scratch model",
        "<p>We varied how often one frozen KengGo policy searches before moving. A ladder assigns a rule to each "
        "engine setting from 12k to 1k. The incumbent uses the inherited rules. The challenger uses the rules "
        "locked before confirmation. This trial cannot establish human rank, imitation quality or general strength.</p>"
        + light.decision_section(summary) + f"<p>{context}</p><p>{links}</p>"
        + "<h2>Move rules</h2><p>On each turn raw samples a legal move and greedy takes the most likely move. "
          "Direct5 and direct8 evaluate up to five or eight candidates. Each percentage is a chance per turn. "
          "The 12k screen adds search rates of 2%, 5%, 10%, 15% and 20%. At every rank search trades off with "
          "greedy play while raw sampling stays fixed. Each setting keeps one recipe across both panels.</p>"
        + paired.html_table(["Rank", "Incumbent", "Shortlisted alternative", "Locked", "Recommended"], recipes)
        + "<h2>Confirmation scores</h2>" + light.chart(analysis)
        + "<p>The targets are 50% against raw KataGo Human SL and about 57% to 63% for the stronger adjacent "
          "setting. Each matchup counts equally in its panel. Joint error is the larger of the two mean absolute "
          "distances to target. A positive improvement means less error. One pp is one percentage point.</p>"
        + "<h2>Coverage and selection</h2>"
        + paired.html_table(["Stage", "Planned", "Admitted", "Attempted", "Verified", "Wins", "Losses", "Draws",
                             "Unresolved", "Replay conflicts"], coverage)
        + f"<p>The service ended with <code>{escape(summary['stop_reason'])}</code>. Every admitted game counts. "
          "Draws score half. Score ranges treat unresolved games, including missing attempts, as losses or wins. "
          "A partial run or a replay conflict retains the incumbent.</p>"
          "<p>Screening estimates how scores respond to search using nearby settings. Refinement tests one "
          "alternative per rank alongside the incumbent. The final choice pools both stages and minimizes the "
          "larger fitted panel error. It requires eligible results in each stage and in the pooled sample. "
          "The CSV counts and ranges use each stage’s final replay alone. Columns ending in <code>_at_lock</code> "
          "preserve the original decisions. Refinement fit columns include screening. Confirmation never enters "
        + f"either fit.{fits}</p>"
          "<p>Human SL games start empty. Adjacent games use eight opening moves from development data. "
        + f"{escape(overlap)} The audit only covers the sources in the frozen design. Confirmation plans "
          "50 reversed-color pairs per ladder and matchup from each of the population and validation development "
          "groups. The protocol calls for 20,000 resamples of whole pairs within groups, sharing draws across both "
          "ladders and every matchup. Constant inputs can require conservative bounds. Each panel must have at most "
          "5% unverified and 20% unresolved, with more than half resolved in each matchup for each ladder. "
          "Development applies all three checks to each cell separately.</p>"
          "<h2>Resources</h2>"
        + f"<p>The six-worker game service used {costs['cpu_seconds'] / 3600:.3f} CPU-hours and reserved one GPU "
          f"for {costs['gpu_reservation_seconds'] / 3600:.3f} hours including waits. "
          '<a href="../matches/service-costs.json">Game receipt</a>. CPU replay and publication costs appear '
          'after the queue exits in its <a href="../queue/service-costs.json">separate receipt</a>.</p>'
        + history_section(summary["history"], learning, output))


def destination(run, name):
    run = Path(run).resolve(strict=True)
    if name in ("", ".", "..") or Path(name).name != name:
        raise ValueError("Use a new publication directory name inside the run")
    output = run / name
    if os.path.lexists(output):
        raise FileExistsError(output)
    return output


def publish(run, design, shortlist, selection, stages, *, name="publication-v1"):
    output = destination(run, name)
    run = output.parent
    locks = {"screen": shortlist, "refine": selection}
    pins, frozen, costs, stop, attempted = evidence(run, design, locks, stages)
    prior = paired.pinned(PRIOR)
    if prior["checkpoint"]["sha256"] != frozen["checkpoint"]["sha256"]:
        raise ValueError("Earlier search results used a different checkpoint")
    learning, fit = light.saved_learning(frozen["checkpoint"])
    fit["prior_search"] = {"source": PRIOR, "decision": prior["decision"], "overall": prior["confirmation"]["overall"]}
    data, tables = results(design, locks, stages, attempted, stop, costs)
    summary = {"schema": "fine_search_publication_v1", "checkpoint": frozen["checkpoint"], **data, "history": fit}
    manifest = {"schema": "fine_search_publication_manifest_v1", "bead": "kenggo-0nb.13", "run_inputs": pins,
                "historical_release": light.RELEASE, "prior_search": PRIOR, "learning_page": fit["source"],
                "source_commit": frozen.get("source_commit"), "inputs": frozen.get("inputs"),
                "source": [paired.ref(paired.ROOT / path) for path in SOURCES] + learning_review.source_pins(),
                "raw_games": "Each attempt is under matches/games/<slot ID>. The three matches/verified-*.json "
                             "archives record native replay outcomes and original block hashes.",
                "queue_settlement": {"path_relative_to_run": "queue/service-costs.json",
                                     "available_after": "The original publication queue exits."},
                "reproduce": "In the frozen CPU environment, run fine_search_study.verify(run, freeze_pin). "
                             "Pass the run and unpacked result to report_fine_search.publish with a new name. "
                             "Compare the artifact hashes."}
    return write_publication(output, summary, stages, attempted, tables, manifest,
                             "Search frequency and matchup scores", review_page(summary, learning, output))


def write_publication(output, summary, stages, attempted, tables, manifest, title, review, *, chart=light.chart):
    analysis = summary["confirmation"]
    with TemporaryDirectory(dir=output.parent, prefix=".publish-search-") as temp:
        stage = Path(temp) / "publication"
        stage.mkdir()
        for key, rows in tables.items():
            light.write_rows(stage / f"{key}.csv", rows, ["panel", "edge", "strong_arm", "weak_arm"])
        light.write_rows(stage / "matchups.csv", light.cells_csv(analysis["cells"] if analysis else []),
                         ["panel", "edge", "target", "pairs"])
        light.write_rows(stage / "recipes.csv", summary["recipes"], ["rank"])
        games = chain.from_iterable(light.games_csv(*stages[k], attempted) for k in ("screen", "refine", "confirm"))
        light.write_rows(stage / "games.csv", games, ["id", "stage", "method", "panel", "edge", "outcome", "verified", "reason"])
        (stage / "matched-scores.html").write_text(light.page(title, chart(analysis)
            + '<footer><a href="review.html">Full report, move rules and training curves</a></footer>'))
        (stage / "review.html").write_text(review)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        manifest["artifacts"] = [{"path": p.name, "sha256": paired.fingerprint(p)} for p in sorted(stage.iterdir())]
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        if os.path.lexists(output):
            raise FileExistsError(output)
        stage.rename(output)
    return paired.ref(output / "manifest.json")
