"""Report joint sampling and search calibration with separate development and confirmation games."""

from html import escape
import json
import os

from kenggo import learning_review
import report_fine_search as fine
import report_rank_gap_retrain as paired
import report_scratch_light as light
import wide_search_study as study


FINE = {"path": "runs/e4-fine-search-2026-12-15/publication-v1/summary.json",
        "sha256": "5169a0fc36f27b478e0d17aa8de7264581fed5d9f93faa4fd2546ad4dc6bdac0"}
TWELVE = {"path": "runs/e4-12k-confirmation-2026-12-17/publication-v1/summary.json",
          "sha256": "f371f71d008867e2872de56dce8ca163f4fe3a9495aa0467b0567bdb53483510"}
SOURCES = (*fine.SOURCES, "tools/report_wide_search.py", "tools/wide_search_design.py",
           "tools/wide_search_study.py", "tools/confirm_12k_study.py", study.WIDE.plan)
TOLERANCE = .05


def observed_tolerance(analysis):
    """Count only score ranges wholly inside the band, independent of sampling uncertainty."""
    if not analysis:
        return None
    counts = {"limit": TOLERANCE}
    for method in light.METHODS:
        result = {"sl": 0, "self": 0, "all": 0, "below": [], "above": [], "straddling": []}
        for c in analysis["cells"]:
            cell = c[method]
            if cell["error_bounds"][1] <= TOLERANCE + 1e-12:
                result[c["panel"]] += 1
                result["all"] += 1
            else:
                side = "straddling" if cell["error_bounds"][0] <= TOLERANCE + 1e-12 else (
                    "below" if cell["score"]["bounds"][1] < c["target"] else "above")
                result[side].append(c["panel"] + "/" + c["edge"])
        counts[method] = result
    return counts


def results(design, locks, stages, attempted, stop, costs):
    summary, tables = fine.results(design, locks, stages, attempted, stop, costs, protocol=study)
    summary["observed_tolerance"] = observed_tolerance(summary["confirmation"])
    for row in summary["recipes"]:
        rank = row["rank"]
        second = summary["shortlist_ladder"][rank][1] if summary["shortlist_ladder"] else None
        row["shortlist2_arm"] = second
        row["shortlist2_recipe_per_1000"] = json.dumps(design["recipes"][rank][second]) if second else None
    for stage, table in tables.items():
        lock = locks[stage] or {}
        fits = lock.get("pooled_cells", lock.get("cells", [{}] * len(table)))
        for row, fit in zip(table, fits, strict=True):
            row["slope_per_100_samples_at_lock"] = fit.get("slope_per_100_samples")
    return summary, tables


def band_section(summary):
    counts = summary["observed_tolerance"]
    if counts is None:
        return ""
    rows = []
    labels = {c["panel"] + "/" + c["edge"]: paired.matchup(c) for c in summary["confirmation"]["cells"]}
    for method in light.METHODS:
        r = counts[method]
        rows.append([method.title(), f"{r['sl']} / 12", f"{r['self']} / 11", f"{r['all']} / 23",
                     *(", ".join(labels[k] for k in r[side]) or "—" for side in ("below", "above", "straddling"))])
    return ("<h2>Which matchups came within five percentage points?</h2>"
            "<p>A matchup counts if the entire observed score range falls within five points of its target. "
            "Below and above mean the full range missed on that side. At the boundary, unresolved games can "
            "change the answer. This descriptive check omits sampling uncertainty and has no effect on the "
            "recommendation. The chart shows the 95% intervals.</p>"
            + paired.html_table(["Ladder", "Human SL", "Adjacent", "Total", "Below", "Above", "At boundary"], rows))


def history_section(fit, learning, output):
    earlier = fit["fine_search"]["overall"]
    rows = [[label, *(paired.span(earlier[k][method]["bounds"], points=True) for k in ("sl", "self", "joint"))]
            for method, label in zip(light.METHODS, ("Incumbent", "Eight changes"), strict=True)]
    scores = [[paired.matchup(c), paired.percent(c["target"]),
               *(paired.span(c[m]["score"]["bounds"]) for m in light.METHODS)]
              for c in fit["confirm_12k"]["cells"]]
    search, follow = (escape(os.path.relpath(paired.scoped_path(ref), output)) for ref in (FINE, TWELVE))
    return ('<h2>Why vary both probabilities?</h2>'
            f'<p>The <a href="{search}">December 15 study</a> held policy sampling fixed. It changed search '
            'at eight settings and found no clear overall improvement in 9,200 confirmation games.</p>'
            + paired.html_table(["Fine search", "Human SL error", "Adjacent error", "Joint error"], rows)
            + f'<p>The <a href="{follow}">December 17 study</a> isolated 12k in 4,800 fresh games. '
              'Searching 10% of the time helped both scores but left too small a gap from 11k. Both studies used '
              'this same checkpoint and kept the incumbent. Their samples differ from this experiment.</p>'
            + paired.html_table(["12k follow-up", "Target", "Incumbent", "10% search"], scores)
            + fine.history_section(fit, learning, output))


def review_page(summary, learning, output):
    analysis, costs = summary["confirmation"], summary["costs"]
    changes = "No alternative ladder was selected."
    if summary["locked_ladder"]:
        changed = ", ".join(summary["changed_ranks"])
        changes = f"The locked ladder changed {changed}." if changed else "Both ladders used identical recipes."
    if analysis:
        affected = sum(c["focus"] for c in analysis["cells"])
        changes += f" {affected} of {len(analysis['cells'])} matchups included a changed rule."

    coverage = [[stage.title(), *(f"{summary[stage][k]:,}" for k in
                 ("planned", "scheduled", "attempted", "verified", "W", "L", "D", "U", "replay_conflicts"))]
                for stage in study.STAGE_COUNTS]

    def mixture(recipe):
        return ", ".join(f"{part} {weight / 10:g}%" for part, weight in json.loads(recipe)) if recipe else "—"

    def rates(row):
        menu = [dict(recipe) for recipe in json.loads(row["all_recipes_per_1000"]).values()]
        raw = {r.get("raw", 0) for r in menu}
        search = {r.get("direct5", 0) + r.get("direct8", 0) for r in menu}
        return [row["rank"], *(", ".join(f"{p/10:g}%" for p in sorted(group)) for group in (raw, search))]

    recipes = [[r["rank"], *(mixture(r[k + "_recipe_per_1000"]) for k in
                ("incumbent", "shortlist", "shortlist2", "locked", "recommended"))] for r in summary["recipes"]]
    paths = [("matched-scores.html", "Score chart"), ("games.csv", "Games"), ("screen.csv", "Screen"),
             ("refine.csv", "Refinement"), ("matchups.csv", "Matchups"), ("recipes.csv", "Recipes"),
             ("summary.json", "Summary"), ("manifest.json", "Manifest"), ("../design.json", "Design")]
    paths += [("../" + path, "Original " + stage + " selection")
              for stage, path in fine.LOCKS.items() if (output.parent / path).exists()]
    paths.append((os.path.relpath(paired.ROOT / study.WIDE.plan, output), "Protocol"))
    links = " · ".join(f'<a href="{escape(path)}">{label}</a>' for path, label in paths)
    pairs = study.choices.PAIRS["confirm"] // 2
    workers = summary["workers"]
    placement = f"The study allocated {workers} game workers. " if workers else ""
    fitted = "".join(f" The best eligible {name} ladder had a fitted error of {light.points(loss)}."
                     for stage, name in (("screen", "screening"), ("refine", "pooled"))
                     if (loss := summary[stage]["locked_minimax_loss"]) is not None)
    return light.page("Calibrating policy sampling and search together",
        "<p>One frozen KengGo model plays at 12 settings. The incumbent uses the current rules. The locked "
        "ladder uses rules selected before confirmation. This study measures engine scores only. It does "
        "not establish human ranks or measure imitation quality. No settings were deployed.</p>"
        + light.decision_section(summary) + f"<p>{escape(changes)}</p>"
        + f"<p>{links}</p>" + band_section(summary)
        + "<h2>Confirmation scores</h2><p>KengGo aims for 50% against raw KataGo Human SL from an empty board. "
          "The stronger of two neighboring settings aims for about 57% to 63% after eight opening moves. "
          "Each matchup counts equally within its panel. Joint error is the larger panel mean absolute error. "
          "Positive improvement means a smaller error. One pp means one percentage point.</p>"
        + light.chart(analysis)
        + "<h2>Move rules</h2><p>On each turn, raw samples a legal move from the policy. Greedy takes the most "
          "likely legal move. Direct5 and direct8 compare up to five or eight leading choices. Percentages are "
          "per-turn chances. Each setting uses the same rule in both panels. Screening selects two alternatives "
          "per setting. Refinement locks a ladder. Only fresh confirmation games can support a change.</p>"
          "<details><summary>All rates planned for screening</summary><p>Each sampling rate pairs with every "
          "search rate in its row. Greedy fills the remainder.</p>"
        + paired.html_table(["Setting", "Policy sampling", "Total search"], map(rates, summary["recipes"]))
        + "</details>"
        + paired.html_table(["Setting", "Incumbent", "Alternative 1", "Alternative 2", "Locked", "Recommended"], recipes)
        + "<h2>Coverage and selection</h2>"
        + paired.html_table(["Stage", "Planned", "Admitted", "Attempted", "Verified", "Wins", "Losses", "Draws",
                             "Unresolved", "Replay conflicts"], coverage)
        + f"<p>The game service ended with <code>{escape(summary['stop_reason'])}</code>. Draws score half. "
          "All admitted games count. Missing games and disagreements between replays stay unresolved. "
          "Any incomplete run or replay disagreement keeps the incumbent.</p>"
          "<p>Screening tests three sampling rates crossed with three search rates per setting and all 81 "
          "combinations per adjacent pair. Refinement tests the incumbent and two alternatives. Selection "
          "combines observed scores with fitted responses for nearby settings. The final fit uses both "
          "development stages. CSV columns ending in <code>_at_lock</code> preserve the original decisions. "
        + f"Other counts and ranges use each stage’s final replay.{fitted}</p>"
        + f"<p>Confirmation uses {pairs} reversed-color pairs per ladder and matchup from each of two development "
          "groups, population development and unseen-account validation. Both ladders share seeds and openings. "
          "The analysis resamples whole pairs within groups "
          "20,000 times using common draws across both ladders and every matchup. Each panel allows at most "
          "5% unverified and 20% unresolved games, with more than half resolved in each matchup per ladder. "
          "Development checks those limits in each cell.</p>"
          "<h2>Resources</h2>"
        + f"<p>{placement}The game service used {costs['cpu_seconds']/3600:.3f} CPU hours and reserved one RTX 3090 for "
          f"{costs['gpu_reservation_seconds']/3600:.3f} hours including waits. See the "
          '<a href="../matches/service-costs.json">game receipt</a> and, after publication, the '
          '<a href="../queue/service-costs.json">CPU replay and publication receipt</a>.</p>'
        + history_section(summary["history"], learning, output))


def publish(run, design, shortlist, selection, stages, *, name="publication-v1"):
    output = fine.destination(run, name)
    locks = {"screen": shortlist, "refine": selection}
    pins, frozen, costs, stop, attempted = fine.evidence(output.parent, design, locks, stages, protocol=study)
    learning, fit = light.saved_learning(frozen["checkpoint"])
    for key, ref in (("prior_search", fine.PRIOR), ("fine_search", FINE), ("confirm_12k", TWELVE)):
        prior = paired.pinned(ref)
        if prior["checkpoint"] != frozen["checkpoint"]:
            raise ValueError("Earlier calibration used a different checkpoint")
        fit[key] = {"source": ref, "decision": prior["decision"]}
        if key == "confirm_12k":
            fit[key]["cells"] = prior["comparison"]["cells"]
        else:
            fit[key]["overall"] = prior["confirmation"]["overall"]
    data, tables = results(design, locks, stages, attempted, stop, costs)
    summary = {"schema": "wide_search_publication_v1", "checkpoint": frozen["checkpoint"],
               "workers": frozen.get("workers"), **data, "history": fit}
    manifest = {"schema": "wide_search_publication_manifest_v1", "bead": "kenggo-0nb.15", "run_inputs": pins,
                "historical_release": light.RELEASE, "prior_search": fine.PRIOR, "fine_search": FINE,
                "confirm_12k": TWELVE, "learning_page": fit["source"], "source_commit": frozen.get("source_commit"),
                "inputs": frozen.get("inputs"),
                "source": [paired.ref(paired.ROOT / path) for path in SOURCES] + learning_review.source_pins(),
                "raw_games": "Game directories live under matches/games. Native records are in matches/verified-*.json.",
                "queue_settlement": {"path_relative_to_run": "queue/service-costs.json",
                                     "available_after": "The original publication queue exits."},
                "reproduce": "In the frozen CPU environment, run wide_search_study.verify(run, freeze_pin). "
                             "Pass the run and unpacked result to report_wide_search.publish with a new name. "
                             "Compare the artifact hashes."}
    return fine.write_publication(output, summary, stages, attempted, tables, manifest,
                                  "Scores after joint sampling and search calibration", review_page(summary, learning, output))
