"""Publish the complete same-rank screening grid and its independently confirmed selections."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from html import escape
from io import StringIO
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import quote

from kenggo.checkpoints import file_hash, save_json
from kenggo.continuation_data import path, read, reference
from kenggo.learning_review import build, insert, normalize, read_review, source_pins
from kenggo.own_rank_review import learning_data


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("kyu_calibration_review.html")
STAGES = ("screen", "confirmation")
OUTCOMES = ("W", "L", "D", "U")
LABELS = {"raw": "Raw sample", "greedy": "Top move", "narrow": "2 candidates", "three": "3 simulations",
          "six": "6 simulations", "twelve": "12 simulations", "deeper": "5 plies", "wider": "5 candidates",
          "exploratory": "More exploration", "margin2": "2-point margin", "margin5": "5-point margin"}
VERDICTS = {"supported": "Supported", "too_weak": "Below band", "too_strong": "Above band",
            "inconclusive": "Inconclusive", "unavailable": "Unavailable", "diagnostic_fallback": "Diagnostic fallback"}


def arm_name(arm):
    return LABELS.get(arm, arm)


def settings_rows(config):
    for arm in config["arm_order"]:
        spec = config["arms"][arm] or {}
        sims = spec.get("simulations", 0)
        yield [arm_name(arm), str(sims), str(spec["width"]) if sims else "—", str(spec["depth"]) if sims else "0",
               str(spec["exploration_points"]) if sims else "—", str(spec["margin_points"]) if sims else "—"]


def pct(value):
    return "Unavailable" if value is None else f"{value * 100:.1f}%"


def bounds(values, difference=False):
    if values is None:
        return "Unavailable"
    fmt = (lambda v: f"{v * 100:+.1f}") if difference else (lambda v: f"{v * 100:.1f}")
    low, high = values
    values_text = fmt(low) if low == high else f"{fmt(low)} to {fmt(high)}"
    return values_text + (" pp" if difference else "%")


def outcomes(cell):
    return "/".join(str(cell["counts"][k]) for k in OUTCOMES)


def href(target, document):
    return quote(os.path.relpath(Path(target).resolve(), Path(document).resolve().parent), safe="/.")


def summarize_history(config, source):
    pilot_ref = config["historical_pilot"]
    pilot = read(pilot_ref)
    refs = pilot["inputs"]
    parent, diagnostic = read(refs["source_model"]), read(refs["previous_diagnostics"])
    training = learning_data(parent["summary"])
    expected = read(config["base_request"])["learned_artifacts"]["checkpoint_sha256"]
    if any(v != expected for v in (training["trial"]["selected"]["sha256"], refs["checkpoint"]["sha256"],
                                    diagnostic["inputs"]["checkpoint"]["sha256"])):
        raise ValueError("History binds a different candidate checkpoint")
    learning = build(training, path(parent["history_catalog"]))
    if learning["catalog"]["sha256"] != parent["history_catalog"]["sha256"]:
        raise ValueError("Source learning-history catalog changed")
    trained = learning["runs"][-1]
    trained.update(current=False, title="Source checkpoint training", description=training["description"],
                   notes=training["notes"], source=parent["publication"])
    learning["history_sources"].append(parent["publication"])
    for ref, title, short, description in (
        (diagnostic["publication"]["review"], "Raw rank diagnostics", "Raw diagnostics",
         "Zero updates. A fixed 12k engine faced three learned rank settings. Two exposed human cohorts supplied move data."),
        (pilot["publication"]["review"], "12k rollout pilot", "12k pilot",
         "Zero updates. One checkpoint and five decision rules played six shared seed pairs each at 12k.")):
        historical, _ = read_review(ref)
        learning["runs"].append(normalize(historical, {"title": title, "short": short, "description": description,
                   "notes": ["This historical sample used different game seeds."], "source": ref}))
        learning["history_sources"].append(ref)
    current = normalize(source, source)
    current["current"] = True
    learning["runs"].append(current)
    historical_rows = []
    for rank, sampled in parent["samples"]["ranks"].items():
        historical_rows.append(("Own-rank training", rank, "Raw sample", rank, sampled["statistics"], None))
    for rank, cell in diagnostic["common_opponent"]["arms"].items():
        historical_rows.append(("Raw diagnostics", rank, "Raw sample", "12k", cell, None))
    for arm, cell in pilot["match_results"]["arms"].items():
        label = arm_name(arm) if not arm.startswith("mcts") else arm[4:] + " simulations"
        historical_rows.append(("Rollout pilot", "12k", label, "12k", cell, pilot["imitation"]["overall"][arm]["agreement"]))
    return learning, trained["id"], historical_rows, parent["selected_trial"]


def check_games(summary, config, run, output):
    counts, seen, frozen_seeds = defaultdict(Counter), set(), {}
    result = {phase: [] for phase in STAGES}
    for stage in STAGES:
        for g in summary["games"][stage]:
            wave, rank, arm, color = (g[k] for k in ("wave", "rank", "arm", "color"))
            key = (stage, wave, rank, arm, color)
            seed_key = (stage, wave, rank)
            if (key in seen or type(wave) is not int or wave < 1 or rank not in config["ranks"]
                    or arm not in summary[stage][rank] or color not in ("B", "W") or g["result"] not in OUTCOMES
                    or type(g["verified"]) is not bool or (not g["verified"] and g["result"] != "U")
                    or frozen_seeds.setdefault(seed_key, g["seed"]) != g["seed"]):
                raise ValueError("Game differs from its scheduled rank, arm, color or common seed")
            seen.add(key)
            counts[stage, rank, arm, color][g["result"]] += 1
            counts[stage, rank, arm, color]["verified"] += g["verified"]
            item = {k: g[k] for k in ("wave", "rank", "arm", "color", "verified", "result", "reason")}
            item["seed"] = str(g["seed"])
            for kind in ("record", "sgf"):
                ref = g[kind]
                if ref is None:
                    if g["verified"]:
                        raise ValueError("A verified game needs its original record and SGF")
                    item[kind] = None
                else:
                    original = path(ref)
                    if not original.is_relative_to(run) or file_hash(original) != ref["sha256"]:
                        raise ValueError("Original game artifact changed or belongs to another run")
                    item[kind] = href(original, output)
            result[stage].append(item)
        for rank in config["ranks"]:
            for arm, cell in summary[stage][rank].items():
                total = Counter()
                for color in ("B", "W"):
                    observed = counts[stage, rank, arm, color]
                    side = cell["by_color"][color]["counts"]
                    if any(side[k] != observed[k] for k in OUTCOMES) or side["N"] != cell["pairs"]:
                        raise ValueError("Game totals differ from the saved color totals")
                    total.update(observed)
                if (cell["counts"]["N"] != 2 * cell["pairs"] or sum(total[k] for k in OUTCOMES) != cell["counts"]["N"]
                        or total["verified"] != cell["coverage"]["verified"]
                        or any(total[k] != cell["counts"][k] for k in OUTCOMES)):
                    raise ValueError("Game totals differ from the saved cell")
                if any((stage, w, rank, arm, color) not in seen for w in range(1, cell["pairs"] + 1) for color in ("B", "W")):
                    raise ValueError("Missing slot in an admitted wave")
    if set(s for (p, _, _), s in frozen_seeds.items() if p == "screen") & set(
            s for (p, _, _), s in frozen_seeds.items() if p == "confirmation"):
        raise ValueError("Confirmation reused a screening seed")
    return result


def check_grid(summary, config):
    ranks, arms = set(config["ranks"]), set(config["arm_order"])
    if len(arms) != len(config["arm_order"]) or arms != config["arms"].keys():
        raise ValueError("Configuration order differs from the frozen settings")
    for section in ("screen", "confirmation", "human", "contrasts", "verdicts"):
        if summary[section].keys() != ranks:
            raise ValueError(f"The {section} table omitted or added a rank")
    for rank in ranks:
        decision = summary["selection"]["decisions"][rank]
        chosen = summary["selection"]["selected"][rank]
        verdict = summary["verdicts"][rank]
        if (chosen not in arms or decision["confirmation_arm"] != chosen or summary["confirmation"][rank].keys() != {chosen}
                or summary["screen"][rank].keys() != arms or summary["contrasts"][rank].keys() != arms
                or verdict["status"] not in VERDICTS
                or verdict["recommended"] != (chosen if verdict["status"] == "supported" else None)):
            raise ValueError("Published cells or recommendations differ from the frozen selection")
        for arm in arms:
            if summary["contrasts"][rank][arm].keys() != {"raw", "greedy"} - {arm}:
                raise ValueError("A screening contrast is missing")


def nearest_other(selection, order):
    candidates = [a for a in order if a in selection["eligible"] and a != selection["confirmation_arm"]]
    return min(candidates, key=lambda a: selection["distances"][a], default=None)


def recommendation_rows(summary, config):
    rows = []
    for rank in config["ranks"]:
        choice = summary["selection"]["decisions"][rank]
        arm = choice["confirmation_arm"]
        other = nearest_other(choice, config["arm_order"])
        verdict = summary["verdicts"][rank]
        rows.append({"rank": rank, "arm": arm, "fallback": choice["fallback"], "alternative": other,
                     "alternative_screen": summary["screen"][rank].get(other), "verdict": verdict,
                     "screen": summary["screen"][rank][arm], "fresh": summary["confirmation"][rank][arm],
                     "human": summary["human"][rank]["overall"].get(arm, {}).get("agreement", {})})
    return rows


def common_settings(summary, config):
    ranks = config["ranks"]
    comparisons = []
    for arm in config["arm_order"]:
        distances = [summary["screen"][rank][arm]["worst_distance"] for rank in ranks]
        average = sum(distances) / len(ranks) if all(v is not None for v in distances) else None
        decisions = [summary["selection"]["decisions"][rank] for rank in ranks]
        comparisons.append((arm, average, sum(arm in d["eligible"] for d in decisions),
                            sum(d["selected"] == arm for d in decisions),
                            sum(summary["verdicts"][rank]["recommended"] == arm for rank in ranks)))
    complete = [r for r in comparisons if r[1] is not None and r[2] == len(ranks)]
    if complete:
        lowest = min(row[1] for row in complete)
        nearest = [arm_name(row[0]) for row in complete if abs(row[1] - lowest) < 1e-12]
        note = (", ".join(nearest) + f" had the smallest average screening distance ({lowest*100:.1f} percentage points) "
                f"among settings eligible at all {len(ranks)} ranks.")
    else:
        note = f"No single setting had eligible screening evidence at all {len(ranks)} ranks."
    return comparisons, note


def forest(rows):
    lines = []
    for row in rows:
        cell, rank = row["fresh"], row["rank"]
        limits, scored = cell["interval"], cell["score_bounds"]
        label = arm_name(row["arm"])
        verdict = VERDICTS[row["verdict"]["status"]]
        if row["fallback"]:
            verdict = "Screening fallback" if row["verdict"]["status"] == "diagnostic_fallback" else f"Screening fallback · {verdict}"
        left = f'<span>{escape(rank)} · {escape(label)}<small>{escape(verdict)}</small></span>'
        pairs = cell["pairs"]
        coverage = (f'{pairs} fresh pair{"s" if pairs != 1 else ""} · '
                    f'{cell["coverage"]["verified"]}/{cell["counts"]["N"]} games verified')
        right = f'<span>{bounds(scored) if scored is not None else "—"}<small>{coverage}</small></span>'
        if limits is None:
            lines.append(f'<div class="forest-row">{left}<span class="empty-plot">No fresh pairs</span>{right}</div>')
            continue
        lo, hi = (100 * v for v in limits)
        x, y = (100 * v for v in scored)
        title = f"{rank}, {label}. {verdict}. Score {bounds(scored)}, 95% interval {bounds(limits)}. {coverage}."
        lines.append(f'<div class="forest-row">{left}'
                     f'<span class="plot-track" role="img" aria-label="{escape(title, quote=True)}" title="{escape(title, quote=True)}">'
                     f'<i class="whisker" style="left:{lo:.5f}%;width:{hi-lo:.5f}%"></i>'
                     f'<i class="unknown" style="left:{x:.5f}%;width:{y-x:.5f}%"></i>'
                     f'<i class="point" style="left:{x:.5f}%"></i></span>{right}</div>')
    return ('<figure id="confirmation-plot"><div class="forest-head"><span>Rank · tested setting</span>'
            '<span class="ticks"><span>0%</span><span>50%</span><span>100%</span></span><span>Score</span></div>'
            + "".join(lines) + '<figcaption>Fresh color pairs. The shaded band spans 40–60%. Whiskers show '
            'pointwise 95% intervals. A dot gives the lower observed score. A thick segment extends to the '
            'upper score when games were unresolved.</figcaption></figure>')


def score_class(cell):
    interval = cell["score_bounds"]
    if interval is None:
        return "empty"
    lo, hi = interval
    if hi < .4:
        return "under"
    if lo > .6:
        return "over"
    return "target" if lo >= .4 and hi <= .6 else "cross"


def heatmap(summary, config):
    head = "".join(f'<th scope="col">{escape(arm_name(a))}</th>' for a in config["arm_order"])
    body = []
    for rank in config["ranks"]:
        cols = []
        for arm in config["arm_order"]:
            cell = summary["screen"][rank][arm]
            text = bounds(cell["score_bounds"])
            cls = score_class(cell)
            cols.append(f'<td><button type="button" class="heat-cell {cls}" data-rank="{escape(rank)}" '
                        f'data-arm="{escape(arm)}" aria-label="{escape(rank)} {escape(arm_name(arm))}, {text}">'
                        f'{text}</button></td>')
        body.append(f'<tr><th scope="row">{escape(rank)}</th>{"".join(cols)}</tr>')
    return (f'<div class="scroll heat"><table id="heatmap"><thead><tr><th scope="col">Rank</th>{head}</tr>'
            f'</thead><tbody>{"".join(body)}</tbody></table></div>')


def recommendation_table(rows):
    body = []
    for r in rows:
        fresh, verdict = r["fresh"], r["verdict"]
        label = arm_name(r["arm"]) + (" (fallback)" if r["fallback"] else "")
        other = r["alternative"]
        alternative = (f'{arm_name(other)}<small>{bounds(r["alternative_screen"]["score_bounds"])} observed, '
                       f'{bounds(r["alternative_screen"]["interval"])} interval</small>' if other else "None eligible")
        body.append(f'<tr><th scope="row">{escape(r["rank"])}</th><td>{escape(label)}'
                    f'<small>Screen {bounds(r["screen"]["score_bounds"])}</small></td>'
                    f'<td>{outcomes(fresh)}<small>{fresh["pairs"]} pairs</small></td>'
                    f'<td>{bounds(fresh["score_bounds"])}<small>{bounds(fresh["interval"])} interval</small></td>'
                    f'<td>{pct(r["human"].get("estimate"))}<small>{bounds(r["human"].get("interval"))} interval</small></td>'
                    f'<td><strong>{escape(VERDICTS[verdict["status"]])}</strong><small>{escape(verdict["reason"])}</small></td>'
                    f'<td>{alternative}</td></tr>')
    columns = ["Rank", "Setting for fresh games", "Fresh W/L/D/U", "Fresh score and 95%", "Human agreement and 95%",
               "Recommendation", "Nearest other screening setting"]
    return table("recommendations", columns, body)


def table(identity, columns, rows):
    head = "".join(f'<th scope="col">{escape(c)}</th>' for c in columns)
    return (f'<div class="scroll"><table id="{identity}"><thead><tr>{head}</tr></thead>'
            '<tbody>' + "".join(rows) + '</tbody></table></div>')


def screening_table(summary, config):
    rows = []
    for rank in config["ranks"]:
        d = summary["selection"]["decisions"][rank]
        human = summary["human"][rank]["overall"]
        for arm in config["arm_order"]:
            c = summary["screen"][rank][arm]
            h = human.get(arm, {}).get("agreement", {})
            reasons = ", ".join(x.replace("_", " ") for x in d["reasons"][arm])
            status = (reasons or ("Selected" if d["selected"] == arm else
                                  "Within tie window" if arm in d["shortlist"] else "Eligible"))
            rows.append(f'<tr data-rank="{escape(rank)}" data-arm="{escape(arm)}"><th scope="row">{escape(rank)}</th>'
                        f'<td><button class="text-button" type="button" data-rank="{escape(rank)}" data-arm="{escape(arm)}">'
                        f'{escape(arm_name(arm))}</button></td><td>{outcomes(c)}</td><td>{bounds(c["score_bounds"])}</td>'
                        f'<td>{bounds(c["interval"])}</td><td>{pct(h.get("estimate"))}<small>{bounds(h.get("interval"))} interval</small></td>'
                        f'<td>{c["coverage"]["verified"]}/{c["counts"]["N"]}</td><td>{escape(status)}</td></tr>')
    return table("screen-grid", ["Rank", "Setting", "W/L/D/U", "Score", "95% interval", "Human agreement",
                                 "Verified", "Screen status"], rows)


def csv_table(summary, config):
    buf = StringIO(newline="")
    writer = None
    for stage in STAGES:
        for rank in config["ranks"]:
            d = summary["selection"]["decisions"][rank]
            arms = config["arm_order"] if stage == "screen" else [d["confirmation_arm"]]
            for arm in arms:
                c = summary[stage][rank][arm]
                controls = config["arms"][arm] or {}
                human = summary["human"][rank]
                measures = human["overall"].get(arm, {})
                h = measures.get("agreement", {})
                row = {"stage": stage, "rank": rank, "arm": arm,
                       "simulations": controls.get("simulations", 0), "width": controls.get("width") if controls.get("simulations") else None,
                       "depth": controls.get("depth") if controls.get("simulations") else 0,
                       "exploration_points": controls.get("exploration_points") if controls.get("simulations") else None,
                       "margin_points": controls.get("margin_points") if controls.get("simulations") else None,
                       "pairs": c["pairs"], **c["counts"], **c["coverage"], "human_agreement": h.get("estimate"),
                       "human_games": human["games"], "human_positions": human["positions"],
                       "screen_eligible": arm in d["eligible"], "screen_selection": d["selected"] == arm,
                       "diagnostic_fallback": d["fallback"] and arm == d["confirmation_arm"],
                       "screen_exclusions": " | ".join(d["reasons"][arm]),
                       "confirmation_status": summary["verdicts"][rank]["status"] if stage == "confirmation" else "",
                       "confirmed_recommendation": stage == "confirmation" and summary["verdicts"][rank]["recommended"] == arm}
                def add_bounds(prefix, limits):
                    row[prefix + "_low"], row[prefix + "_high"] = limits if limits is not None else (None, None)
                add_bounds("score", c["score_bounds"])
                add_bounds("score_95", c["interval"])
                add_bounds("human_95", h.get("interval"))
                diff = measures.get("paired_difference_vs_greedy", {})
                row["human_minus_greedy"] = diff.get("estimate")
                add_bounds("human_minus_greedy_95", diff.get("interval"))
                changed = measures.get("changed_from_greedy", {})
                row["human_changed_from_greedy"] = changed.get("estimate")
                add_bounds("human_changed_from_greedy_95", changed.get("interval"))
                for label, scope in (("population", "population_development_komi13"), ("unseen", "validation_development_komi13")):
                    cohort = human["cohorts"].get(scope, {})
                    agreement = cohort.get("arms", {}).get(arm, {}).get("agreement", {})
                    row[label + "_games"] = cohort.get("games", 0)
                    row[label + "_positions"] = cohort.get("positions", 0)
                    row[label + "_agreement"] = agreement.get("estimate")
                    add_bounds(label + "_95", agreement.get("interval"))
                for color in ("B", "W"):
                    side = c["by_color"][color]
                    row.update({color + "_" + key: side["counts"][key] for key in ("N", *OUTCOMES)})
                    add_bounds(color + "_score", side["score_bounds"])
                    add_bounds(color + "_95", side["interval"])
                for baseline in ("raw", "greedy"):
                    dif = summary["contrasts"][rank][arm].get(baseline, {}) if stage == "screen" else {}
                    add_bounds("minus_" + baseline, dif.get("gain_bounds"))
                    add_bounds("minus_" + baseline + "_95", dif.get("interval"))
                m = c["measurements"]
                for metric in ("candidate_moves", "policy_calls", "score_queries", "decision_wall_seconds", "decision_cpu_seconds", "capped"):
                    row[metric] = m.get(metric, 0)
                row["changed_top"] = m.get("changed_top", 0) if arm != "raw" else None
                row["mean_decision_wall_seconds"] = row["decision_wall_seconds"] / row["candidate_moves"] if row["candidate_moves"] else None
                if writer is None:
                    writer = csv.DictWriter(buf, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
    return buf.getvalue()


def report_text(rows, summary, config, costs, footer, report):
    counts = Counter(r["verdict"]["status"] for r in rows)
    lines = ["# Same-rank policy search calibration", "",
        f"The frozen human-move network played raw KataGo Human SL at {len(rows)} matching kyu settings. "
        + schedule_note(summary, config) + " "
        f"Fresh evidence supported the 40–60% score target at {counts['supported']} of {len(rows)} settings.", "",
        "| Rank | Setting tested on fresh games | Fresh W/L/D/U | Score bounds | Fresh 95% | Human agreement | Verdict | Nearest other screened setting (score, 95%) |",
        "|---|---|---:|---:|---:|---:|---|---|"]
    for r in rows:
        f, v, other = r["fresh"], r["verdict"], r["alternative"]
        alt = (f'{arm_name(other)} ({bounds(r["alternative_screen"]["score_bounds"])}, {bounds(r["alternative_screen"]["interval"])})'
               if other else "None eligible")
        lines.append(f'| {r["rank"]} | {arm_name(r["arm"])}{" (fallback)" if r["fallback"] else ""} | '
                     f'{outcomes(f)} | {bounds(f["score_bounds"])} | {bounds(f["interval"])} | '
                     f'{pct(r["human"].get("estimate"))} | {VERDICTS[v["status"]]} | {alt} |')
    global_rows, global_note = common_settings(summary, config)
    lines.extend(["", "A supported setting had at least 20 fresh color pairs, complete verified coverage, zero runtime faults, at most 10% unresolved and a 95% interval entirely within 40–60%. "
                  "Use the supported settings for these engine matchups. A below-band or above-band verdict identifies the direction for further calibration. Inconclusive settings need greater precision. "
                  "The diagnostic fallback plays the network’s highest-probability move when no configuration passes screening. "
                  "Alternative settings have screening evidence only. These measurements compare against raw Human SL. Human-rank claims require calibration with human opponents.", "",
                  "## One setting across ranks", "", global_note, "",
                  "Each mean weights every rank equally and uses the farther endpoint of its observed score range from 50%. Eligibility is reported separately. Fresh games only assessed the setting preselected for each rank.", "",
                  "| Setting | Mean worst distance from 50% (pp) | Eligible ranks | Selected ranks | Supported on fresh games |", "|---|---:|---:|---:|---:|"])
    for arm, avg, eligible, selected, supported in global_rows:
        mean = "Unavailable" if avg is None else f"{avg*100:.1f}"
        lines.append(f"| {arm_name(arm)} | {mean} | {eligible} | {selected} | {supported} |")
    lines.extend(["", "## Search budgets per real move", "",
                  "Raw samples from the legal policy. Top move plays its most probable legal action. "
                  "For search, every shortlisted root move gets one simulation. Remaining visits use predicted move probabilities, prior visits and estimated lead. "
                  "The policy plays both sides out to the depth limit, including the root move. Games can end earlier. "
                  "The highest mean root score wins unless a margin keeps the original top move.", "",
                  "| Setting | Simulations | Maximum candidates | Maximum plies | Exploration (points) | Root margin (points) |", "|---|---:|---:|---:|---:|---:|"])
    lines.extend("| " + " | ".join(row) + " |" for row in settings_rows(config))
    lines.extend(["", "## All screening configurations", "",
                  "| Rank | Setting | W/L/D/U | Score bounds | 95% interval | Human agreement | Human 95% | Verified / scheduled |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for rank in config["ranks"]:
        for arm in config["arm_order"]:
            c = summary["screen"][rank][arm]
            h = summary["human"][rank]["overall"].get(arm, {}).get("agreement", {})
            lines.append(f'| {rank} | {arm_name(arm)} | {outcomes(c)} | {bounds(c["score_bounds"])} | {bounds(c["interval"])} | '
                         f'{pct(h.get("estimate"))} | {bounds(h.get("interval"))} | {c["coverage"]["verified"]}/{c["counts"]["N"]} |')
    lines.extend(["", "## How to read the calibration", "",
        "Each screen wave gave every setting at a rank the same pair of seeds and both colors. The score counts wins and half of draws. "
        "The reported range treats every unresolved outcome first as a loss, then as a win. Missing or unverified games remain unresolved. "
        "Intervals resample whole color pairs and apply separately to each comparison. Constant endpoints use the bounded Hoeffding interval.", "",
        "The screen selected settings closest to 50% after accounting for unresolved games. Settings within five percentage points of the smallest worst-case distance were tied. "
        "Recorded human-move agreement broke ties when all tied settings had an estimate. Remaining ties used the frozen cost order. "
        "Whole source games were resampled within each human development cohort. Matching a recorded move measures a separate aspect of imitation.", "",
        "Both simulated colors used our model at the chosen rank and missing clocks. Human SL sampled its own raw policy with its pinned KGS, date, clock and opponent-rank context. "
        "A common opponent would be needed to order learned settings by strength across ranks. "
        "Actual games retained complete rule history and the exact-first endgame judge. A one-visit ordinary KataGo score guided simulated continuations. "
        "This grid trained zero updates. Earlier results and the selected source checkpoint’s training and validation curves appear in the offline review.", "",
        "## Compute and evidence", "", costs, "",
        f"1. For bead `kenggo-0nb.5`, inspect a selected rank’s fresh interval in the [offline review]({href(footer['review'],report)}).",
        f"2. Compare the raw and top-move controls, both colors and human agreement for every setting in the [CSV]({href(footer['csv'],report)}).",
        f"3. Use the game selector to open an original SGF or move record. Check the [saved summary]({href(footer['summary'],report)}), "
        f"[publication pins]({href(footer['index'],report)}) and [final reproducibility manifest]({href(footer['manifest'],report)}) for the inputs and costs.", ""])
    return "\n".join(lines)


def costs_note(stop, costs_ref):
    if costs_ref is not None:
        cost = read(costs_ref)
        as_of = " at " + cost["as_of_utc"] if "as_of_utc" in cost else ""
        return (f"The resource snapshot{as_of} records {cost['cpu_seconds']/3600:.3f} CPU-hours, "
                f"{cost['gpu_seconds']/3600:.3f} GPU-hours and {cost['elapsed_seconds']/3600:.2f} elapsed hours. "
                + cost.get("scope", "") + " The final reproducibility manifest includes subsequent measured work.").strip()
    return (f"At the production stop receipt, the final service invocation had used "
            f"{stop['usage']['cpu_usage_usec']/3_600_000_000:.3f} CPU-hours in its cgroup, including descendants. "
            f"Production recorded {stop['gpu_seconds']/3600:.3f} GPU-hours. The final reproducibility manifest lists measured work outside the service separately.")


def schedule_note(summary, config):
    planned, fresh = (summary["games"][s] for s in STAGES)
    screen_waves, fresh_waves = (max((g["wave"] for g in games), default=0) for games in (planned, fresh))
    return (f"{screen_waves} screening wave{'s' if screen_waves != 1 else ''} scheduled {len(planned):,} games "
            f"across {len(config['arm_order'])} move rules. {fresh_waves} fresh wave{'s' if fresh_waves != 1 else ''} "
            f"scheduled {len(fresh):,} games for the settings chosen at each rank.")


def export(run, summary_path, output, summary_sha256, *, report=None, costs_ref=None, release_manifest=None):
    run, summary_path, output = (Path(p).resolve() for p in (run, summary_path, output))
    compact = output.with_name(output.stem + "-chart.html")
    csv_path = output.with_suffix(".csv")
    report = Path(report).resolve() if report else output.with_suffix(".md")
    index = output.with_suffix(".manifest.json")
    targets = (output, compact, csv_path, report, index)
    if output.suffix != ".html" or len(set(targets)) != len(targets) or any(os.path.lexists(p) for p in targets):
        raise ValueError("Choose unique unused review, chart, CSV, report and index paths")
    summary_ref = {"path": str(summary_path), "sha256": summary_sha256}
    summary = read(summary_ref)
    if (summary["schema"] != "kyu_calibration_results_v1" or path(summary["freeze"]) != run / "freeze.json"
            or path(summary["stop"]) != run / "production-stop.json"):
        raise ValueError("Expected a completed calibration summary belonging to this run")
    freeze, stop, cfg = (read(summary[key]) for key in ("freeze", "stop", "config"))
    if (summary["source"] != freeze["source"] or freeze["config"] != summary["config"]
            or cfg["schema"] != "e4_kyu_calibration_v1" or stop["freeze_sha256"] != summary["freeze"]["sha256"]
            or read(stop["selection"]) != summary["selection"]):
        raise ValueError("The source, configuration or selection differs from the production freeze")
    check_grid(summary, cfg)
    games = check_games(summary, cfg, run, output)
    rows = recommendation_rows(summary, cfg)
    global_rows, global_note = common_settings(summary, cfg)
    global_body = []
    for arm, avg, eligible, selected, supported in global_rows:
        values = (arm_name(arm), "Unavailable" if avg is None else f"{avg*100:.1f}", eligible, selected, supported)
        global_body.append("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>")
    core = {"bundle_id": summary_sha256, "input": summary_ref, "title": "Same-rank kyu calibration",
            "short": "Kyu calibration", "description": "Zero training updates. One target-rank checkpoint played the matching raw Human SL setting at each kyu rank.",
            "notes": ["Search budgets, root margins and controls share screening seed pairs. Fresh games assess one frozen selection per rank."],
            "training": {}, "evaluations": {}}
    learning, trained_id, earlier, trial = summarize_history(cfg, core)
    historical_body = []
    for study, rank, arm, opponent, cell, human in earlier:
        historical_body.append("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in (study, rank, arm, opponent, outcomes(cell),
            bounds(cell["score_bounds"]), bounds(cell["interval"]), pct(human["estimate"]) if human else "Unrecorded")) + "</tr>")
    settings_body = ["<tr>" + "".join(f"<td>{escape(v)}</td>" for v in values) + "</tr>" for values in settings_rows(cfg)]
    pilot_inputs = read(cfg["historical_pilot"])["inputs"]
    checkpoint = {k: pilot_inputs["checkpoint"][k] for k in ("path", "sha256")}
    if file_hash(path(checkpoint)) != checkpoint["sha256"]:
        raise ValueError("The selected checkpoint manifest changed")
    if release_manifest is None:
        version = re.fullmatch(r"review-(v[1-9][0-9]*)", output.stem)
        if not version:
            raise ValueError("Supply a release manifest for a custom publication filename")
        release_manifest = ROOT / "manifests" / f"e4_kyu_calibration_{version[1]}.json"
    release_manifest = Path(release_manifest).resolve()
    links = {"review": output, "chart": compact, "csv": csv_path, "report": report, "index": index,
             "summary": summary_path, "model": path(pilot_inputs["source_model"]), "checkpoint": path(checkpoint),
             "manifest": release_manifest, "config": path(summary["config"])}
    graph = forest(rows)
    status = Counter(r["verdict"]["status"] for r in rows)
    lead = (schedule_note(summary, cfg) + " "
            f'The fresh 95% interval supported the 40–60% target at {status["supported"]} of {len(rows)} ranks.')
    costs = costs_note(stop, costs_ref)
    data = {**core, "ranks": cfg["ranks"], "arms": cfg["arm_order"], "labels": {a: arm_name(a) for a in cfg["arm_order"]},
            "games": games, "source_learning_id": trained_id, "settings": cfg["arms"],
            **{k: summary[k] for k in ("screen", "confirmation", "human", "contrasts", "verdicts", "selection")}}
    template = TEMPLATE.read_text()
    styles = template.split('<style id="calibration-style">', 1)[1].split("</style>", 1)[0]
    compact_html = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
                    'content="width=device-width,initial-scale=1"><title>Fresh same-rank scores</title>'
                    f'<style>{styles}</style></head><body class="compact"><main><h1>Fresh scores against same-rank Human SL</h1>'
                    f'{graph}</main></body></html>')
    replacements = {"LEAD": lead, "FOREST": graph, "HEATMAP": heatmap(summary, cfg),
        "GLOBAL_NOTE": escape(global_note), "GLOBAL": table("global-settings",
            ["Setting", "Mean worst distance (pp)", "Eligible ranks", "Selected ranks", "Supported on fresh games"], global_body),
        "RECOMMENDATIONS": recommendation_table(rows), "ALL_CELLS": screening_table(summary, cfg),
        "SETTINGS": table("settings", ["Setting", "Simulations", "Top candidates", "Plies", "Exploration points", "Margin points"], settings_body),
        "HISTORY": table("history-matches", ["Earlier study", "Our rank", "Setting", "Human SL rank", "W/L/D/U", "Score bounds", "95% interval", "Human agreement"], historical_body),
        "TRAINED": f'{trial["selected_sampler_step"]:,} new updates ({trial["selected_lifetime_updates"]:,} lifetime)',
        "COSTS": escape(costs), "RANKS": str(len(rows)), "CELLS": str(len(cfg["ranks"])*len(cfg["arm_order"])),
        "DATA": json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
        **{key.upper() + "_URL": escape(href(target, output), quote=True) for key, target in links.items()}}
    for key, value in replacements.items():
        template = template.replace("__" + key + "__", value)
    page = insert(template, learning)
    publication = ((output, page), (compact, compact_html), (csv_path, csv_table(summary, cfg)),
                   (report, report_text(rows, summary, cfg, costs, links, report)))
    with ExitStack() as cleanup:
        for target, content in publication:
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=target.parent) as tmp:
                staged = Path(tmp) / target.name
                staged.write_text(content)
                os.link(staged, target)
                cleanup.callback(target.unlink)
        refs = {k: reference(links[k]) for k in ("review", "chart", "csv", "report")}
        save_json(index, {"schema": "kyu_calibration_review_v1", **refs, "summary": summary_ref, "costs": costs_ref,
            "intended_release_manifest": str(release_manifest),
            "freeze": summary["freeze"], "config": summary["config"], "checkpoint": checkpoint, "historical_pilot": cfg["historical_pilot"],
            "history_catalog": learning["catalog"], "historical_reviews": learning["history_sources"],
            "sources": [reference(__file__), reference(TEMPLATE), *source_pins()]})
        cleanup.pop_all()
    return {**refs, "manifest": reference(index)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--release-manifest", type=Path)
    parser.add_argument("--costs", type=Path)
    parser.add_argument("--costs-sha256")
    args = parser.parse_args()
    if bool(args.costs) != bool(args.costs_sha256):
        parser.error("Use --costs and --costs-sha256 together")
    costs = {"path": str(args.costs.resolve()), "sha256": args.costs_sha256} if args.costs else None
    print(json.dumps(export(args.run, args.summary, args.output, args.summary_sha256, report=args.report,
                            costs_ref=costs, release_manifest=args.release_manifest)))
