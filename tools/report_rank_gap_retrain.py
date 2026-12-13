"""Compare two rank-conditioned checkpoints on the frozen light-direct schedule."""

import argparse
import csv
from html import escape
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from kenggo import learning_review
from kenggo.rank_gap_study import SCRATCH
from kenggo.match_statistics import _interval, _resample_means
from kyu_cross_rank_runtime import fingerprint, read
from kyu_joint_schedule import digest, make_slots
from kyu_joint_statistics import CELLS, RANKS, TARGETS, _difference_bounds, _prepare


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("rank_gap_retrain_review.html")
OLD_RELEASE = ROOT / "manifests/e4_light_direct_100_v1.json"
METHOD = "direct_light"
SEED = 2026121201
DRAWS = 20_000
COHORTS = {"population_development_komi13": 25, "validation_development_komi13": 25}
ARMS = ("old", "new")
METRICS = {"sl": "Same rank against Human SL", "self": "Adjacent KengGo settings",
           "balanced": "Equal mean of the two panels", "joint": "Larger panel error (primary)"}
FOCUS = {("sl", "8k"), ("self", "7k-6k"), ("self", "8k-7k"), ("self", "4k-3k"),
         ("self", "3k-2k"), ("self", "2k-1k")}
VERDICTS = {"closer": "The paired interval places the new checkpoint closer to the targets on the primary measure.",
            "farther": "The paired interval places the new checkpoint farther from the targets on the primary measure.",
            "unclear": "The paired interval includes zero. The direction of change in joint calibration is unclear.",
            "quality": "The game verification or outcome coverage falls below the original panel quality criteria.",
            "partial": "The service stopped before all planned games finished. The results include the unplayed slots."}


def ref(path):
    path = Path(path).resolve()
    return {"path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path), "sha256": fingerprint(path)}


def scoped_path(reference):
    return (ROOT / reference["path"]).resolve()


def pinned(reference):
    return read(scoped_path(reference), reference["sha256"])


def same_ref(a, b):
    return a["sha256"] == b["sha256"] and scoped_path(a) == scoped_path(b)


def artifact(records, name):
    matches = [r for r in records if Path(r["path"]).name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one published {name}")
    return matches[0]


def receipts(slots, summary):
    rows = summary["rows"]
    ids = [s["id"] for s in slots]
    if ([r["id"] for r in rows] != ids or len(set(ids)) != len(ids) or summary["scheduled"] != len(rows)
            or any(type(r["verified"]) is not bool or (not r["verified"] and r["outcome"] != "U") for r in rows)
            or summary["verified_games"] != sum(r["verified"] for r in rows)):
        raise ValueError("Verification must cover each original ordered slot once and retain unverified slots as U")
    return {r["id"]: r for r in rows}


def linear_interval(point, draws, pairs, groups, limits):
    constant = np.logical_and.reduce([np.all(pairs[g] == pairs[g[0]], axis=0) for g in groups])
    result = _interval(point, draws, constant, weight_squares=1 / len(pairs), width=limits[1] - limits[0],
                       alpha=.05, limits=limits)
    return {"bounds": point.tolist(), "interval95": result["interval"], "methods": result["interval_methods"]}


def nonlinear_interval(point, draws, limits, *, constant_input=False):
    bounds = np.quantile(draws, [.025, .975], axis=0).diagonal().copy()
    constant = (np.ptp(draws, axis=0) < 1e-12) | constant_input
    bounds = np.where(constant, limits, bounds)
    bounds = np.array([min(bounds[0], point[0]), max(bounds[1], point[1])])
    return {"bounds": point.tolist(), "interval95": bounds.tolist(), "methods": [
        "logical_bound" if flag else "paired_block_bootstrap" for flag in constant]}


def errors(scores):
    lo, hi = scores[..., 0], scores[..., 1]
    return np.stack((np.maximum(0., np.maximum(lo - TARGETS, TARGETS - hi)),
                     np.maximum(abs(lo - TARGETS), abs(hi - TARGETS))), axis=-1)


def aggregates(cell_errors):
    sl = cell_errors[..., :len(RANKS), :].mean(axis=-2)
    adjacent = cell_errors[..., len(RANKS):, :].mean(axis=-2)
    return np.stack((sl, adjacent, (sl + adjacent) / 2, np.maximum(sl, adjacent)), axis=-2)


def compare(slots, old, new, *, draws=DRAWS):
    """Use the same random block indices for both checkpoints and all 23 matchups."""
    if type(draws) is not int or draws < 2:
        raise ValueError("At least two pair resamples are required")
    stages = [_prepare(slots, receipts(slots, summary), (METHOD,)) for summary in (old, new)]
    blocks = stages[0].blocks
    groups = {}
    for index, (cohort, _) in enumerate(blocks.values()):
        groups.setdefault(cohort, []).append(index)
    groups = {name: groups[name] for name in sorted(groups)}
    pairs = np.concatenate([s.values for s in stages], axis=1)
    points = pairs.mean(axis=0)
    rng = np.random.default_rng(SEED)
    sampled = sum((len(g) / len(pairs)) * _resample_means(pairs[g], rng, draws) for g in groups.values())
    old_new_errors, error_draws = errors(points), errors(sampled)
    changes = _difference_bounds(points[1], points[0])
    change_draws = _difference_bounds(sampled[:, 1], sampled[:, 0])
    pair_changes = _difference_bounds(pairs[:, 1], pairs[:, 0])
    improvement = _difference_bounds(old_new_errors[0], old_new_errors[1])
    improvement_draws = _difference_bounds(error_draws[:, 0], error_draws[:, 1])
    # A varying arm can otherwise hide a constant score endpoint in a nonlinear difference.
    constant = np.logical_and.reduce([np.all(pairs[g] == pairs[g[0]], axis=0) for g in groups.values()]).any(axis=-1)
    cells = []
    for i, (panel, edge) in enumerate(CELLS):
        target = float(TARGETS[i])
        radius = max(target, 1 - target)
        row = {"panel": panel, "edge": edge, "target": target, "focus": (panel, edge) in FOCUS, "pairs": len(blocks)}
        for arm_index, arm in enumerate(ARMS):
            source = stages[arm_index].cells[i]
            row[arm] = {"counts": source["counts"], "by_color": source["by_color"],
                        "unresolved_reasons": source["unresolved_reasons"], "error_bounds": source["distance_bounds"],
                        "score": linear_interval(points[arm_index, i], sampled[:, arm_index, i], pairs[:, arm_index, i],
                                                 groups.values(), (0., 1.))}
        row["score_change"] = linear_interval(changes[i], change_draws[:, i], pair_changes[:, i],
                                              groups.values(), (-1., 1.))
        row["improvement"] = nonlinear_interval(improvement[i], improvement_draws[:, i], (-radius, radius),
                                                constant_input=constant[:, i].any())
        cells.append(row)

    old_new = aggregates(old_new_errors)
    aggregate_draws = aggregates(error_draws)
    point_change = _difference_bounds(old_new[0], old_new[1])
    gain_draws = _difference_bounds(aggregate_draws[:, 0], aggregate_draws[:, 1])
    # Each metric's logical maximum follows from its own cell targets.
    logical_max = aggregates(np.maximum(TARGETS, 1 - TARGETS)[:, None])[:, 0]
    overall = {}
    panel_slices = [slice(None, len(RANKS)), slice(len(RANKS), None), slice(None), slice(None)]
    for i, (name, selection) in enumerate(zip(METRICS, panel_slices, strict=True)):
        maximum = float(logical_max[i])
        overall[name] = {arm: nonlinear_interval(old_new[j, i], aggregate_draws[:, j, i], (0., maximum),
                                                  constant_input=constant[j, selection].any())
                         for j, arm in enumerate(ARMS)}
        overall[name]["improvement"] = nonlinear_interval(point_change[i], gain_draws[:, i], (-maximum, maximum),
                                                          constant_input=constant[:, selection].any())
    coverage = {arm: {k: sum(c[arm]["counts"][k] for c in cells) for k in ("N", "verified", "W", "L", "D", "U")}
                for arm in ARMS}
    quality = {key: stage.summaries[METHOD]["quality_failures"] for key, stage in zip(ARMS, stages, strict=True)}
    lo, hi = overall["joint"]["improvement"]["interval95"]
    point_lo, point_hi = overall["joint"]["improvement"]["bounds"]
    direction = "closer" if min(lo, point_lo) > 0 else "farther" if max(hi, point_hi) < 0 else "unclear"
    return {"schema": "rank_gap_retrain_comparison_v1", "units": "fractions of one scheduled point",
            "score_change": "new minus old", "improvement": "old absolute target error minus new", "bootstrap_seed": SEED, "bootstrap_draws": draws,
            "cohort_pairs": {k: len(v) for k, v in groups.items()}, "coverage": coverage,
            "quality_failures": quality, "verdict": "quality" if any(quality.values()) else direction,
            "cells": cells, "overall": overall}


def load_study(run):
    release = read(OLD_RELEASE)
    old_summary = release["summary"]
    old_freeze = artifact(release["service_evidence"], "freeze.json")
    old_schedule = artifact(release["service_evidence"], "schedule-v1.json")
    old_page = artifact(release["publication"], "review-v1.html")
    old, schedule = pinned(old_summary), pinned(old_schedule)
    slots = make_slots(pinned(old_freeze), "confirm", [METHOD], 50, offset=4)
    design = pinned(release["input_manifest"])
    selected_ref = ref(run / "training/selected.json")
    selected = pinned(selected_ref)
    verified_ref, freeze_ref = ref(run / "matches/verified.json"), ref(run / "matches/freeze.json")
    new = pinned(verified_ref)
    new_freeze = pinned(freeze_ref)
    inputs = {"old_summary": old_summary, "old_schedule": old_schedule, "old_freeze": old_freeze,
              "selected": selected_ref, "checkpoint": selected["checkpoint"]}
    if (old["schema"] != "light_direct_100_summary_v1" or old["method"] != METHOD
            or new["schema"] != "rank_gap_retrain_verified_v1" or new["freeze_sha256"] != freeze_ref["sha256"]
            or any(not same_ref(new[k], v) for k, v in inputs.items())
            or any(not same_ref(new_freeze[k], v) for k, v in inputs.items())
            or new_freeze["slots_sha256"] != new["slots_sha256"] or new_freeze["method"] != METHOD or new["method"] != METHOD
            or old["inputs_sha256"] != release["input_manifest"]["sha256"] or old["schedule_sha256"] != old_schedule["sha256"]
            or new["slots_sha256"] != digest(slots) or new["slots_sha256"] != design["schedule"]["slots_sha256"]
            or schedule["slots"] != [s["id"] for s in slots] or old["scheduled"] != 2300 or new["scheduled"] != 2300
            or selected["checkpoint"]["sha256"] == design["checkpoint"]["sha256"]):
        raise ValueError("Old and new evidence must identify the original schedule and the distinct selected checkpoint")
    checkpoint = pinned(selected["checkpoint"])
    state_path = scoped_path(selected["checkpoint"]).with_name("state.pt")
    if (checkpoint["file"] != "state.pt" or fingerprint(state_path) != checkpoint["sha256"]
            or new_freeze["state_sha256"] != checkpoint["sha256"]
            or new["weights_sha256"] != new_freeze["weights_sha256"]):
        raise ValueError("Played weights or saved binary checkpoint differ from the selected training state")
    summary = compare(slots, old, new)
    if summary["cohort_pairs"] != COHORTS or any(
            (c["panel"], c["edge"], c["target"], c["old"]["counts"]) != (o["panel"], o["edge"], o["target"], o["counts"])
            or not np.allclose(c["old"]["score"]["bounds"], o["score_bounds"], rtol=0, atol=1e-12)
            for c, o in zip(summary["cells"], old["analysis"]["cells"], strict=True)):
        raise ValueError("Reconstructed old results differ from the original 100-game cells")
    summary["attempted"] = new["attempted"]
    summary["stop_reason"] = new["stop_reason"]
    if new["attempted"] < new["verified_games"] or new["attempted"] > len(slots):
        raise ValueError("Attempt count must cover all verified slots on the original schedule")
    if new["attempted"] != len(slots) or new["stop_reason"] != "schedule_finished":
        summary["verdict"] = "partial"
    inputs.update(old_release=ref(OLD_RELEASE), old_design=release["input_manifest"], old_checkpoint=design["checkpoint"],
                  previous_review=old_page, new_verified=verified_ref, new_freeze=freeze_ref)
    return summary, slots, old, new, selected, inputs


def previous_learning(inputs):
    source = inputs["previous_review"]
    path = scoped_path(source)
    if path.stat().st_size > learning_review.MAX_BYTES or fingerprint(path) != source["sha256"]:
        raise ValueError("Historical learning page differs from the previous publication")
    marker = '<script id="learning-data" type="application/json">'
    page = path.read_text()
    if page.count(marker) != 1:
        raise ValueError("Expected one shared learning record in the old publication")
    history = json.loads(page.split(marker, 1)[1].split('</script>', 1)[0])
    old = [series for r in history["runs"] for series in r["training"].values()
           if (series.get("checkpoint") or {}).get("sha256") == inputs["old_checkpoint"]["sha256"]]
    if len(old) != 1 or old[0]["selected_round"] != 12 or old[0]["selected_step"] != 93_756:
        raise ValueError("Original match checkpoint must identify the old training curve at interval 12")
    for r in history["runs"]:
        r["current"] = False
    history["history_sources"].append(source)
    return history, old[0]


def training_evidence(selected, inputs):
    history, old = previous_learning(inputs)
    additions = pinned(selected["additions"])
    rows = additions["total_rows"]
    scratch = selected.get("initialization") == "seeded_random"
    expanded_control = inputs.get("control") == "warm"
    expected_control_rows = rows if expanded_control else additions["base_rows"]
    title = "From-scratch KGS" if scratch else "Expanded KGS"
    if (selected["interval"] != 12 or len(selected["intervals"]) != 13 or rows != 4_017_837
            or expected_control_rows != old["rows"] or len(additions["games"]) != 87 or additions["added_rows"] != 17_840):
        raise ValueError("The selected run must cover the prescribed 12 intervals and all 87 new training games")
    records = [pinned(r) for r in selected["intervals"]]
    blocks, checkpoints = [], []
    for i, r in enumerate(records):
        if r["interval"] != i or r["updates"] != 7_813 * i or r["lifetime_updates"] != (0 if scratch else 156_252) + r["updates"]:
            raise ValueError("Training curve cursors differ from the matched original fit")
        checkpoints.append({"round": i, "sampler_step": r["updates"], "lifetime_updates": r["lifetime_updates"],
                            "training_monitor": r["training_monitor"], "validation": r["validation"]})
        online = r["online_training"]
        if i == 0:
            if online is not None:
                raise ValueError("Interval zero must be the untrained starting measurement")
            continue
        if online["updates"] != 7_813 or online["presented_examples"] != 7_813 * 128:
            raise ValueError("Training curve lacks the original number of minibatch presentations")
        blocks.append({"epoch": i, "next_step": r["updates"], **{k: online[k] for k in (
            "updates", "presented_examples", "policy_count", "value_count", "policy_loss", "value_loss")}})
    last = records[-1]
    if (not same_ref(last["checkpoint"], selected["checkpoint"]) or last["updates"] != selected["updates"]
            or last["lifetime_updates"] != selected["lifetime_updates"]):
        raise ValueError("Match and training reports must refer to the fixed interval-12 checkpoint")
    series = {"training_rows": rows, "completed_updates": last["updates"], "status": "completed", "epoch_metrics": blocks,
              "presented_examples": sum(b["presented_examples"] for b in blocks), "validation_metrics": checkpoints,
              "training_window": "interval", "selected_sampler_step": last["updates"], "selected_round": 12,
              "selected_lifetime_updates": last["lifetime_updates"], "final_checkpoint": selected["checkpoint"]}
    description = ("The model started at zero updates with random weights and a fresh optimizer. It used "
                   "93,756 updates on 4,017,837 positions from 18,213 games. The earlier checkpoints had "
                   "156,252 more lifetime updates.") if scratch else (
                   "One target-rank model trained on 4,017,837 positions from 18,213 games. Both checkpoints "
                   "used the same starting weights and 93,756 updates. The new pool includes 87 further games.")
    current = learning_review.normalize(
        {"bundle_id": inputs["selected"]["sha256"], "training": {title: series}, "evaluations": {}},
        {"title": title + " fit and matched game replay", "short": title, "source": inputs["selected"],
         "description": description,
         "notes": ["The 52-game training monitor and the separate 577-game validation set use the same positions and "
                   "masks as the old run. Interval 12 was fixed in advance. This run measured no additional final prediction set.",
                   "Rank and clock masks apply during fitting. Value predictions use recorded outcome masks and have zero "
                   "weight in training. Scores against engines measure a separate outcome."]})
    current["current"] = True
    history["runs"].append(current)
    matched = {}
    old_selected = next(c for c in old["checkpoints"] if c["step"] == old["selected_step"])
    new_selected = current["training"][title]["checkpoints"][-1]
    for key in ("training_monitor", "validation"):
        before, after = old_selected[key], new_selected[key]
        if any(before[k] != after[k] for k in ("diagnostic_sha256", "aggregate_ranks", "weighting", "rows", "policy_count",
                                              "value_count", "evaluated_rows", "excluded_rank_rows")):
            raise ValueError("Both checkpoints require the same fixed diagnostic samples, rank weights and masks")
        matched[key] = {"old": before, "new": after}
    return history, {"initialization": "seeded_random" if scratch else "warm_start", "base_rows": additions["base_rows"], "added_rows": additions["added_rows"], "total_rows": rows,
                     "added_games": len(additions["games"]), "updates": last["updates"], "presentations": series["presented_examples"],
                     "added_presentations": sum(r["online_training"]["added_rows"] for r in records[1:]), "matched": matched}


def service_costs(path, phase, started_ref):
    reference = ref(path)
    data = pinned(reference)
    started = pinned(started_ref)
    names = ("cpu_seconds", "elapsed_seconds", "gpu_reservation_seconds")
    if (data["schema"] != "rank_gap_retrain_service_costs_v1" or data["phase"] != phase
            or data["invocation_id"] != started["systemd"]["InvocationID"] or data["boot_id"] != started["boot_id"]
            or data["unit"] != started["systemd"]["Id"] or (phase == "training" and data["exit_status"] != 0)
            or any(type(data[k]) not in (int, float) or not np.isfinite(data[k]) or data[k] < 0 for k in names)):
        raise ValueError(f"Expected settled accounting for the original {phase} service")
    return reference, {k: data[k] for k in (*names, "unit", "invocation_id", "exit_status", "result")}


def percent(number):
    return f"{number * 100:.1f}".rstrip("0").rstrip(".") + "%"


def span(bounds, *, points=False):
    def fmt(n):
        if not points:
            return percent(n)
        result = f"{n * 100:.1f}".rstrip("0").rstrip(".")
        return "0" if result == "-0" else result
    low, high = map(fmt, bounds)
    return (low if low == high else f"{low} to {high}") + (" pp" if points else "")


def matchup(row):
    if row["panel"] == "sl":
        return "Human SL " + row["edge"]
    weak, strong = row["edge"].split("-")
    return f"{strong} vs {weak}"


def counts_text(row):
    return "/".join(str(row["counts"][k]) for k in ("W", "L", "D", "U"))


def wide_cells(cells):
    for c in cells:
        row = {k: c[k] for k in ("panel", "edge", "target", "focus", "pairs")}
        measures = {"score_change": c["score_change"], "improvement": c["improvement"]}
        for arm in ARMS:
            data = c[arm]
            row.update({f"{arm}_{k}": v for k, v in data["counts"].items()})
            row.update({f"{arm}_{color}_{k}": v for color, group in data["by_color"].items() for k, v in group.items()})
            row[f"{arm}_unresolved_reasons"] = json.dumps(data["unresolved_reasons"], sort_keys=True)
            row[f"{arm}_error_low"], row[f"{arm}_error_high"] = data["error_bounds"]
            measures[f"{arm}_score"] = data["score"]
        for name, value in measures.items():
            for pair, suffix in (("bounds", ""), ("interval95", "_95")):
                row[name + suffix + "_low"], row[name + suffix + "_high"] = value[pair]
            row[name + "_interval_methods"] = ",".join(value["methods"])
        yield row


def paired_games(slots, old, new):
    for slot, before, after in zip(slots, old["rows"], new["rows"], strict=True):
        row = {k: slot[k] for k in ("id", "panel", "edge", "opening", "cohort", "block_sha256", "opening_sha256",
                                    "stronger_color")}
        row.update(black_seed=slot["seeds"]["B"], white_seed=slot["seeds"]["W"])
        for arm, game in zip(ARMS, (before, after), strict=True):
            row.update({f"{arm}_{k}": game.get(k) for k in ("outcome", "verified", "reason", "plies", "receipt_sha256", "sgf_sha256")})
        yield row


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def overall_rows(summary):
    for key in ("joint", "sl", "self", "balanced"):
        result = summary["overall"][key]
        yield [METRICS[key], *(span(result[a]["bounds"], points=True) for a in ARMS),
               span(result["improvement"]["bounds"], points=True), span(result["improvement"]["interval95"], points=True)]


def training_rows(data):
    for name, label in (("training_monitor", "Training monitor"), ("validation", "Held-out validation")):
        pair = data["matched"][name]
        for key, metric in (("nll", "Move loss"), ("top1", "Move agreement"), ("value_mse", "Outcome MSE")):
            before, after = pair["old"][key], pair["new"][key]
            if key == "top1":
                values = [percent(before), percent(after), span([after - before] * 2, points=True)]
            else:
                values = [f"{before:.4f}", f"{after:.4f}", f"{after - before:+.4f}"]
            yield [label, metric, *values]


AGG_HEADERS = ["Measure", "Old error", "New error", "Improvement", "Paired 95% interval"]
TRAIN_HEADERS = ["Fixed sample", "Metric", "Old", "New", "New minus old"]
PROTOCOL = (
    "A win earns one point and a draw earns half. Each score range counts unresolved games as losses and then as wins. "
    "All 100 scheduled games per matchup stay in the denominator. Against same-rank KataGo Human SL the target is 50% "
    "for KengGo from an empty board. In adjacent self-play, the score is for the stronger-labelled KengGo setting "
    "from the original eight-ply opening. Each pair has its own European Go Federation rating target.")
UNCERTAINTY = (
    "Each panel gives its matchups equal weight. The primary error is the larger of their mean absolute errors. "
    "Positive improvement means the new score moved closer to target. Each of 20,000 draws uses 25 whole color pairs "
    "from each development cohort, with replacement, shared across both checkpoints and all matchups. The analysis "
    "recomputes both endpoints and target errors within each draw. The 95% interval uses the 2.5th percentile of "
    "the lower changes and the 97.5th percentile of the upper changes. Error intervals also enclose the observed "
    "error bounds. A constant score or score-change endpoint "
    "uses a Hoeffding bound. A constant score input or nonlinear endpoint uses its logical range for the affected "
    "error interval. Matchup and secondary panel intervals are pointwise.")
LIMIT = ("This comparison covers two checkpoints from one training seed on previously examined engine matchups. "
         "The expanded pool changed minibatch order. The experiment cannot isolate the effect of the 87 games, "
         "establish a gain across training seeds, or assign a human playing rank.")


def findings(summary):
    overall = summary["overall"]["joint"]
    old, new = [summary["coverage"][a] for a in ARMS]
    label = summary.get("arm_description", "")
    return [label + f"The larger panel error went from {span(overall['old']['bounds'], points=True)} to "
            f"{span(overall['new']['bounds'], points=True)}. Its paired 95% improvement interval is "
            f"{span(overall['improvement']['interval95'], points=True)}. {VERDICTS[summary['verdict']]}",
            f"Of {new['N']:,} games per checkpoint, {old['U']} old and {new['U']} new outcomes were unresolved. "
            f"This includes {old['N'] - old['verified']} old and {new['N'] - new['verified']} new slots whose "
            f"results could not be verified. The new run attempted {summary['attempted']:,} slots."]


def training_note(data):
    opening = ("The new model began with seeded random weights and empty AdamW state. "
               "Both fits used the same learning rates for these 93,756 updates. The earlier model had "
               "156,252 prior updates.") if data.get("initialization") == "seeded_random" else (
               "Both models used 93,756 updates from the same interval-zero weights, with the same learning rates.")
    return (opening + " "
            f"The expanded pool contains {data['total_rows']:,} positions from 18,213 games, including {data['added_rows']:,} "
            f"additional positions. The learner saw new positions {data['added_presentations']:,} times in "
            f"{data['presentations']:,} total presentations. The 40 additional 8k development games were held out. "
            "The 52-game training monitor and the separate 577-game validation sample use equal rank weights from "
            "12k through 1d, with equal game sides per rank and equal valid moves per side. Value MSE excludes masked "
            "outcomes. Lower move loss and higher agreement mean closer prediction of recorded human moves. "
            "The outcome head had zero weight in fitting.")


def cost_note(costs):
    return " ".join(f"The {phase} service used {costs[phase]['cpu_seconds'] / 3600:.3f} CPU-hours and reserved "
                    f"one GPU for {costs[phase]['gpu_reservation_seconds'] / 3600:.3f} elapsed hours."
                    for phase in ("training", "matches")) + (
        " GPU hours measure the whole service reservation. Publication and separate verification work have their own costs.")


def markdown_table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def html_table(headers, rows):
    return ('<div class="table-scroll"><table><thead><tr>' + ''.join(f'<th scope="col">{escape(h)}</th>' for h in headers)
            + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{escape(v)}</td>' for v in row) + '</tr>' for row in rows)
            + '</tbody></table></div>')


def detail_rows(cells):
    for c in cells:
        yield [matchup(c), percent(c["target"]), counts_text(c["old"]), counts_text(c["new"]),
               *(span(c[a]["score"]["bounds"]) for a in ARMS), *(span(c[a]["error_bounds"], points=True) for a in ARMS),
               *(span(c[k][quantity], points=True) for k in ("score_change", "improvement") for quantity in ("bounds", "interval95"))]


CELL_HEADERS = ["Matchup", "Target", "Old W/L/D/U", "New W/L/D/U", "Old score", "New score", "Old error", "New error", "Score change",
                "Change 95%", "Error improvement", "Improvement 95%"]


def markdown(summary):
    focus = [c for c in summary["cells"] if c["focus"]]
    return "\n\n".join(["# Expanded KGS training and matched light-direct games", *findings(summary),
        "## Distance from the two game targets", markdown_table(AGG_HEADERS, overall_rows(summary)),
        "Errors and changes are in percentage points (pp). Improvement is old error minus new error. "
        "Score change is new score minus old score.", "## Matchups identified before replay",
        markdown_table(CELL_HEADERS, detail_rows(focus)), "## All 23 matchups", markdown_table(CELL_HEADERS, detail_rows(summary["cells"])),
        PROTOCOL, UNCERTAINTY, summary.get("limitations", LIMIT), "## Prediction on the same human moves", training_note(summary["training"]),
        markdown_table(TRAIN_HEADERS, training_rows(summary["training"])), "## Resource use", cost_note(summary["costs"]),
        "[Offline review and learning curves](review.html) · [Matchup data](cells.csv) · [All paired games](games.csv) · "
        "[Reproducibility manifest](manifest.json)"]) + "\n"


def chart(cells):
    panels = []
    for panel in ("sl", "self"):
        rows = []
        for c in (r for r in cells if r["panel"] == panel):
            bars, details = [], []
            for a in ARMS:
                d = c[a]
                low, high = (100 * v for v in d["score"]["bounds"])
                left, right = (100 * v for v in d["score"]["interval95"])
                bars.append(f'<div class="bar-line {a}"><span>{a.title()}</span><div class="track" aria-hidden="true">'
                            f'<i class="fill" style="width:{low:.6f}%"></i>'
                            f'<i class="unknown" style="left:{low:.6f}%;width:{high-low:.6f}%"></i>'
                            f'<i class="ci" style="left:{left:.6f}%;width:{right-left:.6f}%"></i>'
                            f'<i class="target" style="left:{100*c["target"]:.6f}%"></i></div>'
                            f'<span class="value">{span(d["score"]["bounds"])}</span></div>')
                details.append([a.title(), counts_text(d), span(d["score"]["interval95"]), span(d["error_bounds"], points=True)])
            rows.append(f'<article class="match" data-focus="{str(c["focus"]).lower()}"><h4>{matchup(c)}'
                        f'<small>Target {percent(c["target"])}</small></h4>' + ''.join(bars)
                        + '<details><summary>Counts and paired change</summary>'
                        + html_table(["Model", "W/L/D/U", "Score 95%", "Target error"], details)
                        + html_table(["Measure", "Observed bounds", "Paired 95% interval"], [
                            [label, span(c[key]["bounds"], points=True), span(c[key]["interval95"], points=True)]
                            for key, label in (("score_change", "Score change"), ("improvement", "Error improvement"))])
                        + '</details></article>')
        panels.append(f'<section class="panel" data-panel="{panel}"><h3>{METRICS[panel]}</h3>' + ''.join(rows) + '</section>')
    return ''.join(panels)


def render(summary, learning):
    fragment = learning_review.insert("<main></main>", learning).removesuffix("\n<main></main>")
    replacements = {"FINDING": escape(findings(summary)[0]), "OUTCOMES": escape(findings(summary)[1]),
                    "OVERALL": html_table(AGG_HEADERS, overall_rows(summary)), "CHART": chart(summary["cells"]),
                    "PROTOCOL": escape(PROTOCOL), "UNCERTAINTY": escape(UNCERTAINTY), "LIMIT": escape(summary.get("limitations", LIMIT)),
                    "TRAINING": escape(training_note(summary["training"])),
                    "METRICS": html_table(TRAIN_HEADERS, training_rows(summary["training"])),
                    "COSTS": escape(cost_note(summary["costs"])), "LEARNING": fragment,
                    "CURRENT_RUN": json.dumps(learning["runs"][-1]["id"])}
    page = TEMPLATE.read_text()
    for name, value in replacements.items():
        marker = "__" + name + "__"
        if page.count(marker) != 1:
            raise ValueError(f"Expected one {marker} in the review template")
        page = page.replace(marker, value)
    return page


def publish(run, *, output=None, match_costs=None, training_costs=None):
    run = Path(run).resolve()
    output = (output or run / "publication/review-v1").resolve()
    if run.name == SCRATCH.name:
        raise ValueError("Use report_rank_gap_scratch.py for both scratch comparisons")
    if output.exists():
        raise FileExistsError(output)
    return publish_comparison(run, output, load_study(run), match_costs=match_costs, training_costs=training_costs)


def publish_comparison(run, output, evidence, *, match_costs=None, training_costs=None):
    if output.exists():
        raise FileExistsError(f"The publication path already exists: {output}")
    summary, slots, old, new, selected, inputs = evidence
    learning, summary["training"] = training_evidence(selected, inputs)
    summary["costs"] = {}
    for phase, path in (("training", training_costs), ("matches", match_costs)):
        started = ref(run / "operations" / f"started-{phase}.json")
        inputs[phase + "_start"] = started
        inputs[phase + "_service"], summary["costs"][phase] = service_costs(path or run / phase / "service-costs.json", phase, started)
    if new["service_costs_sha256"] != inputs["matches_service"]["sha256"]:
        raise ValueError("Match accounting differs from the costs bound to the independent verification")
    if summary["costs"]["matches"]["exit_status"] != 0:
        summary["verdict"] = "partial"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".paired-export-") as temp:
        stage = Path(temp) / "review"
        stage.mkdir()
        write_csv(stage / "cells.csv", wide_cells(summary["cells"]))
        write_csv(stage / "games.csv", paired_games(slots, old, new))
        (stage / "review.html").write_text(render(summary, learning))
        (stage / "report.md").write_text(markdown(summary))
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        scratch = selected.get("initialization") == "seeded_random"
        plan = "plan/e2_rank_gap_scratch_v1.md" if scratch else "plan/e2_rank_gap_retrain_v1.md"
        reporter = "tools/report_rank_gap_scratch.py" if scratch else "tools/report_rank_gap_retrain.py"
        manifest = {"schema": "rank_gap_retrain_publication_v1", "bead": "kenggo-ydo.25" if scratch else "kenggo-ydo.24",
                    "inputs": inputs,
                    "source": [ref(p) for p in (Path(__file__), TEMPLATE, ROOT / "tools/kyu_cross_rank_runtime.py", ROOT / plan,
                              ROOT / "tools/kyu_joint_schedule.py", ROOT / "tools/kyu_joint_statistics.py",
                              ROOT / "tools/kyu_cross_rank_statistics.py", ROOT / "src/kenggo/match_statistics.py")]
                              + learning_review.source_pins() + ([ref(ROOT / reporter)] if scratch else []),
                    "artifacts": [{"path": p.name, "sha256": fingerprint(p)} for p in sorted(stage.iterdir())],
                    "reproduce": f"Use the run directory as the positional argument to {reporter}. "
                                 "Pass --output with an unused directory to preserve this export."}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    return ref(output / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Unused output directory. Defaults to RUN/publication/review-v1.")
    parser.add_argument("--match-costs", type=Path, help="Settled match service costs. Defaults to RUN/matches/service-costs.json.")
    parser.add_argument("--training-costs", type=Path, help="Settled training service costs. Defaults to RUN/training/service-costs.json.")
    print(json.dumps(publish(**vars(parser.parse_args())), indent=2))
