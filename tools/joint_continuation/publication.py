"""Publish the two-panel continuation and its receipt-level provenance in a new local review."""

import argparse
from hashlib import sha256
from html import escape
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import review_kyu_joint as review
from joint_continuation.finish import PARENT_SUMMARY
from kyu_cross_rank_runtime import read
from kyu_joint_evidence import slots_for


GROUP_NAMES = {"original_probe": "Original technical probes", "original_screen_attempts": "Original screen attempts",
               "remaining_screen": "Previously unstarted screen games", "fresh_confirmation": "Fresh confirmation"}
GAME_COLUMNS = ("id stage method panel edge opening cohort stronger_color source outcome verified reason "
                "receipt receipt_sha256 sgf sgf_sha256").split()
VERSIONED = ("review", "chart", "report", "cells", "methods", "comparisons", "manifest")
FOCUS_COLUMNS = ("Move rule", "Comparison", "Matchup", "W/L/D/U", "Score range", "Pointwise 95%", "Target", "Readout")


def fresh_readout(data, stage_name="confirm"):
    stage = data["stages"].get(stage_name)
    if not stage:
        return ["No independent confirmation schedule was admitted."], []
    notes, focused = [], []
    for name in stage["methods"]:
        cells = [r for r in stage["cells"] if r["method"] == name]
        within = [r["edge"] for r in cells if r["panel"] == "sl" and review.score_readout(r) == "95% interval inside 40–60%"]
        above = [review.label(r) for r in cells if r["panel"] == "self" and r["score_interval_95"][0] > .5]
        below = [review.label(r) for r in cells if r["panel"] == "self" and r["score_interval_95"][1] < .5]
        panels = stage["methods"][name]["panels"]
        notes.append(f'{review.method(name)} recorded {review.numbers(panels["sl"]["counts"])} W/L/D/U against Human SL and '
                     f'{review.numbers(panels["self"]["counts"])} in adjacent self-play. '
                     f'{len(within)} of 12 Human SL rank intervals lay within 40–60%. '
                     f'{len(above)} of 11 adjacent intervals lay above even and {len(below)} below even.')
        for row in cells:
            if row["edge"] in ("3k", "2k", "1k", "3k-2k", "2k-1k"):
                focused.append((review.method(name), review.PANEL[row["panel"]], review.label(row), review.numbers(row["counts"]),
                                review.span(row["score_bounds"]), review.span(row["score_interval_95"]),
                                review.pct(row["target"]), review.score_readout(row)))
    return notes, focused


def verification_tables(summary, group_names=GROUP_NAMES):
    groups = summary["continuation"]["groups"]
    fields = ("slots", "attempted", "completed_receipts", "verified")
    totals = tuple(sum(g[f] for g in groups.values()) for f in fields)
    previous = tuple(summary["verification"][k + "_with_probe"] for k in ("admitted", *fields[1:]))
    if (set(groups) != set(group_names) or totals != previous or tuple(sorted(totals, reverse=True)) != totals
            or totals[0] != len(summary["original_games"])):
        raise ValueError("Published verification totals disagree with the original and continuation groups")
    table = []
    for key in group_names:
        g = groups[key]
        if (sum(g["outcomes"].values()) != g["slots"] or any(
                g["outcomes"][k] != sum(g["by_color"][c][k] for c in ("B", "W")) for k in review.OUTCOMES)):
            raise ValueError("An outcome group disagrees with its scheduled slots or colors")
        table.append((group_names[key], *(str(g[f]) for f in fields), review.numbers(g["outcomes"]),
                      review.numbers(g["by_color"]["B"]), review.numbers(g["by_color"]["W"])))
    return table


def check_costs(parent, run, summary, path, pin):
    costs, ref = review.read_costs(run, summary, path, pin)
    provenance = summary["continuation"]
    if (costs["schema"] != "kyu_joint_continuation_costs_v1"
            or costs["production"]["sha256"] != provenance["continuation_settlement"]["sha256"]
            or costs["production"]["invocation"] != provenance["continuation_invocation"]):
        raise ValueError("Combined resource snapshot differs from the continued production service")
    old = costs["original"]
    source = read(parent / old["path"], old["sha256"])
    if (source["production"]["sha256"] != provenance["parent_stop"]["accounting"]["sha256"]
            or source["freeze_sha256"] != pin
            or any(source[k] != old[k] for k in ("cpu_seconds", "gpu_reserved_seconds"))):
        raise ValueError("Historical contribution differs from the original resource receipt")
    cpu, gpu = old["cpu_seconds"], old["gpu_reserved_seconds"]
    invocations = {provenance["parent_stop"]["invocation"]}
    from joint_continuation.runtime import FAILED_ACCOUNT, FAILED_ACCOUNT_PIN
    failed = costs["failed_startup"]
    if failed["path"] != FAILED_ACCOUNT or failed["sha256"] != FAILED_ACCOUNT_PIN:
        raise ValueError("The pre-game startup is missing its pinned service receipt")
    for item in [failed, costs["production"], *costs["operations"]]:
        receipt = read(run / item["path"], item["sha256"])
        inv = item["invocation"]
        if ((inv is not None and inv in invocations)
                or any(receipt[k] != item[k] for k in ("invocation", "cpu_ns", "gpu_reserved_seconds"))):
            raise ValueError("Combined costs repeated or changed a service receipt")
        invocations.add(inv)
        cpu += item["cpu_ns"] / 1e9
        gpu += item["gpu_reserved_seconds"]
    if not math.isclose(cpu, costs["cpu_seconds"], abs_tol=1e-6) or not math.isclose(gpu, costs["gpu_reserved_seconds"], abs_tol=1e-6):
        raise ValueError("Published resources differ from the service and operation receipts")
    return costs, ref


def game_rows(parent, run, output, frozen, summary, *, previous=None):
    provenance = summary["continuation"]
    remaining = read(run / provenance["remainder"]["path"], provenance["remainder"]["sha256"])
    old_attempts = set(remaining["attempted"] if previous is None else remaining["original_attempted"])
    prior_attempts = set(remaining["previous_attempted"]) if previous is not None else set()
    current = "resumed" if previous is not None else "continuation"
    roots = {"original": parent, current: run}
    slots = []
    for ref in summary["admissions"]:
        root = roots[ref["run"]]
        spec = read(root / ref["path"], ref["sha256"])
        stage = slots_for(frozen, spec)
        if [s["id"] for s in stage] != spec["slots"]:
            raise ValueError("A referenced admission differs from the frozen games")
        slots.extend(stage)
    for s, row in zip(slots, summary["original_games"], strict=True):
        if s["id"] != row["id"]:
            raise ValueError("Reported game order differs from the admitted schedules")
        source = "original" if s["stage"] == "probe" or s["id"] in old_attempts else current
        if s["id"] in prior_attempts:
            source = "previous"
        directory = (previous if source == "previous" else roots[source]) / "games" / s["id"]
        if previous is not None and row["reason"] == "not_started":
            source = "unattempted"
        link = lambda filename: os.path.relpath(directory / filename, output)
        yield {**{k: s[k] for k in ("id", "stage", "method", "panel", "edge", "opening", "cohort", "stronger_color")},
               **({"game_directory": os.path.relpath(directory, output) if source != "unattempted" else ""} if previous is not None else {}),
               "source": source, **{k: row[k] for k in ("outcome", "verified", "reason")},
               "receipt": link("receipt.json") if row.get("receipt_sha256") else "", "receipt_sha256": row.get("receipt_sha256", ""),
               "sgf": link("match.sgf") if row.get("sgf_sha256") else "", "sgf_sha256": row.get("sgf_sha256") or ""}


def review_links(text, version=2):
    for base in VERSIONED:
        text = text.replace(f'href="{base}-v1.', f'href="{base}-v{version}.')
    return text


def markdown_table(columns, rows):
    items = [columns, ["---"] * len(columns), *rows]
    return "\n".join("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |" for row in items)


def publish(parent, run, summary_path, output, pin, costs_path, report_path=None):
    parent, run, output = parent.resolve(), run.resolve(), output.resolve()
    if (parent == run or not output.is_relative_to(run) or not summary_path.resolve().is_relative_to(run)
            or output.exists() or report_path and (report_path.exists() or report_path.resolve().is_relative_to(parent)
                                                   or report_path.resolve().is_relative_to(output))):
        raise ValueError("Choose a new publication directory and report outside the archived run")
    frozen, summary = read(parent / "freeze.json", pin), read(summary_path)
    provenance = summary["continuation"]
    if (summary["freeze_sha256"] != pin or summary["schema"] != "kyu_joint_summary_v1"
            or provenance["parent_summary"]["sha256"] != PARENT_SUMMARY):
        raise ValueError("Summary differs from the frozen joint study and original results")
    data = summary["analysis"]
    review.validate(frozen, data)
    groups = verification_tables(summary)
    costs, cost_ref = check_costs(parent, run, summary, costs_path, pin)
    notes, focused = fresh_readout(data)
    old_path = parent / provenance["parent_summary"]["path"]
    previous = read(old_path, PARENT_SUMMARY)
    if provenance["parent_stop"] != previous["production_stop"]:
        raise ValueError("Archived service stop differs from its sealed publication")
    old_n = provenance["groups"]["original_screen_attempts"]
    new_n = provenance["groups"]["remaining_screen"]
    text = (f'The first service stopped after a CUDA error. It attempted {old_n["slots"]:,} screening games, including '
            f'{old_n["unresolved_reasons"].get("missing_block_signature", 0)} with unsigned receipts and '
            f'{old_n["unresolved_reasons"].get("attempt_without_final_receipt", 0)} without final receipts. '
            f'The continuation attempted {new_n["attempted"]:,} of the {new_n["slots"]:,} previously unstarted games. '
            'Each scheduled game enters the combined results once. The original technical probes are separate. '
            'The owner had seen four complete screening pairs before authorizing the continuation. The same registered '
            'selection rule uses the full screen. Confirmation evaluates fresh openings and seeds.')
    stop = summary["production_stop"]
    lock, budget = summary["screen_lock"], summary["confirmation_budget"]
    decision = (f'The screen locked {review.method(lock["selected"])}.' if lock and lock["selected"] else
                "No challenger qualified at the locked screen." if lock else "The continuation stopped before locking a challenger.")
    if budget:
        decision += (f' The sizing calculation counted {budget["screen_elapsed_s"]/3600:.2f} elapsed screening hours, '
                     f'including the time between services. The original safety factor of {budget["cost_safety_factor"]:.2f} '
                     f'allowed {budget["pairs"]} fresh pairs per cell. Larger unopened schedules add zero games.')
    decision += f' The continuation stop reason was {stop["reason"]}.'
    sources = (f'Original engine source {provenance["original_source"]["commit"]}. '
               f'Continuation controller source {provenance["continuation_source"]["commit"]}. '
               f'The original service invocation was {provenance["parent_stop"]["invocation"]} and the continuation was '
               f'{provenance["continuation_invocation"]}. A startup check stopped an intervening service before any '
               f'game began. Its {costs["failed_startup"]["cpu_ns"] / 1e9:.6f} CPU seconds and '
               f'{costs["failed_startup"]["gpu_reserved_seconds"]:.6f} GPU reservation seconds enter the combined costs.')
    links = [("Archived original summary", old_path), ("Archived original review", parent / "publication/review-v1/review-v1.html"),
             ("Combined summary", summary_path), ("Original service receipt", parent / provenance["parent_stop"]["accounting"]["path"]),
             ("Pre-game startup receipt", run / costs["failed_startup"]["path"]),
             ("Continuation service receipt", run / provenance["continuation_settlement"]["path"]),
             ("Continuation launch request", run / provenance["launch_request"]["path"]),
             ("Original screen remainder", run / provenance["remainder"]["path"]), ("Combined cost receipts", costs_path)]
    for ref in provenance["decisions"]:
        read(run / ref["path"], ref["sha256"])
        links.append((Path(ref["path"]).stem.replace("-", " ").capitalize(), run / ref["path"]))
    group_columns = ("Game source", "Slots", "Attempted", "Final receipts", "Verified", "W/L/D/U", "As Black", "As White")
    sections = [("How the two services contribute", [text, decision], group_columns, groups),
                ("Fresh outcomes at the strongest settings", notes, FOCUS_COLUMNS, focused)]
    return write_review(parent, run, summary_path, output, frozen, summary, costs, cost_ref,
                        links=links, sections=sections, sources=sources, report_path=report_path, publisher=Path(__file__))


def write_review(parent, run, summary_path, output, frozen, summary, costs, cost_ref, *,
                 links, sections, sources, report_path, publisher, previous=None):
    version = 2 if previous is None else 3
    schema = "kyu_joint_continuation_review_v2" if previous is None else "kyu_joint_resumed_review_v3"
    learning, earlier = review.training_history(frozen)
    data = summary["analysis"]
    supplemental = "".join(f'<h2>{title}</h2>' + "".join(f'<p>{escape(p)}</p>' for p in paragraphs)
                           + (review.table(columns, rows) if rows else "") for title, paragraphs, columns, rows in sections)
    # The single-service renderer labels errors as original. The sections above identify each service.
    view = {**summary, "production_stop": {"reason": summary["production_stop"]["reason"]}}
    html = review_links(review.review(data, view, frozen, costs, learning, earlier, output, delivery_report=report_path), version)
    html = html.replace("</strong></p>", "</strong></p>" + supplemental, 1)
    hrefs = " · ".join(f'<a href="{review.local_link(path, output)}">{escape(name)}</a>' for name, path in links)
    evidence = f'<h2>Source and original receipts</h2><p>{escape(sources)}</p><p><a href="games-v{version}.csv">Every scheduled game and receipt</a> · {hrefs}</p>'
    html = html.replace("</main></body>", evidence + "</main></body>")

    def report_at(directory):
        content = review.report(data, view, costs, output, directory)
        for name, extension in (("review", "html"), ("cells", "csv"), ("methods", "csv"), ("comparisons", "csv")):
            old = os.path.relpath(output / f"{name}-v1.{extension}", directory)
            new = os.path.relpath(output / f"{name}-v{version}.{extension}", directory)
            content = content.replace("(" + old + ")", "(" + new + ")")
        extras = []
        for title, paragraphs, columns, rows in sections:
            extras += ["## " + title, *paragraphs]
            if rows:
                extras.append(markdown_table(columns, rows))
        extras += ["## Source and original receipts", sources,
                   " · ".join(f'[{name}]({os.path.relpath(path, directory)})' for name, path in
                              [("Every scheduled game and receipt", output / f"games-v{version}.csv"), *links])]
        heading, finding, rest = content.split("\n\n", 2)
        return "\n\n".join([heading, finding, *extras, rest])

    files = {f"review-v{version}.html": html,
             f"chart-v{version}.html": review.page(review.chart(data) + f'<p>{escape(review.finding(data))}</p>', "Joint calibration losses"),
             f"report-v{version}.md": report_at(output), f"cells-v{version}.csv": review.csv_text(review.cells_csv(data), review.CELL_COLUMNS),
             f"methods-v{version}.csv": review.csv_text(review.methods_csv(data), review.METHOD_COLUMNS),
             f"comparisons-v{version}.csv": review.csv_text(review.comparisons_csv(data), review.COMPARE_COLUMNS),
             f"games-v{version}.csv": review.csv_text(game_rows(parent, run, output, frozen, summary, previous=previous),
                                                       [*GAME_COLUMNS, "game_directory"] if previous is not None else GAME_COLUMNS)}
    manifest = {"schema": schema, "freeze": review.reference(parent / "freeze.json"),
                "summary": review.reference(summary_path), "costs": cost_ref, "evidence": [review.reference(path) for _, path in links],
                "history_sources": [earlier["release"], earlier["prior_summary"], earlier["self_review"]],
                "publisher": review.reference(publisher), "review_renderer": review.reference(Path(review.__file__)),
                "learning_component": review.learning_review.source_pins(), "files": {
                    name: {"sha256": sha256(value.encode()).hexdigest(), "bytes": len(value.encode())} for name, value in files.items()}}
    if previous is not None:
        manifest["continuation_renderer"] = review.reference(Path(__file__))
    files[f"manifest-v{version}.json"] = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    published_report = report_at(report_path.parent) if report_path else None
    output.mkdir(parents=True, exist_ok=False)
    for name, value in files.items():
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            stream.write(value)
    if report_path:
        with report_path.open("x", encoding="utf-8") as stream:
            stream.write(published_report)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent", "run", "summary", "outdir"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--costs", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    publish(args.parent, args.run, args.summary, args.outdir, args.freeze_sha256, args.costs, args.report)
    print(args.outdir / "review-v2.html")
