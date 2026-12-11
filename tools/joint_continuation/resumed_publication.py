"""Publish the results and receipts from all three joint-calibration invocations."""

import argparse
from collections import Counter
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import review_kyu_joint as review
from joint_continuation import finish, publication
from kyu_cross_rank_runtime import fingerprint, read


GROUP_NAMES = {"original_probe": "December 6 technical probes", "original_screen_attempts": "December 6 screening",
               "previous_screen_attempts": "December 7 screening", "remaining_screen": "December 10 screening",
               "fresh_confirmation": "December 10 fresh confirmation"}
GROUP_COLUMNS = ("Games", "Scheduled", "Attempted", "Final receipts", "Verified", "W/L/D/U", "As Black", "As White")


def check_costs(parent, previous, run, summary, path, pin):
    from joint_continuation import resumed_runtime as runtime

    costs, ref = review.read_costs(run, summary, path, pin)
    p = summary["continuation"]
    old_ref = costs["previous"]
    if (costs["schema"] != "kyu_joint_resumed_costs_v1" or costs["window_sha256"] != p["window"]["sha256"]
            or old_ref["path"] != runtime.PREVIOUS_COSTS or old_ref["sha256"] != runtime.PREVIOUS_COSTS_PIN
            or costs["production"]["sha256"] != p["resumed_settlement"]["sha256"]
            or costs["production"]["invocation"] != p["resumed_invocation"]):
        raise ValueError("The resource snapshot differs from the December 10 service or its historical ledger")
    old_summary = {"continuation": {"parent_stop": p["parent_stop"], "continuation_invocation": p["previous_invocation"],
                                    "continuation_settlement": p["previous_settlement"]}}
    old, prior_ref = publication.check_costs(parent, previous, old_summary, previous / old_ref["path"], pin)
    if (prior_ref["sha256"] != old_ref["sha256"] or old["original"] != costs["original"]
            or any(old[k] != old_ref[k] for k in ("cpu_seconds", "gpu_reserved_seconds"))):
        raise ValueError("The previous ledger includes the original costs exactly once")
    first = read(parent / old["original"]["path"], old["original"]["sha256"])
    invocations = {p["parent_stop"]["invocation"], p["previous_invocation"], old["failed_startup"]["invocation"]}
    for item in [*first.get("preparation", []), *first.get("operations", []), *old["operations"]]:
        if item.get("invocation"):
            invocations.add(item["invocation"])
    cpu_ns, gpu, paths = 0, 0., set()
    for item in [costs["production"], *costs["operations"]]:
        receipt_path = (run / item["path"]).resolve()
        if not receipt_path.is_relative_to(run) or receipt_path in paths:
            raise ValueError("Repeated or external December 10 resource receipt")
        receipt = read(receipt_path, item["sha256"])
        inv = item["invocation"]
        if ((inv and inv in invocations) or any(receipt[k] != item[k] for k in ("invocation", "cpu_ns", "gpu_reserved_seconds"))
                or type(item["cpu_ns"]) is not int or item["cpu_ns"] < 0
                or not math.isfinite(item["gpu_reserved_seconds"]) or item["gpu_reserved_seconds"] < 0):
            raise ValueError("A December 10 resource receipt repeats or changes an invocation")
        paths.add(receipt_path)
        invocations.add(inv)
        cpu_ns += item["cpu_ns"]
        gpu += item["gpu_reserved_seconds"]
    cpu = cpu_ns / 1e9
    for key, expected in (("window_cpu_seconds", cpu), ("window_gpu_reserved_seconds", gpu),
                          ("cpu_seconds", old["cpu_seconds"] + cpu), ("gpu_reserved_seconds", old["gpu_reserved_seconds"] + gpu)):
        if not math.isclose(costs[key], expected, rel_tol=0., abs_tol=1e-6):
            raise ValueError("Published CPU or GPU seconds differ from the three generations of receipts")
    return costs, ref


def check_stage_counts(summary):
    groups = summary["continuation"]["groups"]
    stages = summary["analysis"]["stages"]
    for stage, sources in (("screen", ("original_screen_attempts", "previous_screen_attempts", "remaining_screen")),
                           ("confirm", ("fresh_confirmation",))):
        totals = Counter()
        for cell in stages.get(stage, {}).get("cells", []):
            totals.update(cell["counts"])
        for key, field in (("N", "slots"), ("verified", "verified"), *((k, k) for k in review.OUTCOMES)):
            expected = sum((groups[s]["outcomes"][field] if key in review.OUTCOMES else groups[s][field]) for s in sources)
            if totals[key] != expected:
                raise ValueError("Published stage counts differ from their scheduled games")


def decision_text(summary):
    data, lock, budget = summary["analysis"], summary["screen_lock"], summary["confirmation_budget"]
    if lock is None:
        text = "Screening stopped before a move rule was locked."
    elif lock["selected"]:
        selected = lock["selected"]
        choice = data["stages"]["screen"]["methods"][selected]
        losses = [100 * review.estimate(choice, key)[1] for key in ("sl", "self", "minimax")]
        text = (f'Screening selected {review.method(selected)}. Its Human SL loss was {losses[0]:.1f} percentage points, '
                f'its adjacent self-play loss was {losses[1]:.1f}, and its worse-family loss was {losses[2]:.1f}.')
    else:
        text = "Every challenger missed a screening quality check. The locked choice retained both controls."
    if budget:
        text += (f' Confirmation sizing used {budget["screen_elapsed_s"]/3600:.2f} elapsed screening hours, including the '
                 f'owner’s pause, the retained methods’ worker time and the frozen {budget["cost_safety_factor"]:.2f} '
                 f'safety factor. At that point {max(0, budget["game_seconds_left"])/3600:.2f} hours remained for games. '
                 f'The grid allowed {budget["pairs"]} fresh pairs per cell.')
    if "confirm" in data["stages"]:
        g = summary["continuation"]["groups"]["fresh_confirmation"]
        text += (f' Independent confirmation admitted {g["slots"]:,} games on fresh openings and seeds. '
                 f'{g["attempted"]:,} were attempted and {g["verified"]:,} verified.')
    else:
        text += " Fresh confirmation admitted zero games."
    reason = summary["production_stop"]["reason"]
    detail = (summary["production_stop"].get("controller_error") or {}).get("error")
    text += f' The December 10 service recorded {reason}.'
    return text + (f' Its controller reported {detail}.' if detail else '')


def publish(parent, previous, run, summary_path, output, pin, costs_path, report_path=None):
    from joint_continuation import resumed_runtime as runtime

    parent, previous, run, summary_path, output, costs_path = (p.resolve() for p in (parent, previous, run, summary_path, output, costs_path))
    archives = (parent, previous)
    if (not all(p.is_relative_to(run) for p in (output, summary_path, costs_path))
            or any(run.is_relative_to(p) or p.is_relative_to(run) for p in archives) or output.exists()
            or report_path and (report_path.exists() or any(report_path.resolve().is_relative_to(p) for p in (*archives, output)))):
        raise ValueError("Choose a new publication directory and report outside the two archived runs")
    summary, frozen = read(summary_path), read(parent / "freeze.json", pin)
    p = summary["continuation"]
    if (summary["schema"] != "kyu_joint_resumed_summary_v1" or summary["freeze_sha256"] != pin
            or p["parent_summary"]["sha256"] != finish.PARENT_SUMMARY or p["previous_costs"]["sha256"] != runtime.PREVIOUS_COSTS_PIN
            or p["previous_stop"]["sha256"] != runtime.PREVIOUS_STOP_PIN or p["previous_settlement"]["sha256"] != runtime.PREVIOUS_ACCOUNT_PIN):
        raise ValueError("The review inputs differ from the frozen study or stopped services")
    old_path = parent / p["parent_summary"]["path"]
    if p["parent_stop"] != read(old_path, finish.PARENT_SUMMARY)["production_stop"]:
        raise ValueError("The original stop differs from its archived summary")
    window = read(run / p["window"]["path"], p["window"]["sha256"])
    data = summary["analysis"]
    review.validate(frozen, data)
    table = publication.verification_tables(summary, GROUP_NAMES)
    check_stage_counts(summary)
    costs, cost_ref = check_costs(parent, previous, run, summary, costs_path, pin)
    groups = p["groups"]
    first, second, third = (groups[k] for k in ("original_screen_attempts", "previous_screen_attempts", "remaining_screen"))
    scope = (f'The December 6 service attempted {first["attempted"]:,} screening games before its GPU error. '
             f'On December 7 the service attempted {second["attempted"]:,} before the owner stopped it. '
             f'Of these December 7 attempts, {second["unresolved_reasons"].get("missing_block_signature", 0)} '
             f'had unsigned receipts and {second["unresolved_reasons"].get("attempt_without_final_receipt", 0)} '
             f'lacked a final receipt. Both groups remain unresolved. '
             f'The December 10 service attempted {third["attempted"]:,} of the {third["slots"]:,} remaining screening slots. '
             f'All {first["slots"] + second["slots"] + third["slots"]:,} admitted screening slots enter the analysis. '
             f'The {groups["original_probe"]["slots"]} original technical probes appear separately.')
    window_text = (f'The owner approved a new allowance from {window["start_utc"]} through {window["end_utc"]}. '
                   f'The cutoff for games was {window["game_cutoff_utc"]}. The last six hours were reserved for verification '
                   'and review. The owner had seen four complete screening pairs from the December 6 run. '
                   'Both comparisons kept the original rules, openings and seeds.')
    phase = "confirm" if "confirm" in data["stages"] else "screen"
    notes, focused = publication.fresh_readout(data, phase)
    sections = [("Games across the three runs", [scope, window_text, decision_text(summary)], GROUP_COLUMNS, table),
                (f"{review.STAGES[phase]} at the strongest settings", notes, publication.FOCUS_COLUMNS, focused)]
    old_costs = costs["original"]
    prior = costs["previous"]
    resource_rows = [
        ("December 6", old_costs["cpu_seconds"], old_costs["gpu_reserved_seconds"]),
        ("December 7", prior["cpu_seconds"] - old_costs["cpu_seconds"], prior["gpu_reserved_seconds"] - old_costs["gpu_reserved_seconds"]),
        ("December 10", costs["window_cpu_seconds"], costs["window_gpu_reserved_seconds"]),
        ("All runs", costs["cpu_seconds"], costs["gpu_reserved_seconds"])]
    sections.append(("Measured resources", ["Each period includes its recorded preparation, checks and failed jobs. "
                     "The December 7 stopped ledger already includes December 6. The December 10 row counts only new work."],
                     ("Period", "CPU seconds", "GPU reservation seconds"),
                     [(name, f"{cpu:,.6f}", f"{gpu:,.6f}") for name, cpu, gpu in resource_rows]))
    sources = (f'Frozen game engine {p["original_source"]["commit"]}. December 7 controller {p["previous_source"]["commit"]}. '
               f'December 10 controller {p["resumed_source"]["commit"]}. Game service identifiers in order were '
               f'{p["parent_stop"]["invocation"]}, {p["previous_invocation"]} and {p["resumed_invocation"]}.')
    links = [("Original summary", old_path), ("Original review", parent / "publication/review-v1/review-v1.html"),
             ("Combined summary", summary_path), ("Combined cost receipts", costs_path)]
    for label, root, ref in [
            ("December 6 service receipt", parent, p["parent_stop"]["accounting"]), ("December 7 stop", previous, p["previous_stop"]),
            ("December 7 service receipt", previous, p["previous_settlement"]), ("December 7 stopped cost ledger", previous, p["previous_costs"]),
            ("December 10 allowance", run, p["window"]), ("Remaining schedule", run, p["remainder"]),
            ("December 10 launch request", run, p["launch_request"]), ("December 10 service receipt", run, p["resumed_settlement"]),
            *((Path(ref["path"]).stem.replace("-", " ").capitalize(), run, ref) for ref in p["decisions"])]:
        path = root / ref["path"]
        if fingerprint(path) != ref["sha256"]:
            raise ValueError(f"The archived reference changed for {label}")
        links.append((label, path))
    return publication.write_review(parent, run, summary_path, output, frozen, summary, costs, cost_ref,
                                    links=links, sections=sections, sources=sources, report_path=report_path,
                                    publisher=Path(__file__), previous=previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "previous", "run", "summary", "outdir"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--costs", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    publish(args.parent, args.previous, args.run, args.summary, args.outdir, args.freeze_sha256, args.costs, args.report)
    print(args.outdir / "review-v3.html")
