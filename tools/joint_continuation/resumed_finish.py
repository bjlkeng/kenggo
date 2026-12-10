"""Analyze the three invocations of the frozen joint calibration after the December 10 service stops."""

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from finish_kyu_joint import artifact
from joint_continuation import finish
from kyu_cross_rank_runtime import clock_identity, create, fingerprint, read
from kyu_joint_evidence import technical_slots
from kyu_joint_statistics import analyze


def summarize(parent, previous, run, output, pin):
    from joint_continuation import resumed_runtime as runtime
    from joint_continuation.resumed_evidence import continued_rows

    parent, previous, run, output = (p.resolve() for p in (parent, previous, run, output))
    if (not output.is_relative_to(run) or output.exists()
            or any(output.is_relative_to(archive) for archive in (parent, previous))):
        raise ValueError("Choose a new summary path inside the December 10 run")
    account = runtime.settled_receipt(parent, previous, run, pin)
    stop = finish.stop_receipt(run, pin, account)
    frozen = read(parent / "freeze.json", pin)
    old_path = parent / "publication/summary-v1.json"
    old = read(old_path, finish.PARENT_SUMMARY)
    original_stop = old["production_stop"]
    original_account = original_stop["accounting"]
    if fingerprint(parent / original_account["path"]) != finish.PARENT_SETTLEMENT or original_account["sha256"] != finish.PARENT_SETTLEMENT:
        raise ValueError("The original settlement differs from the pinned summary")
    prior_costs = previous / runtime.PREVIOUS_COSTS
    book = read(prior_costs, runtime.PREVIOUS_COSTS_PIN)
    prior_ref = book["production"]
    prior_account = read(previous / prior_ref["path"], runtime.PREVIOUS_ACCOUNT_PIN)
    prior_stop = previous / runtime.PREVIOUS_STOP
    window = read(run / "window.json", account["window_sha256"])
    remainder = read(run / "remainder.json", account["remainder_sha256"])
    decision_pins = {"window_sha256": account["window_sha256"], "previous_costs_sha256": runtime.PREVIOUS_COSTS_PIN,
                     "previous_stop_sha256": runtime.PREVIOUS_STOP_PIN}
    if (fingerprint(prior_stop) != runtime.PREVIOUS_STOP_PIN or prior_ref["sha256"] != runtime.PREVIOUS_ACCOUNT_PIN
            or book["freeze_sha256"] != pin or account["previous_costs_sha256"] != runtime.PREVIOUS_COSTS_PIN
            or account["previous_account_sha256"] != runtime.PREVIOUS_ACCOUNT_PIN
            or account["previous_source"] != prior_account["continuation_source"]
            or prior_account["invocation"] != remainder["previous_invocation"]
            or original_stop["invocation"] != remainder["parent_invocation"]
            or len({account["invocation"], prior_account["invocation"], original_stop["invocation"]}) != 3):
        raise ValueError("The three production invocations differ from their pinned sources and receipts")
    formal, rows = continued_rows(parent, previous, run, pin, replay=True, settled_invocation=account["invocation"])
    lock, budget = finish.check_decisions(parent, run, frozen, pin, account, formal, rows, remainder,
                                         game_cutoff_utc=window["game_cutoff_utc"], decision_pins=decision_pins)
    attempts = {p.name for p in (run / "games").glob("*") if p.is_dir()}
    receipts = {k for k in attempts if (run / "games" / k / "receipt.json").is_file()}
    probes = technical_slots(frozen)
    games, groups, verification = finish.account_games(probes, formal, rows, old, remainder, attempts, receipts)
    finish.check_stop(run, stop, groups, lock, budget)
    if stop["reason"] == "no_confirmation_budget" and (not lock or not budget or budget["pairs"]
                                                      or groups["fresh_confirmation"]["slots"]):
        raise ValueError("A stop for lack of confirmation time requires the locked zero-pair budget")
    reduced = {r["id"]: r for r in games[len(probes):]}
    analysis = analyze(formal, reduced, frozen["protocol"]["candidate_order"], **({"selected": lock["selected"]} if lock else {}))
    if lock is None:
        analysis["selection"].update(selected=None, reason="screen_not_locked")
        analysis["confirmation"]["selected"] = None
    account_path = run / "accounting" / ("service-" + account["invocation"] + ".json")
    provenance = {
        "groups": groups, "parent_summary": artifact(old_path, parent), "parent_stop": original_stop,
        "original_source": frozen["source"], "previous_costs": artifact(prior_costs, previous),
        "previous_stop": artifact(prior_stop, previous), "previous_settlement": artifact(previous / prior_ref["path"], previous),
        "previous_invocation": prior_account["invocation"], "previous_source": prior_account["continuation_source"],
        "resumed_invocation": account["invocation"], "resumed_source": account["resumed_source"],
        "resumed_settlement": artifact(account_path, run), "window": artifact(run / "window.json", run),
        "remainder": artifact(run / "remainder.json", run), "launch_request": artifact(run / runtime.REQUEST, run),
        "decisions": [artifact(p, run) for p in (run / "selection.json", run / "confirmation-budget.json",
                      run / "production-stop.json") if p.is_file()]}
    admissions = [{"run": "original", **a} for a in old["admissions"]]
    admissions += [{"run": "resumed", **artifact(p, run)} for p in sorted((run / "schedules").glob("*.json"))]
    result = {"schema": "kyu_joint_resumed_summary_v1", **clock_identity(), "freeze_sha256": pin,
              "verification": verification, "analysis": analysis, "production_stop": stop, "screen_lock": lock,
              "confirmation_budget": budget, "admissions": admissions, "original_games": games, "continuation": provenance}
    create(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "previous", "run", "summary"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    result = summarize(args.parent, args.previous, args.run, args.summary, args.freeze_sha256)
    print(result["verification"], result["analysis"]["confirmation"]["verdict"], fingerprint(args.summary), flush=True)
