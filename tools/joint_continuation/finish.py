"""Verify the continued joint calibration after both production services have stopped."""

import argparse
from collections import Counter
from datetime import datetime
import math
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from finish_kyu_joint import artifact, settled_stop
from kyu_cross_rank_runtime import clock_identity, create, fingerprint, read
from kyu_joint_evidence import technical_slots
from kyu_joint_schedule import make_slots
from kyu_joint_statistics import analyze, select_method
from run_kyu_joint import cost_summary, pair_budget


PARENT_SUMMARY = "738099b37db66b8aa07daa8493a1fdfe034b9191fbb11e134d5a518aabb28d68"
PARENT_SETTLEMENT = "21f275fd4e0c58fc8c59d3109f6c71f8c0e78cb7d098ec0899dd0a4ffacf65d9"
PARENT_GATE = "8dd11bb5be3584f9d2ce336d7f92dd32c0cc0c9068ff9aa4ba021460d0edc3bf"
OUTCOMES = ("W", "L", "D", "U")
GROUPS = ("original_probe", "original_screen_attempts", "remaining_screen", "fresh_confirmation")


def stop_receipt(run, pin, account):
    state = account["service"]
    inv = account["invocation"]
    path = run / "production-stop.json"
    if path.is_file():
        stop = read(path)
        if (stop["freeze_sha256"] != pin or stop["invocation"] != inv or stop["boot_id"] != account["boot_id"]
                or not int(state["ExecMainStartTimestampMonotonic"]) / 1e6 <= stop["monotonic_s"]
                <= int(state["ExecMainExitTimestampMonotonic"]) / 1e6):
            raise ValueError("Continuation stop differs from its settled service")
        return stop
    if state["Result"] == "success" and int(state["ExecMainStatus"]) == 0:
        raise ValueError("The successful continuation lacks its controller stop")
    error = run / "invocations" / (inv + ".error")
    detail = read(error) if error.is_file() else None
    if detail and (detail["freeze_sha256"] != pin or detail["boot_id"] != account["boot_id"]
                   or detail["invocation"] != inv):
        raise ValueError("Failure receipt differs from its stopped service")
    return {"reason": "interrupted_service_" + state["Result"], "source": "settled_systemd_accounting",
            "freeze_sha256": pin, "invocation": inv, "service_result": state["Result"],
            "exit_status": state["ExecMainStatus"], "controller_error": detail}


def verify_budget(cfg, gate, lock, budget, screen, rows, origin):
    methods = cfg["controls"] + ([lock["selected"]] if lock["selected"] else [])
    pairs = gate["screen_pairs_total"]
    elapsed = gate["elapsed_s"] + (lock["monotonic_s"] - gate["monotonic_s"])
    timings = cost_summary(screen, rows)["worker_s_by_method"]
    total = sum(timings.values())
    if not total or not math.isfinite(total) or elapsed <= 0:
        raise ValueError("No valid measured screen time for confirmation")
    share = sum(timings.get(m, 0) for m in methods) / total
    per_pair = elapsed / pairs * share
    cutoff = datetime.fromisoformat(cfg["game_cutoff_utc"])
    utc_left = (cutoff - datetime.fromisoformat(budget["utc"])).total_seconds()
    origin_left = (cutoff - datetime.fromisoformat(origin["utc"])).total_seconds()
    clock_left = min(utc_left, origin_left - (budget["monotonic_s"] - origin["monotonic_s"]))
    left = budget["game_seconds_left"]
    if (budget["methods"] != methods or budget["screen_pairs"] != pairs
            or budget["cost_safety_factor"] != cfg["cost_safety_factor"] or budget["worker_wall_s"] != timings
            or not math.isclose(budget["screen_elapsed_s"], elapsed, rel_tol=1e-12)
            or not math.isclose(budget["weighted_s_per_pair"], per_pair, rel_tol=1e-12)
            or not math.isclose(left, clock_left, rel_tol=0., abs_tol=1.0)):
        raise ValueError("Confirmation sizing differs from the original clocks, costs or locked methods")
    expected = pair_budget(cfg["confirm_pairs"], 0, left, per_pair, cfg["cost_safety_factor"]) if share else 0
    if type(budget["pairs"]) is not int or budget["pairs"] != expected:
        raise ValueError("Confirmation size differs from the predeclared grid and measured budget")


def check_decisions(parent, run, frozen, pin, account, formal, rows, remainder, *, game_cutoff_utc=None, decision_pins=None):
    cfg = frozen["protocol"]
    gate = read(parent / "cost-checkpoint.json", PARENT_GATE)
    screen = [s for s in formal if s["stage"] == "screen"]
    confirm = [s for s in formal if s["stage"] == "confirm"]
    lock_path, budget_path = run / "selection.json", run / "confirmation-budget.json"
    lock = read(lock_path) if lock_path.is_file() else None
    budget = read(budget_path) if budget_path.is_file() else None
    if not lock:
        if budget is not None or confirm:
            raise ValueError("Confirmation requires a prior screen lock")
        return None, None
    origin = read(run / "origin.json")
    start = origin["monotonic_s"]
    end = int(account["service"]["ExecMainExitTimestampMonotonic"]) / 1e6
    for decision in (lock, budget):
        if decision is not None and (decision["freeze_sha256"] != pin or decision["boot_id"] != account["boot_id"]
                                     or decision["invocation"] != account["invocation"]
                                     or not start <= decision["monotonic_s"] <= end
                                     or any(decision.get(k) != v for k, v in (decision_pins or {}).items())):
            raise ValueError("Decision falls outside the continuation service or refers to another freeze")
    if (gate["boot_id"] != account["boot_id"] or origin["boot_id"] != account["boot_id"]
            or gate["monotonic_s"] > start or not gate["continue"] or gate["freeze_sha256"] != pin
            or lock["parent_summary_sha256"] != PARENT_SUMMARY
            or lock["remainder_sha256"] != fingerprint(run / "remainder.json")
            or lock["original_screen_attempts"] != len(remainder["attempted"])
            or lock["continued_screen_slots"] != len(remainder["remaining"])
            or lock["screen_pairs"] != gate["screen_pairs_total"]
            or lock["screen_pairs"] != len({s["opening"] for s in screen})):
        raise ValueError("The locked screen differs from the original gate or the continued partition")
    seen = set()
    screen_blocks = 0
    for path in sorted((run / "blocks").glob("*/plan.json")):
        plan = read(path)
        if plan["stage"] == "screen":
            verified = read(path.with_name("verified.json"))
            if (verified["plan_sha256"] != fingerprint(path)
                    or verified["done_sha256"] != fingerprint(path.with_name("done.json"))
                    or verified["freeze_sha256"] != pin or verified["boot_id"] != account["boot_id"]
                    or not start <= plan["monotonic_s"] <= verified["monotonic_s"] <= lock["monotonic_s"]):
                raise ValueError("The screen selection preceded a completed screen block")
            seen.update(plan["slots"])
            screen_blocks += 1
        elif budget is None or plan["monotonic_s"] < budget["monotonic_s"]:
            raise ValueError("Confirmation began before its budget was locked")
    if seen != set(remainder["remaining"]) or lock["screen_verification"] != screen_blocks:
        raise ValueError("Selection requires the full verified screen remainder")
    reduced = {s["id"]: rows[s["id"]] for s in screen}
    selection = select_method(screen, reduced, cfg["candidate_order"])
    if any(lock[k] != value for k, value in selection.items()):
        raise ValueError("The locked method or screening results changed on independent replay")
    if budget is None:
        if confirm:
            raise ValueError("Confirmation was admitted without a measured budget")
        return lock, None
    if budget["selection_sha256"] != fingerprint(lock_path) or budget["monotonic_s"] < lock["monotonic_s"]:
        raise ValueError("Confirmation budget differs from the signed prior selection")
    sizing = {**cfg, "game_cutoff_utc": game_cutoff_utc} if game_cutoff_utc is not None else cfg
    verify_budget(sizing, gate, lock, budget, screen, reduced, origin)
    spec = run / "schedules/03-confirm.json"
    if spec.exists():
        if not budget["pairs"] or confirm != make_slots(frozen, "confirm", budget["methods"], budget["pairs"]):
            raise ValueError("Admitted confirmation differs from the fresh locked schedule")
    elif confirm:
        raise ValueError("Confirmation slots have no admission receipt")
    return lock, budget


def account_games(probes, formal, rows, old, remainder, new_attempts, new_receipts):
    old_rows = {r["id"]: r for r in old["original_games"]}
    attempted, remaining = set(remainder["attempted"]), set(remainder["remaining"])
    original = set(remainder.get("original_attempted", attempted))
    previous = set(remainder.get("previous_attempted", ()))
    if (attempted & remaining or attempted | remaining != {s["id"] for s in formal if s["stage"] == "screen"}
            or original & previous or original | previous != attempted
            or not new_receipts <= new_attempts or new_attempts & attempted
            or not new_attempts <= rows.keys()):
        raise ValueError("Attempt, receipt and original schedule identities disagree")
    groups, complete = {group: [] for group in GROUPS}, []
    if "previous_attempted" in remainder:
        groups["previous_screen_attempts"] = []
    for slot in [*probes, *formal]:
        key = slot["id"]
        if slot["stage"] == "probe" or key in original:
            row = old_rows[key]
            if row["reason"] == "not_started" or key in original and rows[key] != row:
                raise ValueError("An original attempt has changed")
            group = "original_probe" if slot["stage"] == "probe" else "original_screen_attempts"
            played, received = True, bool(row.get("receipt_sha256"))
        elif key in previous:
            row = rows[key]
            if old_rows[key]["reason"] != "not_started" or row["reason"] == "not_started":
                raise ValueError("A previous attempt differs from the stopped screen")
            group = "previous_screen_attempts"
            played, received = True, bool(row.get("receipt_sha256"))
        else:
            group = "remaining_screen" if key in remaining else "fresh_confirmation"
            if key in remaining and old_rows[key]["reason"] != "not_started":
                raise ValueError("An attempted original game was replayed")
            row = rows.get(key, {"id": key, "outcome": "U", "reason": "not_started", "verified": False})
            played, received = key in new_attempts, key in new_receipts
            if played == (row["reason"] == "not_started") or received != bool(row.get("receipt_sha256")):
                raise ValueError("Independent replay differs from the attempted game directories")
        complete.append(row)
        groups[group].append((slot, row, played, received))
    summary = {}
    for group, entries in groups.items():
        colors = {color: Counter(r["outcome"] for s, r, _, _ in entries if s["stronger_color"] == color)
                  for color in ("B", "W")}
        counts = colors["B"] + colors["W"]
        summary[group] = {"slots": len(entries), "attempted": sum(a for _, _, a, _ in entries),
                          "completed_receipts": sum(c for _, _, _, c in entries),
                          "verified": sum(r["verified"] for _, r, _, _ in entries),
                          "outcomes": {k: counts[k] for k in OUTCOMES},
                          "by_color": {color: {k: total[k] for k in OUTCOMES} for color, total in colors.items()},
                          "unresolved_reasons": dict(Counter(r["reason"] for _, r, _, _ in entries if r["outcome"] == "U"))}
    counts = {name + "_with_probe": sum(v[key] for v in summary.values()) for name, key in (
        ("admitted", "slots"), ("attempted", "attempted"), ("completed_receipts", "completed_receipts"), ("verified", "verified"))}
    counts["unverified_reasons"] = dict(Counter(r["reason"] for r in complete if not r["verified"]))
    counts["verification_errors"] = [r["id"] for r in complete if r.get("error")]
    return complete, summary, counts


def summarize(parent, run, output, pin):
    from joint_continuation.evidence import continued_rows
    from joint_continuation.runtime import REQUEST, settled_receipt

    output = output.resolve()
    if not output.is_relative_to(run.resolve()) or output.exists():
        raise ValueError("Choose a new summary path inside the continuation run")
    frozen = read(parent / "freeze.json", pin)
    old_path = parent / "publication/summary-v1.json"
    old = read(old_path, PARENT_SUMMARY)
    original_stop = settled_stop(parent, pin, frozen)
    if (original_stop != old["production_stop"] or original_stop["accounting"]["sha256"] != PARENT_SETTLEMENT
            or fingerprint(parent / original_stop["accounting"]["path"]) != PARENT_SETTLEMENT):
        raise ValueError("Archived stop differs from the settled original service")
    account = settled_receipt(parent, run, pin)
    stop = stop_receipt(run, pin, account)
    if account["invocation"] == original_stop["invocation"]:
        raise ValueError("The production services must have distinct invocations")
    formal, rows = continued_rows(parent, run, pin, replay=True, settled_invocation=account["invocation"])
    remainder = read(run / "remainder.json", account["remainder_sha256"])
    lock, budget = check_decisions(parent, run, frozen, pin, account, formal, rows, remainder)
    attempts = {p.name for p in (run / "games").iterdir() if p.is_dir()} if (run / "games").exists() else set()
    receipts = {k for k in attempts if (run / "games" / k / "receipt.json").is_file()}
    probes = technical_slots(frozen)
    games, groups, verified = account_games(probes, formal, rows, old, remainder, attempts, receipts)
    check_stop(run, stop, groups, lock, budget)
    reduced = {r["id"]: r for r in games[len(probes):]}
    analysis = analyze(formal, reduced, frozen["protocol"]["candidate_order"], **({"selected": lock["selected"]} if lock else {}))
    account_path = run / "accounting" / ("service-" + account["invocation"] + ".json")
    provenance = {"groups": groups, "parent_summary": artifact(old_path, parent),
                  "parent_stop": original_stop, "original_source": frozen["source"],
                  "continuation_source": account["continuation_source"], "continuation_invocation": account["invocation"],
                  "continuation_settlement": artifact(account_path, run), "remainder": artifact(run / "remainder.json", run),
                  "launch_request": artifact(run / REQUEST, run),
                  "decisions": [artifact(p, run) for p in (run / "selection.json", run / "confirmation-budget.json",
                                run / "production-stop.json") if p.is_file()]}
    admissions = [{"run": "original", **a} for a in old["admissions"]]
    admissions += [{"run": "continuation", **artifact(p, run)} for p in sorted((run / "schedules").glob("*.json"))]
    result = {"schema": "kyu_joint_summary_v1", **clock_identity(), "freeze_sha256": pin,
              "verification": verified, "analysis": analysis, "production_stop": stop, "screen_lock": lock,
              "confirmation_budget": budget, "admissions": admissions, "original_games": games, "continuation": provenance}
    create(output, result)
    return result


def check_stop(run, stop, groups, lock, budget):
    if (run / "production-stop.json").is_file():
        plans = sorted((run / "blocks").glob("*/plan.json"))
        signed = sum(len(read(p)["slots"]) for p in plans if p.with_name("done.json").is_file())
        if (stop["block"] != len(plans) or stop["new_signed"] != signed
                or stop["new_verified"] != groups["remaining_screen"]["verified"] + groups["fresh_confirmation"]["verified"]):
            raise ValueError("Controller stop counts differ from the independently replayed continuation")
    if stop["reason"] == "schedule_finished":
        fresh = groups["fresh_confirmation"]
        if (not lock or not budget or not fresh["slots"] or fresh["slots"] != fresh["completed_receipts"]
                or stop["new_signed"] != groups["remaining_screen"]["slots"] + fresh["slots"]):
            raise ValueError("A finished schedule requires the complete admitted confirmation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    result = summarize(args.parent.resolve(), args.run.resolve(), args.summary, args.freeze_sha256)
    print(result["verification"], result["analysis"]["confirmation"]["verdict"], fingerprint(args.summary), flush=True)
