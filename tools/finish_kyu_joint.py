"""Verify the original joint-calibration games and reconstruct the held-out decision."""

import argparse
from collections import Counter
from pathlib import Path

from kyu_cross_rank_runtime import clock_identity, create, fingerprint, read
from kyu_joint_evidence import reduce_all
from kyu_joint_statistics import analyze


def artifact(path, base):
    return {"path": str(path.relative_to(base)), "sha256": fingerprint(path), "bytes": path.stat().st_size}


def check_admissions(run, pin, frozen):
    cfg = frozen["protocol"]
    all_methods = cfg["controls"] + cfg["candidate_order"]
    paths = sorted((run / "schedules").glob("*.json"))
    keys = [p.stem for p in paths]
    if keys and keys[0] != "00-probe":
        raise ValueError("Expected the technical probe first")
    if set(keys) - {"00-probe", "01-screen-gate", "02-screen-tail", "03-confirm"}:
        raise ValueError("Unrecognized schedule admission")
    expect = {"00-probe": ("probe", [], 2, 0),
              "01-screen-gate": ("screen", all_methods, min(cfg["screen_pairs"]), 0)}
    gate_path = run / "cost-checkpoint.json"
    lock_path = run / "selection.json"
    hold_path = run / "confirmation-budget.json"
    gate = read(gate_path) if gate_path.exists() else None
    lock = read(lock_path) if lock_path.exists() else None
    hold = read(hold_path) if hold_path.exists() else None
    if any(x["freeze_sha256"] != pin for x in (gate, lock, hold) if x is not None):
        raise ValueError("A stage decision was written for another freeze")
    if gate and gate["continue"]:
        total = gate["screen_pairs_total"]
        first = min(cfg["screen_pairs"])
        if total not in cfg["screen_pairs"] or "01-screen-gate" not in keys:
            raise ValueError("Gate chose a size outside the registered grid")
        expect["02-screen-tail"] = ("screen", all_methods, total-first, first)
    if lock and (not gate or not gate["continue"] or lock["monotonic_s"] < gate["monotonic_s"]):
        raise ValueError("Selection did not follow a passed screen gate")
    if hold:
        if (not lock or hold["selection_sha256"] != fingerprint(lock_path)
                or hold["monotonic_s"] < lock["monotonic_s"] or hold["pairs"] not in [0, *cfg["confirm_pairs"]]):
            raise ValueError("Confirmation budget does not follow the frozen selection")
        methods = cfg["controls"] + ([lock["selected"]] if lock["selected"] else [])
        if hold["methods"] != methods:
            raise ValueError("Confirmation changed the selected playing rules")
        expect["03-confirm"] = ("confirm", methods, hold["pairs"], 0)
    for path in paths:
        admission = read(path)
        fields = tuple(admission[k] for k in ("stage", "methods", "pairs", "offset"))
        if fields != expect.get(path.stem):
            raise ValueError("An admitted stage differs from its budget and selection")
    for path in sorted((run / "blocks").glob("*/plan.json")):
        block = read(path)
        name = block["admission"]
        if name not in keys or block["admission_sha256"] != fingerprint(run / "schedules" / (name + ".json")):
            raise ValueError("A dispatched block lost its original schedule")
        if name == "03-confirm" and (not hold or block["monotonic_s"] < hold["monotonic_s"]):
            raise ValueError("Confirmation began before size and selection were locked")
    return lock, hold


def settled_stop(run, pin, frozen):
    from kyu_joint_runtime import UNIT, _active_pids, unit_fields
    state = unit_fields()
    accounts = list((run / "accounting").glob("service-*.json"))
    if (state.get("MainPID") not in ("0", None) or _active_pids(state) or len(accounts) != 1):
        raise RuntimeError("Settle the empty original service before final analysis")
    path, = accounts
    settled = read(path)
    saved = settled["service"]
    inv = settled["invocation"]
    request = read(run / "launch-request.json")
    if (path.name != f"service-{inv}.json" or state.get("InvocationID") not in (None, "", inv)
            or saved["Id"] != UNIT or saved["InvocationID"] != inv or saved["MainPID"] != "0"
            or saved["TasksCurrent"] not in ("0", "[not set]") or saved["SubState"] not in ("failed", "exited", "dead")
            or settled["freeze_sha256"] != pin or request["freeze_sha256"] != pin
            or request["unit"] != UNIT or settled["boot_id"] != request["boot_id"]
            or settled["source"] != frozen["source"] or request["source"] != frozen["source"]
            or settled["launch_request_sha256"] != fingerprint(run / "launch-request.json")
            or settled["cpu_ns"] != int(saved["CPUUsageNSec"])):
        raise ValueError("The settled service and the one-use launch disagree")
    stop_path = run / "production-stop.json"
    if stop_path.is_file():
        stop = read(stop_path)
        if stop["freeze_sha256"] != pin or stop["invocation"] != inv:
            raise ValueError("Controller stop differs from its settled service")
        return stop
    error = run / "invocations" / (inv + ".error")
    return {"reason": "interrupted_service_" + saved["Result"], "freeze_sha256": pin,
            "invocation": inv, "source": "settled_systemd_accounting", "accounting": artifact(path, run),
            "service_result": saved["Result"], "exit_status": saved["ExecMainStatus"],
            "controller_error": read(error) if error.exists() else None}


def summarize(run, pin, output):
    frozen = read(run / "freeze.json", pin)
    stop = settled_stop(run, pin, frozen)
    lock, hold = check_admissions(run, pin, frozen)
    slots, receipts = reduce_all(run, frozen, pin, replay=True)
    evidence_errors = [r["id"] for r in receipts.values() if r.get("error")]
    formal = [s for s in slots if s["stage"] != "probe"]
    reduced = {s["id"]: receipts[s["id"]] for s in formal if s["id"] in receipts}
    candidates = frozen["protocol"]["candidate_order"]
    analysis = analyze(formal, reduced, candidates, **({"selected": lock["selected"]} if lock else {}))
    if lock and {k: lock[k] for k in analysis["selection"]} != analysis["selection"]:
        raise ValueError("Fresh independent verification changed the original screen selection or its inputs")
    if not lock and hold:
        raise ValueError("A holdout was admitted without a locked method")
    verification = {
        "admitted_with_probe": len(slots),
        "attempted_with_probe": sum((run / "games" / s["id"]).is_dir() for s in slots),
        "completed_receipts_with_probe": sum((run / "games" / s["id"] / "receipt.json").is_file() for s in slots),
        "verified_with_probe": sum(r["verified"] for r in receipts.values()),
        "unverified_reasons": dict(Counter(receipts.get(s["id"], {}).get("reason", "not_started")
                                           for s in slots if not receipts.get(s["id"], {}).get("verified"))),
        "verification_errors": evidence_errors,
    }
    create(output, {"schema": "kyu_joint_summary_v1", **clock_identity(), "freeze_sha256": pin,
                    "verification": verification, "analysis": analysis, "production_stop": stop,
                    "screen_lock": lock, "confirmation_budget": hold,
                    "admissions": [artifact(p, run) for p in sorted((run / "schedules").glob("*.json"))],
                    "original_games": [receipts.get(s["id"], {"id": s["id"], "outcome": "U",
                                       "reason": "not_started", "verified": False}) for s in slots]})
    print(verification, analysis["confirmation"]["verdict"], fingerprint(output), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--freeze-sha256", required=True)
    a = p.parse_args()
    summarize(a.run.resolve(), a.freeze_sha256, a.output)
