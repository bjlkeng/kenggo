"""Summarize native-replayed search games and the frozen common-position comparison."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from kenggo.checkpoints import file_hash, json_hash, read_json, save_json
from kenggo.continuation_data import read, reference
from kenggo.go import digest
from kenggo.match_statistics import summarize
from kenggo.rollout_imitation import summarize_imitation
from kenggo.rollout_pilot import BUDGET_ID, block_schedule


def _read(path):
    return json.loads(Path(path).read_text())


def _block_evidence(root, name, full, frozen, freeze_pin, config):
    folder = root / name
    schedule = block_schedule(full, name)
    job = _read(folder / "job.json")
    cmd = job["command"]
    if (job["status"] not in ("completed", "failed") or job["run_id"] != name or job["device"] is not None
            or cmd[1:] != ["-m", "kenggo.rollout_pilot", "worker", str(root), freeze_pin, name]):
        raise ValueError("Incomplete or unrelated match job")
    evidence = folder / "worker/verification.json"
    if not evidence.exists():
        if job["status"] != "failed":
            raise ValueError("A successful match job must publish verification")
        return {}, [{"stage": "worker", "error": job["reason"]}], {"job": reference(folder / "job.json")}
    verified = _read(evidence)
    auth_path = folder / "worker/evidence_authorization.json"
    auth = read_json(auth_path, verified["authorization_sha256"])
    match_dir = folder / "worker/matches"
    if (_read(match_dir / "schedule.json") != schedule or verified["schedule_sha256"] != json_hash(schedule)
            or auth["schedule_sha256"] != digest(schedule) or auth["source"] != frozen["source"]
            or verified["source"] != frozen["source"] or auth["config_file_sha256"] != json_hash(config)
            or auth["provenance_sha256"] != json_hash(schedule["provenance"])
            or auth["schedule_file_sha256"] != file_hash(match_dir / "schedule.json")
            or not set(verified["verified"]) <= auth["records"].keys()
            or not set(auth["records"]) <= {s["id"] for s in schedule["slots"]}):
        raise ValueError("Native receipts, schedule, configuration or authorization differ")
    records = {}
    for slot in schedule["slots"]:
        sid = slot["id"]
        if sid not in verified["verified"]:
            continue
        pins, native = auth["records"][sid], verified["verified"][sid]
        rec = {"path": str(match_dir / (sid + ".json")), "sha256": pins["record_sha256"]}
        record = read(rec)
        sgf = {"path": str(match_dir / (sid + ".sgf")), "sha256": pins["sgf_sha256"]}
        first, moves = record["state"]["initial"], record["state"]["moves"]
        native_request = {"mode": "history", "board": first["board"], "to_play": first["to_play"],
            "captures": {"B": first["captured_black"], "W": first["captured_white"]}, "include_legal_mask": True,
            "moves": [{"color": c, "action": a} for c, a in moves]}
        if (record["slot"] != slot or record["snapshot"] != native["snapshot"]
                or native["actions"] != record["actual_actions"] or len(moves) != native["actions"]
                or native["native_call"]["kind"] != "native"
                or native["native_call"]["query_sha256"] != json_hash(native_request)
                or record["sgf_sha256"] != sgf["sha256"] or file_hash(sgf["path"]) != sgf["sha256"]):
            raise ValueError("Verified game, native query or SGF differs from its replay receipt")
        records[sid] = (record, rec, sgf)
    return records, verified["errors"], {"job": reference(folder / "job.json"),
        "verification": reference(evidence), "authorization": reference(auth_path)}


def _measurements(decisions, records, faults):
    search = [d["search"] for d in decisions if "search" in d]
    wall = [d["cost"]["wall_seconds"] for d in decisions]
    policy = sum(d["network_calls"] for d in decisions)
    queries = sum(t["score_queries"] for t in search)
    n = len(decisions)
    passes = Counter(v["verdict"] for record in records for v in record["candidate_passes"])
    return {"candidate_moves": n, "runtime_fault_games": faults, "verified_games": len(records),
            "median_game_actions": float(np.median([r["actual_actions"] for r in records])) if records else None,
            "candidate_pass_verdicts": {k: passes[k] for k in ("acceptable", "premature", "unjudgeable")},
            "capped_games": sum(r["behavior"]["cap"] is True for r in records),
            "ending_kinds": dict(Counter(str(r["outcome_kind"]) for r in records)), "policy_calls": policy, "score_queries": queries,
            "mean_policy_calls": policy / n if n else None, "mean_score_queries": queries / n if n else None,
            "median_decision_seconds": float(np.median(wall)) if n else None,
            "p95_decision_seconds": float(np.quantile(wall, .95)) if n else None,
            "mean_decision_cpu_seconds": sum(d["cost"]["cpu_seconds"] for d in decisions) / n if n else None,
            "mean_prior_mass": sum(t["prior_mass"] for t in search) / len(search) if search else None,
            "changed_greedy_fraction": sum(d["action"] != d["search"]["candidates"][0]["action"]
                for d in decisions if "search" in d) / len(search) if search else None,
            "simulations": sum(t["simulations"] for t in search),
            **{key: sum(t[key] for t in search) for key in ("exact_leaves", "prepass_estimates", "truncated_estimates")}}


def _imitation(root, frozen, config, freeze_pin):
    folder = root / "imitation"
    job = _read(folder / "job.json")
    if (job["status"] != "completed" or job["device"] is not None
            or job["command"][1:] != ["-m", "kenggo.rollout_pilot", "worker", str(root), freeze_pin, "imitation"]):
        raise ValueError("The frozen imitation comparison did not complete")
    measured = folder / "worker/summary.json"
    data = _read(measured)
    row_file = folder / "worker/rows.jsonl"
    if file_hash(row_file) != data["row_file_sha256"]:
        raise ValueError("Imitation rows changed")
    rows = [json.loads(line) for line in row_file.read_text().splitlines()]
    positions = read(frozen["positions"])
    names = ["scope", "game", "row_key", "row", "rank", "ply"]
    if (data["inputs"] != config["development_inputs"] or data["selection_sha256"] != json_hash(positions)
            or [{k: r[k] for k in names} for r in rows] != positions
            or data["seed"] != config["imitation_seed"] or data["bootstrap_seed"] != config["bootstrap_seed"]):
        raise ValueError("Imitation rows or seeds differ from the frozen sample")
    recomputed = summarize_imitation(rows, config["bootstrap_seed"])
    if any(data[key] != value for key, value in recomputed.items()):
        raise ValueError("Saved imitation statistics differ from the game-weighted paired rows")
    changes = {}
    for budget in config["simulation_budgets"]:
        arm = f"mcts{budget}"
        counts = Counter()
        for row in rows:
            human = row["human_action"]
            greedy = row["arms"]["greedy"]["action"]
            search = row["arms"][arm]
            counts["positions"] += 1
            counts["human_in_shortlist"] += human in {edge["action"] for edge in search["candidates"]}
            counts["overrode_matching_top_move"] += greedy == human and search["action"] != human
            counts["recovered_human_move"] += greedy != human and search["action"] == human
        changes[arm] = dict(counts)
    return data, reference(measured), changes


def summarize_run(root, freeze_pin, production_resources, production_pin):
    root = Path(root).resolve()
    frozen = read_json(root / "freeze.json", freeze_pin)
    config, schedule = read(frozen["config"]), read(frozen["schedule"])
    ledger = read_json(production_resources, production_pin)
    live = _read(root / "resources.json")
    stop = _read(root / "production-stop.json")
    names = ["imitation", *frozen["blocks"]]
    expected = {"coordination", "preflight", *names}
    charged = {entry["run_id"]: entry["outcome"] for entry in ledger["entries"]}
    launch = _read(root / "production-launch.json")
    if (ledger["reservations"] or ledger["budget_breached"] or ledger["gpu_seconds"] != 0
            or ledger["budget_id"] != BUDGET_ID or live["budget_id"] != BUDGET_ID
            or live["entries"][:len(ledger["entries"])] != ledger["entries"]
            or launch != {"freeze_sha256": freeze_pin, "workers": names}
            or not expected <= charged.keys() <= expected | {b + "-supplement" for b in frozen["blocks"]}
            or charged["preflight"] != "completed" or set(stop["workers"]) != set(names)
            or any(status != _read(root / name / "job.json")["status"] or status != charged[name]
                   for name, status in stop["workers"].items())):
        raise ValueError("Expected a settled, exclusively launched production snapshot")
    verified, errors, evidence = {}, [], {}
    for block in frozen["blocks"]:
        entries, failures, refs = _block_evidence(root, block, schedule, frozen, freeze_pin, config)
        verified.update(entries)
        errors.extend({"block": block, **e} for e in failures)
        evidence[block] = refs
    it, imitation_ref, choice_changes = _imitation(root, frozen, config, freeze_pin)
    games, scores = [], {}
    samples, by_arm, faults = defaultdict(list), defaultdict(list), Counter()
    for slot in schedule["slots"]:
        sid, arm = slot["id"], slot["arm"]
        g = {"slot": slot, "verified": sid in verified, "result": "U", "reason": "missing_or_unverified",
             "record": None, "sgf": None}
        if sid in verified:
            record, rec, sgf = verified[sid]
            fault = record["fault"] is not None or record["behavior"]["runtime_failure"] is True
            faults[arm] += int(fault)
            by_arm[arm].append(record)
            result = "U" if fault else record["result"]
            reason = "runtime_or_infrastructure_fault: " + record["reason"] if fault else record["reason"]
            g.update(result=result, reason=reason, record=rec, sgf=sgf)
            scores[sid] = {"result": result, "reason": reason, "behavior": record["behavior"]}
            samples[arm].extend(d for d in record["decisions"] if d["color"] == slot["candidate_color"]
                                and d["move_index"] < record["actual_actions"] and type(d["action"]) is int)
        games.append(g)
    stats = summarize(schedule, scores, bootstrap_seed=config["bootstrap_seed"])
    greedy = summarize(dict(schedule, control_arm="greedy"), scores, bootstrap_seed=config["bootstrap_seed"])
    metrics = {a: _measurements(samples[a], by_arm[a], faults[a]) for a in schedule["arms"]}
    eligible = []
    for arm in (a for a in schedule["arms"] if a.startswith("mcts")):
        if (not errors and len(verified) == len(games) and sum(faults.values()) == 0
                and all(s["comparisons"][arm]["interval"][0] > config["minimum_match_gain"] for s in (stats, greedy))
                and it["overall"][arm]["paired_difference_vs_greedy"]["interval"][0] >= -config["maximum_agreement_loss"]):
            eligible.append(arm)
    choice = None
    decision = "No tested search budget cleared the paired strength and human-move agreement criteria for follow-up."
    if eligible:
        if all(metrics[a]["mean_decision_cpu_seconds"] is not None for a in eligible):
            choice = min(eligible, key=lambda a: (metrics[a]["mean_decision_cpu_seconds"], int(a[4:])))
            decision = f"{choice[4:]} simulations met the pilot criteria at the lowest measured decision CPU cost."
        else:
            choice = min(eligible, key=lambda a: int(a[4:]))
            decision = f"{choice[4:]} was the smallest qualifying simulation budget. Some decision timings were unavailable."
    inputs = read(config["development_inputs"])
    return {"schema": "rollout_pilot_results_v1", "source": frozen["source"], "freeze": reference(root / "freeze.json"),
            "config": frozen["config"], "schedule": frozen["schedule"], "positions": frozen["positions"],
            "inputs": {"source_model": inputs["source_manifest"], "previous_diagnostics": config["previous_diagnostics"],
                       "checkpoint": inputs["checkpoint"]},
            "evidence": evidence, "errors": errors, "stats": stats, "stats_vs_greedy": greedy,
            "games": games, "metrics": metrics, "imitation": imitation_ref, "imitation_choice_changes": choice_changes,
            "eligible": eligible,
            "choice": choice, "decision": decision, "costs": {"cpu_seconds": math.fsum(e["cpu_seconds"] for e in ledger["entries"]),
            "gpu_seconds": 0, "snapshot": reference(production_resources)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--resources-sha256", required=True)
    args = parser.parse_args()
    data = summarize_run(args.run, args.freeze_sha256, args.resources, args.resources_sha256)
    print(save_json(args.output, data))


if __name__ == "__main__":
    main()
