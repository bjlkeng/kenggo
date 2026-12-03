"""Verify the frozen calibration waves and score every admitted game."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

from kenggo.calibration_statistics import cell_summary, choose_arm, confirmation_verdict, paired_difference
from kenggo.calibration_study import batch_folder, load, make_plan, verify_schedule
from kenggo.checkpoints import file_hash, json_hash, read_json
from kenggo.continuation_data import read, reference
from kenggo.go import digest


def human_results(root, frozen, cfg):
    sample = read(frozen["sample"])
    done = load(batch_folder(root, "human", 0) / "done.json")
    if read(done["plan"]) != make_plan(cfg, {}, "human", 0):
        raise ValueError("Human jobs differ from the frozen plan")
    result = {}
    for entry in done["jobs"]:
        rank, ref = entry["name"], entry["result"]
        if rank in result or rank not in cfg["ranks"]:
            raise ValueError("Unexpected or duplicate human rank")
        if entry["status"] != "completed" or ref is None:
            result[rank] = {"result": None, "overall": {}, "cohorts": {}, "positions": 0, "games": 0}
            continue
        report = read(ref)
        rows = Path(ref["path"]).with_name("rows.jsonl")
        if (report["rank"] != rank or report["configurations"] != cfg["arms"]
                or report["inputs"] != cfg["development"] or report["checkpoint"] != sample["checkpoint"]
                or report["seed"] != cfg["imitation_seed"] or report["sample_sha256"] != json_hash(sample)
                or report["selection_sha256"] != json_hash(sample["ranks"][rank]["positions"])
                or report["row_file_sha256"] != file_hash(rows)
                or report["positions"] != len(sample["ranks"][rank]["positions"])):
            raise ValueError("Human evidence does not match its frozen sample, checkpoint or search settings")
        result[rank] = {k: report[k] for k in ("overall", "cohorts", "positions", "games")}
        result[rank].update(result=ref, rows=reference(rows))
    if result.keys() != set(cfg["ranks"]):
        raise ValueError("Human evidence omitted a scheduled rank")
    return result


def verified_outcome(row, slot, authorization, deep):
    if row["slot"] != slot or row["color"] != slot["candidate_color"]:
        raise ValueError("Game outcome differs from its scheduled slot")
    if not row["verified"]:
        if row["result"] != "U":
            raise ValueError("Unverified game received a score")
        return "U"
    native = row["native"]
    pins = authorization["records"][slot["id"]]
    if (row["record"]["sha256"] != pins["record_sha256"] or row["sgf"]["sha256"] != pins["sgf_sha256"]
            or row["actual_actions"] != native["actions"] or native["native_call"]["kind"] != "native"
            or row["result"] != ("U" if row["fault"] else row["native_result"])):
        raise ValueError("Outcome is not bound to its native replay or originals")
    if deep:
        from kenggo.history16_review import board_frames
        record = read(row["record"])
        raw_sgf = Path(row["sgf"]["path"]).read_bytes()
        if sha256(raw_sgf).hexdigest() != pins["sgf_sha256"]:
            raise ValueError("Original SGF changed")
        first, moves = record["state"]["initial"], record["state"]["moves"]
        query = {"mode": "history", "board": first["board"], "to_play": first["to_play"],
                 "captures": {"B": first["captured_black"], "W": first["captured_white"]},
                 "include_legal_mask": True, "moves": [{"color": c, "action": a} for c, a in moves]}
        if (record["slot"] != slot or native["snapshot"] != record["snapshot"]
                or native["native_call"]["query_sha256"] != json_hash(query)
                or row["native_result"] != record["result"] or row["original_reason"] != record["reason"]
                or row["fault"] != (record["fault"] is not None or record["behavior"]["runtime_failure"] is True)
                or len(board_frames(record, raw_sgf)[0]) != native["actions"]):
            raise ValueError("Saved receipt differs from the original game or native history query")
    return row["result"]


def read_pair(entry, spec, frozen, cfg, profile_pin, deep=False):
    ref = entry["result"] or entry["partial"]
    if ref is None and not entry["slots"]:
        return [], False
    slot_meta = {"schema", "rank", "arm", "settings", "seed", "source", "schedule", "authorization"}
    receipts = [read(r) for r in entry["slots"]]
    data = read(ref) if ref is not None else None
    if data is None:
        # A hard stop can leave the first native-verified slot before the pair-level snapshot.
        data = {**receipts[0], "games": [], "errors": []}
    if (data["source"] != frozen["source"] or data["rank"] != spec["rank"] or data["arm"] != spec["arm"]
            or data["seed"] != spec["seed"] or data["settings"] != cfg["arms"][spec["arm"]]):
        raise ValueError("Pair data belongs to another seed, source, rank or configuration")
    schedule = read(data["schedule"])
    verify_schedule(schedule, spec, profile_pin)
    auth = read(data["authorization"]) if data["authorization"] else None
    if auth and (auth["source"] != frozen["source"] or auth["schedule_sha256"] != digest(schedule)
                 or auth["provenance_sha256"] != json_hash(schedule["provenance"])
                 or auth["config_file_sha256"] != json_hash(schedule["provenance"]["calibration"])):
        raise ValueError("Invalid pair authorization")
    indexed = {s["id"]: s for s in schedule["slots"]}
    rows = {r["slot"]["id"]: r for r in data["games"]}
    if len(rows) != len(data["games"]) or rows.keys() - indexed.keys():
        raise ValueError("Duplicate or extra replayed slot")
    for item in receipts:
        if (item["schedule"] != data["schedule"] or item["authorization"] != data["authorization"]
                or item["source"] != data["source"] or item["rank"] != spec["rank"] or item["arm"] != spec["arm"]
                or item["seed"] != spec["seed"] or item["settings"] != data["settings"]):
            raise ValueError("Incremental slot receipt differs from the frozen pair")
        r = {k: v for k, v in item.items() if k not in slot_meta}
        sid = r["slot"]["id"]
        if sid not in indexed or not r["verified"] or (sid in rows and rows[sid]["verified"] and rows[sid] != r):
            raise ValueError("Conflicting incremental native slot")
        rows[sid] = r
    for sid, row in rows.items():
        verified_outcome(row, indexed[sid], auth, deep)
    return list(rows.values()), entry["status"] == "completed" and not data["errors"]


def phase_results(root, phase, frozen, cfg, chosen=None, *, deep=False):
    closed = load(root / (phase + "-closed.json"))
    profiles, seeds = read(frozen["profiles"]), read(frozen["seeds"])
    scores = {rank: {arm: [] for arm in (cfg["arm_order"] if chosen is None else [chosen[rank]])} for rank in cfg["ranks"]}
    tally = {rank: {a: Counter() for a in cells} for rank, cells in scores.items()}
    games = []
    for wave, ref in enumerate(closed["waves"], 1):
        done = read(ref)
        plan = read(done["plan"])
        if plan != make_plan(cfg, seeds, phase, wave, chosen):
            raise ValueError("Wave differs from frozen seed pool or selections")
        jobs = {e["name"]: e for e in done["jobs"]}
        if len(jobs) != len(done["jobs"]) or jobs.keys() != {s["name"] for s in plan["jobs"]}:
            raise ValueError("Wave lost or duplicated a scheduled pair")
        for spec in plan["jobs"]:
            rank, arm = spec["rank"], spec["arm"]
            rows, good = read_pair(jobs[spec["name"]], spec, frozen, cfg, profiles[rank][arm], deep)
            colors = {r["color"]: r for r in rows}
            if len(colors) != len(rows):
                raise ValueError("Pair repeated a candidate color")
            counts = tally[rank][arm]
            counts["failed_jobs"] += not good
            pair = {}
            for color in ("B", "W"):
                row = colors.get(color)
                if row is None:
                    row = {"verified": False, "result": "U", "reason": "missing_or_unverified", "record": None, "sgf": None}
                verified = row["verified"]
                if verified:
                    pair[color] = row["result"]
                counts["verified"] += verified
                counts["faults"] += bool(row.get("fault"))
                for key in ("candidate_moves", "policy_calls", "score_queries", "decision_wall_seconds", "decision_cpu_seconds"):
                    counts[key] += row.get(key, 0)
                counts["changed_top"] += row.get("changed_top") or 0
                counts["capped"] += bool(row.get("capped"))
                if row["result"] == "U":
                    counts["U/" + row["reason"]] += 1
                games.append({"wave": wave, "rank": rank, "arm": arm, "color": color,
                              "seed": spec["seed"], **{k: row[k] for k in ("verified", "result", "reason", "record", "sgf")}})
            scores[rank][arm].append(pair)
    cells = {}
    for rank, arms in scores.items():
        cells[rank] = {}
        for arm, pairs in arms.items():
            counts = tally[rank][arm]
            cell = cell_summary(pairs, cfg["bootstrap_seed"])
            cell["arm"] = arm
            cell["eligible"] = bool(pairs) and counts["verified"] == len(pairs)*2 and not counts["faults"] and not counts["failed_jobs"]
            cell["coverage"] = {"verified": counts["verified"], "missing_or_unverified": len(pairs)*2-counts["verified"],
                                "faults": counts["faults"], "failed_jobs": counts["failed_jobs"]}
            cell["measurements"] = dict(counts)
            cells[rank][arm] = cell
    return cells, scores, games


def select(root, frozen):
    cfg = read(frozen["config"])
    human = human_results(root, frozen, cfg)
    cells, _, _ = phase_results(root, "screen", frozen, cfg)
    decisions = {}
    for rank in cfg["ranks"]:
        agreement = {a: h["agreement"]["estimate"] for a, h in human[rank]["overall"].items()}
        decisions[rank] = choose_arm(cells[rank], agreement, cfg["arm_order"])
    return {"schema": "kyu_calibration_selection_v1", "screen_stage": reference(root / "screen-closed.json"),
            "human_stage": reference(batch_folder(root, "human", 0) / "done.json"), "decisions": decisions,
            "selected": {rank: d["confirmation_arm"] for rank, d in decisions.items()}}


def final_summary(root, freeze_pin):
    root = Path(root).resolve()
    frozen = read_json(root / "freeze.json", freeze_pin)
    cfg = read(frozen["config"])
    stop = load(root / "production-stop.json")
    if stop["freeze_sha256"] != freeze_pin or stop["gpu_seconds"] != 0:
        raise ValueError("Missing original production-stop evidence")
    selection = read(stop["selection"])
    if selection != select(root, frozen):
        raise ValueError("Final selection differs from the original screening decision")
    for phase, ref in zip(("screen", "confirmation"), stop["stages"], strict=True):
        if read(ref) != load(root / (phase + "-closed.json")):
            raise ValueError("Stage differs from the stop receipt")
    human = human_results(root, frozen, cfg)
    screen, matched_scores, screen_games = phase_results(root, "screen", frozen, cfg, deep=True)
    holdout, _, held_games = phase_results(root, "confirmation", frozen, cfg, selection["selected"], deep=True)
    verdicts, contrasts = {}, {}
    for rank in cfg["ranks"]:
        arm = selection["selected"][rank]
        verdicts[rank] = confirmation_verdict(selection["decisions"][rank], holdout[rank][arm])
        contrasts[rank] = {a: {baseline: paired_difference(matched_scores[rank][a], matched_scores[rank][baseline],
                                    cfg["bootstrap_seed"]) for baseline in ("raw", "greedy") if a != baseline}
                           for a in cfg["arm_order"]}
    return {"schema": "kyu_calibration_results_v1", "source": frozen["source"], "freeze": reference(root / "freeze.json"),
            "config": frozen["config"], "selection": selection, "stop": reference(root / "production-stop.json"),
            "screen": screen, "confirmation": holdout, "human": human, "verdicts": verdicts, "contrasts": contrasts,
            "games": {"screen": screen_games, "confirmation": held_games}}
