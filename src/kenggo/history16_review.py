"""Publish saved history16 measurements and legal board frames without inference."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import re

from sgfmill import sgf

from kenggo.checkpoints import file_hash, save_json
from kenggo.continuation_data import read, reference
from kenggo.go import Game, PASS, digest
from kenggo.learning_review import build, insert, read_review, source_pins
from kenggo.match_statistics import summarize
from kenggo.policy_review import VALUE_NOTE, _report, _trial


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "tools/history16_review.html"
HISTORY = ROOT / "configs/e3_history16_review_history_v1.json"
RANKS = ("12k", "9k", "6k", "3k", "1k")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def board_frames(record, raw_sgf):
    """Replay only original actions; empirical ending verdicts remain saved evidence."""
    state = record["state"]
    require(state["origin"] == "empty", "Expected an empty-board match")
    tree = sgf.Sgf_game.from_bytes(raw_sgf)
    actions = []
    for node in tree.get_main_sequence()[1:]:
        color, point = node.get_move()
        actions.append([color.upper(), PASS if point is None else (18 - point[0]) * 19 + point[1]])
    require(actions == state["moves"], "SGF actions differ from the saved state")
    game = Game.new(candidate_color=record["slot"]["candidate_color"])
    frames = []
    for color, action in actions:
        before = game.position.board
        game = game.play(color, action)
        frames.append([[i, stone] for i, stone in enumerate(game.position.board) if stone != before[i]])
    require(game.snapshot == record["snapshot"], "Legal board replay differs from the saved snapshot")
    require(len(actions) == record["actual_actions"], "Saved action count differs")
    return actions, frames


def first_examples(games):
    return {outcome: next((g["id"] for g in games if g["verified"] and g["result"] == outcome), None)
            for outcome in ("W", "L", "U")}


def rank_readout(summary_ref):
    result = read(summary_ref)
    root = Path(summary_ref["path"]).parent
    schedule_ref = {"path": str(root / "schedule.json"), "sha256": result["schedule_sha256"]}
    schedule = read(schedule_ref)
    authorization_ref = {"path": str(root / "evidence_authorization.json"),
                         "sha256": result["evidence_authorization_sha256"]}
    authorization = read(authorization_ref)
    require(authorization["schedule_sha256"] == digest(schedule), "Replay authorization schedule differs")
    scores_ref = {"path": str(root / "scores.json"), "sha256": result["scores_sha256"]}
    scores = read(scores_ref)
    verified = {g["slot_id"] for g in result["sgfs"] if g["replayed"]}
    require(len(verified) == result["records_replayed"], "Saved replay coverage differs")
    records, games, evidence = {}, [], []
    latencies = {"candidate": [], "opponent": []}
    calls = {side: {"known": 0, "unrecorded_decisions": 0} for side in latencies}
    for slot in schedule["slots"]:
        identity = slot["id"]
        game = {"id": identity, "rank": result["rank"], "phase": result["phase"],
                "candidate_color": slot["candidate_color"], "verified": identity in verified,
                "result": "U", "reason": "Missing or unverified record", "moves": [], "frames": []}
        if identity in verified:
            pins = authorization["records"][identity]
            record_ref = {"path": str(root / "matches" / (identity + ".json")),
                          "sha256": pins["record_sha256"]}
            record = read(record_ref)
            sgf_path = root / "matches" / (identity + ".sgf")
            require(record["slot"] == slot and record["sgf_sha256"] == pins["sgf_sha256"]
                    and file_hash(sgf_path) == pins["sgf_sha256"], "Verified record or SGF changed")
            moves, frames = board_frames(record, sgf_path.read_bytes())
            records[identity] = record
            game.update(moves=moves, frames=frames, result=record["result"], reason=record["reason"],
                outcome_kind=record["outcome_kind"], status=record["status"],
                margin_halfpoints=record["white_minus_black_halfpoints"], behavior=record["behavior"],
                passes=[{key: p[key] for key in ("move_index", "verdict", "method")}
                        for p in record["candidate_passes"]],
                sgf=sgf_path.resolve().as_uri(), record=Path(record_ref["path"]).resolve().as_uri())
            evidence.append({"id": identity, "record": record_ref,
                             "sgf": {"path": str(sgf_path), "sha256": pins["sgf_sha256"]}})
            for decision in record["decisions"]:
                side = "candidate" if decision["color"] == slot["candidate_color"] else "opponent"
                latencies[side].append(decision["cost"]["wall_seconds"])
                count = decision["network_calls"]
                if count is None:
                    calls[side]["unrecorded_decisions"] += 1
                else:
                    calls[side]["known"] += count
        games.append(game)
    require(set(records) == verified, "Replay set includes an unscheduled game")
    recomputed = summarize(schedule, records, bootstrap_seed=scores["bootstrap_seed"], resamples=10000)
    require(recomputed == scores == result["scores"], "Saved score statistics differ from verified records")
    measurements = {}
    for side, values in latencies.items():
        values.sort()
        measurements[side] = {"decisions": len(values), "median_seconds": statistics.median(values) if values else None,
            "p95_seconds": values[max(0, (95 * len(values) + 99) // 100 - 1)] if values else None,
            "network_calls": calls[side]}
    lengths = [len(g["moves"]) for g in games if g["verified"]]
    return {"rank": result["rank"], "phase": result["phase"], "summary": summary_ref,
        "schedule": schedule_ref, "authorization": authorization_ref, "scores_reference": scores_ref,
        "checkpoint": schedule["provenance"]["inputs"]["checkpoint"],
        "statistics": scores["arms"][result["arm"]], "bootstrap_seed": scores["bootstrap_seed"],
        "parity": result["descriptive_parity"], "behavior": result["behavior"], "costs": result["costs"],
        "errors": result["errors"], "games": games, "examples": first_examples(games), "evidence": evidence,
        "latency": measurements, "lengths": {"min": min(lengths) if lengths else None,
            "median": statistics.median(lengths) if lengths else None, "max": max(lengths) if lengths else None},
        "outcome_kinds": dict(Counter(r["outcome_kind"] or "none" for r in records.values())),
        "referee_network_calls": {
            "known": sum(r["cost"]["referee_network_calls"] or 0 for r in records.values()),
            "unrecorded_games": sum(r["cost"]["referee_network_calls"] is None for r in records.values())}}


def learning_data(summary_ref):
    summary = read(summary_ref)
    require(summary["schema"] == "e3_history16_study_v1" and summary["status"] == "completed",
            "Publish a completed history16 study")
    details, training = _trial(summary["trials"][0])
    require(training is not None, "No committed training measurements")
    evaluations = {}
    assessment = read(summary["assessments"]["history-16"])
    require(assessment["checkpoint"]["sha256"] == details["selected"]["sha256"],
            "Assessment does not use the selected checkpoint")
    for scope, ref in assessment["reports"].items():
        report = read(ref)
        scoped, full = _report(report["report"]), _report(report["all_rank_report"])
        scoped["excluded_rows"] = report["excluded_rank_rows"]
        full["review_scope"] = scoped
        evaluations[scope] = {"history-16": {"metrics": full, "rows": report["evaluated_rows"], "evidence": ref}}
    return {"bundle_id": summary_ref["sha256"], "input": summary_ref, "title": "16 prior moves and Human SL games",
        "description": "One owner-chosen 16-move arm from E2 parent 156252; 3,999,997 fitting moves / 18,126 games. "
            "17 intervals and 132,821 new updates run; selected interval 11 at 85,943 new updates. "
            "Policy-only loss, one seed, no history-window search.", "default_scope": "review_scope",
        "notes": [VALUE_NOTE, "Reused fixed development assessment: 539 games/120,450 positions; "
            "111,591 positions in 12k–1d. Protected confirmation and final targets stay closed.",
            "Earlier E2/E3 results are unmatched historical evidence, not gains for this run."],
        "training": {"history-16": training}, "evaluations": evaluations, "trial": details}


def render(data, output):
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = TEMPLATE.read_text().replace("__HISTORY16_DATA__", encoded)
    page = insert(page, build(data, HISTORY))
    if data.get("inline_examples_only"):
        page = re.sub(r"<header>.*?</header>", "", page, flags=re.S)
        page = re.sub(r"<!doctype html>.*?<style>", "<style>", page, count=1, flags=re.S)
        page = page.replace("</head><body>", "").replace("</body></html>", "")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page)


def refresh(page_ref, output, *, compact=False):
    """Version presentation changes from an already verified export; never replay games again."""
    output = Path(output).resolve()
    require(not output.exists() and not output.with_suffix(".manifest.json").exists(), "Use unused publication paths")
    data, _ = read_review(page_ref)
    manifest_ref = reference(Path(page_ref["path"]).with_suffix(".manifest.json"))
    manifest = read(manifest_ref)
    require(manifest["page"] == page_ref, "Source page differs from its manifest")
    if compact:
        data["inline_examples_only"] = True
        data["full_review"] = Path(page_ref["path"]).resolve().as_uri()
        for phase in ("ranks", "probe"):
            for item in data[phase].values():
                examples = set(item["examples"].values())
                item["games"] = [game for game in item["games"] if game["id"] in examples]
                item.pop("evidence", None)
    render(data, output)
    manifest.update(page=reference(output), previous_presentation=manifest_ref,
        source=source_pins() + [reference(Path(__file__)), reference(TEMPLATE)],
        compact_examples_only=compact)
    save_json(output.with_suffix(".manifest.json"), manifest)
    return reference(output)


def export(directory, output):
    directory, output = Path(directory).resolve(), Path(output).resolve()
    manifest_path = output.with_suffix(".manifest.json")
    require(not output.exists() and not manifest_path.exists(), "Use unused publication paths")
    summary_ref = reference(directory / "summary.json")
    summary = read(summary_ref)
    selection = json.loads((directory / "selection.json").read_text())
    require(selection["assessment_games_admitted"] and selection["trial"]["selected_new_updates"] >= 7813,
            "The selected checkpoint was not admitted")
    data = learning_data(summary_ref)
    require(selection["trial"]["selected"]["sha256"] == data["trial"]["selected"]["sha256"],
            "Selection differs from the training curve")
    data.update(ranks={}, probe={}, created_utc=datetime.now(timezone.utc).isoformat())
    for phase, target in (("sample", "ranks"), ("probe", "probe")):
        batch = read(summary["games_" + phase])
        for rank in RANKS:
            data[target][rank] = rank_readout(batch["ranks"][rank])
            require(data[target][rank]["checkpoint"]["sha256"] == data["trial"]["selected"]["sha256"],
                    "Game checkpoint differs from the selected checkpoint")
    snapshot_ref = reference(directory / "publication/prepublication-resources.json")
    ledger = read(snapshot_ref)
    require(not ledger["reservations"] and not ledger["budget_breached"], "Prepublication ledger is unsettled")
    data["costs"] = {"scope": "Prepublication snapshot; final costs and later checks are reconciled in the versioned manifest.",
        "snapshot": snapshot_ref, "cpu_seconds": sum(e["cpu_seconds"] for e in ledger["entries"]),
        "gpu_seconds": sum(e["gpu_seconds"] for e in ledger["entries"]), "entries": len(ledger["entries"])}
    render(data, output)
    manifest = {"schema": "history16_review_v1", "summary": summary_ref, "page": reference(output),
        "selection": reference(directory / "selection.json"), "history_catalog": reference(HISTORY),
        "source": source_pins() + [reference(Path(__file__)), reference(TEMPLATE)],
        "prepublication_costs": data["costs"], "verification": "Pinned production native replay verdicts; "
            "all record/SGF hashes, legal board frames, snapshot hashes and frozen score statistics checked again. "
            "No model inference, engine re-adjudication or training occurred.",
        "samples": {phase: {rank: {k: v for k, v in item.items() if k not in ("games", "behavior")}
                            for rank, item in data[phase].items()} for phase in ("ranks", "probe")}}
    save_json(manifest_path, manifest)
    return reference(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("output")
    parser.add_argument("--saved-page", action="store_true")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    if args.compact and not args.saved_page:
        parser.error("--compact requires --saved-page")
    result = (refresh(reference(args.study), args.output, compact=args.compact) if args.saved_page
              else export(args.study, args.output))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
