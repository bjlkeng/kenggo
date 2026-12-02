"""Publish target-rank training and verified games from saved evidence only."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from kenggo.checkpoints import save_json
from kenggo.continuation_data import read, reference
from kenggo.history16_review import RANKS, rank_readout, require
from kenggo.learning_review import build, insert, read_review, source_pins
from kenggo.policy_review import VALUE_NOTE, _report, _trial


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "tools/own_rank_review.html"
HISTORY = ROOT / "configs/e2_own_rank_review_history_v1.json"
MODEL = {"blocks": 8, "channels": 128, "rank_conditioned": True,
         "history_input": 64, "history": 16, "target_rank_only": True}


def learning_data(summary_ref):
    summary = read(summary_ref)
    require(summary["schema"] == "e2_own_rank_study_v1" and summary["status"] == "completed",
            "Publish a completed target-rank study")
    require(len(summary["trials"]) == 1 and summary["trials"][0]["id"] == "target-rank-16",
            "Expected the single target-rank arm")
    details, training = _trial(summary["trials"][0])
    require(training is not None, "No committed training measurements")
    config = read(details["selected"]["config"])
    require(config["parameters"]["model"] == MODEL, "Selected model is not the exact target-rank configuration")
    best = min(training["validation_metrics"], key=lambda p: (p["validation"]["nll"], p["round"]))
    require(details["selected_round"] == best["round"] and details["selected_sampler_step"] >= 7813,
            "Selected trained checkpoint must minimize stopping NLL, with earlier ties")
    assessment = read(summary["assessments"]["target-rank-16"])
    require(assessment["checkpoint"]["sha256"] == details["selected"]["sha256"],
            "Assessment does not use the selected checkpoint")
    evaluations = {}
    for scope, ref in assessment["reports"].items():
        report = read(ref)
        scoped, full = _report(report["report"]), _report(report["all_rank_report"])
        scoped["excluded_rows"] = report["excluded_rank_rows"]
        full["review_scope"] = scoped
        evaluations[scope] = {"target-rank-16": {"metrics": full, "rows": report["evaluated_rows"], "evidence": ref}}
    return {"bundle_id": summary_ref["sha256"], "input": summary_ref,
        "title": "Target rank only: prediction and raw play",
        "description": f"One target-rank-only arm from E2 parent 156252; 3,999,997 fitting moves / 18,126 games. "
            f"{details['committed_epochs']} intervals and {details['completed_updates']:,} new updates run; "
            f"selected interval {details['selected_round']} at {details['selected_sampler_step']:,} new updates. "
            "Policy-only loss, one seed, 16 individual prior moves.",
        "default_scope": "review_scope", "notes": [VALUE_NOTE,
            "Warm start from earlier both-rank training. Unknown-opponent embedding contribution was folded "
            "into the metadata bias before removing opponent columns. New fitting, selection, assessment and "
            "play consume one rank only; shared source records retain both for provenance.",
            "Reused fixed development assessment: 539 games / 120,450 positions; "
            "111,591 positions in 12k–1d. Protected confirmation and final targets stay closed.",
            "Earlier E2/E3/history16 results are unmatched historical evidence, not gains for this run."],
        "training": {"target-rank-16": training}, "evaluations": evaluations, "trial": details}


def sources():
    return source_pins() + [reference(ROOT / "src/kenggo" / name) for name in
        ("own_rank_review.py", "history16_review.py", "policy_review.py")] + [reference(TEMPLATE)]


def render(data, output):
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = TEMPLATE.read_text().replace("__OWN_RANK_DATA__", encoded)
    page = insert(page, build(data, HISTORY))
    if data.get("inline_examples_only"):
        page = re.sub(r"<header>.*?</header>", "", page, flags=re.S)
        page = re.sub(r"<!doctype html>.*?<style>", "<style>", page, count=1, flags=re.S)
        page = page.replace("</head><body>", "").replace("</body></html>", "")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page)


def refresh(page_ref, output, *, compact=False):
    """Reuse checked board frames for a new presentation without more replay work."""
    output = Path(output).resolve()
    require(not output.exists() and not output.with_suffix(".manifest.json").exists(), "Use unused publication paths")
    data, _ = read_review(page_ref)
    manifest_ref = reference(Path(page_ref["path"]).with_suffix(".manifest.json"))
    manifest = read(manifest_ref)
    require(manifest["schema"] == "own_rank_review_v1" and manifest["page"] == page_ref,
            "Expected the pinned target-rank review")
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
                    source=sources(), compact_examples_only=compact)
    save_json(output.with_suffix(".manifest.json"), manifest)
    return reference(output)


def export(directory, output):
    directory, output = Path(directory).resolve(), Path(output).resolve()
    manifest_path = output.with_suffix(".manifest.json")
    require(not output.exists() and not manifest_path.exists(), "Use unused publication paths")
    summary_ref = reference(directory / "summary.json")
    summary = read(summary_ref)
    selection_ref = reference(directory / "selection.json")
    require(selection_ref == summary["selection_record"], "Selection record changed after production")
    selection = read(selection_ref)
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
    data["costs"] = {"scope": "Prepublication snapshot. Final costs and added entries are reconciled in "
        "manifests/e2_own_rank_v1.json; charges include conservative shutdown/setup/review bounds.",
        "snapshot": snapshot_ref, "cpu_seconds": sum(e["cpu_seconds"] for e in ledger["entries"]),
        "gpu_seconds": sum(e["gpu_seconds"] for e in ledger["entries"]), "entries": len(ledger["entries"])}
    render(data, output)
    manifest = {"schema": "own_rank_review_v1", "summary": summary_ref, "page": reference(output),
        "selection": selection_ref, "history_catalog": reference(HISTORY), "source": sources(),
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
