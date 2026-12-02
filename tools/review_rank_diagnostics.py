"""Export the three frozen rank diagnostics from saved evidence."""

import argparse
import json
from pathlib import Path
from statistics import median

from kenggo.checkpoints import json_hash, read_json, save_json
from kenggo.continuation_data import read, reference
from kenggo.history16_review import require
from kenggo.learning_review import build, insert, normalize
from kenggo.own_rank_review import learning_data
from kenggo.rank_diagnostic_results import audit_results, common_matches, saved_rows, swap_results


def audit_groups(games):
    groups = []
    for rank, outcome in (("12k", "W"), ("12k", "L"), ("1k", "U")):
        for color in ("both", "B", "W"):
            group = [g for g in games if (g["rank"], g["outcome"]) == (rank, outcome)
                     and color in ("both", g["color"])]
            before = [g["pre_pass_lead"] for g in group if g["pre_pass_lead"] is not None]
            after = [g["post_pass_lead"] - g["pre_pass_lead"] for g in group if g["post_pass_lead"] is not None]
            windows = [g for g in group if g["first_drop"]]
            groups.append({"rank": rank, "outcome": outcome, "color": color, "games": len(group),
                           "drops": len(windows), "by_100": sum(g["first_drop"][1] <= 100 for g in windows),
                           "pre_pass": median(before) if before else None,
                           "pre_pass_count": len(before), "behind": sum(v < 0 for v in before),
                           "pass_change": median(after) if after else None, "after_pass_count": len(after),
                           "worst": {s: median(g["worst"][s]["mover_loss"] for g in windows) if windows else None
                                     for s in ("learned", "human_sl")}})
    return groups


def export(root, output, inputs_hash):
    root, output = Path(root).resolve(), Path(output).resolve()
    index = output.with_suffix(".manifest.json")
    require(not output.exists() and not index.exists(), "Use unused review paths")
    frozen = root / "frozen-inputs-v1.json"
    spec = read_json(frozen, inputs_hash)
    allowance = json.loads((root / "allowance.json").read_text())
    require(allowance["manifest"] == inputs_hash and spec["schema"] == "e2_rank_diagnostic_inputs_v1",
            "Production allowance does not bind the frozen diagnostic")
    parent = read(spec["source_manifest"])
    parent_data = learning_data(parent["summary"])
    require(parent_data["trial"]["selected"]["sha256"] == spec["checkpoint"]["sha256"],
            "Parent learning curves belong to another checkpoint")
    jobs = {stage: reference(root / stage / "job.json") for stage in ("12k", "6k", "1k", "swaps", "audit")}
    require(all(read(j)["status"] in ("completed", "failed", "partial") for j in jobs.values()),
            "Publication requires stopped production jobs")
    prepublication = reference(root / "prepublication-resources-v1.json")
    ledger = read(prepublication)
    require(ledger["budget_id"] == allowance["budget_id"] and not ledger["reservations"]
            and not ledger["budget_breached"], "Production costs must be settled before publication")
    requests = {}
    for rank in spec["learned_ranks"]:
        schedule = json.loads((root / (rank + "-schedule.json")).read_text())
        provenance = schedule["provenance"]
        requests[rank] = {"path": str(root / (rank + "-request.json")), "sha256": provenance["request_sha256"]}
        request = read(requests[rank])
        require(request["rank"] == rank and request["phase"] == "sample"
                and provenance["source"] == allowance["source"]
                and request["source_revision"] == allowance["source"]["commit"],
                "The match request must bind the scheduled rank and production source")
    common_request = read(requests["12k"])
    games = audit_results(spec, saved_rows(root / "audit", inputs_hash, common_request))
    for game in games:
        for kind in ("record", "sgf"):
            game[kind + "_uri"] = Path(game[kind]["path"]).resolve().as_uri()
    swaps = swap_results(spec, saved_rows(root / "swaps", inputs_hash, common_request))
    common = common_matches(root, spec)
    comparison = reference(root / "common_summary_v1.json")
    require(json_hash(common) == comparison["sha256"], "Paired results differ from the saved comparison")
    title = "How rank settings change raw Go play"
    evidence = {"frozen_inputs": reference(frozen), "allowance": reference(root / "allowance.json"),
                "parent": spec["source_manifest"], "checkpoint": spec["checkpoint"], "jobs": jobs,
                "paired_comparison": comparison, "match_requests": requests, "prepublication_costs": prepublication,
                "production_status": reference(root / "production-status.json"),
                "rows": {s: reference(root / s / "rows.jsonl") for s in ("audit", "swaps")}}
    source = {"bundle_id": inputs_hash, "input": reference(frozen), "title": title,
              "description": "Three evaluations of the selected target-rank checkpoint. This study trained zero updates.",
              "notes": ["Reuse of development data. Independent game units and frozen engine opponents."],
              "training": {}, "evaluations": {}}
    repository = Path(__file__).resolve().parents[1]
    data = {**source, "audit": games, "audit_groups": audit_groups(games), "swaps": swaps, "common": common,
            "seed": spec["bootstrap_seed"], "visits": spec["analysis_visits"], "source_review": parent["publication"],
            "report_uri": (repository / "reports/e2_rank_diagnostics_2026-12-02.md").as_uri(),
            "manifest_uri": (repository / "manifests/e2_rank_diagnostics_v1.json").as_uri(),
            "evidence": evidence, "prepublication_cpu_seconds": sum(e["cpu_seconds"] for e in ledger["entries"]),
            "window": [allowance["start_utc"], allowance["deadline_utc"]]}
    learning = build(parent_data, parent["history_catalog"]["path"])
    require(learning["catalog"]["sha256"] == parent["history_catalog"]["sha256"], "Historical catalog changed")
    previous = learning["runs"][-1]
    previous["current"] = False
    previous["title"] = "2 Dec · source checkpoint training"
    previous["description"] = parent_data["description"]
    previous["notes"] = parent_data["notes"]
    current = normalize(source, {k: source[k] for k in ("title", "description", "notes")})
    current["current"] = True
    learning["runs"].append(current)
    learning["history_sources"].append(parent["publication"])
    data["parent_learning_id"] = previous["id"]
    template = Path(__file__).with_name("rank_diagnostics_review.html")
    content = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    page = insert(template.read_text().replace("__RANK_DIAGNOSTICS__", content), learning)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as stream:
        stream.write(page)
    save_json(index, {"schema": "rank_diagnostic_review_v1", "page": reference(output), "evidence": evidence,
                      "common_evidence": common["inputs"], "history_catalog": learning["catalog"],
                      "historical_reviews": learning["history_sources"], "publisher": reference(__file__),
                      "template": reference(template), "inputs_sha256": inputs_hash})
    return reference(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.run, args.output, args.inputs_sha256)))
