"""Reconstruct a completed rank-gap stage from its original local pages, ZIPs and receipts."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import time
import zipfile

from kenggo import cached_coverage_audit as cached
from kenggo import canonical_data, e1_audit, expansion_source as remote, rank_gap_source as selection
from kenggo import kgs_admission, kgs_eligibility, sgf_audit
from kenggo.examples import replay_record
import collect_rank_gaps as collector


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def verify(run, stage):
    started = time.process_time()
    folder = run / stage
    source = collector.load(folder / "source.json")
    run_health = collector.load(run / "launch-health.json")
    plan = collector.read(run_health["plan"])
    config = collector.read(plan["config"])
    history = collector.read(plan["history"])
    freeze = collector.read(source["freeze"])
    if freeze["page_plan"] != run_health["plan"]:
        raise ValueError("Game freeze did not use the launched page plan")
    queries = {q["key"]:q for q in plan["pages"][stage]}
    log_path = cached.read_ref(source["requests"], json_data=False)
    log = lines(log_path)
    request_bytes = sum(r.get("bytes", 0) for r in log)
    if (source["costs"]["requests"], source["costs"]["response_bytes"]) != (len(log), request_bytes):
        raise ValueError("Network totals differ from the HTTP ledger")
    if len(log) > config["pilot" if stage == "pilot" else "total"]["requests"]:
        raise ValueError("Stage request limit exceeded")
    spacings = [z["start_offset_seconds"] - a["start_offset_seconds"] for a, z in zip(log, log[1:])]
    if spacings and min(spacings) < 5:
        raise ValueError("Archive requests were too close together")
    successful = {(r["url"], r.get("sha256")) for r in log if r.get("status") == 200 and not r.get("error")}
    for i, r in enumerate(log, 1):
        remote.allowed_url(r["url"])
        end = datetime.fromisoformat(r["started_utc"]) + timedelta(seconds=r["elapsed_seconds"])
        if r["sequence"] != i or end > remote.deadline(config["source_deadline_utc"]):
            raise ValueError("Request sequence or time outside the collection window")

    pages = collector.read(source["pages"])
    attempted = list(dict.fromkeys(p["key"] for p in pages))
    if attempted != list(queries)[:len(attempted)]:
        raise ValueError("Actual page order differs from the frozen plan")
    fresh = []
    invalid = {p["key"] for p in pages if "error" in p or "stop" in p}
    for page in pages:
        if "html" not in page:
            continue
        q = queries[page["key"]]
        body = cached.read_ref(page["html"], json_data=False).read_bytes()
        if (q["url"], page["html"]["sha256"]) not in successful:
            raise ValueError("Stored page does not match its successful HTTP receipt")
        if page["key"] not in invalid:
            fresh.extend(remote.parse_page(body,q))

    old_rows = list(selection.archive_rows(config))
    prior, old_bundles, prev_requests, prev_bytes = collector.prior_evidence(run, stage)
    available = history["cached_bundles"] | old_bundles
    new_rows = selection.candidate_rows(old_rows, fresh, history, available, (r["url"] for r in prior))
    bound = prior + collector.bind_results(new_rows, (*old_rows, *fresh))
    if [{k:v for k,v in r.items() if k != "result"} for r in bound] != freeze["games"] or bound != collector.read(source["bound_rows"]):
        raise ValueError("The frozen candidate list or its independently bound results changed")
    if (len(log) + prev_requests != source["cumulative_requests"] or request_bytes + prev_bytes != source["cumulative_bytes"]
            or source["cumulative_requests"] > config["total"]["requests"]
            or source["cumulative_bytes"] > config["total"]["response_bytes"]):
        raise ValueError("Cumulative request or byte accounting mismatch")
    bundles = collector.read(source["bundles"])
    routes = {r["page_key"].lower():r["bundle_url"] for r in bound}
    for key, ref in bundles.items():
        cached.read_ref(ref, maximum=8*1024**2, json_data=False)
        if key in available and ref != available[key]:
            raise ValueError("Cached ZIP differs from its pinned original")
        if key not in available and (routes[key], ref["sha256"]) not in successful:
            raise ValueError("New ZIP lacks its successful HTTP receipt")

    intake = run / (stage + "-intake")
    summary = collector.read(collector.load(run / (stage + "-analysis.json"))["summary"])
    for name,pin in summary["sha256"].items():
        if cached.file_hash(intake / name) != pin:
            raise ValueError("Admission evidence changed")
    decisions = lines(intake / "candidates.jsonl")
    if [r["url"] for r in bound] != [r["source_url"] for r in decisions]:
        raise ValueError("A frozen game is missing from the decision ledger")
    accepted = {r["source_url"]:r for r in decisions if r["status"]=="accepted"}
    accepted_records = lines(intake / "accepted.jsonl")
    if len(accepted_records) != len(accepted) or {r["source_url"] for r in accepted_records} != accepted.keys():
        raise ValueError("Accepted source identities disagree")
    by_id = {r["url"]:r for r in bound}
    prior_ids = {r["url"] for r in prior}
    old_ids, old_sgfs, old_sequences = (set(history[k]) for k in ("blocked_ids","blocked_sgfs","blocked_sequences"))
    groups = dict(history["groups"])
    seen_groups = set()
    for row in bound:
        for handle, group in cached.participants(row, groups):
            groups[handle] = group
            seen_groups.add(group)
    test_groups = set(history["split"]["test_groups"])
    exposure = kgs_eligibility.Exposure(kgs_eligibility.grouping_digest(groups),
        frozenset(seen_groups - test_groups), frozenset(old_ids), frozenset(old_sgfs),
        frozenset(old_sequences), frozenset())
    colors_by_pair = defaultdict(Counter)
    seen_signatures = [set(), set(), set()]
    pairs, gate, by_pair, cached_games = Counter(), Counter(), defaultdict(Counter), 0
    preexisting_zips = 0
    for saved in accepted_records:
        url, record = saved["source_url"], saved["record"]
        d, row = accepted[url], by_id[url]
        ref = bundles[row["page_key"].lower()]
        if row["page_key"].lower() in available:
            cached_games += 1
        if row["page_key"].lower() in history["cached_bundles"]:
            preexisting_zips += 1
        with zipfile.ZipFile(ref["path"]) as z:
            member = record["source"]["zip_member"]
            if e1_audit.member_key(member) != e1_audit.source_key(url):
                raise ValueError("Accepted game bound to a different ZIP member")
            data = z.read(member)
        archive_row = {k: row[k] for k in selection.BLIND_FIELDS}
        archive_row["result"] = row["result"]
        expected_source = {"source_url": url, "archive_path": ref["path"], "archive_sha256": ref["sha256"],
                           "zip_member": member, "sgf_sha256": sha256(data).hexdigest()}
        if record["source"] != expected_source:
            raise ValueError("Canonical provenance differs from the original ZIP")
        cached.header_check(data, archive_row, groups, test_groups)
        audit = sgf_audit.inspect_sgf(data, archive_row, kgs_eligibility.HISTORICAL_BOT_HANDLES)
        audit["source_url"] = url
        decision = kgs_admission.classify(audit, archive_row, groups, exposure)
        if not decision["training_eligible"] or decision != record["eligibility"]:
            raise ValueError("Accepted game differs from the historical KGS admission policy")
        rebuilt, _ = canonical_data.canonicalize(data, expected_source, archive_row)
        if (not rebuilt["replay_validated"] or rebuilt["structural_exclusions"] or canonical_data.digest(record) != saved["canonical_sha256"]
                or canonical_data.digest(rebuilt) != canonical_data.digest({k:record[k] for k in rebuilt})):
            raise ValueError("The canonical record does not match the original SGF")
        replay_record(rebuilt)
        signatures = (expected_source["sgf_sha256"], audit["sequence_fingerprint"], rebuilt["trajectory_sha256"])
        if signatures != (d["sgf_sha256"], d["audit_sequence_sha256"], d["trajectory_sha256"]):
            raise ValueError("Game fingerprints differ from the decision ledger")
        if url in old_ids or signatures[0] in old_sgfs or any(s in old_sequences for s in signatures[1:]):
            raise ValueError("A previously used or protected game was admitted")
        for v, seen in zip(signatures, seen_signatures):
            if v in seen:
                raise ValueError("Duplicate accepted record")
            seen.add(v)
        sides = cached.participants(row,history["groups"])
        partnership = tuple(sorted(g for _,g in sides))
        pairs[partnership] += 1
        role = cached.provisional_role(row,history["groups"],history["split"])
        colors = [c for c,(_,g) in zip(("B","W"),sides) if role == "train" or g in history["split"]["validation_groups"]]
        if role != saved["role"] or colors != saved["eligible_colors"]:
            raise ValueError("Accepted role or eligible movers disagree")
        cell = collector.color_cell(row)
        eligible_moves = sum(a["color"] in colors for a in rebuilt["actions"])
        if eligible_moves != d["eligible_moves"] or pairs[partnership] > 2:
            raise ValueError("Move count or repeated account pairing mismatch")
        colors_by_pair[cell[0]]["any" if cell[1] == "both" else cell[1]] += 1
        by_pair[cell[0]]["games"] += 1
        by_pair[cell[0]]["moves"] += eligible_moves
        if row["stage_discovered"] and cell[0] == "6k-7k" and (stage=="pilot" or url in prior_ids):
            gate[cell[1]] += 1
    for pair,cell in summary["by_pair"].items():
        expected_colors = ({"any": config["targets"][pair]} if pair == "8k-8k" else
                           {color: config["targets"][pair] // 2 for color in ("B", "W")})
        actual_colors = {color: colors_by_pair[pair][color] for color in expected_colors}
        if actual_colors != cell["accepted_by_color"] or any(actual_colors[c] > n for c, n in expected_colors.items()):
            raise ValueError("Reported stronger-player colors or quotas disagree")
        if (cell["accepted"],cell["eligible_moves"]) != (by_pair[pair]["games"],by_pair[pair]["moves"]):
            raise ValueError("Reported cell totals disagree")
    if stage=="pilot" and (summary["gate_discovered_by_color"]!={c:gate[c] for c in ("B","W")}
                             or summary["gate"] != (sum(gate.values()) >=5 and min(gate["B"],gate["W"])>=2)):
        raise ValueError("Pilot decision differs from independent replay")
    diagnostics = {}
    for pair in config["targets"]:
        selected = [d for d in decisions if d.get("pair")==pair]
        diagnostics[pair] = {
            "archive_candidates":len(selected), "pilot_or_expansion_listed":sum(d["stage_discovered"] for d in selected),
            "komi":dict(Counter(str(d.get("komi")) for d in selected)),
            "stronger_color":dict(Counter(d["stronger_color"] for d in selected)),
            "accepted_on_new_pages":sum(d["stage_discovered"] and d["status"]=="accepted" for d in selected),
            "candidate_colors_at_6_5":dict(Counter(d["stronger_color"] for d in selected if d.get("komi")==6.5)),
        }
    return {"schema":"rank_gap_independent_check_v1", "stage":stage, "pilot_gate_colors":dict(gate),
            "accepted_sgfs_replayed":len(accepted_records), "accepted_using_cached_or_prior_zip":cached_games,
            "accepted_using_preexisting_zip":preexisting_zips,"accepted_using_new_zip":len(accepted_records)-preexisting_zips,
            "cells":diagnostics, "pages_attempted":len(attempted), "pages_parsed":len(attempted)-len(invalid),
            "request_statuses":dict(Counter(str(r.get("status")) for r in log)),
            "minimum_seconds_between_requests":min(spacings,default=None),
            "first_request_utc":log[0]["started_utc"] if log else None,
            "last_response_utc":(datetime.fromisoformat(log[-1]["started_utc"]) + timedelta(seconds=log[-1]["elapsed_seconds"])).isoformat() if log else None,
            "cpu_seconds":time.process_time()-started}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot","expansion"))
    parser.add_argument("output",type=Path)
    parser.add_argument("--run",type=Path,default=collector.RUN)
    args = parser.parse_args()
    with collector.overall_window(args.run, "verify-" + args.stage):
        result = verify(args.run, args.stage)
        cached.save_json(args.output, result)
    print(json.dumps({k:result[k] for k in ("stage","pages_parsed","accepted_sgfs_replayed","pilot_gate_colors")}))
