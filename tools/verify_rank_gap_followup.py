"""Reconstruct the follow-up intake and verify all accepted games directly from the original archives."""

import argparse
from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import tempfile
import time
import zipfile

from kenggo import cached_coverage_audit as cached
from kenggo import canonical_data, e1_audit, expansion_source as remote
from kenggo import kgs_admission, kgs_eligibility, rank_gap_followup as follow, rank_gap_intake as intake, sgf_audit
from kenggo.examples import replay_record
from collect_rank_gaps import bind_results
from continue_rank_gaps import legacy_missing


UNIT = "kenggo-kgs-rank-gap-followup-20261212.service"
INVOCATION = "87f124cb90064714b1ec05bd37817325"
PLAN_SHA = "a87577e28cda8bc121c346bb35950e536f8b27bda8849ee00fc87d4b9290bf84"


def load(path):
    return json.loads(path.read_bytes())


def settle(run):
    fields = ("MainPID", "CPUUsageNSec", "ControlGroup", "InvocationID", "NRestarts", "ExecMainStatus",
              "ActiveState", "SubState", "Result", "CPUAffinity", "ExecMainStartTimestampMonotonic",
              "ExecMainExitTimestampMonotonic", "ExecMainStartTimestamp", "ExecMainExitTimestamp")
    data = subprocess.check_output(["systemctl", "--user", "show", UNIT, "-p", ",".join(fields)], text=True)
    props = dict(line.split("=",1) for line in data.splitlines())
    if (props["MainPID"] != "0" or props["InvocationID"] != INVOCATION or props["NRestarts"] != "0"
            or props["CPUAffinity"] != "0-3 6-9" or props["SubState"] not in {"exited", "failed", "dead"}
            or not int(props["ExecMainExitTimestampMonotonic"]) or not int(props["CPUUsageNSec"])):
        raise ValueError("The original service has not settled with its expected identity")
    cgroup = props["ControlGroup"]
    procs = Path("/sys/fs/cgroup") / cgroup.lstrip("/") / "cgroup.procs"
    if cgroup and procs.exists() and procs.read_text().strip():
        raise ValueError("The original cgroup still has workers")
    cached.save_json(run/"service.json", {"unit":UNIT,"properties":props,"gpu_seconds":0,
                    "boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip()})


def verify_network(log, plan):
    if len(log) > plan["max_requests"] or sum(r.get("bytes", 0) for r in log) > plan["max_response_bytes"]:
        raise ValueError("Exceeded source limits")
    successful = set()
    for i, r in enumerate(log):
        remote.allowed_url(r["url"])
        if r["sequence"] != i+1 or (i and r["start_offset_seconds"] - log[i-1]["start_offset_seconds"]
                                    < plan["minimum_interval_seconds"]):
            raise ValueError("HTTP receipt sequence or request spacing changed")
        end = datetime.fromisoformat(r["started_utc"]) + timedelta(seconds=r["elapsed_seconds"])
        if end > remote.deadline(plan["source_deadline_utc"]):
            raise ValueError("Request ended after the source deadline")
        if r.get("status") == 200 and not r.get("error"):
            successful.add((r["url"], r["sha256"]))
    return successful


def original_pages(queries, logs, successful):
    attempted = list(dict.fromkeys(r["key"] for r in logs))
    if attempted != [q["key"] for q in queries[:len(attempted)]]:
        raise ValueError("Archive page order differs from the frozen plan")
    by_key = {q["key"]:q for q in queries}
    rows = []
    invalid = {r["key"] for r in logs if "error" in r or "stop" in r}
    for reading in logs:
        if "html" not in reading:
            continue
        query = by_key[reading["key"]]
        ref = reading["html"]
        if (query["url"],ref["sha256"]) not in successful:
            raise ValueError("Missing successful receipt for an original listing")
        page = cached.read_ref(ref, maximum=2*1024**2, json_data=False)
        if reading["key"] not in invalid:
            rows.extend(remote.parse_page(page.read_bytes(),query))
    return rows


def verify_original_games(bound, decisions, records, history, bundles):
    by_id = {row["url"]:row for row in bound}
    accepted = {d["source_url"]:d for d in decisions if d["status"] == "accepted"}
    if len(records) != len(accepted) or {r["source_url"] for r in records} != set(accepted):
        raise ValueError("Accepted record counts or source identities differ")
    groups = dict(history["groups"])
    discovered = set()
    for row in bound:
        for handle, group in cached.participants(row, groups):
            groups[handle] = group
            discovered.add(group)
    reserved = set(history["split"]["test_groups"])
    exposure = kgs_eligibility.Exposure(kgs_eligibility.grouping_digest(groups), frozenset(discovered-reserved),
        frozenset(history["blocked_ids"]), frozenset(history["blocked_sgfs"]), frozenset(history["blocked_sequences"]),
        frozenset())
    for saved in records:
        url = saved["source_url"]
        d, row = accepted[url], by_id[url]
        archive_row = {k: row[k] for k in intake.ARCHIVE_FIELDS if k in row}
        archive_row.update(archive_key=row["archive_key"], result=row["result"])
        normal, pin = saved["record"], bundles[row["archive_key"]]
        member = normal["source"]["zip_member"]
        if e1_audit.source_key(url) != e1_audit.member_key(member):
            raise ValueError("Accepted source URL and ZIP member differ")
        with zipfile.ZipFile(pin["path"]) as archive:
            original = archive.read(member)
        source = {"source_url":url,"archive_path":pin["path"],"archive_sha256":pin["sha256"],
                  "zip_member":member,"sgf_sha256":sha256(original).hexdigest()}
        if source != normal["source"]:
            raise ValueError("Accepted game has incorrect provenance")
        cached.header_check(original, archive_row, groups, reserved)
        audit = sgf_audit.inspect_sgf(original, archive_row, kgs_eligibility.HISTORICAL_BOT_HANDLES)
        audit["source_url"] = url
        admission = kgs_admission.classify(audit, archive_row, groups, exposure)
        if not admission["training_eligible"] or admission != normal["eligibility"]:
            raise ValueError("Original failed the KGS training eligibility check")
        rebuilt, _ = canonical_data.canonicalize(original, source, archive_row)
        if (rebuilt["structural_exclusions"] or not rebuilt["replay_validated"] or rebuilt["metadata"]["KM"] != 6.5
                or rebuilt["metadata"]["RU"] != "Japanese"
                or canonical_data.digest({**rebuilt,"eligibility":admission,"sealed_final":False}) != saved["canonical_sha256"]
                or canonical_data.digest(normal) != saved["canonical_sha256"]):
            raise ValueError("Original game differs from its canonical training record")
        replay_record(rebuilt)
        if (cached.provisional_role(row,groups,history["split"]) != "train" or saved["role"] != "train"
                or set(saved["eligible_colors"]) != {"B", "W"} or d["eligible_moves"] != len(rebuilt["actions"])
                or follow.color_cell(row) != (d["pair"],d["stronger_color"])):
            raise ValueError("Wrong split, recorded ranks, color or move count")


def verify(run, through=None):
    started = time.process_time()
    plan = follow.read({"path":str(run/"plan.json"), "sha256":PLAN_SHA})
    history, previous, old, cached_zips, old_plan = follow.old_evidence()
    base = list(previous)
    cache = history["cached_bundles"] | cached_zips
    if plan["pages"] != follow.page_plan(history,previous,old,old_plan):
        raise ValueError("Could not reproduce the account-month plan")
    stop = load(run/"source-stop.json") if through is None else None
    if stop is not None:
        service = load(run/"service.json")
        if service["properties"]["InvocationID"] != INVOCATION or stop["source_plan_sha256"] != PLAN_SHA:
            raise ValueError("Source and settled service do not match the frozen plan")
        log_path = cached.read_ref(stop["requests"], json_data=False)
    else:
        log_path = run/"network/requests.jsonl"
    log = follow.lines(log_path) if log_path.exists() else []
    receipts = sorted(run.glob("wave-*/receipt.json"))
    if through is not None:
        receipts = receipts[:through+1]
        if len(receipts) != through+1:
            raise ValueError("The requested wave has not finished")
        last = load(receipts[-1])["cumulative_source_costs"]
        log = log[:last["requests"] if last else 0]
    elif len(receipts) != len(list(run.glob("wave-*"))):
        raise ValueError("An interrupted wave needs reconstruction from its originals")
    successful = verify_network(log,plan)
    added = []
    new_sources = {}
    waves = []
    for i, path in enumerate(receipts):
        folder = run/f"wave-{i:02d}"
        receipt = load(path)
        if folder != path.parent or receipt["stage"] != i:
            raise ValueError("Missing or reordered wave")
        size = plan["wave_pages"]
        queries = plan["pages"][(i-1)*size:i*size] if i else []
        page_log = follow.read(receipt["pages"])
        rows = legacy_missing(old,previous) if i <= 1 else []
        rows.extend(original_pages(queries,page_log,successful))
        frozen = follow.candidates(rows,history,previous,cache)
        if i == 0:
            frozen = [r for r in frozen if r["archive_key"] in cache]
        if frozen != follow.read(receipt["freeze"]):
            raise ValueError("Frozen selection differs from original listing metadata")
        bound = bind_results(frozen,rows)
        if bound != follow.read(receipt["bound"]):
            raise ValueError("Archive result binding changed")
        bundles = follow.read(receipt["bundles"])
        urls = {r["page_key"].lower():r["bundle_url"] for r in bound}
        for key, ref in bundles.items():
            cached.read_ref(ref, maximum=8*1024**2, json_data=False)
            if (key in cache and ref != cache[key]) or (key not in cache and (urls[key],ref["sha256"]) not in successful):
                raise ValueError("ZIP differs from local provenance or HTTP receipt")
        evidence = follow.read(receipt["intake"])
        for filename, expected in evidence["sha256"].items():
            if cached.file_hash(folder/"intake"/filename) != expected:
                raise ValueError("Saved decision or record changed")
        current_history = follow.history_for_intake(history,previous)
        with tempfile.TemporaryDirectory() as tmp:
            rebuilt = intake.evaluate(bound,bundles,current_history,Path(tmp)/"intake", carried=previous)
            if rebuilt != evidence:
                raise ValueError("Reconstruction differs from the saved intake")
        decisions = follow.lines(folder/"intake/candidates.jsonl")
        for decision in decisions:
            url = decision["source_url"]
            if url in new_sources and new_sources[url]["reasons"] != ["no_verified_archive"]:
                raise ValueError("A previously inspected source entered a later wave")
            new_sources[url] = decision
        verify_original_games(bound,decisions,follow.lines(folder/"intake/accepted.jsonl"),current_history,bundles)
        added.extend(d for d in decisions if d["status"] == "accepted")
        previous.extend(decisions)
        cache.update(bundles)
        costs = receipt["cumulative_source_costs"]
        if costs and (costs["requests"] > len(log) or
                sum(r.get("bytes",0) for r in log[:costs["requests"]]) != costs["response_bytes"]):
            raise ValueError("Wave network accounting differs from the HTTP ledger")
        if receipt["remaining_games"] != sum(follow.missing(previous).values()):
            raise ValueError("Reported remaining quota differs from all original admissions")
        waves.append({"wave":i, "pages":len(set(r["key"] for r in page_log)),
                      "readable_pages":len({r["key"] for r in page_log if "html" in r}
                          - {r["key"] for r in page_log if "error" in r or "stop" in r}),
                      "candidates":len(frozen), "accepted":evidence["accepted_games"],
                      "archive_errors":receipt["archive_errors"],"costs":costs,"receipt":cached.ref(path)})
    accepted = [r for r in previous if r["status"]=="accepted"]
    if (len(set(r["source_url"] for r in accepted)) != len(accepted)
            or max(Counter(tuple(sorted(r["groups"])) for r in accepted).values(),default=0)>2):
        raise ValueError("A source was repeated or a partnership exceeded two games")
    before = Counter((r["pair"],r["stronger_color"]) for r in base if r["status"]=="accepted")
    new = Counter((r["pair"],r["stronger_color"]) for r in added)
    cells = []
    for pair,colors in intake.TARGETS.items():
        if pair == "8k-8k":
            continue
        for color,target in colors.items():
            cell = (pair,color)
            remaining = target - before[cell] - new[cell]
            if remaining < 0:
                raise ValueError("A color quota was exceeded")
            originals = [r for r in new_sources.values() if (r.get("pair"),r.get("stronger_color")) == cell and r.get("sgf_sha256")]
            matching = [r for r in originals if r.get("komi") == 6.5]
            cells.append({"pair":pair,"stronger_color":color,"goal":target,"previous":before[cell],
                          "new":new[cell],"remaining":remaining,
                          "inspected_originals":len(originals),"at_6_5_komi":len(matching),
                          "wrong_or_unknown_clock_at_6_5":sum("time_control_unknown_or_out_of_scope" in r["reasons"] for r in matching),
                          "new_moves":sum(r["eligible_moves"] for r in added if (r["pair"],r["stronger_color"])==cell)})
    if stop and (stop["costs"]["requests"] != len(log)
                 or stop["costs"]["response_bytes"] != sum(r.get("bytes",0) for r in log)):
        raise ValueError("Final network accounting differs from the HTTP ledger")
    return {"schema":"kgs_rank_gap_followup_verification_v1","plan":cached.ref(run/"plan.json"),
            "final":through is None,"source_stop":stop,"service":service if stop else None,
            "waves":waves,"cells":cells,"accepted":len(added),"distinct_candidates":len(new_sources),
            "still_without_archive":sum(r["reasons"] == ["no_verified_archive"] for r in new_sources.values()),
            "new_training_moves":sum(r["eligible_moves"] for r in added),
            "new_participant_groups":len({g for r in added for g in r["groups"]}),
            "http_requests":len(log),"response_bytes":sum(r.get("bytes",0) for r in log),
            "verified_cpu_seconds":time.process_time()-started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("settle","verify"))
    parser.add_argument("--run", type=Path, default=follow.RUN)
    parser.add_argument("--through-wave", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "settle":
        settle(args.run)
    else:
        if not args.output:
            parser.error("Verification requires a new --output path")
        outcome = verify(args.run,args.through_wave)
        cached.save_json(args.output,outcome)
        print(json.dumps({k:outcome[k] for k in ("accepted","new_training_moves","http_requests","verified_cpu_seconds")}))
