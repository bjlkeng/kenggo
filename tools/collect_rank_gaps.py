"""Collect the approved rank-gap KGS pages, retain originals and verify the pilot gate."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import tempfile
import time
import zipfile

from kenggo import cached_coverage_audit as cached
from kenggo import expansion_source as remote
from kenggo import kgs_source, rank_gap_source as selection


CONFIG = Path("configs/e2_rank_gap_collection_v1.json")
RUN = Path("runs/e2-rank-gaps-2026-12-12")
PAGE_PLAN = "page-plan-v2.json"
MAX_JSON = 384 * 1024 ** 2


def load(path):
    return json.loads(path.read_bytes())


def read(ref):
    return cached.read_ref(ref, maximum=MAX_JSON)


class CollectionDeadline(SystemExit):
    """Stop the whole stage even if a game reader catches ordinary exceptions."""


@contextmanager
def overall_window(run, stage):
    plan_path = run / PAGE_PLAN
    config = read(load(plan_path)["config"]) if plan_path.exists() else load(CONFIG)
    deadline = remote.deadline(config["overall_deadline_utc"])
    remaining = (deadline - remote.utc_now()).total_seconds()

    def expire(*_):
        raise CollectionDeadline(f"{stage} reached the end-to-end deadline")

    previous = signal.getsignal(signal.SIGALRM)
    try:
        if remaining <= 0:
            expire()
        signal.signal(signal.SIGALRM, expire)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    except CollectionDeadline:
        run.mkdir(parents=True, exist_ok=True)
        marker = run / (stage + "-incomplete.json")
        if not marker.exists():
            cached.save_json(marker, {"stage": stage, "status": "incomplete",
                                     "deadline_utc": deadline.isoformat(), "stopped_utc": remote.utc_now().isoformat()})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def prepare(run):
    from kenggo.rank_gap_history import build_history

    config = load(CONFIG)
    history = build_history()
    pages = selection.page_plan(config, history)
    keys = [q["key"].lower() for stage in pages.values() for q in stage]
    if (len(set(keys)) != len(keys) or set(keys) & set(history["excluded_account_months"])
            or len(pages["pilot"]) != config["pilot"]["pages"] or len(keys) > config["total"]["pages"]):
        raise ValueError("Invalid coverage or repeated archive pages in the sampling plan")
    run.mkdir(parents=True, exist_ok=True)
    history_path = run / "history.json"
    if history_path.exists():
        if load(history_path) != history:
            raise ValueError("Historical data changed after the initial inventory")
    else:
        cached.save_json(history_path, history)
    plan = {"config": cached.ref(CONFIG), "history": cached.ref(run / "history.json"),
            "pages": pages, "source_base": config["base"],
            "producer_sha256": {str(p): cached.file_hash(p) for p in
                (Path(__file__), Path(selection.__file__), Path(remote.__file__))}}
    cached.save_json(run / PAGE_PLAN, plan)
    print(json.dumps({stage: dict(Counter(q["priority"] for q in rows)) for stage, rows in pages.items()}))


def save_bytes(path, body):
    with path.open("xb") as stream:
        stream.write(body)
    return cached.ref(path)


def expansion_needed(summary, targets):
    return summary["gate"] and any(summary["by_pair"][p]["accepted"] < n for p, n in targets.items())


def pilot_summary(run):
    summary = read(load(run / "pilot-analysis.json")["summary"])
    counts = summary["gate_discovered_by_color"]
    if not (summary["gate"] and counts["B"] >= 2 and counts["W"] >= 2 and sum(counts.values()) >= 5):
        raise ValueError("The pilot did not qualify for expansion")
    return summary


def bind_results(rows, source_rows):
    # The candidate list has already been sealed. Only bind outcomes from the selected original listing.
    keys = {(r["url"], r["page_key"].lower()) for r in rows}
    results = {}
    for r in source_rows:
        key = r["url"], r["page_key"].lower()
        if key in keys:
            value = r.get("result")
            if key in results and results[key] != value:
                raise ValueError("Conflicting archived outcomes for a selected game")
            results[key] = value
    if set(results) != keys:
        raise ValueError("Could not bind the original listing for every frozen game")
    return [{**r, "result": results[r["url"], r["page_key"].lower()]} for r in rows]


def prior_evidence(run, stage):
    if stage == "pilot":
        return [], {}, 0, 0
    pilot = pilot_summary(run)
    targets = read(load(run / PAGE_PLAN)["config"])["targets"]
    if not expansion_needed(pilot, targets):
        raise ValueError("The pilot already filled all six collection targets")
    source = load(run / "pilot" / "source.json")
    return (read(source["bound_rows"]), read(source["bundles"]),
            source["costs"]["requests"], source["costs"]["response_bytes"])


def color_cell(row):
    black, white = (kgs_source.player(row[c])[1] for c in ("black", "white"))
    pair = selection.pair_for(black, white)
    return pair, ("both" if black == white else "B" if black == pair.split("-")[0] else "W")


def starting_targets(config):
    targets = {}
    for pair, n in config["targets"].items():
        if pair == "8k-8k":
            targets[pair, "both"] = n
        else:
            for color in ("B", "W"):
                targets[pair, color] = n // 2
    return targets


def collect(run, stage, credentials):
    plan = load(run / PAGE_PLAN)
    config = read(plan["config"])
    history = read(plan["history"])
    prior_rows, prior_bundles, prior_requests, prior_bytes = prior_evidence(run, stage)
    source_deadline = remote.deadline(config["source_deadline_utc"])
    if datetime.now(timezone.utc) >= source_deadline:
        raise ValueError("The collection window has ended")
    directory = run / stage
    directory.mkdir(exist_ok=False)
    pages = plan["pages"][stage]
    limits = remote.Limits(
        requests=min(config["pilot"]["requests"] if stage == "pilot" else config["total"]["requests"],
                     config["total"]["requests"] - prior_requests),
        # The transport reads one extra byte to identify an oversized response.
        response_bytes=config["total"]["response_bytes"] - prior_bytes - 1,
        min_interval_seconds=config["minimum_interval_seconds"], retries=1)
    client = remote.Client(directory, limits, config["source_deadline_utc"])
    cache = dict(history["cached_bundles"])
    cache.update(prior_bundles)
    records, fresh_rows, new_bundles, bundle_failures = [], [], {}, {}
    stop = None
    try:
        if stage == "expansion":
            client.wait(config["minimum_interval_seconds"])
        for i, query in enumerate(pages):
            try:
                if i == 0:
                    body = client.authenticate(credentials, query)
                else:
                    body = client.get(query["url"], limits.html_bytes)
                page_ref = save_bytes(directory / (query["key"] + ".html"), body)
                records.append({"key": query["key"], "html": page_ref})
                fresh_rows.extend(remote.parse_page(body, query))
            except remote.SourceStop as error:
                stop = str(error)
                records.append({"key": query["key"], "stop": stop})
                break
            except (remote.RequestFailure, ValueError, UnicodeError) as error:
                records.append({"key": query["key"], "error": str(error)})
                if i == 0:
                    stop = "initial_archive_access_failed"
                    break
        cached.save_json(directory / "pages.json", records)
        old_rows = list(selection.archive_rows(config))
        new_rows = selection.candidate_rows(old_rows, fresh_rows, history, cache,
                                            previous_ids=(r["url"] for r in prior_rows))
        rows = prior_rows + new_rows
        cached.save_json(directory / "candidate-freeze.json", {
            "page_plan": cached.ref(run / PAGE_PLAN), "pages": cached.ref(directory / "pages.json"),
            "previous_count": len(prior_rows), "games": [{k:v for k,v in r.items() if k != "result"} for r in rows]})
        bound = prior_rows + bind_results(new_rows, (*old_rows, *fresh_rows))
        cached.save_json(directory / "bound-rows.json", bound)

        counts = defaultdict(Counter)
        for row in bound:
            counts[row["page_key"].lower()][color_cell(row)] += 1
        available = Counter()
        for key in cache:
            available.update(counts.get(key, {}))
        required = starting_targets(config)

        def filled():
            if any(available[cell] < n for cell, n in required.items()):
                return False
            from kenggo.rank_gap_intake import evaluate
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                result = evaluate(bound, cache, history, Path(tmp) / "intake",
                                  previous=run / "pilot-intake" if stage == "expansion" else None)
            if result["accepted_games"] == sum(config["targets"].values()):
                return True
            for (pair, color), n in starting_targets(config).items():
                cell = result["by_pair"][pair]
                actual = cell["accepted"] if color == "both" else cell["accepted_by_color"][color]
                required[pair, color] = available[pair, color] + n - actual
            return False

        for key, url in selection.bundle_order(new_rows, cache):
            if stop or filled():
                break
            try:
                body = client.get(url, limits.bundle_bytes, bundle=True)
                ref = save_bytes(directory / (key + ".zip"), body)
                if not zipfile.is_zipfile(ref["path"]):
                    raise ValueError("non_zip_response")
                new_bundles[key] = ref
                cache[key] = ref
                available.update(counts[key])
            except remote.SourceStop as error:
                stop = str(error)
            except (remote.RequestFailure, ValueError, zipfile.BadZipFile) as error:
                bundle_failures[key] = str(error)
        needed = {r["page_key"].lower() for r in bound}
        cached.save_json(directory / "bundles.json", {key: cache[key] for key in sorted(needed & cache.keys())})
        cached.save_json(directory / "source.json", {
            "schema":"rank_gap_sources_v1", "stage":stage, "stop":stop,
            "freeze":cached.ref(directory / "candidate-freeze.json"), "bound_rows":cached.ref(directory / "bound-rows.json"),
            "bundles":cached.ref(directory / "bundles.json"), "pages":cached.ref(directory / "pages.json"),
            "requests":cached.ref(directory / "requests.jsonl"), "costs":client.costs(),
            "cumulative_requests":prior_requests + client.requests, "cumulative_bytes":prior_bytes + client.response_bytes,
            "page_keys_attempted":len({r["key"] for r in records}), "new_zips":len(new_bundles),
            "failed_zips":bundle_failures, "local_or_previous_zips":len(needed & cache.keys() - new_bundles.keys())})
    finally:
        client.log.close()
    print(json.dumps({"stage":stage, "stop":stop, **client.costs()}))


def analyze(run, stage):
    from kenggo.rank_gap_intake import evaluate

    source = load(run / stage / "source.json")
    freeze, bound = read(source["freeze"]), read(source["bound_rows"])
    if [{k:v for k,v in row.items() if k != "result"} for row in bound] != freeze["games"]:
        raise ValueError("Result binding changed the frozen selection")
    plan = read(freeze["page_plan"])
    start = time.process_time()
    destination = run / (stage + "-intake")
    summary = evaluate(bound, read(source["bundles"]), read(plan["history"]), destination,
                       previous=run / "pilot-intake" if stage == "expansion" else None)
    cached.save_json(run / (stage + "-analysis.json"), {"summary":cached.ref(destination / "summary.json"),
                     "producer":cached.ref(Path(__file__)), "source":cached.ref(run / stage / "source.json"),
                     "cpu_seconds":time.process_time()-start})
    print(json.dumps({k:summary[k] for k in ("gate", "gate_discovered_by_color", "accepted_games", "eligible_moves")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "pilot", "expansion", "analyze-pilot", "analyze-expansion"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--credentials-file", type=Path)
    args = parser.parse_args()
    with overall_window(args.run, args.operation):
        if args.operation == "prepare":
            prepare(args.run)
        elif args.operation in ("pilot", "expansion"):
            if not args.credentials_file:
                parser.error("Collection requires the owner-provided KGS credentials file")
            collect(args.run, args.operation, args.credentials_file)
        else:
            analyze(args.run, args.operation.removeprefix("analyze-"))


if __name__ == "__main__":
    main()
