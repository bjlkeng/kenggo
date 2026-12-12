"""Continue the frozen KGS rank-color quotas using cached and newly requested monthly archives."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import time
import zipfile

from kenggo import cached_coverage_audit as cached
from kenggo import expansion_source as remote, rank_gap_followup as follow, rank_gap_intake as intake
from kenggo import rank_gap_source as selection
from collect_rank_gaps import bind_results, save_bytes


def prepare(run):
    history, decisions, rows, _, old_plan = follow.old_evidence()
    run.mkdir(parents=True, exist_ok=False)
    pages = follow.page_plan(history, decisions, rows, old_plan)
    if not pages:
        raise ValueError("No new eligible account months to query")
    config = {"schema": "kgs_rank_gap_followup_plan_v1", "base": "69f5dbbbf7b7a48fd56863cebb24345a9d59a961",
              "previous_manifest": cached.ref(follow.MANIFEST), "source_deadline_utc": follow.DEADLINE,
              "max_requests": follow.MAX_REQUESTS, "max_response_bytes": follow.MAX_BYTES,
              "max_pages": follow.MAX_PAGES, "wave_pages": follow.WAVE_PAGES, "minimum_interval_seconds": 5,
              "pages": pages, "prior_accepted": sum(r["status"] == "accepted" for r in decisions)}
    cached.save_json(run / "plan.json", config)
    print("Frozen", len(pages), "new account months", flush=True)


def previous(run, stage):
    history, prior, rows, old_bundles, _ = follow.old_evidence()
    bundles = history["cached_bundles"] | old_bundles
    for i in range(stage):
        folder = run / f"wave-{i:02d}"
        receipt = json.loads((folder / "receipt.json").read_text())
        summary = follow.read(receipt["intake"])
        path = folder / "intake/candidates.jsonl"
        if cached.file_hash(path) != summary["sha256"][path.name]:
            raise ValueError("Changed prior wave decisions")
        prior.extend(follow.lines(path))
        bundles.update(follow.read(receipt["bundles"]))
    return history, prior, rows, bundles


def legacy_missing(rows, prior):
    unavailable = {r["source_url"] for r in prior if r["reasons"] == ["no_verified_archive"]}
    return [{**r, "stage_discovered": False} for r in rows if r["url"] in unavailable]


def run_wave(run, stage, queries, client=None, credentials=None):
    directory = run / f"wave-{stage:02d}"
    history, prior, old, cache = previous(run, stage)
    directory.mkdir(exist_ok=False)
    readings = []
    rows = legacy_missing(old, prior) if stage <= 1 else []
    stop = None
    for index, query in enumerate(queries):
        try:
            if stage == 1 and index == 0:
                body = client.authenticate(credentials, query)
            else:
                body = client.get(query["url"], client.limits.html_bytes)
            page = save_bytes(directory / (query["key"] + ".html"), body)
            readings.append({"key": query["key"], "html": page})
            rows.extend(remote.parse_page(body, query))
        except remote.SourceStop as error:
            stop = str(error)
            readings.append({"key": query["key"], "stop": stop})
            break
        except (remote.RequestFailure, ValueError, UnicodeError) as error:
            readings.append({"key": query["key"], "error": str(error)})
            if stage == 1 and index == 0:
                stop = "initial_archive_access_failed"
                break
    cached.save_json(directory / "pages.json", readings)
    frozen = follow.candidates(rows, history, prior, cache)
    if stage == 0:
        frozen = [r for r in frozen if r["archive_key"] in cache]
    cached.save_json(directory / "candidate-freeze.json", frozen)
    bound = bind_results(frozen, rows)
    cached.save_json(directory / "bound.json", bound)
    needed = {r["archive_key"] for r in frozen}
    bundles = {k: cache[k] for k in needed & cache.keys()}
    failures = {}
    if client is not None:
        for key, url in selection.bundle_order(frozen, cache):
            if stop:
                break
            if key not in needed:
                continue
            try:
                body = client.get(url, client.limits.bundle_bytes, bundle=True)
                ref = save_bytes(directory / (key + ".zip"), body)
                if not zipfile.is_zipfile(ref["path"]):
                    raise ValueError("non_zip_response")
                bundles[key] = ref
            except remote.SourceStop as error:
                stop = str(error)
            except (remote.RequestFailure, ValueError, zipfile.BadZipFile) as error:
                failures[key] = str(error)
    cached.save_json(directory / "bundles.json", bundles)
    summary = intake.evaluate(bound, bundles, follow.history_for_intake(history, prior),
                              directory / "intake", carried=prior)
    new_decisions = follow.lines(directory / "intake/candidates.jsonl")
    gaps = follow.missing([*prior, *new_decisions])
    result = {"stage": stage, "source_stop": stop, "archive_errors": failures,
              "pages": cached.ref(directory / "pages.json"), "freeze": cached.ref(directory / "candidate-freeze.json"),
              "bound": cached.ref(directory / "bound.json"), "bundles": cached.ref(directory / "bundles.json"),
              "intake": cached.ref(directory / "intake/summary.json"),
              "remaining_games": sum(gaps.values()), "cumulative_source_costs": client.costs() if client else None}
    cached.save_json(directory / "receipt.json", result)
    print(json.dumps({"wave":stage, "pages":len(queries), "candidates":len(frozen),
                      "accepted":summary["accepted_games"], "remaining":result["remaining_games"], "stop":stop}), flush=True)
    return result


def acquire(run, credentials, pin):
    plan = follow.read({"path": str(run / "plan.json"), "sha256": pin})
    if not (run / "wave-00/receipt.json").is_file():
        raise ValueError("Run the local-only archive check first")
    folder = run / "network"
    folder.mkdir(exist_ok=False)
    limits = remote.Limits(requests=plan["max_requests"], response_bytes=plan["max_response_bytes"]-1,
                           min_interval_seconds=plan["minimum_interval_seconds"], retries=1)
    client = remote.Client(folder, limits, plan["source_deadline_utc"])
    began = time.monotonic()
    stop = "all_planned_pages_checked"
    try:
        size = plan["wave_pages"]
        for offset in range(0, len(plan["pages"]), size):
            result = run_wave(run, 1 + offset // size, plan["pages"][offset:offset+size], client, credentials)
            if result["source_stop"] or not result["remaining_games"]:
                stop = result["source_stop"] or "all_quotas_filled"
                break
    except BaseException as error:
        stop = "interrupted_" + type(error).__name__
        raise
    finally:
        client.log.close()
        cached.save_json(run / "source-stop.json", {"reason":stop,"source_plan_sha256":pin,
                         "ended_utc":datetime.now(timezone.utc).isoformat(), "costs":client.costs(),
                         "elapsed_seconds":time.monotonic()-began, "requests":cached.ref(folder/"requests.jsonl")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "local", "acquire"))
    parser.add_argument("--run", type=Path, default=follow.RUN)
    parser.add_argument("--credentials-file", type=Path)
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(args.run)
    elif args.operation == "local":
        run_wave(args.run, 0, [])
    else:
        if not args.credentials_file or not args.plan_sha256:
            parser.error("Acquisition needs --plan-sha256 and --credentials-file")
        acquire(args.run, args.credentials_file, args.plan_sha256)


if __name__ == "__main__":
    main()
