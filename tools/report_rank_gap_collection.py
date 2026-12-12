"""Publish aggregate KGS intake results. Original SGFs and player data stay in the local run."""

from collections import Counter
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import re

from kenggo import cached_coverage_audit as cached
import collect_rank_gaps as collector


REPORT = Path("reports/e2_rank_gap_collection_2026-12-12.md")
REVIEW = REPORT.with_suffix(".html")
MANIFEST = Path("manifests/e2_rank_gap_collection_v1.json")


def write_new(path, content):
    with path.open("x") as stream:
        stream.write(content)


def clock_exclusions_at_6_5(directory, summary):
    ledger = directory / "candidates.jsonl"
    if cached.file_hash(ledger) != summary["sha256"][ledger.name]:
        raise ValueError("Candidate decision ledger changed before publication")
    counts = Counter()
    with ledger.open() as stream:
        for line in stream:
            decision = json.loads(line)
            if (decision.get("komi") == 6.5
                    and "time_control_unknown_or_out_of_scope" in decision["reasons"]):
                counts[decision["pair"]] += 1
    return counts


def measured_jobs(run):
    costs = {}
    for path in sorted((run / "checks").glob("*-time*.txt")):
        timing = path.read_text()
        match = re.search(r"elapsed=([\d.]+) user=([\d.]+) system=([\d.]+)\s*$", timing)
        if not match:
            raise ValueError(f"Incomplete timed operation: {path.name}")
        elapsed, user, system = map(float, match.groups())
        costs[path.name] = {"receipt": cached.ref(path), "elapsed_seconds": elapsed,
                            "cpu_seconds": round(user + system, 2),
                            "success": "non-zero status" not in timing and "terminated by signal" not in timing}
    return costs


def chart(rows):
    parts = []
    for pair, cell, goal in rows:
        counts = cell["accepted_by_color"]
        colors = f'{counts["B"]} / {counts["W"]}' if "B" in counts else "—"
        gained = cell["accepted"]
        parts.append(f'<tr><th scope="row">{pair}</th><td><span class="track"><i style="width:{gained/goal:.2%}"></i></span>'
                     f'<span>{gained} / {goal}</span></td><td>{colors}</td><td>{cell["eligible_moves"]:,}</td>'
                     f'<td>{cell["mover_groups"]}</td></tr>')
    return ('<table><thead><tr><th scope="col">Matchup</th><th scope="col">Games / goal</th>'
            '<th scope="col">Stronger player<br>Black / White</th><th scope="col">Eligible<br>moves</th>'
            '<th scope="col">Mover<br>accounts</th></tr></thead><tbody>' + "".join(parts) + '</tbody></table>')


def publish(run=collector.RUN):
    health = collector.load(run / "launch-health.json")
    plan = collector.read(health["plan"])
    config = collector.read(plan["config"])
    pilot = collector.read(collector.load(run / "pilot-analysis.json")["summary"])
    expand = collector.expansion_needed(pilot, config["targets"])
    stages = ["pilot", "expansion"] if expand else ["pilot"]
    stage = stages[-1]
    current = collector.read(collector.load(run / (stage + "-analysis.json"))["summary"])
    checks = {s:collector.load(run / (s + "-verification.json")) for s in stages}
    services = {s:collector.load(run / (s + "-service.json")) for s in stages}
    sources = {s:collector.load(run / s / "source.json") for s in stages}
    n_requests = sum(s["costs"]["requests"] for s in sources.values())
    n_bytes = sum(s["costs"]["response_bytes"] for s in sources.values())
    n_pages = sum(s["pages_parsed"] for s in checks.values())
    cpu = sum(s["cpu_usage_nanoseconds"] for s in services.values()) / 1e9
    start = datetime.fromisoformat(checks["pilot"]["first_request_utc"])
    end = datetime.fromisoformat(checks[stage]["last_response_utc"])
    network_seconds = (end-start).total_seconds()
    snapshot = datetime.now(timezone.utc)
    elapsed = (snapshot - datetime.fromisoformat(config["approved_start_utc"])).total_seconds()
    jobs = measured_jobs(run)
    auxiliary_cpu = round(sum(job["cpu_seconds"] for job in jobs.values()), 2)
    black, white = (pilot["gate_discovered_by_color"][c] for c in ("B", "W"))
    result = f"The pilot found {black+white} fresh, eligible 6k–7k games on its new pages, {black} with 6k Black and {white} with 6k White."
    result += (" That met the expansion rule." if pilot["gate"] else
               " The expansion stayed closed. It required five games and at least two in each color.")
    if pilot["gate"] and not expand:
        result += " The pilot filled every collection target."
    n_train = current["by_role"]["train"]["accepted"]
    n_dev = current["by_role"]["validation_development"]["accepted"]
    rows = [(pair, current["by_pair"][pair], goal) for pair, goal in config["targets"].items()]
    check = checks[stage]
    scope = (f"The collection added {n_train} training games and {n_dev} unseen-account development games. "
             f'Newly downloaded archives supplied {check["accepted_using_new_zip"]} accepted games and verified local archives supplied {check["accepted_using_preexisting_zip"]}. '
             f'Training contributed {current["by_role"]["train"]["eligible_moves"]:,} moves. '
             f'Development contributed {current["by_role"]["validation_development"]["eligible_moves"]:,} moves '
             f'from {current["by_role"]["validation_development"]["mover_groups"]} reserved mover accounts. '
             "Each partnership contributes at most two games.")
    if expand:
        additional = current["accepted_games"] - pilot["accepted_games"]
        scope += (f' The pilot accepted {pilot["accepted_games"]} games. '
                  f'After checking {check["pages_parsed"]} more pages, the expansion added {additional}.')
    cost = (f"The source returned {n_bytes:,} bytes ({n_bytes / 2**20:.2f} MiB) across {n_requests:,} HTTP requests "
            f"and {n_pages:,} parsed account-month pages. The interval from the first request to the last response "
            f"was {network_seconds/60:.1f} minutes. Collection services used {cpu:.6f} CPU seconds on four physical cores. "
            "GPU use was zero.")
    if jobs:
        cost += (f" Timed replay, verification and test commands used another {auxiliary_cpu:,.2f} CPU seconds "
                 f"through the publication snapshot, {elapsed / 3600:.2f} hours after approval. "
                 "This excludes untimed preparation, inspection and review.")
    cell = checks[stage]["cells"]["6k-7k"]
    komi = cell["komi"]
    primary = (f'Across new and cached listings, {cell["archive_candidates"]:,} fresh candidate records paired 6k with 7k. '
               f'The SGF audit recorded 0.5 komi in {komi.get("0.5",0):,} and 6.5 komi in {komi.get("6.5",0):,}. '
               f'Of those with recorded 6.5 komi, {cell["candidate_colors_at_6_5"].get("B",0)} had 6k Black '
               f'and {cell["candidate_colors_at_6_5"].get("W",0)} had 6k White. '
               'The replay and eligibility checks determine which of these games count.')
    primary_colors = current["by_pair"]["6k-7k"]["accepted_by_color"]
    coverage_ref = cached.ref(Path("manifests/e4_light_direct_coverage_v1.json"))
    prior = cached.read_ref(coverage_ref)["human_matchups"]["train"]["7k-6k"]["6.5"]
    available = prior["games"] + sum(primary_colors.values())
    primary += (f' The evaluated checkpoint used {prior["games"]} matching training games. The combined pool for a future fit '
                f'now has {available}, with 6k Black in {prior["stronger_black"] + primary_colors["B"]} and White in {prior["stronger_white"] + primary_colors["W"]}.')
    clocks = clock_exclusions_at_6_5(run / (stage + "-intake"), current)
    high = [check["cells"][pair]["komi"].get("6.5", 0) for pair in ("1k-2k", "2k-3k")]
    high_clocks = clocks["1k-2k"] + clocks["2k-3k"]
    shortages = (f'The archives contained {high[0]} candidates at 1k–2k and {high[1]} at 2k–3k '
                 f'with recorded 6.5 komi. Of these {sum(high)}, {high_clocks} had a missing or out-of-scope time control.')
    failures = sum(len(s["failed_zips"]) for s in sources.values())
    missing = current["reasons"].get("no_verified_archive", 0)
    if failures:
        archives = "one monthly archive" if failures == 1 else f"{failures} monthly archives"
        shortages += f" The collector could not retrieve {archives}."
    if missing:
        shortages += f" {missing} candidates lacked a verified archive and were excluded."
    application = ("This collection measures coverage. Testing whether the additions improve KengGo’s playing calibration "
                   "requires a separate comparison with a fixed training budget, move rule and fresh evaluation games.")
    style = """body{font:16px/1.55 system-ui,sans-serif;color:#202e30;background:#fbfaf6;margin:auto;max-width:56rem;padding:1.2rem}
h1,h2{line-height:1.2}h1{font-size:1.8rem}h2{font-size:1.2rem;margin-top:1.7rem}p{max-width:49rem}a{color:#136560}
table{border-collapse:collapse;width:100%;font-size:.94rem;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:.48rem .35rem;border-bottom:1px solid #d5dcda}
th:first-child{text-align:left}tbody th{white-space:nowrap}td:nth-child(2){width:28%}.track{height:7px;background:#dae4e0;display:block;margin-bottom:3px;overflow:hidden}
.track i{display:block;height:100%;background:#24786b;}@media(max-width:480px){body{padding:.6rem}table{font-size:.78rem}th,td{padding:.35rem .12rem}}
"""
    markup = chart(rows)
    html = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>KGS rank-gap collection</title><style>'+style+'</style><main><h1>KGS rank-gap collection</h1><p>'
            +escape(result)+'</p><p>'+escape(scope)+'</p><h2>Accepted games by matchup</h2>'+markup
            +'<p>8k against 8k uses the separate September–October development period. Account counts overlap across rows.</p>'
            +'<h2>Why targets were missed</h2><p>'+escape(primary)+'</p><p>'+escape(shortages)+'</p>'
            +'<h2>Resources</h2><p>'+escape(cost)+'</p>'
            +'<h2>Use of the data</h2><p>'+escape(application)+'</p><p>This intake involved no training. Training and validation curves do not apply.</p>'
            +'<p><a href="e4_light_direct_coverage_2026-12-12.md">Earlier training coverage and evaluation</a> · '
            +'<a href="../manifests/e2_rank_gap_collection_v1.json">Reproducibility manifest</a></p></main></html>')
    write_new(REVIEW, html)
    report = ["# KGS rank-gap collection", "", result, "", scope, "",
              "| Matchup | Accepted / goal | Stronger Black / White | Eligible moves | Mover accounts |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for pair, group, goal in rows:
        color = group["accepted_by_color"]
        bw = f'{color["B"]} / {color["W"]}' if "B" in color else "—"
        report.append(f'| {pair} | {group["accepted"]} / {goal} | {bw} | {group["eligible_moves"]:,} | {group["mover_groups"]} |')
    report += ["",primary,"",shortages,"",cost,"",application,"",
               f'The independent check replayed all {checks[stage]["accepted_sgfs_replayed"]} accepted originals, matched the intake to the frozen listings, and checked source IDs, fingerprints, date splits, eligible moves and partnership limits. The retained local records carry their SGF provenance and outcome masks.',"",
               "[Coverage review](e2_rank_gap_collection_2026-12-12.html) · [Acquisition plan](../plan/e2_rank_gap_collection_v1.md) · [Reproducibility manifest](../manifests/e2_rank_gap_collection_v1.json) · [Earlier evaluation](e4_light_direct_coverage_2026-12-12.md)",""]
    write_new(REPORT,"\n".join(report))
    references = [run / "launch-health.json", run / collector.PAGE_PLAN, run / "history.json", collector.CONFIG]
    source_index = run / "launch-source/index.json"
    if source_index.is_file():
        references.append(source_index)
    expansion_index = run / "expansion-launch-source/index.json"
    if expand and expansion_index.is_file():
        references.extend([expansion_index, run / "expansion-health.json"])
    for s in stages:
        references.extend([run/s/"source.json",run/s/"requests.jsonl",run/s/"pages.json",run/s/"candidate-freeze.json",
                           run/s/"bound-rows.json",run/s/"bundles.json",run/(s+"-intake")/"accepted.jsonl",
                           run/(s+"-intake")/"candidates.jsonl",run/(s+"-intake")/"summary.json",
                           run/(s+"-analysis.json"),run/(s+"-verification.json"),run/(s+"-service.json")])
    code = [*Path("src/kenggo").glob("rank_gap_*.py"), Path(__file__), Path(collector.__file__), Path("tools/verify_rank_gap_collection.py")]
    manifest = {"schema":"e2_rank_gap_collection_v1","bead":config["bead"],"source_base":config["base"],
                "sampled_kgs_year":2025,"source_stage":stage,"gate":pilot["gate"],"gate_discovered_by_color":pilot["gate_discovered_by_color"],
                "by_pair":current["by_pair"],"by_role":current["by_role"],"verification":checks,
                "resources":{"pages_parsed":n_pages,"http_requests":n_requests,"response_bytes":n_bytes,
                    "source_interval_seconds":network_seconds,"source_service_cpu_seconds":cpu,"gpu_seconds":0,
                    "measured_auxiliary_cpu_seconds":auxiliary_cpu,"timed_operations":jobs,
                    "elapsed_to_publication_seconds":elapsed,"snapshot_utc":snapshot.isoformat(),
                    "study_start_utc":config["approved_start_utc"]},
                "clock_exclusions_at_6_5":dict(clocks),"unavailable_archives":failures,
                "candidates_without_verified_archive":missing,"prior_coverage":coverage_ref,
                "local_evidence":[cached.ref(p) for p in references],
                "code_sha256":{cached.ref(p)["path"]:cached.file_hash(p) for p in code},
                "published":[cached.ref(REPORT),cached.ref(REVIEW)]}
    cached.save_json(MANIFEST,manifest)
    return manifest


if __name__=="__main__":
    with collector.overall_window(collector.RUN, "publish"):
        print(json.dumps(publish()["resources"]))
