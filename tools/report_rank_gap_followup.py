"""Publish the verified KGS training additions and the rank and color quotas still open."""

import argparse
import csv
import io
import json
from pathlib import Path
from collections import defaultdict

from kenggo import cached_coverage_audit as cached
from kenggo import rank_gap_followup as follow


REPORT = Path("reports/e2_rank_gap_followup_2026-12-12.md")
PAGE = REPORT.with_suffix(".html")
MANIFEST = Path("manifests/e2_rank_gap_followup_v1.json")


def pool():
    import pyarrow.parquet as pq

    _, prior, _, _, old_plan = follow.old_evidence()
    ref = follow.read(old_plan["config"])["training_membership"]
    train = cached.read_ref(ref,json_data=False)
    paths = [train, train.with_name("population_development.parquet"), train.with_name("validation_development.parquet")]
    groups = [set(pq.read_table(p, columns=["source_url"]).column(0).to_pylist()) for p in paths]
    supplement = Path("runs/e2-validation-gap-2026-11-24/production/worker/source-work/summary.json")
    from kenggo.rank_gap_history import PINS
    extra = follow.read({"path":str(supplement),"sha256":PINS[str(supplement)]})
    groups.append({r["source_url"] for r in extra["accepted"] if r["membership"]["role"]=="validation_development"})
    for role in ("train","validation_development"):
        groups.append({r["source_url"] for r in prior if r["status"]=="accepted" and r["role"]==role})
    if len(set.union(*groups)) != sum(map(len,groups)):
        raise ValueError("Training and development pool counts overlap")
    return {"prior_train":len(groups[0])+len(groups[4]),"development":sum(len(groups[i]) for i in (1,2,3,5)),
            "sources":[cached.ref(p) for p in paths+[supplement]]}


def table(cells):
    by_pair = defaultdict(dict)
    for r in cells:
        by_pair[r["pair"]][r["stronger_color"]] = r
    return by_pair


def write_new(path, value):
    with path.open("x",encoding="utf-8") as stream:
        stream.write(value)


def chart(data):
    pairs = table(data["cells"])
    sections = []
    for pair, sides in pairs.items():
        bars = []
        for side, label in (("B","Black"),("W","White")):
            r = sides[side]
            goal,old,new = r["goal"],r["previous"],r["new"]
            bars.append(f'<div class="row" data-color="{side}"><span>{label}</span>'
                        f'<div class="track" role="img" aria-label="{old} previously collected, {new} added, '
                        f'{r["remaining"]} remaining"><i style="width:{100*old/goal}%"></i>'
                        f'<b style="width:{100*new/goal}%"></b></div><span>{old+new}/{goal}</span>'
                        f'<small>+{new} new · {r["remaining"]} open</small></div>')
        sections.append(f'<section data-pair="{pair}"><h2>{pair.replace("-"," vs ")}'
                        f'</h2>{"".join(bars)}</section>')
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>KGS rank gaps</title><style>' + """
*{box-sizing:border-box}body{font:16px/1.45 system-ui,sans-serif;color:#172a31;background:#fafbf9;
max-width:840px;margin:auto;padding:24px}h1{font-size:clamp(1.5rem,5vw,2rem);margin:0}p{margin:6px 0 16px}
h2{font-size:1rem;margin:0 0 6px}section{padding:12px 0;border-top:1px solid #c9d2ce}.row{display:grid;
grid-template-columns:46px 1fr 56px 116px;gap:10px;align-items:center;margin:4px 0;font-variant-numeric:tabular-nums}
small{color:#3f525a}.track{display:flex;height:13px;background:#dbe2df;border-radius:3px;overflow:hidden}
i,.prior{background:#577785}b,.new{background:#0c7754}.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:.85rem}
.legend span:before{content:'';display:inline-block;width:12px;height:12px;margin-right:4px;vertical-align:middle;background:var(--sw)}
@media(max-width:470px){body{padding:14px}.row{grid-template-columns:42px 1fr 46px;gap:5px}.row small{grid-column:2/4;margin-top:-5px}}
""" + '</style><main><h1>KGS training games by matchup</h1>' + (
        f'<p>{data["accepted"]} games added in this follow-up. '
        f'{sum(c["remaining"] for c in data["cells"])} of the original 140 training slots are still open.</p>'
        '<p>Black and White refer to the stronger player. Fractions show collected games out of the target for that color.</p>'
        '<p class="legend"><span style="--sw:#577785">Previous collection</span><span style="--sw:#0c7754">Added now</span>'
        '<span style="--sw:#dbe2df">Still open</span></p>' + "".join(sections)
        + '<p>Source games are from KGS, January–August 2025. This was a data collection. The current model predates these additions.</p></main></html>')

def publish(run, verified):
    d = follow.read(cached.ref(verified))
    if not d["final"] or not d["source_stop"] or not d["service"]:
        raise ValueError("Publication needs verified final source and resource receipts")
    first_pool = pool()
    train, dev = first_pool["prior_train"] + d["accepted"], first_pool["development"]
    pairs = table(d["cells"])
    previous_release = follow.read({"path":str(follow.MANIFEST),"sha256":follow.MANIFEST_SHA})
    coverage_ref = previous_release["prior_coverage"]
    training_pairs = follow.read(coverage_ref)["human_matchups"]["train"]
    available = {}
    for pair, sides in pairs.items():
        original = training_pairs["-".join(reversed(pair.split("-")))]["6.5"]["games"]
        available[pair] = original + sum(r["previous"] + r["new"] for r in sides.values())
    prior = sum(c["previous"] for c in d["cells"])
    remaining = sum(c["remaining"] for c in d["cells"])
    service = d["service"]["properties"]
    cpu = int(service["CPUUsageNSec"])/1e9
    wall = (int(service["ExecMainExitTimestampMonotonic"])-int(service["ExecMainStartTimestampMonotonic"]))/1e6
    parsed = sum(w["readable_pages"] for w in d["waves"])
    attempts = sum(w["pages"] for w in d["waves"])
    failures = sum(len(w["archive_errors"]) for w in d["waves"])
    csvfile = io.StringIO()
    writer = csv.DictWriter(csvfile,fieldnames=list(d["cells"][0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(d["cells"])
    directory = run/"publication-v1"
    paths = (PAGE, REPORT, MANIFEST, directory)
    if any(path.exists() for path in paths):
        raise FileExistsError("A release artifact already exists")
    directory.mkdir()
    write_new(directory/"quota-by-color.csv",csvfile.getvalue())
    write_new(PAGE,chart(d))
    reason = d["source_stop"]["reason"]
    out = ["# Follow-up KGS collection for the five training gaps","",
           f'The follow-up added **{d["accepted"]} training games** with {d["new_training_moves"]:,} eligible moves '
           f'from {d["new_participant_groups"]} player groups. The two collections have filled {prior+d["accepted"]} '
           f'of the 140 training slots. {remaining} remain open.',"",
           "| Stronger vs weaker | Added with stronger Black | Added with stronger White | Still needed, Black / White | All training games at 6.5 komi |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for pair, sides in pairs.items():
        b,w = sides["B"],sides["W"]
        out.append(f'| {pair.replace("-"," vs ")} | {b["new"]} | {w["new"]} | {b["remaining"]} / {w["remaining"]} | {available[pair]} |')
    out.extend(["", "## What the original game records showed", "",
                "| Matchup | Originals inspected | Recorded 6.5 komi | Of those, missing or out-of-scope clock |",
                "| --- | ---: | ---: | ---: |"])
    for pair, sides in pairs.items():
        totals = [sum(r[field] for r in sides.values()) for field in
                  ("inspected_originals","at_6_5_komi","wrong_or_unknown_clock_at_6_5")]
        out.append(f'| {pair.replace("-"," vs ")} | {totals[0]:,} | {totals[1]} | {totals[2]} |')
    out.extend(["",f'The human KGS pool now contains {train:,} training games and {dev:,} held-out development games, '
                 f'{train+dev:,} in total. The existing checkpoint used 18,126 training games. '
                 'The first collection filled the separate 40-game 8k development quota.',"",
                 f'The collector read {parsed:,} of {attempts:,} attempted new account-month pages. '
                 f'It made {d["http_requests"]:,} requests and received {d["response_bytes"]:,} bytes. '
                 f'{failures} archive routes failed after any transport retries. Of {d["distinct_candidates"]:,} '
                 f'distinct candidate games, {d["still_without_archive"]} still lacked a verified archive. '
                 f'The recorded stopping reason was `{reason}`.',"",
                 f'The source service used {cpu:.6f} CPU seconds over {wall/3600:.2f} elapsed hours, with zero GPU use. '
                 f'Independent source reconstruction and replay used {d["verified_cpu_seconds"]:.2f} CPU seconds. '
                 'These figures cover the named operations. Preparation, tests and project review are separate.',"",
                 'The collection used the original clocks, ranks, 6.5 komi, split and two-game partnership limit. '
                 'Each accepted original was replayed and checked against its ZIP member, source listing, duplicate '
                 'history and canonical training record. Playing calibration has not been measured on the new data.',"",
                 '[Coverage chart](e2_rank_gap_followup_2026-12-12.html) · '
                 '[First collection](e2_rank_gap_collection_2026-12-12.md) · '
                 '[Data selection](../plan/e2_rank_gap_followup_v1.md) · '
                 '[Reproducibility manifest](../manifests/e2_rank_gap_followup_v1.json)'])
    write_new(REPORT,"\n".join(out)+"\n")
    manifest = {"schema":"kgs_rank_gap_followup_release_v1","bead":"kenggo-ydo.23","base":"69f5dbbbf7b7a48fd56863cebb24345a9d59a961",
        "before":first_pool,"now":{"train":train,"development":dev,"total":train+dev},"cells":d["cells"],
        "original_matchup_coverage":coverage_ref,"available_training_at_6_5":available,
        "source":cached.ref(run/"source-stop.json"),"service":cached.ref(run/"service.json"),
        "prior_release":cached.ref(follow.MANIFEST),"plan":d["plan"],"launch_source":cached.ref(run/"control/source.json"),
        "verification":cached.ref(verified),"waves":[w["receipt"] for w in d["waves"]],
        "results":{"new_games":d["accepted"],"new_moves":d["new_training_moves"],"remaining":remaining},
        "files":[cached.ref(path) for path in (REPORT,PAGE,directory/"quota-by-color.csv")]}
    cached.save_json(MANIFEST,manifest)
    print(json.dumps(manifest["results"]))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verification", type=Path)
    parser.add_argument("--run",type=Path,default=follow.RUN)
    args=parser.parse_args()
    publish(args.run,args.verification)
