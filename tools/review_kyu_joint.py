"""Publish the two calibration objectives and matched confirmation comparisons locally."""

import argparse
from itertools import groupby
import csv
from hashlib import sha256
from html import escape
from io import StringIO
import json
import math
import os
from pathlib import Path
import re

from kenggo import learning_review
from kyu_joint_statistics import CELLS, CONTROLS, METRICS, PANELS, RANKS, analyze, target_score
from review_cross_rank_selfplay import checked


ROOT = Path(__file__).resolve().parents[1]
STAGES = {"screen": "Screening", "confirm": "Fresh confirmation"}
PANEL = {"sl": "Same-rank Human SL", "self": "Adjacent self-play", "minimax": "Worse family"}
METHOD = {"raw": "Raw sampling", "legacy": "Previous per-rank rules", "greedy": "Top move",
          "common3": "Common three-simulation search", "gentle": "Gentle mixture", "graduated": "Graduated mixture",
          "direct_light": "Light direct search", "direct_strong": "Strong direct search"}
OUTCOMES = ("W", "L", "D", "U")
COUNT_KEYS = (*OUTCOMES, "N", "verified")


def method(key):
    return METHOD.get(key, key)


def label(row):
    if row["panel"] == "sl":
        return row["edge"]
    weaker, stronger = row["edge"].split("-")
    return f"{stronger} vs {weaker}"


def reference(path):
    data = path.read_bytes()
    return {"path": str(path), "sha256": sha256(data).hexdigest(), "bytes": len(data)}


def local_link(path, out):
    return escape(os.path.relpath(path.resolve(), out.resolve()), quote=True)


def training_history(freeze):
    ref = freeze["old_results"]
    release = json.loads(checked(ROOT / ref["path"], ref["sha256"]))
    publications = {Path(r["path"]).name: r for r in release["publication"]}
    previous = publications["review-v1.html"]
    source = checked(ROOT / previous["path"], previous["sha256"])
    match = re.search(rb'<script id="learning-data" type="application/json">(.*?)</script>', source, re.S)
    if not match:
        raise ValueError("The pinned previous publication lacks its learning history")
    history = json.loads(match[1])
    checkpoint = freeze["checkpoint"]["sha256"]
    if not any((m.get("checkpoint") or {}).get("sha256") == checkpoint
               for row in history["runs"] for m in row["training"].values()):
        raise ValueError("The historical curves do not contain the frozen checkpoint")
    for row in history["runs"]:
        row["current"] = False
    current = learning_review.normalize({"bundle_id": "e4_joint_calibration_v1", "training": {}, "evaluations": {}},
        {"title": "Joint Human SL and adjacent self-play calibration", "short": "Joint calibration",
         "description": "One frozen checkpoint played both scheduled panels. There were zero training updates. "
                        "The source training entry holds the saved training-monitor and stopping-validation curves."})
    current["current"] = True
    history["runs"].append(current)
    history["history_sources"].append(previous)
    summary = publications["summary-v1.json"]
    prior = json.loads(checked(ROOT / summary["path"], summary["sha256"]))["history"]
    return history, {"prior_sl": prior, "self_totals": release["panel_totals"], "self_steps": release["primary_decisions"],
                     "self_review": previous, "release": ref, "prior_summary": summary}


def validate(freeze, analysis):
    if analysis["schema"] != "kyu_joint_statistics_v1":
        raise ValueError("Unexpected analysis format")
    selection, stages = analysis["selection"], analysis["stages"]
    candidates = freeze["protocol"]["candidate_order"]
    chosen = selection["selected"]
    if (selection["method_order"] != candidates or (chosen is not None and chosen not in candidates)
            or set(stages) - set(STAGES) or analysis["confirmation"]["selected"] != chosen):
        raise ValueError("Reported selection disagrees with the frozen candidate order or confirmation")
    for stage, block in stages.items():
        methods = [*CONTROLS, *candidates] if stage == "screen" else [*CONTROLS] + ([chosen] if chosen is not None else [])
        rows = block["cells"]
        keys = {(c["method"], c["panel"], c["edge"]) for c in rows}
        if (set(block["methods"]) != set(methods) or len(keys) != len(rows)
                or keys != {(m, *cell) for m in methods for cell in CELLS}):
            raise ValueError("Missing or additional method, matchup or panel in published stage")
        for row in rows:
            k = row["counts"]
            if (k["N"] != 2*block["pairs_per_cell"] or sum(k[o] for o in OUTCOMES) != k["N"]
                    or k["verified"] > k["N"] or row["target"] != target_score(row["panel"], row["edge"])
                    or any(k[v] != sum(row["by_color"][side][v] for side in ("B", "W")) for v in COUNT_KEYS)):
                raise ValueError("Game counts, colors or target disagree with the scheduled cell")


def read_costs(run, summary, path, pin):
    if path is None and "costs" not in summary and (run / "resources.json").is_file():
        path = run / "resources.json"
    data = json.loads(path.read_bytes()) if path else summary.get("costs")
    if data is not None:
        if data.get("freeze_sha256") != pin:
            raise ValueError("Cost snapshot belongs to another freeze")
        for key in ("cpu_seconds", "gpu_reserved_seconds", "elapsed_since_allowance_start_seconds"):
            if type(data.get(key)) not in (int, float) or not math.isfinite(data[key]) or data[key] < 0:
                raise ValueError("Invalid measured resource seconds")
        if not isinstance(data.get("scope"), str) or not data["scope"].strip():
            raise ValueError("Cost snapshot lacks its measurement scope")
    return data, reference(path) if path else None


def pct(x):
    return f"{100*x:.1f}%"


def gap(x):
    return f"{100*x:+.1f} pp"


def span(bounds, formatter=pct):
    return formatter(bounds[0]) if bounds[0] == bounds[1] else f"{formatter(bounds[0])} to {formatter(bounds[1])}"


def numbers(row):
    return "/".join(str(row[k]) for k in OUTCOMES)


def cells_csv(data):
    for stage, group in data["stages"].items():
        for row in group["cells"]:
            yield {"stage": stage, **{k: row[k] for k in ("method", "panel", "edge", "target", "pairs")},
                   **{k: row["counts"][k] for k in COUNT_KEYS},
                   **{f"{color}_{k}": row["by_color"][color][k] for color in ("B", "W") for k in COUNT_KEYS},
                   "score_low": row["score_bounds"][0], "score_high": row["score_bounds"][1],
                   "pointwise95_low": row["score_interval_95"][0], "pointwise95_high": row["score_interval_95"][1],
                   "interval_methods": "|".join(row["interval_methods"]), "distance_low": row["distance_bounds"][0],
                   "distance_high": row["distance_bounds"][1], "unresolved_reasons": json.dumps(row["unresolved_reasons"], sort_keys=True),
                   "bootstrap_seed": group["bootstrap_seed"]}


def estimate(row, metric):
    return row["minimax_distance_bounds"] if metric == "minimax" else row["panels"][metric]["distance_bounds"]


def methods_csv(data):
    for stage, group in data["stages"].items():
        for name, result in group["methods"].items():
            for metric in METRICS:
                lo, hi = estimate(result, metric)
                interval = group["loss_intervals"][name][metric]
                yield {"stage": stage, "method": name, "metric": metric, "eligible": result["eligible"],
                       "quality_failures": "|".join(result["quality_failures"]), "distance_low": lo,
                       "distance_high": hi, "pointwise95_low": interval["pointwise_95"][0],
                       "pointwise95_high": interval["pointwise_95"][1], "interval_methods": "|".join(interval["endpoint_methods"])}


def comparisons_csv(data):
    for row in data["confirmation"]["comparisons"]:
        for metric, r in row["metrics"].items():
            yield {"method": row["method"], "control": row["control"], "metric": metric,
                   "pessimistic_loss_change": r["pessimistic_loss_change"], "difference_low": r["difference_bounds"][0],
                   "difference_high": r["difference_bounds"][1], "pointwise95_low": r["pointwise_95"][0],
                   "pointwise95_high": r["pointwise_95"][1], "simultaneous_lower": r.get("simultaneous_lower", ""),
                   "simultaneous_upper": r.get("simultaneous_upper", ""),
                   "interval_methods": "|".join(r["endpoint_methods"])}


def csv_text(rows, headers):
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, headers, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


CELL_COLUMNS = [*"stage method panel edge target pairs".split(), *COUNT_KEYS,
                *(f"{side}_{k}" for side in ("B", "W") for k in COUNT_KEYS),
                *"score_low score_high pointwise95_low pointwise95_high interval_methods distance_low distance_high unresolved_reasons bootstrap_seed".split()]
METHOD_COLUMNS = ("stage method metric eligible quality_failures distance_low distance_high "
                  "pointwise95_low pointwise95_high interval_methods").split()
COMPARE_COLUMNS = ("method control metric pessimistic_loss_change difference_low difference_high "
                   "pointwise95_low pointwise95_high simultaneous_lower simultaneous_upper interval_methods").split()


def completed_screen(slots, receipts, signed, candidates, repeats):
    """Describe the complete opening prefix without filtering finished games by their outcome."""
    prefix, openings = [], []
    screen = sorted((s for s in slots if s["stage"] == "screen"), key=lambda s: s["opening"])
    for opening, group in groupby(screen, key=lambda s: s["opening"]):
        games = list(group)
        if any(s["id"] not in signed for s in games):
            break
        openings.append(opening)
        prefix.extend(games)
    if not prefix:
        return None
    reduced = {s["id"]: receipts[s["id"]] for s in prefix}
    stage = analyze(prefix, reduced, candidates, repeats=repeats)["stages"]["screen"]
    return {"openings": openings, "stage": stage}


def interrupted_prefix(run, freeze, pin, summary):
    from kyu_joint_evidence import admitted
    if (summary.get("screen_lock") is not None or "controller_error" not in summary.get("production_stop", {})
            or "screen" not in summary["analysis"]["stages"]):
        return None
    slots = admitted(run, freeze, pin)
    receipts = {r["id"]: r for r in summary["original_games"]}
    signed = set()
    for path in sorted((run / "blocks").glob("*/done.json")):
        done = json.loads(path.read_bytes())
        plan = json.loads(checked(path.with_name("plan.json"), done["plan_sha256"]))
        rows = done["execution"]["rows"]
        if [r["id"] for r in rows] != plan["slots"] or plan["freeze_sha256"] != pin:
            raise ValueError("Completed block differs from its frozen dispatch")
        for row in rows:
            key = row["id"]
            signature = row["receipt_sha256"]
            if not signature or receipts[key].get("receipt_sha256") is None:
                continue
            if key in signed or receipts[key]["receipt_sha256"] != signature:
                raise ValueError("Completed block differs from the replayed receipt")
            signed.add(key)
    return completed_screen(slots, receipts, signed, freeze["protocol"]["candidate_order"],
                            summary["analysis"]["bootstrap_repeats"])


def interruption_text(summary):
    stop = summary.get("production_stop", {})
    if "controller_error" not in stop:
        return ""
    error = stop.get("controller_error") or {}
    cause = "a CUDA misaligned-address error" if "CUDA error: misaligned address" in error.get("error", "") else "a service failure"
    timing = f' at {error["utc"][:19].replace("T", " ")} UTC' if error.get("utc") else ""
    return (f"The original service stopped{timing} after {cause}. "
            "All admitted games remain in the primary results, including unfinished and unstarted games.")


def prefix_readout(prefix):
    stage = prefix["stage"]
    pairs = stage["pairs_per_cell"]
    scores = stage["methods"]
    best = min(scores, key=lambda m: (scores[m]["minimax_loss"], scores[m]["average_loss"]))
    rows = []
    for name, record in scores.items():
        rows.append((method(name), numbers(record["panels"]["sl"]["counts"]),
                     numbers(record["panels"]["self"]["counts"]),
                     *(f"{100*estimate(record, k)[1]:.1f}" for k in METRICS)))
    scope = (f"The first {pairs} complete openings and matching seed pairs supplied {2*pairs} games per rule and matchup. "
             "This exploratory comparison uses the consecutive blocks that finished for every rule in both colors. "
             "It keeps unresolved games within those blocks. A smaller loss means closer to target.")
    details = (f"{method(best)} had the smallest observed worse-family loss "
               f"({100*scores[best]['minimax_loss']:.1f} percentage points). "
               "With so few opening pairs, this ordering is uncertain.")
    for family in PANELS:
        cells = [c for c in stage["cells"] if c["method"] == best and c["panel"] == family]
        largest = max(c["distance_bounds"][1] for c in cells)
        worst = [f"{label(c)} ({span(c['score_bounds'])})" for c in cells if math.isclose(c["distance_bounds"][1], largest)]
        details += f" Largest {PANEL[family]} gaps occurred at " + ", ".join(worst) + "."
    for cell in stage["cells"]:
        if cell["method"] == best and cell["panel"] == "self" and cell["edge"] in ("3k-2k", "2k-1k"):
            details += (f" At {label(cell)}, the stronger setting recorded {numbers(cell['counts'])} W/L/D/U "
                        f"(score {span(cell['score_bounds'])}, target {pct(cell['target'])}).")
    if best not in CONTROLS:
        details += f" Prioritize {method(best)} for a fresh comparison with both controls after diagnosing the interruption."
    details += " Keep the current settings provisional."
    return scope, details, rows


PREFIX_HEADERS = ("Move rule", "Human SL W/L/D/U", "Adjacent W/L/D/U", "Human SL loss (pp)",
                  "Adjacent loss (pp)", "Worse-family loss (pp)")


def finding(data):
    result = data["confirmation"]
    name, decision = method(result["selected"]) if result["selected"] else None, result["verdict"]
    if decision == "supported_tradeoff":
        return (f"Use {name} as the provisional joint setting for these two comparisons. Fresh games met the "
                "three-point improvement rule for the worse family against both controls and the five-point family limits.")
    if decision == "controls_only":
        return "Every challenger missed a screening quality requirement. Fresh games compare the two controls. Keep the current calibration provisional."
    if decision == "not_scheduled":
        return "No fresh confirmation games were admitted. The screen alone cannot support adopting a new move rule."
    if decision == "descriptive_only":
        return f"Keep {name} provisional. Its fresh comparison missed the required coverage, opening count or cohort count."
    if decision == "adverse":
        evidence = []
        for control in CONTROLS:
            harms = [r for r in result["adverse_comparisons"] if r["control"] == control]
            if harms:
                row = next((r for r in harms if r["metric"] == "minimax"), harms[0])
                evidence.append(f"Against {method(control)}, the {PANEL[row['metric']].lower()} loss increased "
                                f"by {gap(row['observed_change'])} (adjusted lower bound {gap(row['simultaneous_lower'])}).")
        return f"Set aside {name} for joint calibration. " + " ".join(evidence)
    if decision == "inconclusive":
        return (f"Keep {name} as a candidate for another independent comparison. The fresh evidence did not meet "
                "the joint improvement and family protection rules against both controls.")
    raise ValueError("Unknown joint calibration verdict")


def weaknesses(data):
    chosen, holdout = data["selection"]["selected"], data["stages"].get("confirm")
    if holdout is None or chosen is None:
        return []
    notes = []
    for key in PANELS:
        rows = [r for r in holdout["cells"] if r["panel"] == key and r["method"] == chosen]
        worst = sorted(rows, key=lambda r: -r["distance_bounds"][1])[:3]
        observations = [f"{label(r)} scored {span(r['score_bounds'])} (target {pct(r['target'])})" for r in worst]
        notes.append(f"{PANEL[key]} had its largest observed gaps at " + ", ".join(observations) + ".")
    return notes


def cost_text(costs):
    if costs is None:
        return "No measured resource snapshot was supplied with this publication."
    return (f"At {costs['as_of_utc']}, the study had used {costs['cpu_seconds']/3600:.3f} measured CPU-hours, "
            f"{costs['gpu_reserved_seconds']/3600:.3f} GPU reservation-hours and "
            f"{costs['elapsed_since_allowance_start_seconds']/3600:.3f} elapsed hours. {costs['scope']}")


def table(columns, rows, *, attrs=None, identity=""):
    result = [f'<div class="scroll"><table{identity}><thead><tr>', *[f'<th scope="col">{escape(v)}</th>' for v in columns], '</tr></thead><tbody>']
    for i, row in enumerate(rows):
        data = "" if attrs is None else " " + " ".join(f'data-{k}="{escape(str(v), quote=True)}"' for k, v in attrs[i].items())
        result.append(f'<tr{data}>' + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>")
    return "".join([*result, "</tbody></table></div>"])


def chart(data, *, heading=None):
    stage = "confirm" if "confirm" in data["stages"] else "screen"
    group = data["stages"].get(stage)
    if group is None:
        return "<h2>Calibration losses</h2><p>No screening or confirmation schedule was admitted.</p>"
    columns = "".join(f"<th scope=col>{escape(PANEL[name])}</th>" for name in METRICS)
    rows = []
    for name, scores in group["methods"].items():
        cells = []
        for metric in METRICS:
            point = estimate(scores, metric)[1]
            lo, hi = group["loss_intervals"][name][metric]["pointwise_95"]
            cells.append(f'<td><span class="track" aria-hidden="true"><i style="left:{100*lo:.5f}%;width:{100*(hi-lo):.5f}%"></i>'
                         f'<b style="left:{100*point:.5f}%"></b></span><strong>{100*point:.1f} pp</strong>'
                         f'<small>95% {100*lo:.1f}–{100*hi:.1f} pp</small></td>')
        rows.append(f'<tr><th scope="row">{escape(method(name))}</th>' + "".join(cells) + "</tr>")
    return (f'<h2>{escape(heading or (STAGES[stage] + " calibration losses"))}</h2><p>Smaller distances are closer to target. Each dot shows the '
            'loss under the least favorable unresolved outcomes. Bars show pointwise 95% uncertainty on a common scale of '
            f'0–100 percentage points. Each cell includes {group["pairs_per_cell"]} scheduled two-color pairs.</p>'
            f'<div class="scroll"><table class="loss-chart"><thead><tr><th scope="col">Move rule</th>{columns}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


STYLE = """
:root{color-scheme:light dark;--ink:#152b33;--muted:#486069;--page:#fafbf9;--edge:#c1d1d4;--dot:#00645c;--bar:#80a5af}
@media(prefers-color-scheme:dark){:root{--ink:#e7f2f1;--muted:#b2c6c9;--page:#10212b;--edge:#415b65;--dot:#78e1c1;--bar:#638899}}
*{box-sizing:border-box}body{max-width:1160px;margin:0 auto;padding:1.3rem;background:var(--page);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
h1{font-size:clamp(1.75rem,4vw,2.45rem);line-height:1.15}h2{font-size:1.4rem;margin:1.6rem 0 .4rem}h3{font-size:1.05rem;margin:1rem 0 .25rem}
p{margin:.5rem 0 .95rem}small{display:block;color:var(--muted)}.scroll{overflow-x:auto;margin:.6rem 0 1rem}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.9rem}
th,td{padding:.38rem .55rem;text-align:left;border-bottom:1px solid var(--edge);vertical-align:middle}
select{max-width:100%;font:inherit;color:inherit}label{display:inline-block;margin:0 .9rem .35rem 0}
summary{font-weight:650;cursor:pointer}details{margin:1.15rem 0}a{color:var(--dot)}[hidden]{display:none!important}
.loss-chart th:first-child{width:28%}.loss-chart td{width:24%}.loss-chart th,.loss-chart td{min-width:85px}
.track{position:relative;height:10px;background:linear-gradient(transparent 4px,var(--edge) 4px,var(--edge) 6px,transparent 6px);display:block;margin:.1rem 0 .35rem}
.track i,.track b{position:absolute;display:block;background:var(--bar);height:4px;top:3px}.track b{background:var(--dot);width:9px;height:9px;top:1px;border-radius:50%;transform:translateX(-50%)}
"""
def page(body, title):
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{escape(title)}</title><style>{STYLE}</style></head><body><main><h1>{escape(title)}</h1>{body}</main></body></html>')


def stage_count(data):
    rows = []
    for stage, group in data["stages"].items():
        totals = {k: sum(c["counts"][k] for c in group["cells"]) for k in COUNT_KEYS}
        rows.append([STAGES[stage], group["pairs_per_cell"], len(group["methods"]), totals["N"],
                     numbers(totals), f'{totals["verified"]}/{totals["N"]}'])
    return rows


def score_readout(c):
    lo, hi = c["score_interval_95"]
    if c["panel"] == "sl":
        if .4 <= lo <= hi <= .6:
            return "95% interval inside 40–60%"
        if hi < .4 or lo > .6:
            return "95% interval outside 40–60%"
        return "40–60% comparison inconclusive"
    if lo > .5:
        return "Pointwise interval above even"
    if hi < .5:
        return "Pointwise interval below even"
    return "Pointwise interval includes even"


def selector(data):
    default = "confirm" if "confirm" in data["stages"] else "screen"
    names = list(dict.fromkeys(name for stage in data["stages"].values() for name in stage["methods"]))
    def control(key, text, options, selected=""):
        html = "".join(f'<option value="{escape(v, quote=True)}"{" selected" if v == selected else ""}>{escape(n)}</option>'
                       for v, n in options)
        return f'<label>{text} <select id="joint-{key}">{html}</select></label>'
    stage_options = [(s, STAGES[s]) for s in STAGES if s in data["stages"]]
    controls = (control("stage", "Stage", stage_options, default) +
                control("method", "Move rule", [("", "All scheduled rules"), *((m, method(m)) for m in names)]) +
                control("panel", "Comparison", [("", "Both families"), *((p, PANEL[p]) for p in PANELS)]))
    rows, attrs = [], []
    for stage, group in data["stages"].items():
        for c in group["cells"]:
            reasons = ", ".join(f"{k} ({v})" for k, v in c["unresolved_reasons"].items()) or "—"
            rows.append((STAGES[stage], method(c["method"]), PANEL[c["panel"]], label(c), pct(c["target"]), c["pairs"],
                         numbers(c["counts"]), numbers(c["by_color"]["B"]), numbers(c["by_color"]["W"]),
                         f'{c["counts"]["verified"]}/{c["counts"]["N"]}', span(c["score_bounds"]),
                         span(c["score_interval_95"]), score_readout(c), reasons))
            attrs.append({"stage": stage, "method": c["method"], "panel": c["panel"]})
    return (f'<h2>Rank and matchup results</h2><div>{controls}</div><p id="joint-visible" aria-live="polite"></p>'
            + table(("Stage", "Rule", "Family", "Matchup", "Target", "Pairs", "W/L/D/U", "As Black", "As White",
                     "Verified", "Score range", "Pointwise 95%", "Per-rank readout", "Unresolved reasons"),
                    rows, attrs=attrs, identity=' id="joint-cells"') + """
<script>
(() => {
 const stages=document.querySelector('#joint-stage'), methods=document.querySelector('#joint-method'),
       panels=document.querySelector('#joint-panel'), rows=Array.from(document.querySelectorAll('#joint-cells tbody tr'));
 function update(){
   const available=new Set(rows.filter(r=>r.dataset.stage===stages.value).map(r=>r.dataset.method));
   for(const o of methods.options) o.hidden=o.value!==''&&!available.has(o.value);
   if(methods.value&&!available.has(methods.value)) methods.value='';
   let count=0;
   for(const r of rows){
     r.hidden=(r.dataset.stage!==stages.value)||(methods.value&&r.dataset.method!==methods.value)||
              (panels.value&&r.dataset.panel!==panels.value);
     if(!r.hidden) count++;
   }
   document.querySelector('#joint-visible').textContent=count+' scheduled matchup rows';
 }
 for(const element of [stages,methods,panels]) element.addEventListener('change',update);
 update();
})();
</script>""")


def loss_rows(data):
    for stage, group in data["stages"].items():
        for name, r in group["methods"].items():
            values = []
            for metric in METRICS:
                interval = group["loss_intervals"][name][metric]["pointwise_95"]
                values.append(f'{100*estimate(r, metric)[1]:.1f} pp ({100*interval[0]:.1f}–{100*interval[1]:.1f})')
            yield (STAGES[stage], method(name), *values, " · ".join(r["quality_failures"]) or "Passed")


def comparison_rows(data):
    for row in comparisons_csv(data):
        lower, upper = row["simultaneous_lower"], row["simultaneous_upper"]
        yield (method(row["method"]), method(row["control"]), PANEL[row["metric"]], gap(row["pessimistic_loss_change"]),
               span([row["difference_low"],row["difference_high"]], gap), span([row["pointwise95_low"],row["pointwise95_high"]], gap),
               gap(lower) if lower != "" else "Descriptive", gap(upper) if upper != "" else "Descriptive")


LOSS_HEADERS = ("Stage", "Move rule", "Same-rank loss (95%)", "Adjacent loss (95%)", "Worse family (95%)", "Quality checks")
CHANGE_HEADERS = ("Rule", "Compared with", "Objective", "Observed change", "Unresolved range", "Paired 95%", "Harm lower bound", "Adoption upper bound")


def recipes(freeze):
    names = [*CONTROLS, *freeze["protocol"]["candidate_order"]]
    rows = []
    used = set()
    for rank in RANKS:
        row = [rank]
        for name in names:
            entries = freeze["recipes"][name][rank]
            if sum(weight for _, weight in entries) != 1000:
                raise ValueError("Recipe probabilities do not sum to one")
            row.append(", ".join(f"{arm} {weight/10:g}%" for arm, weight in entries))
            used.update(arm for arm, _ in entries)
        rows.append(row)
    components = []
    for arm in sorted(used):
        budget = freeze["search_budgets"][arm]
        sims = budget["simulations"] if budget else 0
        components.append((arm, sims, budget["width"] if sims else 0, budget["depth"] if sims else 0,
                           budget["margin_points"] if sims else "—"))
    return (table(("Own rank", *[method(n) for n in names]), rows)
            + table(("Component", "Simulations per real move", "Candidate width", "Maximum plies", "Score margin in points"), components))


def verification_text(info):
    return (f'Including the technical probe, {info["attempted_with_probe"]:,} of {info["admitted_with_probe"]:,} scheduled games '
            f'were attempted, {info["completed_receipts_with_probe"]:,} had a final receipt and {info["verified_with_probe"]:,} were verified. '
            'The tables and method selection exclude the technical probe.')


def design_text(data):
    return (f'Each stage resampled whole color pairs within the two cohorts {data["bootstrap_repeats"]:,} times. '
            'The same sampled blocks were used across rules, ranks and both families. A constant per-cell endpoint uses '
            'a bounded-mean interval. A constant loss endpoint uses its conservative logical bound. Intervals for individual '
            'matchups are pointwise. The six primary one-sided upper bounds use a Bonferroni error allowance of 0.05/6.')


def threshold_text():
    return ("A supported compromise requires at least eight fresh pairs per cell and both cohorts. The worse-family loss must "
            "improve by at least three percentage points against each control, with both simultaneous upper bounds below zero. "
            "Each family’s upper bound for regression must also be at most five points against each control. Strict dominance "
            "requires negative upper bounds on all four family comparisons. Each family must have at most 5% unverified and "
            "20% unresolved, with over half of each cell resolved and at least two pairs per cell. A separate set of six "
            "adjusted lower bounds checks for harm. A joint loss increase of at least three points with its lower bound "
            "above zero, or a family lower bound above five points, is adverse against that control.")


def scope_text():
    return ("KengGo received its own rank and missing clocks. Each same-rank game began on the empty board against the frozen "
            "KataGo Human SL policy at temperature one with its historical KGS context. For each adjacent matchup both KengGo "
            "players used the same move-rule ladder at their own ranks. Eight supplied development moves preceded play. "
            "The stronger setting’s score from move nine measures internal ordering on these openings. Neither panel establishes a human rank.")


def scoring_text():
    return ("W/L/D/U counts wins, losses, draws and unresolved games from KengGo’s side against Human SL and from the "
            "stronger setting’s side in self-play. A draw earns half a point. Missing games and unverified results are unresolved. "
            "The reported score range awards all unresolved games first zero, then one. The loss is the farther end’s absolute "
            "distance to the target, averaged equally across the 12 Human SL ranks or the 11 adjacent matchups. The joint loss is the larger family loss.")


def history_text(earlier):
    sl, own, steps = earlier["prior_sl"], earlier["self_totals"], earlier["self_steps"]
    return (f'The earlier Human SL study screened {sl["screen_games"]:,} games and checked a per-rank choice in {sl["confirmed_games"]:,} '
            f'fresh games. {sl["supported"]} of 12 choices established the 40–60% band. The earlier KengGo self-play study scheduled '
            f'{own["rank_only"]["N"]:,} raw games and {own["rank_and_search"]["N"]:,} with selected search. Its adjusted raw adjacent tests '
            f'supported {len(steps["supported_step"])} increasing steps and {len(steps["supported_reversal"])} reversals. These earlier '
            'samples provide historical context.')


def report(data, summary, costs, out, report_dir, prefix=None):
    def markdown_table(head, rows):
        def line(row):
            return "| " + " | ".join(str(item).replace("|", "\\|") for item in row) + " |"
        return "\n".join([line(head), line(["---"]*len(head)), *(line(r) for r in rows)])
    link = lambda name: os.path.relpath(out/name, report_dir)
    supplemental = []
    if prefix:
        scope, details, rows = prefix_readout(prefix)
        supplemental = ["## Exploratory comparison on complete openings", scope, details, markdown_table(PREFIX_HEADERS, rows)]
    pieces = ["# Joint calibration against Human SL and adjacent KengGo ranks", finding(data), interruption_text(summary), *supplemental,
              " ".join(weaknesses(data)), scope_text(), "## Scheduled results", scoring_text(),
              markdown_table(("Stage", "Pairs per cell", "Rules", "Games", "W/L/D/U", "Verified"), stage_count(data)),
              markdown_table(LOSS_HEADERS, loss_rows(data)), "## Paired change on fresh games",
              "Negative changes bring a rule closer to the design target. One percentage point of loss equals 0.01 on the 0–1 score scale.",
              markdown_table(CHANGE_HEADERS, comparison_rows(data)), threshold_text(), design_text(data),
              "## Verification and costs", verification_text(summary["verification"]), cost_text(costs),
              f'[Complete review and learning curves]({link("review-v1.html")}) · [Per-matchup counts and intervals]({link("cells-v1.csv")}) '
              f'· [All method losses]({link("methods-v1.csv")}) · [Paired changes]({link("comparisons-v1.csv")})']
    return "\n\n".join(p for p in pieces if p) + "\n"


def review(data, summary, freeze, costs, learning, earlier, out, prefix=None, delivery_report=None):
    confirm = data["confirmation"]
    verdict = finding(data)
    precision = ""
    if confirm.get("sufficient_pairs_and_cohorts") and confirm.get("fewer_than_20_pairs"):
        precision = "<p>Fresh confirmation used fewer than 20 pairs per cell. Individual rank estimates have low precision.</p>"
    dominance = ""
    if confirm["selected"] and confirm["verdict"] not in ("not_scheduled", "descriptive_only"):
        dominance = ("<p>All four family comparisons also support strict dominance.</p>" if confirm["strict_dominance"]
                     else "<p>Strict dominance over both controls in each family remains unestablished.</p>")
    verified = summary["verification"]
    rules = ("Raw samples each legal move using its predicted probability at temperature one. Greedy chooses the most probable "
             "legal move. Search considers the top legal candidates, simulates policy continuations, scores the resulting position "
             "and chooses the root move with the best mean lead. Depth includes the candidate move. Direct search scores the board "
             "immediately after each candidate. A positive margin requires a lead improvement over greedy. Mixtures select one "
             "component per move with the frozen probabilities below. The same mover-rank recipe serves both panels.")
    supplemental = ""
    if prefix:
        scope, details, rows = prefix_readout(prefix)
        supplemental = ('<h2>Exploratory comparison on complete openings</h2>'
                        f'<p>{escape(scope)}</p><p>{escape(details)}</p>' + table(PREFIX_HEADERS, rows))
    accounting_link = (f'<p><a href="{local_link(delivery_report, out)}">Versioned report and delivery costs</a></p>'
                       if delivery_report else "")
    body = [f'<p><strong>{escape(verdict)}</strong></p>', precision, dominance,
            f'<p>{escape(interruption_text(summary))}</p>' if interruption_text(summary) else "", supplemental, chart(data),
            *(f'<p>{escape(note)}</p>' for note in weaknesses(data)),
            '<h2>What was tested</h2>', f'<p>{escape(scope_text())}</p>',
            '<p>The Human SL target is 50%. For an adjacent internal step the stronger setting’s design target rises from '
            'about 57% at 11k vs 12k to about 63% at 1k vs 2k. The European rating model gives '
            '<code>1 / (1 + ((3300 − Rstrong) / (3300 − Rweak))⁷)</code>, using <code>R = 2100 − 100 × kyu</code>. '
            'These values guide this experiment. A human grade gap depends on its rating system and playing conditions.</p>',
            table(("Stage", "Pairs per cell", "Rules", "Scheduled games", "W/L/D/U", "Verified"), stage_count(data)),
            f'<p>{escape(scoring_text())}</p>',
            selector(data), '<h2>Choosing one rule</h2>',
            '<p>The selection rule minimizes worse-family loss, breaking ties by the mean of the two '
            'losses and then the declared simplicity order. Raw sampling and the previous per-rank choices are controls. '
            'Independent confirmation requires new blocks and a locked screening choice when a challenger qualifies.</p>',
            table(LOSS_HEADERS, loss_rows(data)), '<h2>Paired change on fresh games</h2>',
            '<p>Negative values bring the rule closer to target. The unresolved range allows the candidate and control to take '
            'opposing unresolved outcomes. The paired intervals use the same two-color game blocks across all comparisons. '
            'The direct comparison of the two controls is descriptive.</p>',
            table(CHANGE_HEADERS, comparison_rows(data)), f'<p>{escape(threshold_text())}</p><p>{escape(design_text(data))}</p>',
            '<details><summary>Move rules and exact per-rank probabilities</summary>', f'<p>{escape(rules)}</p>',
            recipes(freeze), '</details><details><summary>Opening, seed and evidence scope</summary>',
            f'<p>Reversing colors used the same dealt opening for self-play and the empty board for Human SL. Each '
            'fresh block supplied independently seeded player streams, matched across rules at each matchup and color. '
            'Technical probes, screening and confirmation used disjoint blocks. The cohort in Human SL labels the corresponding '
            'seed block. Protected human confirmation data stayed closed.</p>',
            f'<p>Seed domain <code>{escape(freeze["protocol"]["seed_domain"])}</code>. Checkpoint manifest '
            f'<code>{escape(freeze["checkpoint"]["sha256"])}</code>. Source <code>{escape(freeze["source"]["commit"])}</code>.</p>',
            f'<p>{escape(verification_text(verified))}</p></details>',
            '<h2>Resources</h2>', f'<p>{escape(cost_text(costs))}</p>', accounting_link,
            '<details><summary>Earlier calibration and the source checkpoint’s training curves</summary>',
            f'<p>{escape(history_text(earlier))}</p>',
            f'<p><a href="{local_link(ROOT/earlier["self_review"]["path"], out)}">Earlier cross-rank comparison</a> · '
            f'<a href="{local_link(ROOT/earlier["prior_sl"]["review"]["path"], out)}">Earlier same-rank Human SL comparison</a></p>',
            '<p>This study performed zero training updates. Choose <strong>Source checkpoint training</strong> below to see '
            'the earlier training-monitor and stopping-validation measurements at their saved checkpoints.</p>',
            learning_review.insert("<main></main>", learning).removesuffix("\n<main></main>"), '</details>',
            '<p><a href="report-v1.md">Short report</a> · <a href="cells-v1.csv">Every matchup</a> · '
            '<a href="methods-v1.csv">All method losses</a> · <a href="comparisons-v1.csv">Paired changes</a> · '
            '<a href="manifest-v1.json">Input and output hashes</a></p>']
    return page("".join(body), "Can one KengGo move rule meet both calibration targets?")


def publish(run, summary_path, output, pin, *, costs_path=None, report_path=None):
    if output.exists() or (report_path and report_path.exists()):
        raise ValueError("Publication requires a new output directory and a new report path")
    freeze = json.loads(checked(run/"freeze.json", pin))
    summary = json.loads(summary_path.read_bytes())
    if summary["schema"] != "kyu_joint_summary_v1" or summary["freeze_sha256"] != pin:
        raise ValueError("Summary differs from the pinned joint calibration freeze")
    data = summary["analysis"]
    validate(freeze, data)
    verified = summary["verification"]
    counts = [verified[k] for k in ("admitted_with_probe", "attempted_with_probe", "completed_receipts_with_probe", "verified_with_probe")]
    if any(type(v) is not int or v < 0 for v in counts) or sorted(counts, reverse=True) != counts:
        raise ValueError("Invalid total verification counts")
    costs, costs_ref = read_costs(run, summary, costs_path, pin)
    learning, earlier = training_history(freeze)
    prefix = interrupted_prefix(run, freeze, pin, summary)
    plot = chart(data)
    if prefix:
        scope, details, _ = prefix_readout(prefix)
        plot = (chart({"stages": {"screen": prefix["stage"]}}, heading="Exploratory losses on complete openings")
                + f'<p>{escape(scope)}</p><p>{escape(details)}</p>')
    compact = page(plot + f'<p>{escape(finding(data))}</p><p>{escape(interruption_text(summary))}</p>',
                   "Joint calibration against both targets")
    files = {"review-v1.html": review(data, summary, freeze, costs, learning, earlier, output, prefix, report_path),
             "chart-v1.html": compact, "report-v1.md": report(data, summary, costs, output, output, prefix),
             "cells-v1.csv": csv_text(cells_csv(data), CELL_COLUMNS),
             "methods-v1.csv": csv_text(methods_csv(data), METHOD_COLUMNS),
             "comparisons-v1.csv": csv_text(comparisons_csv(data), COMPARE_COLUMNS)}
    if prefix:
        files["complete-openings-v1.json"] = json.dumps(prefix, allow_nan=False) + "\n"
    manifest = {"schema": "kyu_joint_review_v1", "freeze": reference(run/"freeze.json"), "summary": reference(summary_path),
                "costs": costs_ref if costs_ref else ("embedded_in_summary" if costs is not None else None),
                "history_sources": [earlier["release"], earlier["prior_summary"], earlier["self_review"]],
                "publisher": reference(Path(__file__)), "learning_component": learning_review.source_pins(),
                "files": {name: {"sha256": sha256(value.encode()).hexdigest(), "bytes": len(value.encode())}
                          for name, value in files.items()}}
    files["manifest-v1.json"] = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    for name, value in files.items():
        with (output/name).open("x", encoding="utf-8", newline="") as stream:
            stream.write(value)
    if report_path is not None:
        with report_path.open("x", encoding="utf-8") as stream:
            stream.write(report(data, summary, costs, output, report_path.parent, prefix))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--costs", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    publish(args.run, args.summary, args.outdir, args.freeze_sha256, costs_path=args.costs, report_path=args.report)
    print(args.outdir/"review-v1.html")
