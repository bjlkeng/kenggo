"""Publish the two frozen cross-rank panels from independently reconciled local evidence."""

import argparse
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
from kyu_cross_rank_statistics import analyze, join_results, OUTCOMES, PANELS, REPEATS, SEED


ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = ROOT / "manifests/e4_four_core_preflight_v1.json"
PREFLIGHT_PIN = "7887a05409e0770d42330209efcef8c0abf40d58a1395297de8201cb69dc7ecf"
HUMAN_SL = ROOT / "manifests/e4_kyu_calibration_v1.json"
HUMAN_SL_PIN = "734530a7fa40d55efe1650dac2054dcae1c2a9b4444828a0d3061a1cf0de5c9a"
PLAN = ROOT / "plan/e4_cross_rank_selfplay_v1.md"
PANEL = {"rank_only": "Rank input alone", "rank_and_search": "Rank and selected search"}
VERDICT = {"supported_step": "Supported step", "supported_reversal": "Supported reversal",
           "insufficient_evidence": "Insufficient evidence", "descriptive": "Descriptive"}
RULE = {"raw": "Raw sample", "greedy": "Top move", "wider": "5 candidates", "deeper": "5 plies",
        "twelve": "12 simulations", "three": "3 simulations", "narrow": "2 candidates", "margin2": "2-point margin"}
GAME_FIELDS = ("id", "panel", "edge", "stronger", "weaker", "kind", "opening", "cohort", "stronger_color",
               "outcome", "verified", "reason", "plies", "sgf")


def checked(path, pin):
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError(f"File differs from the expected hash: {path}")
    return data


def relative(path, directory):
    return os.path.relpath(path.resolve(), directory.resolve())


def texts():
    return {
        "scoring": "Scores use the nominally stronger setting’s perspective. A win earns one point and a draw earns half. "
                   "The score range assigns every unresolved game first zero, then one point. Every scheduled game counts.",
        "intervals": "Intervals resample whole color pairs within each opening cohort 100,000 times. The outside ends of "
                     "the two unresolved-assignment intervals give the reported range. A constant endpoint uses a bounded-mean "
                   "Hoeffding interval. The 11 primary adjacent tests use a Bonferroni adjustment with a 95% familywise target.",
        "verdicts": "A supported step requires the entire adjusted interval above 50%, all scheduled games verified and at most "
                    "10% unresolved. An adjusted interval entirely below 50% under the same coverage rule supports a reversal. "
                    "The wider gaps and the selected-search panel are descriptive.",
        "contrasts": "Each difference is the stronger setting’s score with the two selected rules minus its raw score on the "
                     "same openings, colors and player seeds. Both panels use each resampled opening together. The lower bound "
                     "credits unresolved games to raw, and the upper bound credits them to selected search.",
        "scope": "Both colors used frozen checkpoint 250008, their own rank input and missing clocks. The 64 openings came "
                 "from two exposed development cohorts, with eight moves supplied before play. Each color reversal used the "
                 "same opening. The result measures KengGo’s internal ordering from move nine. Human rank and the size of a "
                 "human kyu step require separate evidence.",
        "play": "Raw play sampled from the legal policy at temperature 1. Top move played its most probable legal action. "
                "Search considered the top candidates, simulated both colors at the searching player’s rank and used a GPU "
                "score estimate. Depth counts the candidate move and can end early at a game boundary. On real turns each "
                "opponent acted at its own rank. The frozen two-point margin kept the top move unless another candidate "
                "improved its estimated lead by that amount.",
    }


def historical_evidence():
    preflight = json.loads(checked(PREFLIGHT, PREFLIGHT_PIN))
    prior = next(r for r in preflight["publications"] if r["path"].endswith("/review-v1.html"))
    raw = checked(ROOT / prior["path"], prior["sha256"])
    match = re.search(rb'<script id="learning-data" type="application/json">(.*?)</script>', raw, re.S)
    if not match:
        raise ValueError("Missing the saved training and validation history")
    learning = json.loads(match[1])
    source_pin = preflight["checkpoint_and_openings"]["trained_checkpoint_sha256"]
    for item in learning["runs"]:
        item["current"] = False
        if any((model.get("checkpoint") or {}).get("sha256") == source_pin for model in item["training"].values()):
            item["short"] = "Source training"
    current = learning_review.normalize({"bundle_id": "e4_cross_rank_selfplay_v1", "training": {}, "evaluations": {}}, {
        "title": "Cross-rank KengGo self-play", "short": "Cross-rank play",
        "description": "The two panels used frozen checkpoint 250008 at each real mover’s rank. This run played games "
                       "with zero training updates. Historical loss and accuracy are available for earlier runs."
    })
    current["current"] = True
    learning["runs"].append(current)
    learning["history_sources"].append(prior)
    history = json.loads(checked(HUMAN_SL, HUMAN_SL_PIN))
    rows = []
    for rank in sorted(history["selected"], key=lambda r: -int(r[:-1])):
        arm = history["selected"][rank]
        cell = history["results"]["confirmation"][rank][arm]
        rows.append({"rank": rank, "arm": arm, "counts": cell["counts"], "score_bounds": cell["score_bounds"],
                     "interval": cell["interval"], "verdict": history["verdicts"][rank]["status"]})
    earlier = {"rows": rows, "supported": sum(v["recommended"] is not None for v in history["verdicts"].values()),
               "confirmed_games": sum(r["counts"]["N"] for r in rows),
               "screen_games": sum(c["counts"]["N"] for by_rank in history["results"]["screen"].values()
                                   for c in by_rank.values()), "review": history["publication"]["review-v1.html"],
               "previous_forecast_hours": preflight["panel_projections"]["combined"]["hours"],
               "previous_gpu_page": prior}
    return learning, earlier


def collect(run, freeze_pin, verified_pin, costs_pin):
    from kyu_cross_rank_schedule import load_schedule

    freeze, slots = load_schedule(run, freeze_pin)
    spec = freeze["statistics"]
    if (spec["resamples"], spec["bootstrap_seed"], spec["pointwise_alpha"], spec["adjusted_alpha"],
        spec["max_unresolved"], spec["require_verified_coverage"]) != (REPEATS, SEED, .05, .05/11, .1, True):
        raise ValueError("Unrecognized frozen cross-rank decision rules")
    record = json.loads(checked(run / "verified-v1.json", verified_pin))
    costs = json.loads(checked(run / "accounting/final-v1.json", costs_pin))
    if record["freeze_sha256"] != freeze_pin or costs["freeze_sha256"] != freeze_pin:
        raise ValueError("Reconciled results and accounting must belong to the same freeze")
    if (any(type(costs[k]) not in (int, float) or not math.isfinite(costs[k]) or costs[k] < 0
            for k in ("cpu_seconds", "gpu_reserved_seconds", "elapsed_seconds"))
            or not isinstance(costs["scope"], str) or not costs["scope"].strip()):
        raise ValueError("Expected finite, nonnegative measured times and the cost scope")
    games = join_results(slots, record["slots"], run)
    stats = analyze(games, base_seed=spec["bootstrap_seed"], repeats=spec["resamples"])
    expected = {p: stats["totals"][p]["N"] for p in PANELS}
    if expected != {"rank_only": 1648, "rank_and_search": 864} or len(stats["cells"]) != 32 or len(stats["contrasts"]) != 16:
        raise ValueError("Expected both complete frozen schedules")
    learning, earlier = historical_evidence()
    return {"schema": "cross_rank_selfplay_review_v1", "inputs": {"freeze_sha256": freeze_pin, "verified_sha256": verified_pin,
             "costs_sha256": costs_pin, "preflight_release_sha256": PREFLIGHT_PIN, "human_sl_release_sha256": HUMAN_SL_PIN},
            **stats, "costs": costs, "history": earlier, "selected_rules": freeze["selected_rules"],
            "move_budgets": freeze["arm_budgets"], "games": [{k: g[k] for k in GAME_FIELDS} for g in games]}, learning


def format_range(bounds, *, difference=False):
    scale = [100*v for v in bounds]
    unit = " pp" if difference else "%"
    pair = [f"{x:+.1f}" if difference else f"{x:.1f}" for x in scale]
    return (pair[0] if bounds[0] == bounds[1] else " to ".join(pair)) + unit


def wldu(counts):
    return "/".join(str(counts[k]) for k in OUTCOMES)


def matchup(row):
    return row["stronger"] + " vs " + row["weaker"]


def evidence_label(rows):
    return ", ".join(f"{key.split('-')[1]} vs {key.split('-')[0]}" for key in rows) or "None"


def headlines(data):
    groups = data["primary_edges"]
    n, r, u = (len(groups[k]) for k in ("supported_step", "supported_reversal", "insufficient_evidence"))
    return (f"Among 11 adjacent raw-policy matchups, {n} supported the expected order, {r} supported a reversal "
            f"and {u} had insufficient evidence.")


def next_step(data):
    groups = data["primary_edges"]
    if data["whole_ladder_supported"]:
        return ("All 11 primary steps supported the expected order on these openings. Use the paired search comparisons "
                "to inspect how the selected move rules changed each matchup.")
    if groups["supported_reversal"]:
        return ("Inspect the shared openings and both colors for the supported reversals before treating those settings "
                "as increasing difficulty. A follow-up with fresh openings would test whether these reversals repeat.")
    if groups["supported_step"]:
        return ("Use the supported steps when an internal ordering is needed. Fresh color-reversed openings would "
                "help distinguish the remaining adjacent settings.")
    return "Keep the individual ranks provisional. The primary panel leaves the full order unconfirmed."


def profile_guidance(data):
    wider = {r["edge"]: r for r in data["cells"] if r["panel"] == "rank_only" and r["kind"] == "wider"}
    anchors = [wider.get(edge) for edge in ("12k-9k", "9k-6k")]
    if all(r and r["pointwise"]["interval"][0] > .5 for r in anchors):
        scores = " and ".join(f'{matchup(r)} scored {format_range(r["score_bounds"])}' for r in anchors)
        yield ("For a first set of internal difficulty presets, try raw 12k, 9k and 6k. On the wider matches, "
               f"{scores}. Both pointwise 95% intervals lay above 50%. Test these provisional presets on fresh "
               "color-reversed openings before release.")
    upper = [wider.get(edge) for edge in ("6k-3k", "3k-1k")]
    if all(r and r["pointwise"]["interval"][0] <= .5 <= r["pointwise"]["interval"][1] for r in upper):
        yield ("The raw 3k vs 6k and 1k vs 3k intervals both include 50%. Keep the upper settings in a provisional "
               "group until fresh games distinguish them.")

    changes = {r["edge"]: r for r in data["contrasts"]}
    opposed = [r for r in data["cells"] if r["panel"] == "rank_and_search" and r["kind"] == "adjacent"
               and r["pointwise"]["interval"][1] < .5 and changes[r["edge"]]["pointwise"]["interval"][1] < 0]
    if opposed:
        scores = ", ".join(f'{matchup(r)} ({format_range(r["score_bounds"])})' for r in opposed)
        yield (f"With the selected move rules, the stronger label scored below half for {scores}. On shared "
               "openings, switching both players’ rules lowered the stronger setting’s score in each matchup. The "
               "paired 95% intervals were entirely below zero. Keep those profiles out of an ordered difficulty menu "
               "for now. Test each matchup with the same search budget on both sides to isolate the rank input under search.")


def cell_rows(data):
    for c in data["cells"]:
        yield (PANEL[c["panel"]], matchup(c), c["kind"], c["pairs"], wldu(c["counts"]), wldu(c["by_color"]["B"]),
               wldu(c["by_color"]["W"]), f'{c["counts"]["verified"]}/{c["counts"]["N"]}', format_range(c["score_bounds"]),
               format_range(c["pointwise"]["interval"]), format_range(c["adjusted"]["interval"]) if c["adjusted"] else "—",
               VERDICT[c["verdict"]])


def comparison_rows(data):
    for c in data["contrasts"]:
        yield (matchup(c), c["pairs"], wldu(c["by_panel"]["rank_only"]), wldu(c["by_panel"]["rank_and_search"]),
               format_range(c["score_bounds"], difference=True), format_range(c["pointwise"]["interval"], difference=True))


CELL_HEADERS = ("Panel", "Stronger vs weaker", "Gap", "Pairs", "W/L/D/U", "Stronger Black", "Stronger White",
                "Verified", "Score", "Pointwise 95%", "Adjusted range", "Evidence")
CONTRAST_HEADERS = ("Stronger vs weaker", "Shared pairs", "Raw W/L/D/U", "Search W/L/D/U", "Change", "Paired 95%")
BUDGET_HEADERS = ("Setting", "Ranks using the rule", "Simulations", "Root candidates", "Maximum plies", "Margin in points")


def budget_rows(data):
    yield ("Raw sample", "All ranks in the rank-input panel", 0, "—", 0, "—")
    ranks = sorted(data["selected_rules"], key=lambda r: -int(r[:-1]))
    for arm in dict.fromkeys(data["selected_rules"][r] for r in ranks):
        cfg = data["move_budgets"][arm]
        used = ", ".join(r for r in ranks if data["selected_rules"][r] == arm)
        searched = cfg["simulations"] > 0
        yield (RULE.get(arm, arm), used, cfg["simulations"], cfg["width"] if searched else "—",
               cfg["depth"] if searched else 0, cfg["margin_points"] if searched else "—")


def md_table(headers, rows):
    pipe = lambda row: "| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |"
    return "\n".join([pipe(headers), pipe(["---"]*len(headers)), *(pipe(row) for row in rows)])


def resources(costs):
    return (f'At the prepublication snapshot the study had used {costs["elapsed_seconds"]/3600:.3f} elapsed hours, '
            f'{costs["gpu_reserved_seconds"]/3600:.3f} GPU allocation hours and '
            f'{costs["cpu_seconds"]/3600:.3f} measured CPU-hours. {costs["scope"]}')


def unresolved(data):
    lines = []
    for panel in PANELS:
        tally = data["totals"][panel]
        reasons = {}
        for row in data["cells"]:
            if row["panel"] == panel:
                for reason, count in row["unresolved_reasons"].items():
                    reasons[reason] = reasons.get(reason, 0) + count
        why = ", ".join(f"{key} ({count})" for key, count in sorted(reasons.items(), key=lambda item: (-item[1], item[0])))
        lines.append(f'{PANEL[panel]} had {tally["verified"]:,}/{tally["N"]:,} verified slots and {tally["U"]} '
                     f'unresolved games' + (f" · {why}." if why else "."))
    return " ".join(lines)


def markdown(data, directory, output, run):
    methods = texts()
    groups = data["primary_edges"]
    outline = ["# Cross-rank KengGo self-play", "", headlines(data), "", methods["scope"], "",
               f'**Supported steps** · {evidence_label(groups["supported_step"])}',
               "", f'**Supported reversals** · {evidence_label(groups["supported_reversal"])}',
               "", f'**Insufficient evidence** · {evidence_label(groups["insufficient_evidence"])}',
               "", next_step(data), "", "\n\n".join(profile_guidance(data)), "", "## Results by matchup", "", methods["scoring"], "", methods["verdicts"], "", unresolved(data), "",
               md_table(CELL_HEADERS, cell_rows(data)), "", "## Effect of switching both move rules", "",
               methods["contrasts"], "", md_table(CONTRAST_HEADERS, comparison_rows(data)), "",
               "## Frozen move rules", "", methods["play"], "", md_table(BUDGET_HEADERS, budget_rows(data)), "",
               "## Uncertainty and cost", "", methods["intervals"], "", resources(data["costs"]), "",
               f'The earlier same-rank Human SL panel supported its 40–60% target at {data["history"]["supported"]} of '
               '12 settings. It used a different opponent at each rank. The cross-rank panel puts the two KengGo settings '
               'on the same board.', "",
               f'[Review games, comparisons and historical curves]({relative(output/"review-v1.html", directory)}) · '
               f'[Matchup CSV]({relative(output/"matchups-v1.csv", directory)}) · '
               f'[Paired differences CSV]({relative(output/"contrasts-v1.csv", directory)}) · '
               f'[Scheduled games CSV]({relative(output/"games-v1.csv", directory)}) · '
               f'[Match design]({relative(PLAN, directory)}) · '
               f'[Frozen protocol]({relative(run/"freeze.json", directory)}) · '
               f'[Verified original outcomes]({relative(run/"verified-v1.json", directory)}) · '
               f'[Resource receipt]({relative(run/"accounting/final-v1.json", directory)})']
    return "\n".join(outline) + "\n"


def csv_text(rows):
    rows = list(rows)
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def flat_intervals(cell):
    result = {"score_low": cell["score_bounds"][0], "score_high": cell["score_bounds"][1]}
    for key in ("pointwise", "adjusted"):
        item = cell[key]
        for name in ("interval", "if_all_U_worst", "if_all_U_best"):
            for i, side in enumerate(("low", "high")):
                result[f"{key}_{name}_{side}"] = item[name][i] if item else ""
        result[key + "_endpoint_methods"] = "|".join(item["endpoint_methods"]) if item else ""
    return result


def matchups_csv(data):
    for c in data["cells"]:
        yield {**{k:c[k] for k in ("panel", "edge", "stronger", "weaker", "kind", "stronger_rule", "weaker_rule", "pairs")},
               **c["counts"], **{f"{color}_{key}": n for color, v in c["by_color"].items() for key, n in v.items()},
               **flat_intervals(c), "verdict": c["verdict"], "exclusions": "|".join(c["exclusions"]),
               "unresolved_reasons": json.dumps(c["unresolved_reasons"],sort_keys=True), "bootstrap_seed": c["bootstrap_seed"]}


def contrasts_csv(data):
    for c in data["contrasts"]:
        yield {**{k:c[k] for k in ("edge","stronger","weaker","kind","pairs")},
               **{f"{panel}_{k}":v for panel, row in c["by_panel"].items() for k,v in row.items()}, **flat_intervals(c),
               "bootstrap_seed": c["bootstrap_seed"]}


def html_table(headers, rows):
    values = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    columns = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    return f'<div class="xr-scroll"><table><thead><tr>{columns}</tr></thead><tbody>{values}</tbody></table></div>'


def score_chart(data, selectable):
    parts = ['<section id="xr-chart" aria-label="Cross-rank scores"><h2>Score for the stronger rank setting</h2>',
             '<div class="xr-controls"><label>Panel <select id="xr-panel">' +
             "".join(f'<option value="{p}">{PANEL[p]}</option>' for p in PANELS) +
             '<option value="shared">Change with search</option></select></label>'
             '<label>Matchups <select id="xr-gap"><option value="adjacent">Adjacent</option>'
             '<option value="wider">Wider gaps</option></select></label></div>']
    for panel in (*PANELS, "shared"):
        difference = panel == "shared"
        for kind in ("adjacent", "wider"):
            selected = [c for c in (data["contrasts"] if difference else data["cells"])
                        if c["kind"] == kind and (difference or c["panel"] == panel)]
            primary = panel == "rank_only" and kind == "adjacent"
            label = "Adjusted range across 11 adjacent steps" if primary else "Pointwise 95% interval"
            guide = ("The center is zero percentage points of change." if difference else
                     "The center is an even score of 50%.")
            parts += [f'<div class="xr-chart-group" data-panel="{panel}" data-kind="{kind}"' +
                      ("" if primary else " hidden") + '>',
                      f'<p class="xr-note"><i class="xr-key"></i> Observed range with unresolved games · '
                      f'<i class="xr-key xr-key-ci"></i> {label}. {guide}</p>']
            for c in selected:
                score = c["score_bounds"]
                ci = c["adjusted" if primary else "pointwise"]["interval"]
                values = [100*(v+1)/2 if difference else 100*v for v in (*ci, *score)]
                clo, chi, lo, hi = values
                name = escape(matchup(c))
                if selectable:
                    name = f'<button type="button" class="xr-edge-button" data-edge="{escape(c["edge"])}">{name}</button>'
                parts.append(f'<div class="xr-row" data-edge="{escape(c["edge"])}"><span>{name}</span>'
                             f'<span class="xr-track" aria-hidden="true"><i class="xr-ci" style="left:{clo:.5f}%;'
                             f'width:{chi-clo:.5f}%"></i><i class="xr-score" style="left:{lo:.5f}%;width:{hi-lo:.5f}%"></i></span>'
                             f'<span class="xr-value">{format_range(score,difference=difference)}</span>'
                             f'<span class="xr-limits">{format_range(ci,difference=difference)}</span></div>')
            parts.append('</div>')
    return "".join(parts) + "</section>"


CHART_SCRIPT = """
const panel=document.querySelector('#xr-panel'), gap=document.querySelector('#xr-gap');
function showCharts(){
 for(const group of document.querySelectorAll('.xr-chart-group')) {
   group.hidden=group.dataset.panel!==panel.value || group.dataset.kind!==gap.value;
 }
}
panel.addEventListener('change',showCharts);gap.addEventListener('change',showCharts);
"""


def page(title, body, js, *, compact=False):
    style = """
:root{color-scheme:light dark;--xr-fg:var(--foreground,#152a31);--xr-muted:var(--muted-foreground,#526970);
 --xr-bg:var(--background,#f9fbfb);--xr-edge:var(--border,#c1d0d3);--xr-score:var(--chart-2,#08725f);
 --xr-ci:var(--chart-1,#729baf)}
@media(prefers-color-scheme:dark){:root{--xr-fg:var(--foreground,#e1eded);--xr-muted:var(--muted-foreground,#b3c6ca);
 --xr-bg:var(--background,#142226);--xr-edge:var(--border,#435a5f);--xr-score:var(--chart-2,#68d3af);--xr-ci:var(--chart-1,#7fb3ce)}}
*{box-sizing:border-box}body{margin:0;background:var(--xr-bg);color:var(--xr-fg);font:16px/1.48 var(--font-sans,system-ui,sans-serif)}
main{max-width:1060px;margin:auto;padding:24px}.xr-page h1{font-size:clamp(26px,4vw,36px);line-height:1.17}
.xr-page h2{font-size:21px;line-height:1.25;margin:24px 0 10px}.xr-page p{margin:8px 0 12px}
.xr-controls{display:flex;flex-wrap:wrap;gap:8px 22px;align-items:center}.xr-controls label{font-weight:620}
select,button{font:inherit;color:inherit}select{max-width:100%;padding:2px 4px}
.xr-note,.xr-limits{color:var(--xr-muted);font-size:.88rem}.xr-row{display:grid;grid-template-columns:90px minmax(28px,1fr) 123px 136px;
 align-items:center;gap:10px;padding:4px 0;font-variant-numeric:tabular-nums}
.xr-row .xr-limits,.xr-row .xr-value{text-align:right}.xr-track{height:16px;position:relative;min-width:18px;
 background:linear-gradient(to right,transparent calc(50% - 1px),var(--xr-edge) 50%,transparent calc(50% + 1px))}
.xr-ci,.xr-score{position:absolute;top:6px;height:4px;background:var(--xr-ci);border-radius:2px;min-width:1px}
.xr-score{top:3px;height:10px;min-width:3px;background:var(--xr-score);transform:translateX(-1px)}
.xr-key{display:inline-block;width:12px;height:8px;background:var(--xr-score)}.xr-key-ci{background:var(--xr-ci);height:4px}
.xr-edge-button{border:0;background:transparent;padding:0;cursor:pointer;text-decoration:underline;text-decoration-color:var(--xr-edge)}
.xr-scroll{overflow-x:auto;margin:6px 0 16px}.xr-page table{border-collapse:collapse;width:100%;font-size:.92rem}
.xr-page td,.xr-page th{text-align:left;padding:5px 9px;border-bottom:1px solid var(--xr-edge);white-space:nowrap}
.xr-page :is(a,button.xr-edge-button){color:var(--xr-score)}summary{cursor:pointer;font-weight:650}
.xr-page [hidden]{display:none!important}.xr-page details{margin:18px 0}
@media(max-width:600px){main{padding:14px}.xr-row{grid-template-columns:68px minmax(20px,1fr) 85px 96px;gap:5px;font-size:.84rem}
 .xr-row .xr-limits,.xr-row .xr-value{font-size:.79rem}.xr-page td,.xr-page th{padding:5px 7px}.xr-controls{gap:5px 12px}}
"""
    if compact:
        style += """
html,body,main{background:transparent;margin:0;padding:0}main{max-width:none}.xr-page h2{font-size:20px;margin:0 0 8px}
.xr-page .xr-note{font-size:.83rem}.xr-row{padding:2px 0}.xr-controls{font-size:.88rem}
"""
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{style}</style></head>'
            f'<body><main class="xr-page">{body}</main><script>{js}</script></body></html>')


def history_table(history):
    rows = [(r["rank"], RULE.get(r["arm"], r["arm"]), wldu(r["counts"]), format_range(r["score_bounds"]),
             format_range(r["interval"]), r["verdict"].capitalize()) for r in history["rows"]]
    return html_table(("Rank", "Selected rule", "W/L/D/U", "Score", "Fresh 95%", "Verdict"), rows)


def review(data, learning, output, run):
    methods, hist = texts(), data["history"]
    parts = ['<h1 id="replay-title">Does KengGo’s stronger rank setting win?</h1>',
             f'<p><strong>{escape(headlines(data))}</strong></p><p>{escape(methods["scope"])}</p>',
             '<p>' + " · ".join(f'{PANEL[p]} <strong>{data["totals"][p]["N"]:,} games</strong>' for p in PANELS) + '</p>',
             *(f'<p>{escape(paragraph)}</p>' for paragraph in profile_guidance(data)),
             score_chart(data, True), '<p class="xr-note">The score range and its uncertainty appear at the right of each row. '
             'Select a matchup to see the color split and original games.</p>',
             '<section id="xr-detail"><h2>Matchup details</h2><div class="xr-controls">'
             '<label>Matchup <select id="xr-edge"></select></label></div><p id="xr-summary"></p>'
             '<div id="xr-color"></div><p id="xr-reasons"></p></section>',
             '<details id="xr-game-details"><summary>Original games and outcome examples</summary>'
             '<p id="xr-examples"></p><div class="xr-controls"><label>Outcome <select id="xr-outcome">'
             '<option value="all">All outcomes</option><option value="W">Win</option><option value="L">Loss</option>'
             '<option value="D">Draw</option><option value="U">Unresolved</option></select></label></div>'
             '<div class="xr-scroll"><table><thead><tr><th>Panel</th><th>Opening</th><th>Stronger color</th>'
             '<th>Result</th><th>Plies</th><th>Reason</th><th>Original game</th></tr></thead>'
             '<tbody id="xr-games"></tbody></table></div></details>',
             '<h2>Decision and uncertainty</h2>', f'<p>{escape(next_step(data))}</p>', f'<p>{escape(unresolved(data))}</p>',
             *(f'<p>{escape(methods[k])}</p>' for k in ("scoring", "intervals", "verdicts", "contrasts")),
             '<details><summary>Frozen move rules and lookahead budgets</summary>'
             f'<p>{escape(methods["play"])}</p>' + html_table(BUDGET_HEADERS, budget_rows(data)) + '</details>',
             f'<h2>Resources</h2><p>{escape(resources(data["costs"]))}</p>',
             f'<p>The four-core preflight estimated {hist["previous_forecast_hours"]["central"]:.1f} hours for both panels, '
             f'with {hist["previous_forecast_hours"]["shorter"]:.1f} to {hist["previous_forecast_hours"]["longer"]:.1f} hours '
             'across its shorter and longer game scenarios.</p>',
             '<details id="xr-earlier"><summary>Earlier same-rank Human SL calibration</summary>'
             f'<p>{hist["screen_games"]:,} screening games and {hist["confirmed_games"]:,} independent confirmation games '
             f'tested KengGo against same-rank KataGo Human SL. The 40–60% score target was supported at {hist["supported"]} '
             'of 12 settings. Each rank faced a different opponent. The selected rules from that study define the search panel here.</p>',
             history_table(hist), f'<a href="{escape(relative(ROOT/hist["review"]["path"],output))}">Complete earlier comparison</a></details>',
             '<details id="xr-history"><summary>Historical training and validation curves</summary>'
             '<p>Choose <strong>Source checkpoint training</strong> to inspect the model used by both players.</p>' +
             learning_review.insert("<main></main>", learning).removesuffix("\n<main></main>") + '</details>',
             '<p><a href="report-v1.md">Full report</a> · <a href="matchups-v1.csv">All matchups</a> · '
             '<a href="contrasts-v1.csv">Paired changes</a> · <a href="games-v1.csv">All scheduled games</a> · '
             f'<a href="{escape(relative(PLAN,output))}">Match design</a> · '
             f'<a href="{escape(relative(run/"freeze.json",output))}">Freeze</a> · '
             f'<a href="{escape(relative(run/"accounting/final-v1.json",output))}">Accounting</a></p>']
    games = [{**g, "href": relative(run/g["sgf"], output) if g["sgf"] else None} for g in data["games"]]
    payload = {"cells": data["cells"], "contrasts": data["contrasts"], "games": games,
               "panels": PANEL, "verdicts": VERDICT, "rules": RULE}
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    parts.append(f'<script type="application/json" id="xr-data">{encoded}</script>')
    return page("Cross-rank KengGo self-play", "".join(parts), CHART_SCRIPT + DETAIL_SCRIPT)


DETAIL_SCRIPT = """
const data=JSON.parse(document.querySelector('#xr-data').textContent);
const element=id=>document.getElementById(id);
const edge=element('xr-edge'),outcome=element('xr-outcome');
const keys=['W','L','D','U'];
function scores(v,delta=false){
 const pct=x=>(100*x).toFixed(1);
 return (v[0]===v[1]?pct(v[0]):pct(v[0])+' to '+pct(v[1]))+(delta?' pp':'%');
}
function wldu(c){return keys.map(k=>c[k]).join('/');}
function label(e){return e.stronger+' vs '+e.weaker;}
function make(tag,value){
 const n=document.createElement(tag);
 if(value!==undefined)n.textContent=value;
 return n;
}
function link(text,href){const a=make('a',text);a.setAttribute('href',href);return a;}
function table(headers,rows){
 const wrap=make('div');wrap.className='xr-scroll';
 const t=make('table'),h=make('tr');headers.forEach(v=>h.append(make('th',v)));
 const head=make('thead');head.append(h);t.append(head);
 const body=make('tbody');
 for(const data of rows){const row=make('tr');data.forEach(v=>row.append(make('td',v)));body.append(row);}
 t.append(body);wrap.append(t);return wrap;
}
function entries(){
 return panel.value==='shared'?data.contrasts.filter(e=>e.kind===gap.value):
 data.cells.filter(e=>e.kind===gap.value && e.panel===panel.value);
}
function pickEdges(){
 const current=edge.value;edge.replaceChildren();
 for(const e of entries()){const opt=make('option',label(e));opt.value=e.edge;edge.append(opt);}
 if([...edge.options].some(opt=>opt.value===current))edge.value=current;
 detail();
}
function detail(){
 const delta=panel.value==='shared';
 const c=entries().find(e=>e.edge===edge.value);
 const raw=data.cells.find(e=>e.panel==='rank_only' && e.edge===c.edge);
 const selected=data.cells.find(e=>e.panel==='rank_and_search' && e.edge===c.edge);
 const base=data.games.filter(g=>g.edge===edge.value);
 const common=new Set(base.filter(g=>g.panel==='rank_and_search').map(g=>g.opening));
 const games=base.filter(g=>delta?common.has(g.opening):g.panel===panel.value);
 const rule=(cell,who)=>data.rules[cell[who+'_rule']] || cell[who+'_rule'];
 const coverage=x=>x.verified+'/'+x.N;
 const rows=[];
 if(delta){
   element('xr-summary').textContent='Change with selected search on '+c.pairs+' shared openings · '+
     scores(c.score_bounds,true)+'. Paired 95% interval '+scores(c.pointwise.interval,true)+'.';
   for(const cell of [raw,selected]){
     for(const color of ['B','W']){
       const subset=games.filter(g=>g.panel===cell.panel && g.stronger_color===color);
       rows.push([data.panels[cell.panel],color==='B'?'Black':'White',...keys.map(k=>subset.filter(g=>g.outcome===k).length),
                  subset.filter(g=>g.verified).length+'/'+subset.length]);
     }
   }
 }else{
   const main=c.adjusted?' Adjusted range '+scores(c.adjusted.interval)+'.':'';
   const exclusions={incomplete_verified_coverage:'incomplete verified coverage',
     over_10_percent_unresolved:'over 10% unresolved',adjusted_interval_includes_half:'adjusted range includes 50%'};
   const why=c.exclusions.length?' ('+c.exclusions.map(k=>exclusions[k]).join(', ')+')':'';
   element('xr-summary').textContent=c.stronger+' uses '+rule(c,'stronger')+' and '+c.weaker+' uses '+rule(c,'weaker')+
     '. Score '+scores(c.score_bounds)+' over '+c.pairs+' openings. Pointwise 95% '+scores(c.pointwise.interval)+'.'+main+
     ' '+data.verdicts[c.verdict]+why+'.';
   for(const color of ['B','W']){
     const counts=c.by_color[color];
     rows.push([data.panels[c.panel],color==='B'?'Black':'White',...keys.map(k=>counts[k]),coverage(counts)]);
   }
 }
 element('xr-color').replaceChildren(table(['Panel','Stronger color',...keys,'Verified'],rows));
 const reasons=new Map();
 for(const g of games.filter(g=>g.outcome==='U'))reasons.set(g.reason,(reasons.get(g.reason)||0)+1);
 element('xr-reasons').textContent=reasons.size?'Unresolved games by reason · '+
   [...reasons.entries()].sort((a,b)=>b[1]-a[1] || a[0].localeCompare(b[0])).map(([k,n])=>k+' ('+n+')').join(', ')+'.':'All scheduled games had a verified score.';
 const examples=element('xr-examples');examples.replaceChildren();
 for(const p of delta?['rank_only','rank_and_search']:[panel.value]){
   const line=make('span');line.append(document.createTextNode(data.panels[p]+' · first scheduled verified example for each outcome · '));
   for(const [i,k] of keys.entries()){
     if(i)line.append(document.createTextNode(' · '));
     const g=games.find(g=>g.panel===p && g.outcome===k && g.verified && g.href);
     line.append(g?link(k+' opening '+g.opening,g.href):document.createTextNode(k+' none'));
   }
   examples.append(line,make('br'));
 }
 const body=element('xr-games');body.replaceChildren();
 for(const g of games.filter(g=>outcome.value==='all'||g.outcome===outcome.value)){
   const tr=make('tr');
   for(const v of [data.panels[g.panel],g.opening,g.stronger_color==='B'?'Black':'White',g.outcome,
                    g.plies??'—',g.reason])tr.append(make('td',v));
   const dest=make('td');if(g.href)dest.append(link('Open SGF',g.href));else dest.textContent='Unavailable';
   tr.append(dest);body.append(tr);
 }
 if(!body.rows.length){const tr=make('tr'),td=make('td','No scheduled game had this outcome.');td.colSpan=7;tr.append(td);body.append(tr);}
}
panel.addEventListener('change',pickEdges);gap.addEventListener('change',pickEdges);
edge.addEventListener('change',detail);outcome.addEventListener('change',detail);
for(const btn of document.querySelectorAll('.xr-edge-button'))btn.addEventListener('click',()=>{
 edge.value=btn.dataset.edge;detail();element('xr-detail').scrollIntoView({block:'start'});});
pickEdges();
"""


def publish(run, output, freeze_pin, verified_pin, costs_pin, report=None):
    if output.exists() or (report is not None and report.exists()):
        raise ValueError("Publish into a new output directory and a new report path")
    data, learning = collect(run, freeze_pin, verified_pin, costs_pin)
    game_rows = ({**g, "sgf": relative(run/g["sgf"], output) if g["sgf"] else None} for g in data["games"])
    files = {
        "summary-v1.json": json.dumps(data, allow_nan=False, sort_keys=True, indent=2)+"\n",
        "matchups-v1.csv": csv_text(matchups_csv(data)),
        "contrasts-v1.csv": csv_text(contrasts_csv(data)),
        "games-v1.csv": csv_text(game_rows),
        "review-v1.html": review(data, learning, output, run),
        "chart-v1.html": page("Cross-rank KengGo scores", score_chart(data, False), CHART_SCRIPT, compact=True),
        "report-v1.md": markdown(data, output, output, run),
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        with (output/name).open("x", encoding="utf-8", newline="") as dest:
            dest.write(content)
    if report is not None:
        with report.open("x", encoding="utf-8") as dest:
            dest.write(markdown(data, report.parent, output, run))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--verified-sha256", required=True)
    parser.add_argument("--costs-sha256", required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = publish(args.run, args.output, args.freeze_sha256, args.verified_sha256, args.costs_sha256, args.report)
    print(headlines(result))
