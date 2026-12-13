"""Export the compact score chart for a published rank-gap comparison."""

import argparse
from html import escape
from pathlib import Path

from report_rank_gap_retrain import artifact, chart, findings, read


STYLE = """
* {box-sizing: border-box}
body {margin: 0; color: var(--foreground, #203030); font: 14px/1.4 var(--font-sans, system-ui)}
h1 {font-size: 20px; margin: 0 0 4px}
h3 {font-size: 15px; margin: 8px 0 4px}
p {margin: 5px 0}
.key, footer {font-size: 12px}
.panels {display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px}
.match {border-top: 1px solid var(--border, #d3d9da); padding: 4px 0}
.match h4 {display: flex; justify-content: space-between; align-items: baseline; margin: 0; font-size: 13px}
.match h4 small {font-size: 11px; font-weight: normal}
.bar-line {display: grid; grid-template-columns: 26px minmax(30px, 1fr) 81px; gap: 5px;
           align-items: center; font-size: 11px; font-variant-numeric: tabular-nums}
.bar-line.old {--bar: var(--chart-2, #756644)}
.bar-line.new {--bar: var(--chart-1, #087773)}
.track {height: 13px; position: relative; background: var(--secondary, #eef0ed)}
.track i {display: block; position: absolute}
.fill, .unknown {top: 6px; height: 5px}
.fill {left: 0; background: var(--bar)}
.unknown {background: repeating-linear-gradient(125deg, var(--bar) 0 1px, transparent 1px 3px)}
.ci {height: 4px; top: 1px; border: 1px solid var(--bar); border-bottom: 0}
.target {height: 13px; border-left: 2px solid var(--warning, #aa4b1c)}
.value {text-align: right}
details {font-size: 11px}
summary {cursor: pointer}
.table-scroll {overflow-x: auto}
table {border-collapse: collapse}
th, td {padding: 3px; text-align: left}
footer {margin-top: 8px}
@media (max-width: 620px) {.panels {grid-template-columns: minmax(0, 1fr); gap: 4px}}
"""


def export(folder):
    folder = Path(folder)
    manifest = read(folder / "manifest.json")
    if manifest["schema"] != "rank_gap_retrain_publication_v1":
        raise ValueError("Expected the published rank-gap comparison manifest")
    saved = artifact(manifest["artifacts"], "summary.json")
    summary = read(folder / "summary.json", saved["sha256"])
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Light-direct scores before and after retraining</title><style>{STYLE}</style></head>
<body><main><h1>Light-direct scores before and after retraining</h1>
<p>{escape(findings(summary)[0])}</p>
<p class="key">Each matchup has 100 games per checkpoint. Bars show scores on a 0–100% scale.
Hatching spans the unresolved games. The vertical mark is the target. The brackets show a 95% interval for each score.</p>
<div class="panels">{chart(summary["cells"])}</div>
<footer><a href="review.html">Full comparison and training curves</a></footer></main></body></html>
"""
    output = folder / "matched-scores-v1.html"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(page)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing the published summary and its manifest")
    print(export(parser.parse_args().folder))
