# /// script
# requires-python = "==3.12.*"
# dependencies = ["matplotlib==3.11.1", "numpy==2.5.1"]
# ///
"""Draw a compact offline summary from the pinned full review page."""

import argparse
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from statistics import median

import matplotlib
matplotlib.use("svg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


INK = "#24383d"
TEAL = "#146c64"
AMBER = "#a35817"
GRID = "#c8d3d2"


def interval(ax, y, point, limits, bounds=None):
    ax.hlines(y, *limits, color=INK, linewidth=1)
    ax.vlines(limits, y - .10, y + .10, color=INK, linewidth=1)
    if bounds is not None:
        ax.hlines(y, *bounds, color=TEAL, linewidth=4)
    ax.plot(point, y, "o", color=TEAL, markersize=5)


def graph(review):
    ranks = ("12k", "6k", "1k")
    pairs = ("12k/6k", "6k/1k", "12k/1k")
    arms = review["common"]["arms"]
    metrics = review["swaps"]["development"]["all"]["overall"]
    fig, (games, swaps, scores) = plt.subplots(3, 1, figsize=(6.3, 5.4))
    fig.subplots_adjust(left=.23, right=.96, top=.94, bottom=.07, hspace=1.02)
    for ax in fig.axes:
        ax.set_ylim(2.48, -.48)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.grid(axis="x", color=GRID, linewidth=.7)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for i, rank in enumerate(ranks):
        arm = arms[rank]
        interval(games, i, arm["score_bounds"][0], arm["interval"], arm["score_bounds"])
    games.set_yticks(range(3), [f"{r}  ({arms[r]['counts']['W']}/{arms[r]['counts']['N']})" for r in ranks])
    games.set_title("Wins against fixed Human SL 12k", loc="left")
    games.set_xlim(-.01, 1.01)
    games.set_xticks([0, .25, .50, .75, 1])
    games.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for i, pair in enumerate(pairs):
        point, lo, hi = metrics["top_" + pair]
        interval(swaps, i, point, [lo, hi])
    swaps.set_title("Top move changes on the same human position", loc="left")
    swaps.set_yticks(range(3), [p.replace("/", " → ") for p in pairs])
    swaps.set_xlim(-.005, .505)
    swaps.set_xticks([0, .10, .20, .30, .40, .50])
    swaps.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for i, (rank, outcome) in enumerate((("12k", "W"), ("12k", "L"), ("1k", "U"))):
        leads = sorted(g["pre_pass_lead"] for g in review["audit"]
                       if (g["rank"], g["outcome"]) == (rank, outcome) and g["pre_pass_lead"] is not None)
        if leads:
            scores.scatter(leads, [i + .10 * (j % 3 - 1) for j in range(len(leads))], color=AMBER, s=16)
            scores.vlines(median(leads), i - .20, i + .20, color=INK, linewidth=2)
    scores.set_title("Our estimated lead before our first pass (points)", loc="left")
    scores.set_yticks(range(3), ["12k wins", "12k losses", "1k unresolved"])
    scores.axvline(0, color=INK, linestyle=":", linewidth=.9)
    stream = StringIO()
    fig.savefig(stream, format="svg", transparent=True, metadata={"Date": None})
    plt.close(fig)
    return stream.getvalue().split("<svg", 1)[1]


def export(page, expected_sha256, output):
    raw = page.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Full review differs from its publication hash")
    pattern = r'<script (?=[^>]*\bid="expanded-data")(?=[^>]*\btype="application/json")[^>]*>(.*?)</script>'
    payload, = re.findall(pattern, raw.decode(), re.S)
    review = json.loads(payload)
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "kenggo-ydo.21",
                         "font.size": 10, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.titlesize": 11, "axes.titleweight": "bold"}):
        svg = "<svg" + graph(review)
    theme = {INK: "--foreground", TEAL: "--chart-1", AMBER: "--chart-2", GRID: "--border"}
    for color, variable in theme.items():
        svg = svg.replace(color, f"var({variable},{color})")
    difference = review["common"]["contrasts"]["6k-12k"]["interval"]
    interval_text = " to ".join(f"{100*x:+.1f}" for x in difference)
    caption = (f"Dots in the first panel show wins out of all 40 games. The thick segment adds unresolved games. "
               f"Whiskers in the first two panels show 95% whole-block or whole-game intervals. "
               f"The paired 6k minus 12k interval is {interval_text} percentage points. "
               "Each dot in the last panel is one earlier game. Short bars mark the medians. Positive scores favor our model.")
    html = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>Three rank diagnostics</title><style>'
            'html,body,figure{margin:0}body{font:14px/1.45 var(--font-sans,system-ui,sans-serif);'
            'color:var(--foreground,#24383d)}svg{width:100%;height:550px;display:block}figcaption{margin:.5em 0}'
            '@media(max-width:450px){svg{height:338px}}@media(prefers-color-scheme:dark){'
            ':root{color-scheme:dark}svg{--foreground:#e7efee;--chart-1:#79d6c5;--chart-2:#ffc286;--border:#576665}}'
            '</style></head><body><figure aria-label="Three rank diagnostics">' + svg +
            '<figcaption>' + caption + '</figcaption></figure></body></html>')
    svg_output = output.with_suffix(".svg")
    if output.exists() or svg_output.exists():
        raise FileExistsError("Choose unused output paths for both the figure and the HTML")
    with svg_output.open("x") as stream:
        stream.write(svg)
    with output.open("x") as stream:
        stream.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--page-sha256", required=True)
    args = parser.parse_args()
    export(args.page, args.page_sha256, args.output)
