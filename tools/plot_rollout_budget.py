# /// script
# requires-python = "==3.12.*"
# dependencies = ["matplotlib==3.11.1", "numpy==2.5.1"]
# ///
"""Export the game, imitation and latency estimates as a standalone SVG."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import matplotlib
matplotlib.use("svg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def read_pin(path, expected):
    with Path(path).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Scientific plot input differs from its pin")
    return json.loads(Path(path).read_text())


def export(summary, output, expected):
    data = read_pin(summary, expected)
    imitation = read_pin(data["imitation"]["path"], data["imitation"]["sha256"])
    arms = ["raw", "greedy", "mcts3", "mcts6", "mcts12"]
    labels = ["Raw sample", "Top move", "3 simulations", "6 simulations", "12 simulations"]
    with plt.rc_context({"font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "kenggo-0nb.4"}):
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12, 3.5), layout="constrained")
        for i, arm in enumerate(arms):
            game, human = data["stats"]["arms"][arm], imitation["overall"][arm]["agreement"]
            for ax, point, limits in ((axes[0], game["score_bounds"][0], game["interval"]),
                                      (axes[1], human["estimate"], human["interval"])):
                ax.hlines(i, *limits, color="#54718b", lw=2)
                ax.plot(limits, [i, i], "|", color="#54718b", ms=9)
                ax.plot(point, i, "o", color="#17566b", zorder=3)
            axes[0].hlines(i, *game["score_bounds"], color="#bd6a28", lw=6)
            seconds = data["metrics"][arm]["median_decision_seconds"]
            if seconds is None:
                axes[2].text(.02, i, "Unavailable", transform=axes[2].get_yaxis_transform(), va="center")
            else:
                millis = 1000 * seconds
                axes[2].barh(i, millis, height=.46, color="#477b70")
                axes[2].annotate(f"{millis:.0f}", (millis, i), xytext=(4, 0), textcoords="offset points", va="center")
        axes[0].set_yticks(range(len(arms)), labels)
        axes[0].set_ylim(len(arms)-.5, -.5)
        for ax, title in zip(axes, ("Wins against Human SL 12k", "Agreement with human moves",
                                   "Median time per decision (ms)")):
            ax.set_title(title, loc="left", fontsize=11)
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
        for ax in axes[:2]:
            ax.set_xlim(0,1)
            ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        axes[0].axvline(.5, color="#909090", lw=1, ls="--")
        axes[2].set_xlim(0,axes[2].get_xlim()[1]*1.15)
        with output.open("x") as stream:
            fig.savefig(stream, format="svg", metadata={"Date": None,
                "Description": "Whiskers show 95% whole-block or whole-game intervals. Orange spans unresolved outcomes."})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--summary-sha256", required=True)
    args = parser.parse_args()
    export(args.summary, args.output, args.summary_sha256)
