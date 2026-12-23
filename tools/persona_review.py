"""Offline pilot evidence, including the learning review of the frozen backbone."""

from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re

from kenggo.learning_review import insert
from tools.persona_data import OUT, load

PRIOR = Path("runs/e2-rank-gap-scratch-2026-12-13/publication/review-v1/warm/review.html")
PRIOR_HASH = "875bb543e7eb6922ea273eae9c5582de76323af5adbf6423f5f8549795337b48"
LABELS = dict(base="Original", population="Population control", default="Shared default",
              shuffled="Rotated style", correct="Matching style")


def table(columns, rows):
    headers = "".join(f"<th>{escape(c)}</th>" for c in columns)
    entries = ["".join(f"<td>{escape(str(x))}</td>" for x in row) for row in rows]
    return f'<div class="scroll"><table><thead><tr>{headers}</tr></thead><tbody><tr>' + (
        "</tr><tr>".join(entries) + "</tr></tbody></table></div>")


def chart(epochs, arm, key):
    series = [[row[phase][arm][key] for row in epochs] for phase in ("train", "validation")]
    lo, hi = min(map(min, series)), max(map(max, series))
    lines = []
    for color, values in zip(("#007660", "#7743af"), series):
        points = " ".join(f"{60+36*i},{125-108*(y-lo)/max(hi-lo,1e-8):.3f}" for i, y in enumerate(values))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{points}"/>')
    title = "Move loss" if key == "nll" else "Move agreement"
    return f"""<div><b>{title}</b><svg viewBox="0 0 440 155" role="img" aria-label="{title} over ten epochs">
    <path d="M60 17H420 M60 125H420" stroke="#dce4e7"/><g font-size="13" fill="#456">
    <text x="0" y="20">{hi:.4f}</text><text x="0" y="128">{lo:.4f}</text>
    <text x="60" y="148">0</text><text x="212" y="148">Epoch</text><text x="404" y="148">10</text>
    </g>{''.join(lines)}</svg></div>"""


def learning_panels(curves):
    epochs = curves["epochs"]
    blocks = []
    for arm in ("correct", "population", "default", "base"):
        rows = []
        for row in epochs:
            pair = [row[phase][arm] for phase in ("train", "validation")]
            rows.append([row["epoch"], *[f"{a['nll']:.5f}" for a in pair], *[f"{a['top1']:.3%}" for a in pair]])
        saved = table(["Epoch", "Train loss", "Validation loss", "Train match", "Validation match"], rows)
        blocks.append(f"""<details {'open' if arm == 'correct' else ''}><summary>{LABELS[arm]}</summary>
        <div class="plots">{chart(epochs, arm, "nll")}{chart(epochs, arm, "top1")}</div>
        <details><summary>Epoch measurements</summary>{saved}</details></details>""")
    return "".join(blocks)


def comparison(cohort):
    metrics = cohort["metrics"]
    rows = [[label, f"{metrics[k]['nll']:.5f}", f"{metrics[k]['top1']:.3%}",
             f"{metrics[k]['pooled']:.5f}"] for k, label in LABELS.items()]
    result = table(["Policy", "Loss", "Top move match", "Loss per pooled move"], rows)
    rows = [[LABELS[k], f"{row['mean']:+.5f}", " to ".join(f"{x:+.5f}" for x in row["ci"]),
             f"{row['better']}/60"] for k, row in cohort["gains"].items()]
    result += table(["Comparison", "Matching style gain", "95% interval", "Histories improved"], rows)
    rows = [[f"{12-r}k", *[f"{metrics[k]['ranks'][r][0]:.4f}" for k in LABELS]] for r in range(12)]
    result += "<details><summary>Loss by rank input · five histories each</summary>" + table(
        ["Input", *LABELS.values()], rows) + "</details>"
    return f"<p>{cohort['moves']:,} moves in {cohort['sides']} later games.</p>" + result


def build():
    signal, results, curves = map(load, ("signal.json", "results.json", "curves.json"))
    opening = load("openings.json")["6k"]
    prior = PRIOR.read_bytes()
    if sha256(prior).hexdigest() != PRIOR_HASH:
        raise ValueError("Changed scratch review")
    previous = json.loads(re.search(r'id="learning-data" type="application/json">(.*?)</script>',
                                    prior.decode(), re.S)[1])
    gains = results["heldout"]["gains"]
    minimum = min(gains[k]["mean"] for k in ("population", "default", "shuffled"))
    decision = "met" if minimum >= .02 else "missed"
    metrics = results["heldout"]["metrics"]
    windows = []
    for count in ("5", "10", "20", "40"):
        suffix = "" if count == "40" else count
        score = metrics["correct" + suffix]["nll"]
        windows.append([count, f"{score:.5f}", f"{metrics['default']['nll'] - score:+.5f}",
                        f"{metrics['shuffled'+suffix]['nll'] - score:+.5f}"])
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>KengGo · Historical playing styles</title><style>
    body{{max-width:1060px;margin:auto;padding:20px;background:#f3f5f3;color:#172e31;font:16px/1.55 system-ui}}
    article,header{{padding:clamp(14px,3vw,32px);border:1px solid #dce4e7;background:white;border-radius:14px;margin:16px 0}}
    header{{color:#fff;background:#143b3d}}h1,h2{{line-height:1.2;margin:8px 0}}p{{max-width:85ch}}
    .scroll{{overflow:auto;margin:12px 0}}table{{font-size:14px;font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse}}
    th,td{{text-align:right;border-bottom:1px solid #dce4e7;padding:9px;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}
    summary{{cursor:pointer;font-weight:650;padding:8px 0}}.plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px}}
    .plots svg{{width:100%;display:block}}</style><body>
    <header>KENGGO &nbsp; / &nbsp; E3 &nbsp; · &nbsp; 23 DEC 2026
    <h1>Can playing history help predict later moves?</h1>
    <p>Style matching {decision} the pilot target. The smallest gain across the three controls was
    {minimum:+.5f} nats per move. We set a target of at least 0.02000 against each control.</p>
    <p>Private trial only. KGS names can be reused. Each style pools many games.
    Neither identities nor playing strength have been verified.</p></header>
    <article><h2>Try two styles</h2><p>Choose Black, 6k and Advanced → Top move.
    Start one game with A and another with B. Open at Q10 in both.
    In our browser test A answered D4 and B answered Q16. This example was selected to
    show a difference. Many positions give the same top move.</p>
    <p>On an empty board with the computer as Black, the same 6k network put
    {opening["A"]["star"]:.1%} of its probability on the four corner star points for A and
    {opening["B"]["star"]:.1%} for B. This measures the policy before sampling or search.
    Both chose Q16 as their top move on that board.</p></article>
    <article><h2>Style consistency</h2><p>{signal['correct']} of 120 matched the correct history among ten
    at the same rank, with 12 expected by chance. Each comparison used two sets of 20 earlier games.
    These correlations measure repeatability after subtracting each rank’s mean. Board geometry only
    approximates fighting, influence and invasions.</p>
    {table(["Move pattern","Correlation"], [[k,f"{v:.3f}"] for k,v in signal["correlations"].items()])}</article>
    <article><h2>Held-out histories · primary comparison</h2>
    <p>Five held-out histories per rank from 12k to 1k. Forty earlier games selected one of ten shared
    styles according to the most distinctive move pattern. We never fitted a vector to a username. Loss measures the probability assigned to the recorded move. Lower is better.
    Gains subtract the matching loss from the comparison loss. Each move has equal weight within its game.
    Each game, history and rank has equal weight at its level. Intervals resample histories within rank
    10,000 times and describe this one fit. Per-rank samples are small.</p>
    {comparison(results['heldout'])}
    <h3>How much history helps?</h3>{table(["Earlier games","Loss","Gain vs default","Gain vs rotated style"],windows)}
    <p>The rotated style comes from the next history in the same rank and cohort. The selected style can coincide.
    The population control trained on the same batches with no profile input.</p></article>
    <article><h2>Reference histories · secondary comparison</h2>
    <p>The first 35 earlier games from each of these 60 histories defined typical play by rank and the spread of each pattern. Both groups
    used all target moves in ten later games per history. No search was used for prediction.</p>
    {comparison(results['reference'])}</article>
    <article><h2>Policy training</h2><p>The original network stayed fixed. We trained for ten epochs using 32 moves
    from one side of each of 2,371 approved 2025 games. Each move contributed five style labels, one per
    pattern. The labels describe the training game itself. Validation used sampled moves in games 36–40
    from the 60 reference histories, with styles chosen from the first 35. The two samples differ in
    era and how labels were assigned. These plots pool moves and include epoch zero. We fixed the
    training length in advance. No historical game supplied gradients.
    No value or outcome target was used. Clocks and opponent ranks were hidden.</p>
    <p><strong style="color:#007660">Training · {curves['fit']:,} labelled examples</strong> &nbsp;
    <strong style="color:#7743af">Validation · {curves['dev']:,} moves</strong></p>
    {learning_panels(curves)}</article>
    <article><h2>Earlier backbone run · 13 December</h2>
    <p>Scratch model A trained for 93,756 updates on 18,213 games. Its separate 12k–1d sample
    measured 1.765485 loss and 51.175% agreement on 11,147 training moves, and 1.783782
    and 50.988% on 124,851 validation moves. The earlier samples differ from this pilot.
    Use the Original row above for a matched baseline.</p>
    <details><summary>Earlier runs and learning curves</summary><main></main></details></article></body></html>"""
    (OUT / "review.html").write_text(insert(page, previous))


if __name__ == "__main__":
    build()
