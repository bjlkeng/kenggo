"""Make the offline review from frozen pilot artifacts. No inference or fitting."""

from hashlib import sha256
import json
import os
import re

import numpy as np

from kenggo.learning_review import insert
from tools.persona_individual import COUNTS, OUT, load, verify
from tools.persona_review import PRIOR, PRIOR_HASH, comparison, learning_panels, table
from tools.persona_score import summarize


def history_table(metrics):
    rows = []
    for count in COUNTS:
        suffix = "" if count == 40 else str(count)
        score = metrics["correct"+suffix]
        gains = [metrics[k]["nll"] - score["nll"] for k in ("default", "population", "shuffled"+suffix)]
        rows.append([count, f"{score['nll']:.5f}", f"{score['top1']:.2%}", *[f"{x:+.5f}" for x in gains]])
    return table(["Games", "Loss", "Top match", "vs default", "vs population", "vs rotation"], rows)


def diagnostic_panel():
    rows = []
    for kind, series in load("adaptation.json").items():
        for count, record in series.items():
            losses = record["loss"]
            rows.append([kind.capitalize(), count, f"{record['moves']:,}",
                         *[f"{losses[s]:.5f}" for s in (0, 10, 20, 30, 40, 50)]])
    return table(["Cohort", "Games", "Moves", *[f"Step {s}" for s in range(0, 51, 10)]], rows)


def earlier_comparison(results):
    rows = []
    for key in ("new", "known"):
        measures = results[key]["metrics"]
        for name, arm in (("Original", "base"), ("Earlier shared styles", "shared_style"),
                          ("Individual profile", "correct")):
            item = measures[arm]
            rows.append([key.capitalize(), name, f"{item['nll']:.5f}", f"{item['top1']:.3%}"])
    return table(["Cohort", "Run", "Move loss", "Top match"], rows)


def sensitivity(games):
    rows = []
    for kind in ("new", "known"):
        group = games[kind]
        moves = np.array([g["moves"] for g in group]).reshape(60, 10)
        gains = np.array([g["metrics"]["default"][0] - g["metrics"]["correct"][0]
                          for g in group]).reshape(60, 10)
        keep = moves >= 20
        if not keep.any(1).all():
            raise ValueError("This comparison needs at least one retained game for each history")
        longer = (gains * keep).sum(1) / keep.sum(1)
        rows.append([kind.capitalize(), f"{gains.mean():.5f}", f"{np.median(gains.mean(1)):.5f}",
                     f"{np.average(gains, weights=moves):.5f}", int((~keep).sum()), f"{longer.mean():.5f}"])
    return table(["Cohort", "Planned gain", "Median history", "Pooled moves",
                  "Short games", "Excluding short games"], rows)


def build():
    verify()
    results, games, curves, example = map(load, ("results.json", "games.json", "curves.json", "example.json"))
    if results != {name: summarize(rows) for name, rows in games.items()}:
        raise ValueError("Inconsistent paired metrics")
    prior = PRIOR.read_bytes()
    if sha256(prior).hexdigest() != PRIOR_HASH:
        raise ValueError("Changed earlier review")
    earlier = json.loads(re.search(r'id="learning-data" type="application/json">(.*?)</script>',
                                   prior.decode(), re.S)[1])
    gains = results["new"]["gains"]
    weakest = min(gains[k]["mean"] for k in ("default", "population", "shuffled"))
    outcome = "met" if weakest >= .02 else "missed"
    a, b = example["codes"]
    first, second = example["replies"]
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>KengGo · Anonymous profile review</title><style>
    body{{max-width:1050px;margin:auto;padding:16px;background:#f3f6f4;color:#183133;font:16px/1.55 system-ui}}
    article,header{{padding:clamp(14px,3vw,30px);border:1px solid #dce4e7;background:white;border-radius:14px;margin:16px 0}}
    header{{color:#fff;background:#143b3d}}h1,h2{{line-height:1.15;margin:8px 0}}p{{max-width:86ch}}
    .scroll{{overflow:auto;margin:12px 0}}table{{font-size:14px;font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse}}
    th,td{{text-align:right;border-bottom:1px solid #dce4e7;padding:10px;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}
    summary{{cursor:pointer;font-weight:650;padding:8px 0}}.plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px}}
    .plots svg{{width:100%;display:block}}.stats{{display:flex;gap:18px;flex-wrap:wrap}}
    .stats strong{{display:block;font-size:26px;color:#b1f1d5}}</style><body>
    <header>KENGGO &nbsp; / &nbsp; E3 &nbsp; · &nbsp; 23 DEC 2026
    <h1>Does a personal profile help?</h1>
    <div class="stats"><div><strong>{gains['default']['better']}/60</strong>new histories improved</div>
    <div><strong>{gains['default']['mean']:.5f}</strong>gain over default</div>
    <div><strong>{gains['shuffled']['mean']:.5f}</strong>gain over rotation</div></div>
    <p>The pilot {outcome} the target of 0.02 nats per move against each control.
    The smallest gain was {weakest:.5f}. One exploratory run on previously examined games
    cannot establish strength, account continuity or human perception.</p></header>
    <article><h2>Try it privately</h2>
    <p>Pick Black and {example['rank']}. Choose Advanced → Top move. Play {example['opening']}
    against {a} and {b} in separate games. The tested replies were {first} and {second}.
    We looked for an example with a visible difference. This pair changed the top reply
    on {example['distinct']} of {example['tested']} first placements.</p>
    <p>A–E contributed to training the shared adjustment. F–J received only new vectors.
    Each letter represents a different history at each rank. The menu labels describe earlier play.
    Try Varied for sampling. Default uses the shared adjustment alone. Original uses the existing model.</p></article>
    <article><h2>New profiles · primary comparison</h2>
    <p>Five profiles per rank from 12k to 1k. We froze the network and the style mapping,
    then fitted only eight numbers per new profile using earlier games. Lower loss means higher
    probability for the recorded move. Higher top match means more recorded moves ranked first.
    Gains subtract the matching loss from the comparison loss. The population control used the
    same batches without identity. Rotation substitutes another profile within rank and cohort.</p>
    {comparison(results["new"])}
    <h3>Earlier games available</h3>{history_table(results["new"]["metrics"])}
    <p>All rows use the same ten strictly later games per history. We average moves within games,
    then give each game, history and rank equal weight. The pooled column instead counts every
    move equally. Each 95% interval uses 10,000 resamples of whole histories within rank.
    Intervals condition on this fit. Per-rank samples are too small for qualification.</p></article>
    <article><h2>Known profiles · secondary comparison</h2>
    <p>These histories helped learn the mapping. All 40 earlier games contributed to the final
    vector fit after the shared weights were frozen. Evaluation uses only the ten later games.</p>
    {comparison(results["known"])}</article>
    <article><h2>How much do very short games matter?</h2>
    <p>These are gains over default. Each game receives equal weight in the planned comparison.
    Two games from one known history had just one and two recorded target moves. They contributed
    unusually large gains. As a follow-up check we excluded games with fewer than 20 target moves,
    then averaged within histories as before. All 120 histories retained at least eight games.</p>
    {sensitivity(games)}
    <p>This check was chosen after seeing the results. The original comparison keeps every game.</p></article>
    <article><h2>Shared styles and individual profiles</h2>
    {earlier_comparison(results)}
    <p>The earlier pilot trained ten pooled styles for ten epochs on 2,371 approved 2025 games,
    selecting one style from 40 earlier games. Its known column here uses the former reference
    group. We matched the exact evaluation games and original scores. The training sources and
    amounts changed, so the difference includes more than the effect of individual profiles.</p></article>
    <article><h2>Joint training and validation</h2>
    <p>Only the policy adjustment and its vectors learned. The backbone, value and score evaluator
    stayed frozen. The first 35 games for each known history supplied training and the next five
    supplied validation. Up to 32 target moves per game were sampled. These plots pool sampled
    moves and include every checkpoint from zero to the fixed tenth epoch. No stopping decision
    used validation. Clocks, opponent rank and outcomes were unused. There are no value losses.</p>
    <p><strong style="color:#007660">Training · {curves['fit']:,} moves</strong> &nbsp;
    <strong style="color:#7743af">Validation · {curves['dev']:,} moves</strong></p>
    {learning_panels(curves)}
    <h3>Vector fitting after the shared weights froze</h3>
    <p>Each fit started from zero. Average training loss gives each history equal weight.
    The later games were scored only at the fixed final step. There are no intermediate
    validation measurements for this stage.</p>{diagnostic_panel()}</article>
    <article><h2>Earlier backbone run · 13 December</h2>
    <p>Scratch model A trained from random weights for 93,756 updates on 18,213 games. On a separate
    12k–1d sample, loss and agreement were 1.765485 and 51.175% on 11,147 training moves
    and 1.783782 and 50.988% on 124,851 validation moves. Compare the Original rows above
    for scores on this pilot’s positions.</p>
    <details><summary>Earlier runs and learning curves</summary><main></main></details></article></body></html>"""
    (OUT / "review.html").write_text(insert(page, earlier))


if __name__ == "__main__":
    os.umask(0o077)
    build()
