# When should Model A use the player embedding?

**Learning the player rows and network together helped. Putting the row
at the input gave no clear advantage over putting it at the output.**
I would try the jointly trained output model next. It gave the lowest
average loss and fitted new histories much faster. Keep the population
model for play without a history. Neither recommendation is a strength
rating or a deployment decision.

[Interactive report](../runs/e3-persona-full-2026-12-23/review.html) ·
[Experiment plan](../plan/e3_persona_input_v1.md) ·
[Earlier private pilot](e3_persona_individual_2026-12-23.md)

## What changed

The [earlier pilot](../tools/persona_individual.py) froze the entire trained
network. It learned a shared offset, a table of eight numbers per training
player and a matrix turning those numbers into 144 changes to the weights
used to score a move. For each legal move, the correction is a weighted sum
of 128 final features, 14 board indicators, the base score divided by four
and a pass flag. Choosing a player changes the scores while leaving the
features fixed.

The [input model](../tools/persona_full.py) instead adds eight player
coordinates to the 49 context inputs before the first ReLU. Two linear
maps summed before activation implement that concatenation. The context
then enters all 361 points before eight residual blocks. The matched
output model supplies the same eight coordinates to the final point
scorer. Its pass score stays shared. In both models all policy layers
and all active player rows can learn together from the start.

Three seeds each trained an input, output and no-player model from random
weights. Each fit used the original 18,213 training games and ten passes
over sampled moves from the first 35 games of 60 historical players.
We checked disjointness of all 120 historical handles against 3,312 main
training groups. The [private training index](../tools/persona_full_data.py)
leaves the production identity masks intact. A handle cannot prove who
played. These models predict moves only.

We also repeated the older adjustment on each new frozen no-player
network. That method gets extra features and ten more passes on the
historical sample. Input versus output is the closest test of placement.
The archived pilot has a different training schedule.

## Later-game results

For each new player, the [fitting code](../tools/persona_full_eval.py)
starts a fresh row at zero and changes just eight numbers. Each of 50
updates uses every sampled earlier move. Evaluation covers all 62,255
recorded moves in 600 later games of those 60 new players. The other
60 contributed to shared training and supply 62,161 later moves in 600
games. Loss is the negative log probability of a recorded move, in nats.
We average within games, then equally over games, players, ranks and runs.

| Model after 40 games | New loss | New top move | Known loss | Known top move |
| --- | ---: | ---: | ---: | ---: |
| No player | 1.72723 | 51.41% | 1.80750 | 50.08% |
| Earlier pilot, one archived model | 1.71603 | 51.47% | 1.78543 | 50.10% |
| Older adjustment fitted again | 1.71325 | 51.57% | 1.78780 | 50.21% |
| Joint input | 1.69450 | 51.97% | 1.76067 | 50.74% |
| Joint output | 1.69150 | 51.86% | 1.75844 | 50.59% |

Both joint models cleared the 0.02 average gain target against all three
controls on new players. Each player interval uses 10,000 paired resamples
within rank after averaging over runs. A positive gain favors input.

| Comparison for input | Gain | 95% player interval | Players helped |
| --- | ---: | ---: | ---: |
| No player | +0.03273 | +0.02695 to +0.03909 | 56/60 |
| Same network, zero row | +0.04023 | +0.03377 to +0.04720 | 59/60 |
| Same rank, wrong row | +0.06508 | +0.05513 to +0.07552 | 58/60 |
| Older adjustment fitted again | +0.01875 | +0.01398 to +0.02390 | 48/60 |
| Joint output | −0.00300 | −0.00658 to +0.00073 | 23/60 |

The paired 95% interval across three seeds for input versus output is
−0.01305 to +0.00706. The difference falls short of 0.02. Fitting rows
for all 60 new players from 40 games took 1,223 seconds for input and
11.2 for output on average. The output model caches the linear effect
of a row. Input recomputes every block at every step. We did not measure
move latency.

Input gained 0.06556 over the population model through move 60, 0.01806
on moves 61–180 and 0.00173 afterward. No rank or phase lost more than
0.02 against the three controls for either new-player joint model.
Using 20 earlier games gave input loss 1.69783, close to the 40-game
result. On the 2025 validation set with no player supplied, input loss
was 1.79023 and output loss 1.78994 versus 1.78037 for the population
model. The [short run](../runs/e3-persona-input-2026-12-23/results.json)
used historical games alone, one seed and unequal adaptation sampling.
Its input loss of 2.27985 is a feasibility check.

These later games were already examined in previous experiments. Shared
opponents and only five new histories per rank limit generalization.
Confirm on fresh players before promotion. Strength and perceived style
still require separate tests. The private demo is unchanged.

## Evidence for kenggo-kv3.2.5

The [training ledger](../runs/e3-persona-full-2026-12-23/training-costs.jsonl)
includes the probe and a failed startup before any checkpoint. The
successful training job took 52,324 seconds. [Scoring and adaptation](../runs/e3-persona-full-2026-12-23/scoring-total.jsonl)
took 11,267 seconds. The full jobs used CPUs 0–9 and one RTX 3090.
The preliminary commands used 513 seconds including a failed adaptation
attempt. The whole comparison finished within the approved 72 hours.

The [manifest](../runs/e3-persona-full-2026-12-23/review.manifest.json)
records the source hashes and [checkpoint receipts](../runs/e3-persona-full-2026-12-23/progress.jsonl).
From the repository root, with the saved runs present, rebuild offline
to an unused destination. The builder checks the saved inputs and scores
without training or inference.

```bash
PYTHONPATH="$PWD:$PWD/tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  taskset -c 0-9 .cache/venvs/cuda/bin/python -B - <<'PY'
from tools import persona_scratch_report as report
report.build(report.ROOT / "review-copy.html")
PY
```

For manual review, start with **One board** to compare 6k H and J.
Then inspect **Controls** for new players and **Learning curves** for
the cost of fitting the rows. The page operates offline.
