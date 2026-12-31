# Can we tell the players apart at the same level?

**Yes, with the clearest differences in openings.** In this private
round robin we matched 88 of 120 named players to themselves across
two halves of the games. A random match would get 12. Counting
only habits from moves 21–180 still matched 73. The main test passed
at 11 of the 12 levels. The evidence was weakest at 1k.

For kenggo-kv3.2.10 we kept the [private lineup](e3_persona_refine_2026-12-27.md)
fixed. No training, tuning, service changes or new ratings. The names
are fictional. We measured these engines, with no claim about human
rank, identity or whether a person can recognize a style by eye.

## Inspect the evidence

1. Open the [local review](../runs/e3-persona-round-robin-2026-12-30/published/review.html).
   Compare matches using all ten habits with matches using later
   moves. The common-opponent check removes differences in the peer list.
2. Under **Identical boards**, choose 11k Heidi and Ivan, then 1k
   Fatima and June. Each pair uses identical settings. Compare the
   average distance with individual positions. The first example
   shows the largest gap for that pair.
3. Under **Matchups**, inspect 8k Amir and 6k Casey against the field
   and each reference. Each individual matchup has just 16 starts.
   The score ranges include every undecided game.

## Behavior across games

At each rank input from 12k through 1k the ten named players,
raw KataGo Human SL and the original calibrated KengGo without a
personality played all 66 pairings. This includes the two references
playing each other. Eight fresh pairs per matchup exchanged colors
with fixed seeds per player. Each entrant had 88 starts of each color.
We used the [frozen protocol](../plan/e3_persona_round_robin_v1.md)
and the deployed per-turn sampling, greedy and one-ply search weights.

We compared the same name’s rates in odd and even rounds after
subtracting the ten-player mean at its level. We pooled eligible
stone moves within each half, then weighted habits, players and levels
equally. Identification selects the nearest second-half vector among
the ten names. Multiple names can pick the same neighbor. It tests
recognition from many games, never a single game.

| Comparison | Names matched | Repeatable spread | Pooled p |
| --- | ---: | ---: | ---: |
| All ten habits, all opponents | 88/120 | 3.00 pp | <0.0001 |
| Four habits from moves 21–180 | 73/120 | 1.18 pp | <0.0001 |
| Only the two common opponents | 43/120 | 3.14 pp | <0.0001 |
| Only the nine named opponents | 85/120 | 2.98 pp | <0.0001 |
| Excluding the interrupted sixth round | 77/120 | 3.00 pp | <0.0001 |

Spread is the square root of the mean product of corresponding
deviations, in percentage points. The p-value tests this product
by shuffling whole player vectors within level 20,000 times.
Only the first row is the primary test. For that test the 1k
p-value of 0.02075 missed the 0.00417 cutoff after accounting for
12 levels. At 10k and 7k all ten names matched. The common-opponent
check had only 32 starts per name. Later play still depends on the
opening. Correlated features and shared games limit the interpretation.

**The settings alone cannot explain the differences.** For 207 of
540 named pairs the deployed weights already matched. The correct
names beat swapping them in 195 pairs by summed squared distances
between halves, or 183 with only later habits. This extra comparison
is descriptive. Pairs overlap.

- At 11k, Heidi played 4–4 on 19.7% of opening stone moves through
  move 20 versus 1.4% for Ivan. The gap exceeded 18 points in
  both halves.
- At 7k, Jamie played on the first three lines on 62.4% of stone
  moves through move 60 versus 44.2% for Chloe. Chloe spent more
  moves toward the center.
- At 7k, Emery played next to opposing stones on 67.1% of stone
  moves from 21–180 versus 60.0% for Jamie. This describes contact.
  It cannot establish attacking intent.

## On exactly the same boards

We used 1,151 of 1,152 planned reference-game positions. One 12k
game ended at move 133 before the last checkpoint. All ten vectors
at each level saw the same side to move, legal actions and full history.
The GPU evaluated 11,510 policies and 13,273 distinct one-visit leads.
A candidate on a board shared one score across players and search
widths. We computed final probabilities without drawing a random move.

| Mean across 45 pairs per level | Opening | Later | All |
| --- | ---: | ---: | ---: |
| Raw policy distance | 19.9% | 11.3% | 14.2% |
| Raw top moves disagree | 36.9% | 12.8% | 20.9% |
| Deployed move distance | 32.0% | 15.0% | 20.7% |
| Common Standard weights at each level | 29.2% | 11.9% | 17.7% |
| Vary weights only, average over fixed profiles | 5.8% | 4.7% | 5.1% |

Distance is total variation, the share of probability that must
move to make two distributions identical. The controls overlap and
cannot be added. Only the raw top row counts different first choices.
Opening means before moves 5 and 12. Later means before moves 31, 62,
101 and 152. Positions have equal weight within level, then levels
have equal weight.

- Eight pairs fell below the exploratory 5% distance threshold,
  seven at 1k and one at 2k. Fatima and June at 1k were closest
  at 2.6%. Cora and Eden at 11k were farthest apart at 45.5%,
  still 39.1% when given identical weights.
- All 1k players search eight candidates on at least 80% of turns.
  At 1k the raw top choices differed on 13.6% of pair-position
  comparisons. Choosing the best of eight reduced that to 5.6%.
  For Fatima and June the corresponding counts were four and two
  out of 96 boards. Both start with similar policies, and a shared
  evaluator can narrow the differences further.

## Strength and anomalies

The named players scored 49.5–50.9% against Human SL (951 wins,
943 losses, 26 undecided) and 47.9–50.1% against KengGo (920 wins,
959 losses, 41 undecided). Each comparison has 1,920 starts.
KengGo scored 54.2–54.7% against Human SL in 192 starts.
Black scored 48.4–50.4% overall. Undecided games contribute zero
at the lower end and one at the upper end. There were no draws.

Five entrants had whole-field ranges entirely outside 40–60%.
The earlier calibration applied separately to the two references.
These fresh results screen for anomalies against a different panel.

| Player | Field score | Pointwise 95% interval |
| --- | ---: | ---: |
| 8k Amir | 65.3% | 59.1–71.6% |
| 12k Jasper | 39.8% | 33.0–47.2% |
| 8k Isla | 38.1–39.2% | 31.3–46.0% |
| 7k Jamie | 36.9–37.5% | 29.5–44.9% |
| 6k Casey | 35.2–38.6% | 29.0–46.0% |

Every interval overlaps the band. We resampled color pairs within
each opponent 10,000 times, retaining the E0 fallback for constant
endpoints. Four of 792 pairings reached 14–2. Ben beat Iris at 12k,
Amir beat Eli at 8k, Bruno beat Ellis at 6k and KengGo beat Casey at
6k. The largest color gap was 1k Dan, with 53 wins and two
undecided as Black against 34 wins and three undecided as White.
Across this many samples, individual extremes can arise by chance.
Recheck the five names on fresh paired games before
changing settings. For style, prioritize a controlled test of reduced
search at 1k with a separate strength check.

## Coverage, recovery and repeatability

All 12,672 assignments started once. The 12,423 resolved games and
249 undecided starts include 184 cleanup disagreements or exhausted
budgets, 17 recurrences and 48 unverified starts. Behavior uses
12,624 verified records. Thirty of 792 series crossed the 5% fault
threshold. One fault suffices in 16 games. No series exceeded 20%
undecided.

Two illegal CUDA memory accesses interrupted round six. The root
cause is unknown. Synchronous launches slowed play and four end
checks timed out, triggering the fault guard. We retained all
attempts, checked 1,020 signed records by native replay, counted
29 missing receipts and one unsigned receipt as undecided and ran
only untouched assignments. The three interrupted blocks lost their
aggregate GPU dispatch counters. See the [first restart](../plan/e3_persona_round_robin_recovery_v1.md),
[second restart](../plan/e3_persona_round_robin_recovery_v2.md)
and [return to ordinary execution](../plan/e3_persona_round_robin_recovery_v3.md).

The one-day allowance began 30 December 2026 at 13:14 UTC.
Matches used 16.82 active hours. The last GPU probe finished on
31 December at 06:40:54 UTC, about 17 hours 27 minutes after the
start of the allowance. We used cores 0–9 and one RTX 3090 with
FP32 inference. Each fresh service passed 138 policy checks. All
raw games, scores, model files, resource logs and interruptions
remain local.

Use the pinned CPU workspace from the repository root with the local
study files and the earlier private releases. This rebuild checks
the schedule, receipts, sealed native replay summaries and all
common-board decisions from saved probabilities and scores. It
performs no neural inference.

```bash
export PYTHONPATH="$PWD:$PWD/tools"
export KENGGO_MATCH_STUDY=e4-step-tune-2026-12-21
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0-9 .venv/bin/python -B -m tools.persona_robin_report \
  1a396062d813358e73e2394395e59f7ae20781966410c343943f445376019401 \
  runs/e3-persona-round-robin-2026-12-30/offline-copy
```

The [manifest](../runs/e3-persona-round-robin-2026-12-30/published/manifest.json)
has SHA-256 `926fce744d002fa349280da1c6b75fb1d001ba1a57ac7ebec3abda734d101107`.
Both offline copies matched byte for byte. A second tally checked every
start, color and score. Recomputing move distances as one minus
the sum of the smaller probabilities for each action reproduced
all 540 comparisons and their phase splits.

The [full suite](../runs/e3-persona-round-robin-2026-12-30/validation/suite-final.log)
ran 1,256 tests with three CUDA skips. An initial GPU test run without
the study’s precision settings missed a numerical tolerance. The
[55 GPU-environment tests](../runs/e3-persona-round-robin-2026-12-30/validation/cuda-fp32.log)
passed under the original FP32 settings and covered all three skips.
[Offline browser checks](../runs/e3-persona-round-robin-2026-12-30/validation/published-browser.log)
covered all levels, board examples, links and earlier learning curves.
