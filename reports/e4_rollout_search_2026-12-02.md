# Short rollout search against KataGo Human SL 12k

Bead `kenggo-0nb.4` compares three search budgets with two ways of playing directly from the same target-rank network. 6 simulations recorded the most confirmed wins among the search settings (9/12). Raw sampling won 1/12, and playing the network’s top prediction won 6/12. No tested search budget cleared the paired strength and human-move agreement criteria for follow-up. Every 95% match interval extends outside the descriptive 40–60% parity band.

[Open the offline review](../runs/e4-rollout-search-2026-12-02/publication/review-v1.html), the [compact chart](../runs/e4-rollout-search-2026-12-02/publication/review-v1-chart.html), or the [standalone SVG with decision latency](../runs/e4-rollout-search-2026-12-02/publication/budget-v1.svg). The charts show game wins and agreement with recorded human moves.

## Results

| Decision rule | W | L | D | U | All-game win bounds | Match 95% interval | Human agreement | Agreement 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw sampling | 1 | 11 | 0 | 0 | 8.3% | 0.0–25.0% | 30.1% | 20.2–40.6% |
| Policy top move | 6 | 6 | 0 | 0 | 50.0% | 25.0–75.0% | 51.1% | 42.2–60.2% |
| 3 simulations | 5 | 7 | 0 | 0 | 41.7% | 16.7–66.7% | 36.3% | 25.5–47.8% |
| 6 simulations | 9 | 3 | 0 | 0 | 75.0% | 58.3–91.7% | 40.3% | 29.6–51.1% |
| 12 simulations | 7 | 2 | 0 | 3 | 58.3–83.3% | 33.3–100.0% | 32.2% | 21.3–44.2% |

Each setting played 12 scheduled games against raw Human SL 12k. All 60 slots count and 60 original SGFs passed replay. Three games ended unresolved when the endgame judge exhausted its CPU allowance. The lower and upper win bounds assign each unresolved game a loss or win. Six paired blocks each contain the same candidate and opponent seeds and both colors across all five settings.

| Search minus control | Win difference vs raw (pp) | Paired 95% | Win difference vs top move (pp) | Paired 95% | Agreement difference vs top move (pp) | Paired 95% |
|---|---:|---:|---:|---:|---:|---:|
| 3 simulations | +33.3 | +8.3 to +66.7 | -8.3 | -41.7 to +25.0 | -14.8 | -26.0 to -2.9 |
| 6 simulations | +66.7 | +33.3 to +91.7 | +25.0 | -8.3 to +50.0 | -10.8 | -20.7 to +0.0 |
| 12 simulations | +50.0 to +75.0 | +8.3 to +100.0 | +8.3 to +33.3 | -41.7 to +66.7 | -18.9 | -30.0 to -7.9 |

Match intervals use 10,000 resamples of entire color-pair blocks. Difference bounds assign unresolved outcomes in opposite directions across arms. Constant endpoints use the project’s bounded Hoeffding interval. Intervals are per comparison and six blocks give limited precision.

The imitation sample contains 100 human positions from 25 games, four per game. The population development cohort supplied 13 games and the unseen-account development cohort supplied 12. Both are reused 6.5-komi cohorts. The mover was 12k. Each arm saw the same positions, legal history and missing clocks. Seeds derive from the frozen positions, and search budgets share their initial sequence of simulations. Average moves within game, games within cohort and then both cohorts equally. Uncertainty uses 10,000 whole-game resamples within cohort.

Raw sampling assigned the recorded human move 34.0% probability on average (95% interval 28.2–39.5%). Its negative log likelihood was 1.895 nats. The observed raw agreement uses one sampled action per position. Top-move agreement and each search agreement use the actual action those rules chose. Each position has one recorded human move. Other plausible moves received no human rating.

| Decision rule | Human move among three candidates | Replaced a matching top move | Recovered a human move that ranked lower |
|---|---:|---:|---:|
| 3 simulations | 75 | 28 | 13 |
| 6 simulations | 75 | 21 | 10 |
| 12 simulations | 75 | 26 | 7 |

These are counts over the same 100 positions. A move outside the three candidates cannot be selected. The agreement estimates above give equal weight to each cohort.

## How the search changes a move

The learned network supplies three likely legal moves, including pass whenever its prior makes the shortlist. Each receives at least one trial. At each expanded node a mover favors promising branches while a prior-weighted bonus explores alternatives. The rest of a three-ply line samples the learned policy for both colors. Ordinary KataGo estimates White’s lead with one visit. The player backs up scores from the acting side’s perspective and plays the candidate with the highest mean. Fresh trees and deterministic per-position seeds make the smaller simulation sequences prefixes of the larger ones on a shared root.

An imagined two-pass line uses an exact territory score when certifiable. Otherwise the proxy is the estimate just before the second pass. An administrative truncation is evaluated on its saved board. Actual game endings still use the existing exact-first and empirical cleanup protocol. The Human SL opponent uses its own human-policy network and receives its pinned KGS, date, clock and 12k-opponent metadata. The leaf scorer and Human SL share the KataGo binary and ordinary main model. These are engine-relative comparisons.

In the first scheduled verified 12-simulation game with a changed choice, s00000004, B played R16 on move 1. The root candidates were Q16 (prior 37.0%, 7 visits, mean +0.1 points), Q4 (prior 23.8%, 4 visits, mean +0.1 points), R16 (prior 7.2%, 1 visits, mean +0.7 points). Positive scores favor the mover. The offline review shows all twelve lines and their White-perspective leaf scores.

## Compute and behavior

| Decision rule | Candidate moves | Learned calls/move | Score queries/move | Mean CPU s/move | Median wall s/move | P95 wall s/move | Changed policy top move |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw sampling | 1830 | 1.00 | 0.00 | 0.17 | 0.15 | 0.24 | Unrecorded |
| Policy top move | 1517 | 1.00 | 0.00 | 0.12 | 0.10 | 0.13 | 0.0% |
| 3 simulations | 1824 | 6.96 | 3.00 | 0.77 | 0.67 | 0.78 | 54.1% |
| 6 simulations | 2092 | 9.05 | 5.58 | 1.01 | 0.89 | 1.06 | 56.5% |
| 12 simulations | 2073 | 10.31 | 9.09 | 1.23 | 1.06 | 1.41 | 54.2% |

Calls count actual learned forwards and separate one-visit score requests. The tree reuses predictions and leaf estimates within a decision. Time includes the match adapter call. Six match processes shared the CPU host. The raw sampling adapter retains its own validation overhead. The raw match log records the selected action without storing its top alternative.

| Decision rule | Median played actions | Acceptable passes | Premature passes | Unjudgeable passes | Capped games |
|---|---:|---:|---:|---:|---:|
| Raw sampling | 302.0 | 26 | 5 | 9 | 0 |
| Policy top move | 239.0 | 40 | 8 | 10 | 0 |
| 3 simulations | 312.0 | 42 | 7 | 4 | 0 |
| 6 simulations | 345.5 | 42 | 3 | 18 | 0 |
| 12 simulations | 337.0 | 31 | 3 | 7 | 0 |

The endgame referee assigned an empirical cleanup score in 57 of 60 verified games. Pass counts cover the learned player's actual passes in verified records. Unjudgeable passes and capped games retain their original classifications. Game lengths include censored endings.

## Calibration and next step

The closest observed win fraction to 50% was achieved by Policy top move, counting all scheduled games in the denominator.

Six simulations won 9/12 games. Its paired gain versus the top prediction was +25.0 percentage points (95% interval -8.3 to +50.0). Its human-move agreement was 40.3%, compared with 51.1% for the top prediction. Their median decision times on this host were 0.89 and 0.10 seconds, respectively.

The predeclared follow-up rule required the lower paired win gain to exceed five percentage points against both controls and the lower human-agreement difference versus greedy to be at least −5 points, with complete verified coverage and no runtime faults. Use the top prediction as the 12k reference for the next comparison. Test a rule that keeps that move unless another candidate beats its estimated lead by a predeclared margin. Compare it with the top prediction on more independent color pairs and fresh recorded human games. A human-rank claim would require human games at the proposed level.

## Checkpoint and reproducibility

The candidate uses the frozen interval-12 target-rank checkpoint from the [own-rank study](e2_own_rank_2026-12-02.md). It had 93,756 new updates (250,008 lifetime). At selection its training-monitor loss was 1.6530 and its stopping-validation loss was 1.7979. This pilot trained zero updates. The review includes separate historical curves. Earlier raw 12k play recorded 44 wins, 147 losses and 9 unresolved in the own-rank study’s 200 games. The [previous diagnostic](e2_rank_diagnostics_2026-12-02.md) recorded 4 wins, 35 losses and 1 unresolved in 40 raw games against the same Human SL setting. Those studies used different seeds. The current paired comparisons use only the 60 games scheduled for this pilot.

Production used commit `45d54f87852de6fc02fea104c15ef63c8ae1a99b`. The [protocol](../plan/e4_rollout_pilot_v1.md) and [configuration](../configs/e4_rollout_pilot_v1.json) freeze inputs and decisions. The schedule seed was 2026120501, the human-position seed was 2026120503, and the bootstrap seed was 2026120502. The [reproducibility manifest](../manifests/e4_rollout_search_v1.json) pins the replay receipts, source, sample, original SGFs through the authorizations, scientific output, and local W&B run `rollout12k-ba77c7e6c7`.

The new ledger charged **6.3291 CPU-hours** (22784.6559585933429436 CPU seconds) and **0 GPU-hours** across 22 entries. It includes the fixed 3,600-second preparation/review charge, supervisor and replay costs, and every measured failure. The settled production snapshot was 22403.885 CPU seconds. At final reconciliation the elapsed time was 1.482 hours and the run directory held 40,351,463 bytes. This snapshot precedes the independent completion review and delivery, whose CPU is covered by the fixed charge. The bead records delivery timing. Caps were 12 CPU-hours, five elapsed hours and 2 GiB. No reservations remained.

Validation passed the locked environment checks, smoke test, native-enabled full suite (942 tests, zero skipped), package build, whitespace checks, independent recomputation of 8 game contrasts and the human agreement estimates, plus 534 offline browser assertions across the review and chart at two viewport sizes. Replaying 3 saved search decisions with the pinned network and scorer reproduced their chosen moves, point estimates and simulated lines. The independent completion review verdict is recorded in the bead.

## Calling the player

The [search implementation](../src/kenggo/rollout_search.py) accepts a playable full-history `Game`, a loaded target-rank `LearnedPolicy`, and a pinned `KataGoReferee`. The match adapter uses the same interface. This call returns the chosen move and all six scored continuations.

```python
from kenggo.rollout_search import OneVisitScorer, RankedPolicy, SearchBudget, decision_rng, search_move

action, trace = search_move(
    game, RankedPolicy(network, "12k"), OneVisitScorer(referee),
    SearchBudget(simulations=6), decision_rng(seed=42, game=game),
)
```

## Owner review

1. Compare each budget with both controls in the paired table before interpreting a point estimate as a strength gain.
2. Select a human cohort in the review to see how often the decision rule followed the recorded move.
3. Select a searched game to inspect its first changed move, candidate scores, visits and sampled continuations.
