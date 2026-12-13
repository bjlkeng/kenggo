# From-scratch KGS training and light-direct calibration

The paired uncertainty leaves the direction open. The results give insufficient reason to replace the earlier checkpoint.

We trained model A from random weights on 18,213 human games. The scratch service attempted 2,300 of 2,300 scheduled games. Each of the 23 matchups used the same 100 opening, color and seed assignments as both earlier controls. Each comparison includes all scheduled slots.

Of the 2,300 scheduled outcomes per model, 23 were unresolved for scratch, 26 for the expanded warm fit and 40 for the December 11 control.

## Game calibration

| Control | Measure | Control error | Scratch error | Improvement | Paired 95% interval |
| --- | --- | --- | --- | --- | --- |
| December 12 warm-start fit on the expanded data | Same rank against Human SL | 8.3 to 9 pp | 5.5 to 6 pp | 2.3 to 3.5 pp | -1.7 to 6.4 pp |
| December 12 warm-start fit on the expanded data | Adjacent KengGo settings | 4.7 to 6.4 pp | 5.8 to 7.3 pp | -2.6 to 0.6 pp | -5.3 to 3.8 pp |
| December 12 warm-start fit on the expanded data | Larger panel error (primary) | 8.3 to 9 pp | 5.8 to 7.3 pp | 1 to 3.2 pp | -2.7 to 5.3 pp |
| December 11 checkpoint trained before the KGS additions | Same rank against Human SL | 4.3 to 5.6 pp | 5.5 to 6 pp | -1.7 to 0.1 pp | -4.5 to 3.4 pp |
| December 11 checkpoint trained before the KGS additions | Adjacent KengGo settings | 4.2 to 6.3 pp | 5.8 to 7.3 pp | -3.1 to 0.5 pp | -6.1 to 3.6 pp |
| December 11 checkpoint trained before the KGS additions | Larger panel error (primary) | 4.3 to 6.3 pp | 5.8 to 7.3 pp | -3 to 0.5 pp | -5.1 to 3.2 pp |

The primary comparison uses the larger panel error against the December 12 warm fit. Positive improvement means a smaller error. The December 11 comparison also reflects a different fit dataset.

## Matchups flagged before play

Error is the distance from the declared target score, in percentage points. A positive improvement means the scratch score moved closer to that target. Each paired 95% interval applies to its own matchup.

| Matchup | Target | Scratch error | Improvement vs Dec 12 warm | Paired 95% | Improvement vs Dec 11 | Paired 95% |
| --- | --- | --- | --- | --- | --- | --- |
| Human SL 8k | 50% | 6 pp | 6 pp | -8 to 19 pp | 4 pp | -8 to 14 pp |
| 7k vs 8k | 58.9% | 5.1 to 7.1 pp | -4.2 to -0.2 pp | -15 to 10.8 pp | -0.2 to 5.8 pp | -13.1 to 17.8 pp |
| 6k vs 7k | 59.4% | 3.4 to 4.4 pp | -3.7 to -1.7 pp | -13 to 9 pp | 6.3 to 10.3 pp | -7.7 to 20.3 pp |
| 3k vs 4k | 61.1% | 3.1 to 5.1 pp | 2 to 5 pp | -10 to 16.1 pp | 0.8 to 4.8 pp | -10.2 to 13.9 pp |
| 2k vs 3k | 61.8% | 1.8 pp | 0 to 3 pp | -10.8 to 11.7 pp | -0.7 to 2.3 pp | -10.8 to 10.3 pp |
| 1k vs 2k | 62.7% | 4.7 to 11.7 pp | -7 to 3 pp | -20 to 15 pp | -2 to 5 pp | -16 to 17 pp |

## All 23 matchups

W/L/D/U means wins, losses, draws and unresolved games. Each score range counts all 100 scheduled games, giving zero and then one point to each unresolved slot.

| Matchup | Target | Dec 11 W/L/D/U · score | Dec 12 warm W/L/D/U · score | Scratch W/L/D/U · score | Scratch − warm (95%) | Scratch − Dec 11 (95%) |
| --- | --- | --- | --- | --- | --- | --- |
| Human SL 12k | 50% | 50/50/0/0 · 50% | 44/56/0/0 · 44% | 29/71/0/0 · 29% | -28 to -2 pp | -36 to -5 pp |
| Human SL 11k | 50% | 51/48/0/1 · 51% to 52% | 56/43/0/1 · 56% to 57% | 45/55/0/0 · 45% | -27 to 4 pp | -20 to 7 pp |
| Human SL 10k | 50% | 58/42/0/0 · 58% | 56/43/0/1 · 56% to 57% | 52/48/0/0 · 52% | -16 to 7 pp | -17 to 5 pp |
| Human SL 9k | 50% | 55/44/0/1 · 55% to 56% | 66/33/0/1 · 66% to 67% | 53/47/0/0 · 53% | -26 to -2 pp | -14 to 9 pp |
| Human SL 8k | 50% | 60/40/0/0 · 60% | 62/38/0/0 · 62% | 44/56/0/0 · 44% | -31 to -4 pp | -29 to -3 pp |
| Human SL 7k | 50% | 49/51/0/0 · 49% | 56/42/0/2 · 56% to 58% | 44/56/0/0 · 44% | -27 to 1 pp | -18 to 8 pp |
| Human SL 6k | 50% | 57/40/0/3 · 57% to 60% | 59/41/0/0 · 59% | 53/47/0/0 · 53% | -18 to 6 pp | -19 to 8 pp |
| Human SL 5k | 50% | 57/42/0/1 · 57% to 58% | 61/39/0/0 · 61% | 52/46/0/2 · 52% to 54% | -19 to 3 pp | -20 to 11 pp |
| Human SL 4k | 50% | 54/45/0/1 · 54% to 55% | 51/48/0/1 · 51% to 52% | 47/52/0/1 · 47% to 48% | -21 to 13 pp | -23 to 10 pp |
| Human SL 3k | 50% | 41/54/0/5 · 41% to 46% | 46/54/0/0 · 46% | 44/55/0/1 · 44% to 45% | -15 to 12 pp | -14 to 15 pp |
| Human SL 2k | 50% | 44/55/0/1 · 44% to 45% | 38/60/0/2 · 38% to 40% | 44/54/0/2 · 44% to 46% | -9 to 22 pp | -14 to 15 pp |
| Human SL 1k | 50% | 48/49/0/3 · 48% to 51% | 37/63/0/0 · 37% | 43/57/0/0 · 43% | -9 to 21 pp | -19 to 6 pp |
| 11k vs 12k | 57.4% | 56/42/0/2 · 56% to 58% | 73/26/0/1 · 73% to 74% | 59/41/0/0 · 59% | -26 to -3 pp | -13 to 17 pp |
| 10k vs 11k | 57.7% | 59/41/0/0 · 59% | 63/35/0/2 · 63% to 65% | 51/47/0/2 · 51% to 53% | -27 to 3 pp | -23 to 9 pp |
| 9k vs 10k | 58.1% | 61/37/0/2 · 61% to 63% | 68/28/0/4 · 68% to 72% | 73/27/0/0 · 73% | -12 to 18 pp | -3 to 25 pp |
| 8k vs 9k | 58.5% | 66/34/0/0 · 66% | 56/44/0/0 · 56% | 56/44/0/0 · 56% | -14 to 14 pp | -23 to 3 pp |
| 7k vs 8k | 58.9% | 48/48/0/4 · 48% to 52% | 54/44/0/2 · 54% to 56% | 64/34/0/2 · 64% to 66% | -5 to 24 pp | 0 to 31 pp |
| 6k vs 7k | 59.4% | 70/27/0/3 · 70% to 73% | 60/39/0/1 · 60% to 61% | 55/44/0/1 · 55% to 56% | -19 to 10 pp | -31 to 0 pp |
| 5k vs 6k | 59.9% | 60/37/0/3 · 60% to 63% | 61/39/0/0 · 61% | 74/25/0/1 · 74% to 75% | -1 to 28 pp | -1 to 27 pp |
| 4k vs 5k | 60.5% | 56/39/0/5 · 56% to 61% | 61/38/0/1 · 61% to 62% | 51/47/0/2 · 51% to 53% | -25 to 7 pp | -23 to 10 pp |
| 3k vs 4k | 61.1% | 67/31/0/2 · 67% to 69% | 53/46/0/1 · 53% to 54% | 56/42/0/2 · 56% to 58% | -12 to 20 pp | -24 to 3 pp |
| 2k vs 3k | 61.8% | 63/34/0/3 · 63% to 66% | 57/40/0/3 · 57% to 60% | 60/40/0/0 · 60% | -13 to 17 pp | -19 to 10 pp |
| 1k vs 2k | 62.7% | 53/47/0/0 · 53% | 55/42/0/3 · 55% to 58% | 51/42/0/7 · 51% to 58% | -22 to 19 pp | -16 to 20 pp |

A win earns one point and a draw earns half. Each score range counts unresolved games as losses and then as wins. All 100 scheduled games per matchup stay in the denominator. Against same-rank KataGo Human SL the target is 50% for KengGo from an empty board. In adjacent self-play, the score is for the stronger-labelled KengGo setting from the original eight-ply opening. Each pair has its own European Go Federation rating target.

Each panel gives its matchups equal weight. The primary error is the larger of their mean absolute errors. Positive improvement means the new score moved closer to target. Each of 20,000 draws uses 25 whole color pairs from each development cohort, with replacement, shared across both checkpoints and all matchups. The analysis recomputes both endpoints and target errors within each draw. The 95% interval uses the 2.5th percentile of the lower changes and the 97.5th percentile of the upper changes. Error intervals also enclose the observed error bounds. A constant score or score-change endpoint uses a Hoeffding bound. A constant score input or nonlinear endpoint uses its logical range for the affected error interval. Matchup and secondary panel intervals are pointwise.

This study uses one training seed and previously examined openings. The scratch model received 93,756 lifetime updates. Both earlier checkpoints received 250,008. The comparisons measure these models on the engine schedule. They do not establish a human playing rank or isolate starting weights from lifetime training.

## Human move prediction

The scratch fit began at update zero with seed 20261129. All 66 saved parameter tensors matched an independent initialization. AdamW began with empty state. Both expanded fits used all 93,756 scheduled updates on the same training pool. Both earlier checkpoints had 156,252 additional lifetime updates. The policy objective kept the value head frozen. In the scratch fit this head retained its seeded parameters.

All 17,840 positions from the 87 additions appeared during training, with 53,262 presentations in 12,000,768 sampled positions. The 40 new development games stayed outside fitting.

The training monitor covers 52 games (11,147 scored positions) and held-out validation covers 577 separate games (124,851 scored positions). Move metrics include 12k through 1d and give each rank equal weight, weighting game sides equally within rank and moves equally within side. All three models used the same positions and masks. The offline review includes all 13 checkpoints.

| Added training pair | Games | Positions | Positions seen | Presentations |
| --- | --- | --- | --- | --- |
| 1k-2k | 3 | 571 | 571 | 1,703 |
| 2k-3k | 9 | 1,463 | 1,463 | 4,376 |
| 3k-4k | 20 | 4,059 | 4,059 | 12,120 |
| 6k-7k | 37 | 7,312 | 7,312 | 21,839 |
| 7k-8k | 18 | 4,435 | 4,435 | 13,224 |

| Fixed sample | Metric | Dec 11 | Dec 12 warm | Scratch |
| --- | --- | --- | --- | --- |
| Training monitor | Move loss | 1.653011 | 1.654628 | 1.765485 |
| Training monitor | Move agreement | 53.408% | 53.530% | 51.175% |
| Training monitor | Outcome MSE | 0.584292 | 0.546643 | 1.002213 |
| Held-out validation | Move loss | 1.797873 | 1.796758 | 1.783782 |
| Held-out validation | Move agreement | 50.729% | 50.634% | 50.988% |
| Held-out validation | Outcome MSE | 1.255877 | 1.218734 | 1.005464 |

Both layers of the value head kept all four starting tensors at all 13 saved checkpoints. The shared network changed during training. [Checkpoint comparison](../runs/e2-rank-gap-scratch-2026-12-13/operations/frozen-value-head-v1.json) · [Held-out move agreement by interval](../runs/e2-rank-gap-scratch-2026-12-13/operations/fit-validation-v1.html)

## Resources

| Production phase | Service CPU seconds | RTX 3090 reservation seconds |
| --- | --- | --- |
| training | 6244.888320 | 6317.362017 |
| matches | 73273.137969 | 19160.335467 |

The training and game services together used 79,518.026289 CPU seconds and reserved the GPU for 25,477.697484 seconds. GPU time includes setup, scoring and idle periods inside each reservation. The two comparisons share this cost. The original queue separately used 4,328.817075 CPU seconds for setup, native replay, reporting and waiting. Validation, author checks and the historic controls are outside the production total.

The first validation attempt stopped at the environment check and used 0.232504 CPU seconds in 0.919776 elapsed seconds. The corrected native and Chromium suite passed 1,138 tests without skips, using 304.871925 CPU seconds in 1376.295895 elapsed seconds. Both ran on CPU. [First attempt](../runs/e2-rank-gap-scratch-2026-12-13/operations/native-source-costs-v1.json) · [Completed suite](../runs/e2-rank-gap-scratch-2026-12-13/operations/native-validation-v2.json)

## Review

- December 12 warm-start fit on the expanded data. [Scores and learning curves](../runs/e2-rank-gap-scratch-2026-12-13/publication/review-v1/warm/review.html) · [Horizontal bars](../runs/e2-rank-gap-scratch-2026-12-13/publication/review-v1/warm/matched-scores-v1.html) · [All matchup metrics](e2_rank_gap_scratch_warm_v1.csv) · [Every paired slot](../runs/e2-rank-gap-scratch-2026-12-13/publication/review-v1/warm/games.csv).

- December 11 checkpoint trained before the KGS additions. [Scores and learning curves](../runs/e2-rank-gap-scratch-2026-12-13/publication/review-v1/original/review.html) · [Horizontal bars](../runs/e2-rank-gap-scratch-2026-12-13/publication/review-v1/original/matched-scores-v1.html) · [All matchup metrics](e2_rank_gap_scratch_original_v1.csv) · [Every paired slot](../runs/e2-rank-gap-scratch-2026-12-13/publication/review-v1/original/games.csv).

[Reproducibility manifest](../manifests/e2_rank_gap_scratch_v1.json)
