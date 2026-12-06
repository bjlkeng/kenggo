# Cross-rank KengGo self-play

Among 11 adjacent raw-policy matchups, 0 supported the expected order, 0 supported a reversal and 11 had insufficient evidence.

Both colors used frozen checkpoint 250008, their own rank input and missing clocks. The 64 openings came from two exposed development cohorts, with eight moves supplied before play. Each color reversal used the same opening. The result measures KengGo’s internal ordering from move nine. Human rank and the size of a human kyu step require separate evidence.

**Supported steps** · None

**Supported reversals** · None

**Insufficient evidence** · 11k vs 12k, 10k vs 11k, 9k vs 10k, 8k vs 9k, 7k vs 8k, 6k vs 7k, 5k vs 6k, 4k vs 5k, 3k vs 4k, 2k vs 3k, 1k vs 2k

Keep the individual ranks provisional. The primary panel leaves the full order unconfirmed.

For a first set of internal difficulty presets, try raw 12k, 9k and 6k. On the wider matches, 9k vs 12k scored 79.2% and 6k vs 9k scored 70.8%. Both pointwise 95% intervals lay above 50%. Test these provisional presets on fresh color-reversed openings before release.

The raw 3k vs 6k and 1k vs 3k intervals both include 50%. Keep the upper settings in a provisional group until fresh games distinguish them.

With the selected move rules, the stronger label scored below half for 9k vs 10k (17.2 to 20.3%), 7k vs 8k (15.6 to 18.8%), 5k vs 6k (10.9 to 12.5%). On shared openings, switching both players’ rules lowered the stronger setting’s score in each matchup. The paired 95% intervals were entirely below zero. Keep those profiles out of an ordered difficulty menu for now. Test each matchup with the same search budget on both sides to isolate the rank input under search.

## Results by matchup

Scores use the nominally stronger setting’s perspective. A win earns one point and a draw earns half. The score range assigns every unresolved game first zero, then one point. Every scheduled game counts.

A supported step requires the entire adjusted interval above 50%, all scheduled games verified and at most 10% unresolved. An adjusted interval entirely below 50% under the same coverage rule supports a reversal. The wider gaps and the selected-search panel are descriptive.

Rank input alone had 1,647/1,648 verified slots and 29 unresolved games · cleanup_move_budget_exhausted (19), cleanup_winner_disagreement (9), Incomplete pass audit: analysis_no_result_uncertainty (1). Rank and selected search had 857/864 verified slots and 31 unresolved games · cleanup_move_budget_exhausted (21), Incomplete pass audit: analysis_no_result_uncertainty (7), cleanup_winner_disagreement (3).

| Panel | Stronger vs weaker | Gap | Pairs | W/L/D/U | Stronger Black | Stronger White | Verified | Score | Pointwise 95% | Adjusted range | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rank input alone | 11k vs 12k | adjacent | 64 | 71/54/0/3 | 40/22/0/2 | 31/32/0/1 | 128/128 | 55.5 to 57.8% | 46.9 to 66.4% | 43.0 to 70.3% | Insufficient evidence |
| Rank and selected search | 11k vs 12k | adjacent | 32 | 59/5/0/0 | 31/1/0/0 | 28/4/0/0 | 64/64 | 92.2% | 85.9 to 98.4% | — | Descriptive |
| Rank input alone | 10k vs 11k | adjacent | 64 | 69/59/0/0 | 32/32/0/0 | 37/27/0/0 | 128/128 | 53.9% | 46.1 to 61.7% | 43.0 to 64.8% | Insufficient evidence |
| Rank and selected search | 10k vs 11k | adjacent | 32 | 48/15/0/1 | 24/8/0/0 | 24/7/0/1 | 64/64 | 75.0 to 76.6% | 65.6 to 85.9% | — | Descriptive |
| Rank input alone | 9k vs 10k | adjacent | 64 | 75/53/0/0 | 41/23/0/0 | 34/30/0/0 | 128/128 | 58.6% | 50.0 to 67.2% | 46.1 to 70.3% | Insufficient evidence |
| Rank and selected search | 9k vs 10k | adjacent | 32 | 11/51/0/2 | 5/27/0/0 | 6/24/0/2 | 64/64 | 17.2 to 20.3% | 7.8 to 31.2% | — | Descriptive |
| Rank input alone | 8k vs 9k | adjacent | 64 | 76/51/0/1 | 38/25/0/1 | 38/26/0/0 | 128/128 | 59.4 to 60.2% | 51.6 to 68.0% | 48.4 to 71.1% | Insufficient evidence |
| Rank and selected search | 8k vs 9k | adjacent | 32 | 52/10/0/2 | 25/5/0/2 | 27/5/0/0 | 63/64 | 81.2 to 84.4% | 71.9 to 92.2% | — | Descriptive |
| Rank input alone | 7k vs 8k | adjacent | 64 | 70/57/0/1 | 34/30/0/0 | 36/27/0/1 | 128/128 | 54.7 to 55.5% | 46.1 to 64.1% | 42.2 to 68.0% | Insufficient evidence |
| Rank and selected search | 7k vs 8k | adjacent | 32 | 10/52/0/2 | 2/29/0/1 | 8/23/0/1 | 64/64 | 15.6 to 18.8% | 7.8 to 26.6% | — | Descriptive |
| Rank input alone | 6k vs 7k | adjacent | 64 | 71/54/0/3 | 38/23/0/3 | 33/31/0/0 | 128/128 | 55.5 to 57.8% | 46.9 to 66.4% | 43.0 to 71.1% | Insufficient evidence |
| Rank and selected search | 6k vs 7k | adjacent | 32 | 55/2/0/7 | 24/2/0/6 | 31/0/0/1 | 62/64 | 85.9 to 96.9% | 78.1 to 100.0% | — | Descriptive |
| Rank input alone | 5k vs 6k | adjacent | 64 | 69/58/0/1 | 36/28/0/0 | 33/30/0/1 | 128/128 | 53.9 to 54.7% | 45.3 to 63.3% | 41.4 to 67.2% | Insufficient evidence |
| Rank and selected search | 5k vs 6k | adjacent | 32 | 7/56/0/1 | 3/29/0/0 | 4/27/0/1 | 64/64 | 10.9 to 12.5% | 4.7 to 20.3% | — | Descriptive |
| Rank input alone | 4k vs 5k | adjacent | 64 | 68/56/0/4 | 36/26/0/2 | 32/30/0/2 | 128/128 | 53.1 to 56.2% | 44.5 to 64.8% | 40.6 to 68.8% | Insufficient evidence |
| Rank and selected search | 4k vs 5k | adjacent | 32 | 36/27/0/1 | 21/10/0/1 | 15/17/0/0 | 64/64 | 56.2 to 57.8% | 46.9 to 68.8% | — | Descriptive |
| Rank input alone | 3k vs 4k | adjacent | 64 | 72/54/0/2 | 35/27/0/2 | 37/27/0/0 | 128/128 | 56.2 to 57.8% | 48.4 to 66.4% | 44.5 to 69.5% | Insufficient evidence |
| Rank and selected search | 3k vs 4k | adjacent | 32 | 55/6/0/3 | 28/2/0/2 | 27/4/0/1 | 61/64 | 85.9 to 90.6% | 76.6 to 96.9% | — | Descriptive |
| Rank input alone | 2k vs 3k | adjacent | 64 | 64/60/0/4 | 31/32/0/1 | 33/28/0/3 | 128/128 | 50.0 to 53.1% | 40.6 to 61.7% | 36.7 to 65.6% | Insufficient evidence |
| Rank and selected search | 2k vs 3k | adjacent | 32 | 26/35/0/3 | 10/19/0/3 | 16/16/0/0 | 64/64 | 40.6 to 45.3% | 29.7 to 57.8% | — | Descriptive |
| Rank input alone | 1k vs 2k | adjacent | 64 | 63/60/0/5 | 34/29/0/1 | 29/31/0/4 | 128/128 | 49.2 to 53.1% | 40.6 to 61.7% | 37.5 to 65.6% | Insufficient evidence |
| Rank and selected search | 1k vs 2k | adjacent | 32 | 38/25/0/1 | 15/17/0/0 | 23/8/0/1 | 64/64 | 59.4 to 60.9% | 50.0 to 70.3% | — | Descriptive |
| Rank input alone | 9k vs 12k | wider | 24 | 38/10/0/0 | 20/4/0/0 | 18/6/0/0 | 48/48 | 79.2% | 66.7 to 89.6% | — | Descriptive |
| Rank and selected search | 9k vs 12k | wider | 16 | 23/9/0/0 | 10/6/0/0 | 13/3/0/0 | 32/32 | 71.9% | 56.2 to 84.4% | — | Descriptive |
| Rank input alone | 1k vs 12k | wider | 24 | 43/4/0/1 | 21/2/0/1 | 22/2/0/0 | 48/48 | 89.6 to 91.7% | 81.2 to 97.9% | — | Descriptive |
| Rank and selected search | 1k vs 12k | wider | 16 | 29/1/0/2 | 14/0/0/2 | 15/1/0/0 | 32/32 | 90.6 to 96.9% | 81.2 to 100.0% | — | Descriptive |
| Rank input alone | 6k vs 9k | wider | 24 | 34/14/0/0 | 17/7/0/0 | 17/7/0/0 | 48/48 | 70.8% | 58.3 to 83.3% | — | Descriptive |
| Rank and selected search | 6k vs 9k | wider | 16 | 25/3/0/4 | 14/1/0/1 | 11/2/0/3 | 32/32 | 78.1 to 90.6% | 62.5 to 100.0% | — | Descriptive |
| Rank input alone | 3k vs 6k | wider | 24 | 26/20/0/2 | 15/8/0/1 | 11/12/0/1 | 47/48 | 54.2 to 58.3% | 41.7 to 70.8% | — | Descriptive |
| Rank and selected search | 3k vs 6k | wider | 16 | 22/9/0/1 | 13/3/0/0 | 9/6/0/1 | 31/32 | 68.8 to 71.9% | 50.0 to 87.5% | — | Descriptive |
| Rank input alone | 1k vs 3k | wider | 24 | 22/24/0/2 | 12/11/0/1 | 10/13/0/1 | 48/48 | 45.8 to 50.0% | 31.2 to 64.6% | — | Descriptive |
| Rank and selected search | 1k vs 3k | wider | 16 | 16/15/0/1 | 9/6/0/1 | 7/9/0/0 | 32/32 | 50.0 to 53.1% | 34.4 to 68.8% | — | Descriptive |

## Effect of switching both move rules

Each difference is the stronger setting’s score with the two selected rules minus its raw score on the same openings, colors and player seeds. Both panels use each resampled opening together. The lower bound credits unresolved games to raw, and the upper bound credits them to selected search.

| Stronger vs weaker | Shared pairs | Raw W/L/D/U | Search W/L/D/U | Change | Paired 95% |
| --- | --- | --- | --- | --- | --- |
| 11k vs 12k | 32 | 37/25/0/2 | 59/5/0/0 | +31.2 to +34.4 pp | +17.2 to +48.4 pp |
| 10k vs 11k | 32 | 32/32/0/0 | 48/15/0/1 | +25.0 to +26.6 pp | +10.9 to +40.6 pp |
| 9k vs 10k | 32 | 40/24/0/0 | 11/51/0/2 | -45.3 to -42.2 pp | -60.9 to -25.0 pp |
| 8k vs 9k | 32 | 35/29/0/0 | 52/10/0/2 | +26.6 to +29.7 pp | +12.5 to +43.8 pp |
| 7k vs 8k | 32 | 36/28/0/0 | 10/52/0/2 | -40.6 to -37.5 pp | -51.6 to -26.6 pp |
| 6k vs 7k | 32 | 38/25/0/1 | 55/2/0/7 | +25.0 to +37.5 pp | +9.4 to +51.6 pp |
| 5k vs 6k | 32 | 33/31/0/0 | 7/56/0/1 | -40.6 to -39.1 pp | -54.7 to -26.6 pp |
| 4k vs 5k | 32 | 34/27/0/3 | 36/27/0/1 | -1.6 to +4.7 pp | -17.2 to +20.3 pp |
| 3k vs 4k | 32 | 35/28/0/1 | 55/6/0/3 | +29.7 to +35.9 pp | +12.5 to +48.4 pp |
| 2k vs 3k | 32 | 32/29/0/3 | 26/35/0/3 | -14.1 to -4.7 pp | -31.2 to +12.5 pp |
| 1k vs 2k | 32 | 34/28/0/2 | 38/25/0/1 | +3.1 to +7.8 pp | -10.9 to +20.3 pp |
| 9k vs 12k | 16 | 28/4/0/0 | 23/9/0/0 | -15.6 pp | -37.5 to +6.2 pp |
| 1k vs 12k | 16 | 29/3/0/0 | 29/1/0/2 | +0.0 to +6.2 pp | -15.6 to +18.8 pp |
| 6k vs 9k | 16 | 20/12/0/0 | 25/3/0/4 | +15.6 to +28.1 pp | -6.2 to +50.0 pp |
| 3k vs 6k | 16 | 16/14/0/2 | 22/9/0/1 | +12.5 to +21.9 pp | -15.6 to +46.9 pp |
| 1k vs 3k | 16 | 15/16/0/1 | 16/15/0/1 | +0.0 to +6.2 pp | -18.8 to +28.1 pp |

## Frozen move rules

Raw play sampled from the legal policy at temperature 1. Top move played its most probable legal action. Search considered the top candidates, simulated both colors at the searching player’s rank and used a GPU score estimate. Depth counts the candidate move and can end early at a game boundary. On real turns each opponent acted at its own rank. The frozen two-point margin kept the top move unless another candidate improved its estimated lead by that amount.

| Setting | Ranks using the rule | Simulations | Root candidates | Maximum plies | Margin in points |
| --- | --- | --- | --- | --- | --- |
| Raw sample | All ranks in the rank-input panel | 0 | — | 0 | — |
| Top move | 12k, 9k, 7k | 0 | — | 0 | — |
| 5 candidates | 11k | 6 | 5 | 3 | 0 |
| 5 plies | 10k, 8k | 6 | 3 | 5 | 0 |
| 12 simulations | 6k, 1k | 12 | 3 | 3 | 0 |
| 3 simulations | 5k, 4k | 3 | 3 | 3 | 0 |
| 2 candidates | 3k | 2 | 2 | 1 | 0 |
| 2-point margin | 2k | 6 | 3 | 3 | 2 |

## Uncertainty and cost

Intervals resample whole color pairs within each opening cohort 100,000 times. The outside ends of the two unresolved-assignment intervals give the reported range. A constant endpoint uses a bounded-mean Hoeffding interval. The 11 primary adjacent tests use a Bonferroni adjustment with a 95% familywise target.

At the prepublication snapshot the study had used 13.130 elapsed hours, 11.928 GPU allocation hours and 47.316 measured CPU-hours. Systemd cgroup CPU for all production invocations and listed measured auxiliary operations. GPU allocation is wall time of an invocation reserving the RTX 3090. Elapsed time starts at the original allowance boundary. Routine host inspection, editing and remote review are outside the local CPU counters. Receipts include failed operations.

The earlier same-rank Human SL panel supported its 40–60% target at 0 of 12 settings. It used a different opponent at each rank. The cross-rank panel puts the two KengGo settings on the same board.

[Review games, comparisons and historical curves](../runs/e4-cross-rank-selfplay-2026-12-06/publication/review-v1.html) · [Matchup CSV](../runs/e4-cross-rank-selfplay-2026-12-06/publication/matchups-v1.csv) · [Paired differences CSV](../runs/e4-cross-rank-selfplay-2026-12-06/publication/contrasts-v1.csv) · [Scheduled games CSV](../runs/e4-cross-rank-selfplay-2026-12-06/publication/games-v1.csv) · [Match design](../plan/e4_cross_rank_selfplay_v1.md) · [Frozen protocol](../runs/e4-cross-rank-selfplay-2026-12-06/freeze.json) · [Verified original outcomes](../runs/e4-cross-rank-selfplay-2026-12-06/verified-v1.json) · [Resource receipt](../runs/e4-cross-rank-selfplay-2026-12-06/accounting/final-v1.json)

## Final costs and verification

The production service finished the 2,512 scheduled games. Both snapshots include the same single GPU service. GPU seconds measure reserved time on the RTX 3090. CPU seconds sum actual usage across the allowed four physical cores.

| Capture | UTC | Elapsed seconds since approval | Production CPU seconds | Auxiliary CPU seconds | GPU seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Before publication | 2026-12-06T15:07:49.761154+00:00 | 47269.761154 | 163843.133154 | 6492.996021 | 42941.038628 |
| After local checks | 2026-12-06T15:12:24.911938+00:00 | 47544.911938 | 163843.133154 | 6508.102155 | 42941.038628 |

The final local snapshot totals 170351.235309 CPU seconds. It includes 55 auxiliary operations and retains 6 nonzero exits. The 6 operations after the first snapshot added 15.106134 CPU seconds. Editing, routine host inspection, independent remote review and Git delivery are outside the measured CPU counters.

The verifier checked every scheduled slot. A separate check reconstructed the 32 matchup rows, 16 paired comparisons and 11 adjusted intervals from the individual signed receipts. It also verified 3,559 saved moves across the 8 faulty games against their original SGFs and the native rules engine. Those partial games all count as unresolved.

[Final resource receipt](../runs/e4-cross-rank-selfplay-2026-12-06/accounting/delivery-v1.json) · [Independent comparison](../runs/e4-cross-rank-selfplay-2026-12-06/operations/compare-published-pairs-v1/stdout.log) · [Frozen inputs](../manifests/e4_cross_rank_selfplay_inputs_v1.json) · [Results manifest](../manifests/e4_cross_rank_selfplay_v1.json)

### Saved moves from faulty games

| Original game prefix | Recorded plies | Reason the game is unresolved |
| --- | ---: | --- |
| [rank_and_search--7k-6k--o01--b](../runs/e4-cross-rank-selfplay-2026-12-06/games/rank_and_search--7k-6k--o01--b/match.sgf) | 490 | Incomplete pass audit: analysis_no_result_uncertainty |
| [rank_only--6k-3k--o03--b](../runs/e4-cross-rank-selfplay-2026-12-06/games/rank_only--6k-3k--o03--b/match.sgf) | 294 | Incomplete pass audit: analysis_no_result_uncertainty |
| [rank_and_search--4k-3k--o03--b](../runs/e4-cross-rank-selfplay-2026-12-06/games/rank_and_search--4k-3k--o03--b/match.sgf) | 490 | Incomplete pass audit: analysis_no_result_uncertainty |
| [rank_and_search--6k-3k--o05--w](../runs/e4-cross-rank-selfplay-2026-12-06/games/rank_and_search--6k-3k--o05--w/match.sgf) | 591 | Incomplete pass audit: analysis_no_result_uncertainty |
| [rank_and_search--4k-3k--o08--w](../runs/e4-cross-rank-selfplay-2026-12-06/games/rank_and_search--4k-3k--o08--w/match.sgf) | 575 | Incomplete pass audit: analysis_no_result_uncertainty |
| [rank_and_search--9k-8k--o22--b](../runs/e4-cross-rank-selfplay-2026-12-06/games/rank_and_search--9k-8k--o22--b/match.sgf) | 340 | Incomplete pass audit: analysis_no_result_uncertainty |
| [rank_and_search--4k-3k--o29--b](../runs/e4-cross-rank-selfplay-2026-12-06/games/rank_and_search--4k-3k--o29--b/match.sgf) | 403 | Incomplete pass audit: analysis_no_result_uncertainty |
| [rank_and_search--7k-6k--o30--b](../runs/e4-cross-rank-selfplay-2026-12-06/games/rank_and_search--7k-6k--o30--b/match.sgf) | 376 | Incomplete pass audit: analysis_no_result_uncertainty |
