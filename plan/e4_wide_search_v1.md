# Calibrating sampling and search together

Can one set of 12 move rules bring both same-label and adjacent scores closer to their targets? The [earlier grid](../reports/e4_fine_search_2026-12-15.md) kept sampling fixed. The [12k follow-up](../reports/e4_12k_confirmation_2026-12-17.md) found that 10% search improved both scores but left too little separation from 11k. We now test two controls together, including 8% search at 12k.

This exploratory [E4 study](go_project_plan_v0.5.md#e4-test-thinking-time-and-search) keeps the same scratch model trained on 18,213 KGS games for 93,756 updates. We measure engine-relative strength for this checkpoint only. We make no training updates, deployment changes, human-rank claims or claims about imitation quality.

## What changes

For each setting, cross each sampling rate with each search rate. Both columns give percentages, with the inherited value first. Each row produces nine rules. The first rule is the incumbent. The other eight are numbered in table order, varying search first within each sampling rate.

| Setting | Sample a legal move from the model (%) | Search (%) |
| --- | --- | --- |
| 12k | 15, 10, 20 | 0, 8, 10 |
| 11k | 12, 8, 16 | 5.6, 2.6, 9.6 |
| 10k | 9, 5, 13 | 11.2, 6.2, 16.2 |
| 9k | 6, 2, 10 | 16.8, 10.8, 22.8 |
| 8k | 3, 0, 7 | 22.4, 16.4, 28.4 |
| 7k | 0, 2, 5 | 28, 20, 36 |
| 6k | 0, 2, 5 | 35, 27, 43 |
| 5k | 0, 2, 5 | 42, 34, 50 |
| 4k | 0, 2, 5 | 49, 41, 57 |
| 3k | 0, 2, 5 | 56, 48, 68 |
| 2k | 0, 2, 5 | 63, 73, 83 |
| 1k | 0, 2, 5 | 70, 80, 90 |

On each turn a seeded draw chooses a method. The remaining probability goes to the highest-probability legal move. Search checks the model's top five or eight legal candidates with the same one-visit KataGo score estimate per candidate. At 12k through 4k change only the five-candidate frequency. At 3k through 1k change only the eight-candidate frequency. Preserve the other search component, all engine settings, history, legality, passes and endgame handling. The [frozen inputs](../manifests/e4_wide_search_inputs_v1.json) give exact probabilities per thousand.

Each label has one rule across all games. Against the corresponding raw KataGo Human SL profile from an empty board, target a KengGo score of 50%. Between neighbors, score the stronger KengGo label after eight opening moves at komi 6.5. Use the [existing EGF targets](e4_joint_calibration_v1.md), from 57.39% to 62.69%.

## Sample and selection

Use only exposed November 15 development games. Exclude the prior assessments, stopping samples and earlier opening decks, including both recent calibrations and the 12k follow-up. Check source, game hashes and all eight board symmetries. Deal 250 distinct starts with equal population and unseen-account development counts in each stage. Keep protected targets sealed. Share seeds and starts across alternatives within a matchup, reverse colors, shuffle games within each opening group and use fresh player seeds for every distinct matchup, color assignment, player and group. The engine panel shares the grouping for resampling but always starts empty.

1. **Screen 19,980 games.** Give ten color pairs to each of 108 same-label choices and 891 adjacent combinations. Solve for the best eligible ladder. For each rank, solve again excluding the incumbent at that rank alone. Exclude its winning alternative there too and solve once more. Retain the two proposals per rank. If a restricted solve is infeasible, use the first remaining alternative for measurement only. An infeasible unrestricted solve ends development.
2. **Refine 10,800 games.** Measure the incumbent and both proposals at each label, including all nine combinations at each edge. Give each of these 135 cells 40 new pairs. Pool them with their original ten pairs. A choice must qualify in both stages separately and in the combined data. Refit on the retained cells and lock the best eligible ladder once. Stop if none qualifies.
3. **Confirm 18,400 games.** Use 200 new color pairs for each ladder at each of 23 matchups. Include comparisons where the rules coincide. No confirmation results enter either development decision. Incomplete development cannot select a rule. Never replay an attempted game to replace a result.

Keep wins, losses, draws and unresolved games. Count draws as half. Bound the score by counting every unresolved or unplayed game first as a loss and then as a win. In development require more than half resolved, at most 20% unresolved and at most 5% unverified per cell. Keep excluded cells in the report.

### How the fit guides selection

Small cells can look close to target by chance. Estimate how scores respond to both controls across nearby settings. For each eligible cell use the midpoint of its score range. Measure the increase in searches and decrease in sampled moves per thousand turns relative to the incumbent. In adjacent games subtract the weaker side's changes from the stronger side's. Center both predictors and the midpoint on their own matchup averages.

Within each panel, fit a line with two nonnegative slopes to the centered data. For the focal matchup and neighbors one and two steps away, give each cell weight 3, 2 and 1 respectively. Minimize weighted squared residuals plus 10,000 times the sum of squared slopes. This stabilizes fits when the two changes move together. Anchor the line at the focal matchup means and clip predicted scores to [0, 1]. Give the observed midpoint weight N/(N+100) for N games and the line the remaining weight. This allows stronger departures from the shared response in refinement. This model is a selection aid. Fresh raw scores determine the recommendation.

Add half the unresolved width to the fitted absolute error. Round to the nearest 0.1 percentage point with ties to even. Use exact dynamic programming to minimize the larger of the two equal-matchup panel means, then their sum, number of changed ranks and finally the listed rule order from 12k to 1k.

## Decision and limits

Use the [same confirmation rule](e4_scratch_light_calibration_v1.md#fresh-confirmation) as the previous full ladder. The primary metric is the larger of the two mean absolute target errors. Lower is better. Use 20,000 common draws of whole color pairs within cohort, shared across methods and matchups, with seed 2026121201. Report per-matchup ranges, 95% intervals, panel errors and paired differences. For three simultaneous one-sided bounds, spend 0.05/3 on each. Require a strictly positive lower bound on reduction in primary error and upper bounds of at most five percentage points on worsening in either panel. Require more than half resolved per matchup and at most 20% unresolved and 5% unverified per panel for each ladder. Retain the incumbent on any failed requirement, incomplete run, replay conflict or identical ladder.

Separately count matchups whose entire observed score range is within five points of target. List remaining misses and show sampling uncertainty. An improvement in the overall metric alone cannot show calibration of every matchup.

Use the [pinned controller](../tools/run_scratch_light.py) in a separate run directory. The ten workers and their engines share logical CPUs 0 through 9 with a 1,000% quota and single-thread numerical libraries. One RTX 3090 handles FP32 neural inference one position at a time. The prior six-worker study took 103,092 seconds for 18,256 games, suggesting about 77 hours at that rate. From December 18, 2026 at 02:00 UTC, stop GPU work by December 22 at 02:00 UTC, including the fixed-position capacity check, waits and failures. Finish offline work by December 22 at 12:00 UTC. Account for both services and auxiliary checks separately, counting overlapping work only once.

Verify signed receipts and replay legality against the native rules in blocks of at most 92 games. Stop on evidence errors, failed placement or more than 10% unverified in a block. After games, reconstruct both decisions from the first block replays, verify all games again and retain disagreements as unresolved with both records. Publish the local review, learning history, game rows, decisions and cost evidence. Keep raw outputs outside Git.
