# Fine search calibration for the scratch model

Can smaller changes in search frequency bring both sets of match scores closer to their targets? [The earlier calibration](../reports/e4_scratch_light_calibration_2026-12-13.md) confirmed no clear gain from always taking the top move at 12k. Its alternatives jumped from no search to searching half the time. This exploratory [E4](go_project_plan_v0.5.md#e4-test-thinking-time-and-search) study changes only the move mixture on that same scratch model. The model learned from 18,213 games in 93,756 updates. No training, new data acquisition, Human SL self-play, profile promotion or human-rank assignment is part of this study.

## Move rules

Keep the [inherited rules](../reports/e4_scratch_light_recipes_v1.csv) as one option at each setting. Shift the following percentage points from taking the top legal move to direct search. Negative numbers move probability back to the top move. The chance of raw sampling stays fixed. Direct search checks the top five legal moves at 12k through 4k, or eight at 3k through 1k, using the original one-visit lead estimate per candidate. Only the specified search component changes. The trained policy, masked inputs, rules, pass decisions and endgame judge stay fixed.

| Settings | Changes from the inherited search rate, in order |
| --- | --- |
| 12k | +2, +5, +10, +15, +20 |
| 11k | −2.5, −5 |
| 10k, 6k, 4k | −4, +4 |
| 9k, 8k, 7k, 5k | −4, −8 |
| 3k, 2k, 1k | +5, +10 |

Use one rule per setting in both panels. In each of 12 matchups against the corresponding raw KataGo Human SL setting, the target KengGo score is 50% from an empty board. In each of 11 adjacent KengGo matchups, score the stronger label against the [same EGF formula](e4_joint_calibration_v1.md) as before. Targets range from 57.39% to 62.69%. These games start after eight recorded moves at komi 6.5.

## Compare and select

Use 148 distinct openings from already exposed November 15 development games. Match the population and unseen-account development cohorts equally in each stage. Reject duplicate games and opening sequences equivalent under a board symmetry, including the earlier scratch schedules. No protected data enter the deck. Human SL comparisons use a fresh seed pair for each color assignment. Within a matchup and stage, share player seeds and starts across alternatives, reverse colors and shuffle execution order. The [inputs](../manifests/e4_fine_search_inputs_v1.json) bind the model, stages, openings and assignments before games.

1. **Screen 4,704 games.** Give 16 color pairs each to 39 same-setting choices and 108 adjacent combinations. Solve jointly for the best eligible ladder. At each rank retain its best alternative by solving again with the inherited choice excluded at that rank only. If no feasible ladder changes that rank, use its first alternative for measurement only. If no complete ladder is eligible, stop.
2. **Refine 4,352 games.** Give the incumbent and shortlisted option at each setting, including every adjacent combination, 32 additional pairs each. Fit the same response on the 68 retained cells using their combined 48 pairs per cell. Only cells passing the quality limits in both stages and in the combined sample can be chosen. Freeze the best complete ladder once. Stop if none qualifies.
3. **Confirm 9,200 games.** Play both frozen ladders in all 23 matchups with 100 new color pairs per matchup per ladder. Report overlap where rules agree. Use only these fresh outcomes for the recommendation. An incomplete development stage cannot select a candidate. No attempted game is repeated.

For each cell, keep all scheduled games. Count a draw as half a win and bound the score by treating unresolved games as losses and then wins. Require more than half resolved, at most 20% unresolved and at most 5% unverified. Report the raw score ranges even for excluded cells.

### Response to search

Use the curve only for choosing candidates. Within each panel, measure the change in searches per thousand moves from the original rule. In adjacent games subtract the weaker side's change from the stronger side's change. Use each eligible cell's score midpoint for fitting. Center both variables on their matchup means. For each matchup, fit a shared slope using its own centered data and the two nearest settings on either side. Give each cell weight 3, 2 or 1 at distance 0, 1 or 2. Divide the weighted sum of centered products by the weighted sum of squared centered search changes plus 10,000. This regularizer adds the weight of a single 100-per-thousand change with zero response. Bound negative slopes at zero.

Anchor each line to its own matchup means. Clip predicted scores to [0, 1] and average them equally with observed midpoints to allow departures from the line. Use absolute distance to target plus half the raw unresolved width as the selection loss. Round to the nearest 0.1 percentage point with ties to even. Minimize the larger of the two equal-cell panel means, then the sum of means, then the number of changes, then the listed order from 12k to 1k with the incumbent first. This accounts for effects on both neighboring matchups.

### Confirmation decision

Apply the [previous confirmation rule](e4_scratch_light_calibration_v1.md#fresh-confirmation) to raw score bounds. Average absolute errors equally within each panel. The primary error is the larger of the two panel averages. Resample 20,000 times using common whole color pairs within cohort. Keep all unresolved, failed and unplayed outcomes in the bounds. Use three one-sided limits with a total error budget of 5%. Require a lower bound above zero for improvement in primary error and upper bounds of at most five percentage points for either panel worsening. Otherwise keep the incumbent. Also keep it for incomplete service, failed confirmation coverage, identical rules or conflicting replays. The fit is exploratory for one checkpoint. No improvement to human move prediction is implied.

## Operations and limits

Use six game workers on logical CPUs 0 through 5, one hardware thread per physical core, with a six-CPU quota and one thread per numerical library. The controller and engine processes share this CPU set. One RTX 3090 handles FP32 neural inference with one position per policy call. The earlier study charged 174,777 seconds for 19,920 games. At the same rate 18,256 games would take 44.5 hours. The cap allows for differences in shared GPU demand and game length. From December 15, 2026 at 20:33 UTC, end game work by December 18 at 14:33 UTC. Reserve the last six hours through 20:33 UTC for offline verification and reporting. Use only local assets. Record actual GPU reservation including waits and failures, CPU time and auxiliary costs.

Use [the controller](../tools/run_scratch_light.py) with the separate run directory `runs/e4-fine-search-2026-12-15`. Pin the staged source, inputs, service invocation and GPU startup. Keep signed receipts and replay each block of up to 92 games against the native rules. Stop on evidence errors, wrong placement or over 10% unverified games in a block. After the service settles, reconstruct both decisions from the first replay and verify all games again. Preserve conflicting records as unresolved. Publish the two panels, uncertainty, recipes, game-level evidence, previous runs and training curves for review.
