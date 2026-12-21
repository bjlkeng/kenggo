# Smoothing the steps around 6k and 4k

The owner chose the [wide proposal](../web/src/wide.json) for play. The [earlier report](../reports/e4_wide_search_2026-12-18.md) kept the old rules under a different statistical test. Its proposed 6k scored 71.75–74.00% against 7k. The proposed 3k scored only 54.00–56.25% against 4k. Both 6k and 4k had room to ease against their other neighbors and against raw KataGo Human SL. This [E4 experiment](go_project_plan_v0.5.md#e4-test-thinking-time-and-search) asks whether small changes to those two levels can smooth the steps without moving them far from their SL benchmarks.

## What changes

Keep the [scratch model](../reports/e2_rank_gap_scratch_2026-12-13.md) trained on 18,213 games for 93,756 updates. Keep all ten other levels fixed. At 6k and 4k cross three sampling rates with four search rates. Number the alternatives in row order within a level, varying search first. The first combination is the new default.

| Level | Sample from the policy (%) | Search five candidates (%) | Search eight candidates (%) |
| --- | --- | --- | --- |
| 6k | 5, 6, 7 | 31.3, 29.3, 27.3, 25.3 | 11.7 |
| 4k | 5, 6, 7 | 22, 20, 18, 16 | 35 |

The remaining turns take the most likely legal move. Keep the seeded draws, one-visit score for each legal candidate, history, pass handling, endgame checks and original engine settings from the [wide study](e4_wide_search_v1.md). No training occurs. These results apply to one checkpoint, with engine opponents and the research runner. They cannot establish human rank, browser win rates or imitation quality.

Measure each level against raw same-label Human SL from empty and against both adjacent KengGo levels after eight moves at 6.5 komi. Score the KengGo side against SL and the stronger label in self-play. For 6k, let A be 6k against 7k and B be 5k against 6k. For 4k, A is 4k against 5k and B is 3k against 4k. Each change has its own three matchups. No game depends on both changes.

## Sampling and cost

Use only previously exposed November 15 development sources. Exclude earlier assessment and stopping games and all prior calibration openings, including all 250 wide starts. Check source, SGF, canonical game and eightfold opening symmetry. The available pool supports 124 new balanced openings, with 141 more population starts. Reserve 120 balanced starts for confirmation first. Deal the two development stages from separate remaining population games. Never inspect protected targets.

1. Screen all 12 choices at each level with 24 color pairs per matchup, for 3,456 games.
2. Test the default and two alternatives at each level on 72 new pairs per matchup, for 2,592 games. Pool the retained cells with screening. Lock one challenger per level before any confirmation.
3. Compare the default and locked challenger on 60 population and 60 unseen-account development starts. Use four independent seed pairs of games per starting position, reversing colors within each pair. This gives 480 color pairs per method and matchup, or 11,520 games.

Use fresh seeds for each stage, opening, repeat, matchup, color assignment and player. Match them across alternatives within the same trial. Shuffle assignments within openings. SL uses the same seed groups and always starts empty. Keep wins, losses, draws and unresolved outcomes, including failures and unplayed slots. Draws score half. Bound the score by assigning all unresolved games first to losses and then to wins.

The [frozen inputs](../manifests/e4_step_tune_inputs_v1.json) pin assignments, evidence and deadlines. The previous study used 246,603 match service seconds for 49,180 games. At that pace 17,568 games take about 24.5 hours. Reserve at most 38.5 hours from 03:30 UTC on December 21, 2026 through 18:00 UTC December 22, including checks, waits and failures. Stop offline work by 02:00 UTC December 23. One RTX 3090 runs FP32 inference one position at a time, with ten single-thread workers sharing CPUs 0–9 at a 1,000% service quota. Record service costs, overlap and auxiliary checks separately. Never replace an attempted game.

## Choosing challengers

Use the [wide study’s fitted scores](e4_wide_search_v1.md#how-the-fit-guides-selection) on these six matchups. The two nonnegative slopes pool nearby responses to extra search and less sampling within a panel. Fit only eligible cells, using their score midpoints. Require at most 20% unresolved, at most 5% unverified and more than half resolved per cell, separately in each development stage and the pooled data. A choice needs all three cells.

Round each fitted score and half its observed unresolved width separately to the nearest 0.01 percentage point, ties to even. Rank alternatives independently for each level by these criteria in order.

1. Minimize total distance outside the acceptable bands. Add any shortfall of the lower endpoint and excess of the upper endpoint using the fit plus or minus the half-width. Use 40–60% for SL and 55–70% for each adjacent score.
2. Minimize the absolute difference between fitted A and B.
3. Minimize the sum of sampling and search changes in percentage points, then prefer the earlier listed combination.

The default is always a control. Stop if either default is ineligible, if fewer than two eligible changes remain for screening or if no eligible change remains for refinement at either level. Use no partial development stage. Historical point targets and the errors relative to them in the exports are reference values only.

## Deciding on each change

Confirmation uses observed outcomes alone. Resample 20,000 times with seed 2026122101. Draw whole openings with replacement within each cohort and average the two cohort means equally. Share every draw across methods and matchups. Keep both colors and all four repetitions together. Report pointwise 95% intervals for the scores and paired changes. Apply the existing conservative fallback for constant samples.

For each level measure imbalance as A minus B. Its range is [low A minus high B, high A minus low B]. Its worst possible size is the larger absolute endpoint. Require all of the following to recommend a change.

- The entire observed candidate score range is inside 40–60% for SL and 55–70% for both steps. These are practical guardrails on observations. Sampling uncertainty is shown separately.
- The worst possible size of the imbalance falls by at least two percentage points. At 6k the midpoint of A falls. At 4k the midpoint of B rises.
- The paired lower confidence bound for the reduction in signed imbalance is positive. Subtract the high candidate imbalance from the low default imbalance within each draw. Use one-sided 0.025 per level for the two directional checks together. This tests the direction of movement. The size and band checks are descriptive.
- Both methods pass the same per-cell coverage limits as in development. All three stages finish successfully and every slot has an attempt. A disagreement between first and final replay counts as unresolved and blocks both changes.

Keep the owner’s default wherever these checks fail. Verify signed receipts and native legality in blocks of at most 92 games. Stop on evidence errors, placement failures or more than 10% unverified in a block. The independent CPU queue reconstructs both development decisions, replays all games and publishes all rows, both decision checks, uncertainty, costs and historical learning evidence. Review the results before changing any live setting again.
