# Does 10% direct search improve both 12k matchups?

The [fine search study](../reports/e4_fine_search_2026-12-15.md) tested eight changes together. Its 12k results suggested a smaller error in both matchups involving that setting. We chose this question after seeing those results. Only new games count toward this [E4](go_project_plan_v0.5.md#e4-test-thinking-time-and-search) decision.

## One change on the same model

Keep the scratch model trained on 18,213 KGS games for 93,756 updates. For each ordinary 12k move, sample from its legal policy 15% of the time. The current rule takes the top move the other 85%. The alternative takes the top move 75% of the time and uses direct search 10% of the time. Search compares the top five legal candidates by the same one-visit lead estimate as before. Keep all other settings, legal history, pass handling, judging and engines fixed. In particular, 11k uses 12% sampling, 82.4% top move and 5.6% direct search.

Measure two scores separately.

- KengGo 12k against raw KataGo Human SL 12k starts on an empty board. Target 50%.
- KengGo 11k against KengGo 12k starts after eight moves at komi 6.5. Score **11k**. Target 1 / (1 + (2300 / 2400)⁷), about 57.4%, from the [existing formula](e4_joint_calibration_v1.md).

For each rule and matchup, play 600 pairs with colors reversed, six times the earlier sample. At 1,200 games per score the simple independent-game standard error near 50% would be 1.44 percentage points. Actual uncertainty uses whole pairs. The [frozen inputs](../manifests/e4_12k_confirmation_inputs_v1.json) specify 4,800 slots. Draw 300 distinct eight-move starts from each exposed November 15 development cohort with the previous deterministic ordering. Reject prior evaluation games and opening sequences equivalent under rotation or reflection, including all 148 fine search starts. Each opening also identifies a seed group for the empty-board games. Share player seeds within each comparison of the two rules. Use fresh seeds across colors, matchups and groups. Shuffle order within each group. No interim selection, extra sampling or retries.

## Decision fixed before play

Count a win as one point and a draw as half. Count unresolved games first as losses and then as wins to bound each score. Include failures and unplayed slots as unresolved. Compute the smallest and largest absolute distance from that score range to the target. The lower end of improvement is the current minimum error minus the alternative maximum error. Use the opposite endpoints for the upper end.

Resample 20,000 times with NumPy default_rng seed 2026121701. Draw 300 whole groups with replacement from each cohort, in sorted cohort order. Use the same draws for both rules, both colors and both matchups. Report pointwise 95% intervals using the 2.5th percentile of the lower endpoint and the 97.5th of the upper, including the observed range. Use the existing bounded fallback for constant score endpoints and logical bounds for constant nonlinear estimates or constant inputs.

Recommend the alternative only when all checks pass.

1. Both improvement lower limits exceed zero. Each uses a one-sided 2.5% tail for a combined 5% error budget.
2. Both observed alternative score ranges lie entirely within five percentage points of target. This practical tolerance applies to observed scores. It does not establish statistical equivalence.
3. All scheduled games were attempted, the original service finished successfully and native replays agree. Each rule in each matchup must resolve more than half its games, with at most 20% unresolved and 5% unverified.

Otherwise retain the current rule. Preserve both records of any replay conflict and count it as unresolved. The study makes a recommendation for one checkpoint and these engine settings only. It does not train a model, change deployed settings, test move prediction or establish human ranks.

## Resources and records

Use [the existing controller](../tools/run_scratch_light.py) in `runs/e4-12k-confirmation-2026-12-17`. Pin source, inputs, schedules, services and GPU startup. Use six single-thread workers sharing logical CPUs 0–5 with a six-CPU quota, and one RTX 3090 for FP32 inference, one position at a time per worker. Keep all data local. The 800 earlier games in these matchups imply about 5.3 hours of work on six workers before startup and replay costs. Allow for slower games and device waits. Stop game work by December 18, 2026 at 06:05 UTC, 16 hours after the start of preparation. End offline processing by 10:05 UTC.

Sign every result. Replay each block of up to 92 games against the native rules. Stop on evidence or placement errors or over 10% unverified in a block. After settlement, replay every original game again. Publish the paired scores, uncertainty, all slot outcomes, historical results, training curves and actual resource costs. Include service waits and failures and avoid counting nested CPU work twice.
