# Finish the joint rank calibration after the owner’s pause

On 10 December the owner approved up to 48 hours to finish the [joint calibration](e4_joint_calibration_v1.md). We start the clock at 21:37 UTC, rounded down to the minute of approval. Games end at 15:37 UTC on 12 December. The last six hours are for verification and delivery. Preparation, failed jobs and review use this same window. The [window manifest](../manifests/e4_joint_calibration_resume_window_v1.json) pins the schedule, previous results and cost records.

## Games to play

Of 4,416 admitted screening games, 1,675 started in the original service and 135 in the [December 7 continuation](e4_joint_calibration_continuation_v1.md). All 1,810 attempts keep their original standing. The GPU service may play the 2,606 untouched slots using the original openings, seeds, colors, ranks, settings and block boundaries. The first remaining block has 30 slots. The next 28 blocks have 92 each. The eight technical games have already finished. Each unsigned attempt or missing result counts as unresolved in its admitted cell.

After screening, apply the original selection rule to all 4,416 slots. Lock the challenger, if eligible, and carry both controls into confirmation. Size the fresh confirmation schedule from the original grid, the measured share of worker time for the retained methods and the original 1.30 safety factor. The original screening clock includes downtime, including the owner’s pause. Available game time ends at the new cutoff. Keep the original criteria for a supported improvement and report the best measured tradeoff even if the evidence is inconclusive.

## Execution and evidence

Use four workers on physical cores 0–3 and their sibling threads 6–9. The single RTX 3090 handles FP32 policy inference and neural scoring one position at a time. Read the original game, engine and checkpoint code from its pinned checkout. The new controller checks both predecessor runs for attempts and writes to `runs/e4-joint-calibration-2026-12-10-resume`. It checks GPU ownership before dispatch, observes other GPU processes, and saves signed blocks, native verification and resource receipts locally.

Report the 12 same-rank comparisons and 11 adjacent matchups, including 3k against 2k and 2k against 1k. Separate screening from fresh confirmation and report the actual uncertainty from shared opening and color pairs. Account separately for the original study, the December 7 continuation and this window. The [earlier report](../reports/e4_joint_calibration_2026-12-06.md) records the first interruption and exploratory results.
