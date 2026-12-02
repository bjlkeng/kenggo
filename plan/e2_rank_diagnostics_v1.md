# Diagnose the target-rank policy against a fixed opponent

Bead `kenggo-ydo.21` uses the selected interval-12 checkpoint from the
[target-rank experiment](../reports/e2_own_rank_2026-12-02.md). All three
evaluations use the same weights. The original games keep their recorded
outcomes. E2 readiness and protected confirmation/final data stay closed to
this investigation.

The pre-outcome [input manifest](../manifests/e2_rank_diagnostic_inputs_v1.json)
has SHA-256 `7baaed9af6df2436b80908be002397a94cf57fdeb2ad91b09d0e2a524e3b9516`.
It contains the selected record and SGF hashes, query positions, development
row keys, checkpoint manifest and shared match seeds.

## Where games turn

Sample four 12k games in each of the win/Black, win/White, loss/Black and
loss/White cells, and four unresolved 1k games per learned color. Order slots
within cells by SHA-256 of the UTF-8 string `kenggo-ydo.21:v1:` followed
by the rank and slot ID, with no extra separator.
Outcome stratification permits within-cell descriptions only.

Evaluate the original action prefixes at move zero, every 20 played actions,
and just before the first learned pass when present. Exclude finished
two-pass positions. The 24 games have 388 such queries. Use the pinned
ordinary KataGo score model and full action history, 32 visits per query,
deterministic CPU settings, original komi and rules. Save the actual query,
returned visit count and White score lead, then convert the lead to learned
color. A first sustained drop is a fall of at least five points between two
regular checkpoints that is still at least five points below the earlier
lead at the following regular checkpoint. Report missing follow-up explicitly.
Inside that first qualifying window evaluate every ply, with the same
settings, to locate the largest mover-perspective drop for each agent. Check
the before/after position of the first learned pass where legally evaluable.
These engine estimates permit a move-level inspection of captures, passes
and missed replies. They cannot by themselves determine the strategic cause.
Keep game IDs with every interpretation.

## What changes when only the target rank changes

Use the two reused 6.5-komi development cohorts. In each cohort take 96
positions per recorded mover rank at 12k, 6k and 1k. Apply the same hash
prefix to the source URL for game order and to the row key for order
within a game. Cycle through the ordered games one row at a time.
This gives 576 positions from 65 distinct games. Evaluate the same three
rank settings at each position, preserving every other model input, legality
mask and normalized scalar. Repeat the swaps at preselected audit positions
with the original player's color to move and the match clock context.

For each rank pair report top-choice disagreement, total variation (half the
sum of absolute probability differences) and pass probability. On development
rows also compare the negative log probability of the recorded human move at
its true rank and each alternative. On audit positions retain the identity of
the acting agent and treat the action as engine-generated. Report results by
cohort and mover rank, with equal game weighting within each cell and a
whole-game bootstrap for the within-board differences. Boards from the same
game stay together. Inspect early, middle and late positions separately.

## Common-opponent matches

Play raw learned 12k, 6k and 1k against one pinned Human SL 12k profile.
Keep Human SL's embedded opponent rank fixed at 12k for all three learned
settings, along with date, KGS and time-control context. Use the same 20
color-pair blocks at each setting (120 scheduled games). Seed 2026120411
fixes the two player random streams per block and color order in the input
manifest. Freeze executable schedules, profile hashes and checkpoint identity
before starting play. Both agents use legal temperature-1 sampling; retain
the existing move cap, empirical ending protocol and native replay.

Report each arm's W/L/D/U and bounds across all 40 scheduled games. Report
differences for 6k minus 12k, 1k minus 6k and 1k minus 12k. Resample whole
matched blocks across settings together (10,000 draws, seed 2026120412).
Use worst/best unresolved assignments for difference bounds, retaining both
colors of each block. Twenty blocks can detect only large differences. Wide
intervals are an inconclusive outcome. The three contrasts are exploratory.
Freeze counts before outcomes and keep every missing or failed game as U.

## Resources

The owner doubled the proposed resource limits on 2 December 2026. The
separate allowance is 48 CPU-hours, 24 elapsed hours and 8 GiB output.
GPU use is authorized if needed. The pinned evaluation runs on CPU. The
elapsed window starts conservatively at 15:00 UTC on 2 December, including
preparation, and ends at 15:00 UTC on 3 December. Preserve the frozen sample
sizes and use the additional headroom for analysis, checks and publication.
A 3,600 CPU-second setup and coordination charge covers preparation,
routine inspection and review. Production and substantive verification
jobs have separate finite limits and cost records. The preceding panel
charged about 11.2 CPU-hours per 120 games at its average cost. Publish
the stage costs, actual coverage and uncertainty alongside the results.
