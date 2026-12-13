# Expanded KGS policy from random initialization

For kenggo-ydo.25, train model A from random weights on the same expanded KGS data and repeat all 23 light-direct matchups. Compare it first with the December 12 warm-start fit on identical data. Also show the December 11 checkpoint that preceded the KGS additions. [Warm-start protocol](e2_rank_gap_retrain_v1.md) · [Warm-start results](../reports/e2_rank_gap_retrain_2026-12-12.md)

## Fit

Use the sealed 18,213-game, 4,017,837-position training pool, the same training-only input normalizer and the same split and masks. Initialize the entire target-rank-only history-16 model with the standard constructor and seed 20261129. Start AdamW with empty state, zero lifetime examples and zero updates. No learned parameters, buffers or optimizer moments come from another run. Keep the prior policy-only objective, including its frozen value head. That head starts at its seeded initialization here.

Use the same 128-position minibatches and permutation seed as the December 12 fit. Train for 12 intervals of 7,813 updates with the same learning rates and 10% clock dropout. Evaluate the fixed 52-game training monitor and 577-game validation sample at initialization and after every interval. Select interval 12 irrespective of its metrics. This matches 93,756 updates on the expanded pool. The warm fit had an additional 156,252 earlier updates. A single seed cannot establish which initialization works best across independent fits.

## Games and decision

Use the same light-direct recipes and all 2,300 December 11 slots, including the earlier unresolved games. Play 100 games for each of the 12 same-rank Human SL and 11 adjacent KengGo matchups. Keep colors, openings, seeds, adjudication, CUDA FP32, four workers and single-position dispatch fixed. Both KengGo players in self-play use the scratch checkpoint. The raw Human SL opponent stays fixed. Play this new arm once and reuse its results for both comparisons.

Report W/L/D/U, all-scheduled score bounds, target errors and paired changes per matchup and panel. Use the 20,000 shared whole-opening draws stratified by the two development cohorts, seed 2026121201. The primary metric is change in the larger panel mean absolute target error against the warm fit. Keep the original-checkpoint comparison secondary. Show 8k against Human SL, 6k vs 7k and the upper edges. These outcomes measure the engine settings on the saved development schedule.

Allow up to 12 hours each for training and games. Prior durations were 1.79 and 5.57 hours respectively, plus CPU replay and review. Reserve four physical cores and one RTX 3090. Keep checkpoints, original receipts, paired metrics and costs locally. Preserve earlier releases. Use independent verification and completion review before delivery.
