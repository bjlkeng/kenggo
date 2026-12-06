# Calibrate the same move rule against Human SL and other KengGo ranks

The owner approved up to 72 hours on four physical cores with GPU inference. The window starts at 19:35 UTC on 6 December 2026 and ends at 19:35 UTC on 9 December. Game time ends six hours earlier for verification and publication. Use the local checkpoint, engines and exposed development openings. New data acquisition requires separate approval. This study uses inference only.

## Question and comparisons

Can one deployable rule take the mover’s selected rank and perform well on both comparisons? The [earlier same-rank study](../reports/e4_kyu_calibration_2026-12-03.md) improved many point estimates by changing the move rule separately at each rank. The [cross-rank study](../reports/e4_cross_rank_selfplay_2026-12-06.md) found three large reversals between those adjacent profiles. Raw sampling kept a more consistent order but played poorly against Human SL. Test both old choices again under the same conditions as the new methods.

Each of the 12 same-rank matchups starts on the empty board against the raw temperature-one KataGo Human SL policy. Both players get the rank of that matchup. Human SL uses its pinned historical KGS context. KengGo receives only its own rank and missing clocks. Each of the 11 adjacent self-play matchups starts on a fresh eight-ply opening from the existing two development cohorts. KengGo plays both colors with their assigned ranks. These games measure internal ordering from move nine. Neither comparison establishes a human rank. Protected validation and final targets stay closed.

All games use the same frozen step-250008 checkpoint, 19×19 Japanese rules, 6.5 komi and full legality history. Keep passes, the mirrored action cap and the original exact-first then empirical ending contract. Neural policies, rollout scores and neural endgame judging run in FP32 on the RTX 3090. The native rules verifier runs on CPU. Use four workers on logical CPUs 0–3 and 6–9 (four physical cores), with the single-position dispatch chosen in the [GPU preflight](../reports/e4_four_core_selfplay_preflight_2026-12-06.md). Save local receipts, original moves, decisions, SGFs and faults.

## Move rules under test

Two controls use the previous raw sampling and the previous individually selected move rules. Two challengers use a common rule at every rank, either choosing the top legal prediction or searching the top three candidates with three simulations to depth three. Four challengers mix move rules with probabilities that vary smoothly across the ranks. Interpolate from the 12k, 7k and 1k knots in the [frozen config](../configs/e4_joint_calibration_v1.json). Round to integer thousandths by largest remainder, breaking ties in the declared component order. The independently seeded per-move draw never changes the raw sampling or rollout random stream. A singleton recipe executes the original move rule.

| Challenger | 12k | 7k | 1k |
| --- | --- | --- | --- |
| Gentle | 12% raw, 88% top | 70% top, 30% three simulations | 10% top, 90% three simulations |
| Graduated | Top move | 40% top, 60% three simulations | Twelve simulations |
| Light direct search | 15% raw, 85% top | 72% top, 28% direct five | 30% top, 70% direct eight |
| Strong direct search | 92% top, 8% direct five | 20% top, 80% direct five | Direct eight |

Direct search evaluates each of the top five or eight legal candidates once after that move and uses the best estimated lead. Increasing the number of candidates gives the stronger settings access to useful moves the most probable few may miss. The deeper recipe asks whether short continuations work better than that direct evaluation. The playing rule depends only on the mover’s rank. The same rule serves both panels.

## Openings, selection and independent confirmation

Freeze a deduplicated deck balanced between the previously exposed 6.5-komi population and validation-development cohorts. Exclude all 64 prior self-play openings and their symmetries. Use disjoint blocks for technical probes, screening and confirmation. Each opening block supplies both colors in every self-play matchup. In the SL panel that block supplies a fresh pair of seeds. Play starts empty there. Match both players’ seeds and color assignments across methods within each comparison. The two panels have separate seed domains. Interleave the players, methods and matchups in a deterministic order.

The first two complete screening blocks measure throughput for all eight ladders. Use actual elapsed time including verification to size the screen. Choose the largest permitted number of opening pairs per cell projected to finish before hour 30 at 1.30 times measured cost. At screen completion choose the confirmation size by the same safety factor using measured time weighted by the retained methods’ share of worker time. Freeze the full admitted schedule before continuing each stage. An unopened optional wave has no games. All slots in an admitted schedule enter its denominator, including unattempted slots. Stop on unexpected placement or a gate with more than 10% unverified games. A genuine unresolved ending stays unresolved but does not indicate a device failure. No game retries.

A win earns one, a draw half, and the two endpoints give each unresolved game zero or one. For each rank, measure the farther endpoint from a 50% score against same-rank Human SL. For adjacent self-play, use the same distance from the stronger side’s [European Go rating model](https://aima.eecs.berkeley.edu/~russell/papers/icml23-go.pdf#page=28) reference for a one-grade gap. Use 100 rating points per grade and 2000 for 1k. These roughly 57–63% targets are design references. The two family averages weight all 12 ranks or all 11 edges equally. The joint loss is the larger of the two averages, so gains in one family cannot mask a poor value in the other.

Among eligible screen challengers select the smallest joint loss, then the smallest mean of the two family losses, then the frozen simpler-method order. Eligibility requires at least two complete scheduled opening pairs per cell, over half the games resolved in each cell, and at most 5% unverified and 20% unresolved in each family. Keep every missing or faulty game as unresolved. If all challengers fail, run the two controls alone and report the lack of a qualified challenger. Lock the selected complete ladder before observing any confirmation games. Carry both original controls to independent confirmation.

Report every cell, both colors, its unresolved reasons, and a 95% interval resampling complete pairs within cohort. Share sampled block identities across methods and matchups for paired comparisons. Report the two losses separately, alongside joint loss and uncertainty. A supported compromise needs at least eight fresh pairs per cell and both cohorts, a joint loss improvement of at least three percentage points over each control, and simultaneous upper bounds below zero for both joint changes. In addition the corresponding upper bounds on both family losses must be no more than five points above each control. Use six one-sided comparisons with Bonferroni error 0.05/6 and conservative unresolved assignments. Mark 8–19 pairs as low precision. Strict dominance requires negative upper bounds on all four family comparisons. Use a separate set of six one-sided lower bounds at 0.05/6 to flag harm when coverage is adequate. Against either control, a joint loss increase of at least three points with its lower bound above zero, or a family’s lower bound above five points, marks the candidate adverse. Report the affected comparison and per-rank shortcomings. The original 40–60% same-rank interval and adjacent ordering remain separate per-rank readouts.

## Delivery

After a hard stop, the original empty service’s settled resource receipt supplies its exit status. Keep all admitted slots in the analysis.

Keep the source revision, input pins, schedules, selection, service identity, CPU and GPU reservation receipts, numerical checks, and standalone HTML and CSVs. Include the historical training and validation curves for the checkpoint. The completion review covers the whole change and the actual games before direct delivery on main.
