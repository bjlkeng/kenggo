# Joint calibration against Human SL and adjacent KengGo ranks

No fresh confirmation games were admitted. The screen alone cannot support adopting a new move rule.

The original service stopped at 2026-12-07 04:14:44 UTC after a CUDA misaligned-address error. All admitted games remain in the primary results, including unfinished and unstarted games.

## Exploratory comparison on complete openings

The first 4 complete openings and matching seed pairs supplied 8 games per rule and matchup. This exploratory comparison uses the consecutive blocks that finished for every rule in both colors. It keeps unresolved games within those blocks. A smaller loss means closer to target.

Light direct search had the smallest observed worse-family loss (15.6 percentage points). With so few opening pairs, this ordering is uncertain. Largest Same-rank Human SL gaps occurred at 12k (75.0%), 9k (75.0%), 5k (75.0%), 1k (25.0%). Largest Adjacent self-play gaps occurred at 6k vs 7k (37.5%). At 2k vs 3k, the stronger setting recorded 6/2/0/0 W/L/D/U (score 75.0%, target 61.8%). At 1k vs 2k, the stronger setting recorded 4/3/0/1 W/L/D/U (score 50.0% to 62.5%, target 62.7%). Prioritize Light direct search for a fresh comparison with both controls after diagnosing the interruption. Keep the current settings provisional.

| Move rule | Human SL W/L/D/U | Adjacent W/L/D/U | Human SL loss (pp) | Adjacent loss (pp) | Worse-family loss (pp) |
| --- | --- | --- | --- | --- | --- |
| Raw sampling | 8/73/0/15 | 47/41/0/0 | 41.7 | 18.9 | 41.7 |
| Previous per-rank rules | 38/57/0/1 | 54/31/0/3 | 16.7 | 31.5 | 31.5 |
| Top move | 20/75/0/1 | 64/24/0/0 | 29.2 | 19.1 | 29.2 |
| Common three-simulation search | 47/48/0/1 | 41/43/0/4 | 22.9 | 18.9 | 22.9 |
| Gentle mixture | 25/67/0/4 | 41/46/0/1 | 24.0 | 14.9 | 24.0 |
| Graduated mixture | 35/60/0/1 | 62/25/0/1 | 21.9 | 13.5 | 21.9 |
| Light direct search | 51/42/0/3 | 52/35/0/1 | 15.6 | 12.1 | 15.6 |
| Strong direct search | 72/19/0/5 | 57/28/0/3 | 30.2 | 18.8 | 30.2 |

KengGo received its own rank and missing clocks. Each same-rank game began on the empty board against the frozen KataGo Human SL policy at temperature one with its historical KGS context. For each adjacent matchup both KengGo players used the same move-rule ladder at their own ranks. Eight supplied development moves preceded play. The stronger setting’s score from move nine measures internal ordering on these openings. Neither panel establishes a human rank.

## Scheduled results

W/L/D/U counts wins, losses, draws and unresolved games from KengGo’s side against Human SL and from the stronger setting’s side in self-play. A draw earns half a point. Missing games and unverified results are unresolved. The reported score range awards all unresolved games first zero, then one. The loss is the farther end’s absolute distance to the target, averaged equally across the 12 Human SL ranks or the 11 adjacent matchups. The joint loss is the larger family loss.

| Stage | Pairs per cell | Rules | Games | W/L/D/U | Verified |
| --- | --- | --- | --- | --- | --- |
| Screening | 12 | 8 | 4416 | 800/809/0/2807 | 1640/4416 |

| Stage | Move rule | Same-rank loss (95%) | Adjacent loss (95%) | Worse family (95%) | Quality checks |
| --- | --- | --- | --- | --- | --- |
| Screening | Common three-simulation search | 39.6 pp (0.0–47.2) | 41.5 pp (0.0–53.6) | 41.5 pp (0.0–53.6) | sl: more than 5% unverified · sl: more than 20% unresolved · sl: at most half resolved in a cell · self: more than 5% unverified · self: more than 20% unresolved · self: at most half resolved in a cell |
| Screening | Light direct search | 36.1 pp (0.0–47.2) | 38.6 pp (0.0–52.8) | 38.6 pp (0.0–52.8) | sl: more than 5% unverified · sl: more than 20% unresolved · sl: at most half resolved in a cell · self: more than 5% unverified · self: more than 20% unresolved · self: at most half resolved in a cell |
| Screening | Strong direct search | 43.4 pp (0.0–48.6) | 38.8 pp (0.0–52.0) | 43.4 pp (0.0–52.0) | sl: more than 5% unverified · sl: more than 20% unresolved · sl: at most half resolved in a cell · self: more than 5% unverified · self: more than 20% unresolved · self: at most half resolved in a cell |
| Screening | Gentle mixture | 41.3 pp (0.0–47.9) | 42.6 pp (0.0–54.3) | 42.6 pp (0.0–54.3) | sl: more than 5% unverified · sl: more than 20% unresolved · sl: at most half resolved in a cell · self: more than 5% unverified · self: more than 20% unresolved · self: at most half resolved in a cell |
| Screening | Graduated mixture | 39.2 pp (0.0–47.6) | 36.3 pp (0.0–50.9) | 39.2 pp (0.0–50.9) | sl: more than 5% unverified · sl: more than 20% unresolved · sl: at most half resolved in a cell · self: more than 5% unverified · self: more than 20% unresolved · self: at most half resolved in a cell |
| Screening | Top move | 42.7 pp (0.0–48.6) | 37.1 pp (0.0–52.0) | 42.7 pp (0.0–52.0) | sl: more than 5% unverified · sl: more than 20% unresolved · sl: at most half resolved in a cell · self: more than 5% unverified · self: more than 20% unresolved · self: at most half resolved in a cell |
| Screening | Previous per-rank rules | 37.5 pp (0.0–46.9) | 43.3 pp (0.0–53.2) | 43.3 pp (0.0–53.2) | sl: more than 5% unverified · sl: more than 20% unresolved · sl: at most half resolved in a cell · self: more than 5% unverified · self: more than 20% unresolved · self: at most half resolved in a cell |
| Screening | Raw sampling | 46.9 pp (0.0–49.7) | 41.3 pp (0.0–53.9) | 46.9 pp (0.0–53.9) | sl: more than 5% unverified · sl: more than 20% unresolved · sl: at most half resolved in a cell · self: more than 5% unverified · self: more than 20% unresolved · self: at most half resolved in a cell |

## Paired change on fresh games

Negative changes bring a rule closer to the design target. One percentage point of loss equals 0.01 on the 0–1 score scale.

| Rule | Compared with | Objective | Observed change | Unresolved range | Paired 95% | Harm lower bound | Adoption upper bound |
| --- | --- | --- | --- | --- | --- | --- | --- |

A supported compromise requires at least eight fresh pairs per cell and both cohorts. The worse-family loss must improve by at least three percentage points against each control, with both simultaneous upper bounds below zero. Each family’s upper bound for regression must also be at most five points against each control. Strict dominance requires negative upper bounds on all four family comparisons. Each family must have at most 5% unverified and 20% unresolved, with over half of each cell resolved and at least two pairs per cell. A separate set of six adjusted lower bounds checks for harm. A joint loss increase of at least three points with its lower bound above zero, or a family lower bound above five points, is adverse against that control.

Each stage resampled whole color pairs within the two cohorts 20,000 times. The same sampled blocks were used across rules, ranks and both families. A constant per-cell endpoint uses a bounded-mean interval. A constant loss endpoint uses its conservative logical bound. Intervals for individual matchups are pointwise. The six primary one-sided upper bounds use a Bonferroni error allowance of 0.05/6.

## Verification and costs

Including the technical probe, 1,683 of 4,424 scheduled games were attempted, 1,679 had a final receipt and 1,648 were verified. The tables and method selection exclude the technical probe.

At 2026-12-07T05:37:28.407693+00:00, the study had used 32.044 measured CPU-hours, 8.113 GPU reservation-hours and 10.041 elapsed hours. Production and bounded auxiliary cgroups include all descendants and failed jobs. GPU seconds measure reserved wall time, including startup. Initial deck CPU is recorded to 0.01 seconds. Routine source editing, short inspections, and remote model review have no per-command CPU meter. The loose upper bound for unmetered local CPU assumes all eight logical CPUs on the four permitted cores were busy for the entire elapsed interval, subtracts metered CPU, and allows for deck-timer rounding.

[Complete review and learning curves](../runs/e4-joint-calibration-2026-12-06/publication/review-v1/review-v1.html) · [Per-matchup counts and intervals](../runs/e4-joint-calibration-2026-12-06/publication/review-v1/cells-v1.csv) · [All method losses](../runs/e4-joint-calibration-2026-12-06/publication/review-v1/methods-v1.csv) · [Paired changes](../runs/e4-joint-calibration-2026-12-06/publication/review-v1/comparisons-v1.csv)

## Interrupted games

Of 4,416 formal games, 1,675 started, 1,671 wrote a final receipt, and 1,656 had a completed block signature. The primary totals are 800 wins, 809 losses, 0 draws and 2,807 unresolved (63.6% of the formal schedule). Every challenger missed the registered screening coverage requirement. The eight technical games are separate. CUDA reported a misaligned address when the policy scores were copied to the host. Asynchronous reporting leaves the originating kernel and underlying cause unknown. A separate native check replayed 4,487 recorded moves across the 19 attempts in the interrupted block. All surviving journals passed, and 15 saved native proofs matched. These games remain unresolved because the block never signed its results.

| Reason for an unresolved game | Count |
| --- | ---: |
| Scheduled but never started | 2,741 |
| Cleanup reached its move limit | 25 |
| Receipt present when its block was interrupted | 15 |
| Pass audit returned no usable result | 10 |
| Pass audit returned invalid or stale analysis | 4 |
| Started without a final receipt | 4 |
| Cleanup outcomes disagreed | 4 |
| Pass audit disagreed with the native phase | 2 |
| Repeated position | 2 |

## Delivery accounting

| Scope | Measured CPU seconds | GPU reservation seconds | Elapsed seconds from allowance start |
| --- | ---: | ---: | ---: |
| Original production service | 110104.896694 | 29117.415377 | — |
| Through native verification and prepublication checks | 115356.755234 | 29205.679828 | 36148.407680 |
| Through delivery checks | 115357.994585 | 29205.679828 | 36168.882493 |

The delivery snapshot at 2026-12-07T05:37:48.882508+00:00 adds 1.239351 CPU seconds after the prepublication snapshot. GPU time measures reservation. CPU includes the original service, measured preparation and all bounded auxiliary operations, including failed checks. Routine edits, short inspections and remote review have separate, unmetered CPU scope.

[Prepublication snapshot](../runs/e4-joint-calibration-2026-12-06/publication/costs-before-publication-v1.json) · [Delivery snapshot](../runs/e4-joint-calibration-2026-12-06/publication/costs-delivery-v1.json) · [Reproducibility manifest](../manifests/e4_joint_calibration_v1.json) · [Independent count reconciliation](../runs/e4-joint-calibration-2026-12-06/terminal-diagnosis-v1.json)

## Reproduction

Production used commit `b828951514599b11496f89e60bb6d7c270149dfd` and the frozen step-250008 checkpoint. The checkpoint manifest SHA256 is `dfab61038b903c5803f9750a1993a133628977ee6ef3f411ee57b5ef568709b1`. Both panels used the same RTX 3090 with FP32 inference. The native replay used four physical CPU cores.

[Frozen inputs and recipe probabilities](../manifests/e4_joint_calibration_inputs_v1.json) · [Source training and validation curves](../runs/e4-joint-calibration-2026-12-06/publication/review-v1/review-v1.html#learning-review)

The native reconstruction is implemented in `tools/finish_kyu_joint.py`. The publisher in `tools/review_kyu_joint.py` rebuilds the descriptive comparison from the signed chronological prefix and exports the chart, cells and methods. Both use the same frozen input SHA256 and the original game records.
