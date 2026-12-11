# Joint calibration against Human SL and adjacent KengGo ranks

## Confirmation decision for KengGo

Light direct search had the smallest observed error on its worse panel in the fresh games. It was 18.2 percentage points from target, compared with 31.5 for the previous per-rank rules and 44.8 for raw sampling. Each rank or edge had equal weight within its panel. All unresolved games counted at the endpoint farther from target.

Against same-rank Human SL, light direct search and the previous rules both averaged 16.7 points of error. On adjacent KengGo ranks, light direct search averaged 18.2, between raw sampling (8.5) and the previous rules (31.5). Its adjacent error exceeded raw sampling by 9.7 points. The preregistered tolerance was five points.

Keep light direct search as the candidate for a larger independent comparison. Four fresh color pairs per matchup leave the study below the eight-pair minimum for adopting a replacement or declaring harm. The four pairs came from two development cohorts. At least 20 pairs would also clear the plan’s low-precision range. Keep the rule fixed when testing it on new openings and seeds.

At 12k, the candidate draws the top policy move 85% of the time and samples the policy otherwise. At 7k, it takes the top move 72% of the time and scores the top five legal moves otherwise. At 1k, it takes the top move 30% of the time and scores the top eight otherwise. Direct search evaluates the board once after each candidate and picks the highest estimated lead.

### Light direct search on each fresh matchup

The first score is KengGo’s against same-rank Human SL. The second is the stronger KengGo setting’s against the next weaker one, starting after an eight-move opening. Counts are wins/losses/draws/unresolved. Score ranges assign unresolved games zero or one point. The per-matchup CSV also gives the 95% sampling intervals and unresolved reasons.

| KengGo rank | Same-rank W/L/D/U | Score vs Human SL | Weaker KengGo rank | Adjacent W/L/D/U | Stronger score | Adjacent target |
| --- | --- | --- | --- | --- | --- | --- |
| 12k | 5/3/0/0 | 62.5% | — | — | — | — |
| 11k | 3/5/0/0 | 37.5% | 12k | 5/2/0/1 | 62.5%–75% | 57.4% |
| 10k | 4/4/0/0 | 50% | 11k | 6/2/0/0 | 75% | 57.7% |
| 9k | 5/3/0/0 | 62.5% | 10k | 6/1/0/1 | 75%–87.5% | 58.1% |
| 8k | 6/2/0/0 | 75% | 9k | 7/0/0/1 | 87.5%–100% | 58.5% |
| 7k | 7/1/0/0 | 87.5% | 8k | 5/2/0/1 | 62.5%–75% | 58.9% |
| 6k | 5/3/0/0 | 62.5% | 7k | 5/3/0/0 | 62.5% | 59.4% |
| 5k | 5/3/0/0 | 62.5% | 6k | 3/5/0/0 | 37.5% | 59.9% |
| 4k | 7/1/0/0 | 87.5% | 5k | 6/2/0/0 | 75% | 60.5% |
| 3k | 3/5/0/0 | 37.5% | 4k | 6/2/0/0 | 75% | 61.1% |
| 2k | 4/4/0/0 | 50% | 3k | 4/4/0/0 | 50% | 61.8% |
| 1k | 2/6/0/0 | 25% | 2k | 4/4/0/0 | 50% | 62.7% |

At 7k and 4k, KengGo won seven of eight against Human SL. At 1k it won two of eight. The 2k setting against 3k and the 1k setting against 2k each split 4–4. Both 95% opening-pair intervals span 25–75%, including their design targets of 61.8% and 62.7%. The 5k setting won three of eight against 6k. These matchups deserve extra precision before changing rank-specific weights.

Of the 552 fresh games, 19 exhausted the cleanup move budget and 3 had incomplete pass checks. All 22 counted as unresolved in their scheduled matchups.

Keep Light direct search provisional. Its fresh comparison missed the required coverage, opening count or cohort count.

## Games across the three runs

The December 6 service attempted 1,675 screening games before its GPU error. On December 7 the service attempted 135 before the owner stopped it. Of these December 7 attempts, 58 had unsigned receipts and 4 lacked a final receipt. Both groups remain unresolved. The December 10 service attempted 2,606 of the 2,606 remaining screening slots. All 4,416 admitted screening slots enter the analysis. The 8 original technical probes appear separately.

The owner approved a new allowance from 2026-12-10T21:37:00Z through 2026-12-12T21:37:00Z. The cutoff for games was 2026-12-12T15:37:00Z. The last six hours were reserved for verification and review. The owner had seen four complete screening pairs from the December 6 run. Both comparisons kept the original rules, openings and seeds.

Screening selected Light direct search. Its Human SL loss was 11.8 percentage points, its adjacent self-play loss was 8.0, and its worse-family loss was 11.8. Confirmation sizing used 110.06 elapsed screening hours, including the owner’s pause, the retained methods’ worker time and the frozen 1.30 safety factor. At that point 29.34 hours remained for games. The grid allowed 4 fresh pairs per cell. Independent confirmation admitted 552 games on fresh openings and seeds. 552 were attempted and 549 verified. The December 10 service recorded schedule_finished.

| Games | Scheduled | Attempted | Final receipts | Verified | W/L/D/U | As Black | As White |
| --- | --- | --- | --- | --- | --- | --- | --- |
| December 6 technical probes | 8 | 8 | 8 | 8 | 6/2/0/0 | 4/0/0/0 | 2/2/0/0 |
| December 6 screening | 1675 | 1675 | 1671 | 1640 | 800/809/0/66 | 390/407/0/38 | 410/402/0/28 |
| December 7 screening | 135 | 135 | 131 | 73 | 35/37/0/63 | 21/16/0/33 | 14/21/0/30 |
| December 10 screening | 2606 | 2606 | 2606 | 2594 | 1287/1261/0/58 | 651/625/0/27 | 636/636/0/31 |
| December 10 fresh confirmation | 552 | 552 | 552 | 549 | 256/274/0/22 | 124/140/0/12 | 132/134/0/10 |

## Fresh confirmation at the strongest settings

Light direct search recorded 56/40/0/0 W/L/D/U against Human SL and 57/27/0/4 in adjacent self-play. 0 of 12 Human SL rank intervals lay within 40–60%. 1 of 11 adjacent intervals lay above even and 0 below even.

Previous per-rank rules recorded 39/56/0/1 W/L/D/U against Human SL and 51/33/0/4 in adjacent self-play. 0 of 12 Human SL rank intervals lay within 40–60%. 2 of 11 adjacent intervals lay above even and 1 below even.

Raw sampling recorded 5/80/0/11 W/L/D/U against Human SL and 48/38/0/2 in adjacent self-play. 0 of 12 Human SL rank intervals lay within 40–60%. 0 of 11 adjacent intervals lay above even and 0 below even.

| Move rule | Comparison | Matchup | W/L/D/U | Score range | Pointwise 95% | Target | Readout |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Light direct search | Same-rank Human SL | 3k | 3/5/0/0 | 37.5% | 25.0% to 50.0% | 50.0% | 40–60% comparison inconclusive |
| Light direct search | Same-rank Human SL | 2k | 4/4/0/0 | 50.0% | 0.0% to 100.0% | 50.0% | 40–60% comparison inconclusive |
| Light direct search | Same-rank Human SL | 1k | 2/6/0/0 | 25.0% | 0.0% to 50.0% | 50.0% | 40–60% comparison inconclusive |
| Light direct search | Adjacent self-play | 2k vs 3k | 4/4/0/0 | 50.0% | 25.0% to 75.0% | 61.8% | Pointwise interval includes even |
| Light direct search | Adjacent self-play | 1k vs 2k | 4/4/0/0 | 50.0% | 25.0% to 75.0% | 62.7% | Pointwise interval includes even |
| Previous per-rank rules | Same-rank Human SL | 3k | 3/5/0/0 | 37.5% | 25.0% to 50.0% | 50.0% | 40–60% comparison inconclusive |
| Previous per-rank rules | Same-rank Human SL | 2k | 2/6/0/0 | 25.0% | 0.0% to 50.0% | 50.0% | 40–60% comparison inconclusive |
| Previous per-rank rules | Same-rank Human SL | 1k | 4/4/0/0 | 50.0% | 25.0% to 75.0% | 50.0% | 40–60% comparison inconclusive |
| Previous per-rank rules | Adjacent self-play | 2k vs 3k | 4/4/0/0 | 50.0% | 25.0% to 75.0% | 61.8% | Pointwise interval includes even |
| Previous per-rank rules | Adjacent self-play | 1k vs 2k | 5/3/0/0 | 62.5% | 50.0% to 75.0% | 62.7% | Pointwise interval includes even |
| Raw sampling | Same-rank Human SL | 3k | 0/6/0/2 | 0.0% to 25.0% | 0.0% to 92.9% | 50.0% | 40–60% comparison inconclusive |
| Raw sampling | Same-rank Human SL | 2k | 0/5/0/3 | 0.0% to 37.5% | 0.0% to 75.0% | 50.0% | 40–60% comparison inconclusive |
| Raw sampling | Same-rank Human SL | 1k | 0/4/0/4 | 0.0% to 50.0% | 0.0% to 100.0% | 50.0% | 40–60% comparison inconclusive |
| Raw sampling | Adjacent self-play | 2k vs 3k | 3/4/0/1 | 37.5% to 50.0% | 0.0% to 75.0% | 61.8% | Pointwise interval includes even |
| Raw sampling | Adjacent self-play | 1k vs 2k | 5/2/0/1 | 62.5% to 75.0% | 50.0% to 100.0% | 62.7% | Pointwise interval includes even |

## Measured resources

Each period includes its recorded preparation, checks and failed jobs. The December 7 stopped ledger already includes December 6. The December 10 row counts only new work.

| Period | CPU seconds | GPU reservation seconds |
| --- | --- | --- |
| December 6 | 115,357.994585 | 29,205.679828 |
| December 7 | 9,108.850531 | 2,436.759530 |
| December 10 | 207,656.215158 | 52,436.544765 |
| All runs | 332,123.060274 | 84,078.984123 |

## Source and original receipts

Frozen game engine b828951514599b11496f89e60bb6d7c270149dfd. December 7 controller ba7a6dff22cf2ed9fc1ced3759f25ccb64e0fb2e. December 10 controller 32ea101271e779386c6e81c39ab39210b866bc85. Game service identifiers in order were af56fe68a3b14e8d998ac1e1e6385e69, 26662d7e150b475cb2d36adf3c30912a and 5847db219c4a455c908345ae92e7bc34.

[Every scheduled game and receipt](../runs/e4-joint-calibration-2026-12-10-resume/publication/review-v3/games-v3.csv) · [Original summary](../runs/e4-joint-calibration-2026-12-06/publication/summary-v1.json) · [Original review](../runs/e4-joint-calibration-2026-12-06/publication/review-v1/review-v1.html) · [Combined summary](../runs/e4-joint-calibration-2026-12-10-resume/publication/summary-v3.json) · [Combined cost receipts](../runs/e4-joint-calibration-2026-12-10-resume/publication/costs-before-publication-v3.json) · [December 6 service receipt](../runs/e4-joint-calibration-2026-12-06/accounting/service-af56fe68a3b14e8d998ac1e1e6385e69.json) · [December 7 stop](../runs/e4-joint-calibration-2026-12-07-continuation/owner-stop-before-20261207T183652564059Z.json) · [December 7 service receipt](../runs/e4-joint-calibration-2026-12-07-continuation/accounting/service-26662d7e150b475cb2d36adf3c30912a.json) · [December 7 stopped cost ledger](../runs/e4-joint-calibration-2026-12-07-continuation/owner-stop-costs-v1.json) · [December 10 allowance](../runs/e4-joint-calibration-2026-12-10-resume/window.json) · [Remaining schedule](../runs/e4-joint-calibration-2026-12-10-resume/remainder.json) · [December 10 launch request](../runs/e4-joint-calibration-2026-12-10-resume/launch-request.json) · [December 10 service receipt](../runs/e4-joint-calibration-2026-12-10-resume/accounting/service-5847db219c4a455c908345ae92e7bc34.json) · [Selection](../runs/e4-joint-calibration-2026-12-10-resume/selection.json) · [Confirmation budget](../runs/e4-joint-calibration-2026-12-10-resume/confirmation-budget.json) · [Production stop](../runs/e4-joint-calibration-2026-12-10-resume/production-stop.json)

Same-rank Human SL had its largest observed gaps at 7k scored 87.5% (target 50.0%), 4k scored 87.5% (target 50.0%), 8k scored 75.0% (target 50.0%). Adjacent self-play had its largest observed gaps at 8k vs 9k scored 87.5% to 100.0% (target 58.5%), 9k vs 10k scored 75.0% to 87.5% (target 58.1%), 5k vs 6k scored 37.5% (target 59.9%).

KengGo received its own rank and missing clocks. Each same-rank game began on the empty board against the frozen KataGo Human SL policy at temperature one with its historical KGS context. For each adjacent matchup both KengGo players used the same move-rule ladder at their own ranks. Eight supplied development moves preceded play. The stronger setting’s score from move nine measures internal ordering on these openings. Neither panel establishes a human rank.

## Scheduled results

W/L/D/U counts wins, losses, draws and unresolved games from KengGo’s side against Human SL and from the stronger setting’s side in self-play. A draw earns half a point. Missing games and unverified results are unresolved. The reported score range awards all unresolved games first zero, then one. The loss is the farther end’s absolute distance to the target, averaged equally across the 12 Human SL ranks or the 11 adjacent matchups. The joint loss is the larger family loss.

| Stage | Pairs per cell | Rules | Games | W/L/D/U | Verified |
| --- | --- | --- | --- | --- | --- |
| Fresh confirmation | 4 | 3 | 552 | 256/274/0/22 | 549/552 |
| Screening | 12 | 8 | 4416 | 2122/2107/0/187 | 4307/4416 |

| Stage | Move rule | Same-rank loss (95%) | Adjacent loss (95%) | Worse family (95%) | Quality checks |
| --- | --- | --- | --- | --- | --- |
| Fresh confirmation | Light direct search | 16.7 pp (16.7–25.0) | 18.2 pp (11.7–25.6) | 18.2 pp (16.7–25.6) | Passed |
| Fresh confirmation | Previous per-rank rules | 16.7 pp (15.6–27.1) | 31.5 pp (27.0–39.3) | 31.5 pp (27.0–39.3) | Passed |
| Fresh confirmation | Raw sampling | 44.8 pp (27.1–50.0) | 8.5 pp (6.3–26.4) | 44.8 pp (27.1–50.0) | sl: at most half resolved in a cell |
| Screening | Common three-simulation search | 25.0 pp (18.8–29.9) | 12.9 pp (6.9–19.2) | 25.0 pp (18.8–29.9) | Passed |
| Screening | Light direct search | 11.8 pp (5.6–19.1) | 8.0 pp (5.0–15.2) | 11.8 pp (6.6–19.1) | Passed |
| Screening | Strong direct search | 31.3 pp (24.7–35.4) | 13.8 pp (9.4–21.8) | 31.3 pp (24.7–35.4) | Passed |
| Screening | Gentle mixture | 21.2 pp (13.5–26.7) | 10.5 pp (6.0–19.0) | 21.2 pp (13.5–26.7) | Passed |
| Screening | Graduated mixture | 16.3 pp (10.8–24.0) | 9.4 pp (4.8–17.0) | 16.3 pp (11.1–24.0) | Passed |
| Screening | Top move | 22.9 pp (16.3–28.1) | 10.6 pp (4.9–18.5) | 22.9 pp (16.3–28.1) | Passed |
| Screening | Previous per-rank rules | 16.0 pp (11.5–22.9) | 28.9 pp (21.3–32.8) | 28.9 pp (21.3–32.8) | Passed |
| Screening | Raw sampling | 41.3 pp (22.9–43.1) | 12.9 pp (8.5–20.1) | 41.3 pp (22.9–43.1) | sl: more than 5% unverified |

## Paired change on fresh games

Negative changes bring a rule closer to the design target. One percentage point of loss equals 0.01 on the 0–1 score scale.

| Rule | Compared with | Objective | Observed change | Unresolved range | Paired 95% | Harm lower bound | Adoption upper bound |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Light direct search | Raw sampling | Worse family | -26.6 pp | -28.1 pp to -15.1 pp | -29.2 pp to -2.1 pp | -29.2 pp | -2.1 pp |
| Light direct search | Raw sampling | Adjacent self-play | +9.7 pp | +5.1 pp to +11.9 pp | -8.8 pp to +11.9 pp | -8.8 pp | +11.9 pp |
| Light direct search | Raw sampling | Same-rank Human SL | -28.1 pp | -28.1 pp to -16.7 pp | -33.3 pp to -2.1 pp | -33.3 pp | -2.1 pp |
| Light direct search | Previous per-rank rules | Worse family | -13.3 pp | -14.9 pp to -8.8 pp | -16.9 pp to -4.4 pp | -16.9 pp | -4.4 pp |
| Light direct search | Previous per-rank rules | Adjacent self-play | -13.3 pp | -17.9 pp to -8.8 pp | -21.0 pp to -4.4 pp | -21.0 pp | -4.4 pp |
| Light direct search | Previous per-rank rules | Same-rank Human SL | +0.0 pp | +0.0 pp to +1.0 pp | -6.2 pp to +5.2 pp | -6.2 pp | +5.2 pp |
| Previous per-rank rules | Raw sampling | Worse family | -13.3 pp | -17.8 pp to -1.8 pp | -20.1 pp to +6.0 pp | Descriptive | Descriptive |
| Previous per-rank rules | Raw sampling | Adjacent self-play | +23.0 pp | +18.4 pp to +25.2 pp | +3.6 pp to +25.2 pp | Descriptive | Descriptive |
| Previous per-rank rules | Raw sampling | Same-rank Human SL | -28.1 pp | -29.2 pp to -16.7 pp | -29.2 pp to -4.2 pp | Descriptive | Descriptive |

A supported compromise requires at least eight fresh pairs per cell and both cohorts. The worse-family loss must improve by at least three percentage points against each control, with both simultaneous upper bounds below zero. Each family’s upper bound for regression must also be at most five points against each control. Strict dominance requires negative upper bounds on all four family comparisons. Each family must have at most 5% unverified and 20% unresolved, with over half of each cell resolved and at least two pairs per cell. A separate set of six adjusted lower bounds checks for harm. A joint loss increase of at least three points with its lower bound above zero, or a family lower bound above five points, is adverse against that control.

Each stage resampled whole color pairs within the two cohorts 20,000 times. The same sampled blocks were used across rules, ranks and both families. A constant per-cell endpoint uses a bounded-mean interval. A constant loss endpoint uses its conservative logical bound. Intervals for individual matchups are pointwise. The six primary one-sided upper bounds use a Bonferroni error allowance of 0.05/6.

## Verification and costs

Including the technical probe, 4,976 of 4,976 scheduled games were attempted, 4,968 had a final receipt and 4,864 were verified. The tables and method selection exclude the technical probe.

At 2026-12-11T13:21:04.980212+00:00, the study had used 92.256 measured CPU-hours, 23.355 GPU reservation-hours and 15.735 elapsed hours. The stopped December 7 ledger includes the original December 6 ledger. The December 10 window adds whole-service CPU time and GPU reservation time for production and all auxiliary work, including failed operations. The upper bound for unmetered CPU adds the prior bound and up to eight logical CPUs during the new allowance minus metered CPU.

[Complete review and learning curves](../runs/e4-joint-calibration-2026-12-10-resume/publication/review-v3/review-v3.html) · [Per-matchup counts and intervals](../runs/e4-joint-calibration-2026-12-10-resume/publication/review-v3/cells-v3.csv) · [All method losses](../runs/e4-joint-calibration-2026-12-10-resume/publication/review-v3/methods-v3.csv) · [Paired changes](../runs/e4-joint-calibration-2026-12-10-resume/publication/review-v3/comparisons-v3.csv)

## Delivery accounting

The first row covers all three runs through native verification and checks before export. The second also covers producing the review, its Chromium checks and the output verification. The December 7 subtotal already includes December 6.

| Snapshot | All runs, metered CPU s | All runs, GPU reservation s | December 10 window, CPU s | December 10 window, GPU reservation s | Elapsed s since December 10 approval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before publication | 332123.060274 | 84078.984123 | 207656.215158 | 52436.544765 | 56644.980182 |
| Delivery | 332448.033975 | 84078.984123 | 207981.188859 | 52436.544765 | 58017.398414 |

At 2026-12-11T13:43:57.398447+00:00, publication and its checks had added 324.973701 metered CPU seconds and 0.000000 GPU reservation seconds. The December 10 game service accounted for 200148.702859 CPU seconds and 52423.818061 GPU reservation seconds. GPU time measures time reserved on the RTX 3090. Routine local commands outside measured services have only a conservative CPU bound. Remote review compute is outside the ledger.

The first export loaded the older review helper from the frozen game checkout and stopped before writing a report. The exporter now loads its own helper. The delivery ledger includes the failed export, the regression checks and the repeated full native test suite.

[Before publication](../runs/e4-joint-calibration-2026-12-10-resume/publication/costs-before-publication-v3.json) · [Delivery ledger](../runs/e4-joint-calibration-2026-12-10-resume/publication/costs-delivery-v3.json) · [Independent paired comparison check](../runs/e4-joint-calibration-2026-12-10-resume/operations/resume-final-confirm-reference-check-v1/confirmation-checked.json)
