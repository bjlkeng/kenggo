# Confirming the 12k search rule on the scratch model

**Keep the current 12k rule.**

Using search on 10% of 12k moves brought both scores closer to target. The new 12k setting left too little separation from 11k. The five-point tolerance required 11k to score at least 52.39%. Even counting all 8 unresolved games in this comparison as 11k wins, 11k scored 51.58%, short by 0.81 percentage points.

The [earlier study](e4_fine_search_2026-12-15.md) tested eight changes together. Its 12k results prompted this follow-up. Only fresh games count here. Both rules sample a policy move 15% of the time. The current rule takes the top move the other 85%. The alternative takes the top move 75% of the time and compares the five leading candidates by search 10% of the time. The 11k rule stays at 12% sampling, 82.4% top move and 5.6% search.

## Scores

The first score is for KengGo 12k against raw KataGo Human SL from an empty board. The second is for KengGo 11k against 12k after eight moves at komi 6.5. Lower absolute error means closer to target. Each rule plays the same 600 color pairs in each matchup.

| Matchup | Target | 12k rule | W/L/D/U | Score | 95% interval | Error in points |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 12k vs Human SL | 50.00% | Current | 424/773/0/3 | 35.33% to 35.58% | 32.50% to 38.42% | 14.42 to 14.67 |
| 12k vs Human SL | 50.00% | 10% search | 577/621/0/2 | 48.08% to 48.25% | 45.25% to 51.17% | 1.75 to 1.92 |
| 11k vs 12k | 57.39% | Current | 846/347/0/7 | 70.50% to 71.08% | 67.92% to 73.58% | 13.11 to 13.69 |
| 11k vs 12k | 57.39% | 10% search | 611/581/0/8 | 50.92% to 51.58% | 48.17% to 54.33% | 5.81 to 6.48 |

W/L/D/U gives wins, losses, draws and unresolved games. A win scores one point and a draw scores half. The score range counts unresolved games first as losses and then as wins. The wider interval also includes sampling uncertainty.

| Matchup | Score change in points | Error reduction in points | Paired 95% interval for reduction |
| --- | ---: | ---: | ---: |
| 12k vs Human SL | 12.50 to 12.92 | 12.50 to 12.92 | 8.50 to 16.25 |
| 11k vs 12k | -20.17 to -18.92 | 6.63 to 7.88 | 2.55 to 11.88 |

Positive error reduction favors search. The [plan](../plan/e4_12k_confirmation_v1.md) requires a positive lower limit in both matchups. Each comparison uses a one-sided 2.5% tail. The 20,000 draws keep whole color pairs, both rules and both matchups together and resample each development cohort separately. The five-point tolerance applies to observed ranges only. It does not prove equivalence.

Of 4,800 slots, 4,800 were attempted, 4,800 verified and 20 unresolved. The unresolved total includes 0 unplayed slots and 0 conflicting replays. All slots stay in the denominator. Cleanup reached its move limit in 9 games. The cleanup checks disagreed on the winner in 11 games.

This result applies to the engine settings and one scratch checkpoint trained for 93,756 updates on 18,213 KGS games. No further training or deployment occurred. The study measures neither human rank nor move prediction.

## Compute and evidence

Six workers shared logical CPUs 0–5. The FP32 match service reserved one RTX 3090 for 21504.641486 seconds including waits. It used 115960.756832 CPU seconds. The CPU queue used 8312.143192 CPU seconds over 22944.722721 elapsed seconds. Its wait overlaps play. Its CPU total already includes final replay and publication.

Validation used 337.469922 CPU seconds and the other measured preparation and checks used 67.619712. Total measured CPU time was 124677.989658 seconds. This includes failed attempts and excludes earlier experiments, interactive monitoring, remote review, final packaging and delivery.

[Matchup CSV](e4_12k_confirmation_matchups_v1.csv) · [Fixed inputs](../manifests/e4_12k_confirmation_inputs_v1.json) · [Results manifest](../manifests/e4_12k_confirmation_v1.json)

Local evidence includes the [review and learning curves](../runs/e4-12k-confirmation-2026-12-17/publication-v1/review.html), [score chart](../runs/e4-12k-confirmation-2026-12-17/publication-v1/matched-scores.html) and [game records](../runs/e4-12k-confirmation-2026-12-17/publication-v1/games.csv).
