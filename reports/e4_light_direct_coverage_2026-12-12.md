# Training coverage at the two light-direct calibration misses

The 8k result gives little reason to prioritize more 8k games. The 6k–7k result points to a specific gap. Both ranks had ample representation relative to the other ten, but only six human training games paired them under the evaluation's 6.5 komi. Game conditions, the move rule and uncertainty in the evaluation all matter before deciding what to collect.

## The two flagged matchups

Each matchup had 100 fresh games in 50 color-reversed pairs. Both panels used Japanese rules and gave White 6.5 points for moving second. Same-rank games against raw KataGo Human SL began on an empty board. Adjacent KengGo games began after eight fixed opening moves. The adjacent target comes from the EGF rating formula. These are engine benchmarks. [Original match results](e4_light_direct_100_2026-12-11.md)

| Scored player and opponent | Target | Wins / losses / draws / unresolved | Observed score | Original 95% interval | Interval accounting for 23 comparisons |
| --- | ---: | ---: | ---: | ---: | ---: |
| KengGo 8k vs Human SL 8k | 50.0% | 60 / 40 / 0 / 0 | 60% | 51–69% | 46–73% |
| KengGo 6k vs KengGo 7k | 59.35% | 70 / 27 / 0 / 3 | 70–73% | 61–82% | 55–86% |

The original intervals excluded their targets by 1.0 and 1.65 percentage points at the nearest endpoint. I repeated the original 20,000 paired resamples, sampling whole color pairs within each of the two opening cohorts. The last column uses Bonferroni-adjusted tails across all 23 matchups as an exploratory sensitivity check. All 23 adjusted intervals include their targets. The three unresolved games stay in the denominator at both extremes. [Matchup data](e4_light_direct_100_matchups_v1.csv) · [Reconstructed intervals](../manifests/e4_light_direct_coverage_v1.json)

## Human games behind the checkpoint

Checkpoint 250008 inherited weights from earlier training with both players’ ranks. Its target-rank-only fit used 3,999,997 eligible moves from 18,126 KGS games. The table counts a game once per recorded mover rank, even if both players shared that rank. A two-rank game contributes to both rank rows. Accounts are distinct mover account groups within each rank. Moves include the roughly 10% of training examples whose mover-rank input was masked. Exact pair counts describe the opponents in the original records. The evaluated network takes only the mover's rank and learns from moves played against many opponents. [Checkpoint and training history](e2_own_rank_2026-12-02.md)

| Mover rank | All training games | Eligible mover moves | Mover accounts | Games at 6.5 komi | Same-rank games at 6.5 | Games vs next weaker rank at 6.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12k | 1,332 | 190,220 | 141 | 445 | 408 | — |
| 11k | 1,048 | 130,640 | 155 | 202 | 161 | 7 |
| 10k | 1,354 | 194,159 | 173 | 378 | 347 | 7 |
| 9k | 1,902 | 268,849 | 228 | 500 | 422 | 6 |
| 8k | 2,426 | 346,933 | 304 | 566 | 520 | 22 |
| 7k | 2,950 | 420,923 | 332 | 799 | 764 | 12 |
| 6k | 3,103 | 429,555 | 458 | 864 | 789 | 6 |
| 5k | 2,882 | 422,756 | 439 | 894 | 858 | 21 |
| 4k | 1,397 | 197,479 | 376 | 387 | 374 | 4 |
| 3k | 1,810 | 249,326 | 434 | 510 | 506 | 1 |
| 2k | 2,951 | 399,315 | 478 | 759 | 752 | 2 |
| 1k | 2,944 | 407,960 | 451 | 915 | 910 | 1 |

**8k against Human SL.** Of 566 fitting games with an 8k mover at 6.5 komi, 520 paired two 8k humans. Overall, 8k ranked sixth of the 12 by training games. For comparison, 11k had the fewest games (1,048) and scored 51–52% against its Human SL opponent. On the checkpoint's reused 6.5-komi development sample from unseen accounts, the network's top move matched the human move 51.5% at 8k, 51.2% at 7k and 51.9% at 6k. Those estimates cover only 10, 11 and 10 games respectively. They measure move prediction. Human game records also cannot tell us directly how often KengGo should beat Human SL. [Saved move-prediction report](e2_own_rank_2026-12-02.md)

**6k against 7k.** By training games, 6k ranked first and 7k third. In their six direct games at 6.5 komi, the 6k human played Black once and White five times, with three wins, two losses and one unavailable result across colors. At 0.5 komi they met 1,027 times, but 6k played White in 1,023. The engine evaluation reversed colors evenly and 6k won 35 games with each color. Across the two original development splits, there was just one additional 6.5-komi human 6k–7k game. Direct coverage was thin throughout the ladder, from one to 22 games per adjacent pair. For example, 9k–10k also had six, and 9k scored 61–63% against a 58.1% target in the engine evaluation. [Fitting and development counts](../manifests/e4_light_direct_coverage_v1.json)

## What would distinguish the explanations

The move rule can change the score with the weights held fixed. At 7k, light direct scores five candidate moves on 28% of turns. At 6k, it scores five on 23.3% and eight on another 11.7%. In an earlier test on the same checkpoint and 32 matched opening pairs, switching both players from raw sampling to the earlier rank-specific search rules raised the 6k score against 7k by 25.0–37.5 percentage points. That experiment used different rules from light direct. At 8k, an earlier small held-out comparison gave raw sampling one win in eight against Human SL and light direct six wins in eight. [Earlier paired self-play comparison](e4_cross_rank_selfplay_2026-12-06.md) · [Earlier joint matchup data](../runs/e4-joint-calibration-2026-12-10-resume/publication/review-v3/cells-v3.csv)

1. **Test the move rule first.** Keep the checkpoint fixed. At 6k–7k compare the current rule with identical search settings for both ranks on fresh matched starts, colors and seeds. At 8k compare light direct, the top move and raw sampling against the same Human SL profile on matched game pairs. Declare both target comparisons before playing.
2. **If the gap persists, test targeted data.** Prioritize independent 6.5-komi human 6k–7k games with the stronger player represented in both colors and across accounts. Check unused eligible local holdings first. Compare adding those games with adding the same number of eligible moves from other games, keeping the starting weights, update budget, evaluations and move rule fixed. Keep evaluation games and accounts separate. A reproducible improvement on fresh matches would support the data hypothesis directly.

This analysis used saved games and predictions. Only the training and two named development splits contributed human records. The counts describe the checkpoint's fitting data and those splits. Reproduce the aggregate evidence from the repository root with `taskset -c 0-3,6-9 .venv/bin/python tools/light_direct_coverage.py`. [Analysis source](../tools/light_direct_coverage.py) · [Input hashes and results](../manifests/e4_light_direct_coverage_v1.json)
