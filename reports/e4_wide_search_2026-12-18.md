# Calibrating sampling and search on the scratch model

**Keep the inherited move rules for this checkpoint.**

The proposed rules brought 16 of 23 matchups within five percentage points of target, up from 12. Most of the gain came against KataGo Human SL. The gaps between adjacent KengGo settings still drove the overall error. The paired 95% interval allows anything from a 2.43-point increase to a 3.58-point decrease in overall error.

The biggest improvement was at 12k. Its score against Human SL moved from 33.50–34.00% to 50.75–51.50%, close to the 50% target. With both 11k and 12k changed, 11k scored 58.50–59.00% against 12k, close to the 57.39% target. At the next step, 10k scored 65.50–65.75% against 11k, above the 57.72% target. The largest remaining gap was at 6k, which scored 71.75–74.00% against 7k with a target of 59.35%. These comparisons describe the two complete sets of rules. They do not isolate the effect of a single setting.

We varied how often KengGo samples a move from the model or searches a short list of moves. The model was fixed after 93,756 updates on 18,213 KGS games. This study made no training updates. It measures match scores for one model and these engine settings. It cannot establish human rank or changes in move prediction.

Before confirmation we locked in new rules for 12k, 11k, 10k, 7k, 6k, 4k, 2k, 1k. Of 18,400 scheduled confirmation games, 14,400 involved a changed rule across 18 matchups.

The simultaneous lower bound on joint improvement did not exceed zero.

## How we chose the challenger

A ladder assigns one rule to each label from 12k to 1k. We crossed three sampling rates with three search rates at every label. At 12k we tested 10%, 15% and 20% sampling with 0%, 8% and 10% search. The remaining turns used the top legal move. The [protocol](../plan/e4_wide_search_v1.md) specifies each change and the rules for selecting a full ladder.

We screened 999 combinations and used nearby labels to estimate how the scores respond to both controls. We then compared two alternatives per label with the inherited rule across 135 combinations. The second fit pooled the two stages. Independent confirmation used new games. We reserved 250 distinct eight-move openings from exposed development games, half from the general population sample and half from the unseen-account sample. Human SL games began on an empty board.

| Stage | Planned | Admitted | Attempted | Verified | Wins | Losses | Draws | Unresolved | Replay conflicts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Screen | 19,980 | 19,980 | 19,980 | 19,968 | 12,085 | 7,550 | 0 | 345 | 0 |
| Refine | 10,800 | 10,800 | 10,800 | 10,798 | 6,291 | 4,350 | 0 | 159 | 0 |
| Confirm | 18,400 | 18,400 | 18,400 | 18,377 | 10,202 | 7,982 | 0 | 216 | 0 |

Play ended with `schedule_finished`. All admitted games count. Missing results and replay disagreements stay unresolved. The model scores against raw KataGo Human SL in one panel. In the other, the stronger label scores against the adjacent weaker label.

Screening had 282,429,536,481 feasible ladders. The best fitted error was 3.56 percentage points. These estimates guided selection only.

Refinement had 531,441 feasible ladders. The best fitted error was 3.72 percentage points. These estimates guided selection only.

## Confirmation

The same-label target is 50%. The target for each neighboring pair follows the EGF formula in the protocol. We average absolute errors equally within each panel. The larger panel mean is the overall error. Lower errors are better. Ranges keep unresolved games as possible wins or losses. Positive improvement favors the locked rules.

Each matchup scheduled 200 pairs per ladder with colors reversed, sharing starts and player seeds across ladders. We drew 20,000 samples of whole pairs within the two opening cohorts, using the same draws across all matchups. The last column gives a paired 95% interval. Read the errors and differences as percentage points of score.

| Mean target error | Inherited | Locked | Paired improvement, 95% |
| --- | ---: | ---: | ---: |
| Same-rank Human SL | 4.12%–4.69% | 2.06%–2.77% | -0.15%–3.75% |
| Adjacent settings | 4.46%–6.06% | 3.92%–5.58% | -2.83%–3.60% |
| Worse of the two panel means | 4.46%–6.06% | 3.92%–5.58% | -2.43%–3.58% |

### Which matchups were close to target?

We count a matchup only if the full observed score range lies within five percentage points of its target. This descriptive check does not account for sampling uncertainty or determine which rules we recommend.

- Inherited rules met that tolerance for 12 of 23 matchups. These included 7 of 12 Human SL matchups and 5 of 11 adjacent pairs.
  - 12k vs Human SL and 2k vs Human SL fell below the tolerance band.
  - 9k vs Human SL, 11k vs 12k, 9k vs 10k, 8k vs 9k, 6k vs 7k and 5k vs 6k exceeded the tolerance band.
  - 4k vs Human SL, 1k vs Human SL and 3k vs 4k crossed a boundary of the band.
- Locked rules met that tolerance for 16 of 23 matchups. These included 10 of 12 Human SL matchups and 6 of 11 adjacent pairs.
  - 9k vs Human SL, 10k vs 11k, 8k vs 9k and 6k vs 7k exceeded the tolerance band.
  - 1k vs Human SL, 4k vs 5k and 3k vs 4k crossed a boundary of the band.

We checked three limits together using a 5% error budget. The lower bound on overall improvement was -2.56 percentage points. The upper bounds on worsening were 0.25 points against Human SL and 2.96 points between adjacent settings. A change requires the first limit to exceed zero and the other two to stay at or below five points.

W/L/D/U means wins, losses, draws and unresolved games. A draw counts half. The [matchup CSV](e4_wide_search_matchups_v1.csv) gives 95% intervals, results by color and unresolved reasons.

| Matchup | Target | Inherited W/L/D/U | Locked W/L/D/U | Inherited score range | Locked score range |
| --- | ---: | --- | --- | ---: | ---: |
| 12k vs Human SL | 50.00% | 134/264/0/2 | 203/194/0/3 | 33.50%–34.00% | 50.75%–51.50% |
| 11k vs Human SL | 50.00% | 181/219/0/0 | 192/208/0/0 | 45.25%–45.25% | 48.00%–48.00% |
| 10k vs Human SL | 50.00% | 197/203/0/0 | 195/204/0/1 | 49.25%–49.25% | 48.75%–49.00% |
| 9k vs Human SL | 50.00% | 221/177/0/2 | 221/177/0/2 | 55.25%–55.75% | 55.25%–55.75% |
| 8k vs Human SL | 50.00% | 197/202/0/1 | 197/202/0/1 | 49.25%–49.50% | 49.25%–49.50% |
| 7k vs Human SL | 50.00% | 206/192/0/2 | 193/206/0/1 | 51.50%–52.00% | 48.25%–48.50% |
| 6k vs Human SL | 50.00% | 189/207/0/4 | 204/194/0/2 | 47.25%–48.25% | 51.00%–51.50% |
| 5k vs Human SL | 50.00% | 215/182/0/3 | 215/182/0/3 | 53.75%–54.50% | 53.75%–54.50% |
| 4k vs Human SL | 50.00% | 174/219/0/7 | 207/184/0/9 | 43.50%–45.25% | 51.75%–54.00% |
| 3k vs Human SL | 50.00% | 196/202/0/2 | 196/202/0/2 | 49.00%–49.50% | 49.00%–49.50% |
| 2k vs Human SL | 50.00% | 179/221/0/0 | 185/210/0/5 | 44.75%–44.75% | 46.25%–47.50% |
| 1k vs Human SL | 50.00% | 177/219/0/4 | 178/217/0/5 | 44.25%–45.25% | 44.50%–45.75% |
| 11k vs 12k | 57.39% | 270/127/0/3 | 234/164/0/2 | 67.50%–68.25% | 58.50%–59.00% |
| 10k vs 11k | 57.72% | 247/150/0/3 | 262/137/0/1 | 61.75%–62.50% | 65.50%–65.75% |
| 9k vs 10k | 58.07% | 256/142/0/2 | 232/161/0/7 | 64.00%–64.50% | 58.00%–59.75% |
| 8k vs 9k | 58.46% | 258/138/0/4 | 258/138/0/4 | 64.50%–65.50% | 64.50%–65.50% |
| 7k vs 8k | 58.88% | 251/146/0/3 | 251/145/0/4 | 62.75%–63.50% | 62.75%–63.75% |
| 6k vs 7k | 59.35% | 269/126/0/5 | 287/104/0/9 | 67.25%–68.50% | 71.75%–74.00% |
| 5k vs 6k | 59.87% | 270/122/0/8 | 239/152/0/9 | 67.50%–69.50% | 59.75%–62.00% |
| 4k vs 5k | 60.45% | 233/155/0/12 | 258/132/0/10 | 58.25%–61.25% | 64.50%–67.00% |
| 3k vs 4k | 61.11% | 250/133/0/17 | 216/175/0/9 | 62.50%–66.75% | 54.00%–56.25% |
| 2k vs 3k | 61.84% | 256/135/0/9 | 251/138/0/11 | 64.00%–66.25% | 62.75%–65.50% |
| 1k vs 2k | 62.69% | 243/142/0/15 | 259/133/0/8 | 60.75%–64.50% | 64.75%–66.75% |

## Rules by setting

Raw samples from the policy. Greedy takes the top legal move. Direct5 and direct8 search up to five or eight candidates. Percentages give the chance per turn. The [recipe CSV](e4_wide_search_recipes_v1.csv) includes every option and the shortlist.

| Setting | Inherited | Locked after refinement | Recommended |
| --- | --- | --- | --- |
| 12k | raw 15%, greedy 85% | step5 (raw 10%, greedy 80%, direct5 10%) | raw 15%, greedy 85% |
| 11k | raw 12%, greedy 82.4%, direct5 5.6% | step8 (raw 16%, greedy 74.4%, direct5 9.6%) | raw 12%, greedy 82.4%, direct5 5.6% |
| 10k | raw 9%, greedy 79.8%, direct5 11.2% | step2 (raw 9%, greedy 74.8%, direct5 16.2%) | raw 9%, greedy 79.8%, direct5 11.2% |
| 9k | raw 6%, greedy 77.2%, direct5 16.8% | incumbent (raw 6%, greedy 77.2%, direct5 16.8%) | raw 6%, greedy 77.2%, direct5 16.8% |
| 8k | raw 3%, greedy 74.6%, direct5 22.4% | incumbent (raw 3%, greedy 74.6%, direct5 22.4%) | raw 3%, greedy 74.6%, direct5 22.4% |
| 7k | greedy 72%, direct5 28% | step3 (raw 2%, greedy 70%, direct5 28%) | greedy 72%, direct5 28% |
| 6k | greedy 65%, direct5 23.3%, direct8 11.7% | step8 (raw 5%, greedy 52%, direct5 31.3%, direct8 11.7%) | greedy 65%, direct5 23.3%, direct8 11.7% |
| 5k | greedy 58%, direct5 18.7%, direct8 23.3% | incumbent (greedy 58%, direct5 18.7%, direct8 23.3%) | greedy 58%, direct5 18.7%, direct8 23.3% |
| 4k | greedy 51%, direct5 14%, direct8 35% | step8 (raw 5%, greedy 38%, direct5 22%, direct8 35%) | greedy 51%, direct5 14%, direct8 35% |
| 3k | greedy 44%, direct5 9.3%, direct8 46.7% | incumbent (greedy 44%, direct5 9.3%, direct8 46.7%) | greedy 44%, direct5 9.3%, direct8 46.7% |
| 2k | greedy 37%, direct5 4.7%, direct8 58.3% | step7 (raw 5%, greedy 22%, direct5 4.7%, direct8 68.3%) | greedy 37%, direct5 4.7%, direct8 58.3% |
| 1k | greedy 30%, direct8 70% | step4 (raw 2%, greedy 18%, direct8 80%) | greedy 30%, direct8 70% |

## Verification

All 49,180 games had signed receipts. The archive check matched 196,683 game files to their recorded hashes. The second replay agreed with the first across all three stages. Of the 720 unresolved games, 432 reached the cleanup move limit, 206 had conflicting cleanup winners, and 45 had a repeated position. Another 37 lacked a complete pass check, including 30 with uncertain no-result estimates and seven with a rules phase mismatch. These 37 remain unverified. No games were replaced.

A separate calculation reproduced both selections, all confirmation intervals and the three decision limits. All 1,191 tests passed without skips. The CPU total includes the first failed targeted test run, which exposed an incorrect opening count in a test fixture. All 34 targeted tests passed after that correction. The [frozen inputs](../manifests/e4_wide_search_inputs_v1.json) record settings and data sources. The HTML pages and the game files linked below live in the local run directory.

## Compute and evidence

Ten single-thread game workers shared CPUs 0 through 9 with the engines. One RTX 3090 handled FP32 inference. We charged 246602.684709 GPU seconds for the full match service, including waits. The capacity probe used 17.747660 more GPU seconds, for 246620.432369 in total. The match service used 2102705.402098 CPU seconds. The CPU verification queue used 125501.447377 CPU seconds, including replay and publication. Its wait overlaps game work.

The suite used 439.410774 CPU seconds, the worker probe 93.138906, and other measured preparation and checks 329.935262. The total of 2229069.334417 CPU seconds includes failed attempts. It excludes prior experiments, unmetered interactive and delegated checks, remote review, final packaging and delivery.

The local [review](../runs/e4-wide-search-2026-12-18/publication-v1/review.html) includes training and validation curves from the saved model and earlier runs on their own samples. [Scores](../runs/e4-wide-search-2026-12-18/publication-v1/matched-scores.html) · [Screening](../runs/e4-wide-search-2026-12-18/publication-v1/screen.csv) · [Refinement](../runs/e4-wide-search-2026-12-18/publication-v1/refine.csv) · [Games](../runs/e4-wide-search-2026-12-18/publication-v1/games.csv) · [Results manifest](../manifests/e4_wide_search_v1.json)
