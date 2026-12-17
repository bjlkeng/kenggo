# Finer search frequencies on the scratch model

**Keep the inherited move rules for this checkpoint.**

We varied how often KengGo searches before choosing a move. The model was fixed after 93,756 updates on 18,213 KGS games. This study made no training updates. It measures match scores for one model and these engine settings. It cannot establish human rank or changes in move prediction.

The locked ladder changed 12k, 9k, 8k, 7k, 6k, 5k, 4k, 1k. Of 9,200 scheduled confirmation games, 6,800 involved a changed rule across 17 matchups.

- The simultaneous lower bound on joint improvement did not exceed zero.

## How we chose the challenger

A ladder assigns one rule to each label from 12k to 1k. We kept the raw sampling rate fixed and moved probability between the top move and a short search. At 12k we tested 2%, 5%, 10%, 15% and 20% search. The [protocol](../plan/e4_fine_search_v1.md) specifies each change and the rules for selecting a full ladder.

We screened 147 combinations and used nearby labels to estimate the effect of search. We then compared one promising alternative per label with the inherited rule in 68 combinations. The second fit pooled the two stages. Independent confirmation used new games. We reserved 148 distinct eight-move openings from exposed development games, half from each cohort. Human SL games began on an empty board.

| Stage | Planned | Admitted | Attempted | Verified | Wins | Losses | Draws | Unresolved | Replay conflicts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Screen | 4,704 | 4,704 | 4,704 | 4,701 | 2,691 | 1,964 | 0 | 49 | 0 |
| Refine | 4,352 | 4,352 | 4,352 | 4,351 | 2,444 | 1,854 | 0 | 54 | 0 |
| Confirm | 9,200 | 9,200 | 9,200 | 9,191 | 4,900 | 4,200 | 0 | 100 | 0 |

Play ended with `schedule_finished`. All admitted games count. Missing results and replay disagreements stay unresolved. The model scores against raw KataGo Human SL in one panel. In the other, the stronger label scores against the adjacent weaker label.

Screening had 1,062,882 feasible ladders. The best fitted error was 5.16 percentage points. These estimates guided selection only.

Refinement had 4,096 feasible ladders. The best fitted error was 4.73 percentage points. These estimates guided selection only.

## Confirmation

The same-label target is 50%. The target for each neighboring pair follows the EGF formula in the protocol. We average absolute errors equally within each panel. The larger panel mean is the overall error. Lower errors are better. Ranges keep unresolved games as possible wins or losses. Positive improvement favors the locked rules.

Each matchup scheduled 100 pairs per ladder with colors reversed, sharing starts and player seeds across ladders. We drew 20,000 samples of whole pairs within the two opening cohorts, using the same draws across all matchups. The last column gives a paired 95% interval.

| Mean target error | Inherited | Locked | Paired improvement, 95% |
| --- | ---: | ---: | ---: |
| Same-rank Human SL | 6.29%–6.79% | 4.62%–4.96% | -0.75%–4.08% |
| Adjacent settings | 6.32%–7.82% | 3.46%–5.59% | -1.84%–5.91% |
| Worse of the two panel means | 6.32%–7.82% | 4.62%–5.59% | -1.07%–4.79% |

We checked three limits together using a 5% error budget. The lower bound on overall improvement was -1.23 percentage points. The upper bounds on worsening were 0.92 points against Human SL and 2.02 points between adjacent settings. A change requires the first limit to exceed zero and the other two to stay at or below five points.

W/L/D/U means wins, losses, draws and unresolved games. A draw counts half. The [matchup CSV](e4_fine_search_matchups_v1.csv) gives 95% intervals, results by color and unresolved reasons.

| Matchup | Target | Inherited W/L/D/U | Locked W/L/D/U | Inherited score range | Locked score range |
| --- | ---: | --- | --- | ---: | ---: |
| 12k vs Human SL | 50.00% | 68/131/0/1 | 95/105/0/0 | 34.00%–34.50% | 47.50%–47.50% |
| 11k vs Human SL | 50.00% | 93/107/0/0 | 93/107/0/0 | 46.50%–46.50% | 46.50%–46.50% |
| 10k vs Human SL | 50.00% | 80/120/0/0 | 80/120/0/0 | 40.00%–40.00% | 40.00%–40.00% |
| 9k vs Human SL | 50.00% | 114/85/0/1 | 93/107/0/0 | 57.00%–57.50% | 46.50%–46.50% |
| 8k vs Human SL | 50.00% | 93/107/0/0 | 103/96/0/1 | 46.50%–46.50% | 51.50%–52.00% |
| 7k vs Human SL | 50.00% | 101/98/0/1 | 100/100/0/0 | 50.50%–51.00% | 50.00%–50.00% |
| 6k vs Human SL | 50.00% | 102/97/0/1 | 90/110/0/0 | 51.00%–51.50% | 45.00%–45.00% |
| 5k vs Human SL | 50.00% | 85/115/0/0 | 90/109/0/1 | 42.50%–42.50% | 45.00%–45.50% |
| 4k vs Human SL | 50.00% | 107/90/0/3 | 83/115/0/2 | 53.50%–55.00% | 41.50%–42.50% |
| 3k vs Human SL | 50.00% | 99/100/0/1 | 99/100/0/1 | 49.50%–50.00% | 49.50%–50.00% |
| 2k vs Human SL | 50.00% | 69/128/0/3 | 69/128/0/3 | 34.50%–36.00% | 34.50%–36.00% |
| 1k vs Human SL | 50.00% | 80/119/0/1 | 93/107/0/0 | 40.00%–40.50% | 46.50%–46.50% |
| 11k vs 12k | 57.39% | 143/55/0/2 | 112/86/0/2 | 71.50%–72.50% | 56.00%–57.00% |
| 10k vs 11k | 57.72% | 114/86/0/0 | 114/86/0/0 | 57.00%–57.00% | 57.00%–57.00% |
| 9k vs 10k | 58.07% | 127/71/0/2 | 104/93/0/3 | 63.50%–64.50% | 52.00%–53.50% |
| 8k vs 9k | 58.46% | 137/60/0/3 | 130/64/0/6 | 68.50%–70.00% | 65.00%–68.00% |
| 7k vs 8k | 58.88% | 127/70/0/3 | 123/74/0/3 | 63.50%–65.00% | 61.50%–63.00% |
| 6k vs 7k | 59.35% | 134/62/0/4 | 132/63/0/5 | 67.00%–69.00% | 66.00%–68.50% |
| 5k vs 6k | 59.87% | 138/60/0/2 | 117/80/0/3 | 69.00%–70.00% | 58.50%–60.00% |
| 4k vs 5k | 60.45% | 110/85/0/5 | 126/72/0/2 | 55.00%–57.50% | 63.00%–64.00% |
| 3k vs 4k | 61.11% | 133/66/0/1 | 139/56/0/5 | 66.50%–67.00% | 69.50%–72.00% |
| 2k vs 3k | 61.84% | 110/81/0/9 | 110/81/0/9 | 55.00%–59.50% | 55.00%–59.50% |
| 1k vs 2k | 62.69% | 109/89/0/2 | 132/59/0/9 | 54.50%–55.50% | 66.00%–70.50% |

## Rules by setting

Raw samples from the policy. Greedy takes the top legal move. Direct5 and direct8 search up to five or eight candidates. Percentages give the chance per turn. The [recipe CSV](e4_fine_search_recipes_v1.csv) includes every option and the shortlist.

| Setting | Inherited | Locked after refinement | Recommended |
| --- | --- | --- | --- |
| 12k | raw 15%, greedy 85% | step3 (raw 15%, greedy 75%, direct5 10%) | raw 15%, greedy 85% |
| 11k | raw 12%, greedy 82.4%, direct5 5.6% | incumbent (raw 12%, greedy 82.4%, direct5 5.6%) | raw 12%, greedy 82.4%, direct5 5.6% |
| 10k | raw 9%, greedy 79.8%, direct5 11.2% | incumbent (raw 9%, greedy 79.8%, direct5 11.2%) | raw 9%, greedy 79.8%, direct5 11.2% |
| 9k | raw 6%, greedy 77.2%, direct5 16.8% | step1 (raw 6%, greedy 81.2%, direct5 12.8%) | raw 6%, greedy 77.2%, direct5 16.8% |
| 8k | raw 3%, greedy 74.6%, direct5 22.4% | step1 (raw 3%, greedy 78.6%, direct5 18.4%) | raw 3%, greedy 74.6%, direct5 22.4% |
| 7k | greedy 72%, direct5 28% | step1 (greedy 76%, direct5 24%) | greedy 72%, direct5 28% |
| 6k | greedy 65%, direct5 23.3%, direct8 11.7% | step1 (greedy 69%, direct5 19.3%, direct8 11.7%) | greedy 65%, direct5 23.3%, direct8 11.7% |
| 5k | greedy 58%, direct5 18.7%, direct8 23.3% | step2 (greedy 66%, direct5 10.7%, direct8 23.3%) | greedy 58%, direct5 18.7%, direct8 23.3% |
| 4k | greedy 51%, direct5 14%, direct8 35% | step1 (greedy 55%, direct5 10%, direct8 35%) | greedy 51%, direct5 14%, direct8 35% |
| 3k | greedy 44%, direct5 9.3%, direct8 46.7% | incumbent (greedy 44%, direct5 9.3%, direct8 46.7%) | greedy 44%, direct5 9.3%, direct8 46.7% |
| 2k | greedy 37%, direct5 4.7%, direct8 58.3% | incumbent (greedy 37%, direct5 4.7%, direct8 58.3%) | greedy 37%, direct5 4.7%, direct8 58.3% |
| 1k | greedy 30%, direct8 70% | step1 (greedy 25%, direct8 75%) | greedy 30%, direct8 70% |

## Compute and evidence

Six single-thread game workers shared CPUs 0 through 5 with the engines. One RTX 3090 handled FP32 inference. We charged 103091.747713 GPU seconds for the full match service, including waits. That service used 560837.202241 CPU seconds. The CPU verification queue used 35462.777262 CPU seconds, including replay and publication. Its wait overlaps game work.

The suite used 336.188239 CPU seconds, the worker probe 8.283531, and other measured preparation and checks 92.575073. The total of 596737.026346 CPU seconds includes failed attempts. It excludes prior experiments, unmetered interactive and delegated checks, remote review, final packaging and delivery.

The local [review](../runs/e4-fine-search-2026-12-15/publication-v1/review.html) includes training and validation curves from the saved model and earlier runs on their own samples. [Scores](../runs/e4-fine-search-2026-12-15/publication-v1/matched-scores.html) · [Screening](../runs/e4-fine-search-2026-12-15/publication-v1/screen.csv) · [Refinement](../runs/e4-fine-search-2026-12-15/publication-v1/refine.csv) · [Games](../runs/e4-fine-search-2026-12-15/publication-v1/games.csv) · [Results manifest](../manifests/e4_fine_search_v1.json)
