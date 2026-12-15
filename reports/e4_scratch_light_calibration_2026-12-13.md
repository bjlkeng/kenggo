# Light move selection on the expanded scratch model

**Keep the existing move rules.**

The December 13 scratch comparison kept move selection fixed. This study tested five ways to choose legal moves at each of 12 settings on that same model. It was trained from scratch on 18,213 KGS games for 93,756 updates. The labels refer to engine settings. These games cannot establish a human rank.

Screening picked one change at 12k. The existing rule samples a legal move from the model 15% of the time and takes its top legal move 85% of the time. The candidate always takes the top legal move. The other 11 settings stayed the same.

Of 9,200 confirmation games, 800 tested a changed rule across 2 matchups. The other 8,400 used the same rules on both sides of the comparison. All 98 unresolved outcomes stay in the score ranges.

- **12k against KataGo Human SL** scored 37.5% with the existing rule and 36% to 36.5% with the candidate. The target was 50.00%. The paired 95% interval for the score change was -11.0 to 8.0 percentage points.
- **11k against 12k** scored 69.5% to 71.5% with the existing rule and 74.5% to 75% with the candidate. The target was 57.39%. The paired 95% interval for the score change was -4.5 to 13.5 percentage points.

## How the rules were chosen

Screening covered 335 matchups across 10,720 scheduled games, including 368 unresolved. We tested all 25 rule combinations for each pair of neighboring settings. The inherited rules are the original baseline. The locked rules are the best eligible set selected before confirmation.

For each matchup we measured how far the score was from its target. We averaged those distances separately for same-rank games against Human SL and games between adjacent KengGo settings. The larger average determines the overall error. Lower is better.

The lowest eligible overall error in screening was 8.33 percentage points using the less favorable end of each score range. Fresh games determine whether to change the rules.

## Confirmation results

Each matchup had 100 new pairs of games scheduled per rule set. Each pair reversed colors. Both sets shared the same openings and player seeds. We resampled whole pairs 20,000 times within the two development groups, using the same draws for every matchup. The intervals reflect how much results can vary with the sample.

| Mean target error | Inherited | Locked | Paired improvement, 95% |
| --- | ---: | ---: | ---: |
| Same-rank Human SL | 5.62%–6.17% | 5.71%–6.29% | -1.54%–1.25% |
| Adjacent settings | 4.44%–6.13% | 4.90%–6.44% | -2.86%–1.96% |
| Worse of the two panel means | 5.62%–6.17% | 5.71%–6.44% | -2.42%–1.64% |

The first two columns show the possible errors when unresolved outcomes vary. The last column shows uncertainty in the change. A positive value means the candidate came closer to the target. The overall interval includes zero. We cannot tell whether the change helped.

We checked three conditions together using a 5% error budget. The lower bound on overall improvement was -2.53 percentage points. The upper bounds on worsening were 1.62 points against Human SL and 2.94 points between adjacent settings. Adoption requires the first bound to exceed zero and the other two to be at most 5 points.

W/L/D/U means wins, losses, draws and unresolved games. Scores count each draw as half a win. The endpoints treat all unresolved games as losses or as wins. We score KengGo against Human SL and the stronger setting in adjacent games. The matchup CSV gives 95% intervals, results by color and reasons for unresolved games.

| Matchup | Target | Inherited W/L/D/U | Locked W/L/D/U | Inherited score range | Locked score range |
| --- | ---: | --- | --- | ---: | ---: |
| 12k vs Human SL | 50.00% | 75/125/0/0 | 72/127/0/1 | 37.50%–37.50% | 36.00%–36.50% |
| 11k vs Human SL | 50.00% | 110/89/0/1 | 110/89/0/1 | 55.00%–55.50% | 55.00%–55.50% |
| 10k vs Human SL | 50.00% | 91/109/0/0 | 91/109/0/0 | 45.50%–45.50% | 45.50%–45.50% |
| 9k vs Human SL | 50.00% | 117/81/0/2 | 117/81/0/2 | 58.50%–59.50% | 58.50%–59.50% |
| 8k vs Human SL | 50.00% | 104/96/0/0 | 104/96/0/0 | 52.00%–52.00% | 52.00%–52.00% |
| 7k vs Human SL | 50.00% | 108/92/0/0 | 108/92/0/0 | 54.00%–54.00% | 54.00%–54.00% |
| 6k vs Human SL | 50.00% | 104/95/0/1 | 104/95/0/1 | 52.00%–52.50% | 52.00%–52.50% |
| 5k vs Human SL | 50.00% | 118/81/0/1 | 118/81/0/1 | 59.00%–59.50% | 59.00%–59.50% |
| 4k vs Human SL | 50.00% | 98/100/0/2 | 98/100/0/2 | 49.00%–50.00% | 49.00%–50.00% |
| 3k vs Human SL | 50.00% | 84/115/0/1 | 84/115/0/1 | 42.00%–42.50% | 42.00%–42.50% |
| 2k vs Human SL | 50.00% | 87/109/0/4 | 87/109/0/4 | 43.50%–45.50% | 43.50%–45.50% |
| 1k vs Human SL | 50.00% | 83/116/0/1 | 83/116/0/1 | 41.50%–42.00% | 41.50%–42.00% |
| 11k vs 12k | 57.39% | 139/57/0/4 | 149/50/0/1 | 69.50%–71.50% | 74.50%–75.00% |
| 10k vs 11k | 57.72% | 104/94/0/2 | 104/94/0/2 | 52.00%–53.00% | 52.00%–53.00% |
| 9k vs 10k | 58.07% | 128/72/0/0 | 128/72/0/0 | 64.00%–64.00% | 64.00%–64.00% |
| 8k vs 9k | 58.46% | 130/67/0/3 | 130/67/0/3 | 65.00%–66.50% | 65.00%–66.50% |
| 7k vs 8k | 58.88% | 133/62/0/5 | 133/62/0/5 | 66.50%–69.00% | 66.50%–69.00% |
| 6k vs 7k | 59.35% | 128/70/0/2 | 128/70/0/2 | 64.00%–65.00% | 64.00%–65.00% |
| 5k vs 6k | 59.87% | 120/76/0/4 | 120/76/0/4 | 60.00%–62.00% | 60.00%–62.00% |
| 4k vs 5k | 60.45% | 125/70/0/5 | 125/70/0/5 | 62.50%–65.00% | 62.50%–65.00% |
| 3k vs 4k | 61.11% | 117/80/0/3 | 117/80/0/3 | 58.50%–60.00% | 58.50%–60.00% |
| 2k vs 3k | 61.84% | 117/82/0/1 | 117/82/0/1 | 58.50%–59.00% | 58.50%–59.00% |
| 1k vs 2k | 62.69% | 115/77/0/8 | 115/77/0/8 | 57.50%–61.50% | 57.50%–61.50% |

## Move selection by rank

Each mixture gives the chance of using a move rule on a KengGo turn. The same mixture applies in both panels. The screening column gives the chosen rule for each rank in the best complete ladder. The final column gives the rule to use after applying the confirmation criteria.

Raw samples a legal move from the policy. Greedy chooses its top legal move. Direct5 and direct8 use the existing search over five and eight candidates, respectively.

| Rank | Inherited mixture | Screening candidate | Recommended mixture |
| --- | --- | --- | --- |
| 12k | raw 15%, greedy 85% | top (greedy 100%) | raw 15%, greedy 85% |
| 11k | raw 12%, greedy 82.4%, direct5 5.6% | incumbent (raw 12%, greedy 82.4%, direct5 5.6%) | raw 12%, greedy 82.4%, direct5 5.6% |
| 10k | raw 9%, greedy 79.8%, direct5 11.2% | incumbent (raw 9%, greedy 79.8%, direct5 11.2%) | raw 9%, greedy 79.8%, direct5 11.2% |
| 9k | raw 6%, greedy 77.2%, direct5 16.8% | incumbent (raw 6%, greedy 77.2%, direct5 16.8%) | raw 6%, greedy 77.2%, direct5 16.8% |
| 8k | raw 3%, greedy 74.6%, direct5 22.4% | incumbent (raw 3%, greedy 74.6%, direct5 22.4%) | raw 3%, greedy 74.6%, direct5 22.4% |
| 7k | greedy 72%, direct5 28% | incumbent (greedy 72%, direct5 28%) | greedy 72%, direct5 28% |
| 6k | greedy 65%, direct5 23.3%, direct8 11.7% | incumbent (greedy 65%, direct5 23.3%, direct8 11.7%) | greedy 65%, direct5 23.3%, direct8 11.7% |
| 5k | greedy 58%, direct5 18.7%, direct8 23.3% | incumbent (greedy 58%, direct5 18.7%, direct8 23.3%) | greedy 58%, direct5 18.7%, direct8 23.3% |
| 4k | greedy 51%, direct5 14%, direct8 35% | incumbent (greedy 51%, direct5 14%, direct8 35%) | greedy 51%, direct5 14%, direct8 35% |
| 3k | greedy 44%, direct5 9.3%, direct8 46.7% | incumbent (greedy 44%, direct5 9.3%, direct8 46.7%) | greedy 44%, direct5 9.3%, direct8 46.7% |
| 2k | greedy 37%, direct5 4.7%, direct8 58.3% | incumbent (greedy 37%, direct5 4.7%, direct8 58.3%) | greedy 37%, direct5 4.7%, direct8 58.3% |
| 1k | greedy 30%, direct8 70% | incumbent (greedy 30%, direct8 70%) | greedy 30%, direct8 70% |

## Compute and scope

The match service recorded 638875.482787 CPU seconds and 174777.488006 seconds charged to the RTX 3090 budget. The CPU verification and publication queue recorded 36888.171055 CPU seconds. Its waiting time overlaps match play. Isolated quality suites used 769.278485 CPU seconds. Other measured preparation and checks before packaging used 163.509046 CPU seconds.

The GPU charge covers the full time the match service ran, including waits for GPU access and periods of shared use. These figures exclude earlier training and games, lightweight observations, final packaging, remote review and delivery. This evaluation made zero training updates. The offline review includes the actual training and validation curves of the fixed model.

Local files from this run include the [offline review](../runs/e4-scratch-light-calibration-2026-12-13/publication-v1/review.html) · [Horizontal bars](../runs/e4-scratch-light-calibration-2026-12-13/publication-v1/matched-scores.html) · [All screening cells](../runs/e4-scratch-light-calibration-2026-12-13/publication-v1/screen.csv) · [Game assignments and evidence](../runs/e4-scratch-light-calibration-2026-12-13/publication-v1/games.csv).

[Matchup CSV](e4_scratch_light_matchups_v1.csv) · [Rank recipes](e4_scratch_light_recipes_v1.csv) · [Results manifest](../manifests/e4_scratch_light_calibration_v1.json)
