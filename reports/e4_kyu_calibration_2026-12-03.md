# Same-rank policy search calibration

The frozen human-move network played raw KataGo Human SL at 12 matching kyu settings. 7 screening waves scheduled 1,848 games across 11 move rules. 57 fresh waves scheduled 1,368 games for the settings chosen at each rank. Fresh evidence supported the 40–60% score target at 0 of 12 settings.

| Rank | Setting tested on fresh games | Fresh W/L/D/U | Score bounds | Fresh 95% | Human agreement | Verdict | Nearest other screened setting (score, 95%) |
|---|---|---:|---:|---:|---:|---|---|
| 12k | Top move | 52/57/0/5 | 45.6 to 50.0% | 36.8 to 59.6% | 49.0% | Inconclusive | 5 candidates (35.7%, 14.3 to 64.3%) |
| 11k | 5 candidates | 52/59/0/3 | 45.6 to 48.2% | 37.7 to 56.1% | 21.2% | Inconclusive | Top move (35.7 to 42.9%, 14.3 to 71.4%) |
| 10k | 5 plies | 75/34/0/5 | 65.8 to 70.2% | 57.9 to 77.2% | 28.5% | Inconclusive | Top move (28.6 to 35.7%, 7.1 to 64.3%) |
| 9k | Top move | 40/71/0/3 | 35.1 to 37.7% | 26.3 to 46.5% | 50.0% | Inconclusive | 5 plies (57.1 to 64.3%, 28.6 to 92.9%) |
| 8k | 5 plies | 52/58/0/4 | 45.6 to 49.1% | 36.0 to 57.9% | 28.7% | Inconclusive | More exploration (57.1%, 35.7 to 78.6%) |
| 7k | Top move | 32/75/0/7 | 28.1 to 34.2% | 20.2 to 43.9% | 55.7% | Inconclusive | 3 simulations (57.1 to 64.3%, 28.6 to 85.7%) |
| 6k | 12 simulations | 72/30/0/12 | 63.2 to 73.7% | 53.5 to 81.6% | 32.5% | Unavailable | 3 simulations (42.9%, 28.6 to 50.0%) |
| 5k | 3 simulations | 47/57/0/10 | 41.2 to 50.0% | 31.6 to 59.6% | 34.5% | Inconclusive | More exploration (35.7%, 14.3 to 64.3%) |
| 4k | 3 simulations | 29/73/0/12 | 25.4 to 36.0% | 16.7 to 45.6% | 37.5% | Unavailable | 5-point margin (50.0 to 57.1%, 21.4 to 78.6%) |
| 3k | 2 candidates | 52/51/0/11 | 45.6 to 55.3% | 36.8 to 64.0% | 38.8% | Inconclusive | 2-point margin (57.1%, 35.7 to 78.6%) |
| 2k | 2-point margin | 41/65/0/8 | 36.0 to 43.0% | 28.1 to 50.0% | 44.1% | Inconclusive | 2 candidates (64.3%, 35.7 to 85.7%) |
| 1k | 12 simulations | 27/75/0/12 | 23.7 to 34.2% | 15.8 to 42.1% | 36.2% | Unavailable | 2 candidates (28.6%, 7.1 to 57.1%) |

A supported setting had at least 20 fresh color pairs, complete verified coverage, zero runtime faults, at most 10% unresolved and a 95% interval entirely within 40–60%. Use the supported settings for these engine matchups. A below-band or above-band verdict identifies the direction for further calibration. Inconclusive settings need greater precision. The diagnostic fallback plays the network’s highest-probability move when no configuration passes screening. Alternative settings have screening evidence only. These measurements compare against raw Human SL. Human-rank claims require calibration with human opponents.

## One setting across ranks

No single setting had eligible screening evidence at all 12 ranks.

Each mean weights every rank equally and uses the farther endpoint of its observed score range from 50%. Eligibility is reported separately. Fresh games only assessed the setting preselected for each rank.

| Setting | Mean worst distance from 50% (pp) | Eligible ranks | Selected ranks | Supported on fresh games |
|---|---:|---:|---:|---:|
| Top move | 30.4 | 7 | 3 | 0 |
| Raw sample | 42.3 | 1 | 0 | 0 |
| 2 candidates | 31.5 | 7 | 1 | 0 |
| 3 simulations | 21.4 | 8 | 2 | 0 |
| 6 simulations | 24.4 | 7 | 0 | 0 |
| 2-point margin | 26.2 | 6 | 1 | 0 |
| 5-point margin | 26.8 | 3 | 0 | 0 |
| More exploration | 22.0 | 8 | 0 | 0 |
| 5 candidates | 32.1 | 7 | 1 | 0 |
| 5 plies | 25.0 | 9 | 2 | 0 |
| 12 simulations | 27.4 | 6 | 2 | 0 |

## Search budgets per real move

Raw samples from the legal policy. Top move plays its most probable legal action. For search, every shortlisted root move gets one simulation. Remaining visits use predicted move probabilities, prior visits and estimated lead. The policy plays both sides out to the depth limit, including the root move. Games can end earlier. The highest mean root score wins unless a margin keeps the original top move.

| Setting | Simulations | Maximum candidates | Maximum plies | Exploration (points) | Root margin (points) |
|---|---:|---:|---:|---:|---:|
| Top move | 0 | — | 0 | — | — |
| Raw sample | 0 | — | 0 | — | — |
| 2 candidates | 2 | 2 | 1 | 12 | 0 |
| 3 simulations | 3 | 3 | 3 | 12 | 0 |
| 6 simulations | 6 | 3 | 3 | 12 | 0 |
| 2-point margin | 6 | 3 | 3 | 12 | 2 |
| 5-point margin | 6 | 3 | 3 | 12 | 5 |
| More exploration | 6 | 3 | 3 | 24 | 0 |
| 5 candidates | 6 | 5 | 3 | 12 | 0 |
| 5 plies | 6 | 3 | 5 | 12 | 0 |
| 12 simulations | 12 | 3 | 3 | 12 | 0 |

## All screening configurations

| Rank | Setting | W/L/D/U | Score bounds | 95% interval | Human agreement | Human 95% | Verified / scheduled |
|---|---|---:|---:|---:|---:|---:|---:|
| 12k | Top move | 9/5/0/0 | 64.3% | 35.7 to 85.7% | 49.0% | 37.5 to 60.4% | 14/14 |
| 12k | Raw sample | 4/10/0/0 | 28.6% | 7.1 to 42.9% | 33.3% | 24.0 to 42.7% | 14/14 |
| 12k | 2 candidates | 11/0/0/3 | 78.6 to 100.0% | 57.1 to 100.0% | 35.4% | 26.0 to 45.8% | 14/14 |
| 12k | 3 simulations | 10/2/0/2 | 71.4 to 85.7% | 57.1 to 100.0% | 28.1% | 20.8 to 35.4% | 14/14 |
| 12k | 6 simulations | 11/2/0/1 | 78.6 to 85.7% | 57.1 to 100.0% | 35.4% | 25.0 to 45.8% | 14/14 |
| 12k | 2-point margin | 9/2/0/3 | 64.3 to 85.7% | 50.0 to 100.0% | 44.8% | 33.3 to 56.2% | 14/14 |
| 12k | 5-point margin | 8/1/0/5 | 57.1 to 92.9% | 50.0 to 100.0% | 45.8% | 35.4 to 56.2% | 14/14 |
| 12k | More exploration | 9/2/0/3 | 64.3 to 85.7% | 50.0 to 100.0% | 36.5% | 28.1 to 45.8% | 14/14 |
| 12k | 5 candidates | 5/9/0/0 | 35.7% | 14.3 to 64.3% | 21.9% | 13.5 to 31.2% | 14/14 |
| 12k | 5 plies | 10/3/0/1 | 71.4 to 78.6% | 57.1 to 92.9% | 24.0% | 15.6 to 33.3% | 14/14 |
| 12k | 12 simulations | 12/0/0/2 | 85.7 to 100.0% | 71.4 to 100.0% | 32.3% | 22.9 to 41.7% | 14/14 |
| 11k | Top move | 5/8/0/1 | 35.7 to 42.9% | 14.3 to 71.4% | 42.5% | 29.2 to 55.0% | 14/14 |
| 11k | Raw sample | 1/10/0/3 | 7.1 to 28.6% | 0.0 to 42.9% | 37.1% | 27.9 to 45.8% | 14/14 |
| 11k | 2 candidates | 12/0/0/2 | 85.7 to 100.0% | 71.4 to 100.0% | 38.3% | 25.0 to 55.0% | 14/14 |
| 11k | 3 simulations | 9/5/0/0 | 64.3% | 35.7 to 85.7% | 35.4% | 20.0 to 47.5% | 14/14 |
| 11k | 6 simulations | 10/3/0/1 | 71.4 to 78.6% | 57.1 to 92.9% | 28.7% | 16.7 to 41.2% | 14/14 |
| 11k | 2-point margin | 10/1/0/3 | 71.4 to 92.9% | 42.9 to 100.0% | 40.0% | 28.7 to 52.5% | 14/14 |
| 11k | 5-point margin | 13/0/0/1 | 92.9 to 100.0% | 78.6 to 100.0% | 47.9% | 32.5 to 60.0% | 14/14 |
| 11k | More exploration | 10/4/0/0 | 71.4% | 57.1 to 92.9% | 28.7% | 16.7 to 41.2% | 14/14 |
| 11k | 5 candidates | 7/7/0/0 | 50.0% | 28.6 to 71.4% | 21.2% | 8.8 to 33.8% | 14/14 |
| 11k | 5 plies | 10/3/0/1 | 71.4 to 78.6% | 42.9 to 92.9% | 32.9% | 25.0 to 42.1% | 14/14 |
| 11k | 12 simulations | 13/0/0/1 | 92.9 to 100.0% | 78.6 to 100.0% | 34.2% | 17.9 to 53.8% | 14/14 |
| 10k | Top move | 4/9/0/1 | 28.6 to 35.7% | 7.1 to 64.3% | 44.0% | 34.1 to 54.5% | 14/14 |
| 10k | Raw sample | 2/9/0/3 | 14.3 to 35.7% | 0.0 to 50.0% | 33.6% | 24.4 to 43.0% | 14/14 |
| 10k | 2 candidates | 11/1/0/2 | 78.6 to 92.9% | 57.1 to 100.0% | 42.7% | 33.5 to 52.0% | 14/14 |
| 10k | 3 simulations | 4/8/0/2 | 28.6 to 42.9% | 7.1 to 64.3% | 29.7% | 18.0 to 41.6% | 14/14 |
| 10k | 6 simulations | 10/3/0/1 | 71.4 to 78.6% | 57.1 to 92.9% | 30.8% | 20.0 to 42.4% | 14/14 |
| 10k | 2-point margin | 6/2/0/6 | 42.9 to 85.7% | 14.3 to 100.0% | 36.7% | 26.0 to 47.3% | 14/14 |
| 10k | 5-point margin | 10/1/0/3 | 71.4 to 92.9% | 42.9 to 100.0% | 43.9% | 34.3 to 53.4% | 14/14 |
| 10k | More exploration | 7/5/0/2 | 50.0 to 64.3% | 28.6 to 85.7% | 28.4% | 18.6 to 39.0% | 14/14 |
| 10k | 5 candidates | 1/13/0/0 | 7.1% | 0.0 to 21.4% | 26.4% | 16.8 to 37.2% | 14/14 |
| 10k | 5 plies | 8/5/0/1 | 57.1 to 64.3% | 35.7 to 85.7% | 28.5% | 18.8 to 39.4% | 14/14 |
| 10k | 12 simulations | 9/3/0/2 | 64.3 to 78.6% | 35.7 to 92.9% | 28.6% | 17.7 to 39.9% | 14/14 |
| 9k | Top move | 6/8/0/0 | 42.9% | 21.4 to 64.3% | 50.0% | 42.5 to 57.5% | 14/14 |
| 9k | Raw sample | 2/10/0/2 | 14.3 to 28.6% | 0.0 to 57.1% | 38.7% | 28.7 to 48.8% | 14/14 |
| 9k | 2 candidates | 14/0/0/0 | 100.0% | 48.7 to 100.0% | 35.0% | 26.2 to 43.8% | 14/14 |
| 9k | 3 simulations | 11/3/0/0 | 78.6% | 50.0 to 100.0% | 28.7% | 20.0 to 38.7% | 14/14 |
| 9k | 6 simulations | 8/4/0/2 | 57.1 to 71.4% | 28.6 to 92.9% | 28.7% | 18.8 to 38.8% | 14/14 |
| 9k | 2-point margin | 9/2/0/3 | 64.3 to 85.7% | 35.7 to 100.0% | 41.2% | 31.2 to 51.3% | 14/14 |
| 9k | 5-point margin | 9/0/0/5 | 64.3 to 100.0% | 35.7 to 100.0% | 43.8% | 33.8 to 53.8% | 14/14 |
| 9k | More exploration | 10/3/0/1 | 71.4 to 78.6% | 57.1 to 92.9% | 27.5% | 18.8 to 37.5% | 14/14 |
| 9k | 5 candidates | 3/11/0/0 | 21.4% | 0.0 to 50.0% | 20.0% | 11.2 to 28.7% | 14/14 |
| 9k | 5 plies | 8/5/0/1 | 57.1 to 64.3% | 28.6 to 92.9% | 28.7% | 18.8 to 38.8% | 14/14 |
| 9k | 12 simulations | 12/1/0/1 | 85.7 to 92.9% | 71.4 to 100.0% | 28.7% | 18.8 to 38.8% | 14/14 |
| 8k | Top move | 2/10/0/2 | 14.3 to 28.6% | 0.0 to 42.9% | 61.3% | 51.2 to 71.2% | 14/14 |
| 8k | Raw sample | 3/8/0/3 | 21.4 to 42.9% | 7.1 to 71.4% | 38.8% | 31.2 to 45.0% | 14/14 |
| 8k | 2 candidates | 12/1/0/1 | 85.7 to 92.9% | 71.4 to 100.0% | 52.5% | 41.2 to 63.7% | 14/14 |
| 8k | 3 simulations | 11/3/0/0 | 78.6% | 50.0 to 100.0% | 37.5% | 27.5 to 48.8% | 14/14 |
| 8k | 6 simulations | 7/5/0/2 | 50.0 to 64.3% | 21.4 to 92.9% | 32.5% | 21.3 to 45.0% | 14/14 |
| 8k | 2-point margin | 12/2/0/0 | 85.7% | 71.4 to 100.0% | 42.5% | 36.2 to 50.0% | 14/14 |
| 8k | 5-point margin | 9/3/0/2 | 64.3 to 78.6% | 50.0 to 92.9% | 55.0% | 46.2 to 63.7% | 14/14 |
| 8k | More exploration | 8/6/0/0 | 57.1% | 35.7 to 78.6% | 32.5% | 22.5 to 43.8% | 14/14 |
| 8k | 5 candidates | 4/9/0/1 | 28.6 to 35.7% | 14.3 to 64.3% | 20.0% | 13.8 to 26.2% | 14/14 |
| 8k | 5 plies | 7/7/0/0 | 50.0% | 21.4 to 78.6% | 28.7% | 18.8 to 38.8% | 14/14 |
| 8k | 12 simulations | 9/2/0/3 | 64.3 to 85.7% | 35.7 to 100.0% | 38.8% | 26.2 to 51.2% | 14/14 |
| 7k | Top move | 5/9/0/0 | 35.7% | 7.1 to 71.4% | 55.7% | 44.8 to 66.0% | 14/14 |
| 7k | Raw sample | 1/11/0/2 | 7.1 to 21.4% | 0.0 to 50.0% | 36.7% | 26.4 to 47.2% | 14/14 |
| 7k | 2 candidates | 10/2/0/2 | 71.4 to 85.7% | 57.1 to 100.0% | 48.6% | 38.9 to 58.2% | 14/14 |
| 7k | 3 simulations | 8/5/0/1 | 57.1 to 64.3% | 28.6 to 85.7% | 37.7% | 27.0 to 48.4% | 14/14 |
| 7k | 6 simulations | 8/4/0/2 | 57.1 to 71.4% | 50.0 to 92.9% | 41.0% | 32.6 to 49.2% | 14/14 |
| 7k | 2-point margin | 9/4/0/1 | 64.3 to 71.4% | 35.7 to 92.9% | 47.5% | 38.8 to 55.9% | 14/14 |
| 7k | 5-point margin | 6/6/0/2 | 42.9 to 57.1% | 14.3 to 85.7% | 50.9% | 41.0 to 60.7% | 14/14 |
| 7k | More exploration | 8/4/0/2 | 57.1 to 71.4% | 28.6 to 100.0% | 41.0% | 33.0 to 48.3% | 14/14 |
| 7k | 5 candidates | 9/4/0/1 | 64.3 to 71.4% | 50.0 to 92.9% | 27.0% | 17.7 to 36.4% | 14/14 |
| 7k | 5 plies | 4/10/0/0 | 28.6% | 7.1 to 42.9% | 40.1% | 28.0 to 51.9% | 14/14 |
| 7k | 12 simulations | 8/3/0/3 | 57.1 to 78.6% | 35.7 to 92.9% | 38.8% | 30.5 to 47.2% | 14/14 |
| 6k | Top move | 3/11/0/0 | 21.4% | 7.1 to 42.9% | 50.0% | 38.7 to 62.5% | 14/14 |
| 6k | Raw sample | 0/8/0/6 | 0.0 to 42.9% | 0.0 to 71.4% | 36.2% | 25.0 to 48.8% | 14/14 |
| 6k | 2 candidates | 12/2/0/0 | 85.7% | 57.1 to 100.0% | 45.0% | 33.8 to 56.2% | 14/14 |
| 6k | 3 simulations | 6/8/0/0 | 42.9% | 28.6 to 50.0% | 30.0% | 20.0 to 40.0% | 14/14 |
| 6k | 6 simulations | 8/5/0/1 | 57.1 to 64.3% | 28.6 to 85.7% | 37.5% | 26.2 to 48.8% | 14/14 |
| 6k | 2-point margin | 9/4/0/1 | 64.3 to 71.4% | 35.7 to 92.9% | 40.0% | 27.5 to 52.5% | 14/14 |
| 6k | 5-point margin | 9/3/0/2 | 64.3 to 78.6% | 35.7 to 92.9% | 50.0% | 38.7 to 62.5% | 14/14 |
| 6k | More exploration | 6/6/0/2 | 42.9 to 57.1% | 21.4 to 78.6% | 35.0% | 25.0 to 46.2% | 14/14 |
| 6k | 5 candidates | 2/9/0/3 | 14.3 to 35.7% | 0.0 to 64.3% | 25.0% | 15.0 to 35.0% | 14/14 |
| 6k | 5 plies | 2/12/0/0 | 14.3% | 0.0 to 28.6% | 32.5% | 21.3 to 45.0% | 14/14 |
| 6k | 12 simulations | 7/7/0/0 | 50.0% | 21.4 to 78.6% | 32.5% | 20.0 to 46.2% | 14/14 |
| 5k | Top move | 1/9/0/4 | 7.1 to 35.7% | 0.0 to 50.0% | 54.8% | 44.2 to 65.5% | 14/14 |
| 5k | Raw sample | 0/12/0/2 | 0.0 to 14.3% | 0.0 to 28.6% | 29.9% | 19.5 to 40.6% | 14/14 |
| 5k | 2 candidates | 10/3/0/1 | 71.4 to 78.6% | 57.1 to 92.9% | 46.2% | 36.7 to 55.6% | 14/14 |
| 5k | 3 simulations | 5/9/0/0 | 35.7% | 14.3 to 64.3% | 34.5% | 23.9 to 45.3% | 14/14 |
| 5k | 6 simulations | 5/7/0/2 | 35.7 to 50.0% | 14.3 to 78.6% | 32.2% | 24.0 to 40.7% | 14/14 |
| 5k | 2-point margin | 7/5/0/2 | 50.0 to 64.3% | 21.4 to 92.9% | 44.1% | 36.0 to 52.3% | 14/14 |
| 5k | 5-point margin | 5/6/0/3 | 35.7 to 57.1% | 7.1 to 78.6% | 52.5% | 43.8 to 62.2% | 14/14 |
| 5k | More exploration | 5/9/0/0 | 35.7% | 14.3 to 64.3% | 34.5% | 25.9 to 44.1% | 14/14 |
| 5k | 5 candidates | 2/12/0/0 | 14.3% | 0.0 to 28.6% | 24.7% | 16.4 to 33.1% | 14/14 |
| 5k | 5 plies | 4/9/0/1 | 28.6 to 35.7% | 7.1 to 64.3% | 29.3% | 22.3 to 36.4% | 14/14 |
| 5k | 12 simulations | 11/2/0/1 | 78.6 to 85.7% | 57.1 to 100.0% | 31.0% | 23.8 to 38.5% | 14/14 |
| 4k | Top move | 0/12/0/2 | 0.0 to 14.3% | 0.0 to 28.6% | 55.0% | 46.2 to 63.7% | 14/14 |
| 4k | Raw sample | 0/8/0/6 | 0.0 to 42.9% | 0.0 to 71.4% | 31.2% | 22.5 to 40.0% | 14/14 |
| 4k | 2 candidates | 6/6/0/2 | 42.9 to 57.1% | 14.3 to 85.7% | 48.8% | 38.8 to 57.5% | 14/14 |
| 4k | 3 simulations | 7/7/0/0 | 50.0% | 0.0 to 100.0% | 37.5% | 27.5 to 47.5% | 14/14 |
| 4k | 6 simulations | 3/9/0/2 | 21.4 to 35.7% | 7.1 to 64.3% | 40.0% | 28.7 to 51.2% | 14/14 |
| 4k | 2-point margin | 10/4/0/0 | 71.4% | 42.9 to 100.0% | 45.0% | 33.8 to 55.0% | 14/14 |
| 4k | 5-point margin | 7/6/0/1 | 50.0 to 57.1% | 21.4 to 78.6% | 53.8% | 42.5 to 63.7% | 14/14 |
| 4k | More exploration | 3/10/0/1 | 21.4 to 28.6% | 7.1 to 42.9% | 40.0% | 28.7 to 51.2% | 14/14 |
| 4k | 5 candidates | 1/11/0/2 | 7.1 to 21.4% | 0.0 to 42.9% | 32.5% | 23.8 to 41.2% | 14/14 |
| 4k | 5 plies | 4/8/0/2 | 28.6 to 42.9% | 7.1 to 64.3% | 41.2% | 31.2 to 51.2% | 14/14 |
| 4k | 12 simulations | 6/6/0/2 | 42.9 to 57.1% | 14.3 to 78.6% | 43.8% | 31.2 to 56.2% | 14/14 |
| 3k | Top move | 2/11/0/1 | 14.3 to 21.4% | 0.0 to 42.9% | 48.8% | 38.8 to 58.8% | 14/14 |
| 3k | Raw sample | 0/6/0/8 | 0.0 to 57.1% | 0.0 to 71.4% | 46.2% | 36.2 to 56.2% | 14/14 |
| 3k | 2 candidates | 7/7/0/0 | 50.0% | 14.3 to 85.7% | 38.8% | 30.0 to 48.8% | 14/14 |
| 3k | 3 simulations | 5/8/0/1 | 35.7 to 42.9% | 14.3 to 71.4% | 35.0% | 26.2 to 45.0% | 14/14 |
| 3k | 6 simulations | 4/10/0/0 | 28.6% | 7.1 to 57.1% | 43.8% | 33.8 to 53.8% | 14/14 |
| 3k | 2-point margin | 8/6/0/0 | 57.1% | 35.7 to 78.6% | 46.2% | 35.0 to 57.5% | 14/14 |
| 3k | 5-point margin | 6/6/0/2 | 42.9 to 57.1% | 21.4 to 85.7% | 47.5% | 37.5 to 57.5% | 14/14 |
| 3k | More exploration | 5/8/0/1 | 35.7 to 42.9% | 14.3 to 64.3% | 41.2% | 32.5 to 51.2% | 14/14 |
| 3k | 5 candidates | 1/11/0/2 | 7.1 to 21.4% | 0.0 to 42.9% | 31.2% | 23.8 to 38.8% | 14/14 |
| 3k | 5 plies | 3/10/0/1 | 21.4 to 28.6% | 7.1 to 57.1% | 40.0% | 31.2 to 50.0% | 14/14 |
| 3k | 12 simulations | 4/8/0/2 | 28.6 to 42.9% | 7.1 to 71.4% | 38.7% | 30.0 to 47.5% | 14/14 |
| 2k | Top move | 0/11/0/3 | 0.0 to 21.4% | 0.0 to 50.0% | 44.2% | 34.9 to 53.5% | 14/14 |
| 2k | Raw sample | 0/8/0/6 | 0.0 to 42.9% | 0.0 to 50.0% | 31.1% | 23.1 to 39.4% | 14/14 |
| 2k | 2 candidates | 9/5/0/0 | 64.3% | 35.7 to 85.7% | 46.8% | 35.2 to 57.8% | 14/14 |
| 2k | 3 simulations | 1/10/0/3 | 7.1 to 28.6% | 0.0 to 57.1% | 42.8% | 31.7 to 54.1% | 14/14 |
| 2k | 6 simulations | 3/11/0/0 | 21.4% | 7.1 to 42.9% | 38.0% | 27.2 to 49.3% | 14/14 |
| 2k | 2-point margin | 6/8/0/0 | 42.9% | 21.4 to 64.3% | 44.1% | 32.5 to 55.6% | 14/14 |
| 2k | 5-point margin | 5/9/0/0 | 35.7% | 14.3 to 64.3% | 43.0% | 32.0 to 54.0% | 14/14 |
| 2k | More exploration | 2/11/0/1 | 14.3 to 21.4% | 0.0 to 42.9% | 39.3% | 27.4 to 51.5% | 14/14 |
| 2k | 5 candidates | 0/12/0/2 | 0.0 to 14.3% | 0.0 to 28.6% | 32.3% | 23.3 to 42.2% | 14/14 |
| 2k | 5 plies | 2/10/0/2 | 14.3 to 28.6% | 0.0 to 57.1% | 30.9% | 20.1 to 42.7% | 14/14 |
| 2k | 12 simulations | 4/9/0/1 | 28.6 to 35.7% | 7.1 to 64.3% | 35.5% | 24.5 to 46.5% | 14/14 |
| 1k | Top move | 0/11/0/3 | 0.0 to 21.4% | 0.0 to 35.7% | 48.8% | 37.5 to 58.8% | 14/14 |
| 1k | Raw sample | 0/8/0/6 | 0.0 to 42.9% | 0.0 to 50.0% | 37.5% | 27.5 to 48.8% | 14/14 |
| 1k | 2 candidates | 4/10/0/0 | 28.6% | 7.1 to 57.1% | 45.0% | 35.0 to 55.0% | 14/14 |
| 1k | 3 simulations | 2/9/0/3 | 14.3 to 35.7% | 0.0 to 50.0% | 36.2% | 27.5 to 45.0% | 14/14 |
| 1k | 6 simulations | 2/12/0/0 | 14.3% | 0.0 to 35.7% | 33.8% | 23.8 to 43.8% | 14/14 |
| 1k | 2-point margin | 2/9/0/3 | 14.3 to 35.7% | 0.0 to 64.3% | 41.2% | 31.2 to 51.2% | 14/14 |
| 1k | 5-point margin | 3/8/0/3 | 21.4 to 42.9% | 7.1 to 50.0% | 45.0% | 33.8 to 56.2% | 14/14 |
| 1k | More exploration | 2/12/0/0 | 14.3% | 0.0 to 35.7% | 35.0% | 25.0 to 45.0% | 14/14 |
| 1k | 5 candidates | 0/8/0/6 | 0.0 to 42.9% | 0.0 to 71.4% | 27.5% | 18.8 to 36.2% | 14/14 |
| 1k | 5 plies | 0/11/0/3 | 0.0 to 21.4% | 0.0 to 42.9% | 38.8% | 28.7 to 48.8% | 14/14 |
| 1k | 12 simulations | 7/6/0/1 | 50.0 to 57.1% | 14.3 to 85.7% | 36.2% | 25.0 to 47.5% | 14/14 |

## How to read the calibration

Each screen wave gave every setting at a rank the same pair of seeds and both colors. The score counts wins and half of draws. The reported range treats every unresolved outcome first as a loss, then as a win. Missing or unverified games remain unresolved. Intervals resample whole color pairs and apply separately to each comparison. Constant endpoints use the bounded Hoeffding interval.

The screen selected settings closest to 50% after accounting for unresolved games. Settings within five percentage points of the smallest worst-case distance were tied. Recorded human-move agreement broke ties when all tied settings had an estimate. Remaining ties used the frozen cost order. Whole source games were resampled within each human development cohort. Matching a recorded move measures a separate aspect of imitation.

Both simulated colors used our model at the chosen rank and missing clocks. Human SL sampled its own raw policy with its pinned KGS, date, clock and opponent-rank context. A common opponent would be needed to order learned settings by strength across ranks. Actual games retained complete rule history and the exact-first endgame judge. A one-visit ordinary KataGo score guided simulated continuations. This grid trained zero updates. Earlier results and the selected source checkpoint’s training and validation curves appear in the offline review.

## Compute and evidence

The resource snapshot at 2026-12-05T21:54:04.888198+00:00 records 377.467 CPU-hours, 0.000 GPU-hours and 68.68 elapsed hours. Linux cgroup CPU for production and the listed measured auxiliary jobs. Routine editing, remote model review and unmetered inspection are outside the CPU total. The final reproducibility manifest includes subsequent measured work.

1. For bead `kenggo-0nb.5`, inspect a selected rank’s fresh interval in the [offline review](../runs/e4-kyu-calibration-2026-12-03/publication/review-v1.html).
2. Compare the raw and top-move controls, both colors and human agreement for every setting in the [CSV](../runs/e4-kyu-calibration-2026-12-03/publication/review-v1.csv).
3. Use the game selector to open an original SGF or move record. Check the [saved summary](../runs/e4-kyu-calibration-2026-12-03/publication/summary-v1.json), [publication pins](../runs/e4-kyu-calibration-2026-12-03/publication/review-v1.manifest.json) and [final reproducibility manifest](../manifests/e4_kyu_calibration_v1.json) for the inputs and costs.
