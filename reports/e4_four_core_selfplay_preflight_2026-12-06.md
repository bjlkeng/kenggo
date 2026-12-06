# Four-core GPU timing for cross-rank self-play

The earlier GPU estimate was 57.8 hours for both panels. The four-core estimate is 17.7 hours, with 14.1–24.0 hours across the planning scenarios. Rounding the longer scenario (24.04 hours) up to a 12-hour block gives a proposed ceiling of 36 elapsed hours on one RTX 3090 and up to four physical cores. This updates the resource estimate in the original three-core match plan.

| Proposed panel | Games | Shorter | Central | Longer |
|---|---:|---:|---:|---:|
| Rank input alone | 1,648 | 5.0 h | 6.3 h | 8.9 h |
| Rank and search | 864 | 9.1 h | 11.4 h | 15.1 h |
| Both panels | 2,512 | 14.1 h | 17.7 h | 24.0 h |

The proposed test covers all 11 adjacent steps from 12k to 1k and five wider gaps. Each eight-ply opening is played twice with colors reversed. The first panel isolates the rank input. The second checks what happens when each rank also uses its selected search rule. Internal ordering is the question these games can answer.

I recommend both panels, interleaving matchups, colors and panels as planned. If choosing one, prioritize the rank-input panel. Zero cross-rank games were played in this timing check.

## Measured worker and GPU batch sizes

Each CPU worker owns its board, full move history and random state. One GPU policy serves ready positions from different games. It may wait up to 2 ms for a batch. Consecutive moves in a game and dependent visits in a search tree still run in order. Each search or judge worker uses its own CUDA KataGo engine. Those engines share the GPU and handle their own requests.

Each configuration ran five times on matched work. A parallel mode needs matching behavior and at least 10% more throughput than one worker. Among qualifying modes within 5% of the fastest median time, the simpler dispatch is preferred.

Use four workers sending single positions for rank input alone. Use four workers sending single positions for selected search rules. Use four judge workers for judging and replay.

### Rank input alone

432 moves per block from 18 early, middle and late windows in six saved games. All proposed moves went through the legality check. The archived learned player supplied 216 matching targets. Both players’ 432 choices were compared with the serial GPU run.

| Execution | Median seconds | Five-run range | Speed vs one | Positions/GPU call | Checks |
|---|---:|---:|---:|---:|---|
| 1 worker, single positions | 18.42 | 17.97–18.49 | 1.00× | 1.00 | Passed |
| 4 workers, single positions | 5.51 | 5.44–5.75 | 3.34× | 1.00 | Passed |
| 4 workers, batches up to 4 | 5.49 | 5.43–5.74 | 3.36× | 1.20 | Passed |

The selected mode matched 1,080 of 1,080 archived move choices across five repetitions. All 432 decisions per block also matched the serial GPU choices for both colors.

With single-position requests the game workers used 0.91 CPU-seconds per elapsed second with one worker and 3.34 with four. This excludes the GPU coordinator and KataGo children. Rank input alone averaged 1.20 positions per GPU call with batching. 31.9% of positions shared a forward pass. Throughput with batching was 0.5% higher than with the same four workers sending single positions.

### Selected search rules

54 decisions per block from 48 distinct positions in 21 games. The seven search rules appear in the same proportions as in the proposed panel. Each tree keeps its own random seed. Checks cover chosen moves, simulated paths, visits, call counts and a 0.02-point tolerance on leaf scores.

| Execution | Median seconds | Five-run range | Speed vs one | Positions/GPU call | Checks |
|---|---:|---:|---:|---:|---|
| 1 worker, single positions | 19.46 | 19.22–19.63 | 1.00× | 1.00 | Passed |
| 4 workers, single positions | 5.97 | 5.74–6.13 | 3.26× | 1.00 | Passed |
| 4 workers, batches up to 4 | 6.01 | 5.77–6.47 | 3.24× | 1.15 | Passed |

The selected mode matched 270 of 270 archived move choices across five repetitions. Its largest difference from the archived GPU leaf estimate was 0.0000 points.

With single-position requests the game workers used 0.88 CPU-seconds per elapsed second with one worker and 3.33 with four. This excludes the GPU coordinator and KataGo children. Selected search rules averaged 1.15 positions per GPU call with batching. 24.6% of positions shared a forward pass. Throughput with batching was 0.7% lower than with the same four workers sending single positions.

### Judging and replay

Six complete saved games per block, 2,073 plies and 41 pass checks across both players. The rules check runs first. Endings that need neural judging keep the pinned 32- and 128-visit cleanup checks. Pass verdicts, ending status, winner, score and native replay are compared with the prior GPU evidence. Each saved game is also exported and replayed from SGF.

| Execution | Median seconds | Five-run range | Speed vs one | Positions/GPU call | Checks |
|---|---:|---:|---:|---:|---|
| 1 judge worker | 112.40 | 112.05–114.33 | 1.00× | Separate engines | Passed |
| 4 judge workers | 37.72 | 35.18–44.64 | 2.98× | Separate engines | Passed |

The selected mode reproduced all 205 pass decisions and 30 endings across five repetitions. The same saved ending remained unresolved in 5 replays.

## Interpreting the estimate

The estimate charges moves after the eight-ply opening. Parallel judging time is split between passes and the rest of the replay in proportion to their measured worker time. Move time and judging time are added. The 20% reserve covers startup, dispatch, writing and review. Decision rates use warm workers. Shorter and longer scenarios scale the historical mean game length by 0.8 and 1.3 and pass counts by 0.65 and 1.75. A different self-play ending pattern, worker occupancy or mix of search depths can move the total outside that range. Check actual costs after two opening pairs per matchup and panel before admitting more games.

The timed GPU operations, including smoke checks, used 0.364 GPU allocation hours and 0.664 CPU-hours. GPU allocation includes time spent on the CPU while the device was reserved. Separate software checks and review are outside this CPU total.

[Interactive timing and historical learning curves](../runs/e4-four-core-preflight-2026-12-06/publication/review-v1.html) · [Pairings, seeds and decision rules](../plan/e4_cross_rank_selfplay_v1.md) · [Evidence and hashes](../manifests/e4_four_core_preflight_v1.json)
