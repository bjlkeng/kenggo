# GPU preflight for cross-rank self-play

Eleven adjacent matchups would test whether the checkpoint’s stronger kyu input wins more often. Five wider matchups would help distinguish a weak one-rank signal from a ladder with little separation. Both sides would play the same learned checkpoint. The preflight measured saved trajectories. Cross-rank games played so far: **0**.

## Time to budget on one RTX 3090

| Panel | Games | Shorter | Central | Longer |
|---|---:|---:|---:|---:|
| Rank input alone | 1,648 | 15.2 h | 19.3 h | 27.1 h |
| Rank with selected search | 864 | 30.6 h | 38.5 h | 51.0 h |
| Both panels | 2,512 | 45.8 h | 57.8 h | 78.1 h |

I recommend both panels when the budget allows. Raw sampling isolates the rank input, and the second panel checks whether the search rules preserve its ordering. If choosing just one panel to diagnose the checkpoint, prioritize rank input alone.

Both panels would have a proposed hard cap of 84 elapsed hours on one RTX 3090, with at most three physical CPU cores. These are new, proposed resources. A costs-only checkpoint after two opening pairs per matchup and panel would catch a bad projection.

The historical raw games averaged 300.5 plies and the selected-profile games averaged 302.5. The forecast charges the policy from ply nine, 10.1 or 8.3 two-sided pass audits per game, and measured final judging and replay. Search uses the two opponents’ own measured move-rule times. The baseline includes 20% for startup, dispatch, writing and review. The short and long cases scale length by 0.8× and 1.3×, and the number of passes by 0.65× and 1.75×. These planning scenarios use six saved trajectories. A different pass rate, cleanup length, or worker implementation in self-play could move runtime outside this range. The older raw KengGo–Human SL setup took 281.4 seconds per game including shared job setup. The future matches have two KengGo players and two-sided pass audits, so the older time is context for planning only.

## CPU and GPU on the same positions

Across 99 saved positions from 33 games at 12k, 6k and 1k, GPU policy inference repeated 99/99 original decisions with archived leaf scores. With live GPU leaf scoring, the first pass repeated 99/99. On 0/99 positions the GPU choice changed between its five passes. All returned moves were legal.

Across the eleven equally represented rules, complete decisions averaged 1.220 seconds in the CPU archive and 0.403 seconds over five GPU passes, an observed 3.02× difference between the two worker setups.

Among 434 comparable search leaves in the first pass, the median absolute difference in estimated lead was 0.003 points and the largest was 0.148 points. The sign of White’s lead changed on 0 of these leaves. A leaf comparison requires the same move sequence and scoring method. The largest matched shortlist probability change in the archived-score control was 1e-06.

Both players received GPU policy predictions at every one of 2,073 plies across six saved games. Each pass reproduced at least 1,035 of the 1,035 original learned-player choices. The other side originally used Human SL. Persistent raw inference, board encoding and play took 44.2 ms/ply one board at a time (5 repetitions) and 42.0 ms/ply in groups of up to six (5 repetitions).

All six endings passed SGF and native replay. CPU and GPU had the same winner or unresolved status in 4/6. A winner existed on both devices for 3/6, with agreement on 3 of those. The GPU resolved 2 former unresolved endings and left 0 former resolved endings unresolved. The judge gave the same verdict on 32/35 comparable passes. Auditing both colors cost 1.38 seconds per pass across 41 passes. The other board, final judging and replay work averaged 8.9 seconds per game.

Each rule has nine distinct positions. CPU time is the original single move per position. GPU time is the median of five warm full-move measurements at each position, averaged across its nine positions. Both include the worker round trip. Six CPU workers shared three cores in the older study. One GPU worker ran here. These figures compare the two execution setups. They cannot isolate a hardware-only gain.

| Move rule | CPU ms/decision | GPU ms/decision | CPU/GPU time | Same move in all five GPU passes |
|---|---:|---:|---:|---:|
| Raw sampling | 228.0 | 121.4 | 1.88× | 9/9 |
| Top move | 158.5 | 70.7 | 2.24× | 9/9 |
| 2 candidates | 256.5 | 76.9 | 3.34× | 9/9 |
| 3 simulations | 1041.9 | 347.2 | 3.00× | 9/9 |
| 6 simulations | 1209.9 | 430.3 | 2.81× | 9/9 |
| 12 simulations | 1717.2 | 489.2 | 3.51× | 9/9 |
| 5 candidates | 1827.0 | 561.0 | 3.26× | 9/9 |
| 5 plies | 2868.0 | 952.4 | 3.01× | 9/9 |
| More exploration | 1463.8 | 464.4 | 3.15× | 9/9 |
| 2-point margin | 1212.2 | 444.2 | 2.73× | 9/9 |
| 5-point margin | 1433.1 | 462.1 | 3.10× | 9/9 |

## What the games could establish

Play each eight-move opening twice with colors reversed. Use 64 opening pairs per adjacent edge and 24 per wider edge for raw sampling. Repeat a shared subset of 32 and 16 pairs with the previously selected search rules. The contrasts separate the rank input from the effect of enabling the profiles’ different searches. Assess all scheduled games, with draws worth half and unresolved outcomes carried at both extremes. Shared-start intervals and adjustment across the 11 adjacent tests protect against declaring a ladder on a few lucky wins. An inconclusive edge stays inconclusive. Results measure internal ordering from move nine onward. Human rank and the size of a real one-kyu step require separate human evidence.

The preflight used 0.364 GPU allocation hours and 0.376 CPU-hours inside the timed GPU operations. GPU allocation includes CPU board work while a neural worker was reserved. Data preparation, software checks and review are outside that CPU figure.

The [match protocol](../plan/e4_cross_rank_selfplay_v1.md) specifies the pairings, seeds and decision rule. The [measured inputs and file hashes](../manifests/e4_cross_rank_preflight_v1.json) pin the evidence, including the opening deck, timing repetitions, pass checks and resource receipts. The [interactive review](../runs/e4-cross-rank-preflight-2026-12-05/publication/review-v1.html) includes all comparisons and historical learning curves.
