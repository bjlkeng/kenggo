# Test the order of KengGo’s kyu settings

**Approval status:** proposal. The preflight replays saved positions and endings. The cross-rank matches require a new approval. The [previous calibration](../reports/e4_kyu_calibration_2026-12-03.md) compared our model with a different KataGo Human SL setting at each rank. This experiment would play the same KengGo checkpoint on both sides. Its question is whether the nominally stronger setting scores above 50% head to head.

## Proposed matches

| Panel | Playing rule | Pairs per adjacent matchup | Pairs per wider matchup | Games |
|---|---|---:|---:|---:|
| Rank only | Both sides sample their legal policy at temperature 1 | 64 | 24 | 1,648 |
| Rank and search | Each side uses the move rule locked for its rank in the previous calibration | 32 | 16 | 864 |

There are 11 adjacent matchups from 12k–11k through 2k–1k. Five wider checks span 12k–9k, 9k–6k, 6k–3k, 3k–1k and 12k–1k. The two panels together would play 2,512 games. The first isolates the effect of the rank input. The second tests the profiles as configured for play. Its overlapping openings allow a paired comparison of the effect of switching both players’ move rules.

At 12k, 9k and 7k the locked rule plays the top policy move. At 11k it considers five candidates. The 10k and 8k rules look ahead five plies. The 6k and 1k rules use twelve simulations, and 5k and 4k use three. The 3k rule considers two candidates. The 2k rule requires a two-point lead improvement to switch moves. The [frozen configurations](../configs/e4_kyu_calibration_v1.json) give the full budgets.

## Fair starts and play

Use the same checkpoint (step 250008) for both colors. Show the model only its mover rank and missing clocks. In search, retain the locked rule that simulates both sides at the searching player's rank. The real opponent always acts at its own assigned rank. Use GPU inference for the policies, estimated leaf scores and empirical judge. Keep the full rules history and the same 19×19, even, 6.5-komi rules, with no resignation or pass correction.

Choose eight-ply openings from the two already exposed human development cohorts. Alternate the cohorts, use at most one opening per original game, and discard pass openings and symmetry-equivalent duplicates. Select by a fixed hash of the game identity, independently of ranks, results or timings. Every pair plays the identical opening twice with colors reversed. The opening moves count toward the game’s rules history. The test measures strength from move nine onward. This gives deterministic top-move policies distinct games.

Before starting, freeze the opening deck, schedule, model, engine profile, rules, seeds and budgets. Use the first 64 and 24 openings for adjacent and wider rank-only matchups. Use the first 32 and 16 of the same openings for their search counterparts. Derive separate player seeds from the matchup, opening, color assignment and player, keeping matching seeds across panels for shared starts. Interleave matchups, colors and panels. Mirror any truncation boundary tied to the designated candidate with the color swap.

## Outcomes and decisions

Score from the nominally stronger rank’s perspective (for example, 11k against 12k). Save W/L/D/U for each matchup and color. Verify every original action with the native reference, archive the SGF, audit passes for both sides and use the exact-first then empirical ending rule. Keep both neural cleanup budgets and the winner-agreement requirement. A missing, capped, faulty or unverified result counts as unresolved. Show the score range from assigning every unresolved game zero points to assigning it one. Each draw counts half.

Resample whole color pairs within opening cohort for pointwise 95% score intervals. Resample shared openings together across panels when estimating the change in score. Use 100,000 resamples and retain the bounded-mean fallback for constant endpoints. For the 11 primary adjacent comparisons also report Bonferroni-adjusted two-sided intervals at per-edge error 0.05/11. Report a supported step when the adjusted lower endpoint exceeds 50%, or a supported reversal when the adjusted upper endpoint is below 50%, with verified coverage and at most 10% unresolved. Otherwise report insufficient evidence. Wider gaps and the search panel are descriptive. Claim evidence for the whole ladder only if every primary adjacent step passes.

At 64 pairs per adjacent edge, an illustrative pointwise half-width near 50% is about 9 percentage points if the two games are independent, or 12 if the two results move together perfectly. Unresolved games and adjustment across edges can widen this further. Small one-rank differences may remain uncertain. Even a clear ordering does not establish human kyu equivalence or equal spacing between ranks.

## Execution after approval

Use one RTX 3090 and at most three physical CPU cores for the proposed estimate. Keep the GPU policy and referee workers warm. Batch up to six independent raw positions and retain the order of dependent calls within a search. Enforce the original per-judgment CPU, wall, node and cleanup limits on each call, including worker overhead. Admit the schedule once, count all scheduled slots, and retain failed attempts. After the first two opening pairs per matchup and panel, check games/hour, judging completeness, GPU placement and the remaining allowance using costs and failure reasons only. If the cap prevents completion, publish the partial coverage with every missing slot in U. A new allowance or a change to the move rules requires a new decision.

Return the per-matchup results, uncertainty, color split, unresolved reasons, ordered and reversed steps, actual CPU/GPU and elapsed time, and a local review page linked to the original games. The [preflight measurements and runtime estimate](../manifests/e4_cross_rank_preflight_v1.json) supply the proposed resource envelope.
