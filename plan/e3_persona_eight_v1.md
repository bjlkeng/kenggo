# Center eight players on 50%

For kenggo-kv3.2.12, start from `15748aa` and the
[private five-player update](../reports/e3_persona_five_2026-12-31.md).
The owner wants each player's 95% score interval against the level
to include 50%. Six missed this in their latest complete samples.
Updating individual matchups suggested Blake might also miss.
Isla's lower limit was close enough that removing bootstrap
simulation noise moved it across 50%. Use earlier data for fitting
only. Test whether small changes in five-candidate search move
these eight closer to the center.

## Decisions

Keep the [existing match contract](e3_persona_calibration_v1.md)
and [full field](e3_persona_five_v1.md). Play empty 19×19 at 6.5
komi with full history, fixed input masks, fresh player streams,
color pairs, GPU inference, native replay and the same pass and
ending checks. Count each game once in cost. Give each of the nine
peers, KataGo Human SL and ordinary KengGo weight 1/11 in the field.
Score draws at half and all undecided outcomes first as losses and
then as wins, including faults and truncations.

For each field or reference interval, resample whole color pairs
within opponent. Compute the 2.5th percentile of the lower score
and the 97.5th of the upper by discrete convolution of the empirical
pair distributions. This sums the bootstrap probabilities directly.
Use the earlier weighted bound for constant endpoints. Test unrounded
limits inclusively. These intervals are pointwise, with no correction
for selection or repeated checks.

Aim for eight field intervals covering 50%. Also require the
observed ranges to lie entirely inside 40–60% for the field and
each reference separately. Keep the 5% fault and 20% undecided
ceilings per panel. The two 9k mixes must pass together. Only use
passing settings in the private game. Preserve old saved games, all
112 other players, sampling and eight-candidate rates, policy weights
and player vectors. No training, human strength claim or public release.

Report coverage separately from improvement. Compare first-check
settings to the old lineup on matching starts. Average the reduction
in the farther field endpoint's distance from 50% over the eight.
For a useful gain require at least two percentage points and a
positive lower paired 95% limit. Use 10,000 draws, keeping each
color pair together across settings and both seats of Eve–Gia.
Later attempts earn no credit for this comparison.

## Stages

1. Play 3,552 games, eight pairs per peer and 20 per engine for
   both the live mix and a probe. Exchange top moves for five-candidate
   search in parts per thousand. Use Jasper −50, Caleb +85, Eve −70,
   Gia −60, Isla −40, Blake +70, Fern +100 and Irene +95. Alternate
   order by repeat and use matching streams across settings.
2. Fit against the field and both engines, jointly for Eve and Gia.
   Freeze a reproducible fit and decision rule before fresh checking.
   Allow keeping current settings. Test each selected lineup with
   24 new pairs per peer and 120 per engine, 912 games per player.
   Play the old lineup on the first eight pairs per peer and 24 per
   engine. Reuse a game only when both settings match. This costs
   at most 9,152 starts including the shared 9k series.
3. If needed allow up to two further locked checks for misses. Keep
   sample sizes fixed. Replace both sides of the direct 9k series
   when either player changes. Hold passing settings fixed. Use the
   latest results even when worse, preserve all earlier attempts and
   label reuse. Never stop a stage early based on scores.

## Time and evidence

Start 1 January 2027 04:54 UTC. Stop play by 2 January 02:50 UTC
to finish validation and independent review before 04:54 UTC.
Keep CPU affinity 0–9 and one RTX 3090. The previous round took
4.20 seconds per start. At six seconds the first 12,704 starts
take 21.2 hours. Reserve ten minutes and use at least six seconds
per game or the slowest completed stage rate if higher to admit
each following stage. Do not start a stage that cannot fit.

Keep commitments, source hashes, actual game records, receipts,
SGFs, costs and verification in `runs/e3-persona-eight-2027-01-01`.
Use fresh processes at 252-game boundaries. Never rerun an attempted
assignment. Preserve any interrupted records, count unverified starts
as undecided and report any incomplete checks.
