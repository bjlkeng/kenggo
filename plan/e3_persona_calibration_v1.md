# Calibrating the private joint output game

This is an exploratory E3/E4 match study for kenggo-kv3.2.7, starting at
`d4207974c8ce615f8ad2f2d3e61947e4fae97133`. We will test whether a small
change to search frequency brings each of the [120 players](../reports/e3_joint_output_demo_2026-12-24.md)
closer to two reference opponents. No new training or human-rank claim.
Use the [E0 score protocol](e0_evaluation_protocol.md) and
[E1 endings](e1_empirical_endgame_contract_v2.md).

## Opponents and play

Freeze seed 20261129, output round 12, the fitted 40-game vectors,
and the 12 rank inputs from 12k to 1k. Only that rank's A–J appear at a
level. Use the mover's rank, unknown opponent, masked clocks and a fixed
controller by color. The ordinary model uses the 93,756-update scratch
checkpoint with the [December settings](../reports/e4_step_tune_2026-12-21.md),
including the revised 4k mix. The joint model starts with the same mix.

At each rank play each personality against these opponents separately.

* KataGo Human SL at that rank. Sample raw humanPolicy at temperature 1,
  with no pass correction. The profile has its own era and clock defaults.
* The ordinary KengGo above. This is a related model, distinct from the
  joint network with a zero vector.
* Each of the other nine personalities. Count an actual game once in
  costs and score both participants from their own perspectives.

Start each game empty on 19×19 at 6.5 komi. Use fresh per-player seeds
by stage, rank, opponents and repeat. Reverse colors with the same player
streams in each pair. Shuffle pair order within each round and vary first
color. Use the E4 full-history runner, FP32 CUDA policy and separate
KataGo lead estimates for up to five or eight one-move candidates.
Keep exact pass and ending checks, tagged empirical cleanup, native
verification, SGFs, truncations and faults. No replaying a slot for a
better outcome. The browser has different randomness and manual scoring.
The results describe these engines under this match protocol.

## Selection and check

1. Exclude a 60-game technical probe from every score. Screen each player
   with 20 color pairs per reference opponent and one against each peer.
   This costs 10,680 games. Use peer results only for description.
2. Fit one bounded search correction per player. For each reference take
   the signed distance from 50% to the nearest point in the all-game
   score range, zero if it spans 50%. Blend 65% of the pooled same-level
   distance with 35% of the individual distance to reduce overreaction to
   small samples. Require both estimates to have the same sign and their
   mean to be at least five percentage points away from zero. Otherwise
   keep the current setting. Round the mean magnitude to the nearest
   percentage point, ties to even, and cap at ten. For a weak player move
   this much probability from top move to five-candidate search. For a
   strong player move it back, using five before eight. Stop at available
   mass and keep sampling unchanged. This is a heuristic, not a measured
   response curve.
3. Lock settings and sample size before the first held-out game. Play
   both references again with fresh seeds. Where a change was proposed,
   also play Standard with the same seeds and colors in alternating order.
   An unchanged setting reuses its own single result. No double counting.
   Play all 45 pairings per rank with both players on their locked settings.
   Do not use these games to refit.
4. Estimate the cost per scheduled game from the full screen including
   startup and concurrent replay, with a floor of five seconds. Budget
   90% of the remaining match window at that rate. Reserve four color
   pairs per peer matchup (4,320 games). With C changed players each
   additional repeat across the references costs 480 + 4C games. Use
   the maximum whole number fitting the budget up to 48. If fewer than
   20 fit, reduce the peer count to three, then two, then one before
   accepting a smaller exploratory reference sample. Stop if even one
   complete round of each does not fit. Keep the schedule even if actual
   throughput falls and report missing slots.

## Readout

Report wins, losses, draws, unresolved games and reasons, split by
opponent, player and color. Draws score half. Count unresolved games as
zero and one to bound every score. Include all scheduled games. Estimate
pointwise 95% intervals by 10,000 draws of complete color pairs within
each fixed matchup. Share draws across methods. Use E0's bounded fallback
for constant endpoints. Keep the two reference scores separate. Report
the mean over the nine fixed peers and mark small matchups exploratory.

The primary practical target is a score range inside 40–60% against
**each** reference. Show where the entire uncertainty interval also
fits. Compare the locked and Standard settings on the matched held-out
games. For changed players report the mean reduction in worst absolute
distance from 50% across the two references, using the farthest endpoint
for each player. Two percentage points and a positive lower paired
bootstrap limit would support a useful aggregate improvement. Flag
incomplete evidence, more than 5% unverified or more than 20% unresolved
in any reference cell. Keep Standard as the existing option. Do not
promote or relabel individual ranks on these pointwise estimates.

Describe observable play, including opening choices, line height,
contact and playing away. Compare like settings and phases. Exclude
passes and cleanup from these move summaries. No personality diagnoses,
real usernames or identity claims. Use distinct fictional display names
and retain old game keys. Any optional trial setting needs a distinct
saved recipe. Keep the site private and unrated.

## Budget and records

The owner's limit is 24 December 2026 19:07 UTC through 27 December
19:07 UTC. Stop match work by 17:00 UTC on the 27th for final checks.
Use one RTX 3090 and CPU affinity 0–9 for all jobs, including verification.
Reuse the E4 ten-core placement. Keep source hashes, schedules, GPU startup
checks, service costs, per-move traces, signed receipts and replay results
under `runs/e3-persona-calibration-2026-12-24`. Verify the two policies
against saved browser fixtures before play. Stop for broken placement,
model or evidence checks, or a block with more than 5% unverified games
after allowing the first three failures. Report losses and failed starts.
Ask the owner before extending the time limit.
