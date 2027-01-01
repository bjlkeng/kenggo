# Calibrate the five field outliers

For kenggo-kv3.2.11, start at `45d45a8` with the deployed
[Player mix](../reports/e3_persona_refine_2026-12-27.md). The
[round robin](../reports/e3_persona_round_robin_2026-12-30.md)
flagged Jasper (12k), Amir and Isla (8k), Jamie (7k) and Casey (6k).
Their observed ranges missed 40–60% against the eleven-player field.
Their confidence intervals still overlap it. Test whether a modest
transfer between the top move and search brings the observed scores
back into range while preserving both references. Keep rank, player
vector, network, sampling rate, search evaluator and the other 115
settings fixed. No model training, human-rank claim or public release.

## Target and comparisons

Give a win one point and a draw half. Compute a lower and upper
endpoint with every undecided game counted as a loss and then a win.
The main score averages all eleven opponents equally, even when the
two engines get more games. Count overlaps with 40–60%. Aim for all
five. For the private lineup require both endpoints inside that band
for the field, raw KataGo Human SL at temperature one, and the earlier
calibrated KengGo without a personality, separately. Reject a panel
above 5% unverified or 20% undecided. A player always uses one mix.

Report first-check success separately from any further fitting.
Compare against the old settings on the same starts. Report the mean
change in worst-endpoint error from 50% on that matched field. Two
percentage points is a useful improvement. A passing setting can
restore coverage without proving an improvement over the old one.
Count a shared Amir–Isla game once and score both perspectives. For
pointwise intervals resample entire color pairs 10,000 times within
opponent, with matched variants resampled together. Use the E0
constant-endpoint bound and account for unequal sample sizes.
Keep the two 8k players together when resampling their direct games.

## Games and fitting

Use the [existing match contract](e3_persona_calibration_v1.md).
Start empty on 19×19 at 6.5 komi. Preserve masks, full history, GPU
inference including scoring, pass checks, native replay and SGFs.
Use fresh seeds by stage, pairing and repeat. Within each pair swap
colors with fixed player streams. Shuffle pairs and alternate variants.
Never replay a started assignment. Keep faults and truncations.

1. Screen the current lineup and two alternatives. Swap 40 and 80
   parts per thousand of greedy play into five-candidate search for
   the four low scores. For Amir move 50 and 100 the other way.
   Use six pairs per peer and 24 per engine at each setting. This
   costs 3,024 games. The two 8k players change together.
2. Fit search response for peers and each engine separately. Pool
   earlier and new observations only for fitting. Use the methods
   and bounds in the fitting record frozen before the fresh check.
   Optimize the two 8k choices jointly. Include the current setting.
3. Lock one lineup and check 28 fresh pairs per peer and 160 per
   engine. Run the original lineup on the first 12 pairs per peer
   and 60 per engine with identical seeds and colors. Reuse games
   only if both participants have the same settings. At most 7,920
   starts. These independent games determine first-check success.
4. Allow at most two further rounds for misses. Fit again on all prior
   observations, require a different setting and freeze it before
   play. Use 28 new pairs per peer and 150 per engine. Refresh the
   shared 8k matchup for both players if either changes. Preserve
   every previous check. Stop a stage before play if all assignments
   cannot fit. No early stopping on scores. If a check misses, report
   it, including any residual uncertainty. Keep earlier saved games
   playable. Limit any confirmed changes to the existing private game.

## Budget and recovery

Start 31 December 2026 at 14:49 UTC. The hard wall limit is 1 January
2027 at 14:49 UTC. End games by 12:20 UTC to reserve time for checks
and review. Use cores 0–9 and one RTX 3090. The tournament took 4.78
seconds per start. The first two stages need about 14.5 hours at
that rate or 18.3 hours at six seconds. Reserve ten minutes and allow
at least six seconds per game, or the observed active rate if slower,
before starting a further stage.

Use short batches with fresh CUDA processes and the original timing.
In case of interruption seal the partial evidence, verify signed games
by native replay, count every unsigned start as unverified and
undecided, and continue only untouched assignments. Preserve prior
profiles, receipts, code, costs and the complete schedule locally in
`runs/e3-persona-five-2026-12-31`.
