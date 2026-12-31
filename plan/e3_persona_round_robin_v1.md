# Can we tell same-level opponents apart?

For kenggo-kv3.2.10, freeze the [private Player mix lineup](../reports/e3_persona_refine_2026-12-27.md)
at commit `9e60ae6`. Test for repeatable play differences in games,
then separate the effect of the learned profile from the choice of
search and sampling rates. No training, tuning, promotion or changes to
the site. Keep strength and move choice separate. Names are fictional.

## Before play

Use all 12 rank inputs, 12k to 1k. At each, the ten named players,
the previous calibrated KengGo without a personality, and raw KataGo
Human SL each play the other 11. Include the two engines playing one
another. Use the [same match rules](e3_persona_calibration_v1.md),
including 19×19 from empty at 6.5 komi, full history, masked clocks
and opponent rank for KengGo, fixed controller by color, the same
search evaluator, pass audits, end checks, native replay and GPU
inference. Keep Human SL at temperature one with its own clock context.

Run eight complete rounds. Each has 66 pairings per level and two
games per pairing with colors exchanged and the same per-player seeds.
Draw fresh streams for each pair and round. Shuffle pair order across
levels. That gives 12,672 games, 16 per matchup and 176 per entrant.
Never replay an attempted game to improve a score. If a round cannot
finish, record its actual coverage, flag gaps and count any missing
scheduled scores as undecided. Use only complete rounds for paired
style comparisons.

The one-day allowance runs from 30 December 2026 at 13:14 UTC through
31 December at 13:14 UTC. Keep CPUs 0–9 and one RTX 3090. The last
study cost 4.80 seconds per start. This plan needs about 17 hours at
that pace, or 20.4 hours at 5.8 seconds. End match jobs by 10:30 UTC
on 31 December. Reserve time for common positions and verification.
Store decisions, games and costs in `runs/e3-persona-round-robin-2026-12-30`.
The previous scores cannot be used to choose matchups or extend play.

## Style in actual games

Split rounds 1, 3, 5, 7 from rounds 2, 4, 6, 8. Pool the numerator and
eligible stone moves for each of the ten existing observations in each
half per named player, including games against the two references.
Use verified decisions through move 180, including verified undecided
games. Exclude failed records from behavior estimates only. Report
denominators and missing games. Center each rate on the ten-player
mean for that level and half. Weight features, players and ranks
equally. The primary statistic is the mean product of corresponding
centered rates across halves. Positive values measure reproducible
spread. Its square root in percentage points describes a typical
persistent difference from the mean. Keep negative values visible.

Under no repeatable association, permute the ten second-half labels
together as whole feature vectors within each rank. Use 20,000 draws
and add one to both count and denominator for the upper tail. Test the
pooled association at 5%. Apply 0.05/12 across the individual rank
tests. Describe nearest-player identification by Euclidean distance
from the first to the second half, chance one in ten. Repeat separately
for moves 21–180 (contact, invasion proxy, switching and capturing).
This diagnostic includes calibration and interactions with opponents.
It cannot isolate the embedding. Highlight large trait contrasts with
the same direction in both halves. Check strength, color, reference
and fault outliers separately.

## Identical boards

Use only the two reference engines' games, so no personality generated
the test boards. On verified live histories after 4, 11, 30, 61, 100
and 151 moves, compare every named player at the same rank on the
exact same board with the same side to move. Skip missing or ended
prefixes for everyone and report coverage. The opening phase is moves
5 and 12, the rest are middle play. Keep phases and positions visible.

Measure top policy choice disagreement and total variation, half the
sum of absolute differences between move probabilities. Zero means the
same distribution. Compute the actual per-turn mixture including the
top move and one-ply search, then repeat with a common Standard mix.
Hold the profile fixed and change only the mix as a separate sensitivity
check, averaged over the ten profiles. No random draws are needed.
Use the same GPU lead for the same candidate on the same board.
Compare all 45 named pairs per level. Flag mean deployed distances
under five percentage points as potentially similar, an exploratory
guide. Report a close pair and a distinct pair, plus changes by phase.
These comparisons establish differences on sampled boards only.

## Strength and exceptions

Use one point for a win and half for a draw. Count every undecided
game first as a loss, then a win. Report both endpoints per matchup
and against the whole field. Resample complete color pairs within
opponent 10,000 times with the E0 constant-endpoint fallback for
overall scores. Use the previous 40–60% range only as context. Flag
whole-field ranges outside that band and results of at least 14 of 16
even with undecided games counted against the winner. Also flag series
over 5% faults or 20% undecided. With only eight pairs per matchup,
these are screening signals. Neither isolated extremes nor a single
tournament can establish a new rank or overturn the earlier calibration.
