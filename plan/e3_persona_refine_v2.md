# Repairing misses in the private opponent lineup

For kenggo-kv3.2.9, start from `0e93786` and the [first calibration](../reports/e3_persona_calibration_2026-12-24.md).
We want one playable move rule per personality with the complete score
range inside 40–60% against **each** reference. Test whether fitting
both move sampling and search rates improves balance. A player uses the
same probabilities on every turn, independent of opponent, color and
score. Keep each embedding, level, checkpoint and search evaluator
fixed. No new model training, rank relabeling or strength claims about
humans.

## What counts

Keep the 86 earlier passes and their evidence. Revisit all 34 misses
against raw KataGo Human SL and earlier calibrated KengGo at the same
rank input. The previous games, including the earlier check, are now
development evidence for these 34. Don't choose a previous result
because it happened to pass. Same-level peer play remains descriptive
and is outside these two targets. Old peer results only apply to the
earlier lineup.

Use the same [match protocol](e3_persona_calibration_v1.md), 19×19 from
empty, komi 6.5, color pairs, masks, full history, inference on the GPU,
one-move search and E1 pass and ending checks. A win scores one and a
draw half. Count all undecided outcomes as losses and as wins for the
two score endpoints. No dropping faults or replaying for a better
outcome. Flag a reference series above 5% unverified or 20% undecided.
Require both ranges and both quality checks to pass. Report counts,
colors, faults and the wider uncertainty intervals separately.

Our primary measure is how many of 34 pass on their **first** fresh
check. Also estimate the change in error against the previous setting
on matched controls. Use the farther endpoint's absolute distance from
50%, averaging equally over both references and players. Require at
least two percentage points of mean improvement, a positive lower
paired 95% limit and no increase in mean error for either reference
to call the aggregate change useful. Report individual regressions.
Use 10,000 resamples of whole pairs within each matchup, sharing draws
across matched settings. Use the E0 fallback for constant endpoints.
Pointwise intervals describe one model and the fixed engines.

## Decisions before play

1. Estimate a starting search rate from the previous screen and fresh
   series. Count each distinct series once. Map observations back to
   Standard using a prior response of 1.1 score points per point of
   search, informed by the earlier paired changes. Use 40 games of
   weight per reference for the other nine players' average at
   Standard. Aim for 50% averaged across references.
2. Play three settings for each miss. Probe 6.5 points either side of
   the starting estimate, switching to extra sampling if less than
   zero search would be needed. Also probe a mix with more sampling
   and search to distinguish their effects. Prefer changing five
   candidates at 12k–4k and eight at 3k–1k, as in the
   [E4 study](e4_wide_search_v1.md). Use 24 paired starts per setting
   and reference with common seeds and alternating order. These 9,792
   games are for fitting only.
3. Fit a regularized local response to both rates with separate
   estimates per reference. Choose a single mix near the best measured
   region to center both scores. Record the coefficients, constraints,
   exact selection algorithm and proposed recipes **before** the first
   fresh game. Keep the selected rates within the supported probability
   range. Do not use a game-level lottery between strong and weak play.
4. Freeze 150 new pairs per reference and player, plus the previous
   setting on the first 50 pairs with identical seeds and colors.
   Alternate order. If the settings agree, reuse the identical games.
   Use all 300 games per reference for the practical target, the first
   100 only for the matched comparison. At most 27,200 games.
5. Allow up to two further fitting rounds for misses only. Freeze all
   passes. Fit using all earlier observations, including the failed
   checks. Each further check needs a distinct, newly fitted rule and
   fresh seeds. Keep every attempt visible. Fix the number of pairs
   before the first game in a round, using time remaining, with at
   least 150 pairs per reference and player. Never inspect results to
   decide when to stop a series. Report these as sequential repairs,
   separate from first-check performance. The resulting lineup is
   selected across rounds and cannot establish independent success on
   all 120 simultaneously. No changes to rated or public play.

## Resources

The owner extended the original 27 December 2026 19:07 UTC deadline
by up to 72 hours. Use one RTX 3090, ten workers with all processes on
CPUs 0–9, and the same E4 ten-core placement. Budget new matches only
through 30 December 14:15 UTC to leave time for checks. Expect about
4.8 seconds per game based on the earlier run. For later rounds allow
at least 6.5 seconds per game and a reserve. If a round cannot fit,
report the remaining players and request more time before extending.
Keep source pins, plans, game files, verification, costs and new
reports under `runs/e3-persona-refine-2026-12-27`. Preserve the prior
study, game identifiers and old saved recipes.
