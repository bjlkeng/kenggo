# Selecting a single move rule per opponent

This is the fitting step for [the second personality study](e3_persona_refine_v2.md).
The input for each new stage stops at the end of the last completed
one. The selected rates and the source hashes are fixed before any
games at that stage. A recipe specifies probabilities per thousand for
sampling the policy, taking its top move, or using search with five or
eight candidates. These are per-turn probabilities at a fixed rank.

## Response to changing the rates

Treat each previous player, opponent and recipe combination as an
observation. Keep the initial 40 games, the 96 Standard games, and
the first study's 96 trial games only if they were distinct. Add
all available second-study series, counting reused controls only once.
Fit on the midpoint of each all-game score range, weighting by game
count. This midpoint is a fitting convention. We require the full range
to pass. Exclude peer matches. Neither opponent changes at evaluation.

* Use total search probability and negative sampling probability as
  predictors. Estimate separate slopes for the two references. Subtract
  within-player means first so a strong player with more search does
  not create a spurious search effect.
* Estimate a shared response from other players with rank distance
  zero, one or two, at weights 1, 2/3 and 1/3. Add a squared distance
  penalty of 2 toward slopes of 1.1 and 0.6. The search prior comes
  from earlier paired changes. The sampling prior is a working guess.
  Fit the individual slopes with a penalty of 1 toward the shared
  response. Constrain slopes to [0, 2.5] for search and [0, 2] for
  reduced sampling. Fit the intercept through that player's means.
* Check every half percentage point of search and sampling in a box
  around observed rates. Allow six more points of search in either
  direction and eight more points of sampling. Allow reduced sampling
  down to zero. Cap sampling at 55%. Include previously played settings
  even between grid points. Keep the same candidate-width rule as in
  development. A recipe must be feasible on every turn.
* Minimize the larger predicted absolute difference from 50% across
  references, adding half the observed undecided rate for each. Add
  0.02 times the sum of the absolute changes in search and sampling
  relative to the first study's selection. This slightly favors
  smaller changes among similarly good predictions. Break ties by the
  smaller change, then by lower sampling and search. Estimated scores
  guide selection only. Recheck all 34 on fresh games, even if the fit
  retains a previous recipe.

## Further checks

Report the first fresh comparison in full before interpreting repairs.
For subsequent misses, fit again using all preceding data with the same
procedure. Exclude previously checked settings and require at least
two percentage points of probability reassigned from each earlier
checked rule. No fresh check can change a previous score. Each later
result replaces the preceding result for that player, including a
worse result. Show all attempts in the report.

Use whole pairs with both colors. At the time of selection reserve
10% of remaining match time and allow 6.5 seconds per game, or a
longer time if any completed stage was slower on average. Divide this
budget equally across the remaining players and the two references.
Use up to 300 pairs per reference in the first repair, targeting 65%
of available capacity with a floor of 150 pairs. In the second repair
use up to 500 pairs. Skip a round if 150 pairs do not fit for every
remaining player. Do not modify the sample size once play begins.
The aim is to fix the limiting cases within the owner's budget.
Persistent gaps are useful evidence about where one setting may not
balance both references.
