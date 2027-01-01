# Select and check field settings

Use the [five-player protocol](e3_persona_five_v1.md). Freeze this
procedure before the first fresh check. The prior tournament selected
the five names, so treat its scores as development evidence. Keep
the controls and every failed attempt visible.

## Fit

For each player, fit a separate slope for the nine peers together,
Human SL and KengGo. Give each opponent its own intercept. Use the
midpoint of the score range for fitting only. Weight by actual games,
including undecided starts. Use the previous field, the earlier
deployed check against each engine (up to 96 games of weight per
engine), and every new physical series through the last completed
stage. Count identical reused controls only once.

The predictor is the change in the chance of searching five moves,
minus the rival’s change. This second term matters for Amir and Isla.
Subtract each pairing’s weighted means, then fit one slope per panel
with a squared penalty of 2 toward the earlier working response of
1.1. Clip the slope to 0.25–2.5. Predict from the weighted mean for
each opponent, clipping predicted scores to [0, 1]. Estimate each
undecided rate using the same weights.

At each setting, estimate error as the absolute distance from 50%
plus half the undecided rate. Apply this to the two engines separately
and to the equal-weight field. Minimize the largest of the three
errors plus one quarter of the field error and 0.02 times the absolute
probability moved from the deployed mix. Optimize the two 8k players
jointly by minimizing their sum. Break ties by the worst individual
loss, then total change, then signed changes in player order.

Check steps of 0.005 from the current mix through +0.10 for the four
low scores and −0.10 for Amir. Permit no change. In a further round
allow shifts from −0.12 through +0.12 for misses, always relative to
the original mix. Retain nonnegative weights and require at least
0.02 change from each earlier checked setting for the active player.
Hold the other players at their latest checked settings.

## Confirmation

Compare the full fresh check with the criteria in the protocol.
On matched comparisons count an unchanged game for both settings.
Include the direct Amir–Isla matchup with both players at the
respective lineup’s settings. Match streams and colors exactly.
Estimate uncertainty for average improvement by drawing the same
color-pair indices for both settings and for both players in that
shared series. Require a positive lower 95% bound as well as two
points of mean improvement to claim a useful field gain. Take no
gain credit for a score selected from multiple rounds.

If needed, lock a further check using only prior data. For a player
whose mix is frozen but whose 8k rival changes, replace just that
matchup with its new 28 pairs. Report this explicitly. The last
check governs, even if it is worse. Require a pass for both members
before applying changes to the 8k pair. Preserve the live settings
for a failed player. Do not infer full-lineup certification from
these targeted checks.
