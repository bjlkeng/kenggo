# Choose a search mix for the 50% check

Use the [eight-player protocol](e3_persona_eight_v1.md). Freeze
this fit before the first check. Treat all earlier results as
development data, including data used to select the eight players.

## Estimate the effect of search

Start with the latest results at the current settings. For Jasper
and Isla take the full check from the five-player study. For the
others start with the round robin, replacing any matchup against
a changed opponent with the latest result against that opponent.
Also include the checks behind their two engine scores, capped at
160 games per engine so the new evidence has weight. Include each
physical series from this study once. Shared games supply both seats.

Use the [previous response model](e3_persona_five_fit_v1.md).
Fit the midpoint with a different intercept for each opponent. Use
a common slope over the nine named opponents and separate slopes for
the two engines. Weight by starts, center within opponent and shrink
slopes toward 1.1 with penalty 2. Clip to 0.25–2.5. The predictor is
the player's change in search probability minus the opponent's change.
Estimate undecided rates with the same weights.

## Select the mix

Predict a score against each opponent, bounded by zero and one.
Average the eleven predictions equally for the field. Reduce the
influence of extreme small samples by adding 96 games of weight at
50% to the fitted field midpoint at the original settings. Estimate
the *change* from that point without shrinkage. Leave engine
predictions unadjusted.

Minimize squared distance of this predicted field midpoint from 50%.
Add 1.5 times the sum of squared excesses of the two reference errors
above five percentage points. An engine error is the distance of the
predicted midpoint from 50% plus half the undecided fraction. This
leaves room for game noise inside the ten-point limit. Add 0.015
times the squared change in search probability. Optimize Eve and
Gia together by summing their losses. Break ties by the larger
individual loss, total absolute change, then the signed changes in
player order.

Try five-part steps per thousand up to 120 in the direction of
the initial probe, including no change. On a miss allow either
direction up to 150 from the original mix. Keep at least 15 parts
away from a setting already checked for that player. Never change
sampling or eight-candidate search. Hold passing settings fixed
and refresh Eve versus Gia if either changes. Apply the acceptance
rules to the resulting lineup before using it in the private game.

Keep the old-versus-new comparison limited to the first check and
its matched controls. The screen is excluded. Additional checks
are selected and have no independent control. Report their evidence
separately without pooling attempts to make an interval pass.
