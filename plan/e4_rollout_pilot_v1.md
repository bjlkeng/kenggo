# Short policy-guided search against KataGo Human SL

Bead `kenggo-0nb.4` implements the requested best-of-shortlist experiment.
Use the [selected target-rank checkpoint](../manifests/e2_own_rank_v1.json)
and the [frozen pilot settings](../configs/e4_rollout_pilot_v1.json). The
formal [E4 fixed-search study](go_project_plan_v0.5.md#search-contract)
has a separate outcome-value gate and a different, sampled root rule.
This pilot explores one 12k setting and one external opponent. E2 readiness,
profile qualification, and protected confirmation and final samples stay separate.

## Choosing a move

At each turn start a fresh tree. Rank legal actions, including pass, by
the learned policy. Give each of the top three a simulation before revisiting
one. The tree keeps visit counts and mean estimated point leads. Revisit
branches using their mover's mean lead plus a policy-weighted exploration
bonus of 12 points times the normalized shortlisted prior times the square
root of parent visits divided by one plus branch visits. An expansion plays
out the remaining plies by sampling the learned policy at temperature one.
The three-ply horizon includes our candidate, their reply and our response.
The played action has the highest mean lead for the real mover. Ties go to
the higher prior, then the lower action index.

Each branch uses the ordinary full-history rules state. The human-move
network sees its 16 previous moves and missing clocks. Both imagined colors
use the fixed 12k mover setting. A separate one-visit ordinary KataGo query
estimates White's score at a leaf. Exact two-pass scores take precedence.
An uncertified two-pass branch uses the estimated lead immediately before
the second pass; a truncation uses its saved board. These estimates guide
imagined moves only. The match runner judges the actually played game by
the existing exact-first and empirical cleanup protocol. The scorer and
Human SL share the engine binary and ordinary main weights; Human SL chooses
moves with its separate human-policy network. The learned value head is unused.

## Frozen comparisons

Play raw temperature-one sampling, policy argmax, and 3, 6 and 12 simulations.
All five use the same checkpoint. Compare against one pinned raw Human SL
12k profile with its usual KGS, date, clocks and 12k opponent context. Six
independent pairs of player seeds each supply both colors for all five
settings, for 60 scheduled games. Freeze the complete schedule before play.
Keep every scheduled slot. Count missing, unverified and infrastructure
failures as unresolved. Report W/L/D/U, the range obtained by treating U
as loss or win, and 95% intervals from 10,000 whole paired-block draws.
Use the project's conservative bound for constant endpoints. Compare each
search budget with raw sampling and with greedy selection on the same blocks.
This small pilot can detect only large differences.

For imitation use previously exposed human 12k rows from the two 6.5-komi
development cohorts in the [rank diagnostic inputs](../manifests/e2_rank_diagnostic_inputs_v1.json).
Within each game take up to four rows in SHA-256 order of
`kenggo-0nb.4:v1:` followed by the row key. Freeze the list and replay the
original prefix. Evaluate every arm with the match clock masks. Report
agreement with the recorded move, weighted equally by game within cohort,
then equally by cohort. Use the same game bootstrap draws for all arms.
Report raw sampled and expected agreement separately. A deterministic choice
assigns zero probability to moves it omits, so use recorded-move agreement
for comparisons across all five agents.

For follow-up only, flag the cheapest search budget whose lower paired
match-gain bound exceeds +5 percentage points versus **both** controls,
whose lower paired agreement bound versus greedy is at least −5 points,
and whose full scheduled games and imitation rows pass verification without
runtime failures. Cheapest means lowest mean search decision CPU time if
available, otherwise fewest simulations. Report all estimates even when
no arm clears that rule. A 95% match-score interval wholly within 40–60%
is descriptive parity against this one engine. Human rank requires human
opponents. Report decision latency, prior mass, policy forwards and scorer
queries separately.

## Resources

Use a separate CPU-only allowance of 12 CPU-hours, five elapsed hours and
2 GiB. The initial run starts conservatively at 20:40 UTC on 2 December
2026 and ends by 01:40 UTC on 3 December. The previous study charged
about 185 CPU seconds per game for its raw panel including replay.
Reserve 3,600 CPU seconds for preparation, routine checks, review and
delivery. Run six separately bounded match blocks with at most 4,800 CPU
seconds each and a separate 900-second imitation job. Reserve the balance
for verification, publication, shutdown and conservative accounting. Stop
at the limits, retain failed attempts and preserve all prior allowances.
