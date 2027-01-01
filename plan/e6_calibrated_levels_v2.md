# How much can B learn at each KengGo level?

[E6](go_project_plan_v0.5.md#e6-train-b-from-random-weights) · `kenggo-4cg` · Proposed study, no training yet

Train our new player B against KengGo A at **one fixed level at a time**.
Start at 12k and work through 11k, 10k, 9k, 8k, 7k, 6k, 5k, 4k, 3k, 2k
and 1k. At each level ask how much B improves, whether it can beat that
opponent, by how much, and whether the improvement carries over to other
opponents. Report results after each level, even if B loses every game.

## Two ways to learn at a level

- **Continue the same player.** For each reward, carry B's last scheduled
  checkpoint and optimizer from one level to the next. Measure B against
  each new opponent before its first update there. The entry score measures
  what B brings from earlier stages. The change from entry to exit measures
  progress during this stage.
- **Start over against that level alone.** At every level also train a
  separate copy from the same saved random initialization for the same
  number of decisions at that level. Give it a fresh optimizer. Only that
  level supplies training games. The direct 12k stage already provides this
  comparison at 12k. If the main run needed a warm-up, keep the random-start
  runs separate even at 12k. Record a failure to learn as a result.

For example, compare B on arrival at 9k, after training at 9k, and after
training only at 9k from scratch. The continuing player has had more
total practice. Show both local and lifetime decisions. To claim an
advantage from the order of opponents, compare with single-opponent and
fixed-pool runs at **equal total decisions** under E6. A local comparison
alone cannot establish that advantage.

## Which opponents count?

Freeze the public, non-persona `scratch-93756-v1` model with the
[`e4-step-tune-v1` settings](../reports/e4_step_tune_2026-12-21.md).
For every label use the recommended per-turn probabilities in the
[recipe table](../reports/e4_step_tune_recipes_v1.csv). Check against
[the app's default selection](../web/src/game.ts), including the 4k
adjustment. For example, 12k samples on 10% of moves, takes the top move
on 80% and checks up to five candidates on 10%. Simply passing a 12k
rank input to the raw policy changes the opponent. Persona variants at
the same labels would be separate experiments. These labels identify
settings. Measure the actual order of results and make no human rank claim.

Finish E2 and [E5a](go_project_plan_v0.5.md#e5a-qualify-and-freeze-the-opponent-pool)
first. Use the qualified raw pool for the initial RL pilot. Keep its
weights and scores out of this study. The calibrated opponents use bounded
search on **A's side only**. Price that work separately. Before using each
setting, verify the checkpoint, rank, mixture, candidate selection,
evaluation and sampling against the frozen implementation. Qualify it on
weak positions and whole games with missing clocks and B's rank unknown.
Pin the versions, hashes, seeds, rules, pass behavior and GPU referee.
If a setting cannot be reproduced or fails qualification, report the gap
and pause before that stage. Keep every later level visible as untested.

## Learner and rewards

Use the [learner and game contract](e6_fixed_12k_v1.md#players-and-game)
with the opponents above. B starts from random weights. It sees KengGo's
signed history of the latest 16 individual moves, with captures, passes
and padding handled the same way. Full history determines legality. Use
eight residual blocks of 128 channels, a legal move policy and a linear
value head. B gets no A weights, labels, search, rank or persona. Only B's
actions in training games against our bots enter updates.

Keep the [PPO and GAE settings](e6_fixed_12k_v1.md#training-and-checks)
and [two terminal rewards](e6_fixed_12k_v1.md#compare-two-terminal-rewards).
Use win/loss as the baseline. The second learner receives
`sign(d) × log1p(abs(d) / 5) / log1p(100 / 5)`, where `d` is B's final
lead in points including komi. Intermediate rewards are zero. Keep each
reward's full history separate. If learning stalls, first check scoring,
exploration and update diagnostics. Tune one setting at a time on
development runs. Restart any changed comparison from a common saved
start and account for the original attempt.

## Start and advance

1. Save the untouched initial B for each seed. Run the
   [independent panel sensitivity check](e0_evaluation_protocol.md#bs-validation-floor-check).
   Separately play 20 color pairs against calibrated 12k on setup seeds.
   Report both colors, verified wins, losing margins, unresolved cases,
   forfeits, caps, scoring disagreements and cost before deciding on help.
2. Follow the [direct start and warm-up checks](e6_fixed_12k_v1.md#direct-start-and-optional-warm-up)
   for the **first stage** using calibrated 12k. Above 5% verified wins,
   start directly. If unresolved games could change the decision, pause.
   If B scores at most 5% even when unresolved games count as wins,
   check the cause and price both a direct attempt and a separate warm-up
   against a qualified easier KengGo. Report the choice and any handoff
   before continuing. Both rewards use the same starting B. Mark the whole
   continuing run assisted if it used that handoff. Never insert easier
   games later or into a level-only run.
3. Before comparing, measure throughput and fix a common number of B
   decisions per stage that fits the slowest planned run. Balance colors,
   match schedules and give each learner fresh games. At 0%, 25%, 50%,
   75% and 100% save and evaluate the checkpoint. Use the last scheduled
   checkpoint to advance, including after a loss. Never advance early
   after a win or wait for a win to unlock the next level.
4. At the decision limit, cut any open games at B's turn and estimate
   their remaining value from the final observation before reset. Finish
   the update and save the state.
   Start fresh games at the next level. Never carry samples, advantages
   or unfinished games across opponents. Report instability, failed checks
   or a spending limit immediately. Resume only with qualified opponents
   and a funded schedule.

## What each report should show

Use fresh [paired matches](e0_evaluation_protocol.md#match-protocol-scores-and-intervals)
with swapped colors. Evaluate entry and exit on common blocks. Also score
the original random B and any warm-up checkpoint on the same blocks.
Plan 100 color pairs per profile at entry and exit and 20 at each interim
check. Keep setup, training, evaluation and confirmation seeds separate.

- **Current level.** Show the learning curve for each reward and start.
  Give the paired entry-to-exit change, endpoint score and percentage
  points above or below 50%. Report uncertainty, both colors, signed
  margins, scored-game coverage and referee sensitivity. Distinguish B
  arriving ahead from B overtaking the opponent during training.
- **Other levels.** Add a row for each stage endpoint to a table with
  all 12 opponents as columns. For each earlier opponent, play both
  today's B and B as it was when it left that stage against the same
  opponent on matched blocks. A decline suggests forgetting. Test the
  next level before training there to see what transfers. Price the table
  up front. If necessary, predeclare a smaller schedule covering the
  current, earlier and next levels. Mark every unplayed cell explicitly.
- **Independent play.** At every checkpoint compare B with its original
  random start on the frozen E0 panel. Also report differences from the
  handoff and current A where applicable. Keep these games out of training.
  Reserve the final panel for E7. Track passes, lengths, caps, unresolved
  games, local replies, captures, self-atari and diversity. Include replays.
  Treat resemblance to human moves as a separate question.

Count every scheduled game. Include unresolved outcomes as losses and
wins for the score bounds. Apply E0's paired block intervals and fallback
for constant scores. Report descriptive 95% intervals. If the lower
confidence limit for B's exit score exceeds 50%, report evidence that B
beats that setting for this seed. Treat this result as exploratory.
For improvement use the interval on the **paired gain**. A flat curve
at a fixed budget leaves the ultimate ceiling unknown. Keep E0's
five-percentage-point independent gain and behavior limits for learning
and comparing methods. Confirmation needs three fresh training seeds,
reserved blocks and E0's adjustment for all planned claims across levels
and rewards. Never pick a winner from many unadjusted intervals.

Save local checkpoints, game records, versions and cost ledgers. Use the
[shared review page](../docs/review_pages.md) with separate training
losses, validation scores and critic errors, earlier results, masks,
averaging and missing measurements. Plot against learner decisions and
total allocated GPU-hours. Report each stop as well as each completed stage.

## Cost and timing

Only one-core preparation while calibration is running. Wait for the
owner to release the machine. No automatic training or match launch.

The [48 GPU-hour E6 pilot](e0_budgets_and_handoff.md#pilot-allocations)
is a single cap across the raw pilot, checks, tuning, validation and
failures. The earlier 12k proposal grants no extra hours. Use pilot costs
to budget the calibrated study separately. Include qualification, both
rewards, any warm-up, fresh starts, opponent and referee work, all
evaluation blocks, retries, idle reservations and shutdown. Price each
stage and the cumulative total before committing resources. Show what
can run now and what must wait. If only part fits, retain the full list of
levels and report the remaining comparisons as unmeasured.
