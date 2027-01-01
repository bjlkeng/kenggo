# Can a learner outgrow one fixed KengGo opponent?

**Scope updated before training.** Follow the [study of all 12 calibrated
levels](e6_calibrated_levels_v2.md). It replaces this draft's raw 12k
target, sequence and budget proposal. The learner and return calculations
below still apply.

31 December 2026 · [E6](go_project_plan_v0.5.md#e6-train-b-from-random-weights) · `kenggo-3m8`

Train a new player, B, against one frozen version of KengGo, A. Start
with A's **12k input, raw sampling, temperature 1 and no persona**. How
often can B beat that exact opponent? How much of the gain carries over
to other players? Does it learn to follow local exchanges and end games
sensibly? The label identifies a model setting. Human rank, the browser's
mix of search settings and other 12k profiles need separate evidence.

This experiment starts with E6's single-opponent comparison. It adds a
logarithmic final score reward alongside the original win/loss control.
Save the opponent pool and changing difficulty comparisons for later.
During machine calibration only one-core preparation is authorized. No
training, GPU checks, match jobs or automatic launch when calibration ends.

## Players and game

Use empty 19 × 19 boards, 6.5 komi, untimed play, balanced colors and
[the shared rules](e1_game_and_data_contract.md). Finish E2 readiness
and [E5a qualification](go_project_plan_v0.5.md#e5a-qualify-and-freeze-the-opponent-pool)
before E6 play. Test weak positions, passes, scoring, caps and full games
with B's rank unknown. Pin A's checkpoint, context, encoding, sampling,
rules and referee. Stop if 12k fails qualification. Later calibration or
a new A checkpoint cannot change a running comparison.

Use KengGo's **eight residual blocks and 128 channels** with its
[move encoding](../docs/model_inputs.md). Use the newest 16 individual
moves from the 64-slot record, oldest first within that window. Both
colors count. Keep each signed move marker even after capture, signed
pass flags, left padding and validity flags. Compute legality from the
entire game. Check parity on the opening, captures and passes. Verify
history receives gradients and measure sensitivity to recent moves after
learning. Older slots must have no effect with board and legality fixed.

Initialize B from scratch. Share its trunk between 361 board logits plus
pass and a scalar critic that predicts expected reward. Use a linear
critic output for both runs because log rewards can exceed one. Mask
ranks and clocks. Omit personas, imitation, human labels, timing, search
and resignation. Fit any input statistics on training rollouts alone and
freeze common preprocessing. B never receives A's parameters, move
targets or value estimates. Only B's decisions enter policy updates.

## Compare two terminal rewards

Let `d` be B's final lead in points. Divide the saved White-minus-Black
half-points by two and reverse the sign when B plays Black. Komi is
already included. Both experiments give zero on every intermediate step.

| Mode | Reward on a resolved score | Meaning |
| --- | --- | --- |
| `win_loss` | `sign(d)` | Maximize the chance of winning |
| `log_margin` | `sign(d) × log1p(abs(d) / 5) / log1p(100 / 5)` | Give progressively less weight to each additional point |

The [return calculations](../src/kenggo/rl_returns.py) use `log1p(x)`, which
means the natural log of `1 + x`. The five-point scale controls sensitivity
near a close finish. The denominator makes 100 points worth one.
At 10, 90 and 100 points the rewards are about 0.361, 0.967 and 1.000.
Losses mirror wins. These are scale examples. Games at 6.5 komi finish
on half-points. Avoid clipping so large early losses remain distinct.
Scoring more points can encourage taking risks with a safe lead or
settling for a small loss. Measure wins under both objectives.

Leave the rules engine's result and its win/loss boundary intact. Apply
the transformation only to B's training targets. Use certified scores
or the accepted [empirical ending](e1_empirical_endgame_contract_v2.md)
from the 128-visit cleanup when both referee budgets agree on the winner.
Retain both scores and report their absolute gap and its effect on the
reward. Keep referee moves out of play and history. Never infer a margin
from a resignation, forfeit, cap, failed judgment or intermediate estimate.

## Training and checks

One step covers B's action and A's reply unless either ends play. When B
plays White, reset includes A's opening. Use B's perspective throughout.
For each uninterrupted segment, generalized advantage estimation (GAE)
uses `delta = reward + next_value - value` and works backwards with
`advantage = delta + lambda × next_advantage`. The critic target is
`value + advantage`. Use discount 1. Stop the recursion at every segment
end. A true ending has next value zero. At a rollout cut or administrative
cap, use the saved final B-to-move observation before any reset. The
[saved capped game](../src/kenggo/go.py) permits no actions. Use a
value-only path and verify it sees the final board, mover and history.
Never enable another move to obtain a value.
Keep invalid trajectories and reject the whole collection before updating
on any unresolved ending or fault.

Use synchronous parallel collection and clipped proximal policy
optimization (PPO). Sample B's legal moves at temperature 1. Start
with four CPU workers managing four games each. Batch by model on one
RTX 3090. All neural work including adjudication follows the
[GPU policy](../docs/gpu_workspace.md#neural-network-inference). Measure
completed games, decisions, usable endings, memory, waiting and GPU-hours
before changing concurrency. Keep B fixed during collection. Check legal
masks and recompute stored action log probabilities before each update.
Discard that batch after the update epochs.

| Initial choice | Setting |
| --- | --- |
| Optimizer and learning rate | Adam, 0.0001 |
| Decisions per collection, minibatch, epochs | 4,096, 256, 4 |
| PPO clipping, entropy weight, critic loss weight | 0.2, 0.01, 0.5 |
| Gradient norm limit, advantage normalization, sampling temperature | 0.5, enabled, 1 |
| GAE | Start at 0.95. Compare with 1 on complete games under one frozen policy per collection. |

Check signs, final observations, returns and action probabilities on
fixtures. Demonstrate learning on a small separate task. Discard its
weights. Track entropy, policy change (KL divergence), clipping, gradient
norms and critic error. If updates stall or become unstable, check rules,
scoring, returns and exploration first. Change one setting at a time on
development data, record the symptom, old and new values, seed, cost and
decision, then freeze common settings. Keep 0.95 if the comparison is
inconclusive. A change during a matched comparison ends that comparison.
Keep the evidence and restart both arms from the same saved start only
if the remaining budget permits.

## Direct start and optional warm-up

1. **Report the starting point.** Save the random B checkpoint. Run the
   [independent sensitivity check](e0_evaluation_protocol.md#bs-validation-floor-check)
   and freeze that panel before training. Separately play 20 color pairs
   against the target on setup seeds. Show wins, losses, unresolved cases,
   caps, scoring gaps and cost by color. Check signs, endings and passing
   before attributing uniform losses to difficulty. Stop and investigate
   faults and forfeits before using this check to choose a route.
2. **Prefer the direct run.** If more than 5% of all target games are
   verified wins, start both arms directly against 12k. Even if B loses
   every subsequent game, keep the target fixed. If the lower score is at
   most 5% and the upper exceeds 5%, stop and report the uncertainty.
3. **If the upper score is at most 5%, report the obstacle first.** A
   spread of valid losing margins may still teach B. Report that spread
   and the estimated cost of trying the direct comparison before deciding
   on assistance. Never mix easier games into a direct run. If a separate
   warm-up is chosen, screen qualified easier KengGo checkpoints in a
   recorded order on 20 fresh pairs each. Use the first with a conservative
   score range wholly inside 5–95%. If none qualifies, stop. No random
   opponent, human examples or self-play substitution.
4. **For an assisted run**, predeclare a common warm-up limit in learner
   decisions and its cost. Train one shared B with win/loss rewards.
   Evaluate on fresh target pairs at half and all of that limit. Switch
   at the first check with over 5% verified wins in 20 pairs, or stop
   at the limit. Save and report the handoff checkpoint, all opponents,
   decisions, scores and cost. Start both rewards from that same B with
   fresh optimizers. From then on B plays only the fixed 12k target.
   Label the entire lineage assisted. Compare against both the handoff
   and random start. Never count it as a direct result.

In both routes freeze matched numbers of B decisions from measured costs,
a common schedule of opponents, colors and seeds, and independent random
streams for the two players. Give each policy fresh experience. Keep all
evaluation games out of learning. Report at the route decision, any
handoff, each checkpoint and any stop. Avoid changing the opponent after
a success or tuning on the final panel.

## How far did B get?

Save checkpoints at 0%, 25%, 50%, 75% and 100% of target training.
Use the last scheduled checkpoint for the main comparison. Use fresh
paired games with swapped colors, disjoint from training and setup.
Plan 20 pairs per profile at interim checks and 100 at the endpoint,
with matched baseline blocks as in the
[evaluation protocol](e0_evaluation_protocol.md#match-protocol-scores-and-intervals).
Freeze the feasible schedule before comparing. Keep every scheduled
game, with unresolved games counted as losses and wins for the two
bounds. Use E0's paired whole-block intervals and constant-score fallback.
Report results for each reward even if one fails. The win/loss arm is
the primary head-to-head test. Treat the log arm as exploratory.

- **Head to head.** Report B's score against A and its excess over 50%
  in percentage points, with 95% intervals, by color and overall. A 95%
  lower confidence bound above 50% at the endpoint supports beating
  that opponent for this seed. Otherwise report uncertainty. Show median
  signed point margins and coverage for scored games separately.
- **Transfer.** Evaluate B, its starting checkpoints and A against the
  same independent validation panel. Report B minus A and B minus its
  random start. Keep E0's five-percentage-point useful gain, uncertainty
  and complete-game limits for learning and for comparing reward arms.
  Prefer win/loss absent a supported advantage for log margin. A head-to-head
  win alone cannot establish broader strength. Reserve final testing for E7.
- **Behavior.** Track passing, caps, unresolved games, lengths, local
  replies, captures, self-atari and diversity. Inspect game replays.
  Any comparison with human development games is evaluation only. Separate
  these results from strength. A single seed is exploratory. Confirmation
  requires a new three-seed budget and E0's multiple-comparison rules.

Save local checkpoints, seeds, code and profile hashes, game records and
resource ledgers. Plot by learner decisions and allocated GPU-hours.
At each checkpoint save separate training policy and value losses and
validation match scores and critic errors against realized returns.
Mark unavailable measurements and explain averaging, masks and coverage.
Use the [shared review page](../docs/review_pages.md) for the results,
including earlier runs, opening maps and replayable examples.

## Proposed costs when the machine is free

The proposed starter allows up to two separate GPU-hours for opponent
feasibility, then up to 16 of the [48 E6 GPU-hours](e0_budgets_and_handoff.md#pilot-allocations).
Use six for checks and GAE, two per reward from the reserve and six
for setup and validation. That leaves 32 in E6 if all 16 are spent.
Include opponent and referee inference, idle reservation, tuning,
failures and shutdown. These are limits for a future decision. They
guarantee neither qualification nor a feasible comparison. Price any
remaining E5 work, assisted start or extension separately before launch.
Stop and report the shortfall if the matched run cannot fit.
