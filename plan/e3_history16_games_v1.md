# E3: Owner-selected 16-move history and KataGo Human SL games

The owner accepted the earlier curves, chose **16 previous individual moves**
for now, and requested an input diagram and a substantial rank-by-rank game
sample with replayable examples. This follow-up is `kenggo-kv3.3`. Sixteen was
not one of the earlier 0/8/32/64 arms, so it needs a genuine trained checkpoint.
The choice is an owner preference, not evidence that 16 is optimal.

The owner authorized up to **three additional days**. The allowance began on
30 November 2026 at 15:36:53.653199 UTC and ends irrevocably on
**3 December 2026 at 15:36:53.653199 UTC**. Setup, training, reference play,
failures, verification, publication and review all count. The completed E2 and
E3 ledgers and pages remain sealed prior evidence. This follow-up has its own
ledger; it does not restart either earlier experiment. E2 readiness
`kenggo-ydo.6` remains separate and open.

## Model and training

Keep the [E3 history representation and data](e3_history_v1.md), with a visible
window of 16. It contains both colors and passes, ordered oldest to newest,
strictly before the predicted action. Signed move-marker planes, signed pass
flags and validity flags distinguish actions from padding. The common saved
64-slot sidecar stays unchanged. The network sees only its final 16 slots;
the rules engine retains full legality history. The
[input explanation](../docs/model_inputs.md) and [diagram](../docs/model_inputs.html)
describe this distinction.

Start from the same saved E2 policy parent at lifetime update 156,252, not a
renamed or truncated history-64 checkpoint. Preserve its normalizer, 8 blocks,
128 channels, rank conditioning and 3,999,997 fitting moves from 18,126 games.
The 22,528 added history parameters start at zero, preserving the parent's
initial predictions exactly. Reset AdamW once to learning rate 0.0003 and zero
weight decay. Use the existing policy-only history recipe, batch 128 and seed
20261129. Freeze the value head and give value loss zero gradient weight. Value
metrics remain diagnostics and cannot veto the checkpoint.

Reuse the 52-game training monitor and 577-game stopping sample. Log separate
training-monitor and stopping-validation NLL, top-1 agreement and masked value
error at interval zero and every 7,813-update interval. Keep online training
losses and scheduler state. Use the prior plateau scheduler and minimum-NLL
selection rule, breaking ties toward the earlier interval. Stop on plateau,
after 24 intervals, or before the first 24 hours of this allowance expire,
whichever comes first. Twenty-four intervals mean at most 187,512 new updates.
No automatic retry is permitted.

Interval zero remains eligible for minimum-NLL selection. If it wins, including
an exact tie, seal that selection and stop before assessment or games. Record
the selected checkpoint's new updates relative to the original parent; at least
one complete 7,813-update interval is required for admission. Finishing later
training intervals does not make an initial checkpoint eligible. Retain all
curves, trained checkpoints and costs; do not substitute a worse trained
checkpoint after seeing the scores.

Seal the selected checkpoint before opening the reused fixed development
assessment or any new games. Evaluate it on the same 539-game assessment,
120,450 positions, 111,591 in the 12k–1d scope. This is previously used
development data, not fresh confirmation. Protected confirmation and final
targets remain closed. The earlier selected and equal-update history results
stay historical evidence; this follow-up does not claim a matched training
gain against them or perform another history-window search.

## Same-rank games and cost probe

Test **12k, 9k, 6k, 3k and 1k**. For each rank, condition the learned model on
that rank and play the pinned KataGo Human SL profile with the same rank label.
The target is **100 color pairs per rank: 1,000 games**. Each block contains
two games with swapped candidate colors and independent recorded agent seeds.
One rank's worker processes its blocks in the existing alternating color order.
Five separate CPU processes may run the five ranks concurrently; there is one
outer supervised job and one ledger writer for its measured process tree.

First play exactly one separate probe pair at each rank, ten games total.
Probe seeds are 2026113000 through 2026113004. Sample seeds are 2026113100
through 2026113104; bootstrap seeds are 2026113200 through 2026113204.
Probe games remain visible and charged but are excluded from the main sample.
They estimate this matchup's cost, not which candidate or rank to select.

Before the main sample, choose the largest count in **100, 50, 25, 20 pairs per
rank** that fits the remaining time and CPU allowance. For each rank, reserve
1.5 times its complete probe-pair wall and CPU costs per planned pair, with a
600-second minimum probe cost and another 600 seconds for finalization. The
batch adds 600 wall seconds and 1,800 CPU seconds for orchestration. Retain
30,000 CPU seconds and the final four hours for publication and verification.
All five ranks use the same count. Save the decision and all schedules before
the main games start. This rule reads costs only. Never increase the sample
after inspecting win rates or intervals. If even 20 pairs do not fit, retain
the probe and record that the main sample could not be funded.

Earlier mixed panels cost about 3,443–4,441 wall seconds for 12 games, with
conservative worker CPU costs of 3,986–5,198 seconds. Those games used learned
or Human SL candidates against weak opponents, so they are only planning
context. They do not measure the new direct matchup. The saved probe replaces
that approximation before the main sample is admitted.

## Playing and scoring contracts

Use the existing full-history 19 × 19 rules, empty board, 6.5 komi, 800-action
cap and one reply of grace. Both agents sample their legal policy at temperature
1, without resignation, search-based move selection or pass correction. Keep
KataGo Human SL and referee executable/network/config/runtime pins unchanged.
KataGo uses the existing one-thread Eigen CPU build. The learned model uses
one CPU thread. No extra GPU match inference is assumed.

The input contexts differ and must remain visible. Our existing learned-agent
profile supplies its own rank, unknown opponent rank and missing clocks.
Human SL embeds KGS, the 2020-03-01 profile date, 20 minutes plus five 30-second
byo-yomi periods, and a same-rank opponent. These games are untimed, with actual
wall/CPU limits. They compare those specified profiles, not identical context
vectors or verified human cohorts.

Preserve exact-first ending checks and the pinned empirical referee on cloned
positions. Keep candidate actions unchanged. Retain native replay verification,
empirical versus exact result labels, referee costs, premature-pass judgments,
unjudgeable passes, caps, disputes and runtime failures. Never turn an
administrative stop into a draw or silently discard an unfinished game.

For each rank report scheduled N, wins W, losses L, draws D and unresolved U,
with N = W + L + D + U. Use all-game score bounds
`[(W + 0.5D)/N, (W + 0.5D + U)/N]`; resolved-only win rate is a separately
labeled diagnostic. Use 10,000 bootstrap resamples of whole color-pair blocks,
with the existing bounded Hoeffding fallback for constant endpoints. Show
color-specific counts, game lengths, latency/network calls and behavior flags.
Keep missing and unverified slots in the denominator.

For a descriptive same-rank check, show whether the entire per-rank 95% score
interval lies within **40–60%**, whether it excludes 50%, or whether the result
is inconclusive. Merely containing 50% does not establish equal strength.
These five intervals are exploratory and not adjusted for a joint claim.
They are conditional on one training seed and one engine family, not human
rank calibration, promotion or a playable-profile qualification.

## Examples, review and accounting

Keep every original SGF and result record. Offer an offline game selector and
move-by-move board replay using verified positions. Suggested examples are the
first scheduled verified win, loss and unresolved game at each rank; label
unavailable categories. This selection rule exposes varied outcomes without
choosing attractive games. Let the owner inspect all games, passes and endings.

The final review page uses the shared learning-review component. It includes
saved training and validation curves, prior-run context, fixed-assessment scope,
rank win-rate charts with uncertainty and unresolved coverage, and game
examples. Preserve earlier pages. A concise versioned report and manifest record
checkpoint and schedule pins, outcomes, exact costs and limitations. A fresh
separate GPT-6-Astra/max completion review covers all changes from
`9c42cd206170c09d3c337fa92b907b0b03460020` before closure and delivery.

The fixed subcaps are **216 CPU hours, 16 allocated GPU hours and 48 GiB output**.
The CPU cap allows five independent match workers; parallelism reduces elapsed
time, not charged CPU. GPU time covers training, assessment and checks. Each
worker has its own wall/CPU/output cap. Keep additional conservative shutdown
charges when they exceed process measurements. Small setup orchestration has a
recorded 1,800-CPU-second bound; expensive checks are measured separately.

One systemd service uses no restart and control-group termination before the
absolute deadline. Keep source clean at its reviewed launch commit while any
production or verification worker is live. Health checks use
`python -m kenggo.history16_runtime health runs/e3-history16-2026-11-30 --label <unique>`.
No training, whole-study restart, allowance reset or unreviewed recovery is
authorized by a health check. A necessary recovery needs saved failure evidence,
all workers stopped, the same remaining allowance, and fresh independent
GPT-6-Astra/max review.
