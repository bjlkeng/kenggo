# E2: Train with only the target AI rank

Bead `kenggo-ydo.20` implements the owner's 1 December 2026 request: use the
rank of the AI profile being imitated, without an opponent-rank input. During
supervised training this is the recorded rank of the player whose next move
is the label. During play it is the selected AI rank. The existing history-16
games already hid the opponent rank, but their training could use it.

## Contract and hypothesis

The new network receives one rank ID and its validity flag. Its shared input
adapter removes the opponent slot before training, validation, assessment or
game inference. The network rejects a two-slot rank tensor. Changing opponent
rank data must not change predictions or policy updates. Keep the original
two-rank source records for provenance and rank coverage analysis; they are
not the new network interface.

Keep the existing 10% target-rank masking in fitting data as regularization and
an unknown-target fallback. Opponent ranks are always removed, irrespective of
their saved masking flags. Played profiles have a known target rank. The rank
embedding has 16 numbers; with 16 game scalars, 16 scalar-valid flags and one
rank-valid flag, the metadata vector has 49 numbers instead of 66.

The hypothesis is that aligning rank conditioning with the intended interface
can improve useful predictions and play. Improvement is not assumed. This is
one exploratory training arm, not a search over architectures, sampling rules
or training seeds. Do not bundle blunder filters, search, extra data, temperature
changes or pass correction into this comparison.

## Initialization and fitting

Start from the same E2 policy parent at lifetime update 156,252 used by the
completed [history-16 follow-up](e3_history16_games_v1.md). Preserve its unknown-
opponent function at initialization: fold the first metadata layer's contribution
from the learned unknown-opponent embedding into its bias, then remove the
opponent embedding and validity columns. Keep the remaining weights. Floating-
point predictions must agree within the tested numerical tolerance. This is a
warm start from weights previously trained with both ranks, not a claim that
the entire training lineage never saw opponent ranks.

Use the same 3,999,997 fitting moves from 18,126 games, normalizer and split
pins. Keep eight residual blocks, 128 channels and the newest 16 prior individual
moves from the common 64-slot sidecar. History contains signed, ordered action
markers and pass/valid flags, not previous board positions. Add the same 22,528
zero-initialized history parameters. Removing opponent metadata removes 2,176
first-layer weights. Full rules history and every target/future-move exclusion
remain unchanged.

Use the existing history policy-only recipe: batch 128, seed 20261129, one AdamW
reset at learning rate 0.0003 and weight decay zero, frozen value-head weights,
and 10% whole-clock masking. Shared features can still alter value predictions.
The value loss has zero weight and does not select moves.

Record interval-zero and every committed interval's separate training-monitor
and stopping-validation metrics, plus online minibatch losses and actual update
counts. An interval has 7,813 updates. Reuse the fixed 52-game training monitor
and 577-game stopping sample with their existing equal-rank/equal-game-side/
equal-valid-move aggregation. Stop at the recipe's validation plateau, 24
intervals, the first-day training cutoff or the resource boundary, whichever
comes first. No automatic retry or second training arm is authorized.

Select the minimum stopping-validation policy NLL, including interval zero;
ties favor the earlier checkpoint. Record new updates relative to the original
parent. Assessment and games require at least 7,813 **selected** new updates
and a selected checkpoint with the exact target-rank-only model configuration.
If interval zero wins, retain every curve, checkpoint and cost and stop before
assessment/games. Do not replace it with a worse trained checkpoint.

## Assessment and games

After sealing selection, reuse the same four development assessment scopes:
539 games, 120,450 positions, with 111,591 positions in 12k–1d. The new adapter
removes opponent ranks for this assessment too. This is reused development
evidence; protected confirmation and final targets remain closed.

Use the pinned Human SL and referee engines, models and rules from the completed
follow-up. Play 12k, 9k, 6k, 3k and 1k, with both agents sampling their legal
policies at temperature 1. No search, resignation or pass correction. Retain
full legality history, exact-first ending checks, empirical cleanup on clones,
saved native replay verification and original SGFs/results. Learned clocks
remain missing. Human SL retains its fixed KGS/date/clock/same-rank-opponent
context; this reference-context difference remains visible.

First run exactly ten separate cost-probe games: one color pair per rank. Probe
seeds are 2026120100–2026120104, main seeds 2026120200–2026120204 and bootstrap
seeds 2026120300–2026120304. Freeze schedules before play. Five spawn-isolated
CPU rank workers use the existing costs-only choice of 100, 50, 25 or 20 pairs
per rank, including its 1.5 cost factor and publication reserves. The target is
1,000 main games; the probe is excluded. Never increase the sample after reading
scores. If the minimum sample cannot fit, retain the probe and report that limit.

Keep every scheduled game in N = W + L + D + U. Missing games, failures and
unresolved endings stay U. Report all-game score bounds, 95% whole-color-pair
bootstrap intervals, color counts and the descriptive 40–60% parity band.
Report premature/unknown passes, lengths, truncations and referee limits.
Same-label games against this engine do not establish human ranks or the ordering
of our own rank profiles. A negative result can complete this investigation;
E2 readiness `kenggo-ydo.6` remains a separate open gate.

## New immutable allowance

The owner authorized a new maximum of three days, 16 allocated GPU hours,
216 CPU hours and 48 GiB. The sole new output is
`runs/e2-own-rank-2026-12-01`; its `resources.json` is the sole new ledger.
The fixed start is **2026-12-01T14:39:35Z**, conservatively including preparation
before the first explicit clock observation. The deadline is
**2026-12-04T14:39:35Z**. Training ends by **2026-12-02T14:39:35Z**. Reserve the
final four hours and 30,000 CPU seconds for publication and verification.

Setup, review, checks, failures, training, assessment, games and health checks
all count. An initial 1,800-CPU-second bound includes the earlier input-shape
example. The pinned `allowance.json` cannot be replaced or extended. Completed
E2/E3/history-16 ledgers, reports and pages remain sealed. This allowance does
not reopen any previous one.

Launch the exact reviewed clean source once through a separate systemd unit
with `Restart=no`, `KillMode=control-group`, a remaining-deadline `RuntimeMaxSec`
and a bounded stop timeout. Keep source unchanged while production or
verification workers are live. Account finite checks through
`python -m kenggo.own_rank_runtime`; the live writer owns the ledger. No direct
ledger editing or reset, automatic recovery, whole-study rerun or new allowance
is permitted. A necessary production recovery requires saved failure evidence,
stopped workers and fresh separate GPT-6-Astra/max review of the affected scope
and exact launch, within this same allowance.

## Review and delivery

Publish a new report, manifest and offline review with the shared learning-review
component, separate training/validation curves, selected-checkpoint provenance,
assessment scope, rank charts and all-game verified replay. Include first
scheduled verified W/L/U examples per rank and explicitly missing categories.
Preserve earlier artifacts and show their saved results as historical evidence;
different training amounts or input contexts are not a matched gain. Reconcile
final costs with a retained prepublication snapshot.

Show the requested input/code explanation and results using `html_preview` then
`html_render`, without a server. Complete a fresh separate GPT-6-Astra/max
prelaunch review and a full completion review against
`f9653ce6dc187354b58a5feb07d1d26000bfa142`, including every later change. Deliver
source and Beads under AGENTS.md; keep this bead open until all acceptance work
and review are complete.
