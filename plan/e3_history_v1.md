# E3: Does recent move history improve move prediction?

The owner authorized this study on 28 November 2026 under one allowance of at
most three days of wall-clock runtime. It addresses `kenggo-kv3.1` and the
[E3 history decision](go_project_plan_v0.5.md). The exploratory study may proceed
while E2 readiness (`kenggo-ydo.6`) remains open. It cannot qualify an opponent,
establish playing strength, or assign a human rank.

## Question and representations

The current network sees the current board, legal moves, ranks and masked game
metadata. The rules engine already retains the full history needed for legality.
These are separate contracts: this study changes only the network inputs.

Compare **0, 8, 32 and 64 previous individual moves**, including both colors and
passes. Each visible lag has a plane marking the move location with +1 for the
current mover and −1 for the opponent. Separate signed pass indicators and
validity bits distinguish passes from start-of-game padding. Histories are
right-aligned and strictly precede the predicted move. An old move marker remains
present after its stone is captured. These are ordered move markers, not stacks
of historical board positions.

This follows the simple-representation-first E3 plan and the pinned KataGo
reference's use of recent locations and pass indicators. KataGo's
[Human SL guidance](https://github.com/lightvector/KataGo/blob/92ee95c0a4b25fec214da00951ab69e97e207729/docs/Analysis_Engine.md#human-like-play)
recommends retaining recent move history for imitation. Its
[input implementation](https://github.com/lightvector/KataGo/blob/92ee95c0a4b25fec214da00951ab69e97e207729/cpp/neuralnet/nninputs.cpp#L2312)
has up to five recent move-location features with pass indicators. This motivates
our hypothesis; it does not establish that longer windows help our smaller model.
KataGo has additional features and a different training history, so its saved
results remain external context, not a matched architecture comparison.

A separate convolution and metadata projection add the history features before
the inherited trunk's first normalization. Both start at zero. All four arms
therefore start with exactly the parent's predictions. The zero-history control
adds no history parameters. Report each arm's parameter count and actual cost;
longer windows add capacity as well as information. A Transformer or board-stack
experiment would introduce another representation and its tuning. Neither is
part of this first bounded study.

## Frozen data and training controls

Use the selected `lr-1e-3` interval-4 checkpoint from the
[completed policy study](../reports/e2_policy_tuning_2026-11-26.md), at lifetime
update 156,252. Keep its 8-block, 128-channel rank-conditioned trunk and scalar
normalizer. The machine-readable [configuration](../configs/e3_history_v1.json)
pins the parent payload manifest, training config and provenance.

- Fitting: the same 3,999,997 moves from 18,126 games. No downloads, corpus growth,
  new fitting sources or normalizer refit.
- Training monitor: the same 52 games and 11,273 positions.
- Stopping validation: the same 577 games and 125,998 positions, including
  124,851 positions in the 12k–1d reporting scope.
- Fixed assessment: the same 539 games and 120,450 positions, including
  111,591 positions in scope, split by population/unseen-account role and
  0.5/6.5 komi. This development sample was used in earlier studies. It is not
  fresh confirmation data.
- Protected confirmation/final targets, exclusions, game roles, label masks,
  full legality history and player/value perspectives stay unchanged.

Prepare a common pinned max-64 history sidecar. Recover moves from admitted,
complete game sequences, checking contiguous plies, source identity, membership,
action counts and ordered row keys. A target's history must not contain that
target or later actions. Preserve row order across shard boundaries. Diagnostic
wrappers retain their original pinned sample and normalizer. Every arm reads the
same sidecar and diagnostic pins; the model exposes only its declared window.

All arms reset AdamW once, use seed 20261129, batch size 128, learning rate
0.0003, weight decay zero and the same uniform shuffle of fitting move rows.
Rank and game-side weighting apply to evaluation, not training sampling. Training continues
all inherited policy/trunk parameters. Value loss has zero gradient weight and
the value head is frozen. Value metrics are diagnostic only, with no veto.
The migration restores a common saved random state after allocating new layers.
Strict checkpoint resume preserves each arm's optimizer, sampler, random state
and history configuration.

One interval is 7,813 updates, approximately one million move presentations.
Record training-monitor and stopping-validation NLL, top-1 agreement and masked
value error at interval zero and after every complete interval. Preserve online
training losses, learning rates, checkpoints and incomplete attempts. Interval
zero is evaluation, not additional training.

Run one sequential rotation of the active arms per interval, rotating the first
arm each time. Reduce learning rate by 0.3 after two intervals without an NLL
improvement of 0.002, down to 0.000001. Stop each arm after at least eight intervals
and six intervals without such improvement, or after 48 intervals. Admit the
next cycle only when the shared budget can fund all its active arms plus reserves.
An interrupted arm stops the training phase; there are no automatic retries.

## Selection, comparisons and promising directions

Select each arm's checkpoint by minimum raw stopping-validation NLL, breaking
ties toward the earlier interval. NLL measures probability assigned to recorded
human moves; top-1 agreement measures how often the most likely move matches.
Select the study candidate by the same NLL rule, breaking cross-arm ties in the
fixed 0/8/32/64 order. Assessment does not change that choice.

Before opening assessment predictions, also seal the greatest fully committed
interval shared by all four arms. Assess the original parent, each selected arm,
and those four equal-update checkpoints. Reuse an assessment when its checkpoint
is identical. This provides both a practical best-checkpoint comparison and a
comparison with equal training exposure. Show realized updates, presentations,
parameter counts and costs beside the independently stopped results.

Use paired differences on identical saved positions. Retain the existing
equal-rank, equal-game-side, equal-valid-move weighting and game/account-aware
uncertainty. Default reporting scope is 12k–1d; explicitly show excluded rows,
masked labels, missing ranks and unsupported intervals.

The primary development scope is unseen-account 6.5 komi. A history window is
**promising for confirmation** only when both its selected and equal-update
comparisons against the continued zero-history control meet all these rules:

- Agreement gain is at least 0.005 (half a percentage point), with an available
  95% interval whose lower endpoint exceeds zero.
- NLL point change is at most zero and its available 95% upper endpoint is at
  most 0.02.
- No assessment scope has a clear NLL regression (95% lower endpoint above
  0.02) or clear agreement regression (95% upper endpoint below −0.005).

These three candidate screens use one seed and are exploratory. They are not
multiple-testing-adjusted confirmation or a promotion rule. Rank-specific
effects, if inspected, remain descriptive with their support visible. No common
trained interval means the matched training comparison is unavailable. Three-seed
confirmation is required before any promotion claim. An inconclusive or negative
result can complete the history decision.

## One runtime allowance and completion

Launch one controller into `runs/e3-history-2026-11-29`. Its first production
action fixes the UTC launch time, monotonic anchor and immutable deadline
259,200 seconds later. Preparation, readiness, training, evaluation, failures,
publication, health checks and final verification share this allowance. Earlier
E2 costs are pinned as prior context and are not charged again or reset.

Reserve the final **eight hours** for assessment, publication, verification and
review. Training therefore ends no later than launch plus 64 hours. Bound
allocated GPU time at 72 hours, summed CPU work at 108 hours and output at
96 GiB. Keep at least 30,000 CPU seconds, 18,000 allocated GPU seconds and 8 GiB
available for finalization. Each worker also has a wall/CPU/output cap and a
checkpoint/shutdown reserve. A user systemd service with no restart and control-
group termination enforces the outer deadline. No other production study runs
on the device concurrently.

Keep source clean at the reviewed launch commit until every production and
verification worker exits. Preserve the sole cumulative ledger and every failed
attempt. A stopped controller is not permission to relaunch the whole study or
reset its allowance. Any necessary production recovery needs a fresh independent
GPT-6-Astra/max review and the original remaining time and resources.

Health checks inspect process identity, current job/checkpoint progress and
retained failures. A stale top-level progress file alone is not a stall. Record
health and final verification costs through the same ledger, using bounded
workers. Arrange one continuation check at a time; stop checks on completion,
the deadline, or a real need for owner input.

Use a unique label for each accounted check:

```bash
.venv/bin/python -m kenggo.history_runtime health runs/e3-history-2026-11-29 --label check-01
.venv/bin/python -m kenggo.history_runtime verify runs/e3-history-2026-11-29 --label final-checks --wall 1800 --cpu 1800 -- .venv/bin/python path/to/frozen_verifier.py
```

The second command is a template: prepare and review the actual verifier first.
The helper uses the existing ledger, never creates a new allowance, and refuses
a command that cannot finish before the original deadline. CPU accounting
includes a conservative 60-second startup/finalization charge per invocation.
Final verification entries may postdate the controller's summary; the completion
manifest must pin the final ledger, including these later entries.

Before launch, run focused data/migration/training/controller/export checks,
the repository checks and a fresh separate GPT-6-Astra/max review. Synthetic
implementation checks are not production training. After production, reconcile
the final ledger with the pre-publication cost snapshot, inspect the actual
page and selected payloads, and publish the versioned report/manifest. The new
HTML must use the shared learning-review component, show separate training and
validation curves and include pinned earlier runs. Preserve all sealed pages.
Finish with a fresh separate completion review and source/Beads delivery.

The reviewed launch uses the existing pinned CPU interpreter for the controller;
it starts CUDA workers through the pinned environment. Set `Restart=no`,
`KillMode=control-group`, `RuntimeMaxSec=259140` and `TimeoutStopSec=30` on
`kenggo-e3-history-20261129.service`. This leaves 30 seconds of outer-deadline
margin after forced shutdown. Launch only after confirming a clean reviewed
commit, matching config SHA-256, no existing output directory and no live
production or verification workers. Retain the exact command, service invocation,
PID/start ticks and session record under `runs/e3-history-launch-2026-11-29`.
