# E3 recovery after the first evaluation failed

The [history study](e3_history_v1.md) started at
2026-11-29T02:45:26.023657+00:00. Its deadline remains
**2026-12-02T02:45:26.023657+00:00**. The eight-hour finalization reserve and
all resource limits remain unchanged.

CUDA readiness and the common history preparation completed. The first
`history-0-epoch00` worker failed before any attempted, completed or uncertain
updates, or committed measurements. The command-line worker and the history
loader created separate Python identities for the same diagnostic class. The
evaluator's type check then rejected the loaded diagnostic. A synthetic test
using the actual `python -m kenggo.continuation_training` command reproduces the
failure. Moving the data class to `continuation_data` gives both callers the
same type without weakening input checks.

This is one reviewed recovery of that failure, within the existing allowance.
The original service must be stopped, its process group empty, and its worker
processes absent before source changes or recovery. The original failed output,
checkpoint, publication page and ledger entries remain intact.

`kenggo.history_recovery` admits a pinned one-use request only for the known
initial failure. It validates the frozen plan, original session and summary,
zero attempted updates, no committed measurements, completed preparation and
readiness, original service identity and boot/monotonic clock. It rejects active
ledger reservations, changed prior charges, an existing recovery directory,
an expired training allowance or changed reviewed source. Settled CPU-only
health, test and review charges may follow the request's ledger snapshot; they
remain in the same ledger.

The recovery uses `runs/e3-history-recovery-2026-11-29` for new output and
**`runs/e3-history-2026-11-29/resources.json`** as the sole cumulative ledger.
It reuses the completed readiness and preparation, then evaluates all four arms
from the same parent. The failed zero-update attempt remains in the recovery
record and is not a measurement. Both output directories count against the
existing storage limit. The four arms, data, optimizer, seed, selection,
comparison rules and protected targets are unchanged.

Before launching, pass the command-line regression, affected checks and a fresh
separate GPT-6-Astra/max review of the complete bead patch and exact request.
Commit and sync the repair, verify clean source, then start
`kenggo-e3-history-recovery-20261129.service` with `Restart=no` and
`KillMode=control-group`. Set `RuntimeMaxSec` to the remaining original allowance
minus 60 seconds and `TimeoutStopSec=30`; never supply a fresh 72 hours. Keep
source frozen until every production and verification worker exits.

Use `history_runtime` with the recovery output for later accounted checks. Its
saved session points to the original ledger and the recovery service. Reuse the
existing scheduled task; replace its stale launch status with the actual
recovery identity and evidence. Further failure stops the study for inspection;
the controller does not retry. Completion still requires actual saved results,
the shared learning-review page, reconciled final costs, the versioned report
and manifest, and a fresh independent completion review.
