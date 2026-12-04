# Track an experiment and restore its checkpoint

Use the locked [CPU workspace](workspace.md) for setup and the separate
[CUDA environment](gpu_workspace.md) for verified GPU work. Experiments write their
metrics and checkpoints to the chosen run directory. The CPU and CUDA locks retain
the SDK used by older studies so their environment hashes remain reproducible.
New runs use local files and require no tracking account.

## Check the complete tracking path

From the repository root, with the pinned E1 artifacts available:

```bash
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
timeout 180s uv run --locked python -m kenggo.tracking_smoke \
  configs/e2_tracking_smoke_v1.json runs/e2-tracking-smoke-repeat \
  --config-sha256 276c2fcc9898e733fd6a6a875e788bd25be2f88d11492ff568484b3e0274e970
```

Choose a new output directory. Stage intended new source files before a run so
the provenance snapshot includes them. The command verifies input pins, records
the Git revision and complete binary patch, and saves package versions. The smoke check trains on synthetic CPU tensors, interrupts a run, restores
its local checkpoint and compares the next stochastic update with uninterrupted
execution. It then loads the final checkpoint by its saved hash and checks the
weights and training cursor. The bounds are 120 calling-process CPU seconds,
180 elapsed seconds and zero GPU allocation.

## Run records and checkpoints

`capture_provenance(repository, inputs)` verifies independently supplied input
hashes, requires `data`, `split` and `rules` references, and captures the Git
revision, binary patch and installed environment. `Experiment` then owns one
new run directory. Existing directories are refused unless `resume=True`.
The configured seed is recorded; callers use `seed_all(seed)` before creating
model/optimizer state and initialize any additional RNGs they own.

```python
from kenggo.tracking import Experiment, capture_provenance
from kenggo.checkpoints import seed_all

provenance, patch = capture_provenance(repository, config["inputs"])
seed_all(config["seed"])
with Experiment(output, config, provenance, patch) as run:
    run.log(step, {"train/loss": loss})
    checkpoint = run.checkpoint(model, optimizer, step=step,
                                progress={"epoch": epoch, "next_batch": next_batch},
                                scheduler=scheduler)
    run.finish("partial", reason="Planned checkpoint boundary")
```

Local files include immutable `config.json`, `provenance.json`, `source.patch`,
append-only metrics, a status/attempt record and immutable checkpoint directories.
Each checkpoint manifest binds its tensor payload to the config and provenance.
Checkpoints save model/optimizer state, optional scheduler/scaler state, each
module's train/eval mode, Python/NumPy/Torch RNGs, initialized CUDA RNGs and deterministic backend
settings. Store loader cursor, sampler state and any additional application-owned
RNG state in `progress`; the library cannot infer those from a model.

Resume with the same config, source and environment provenance. Call `run.restore(checkpoint, model,
optimizer, scheduler=...)` before logging or saving resumed work. It verifies the
independent manifest pin, payload hash, component types and model structure,
then restores state with Torch's weights-only loader. The checkpoint's config
and provenance must match the run. Interrupted attempts and their metrics remain
visible; each metric carries its attempt number. Restoring an older checkpoint
may repeat steps, so report those extra costs and select the intended attempt
when analyzing metrics. A completed run cannot be resumed as if it were unfinished.
The local `tracking_summary` fields in `run.json` retain each attempt separately and aggregate recorded costs.
An interrupted process can leave unknown costs; the summary counts those
incomplete attempts rather than treating the displayed aggregate as a full total.

`completed`, `partial`, `failed` and `cancelled` are distinct local outcomes.
Incomplete outcomes require reasons; uncaught exceptions and tracking failures
retain failed records. A run stays recoverable as `finishing` until tracking
shutdown succeeds. Process death during shutdown becomes an interrupted attempt
on resume, with its missing shutdown costs marked incomplete. The attempt records include calling-process CPU, elapsed time and peak memory.

Keep runs and checkpoints under ignored `runs/` or
`checkpoints/`. Version the small configuration and final evidence manifest.

## Account for allocated GPU time

`BudgetLedger` implements the [E0 accounting contract](../plan/e0_budgets_and_handoff.md).
Create one ledger per declared budget and keep that identity/cap fixed. Reserve
an upper estimate plus shutdown allowance before launching. Record actual UTC
allocation intervals by device, including idle time while reserved, and settle
failed/partial runs too. Allocation measurement and stopping jobs remain the
caller's responsibility.

The ledger serializes cooperating writers with a directory lock and atomic file
replacement. It rejects overlapping device intervals, duplicate run IDs, missing
reservations and nonfinite costs. Shared arm fractions must sum to one; one
allocation is charged once. Outstanding reservations survive process failure.
Actual reservation overruns or cap breaches are retained and stop new launches;
existing reservations can still settle. There is no automatic reset or budget
increase. Record the next budget decision in Beads before further work.

Use empty GPU intervals for CPU-only runs. Keep the separate throughput probe,
SL pilot and RL pilot in separate ledgers. Never clear failures or create a new
ledger to hide an existing charge.
