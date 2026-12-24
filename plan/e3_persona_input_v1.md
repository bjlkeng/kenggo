# E3 · At which layer should the player enter the policy?

This private experiment compares two ways of giving Model A the same
eight numbers per player. It also measures the earlier two-stage procedure.
The owner authorized the full run on 23 December 2026. Use at most ten
CPU cores, one GPU and three days of machine time. Stop by 21:08 UTC on
26 December, including the small preliminary run and failed attempts.
Keep at most 80 GiB locally. No deployment, matches or release decision.

## Population and split

Use the [13 December training pool](e2_rank_gap_scratch_v1.md) with
4,017,837 moves in 18,213 training games, the same normalizer, rank masks
and 16 visible moves. Keep full replay legality. For this private study
only, assign anonymous integer indices to the 3,312 mover groups in training.
Use the saved game and ply key and the mover color. An index represents games
under a handle. It cannot establish continuity of a person. Leave canonical
identity flags, admission decisions, reserved players and final data alone.

Mix in only the first 35 games of the 60 known profiles in the
[historical sample](../reports/e3_persona_historical_more_2026-12-23.md).
Use the earlier pilot’s fixed sample of up to 32 moves per game, or 65,850
positions. Use 9,459 moves from the next five games as a training diagnostic.
Exclude all 60 new profiles from shared training. Verify that the 120
historical handles are absent from the original training groups.
Do not pass opponent rank, future moves, game results or post-move clocks
to the network. Historical clocks stay masked.

## Matched training

For each of 20261129, 20261223 and 20261224, start three identical
random policy networks with eight 128-channel residual blocks. They have
no value head. Start with fresh AdamW state. Use FP32 on CUDA.
Rotate arm order across seeds. Keep the same batch sequence, masks and
checkpoint schedule for each arm within a seed.

- **Population** learns without player information.
- **Input** adds an eight-number embedding to the 49 context inputs at the
  first linear layer, before ReLU. Broadcast the resulting context into the
  board representation before any residual block.
- **Output** learns a player-specific linear adjustment on the final 128
  channels at each intersection. The raw pass score stays common. This
  isolates the conditioning site more closely than the older procedure.

Both personalized models have 3,372 rows of eight numbers, initialized with
standard deviation 0.15, and a zero-initialized map of 8 × 128 weights.
Hide player information on masked ranks and independently on 20% of
examples. The zero vector represents the shared default. Penalize mean
squared active code coordinates averaged over the batch by 0.005.

Each fit uses the original 93,756 updates with batches of 128 from the
seeded permutations, plus 5,150 interleaved updates that cover exactly
ten passes through the known historical training moves. Keep the final
partial batch of each pass. Use clock dropout of 10%, zero weight decay
and learning rate 0.0003 through interval ten, then 0.00009. Use ten times
that rate for embeddings. Record online losses and agreement separately
by source. Save initialization and each of 12 checkpoints with fixed
training, validation and historical measurements. Always take checkpoint
12. A failed arm stays in the ledger. Resume only completed intervals with
their original source hashes, model and optimizer.

## Adaptation and evaluation

Freeze each policy. For the two end-to-end models, start each historical
embedding at zero. Apply Adam for 50 steps at 0.06 with a 0.025 mean-square
penalty. Each step covers every sampled move in the chosen earlier games,
with equal weight per profile. Adapt the 60 known profiles again on 40
games and the 60 new profiles on 5, 10, 20 and 40. Only the earlier prefix
of the selected profile can affect its fitted vector.

As an additional comparison, put the [previous adjustment](../reports/e3_persona_individual_2026-12-23.md)
on the fresh, frozen population model and repeat its ten-epoch fitting and
adaptation. Include its separate continued population fit. Disclose the
extra training and engineered features. Report the earlier deployed pilot
separately. It had a different training schedule.

Score the same 124,416 recorded moves in 1,200 later games, including passes,
before search or sampling. The primary group is the 60 new profiles after
40 games. Report known and new separately. Compare the correct vector,
zero vector, next profile within rank and cohort with wraparound, and matched
population control. Average within games, then equally across ten games per
profile, five profiles per rank and all 12 ranks. Report top-choice agreement,
pooled move loss, rank and phase effects, short-game sensitivity and benefits
by history length. Repeat the 2025 diagnostics using the default profile.

Use the [E0 protocol](e0_evaluation_protocol.md). Look for at least 0.02
nats per move over every control and at least 0.02 between methods for a
practical preference. Flag rank or phase regressions over 0.02. Reject any
illegal distribution or missing score. Report each seed, a paired interval
over the three seeds and 10,000 paired profile resamples within rank.
These intervals describe this retrospective comparison. Shared opponents,
unverified accounts, earlier exposure to the evaluation games, no fresh
confirmation and unmeasured play criteria preclude formal promotion.
