# Can shared Go styles predict later moves?

**A small gain fell short of the pilot target.** On 60 held-out histories,
selecting a style from 40 earlier games reduced loss by 0.00237 nats per
move against the shared default. The target was 0.02 against each of three
controls. Keep this as a private experiment. We have no evidence here
about playing strength or whether people can recognize the styles.

[Offline review and learning curves](../runs/e3-style-pilot-2026-12-23/review.html)
· [Earlier archive](e3_persona_historical_more_2026-12-23.md)
· [Model A background](e2_rank_gap_scratch_2026-12-13.md)

## What changed

The pilot adds ten shared styles at all twelve rank inputs from 12k to 1k.
Each is an eight-number vector learned from many game sides. The pairs
favor more or less play on 4-4 points, 3-4 points, low lines, in contact
with the opponent, or far from the last move. The game uses one selection
throughout. Original uses the unchanged browser policy. Default uses the
shared adjustment without a style vector. Default and A–J games are unrated.

The [E1 account rule](../plan/e1_game_and_data_contract.md) still applies.
A KGS username can change hands. We used names to group observations.
We did **not** fit individual vectors, change disabled training or identity
flags, or update the 2025 benchmark. We selected a shared style from
observed patterns instead. The planned comparison of learned individual
profiles with newly fitted account vectors remains open. This work cannot
establish formal E2 readiness or promote an E3 model.

To compare two styles, choose Black, 6k, Advanced and Top move. Start
separate games with A and B and open at Q10. In the [private browser
test](../runs/e3-style-pilot-2026-12-23/tailnet-browser.log) A replied D4
and B replied Q16. We chose this example after checking all 361 first
placements. These two profiles gave different top replies in only 23.
On an empty board as Black, A assigned 79.4% of its raw move probability
to the four corner star points and B assigned 60.4%. Both preferred Q16.
These are [policy probabilities](../runs/e3-style-pilot-2026-12-23/openings.json)
before sampling or search.

## What repeated across games

We split the 4,800 earlier games for 120 historical usernames into the
first 20 and the next 20. For each half we measured ten frequencies and
subtracted that half’s rank means. We divided by the first half’s pooled
within-rank standard deviations. For each later vector, we found the
nearest earlier vector among ten of the same rank by Euclidean distance.
This matched **79 of 120** histories, against 12 expected by chance.
None of 10,000 within-rank permutations matched as many. The corrected
permutation probability was 1/10,001. This test uses the whole rank group
to center each half, so it measures repeatability within this sample.

| Moves | Frequency among eligible placements | Correlation |
| --- | --- | ---: |
| 1–20 | Corner within six lines of both edges | 0.698 |
| 1–20 | 4-4 | 0.942 |
| 1–20 | 3-4 in either orientation | 0.911 |
| 1–20 | 3-3 | 0.868 |
| 1–60 | Lines one to three | 0.724 |
| 1–60 | Line five or higher | 0.643 |
| 21–180 | Touches an opposing stone | 0.837 |
| 21–180 | At least three opponents and no friendly stone within three lines | 0.355 |
| 21–180 | Reply at least seven lines away on either axis | 0.804 |
| 21–180 | Captures stones | 0.451 |

The [counts](../runs/e3-style-pilot-2026-12-23/signal.json) come from
replaying 508,245 target actions. Passes supply no placements. A reply
after a pass has no distance. The geometric measures approximate territory,
influence, invasions and fighting. Opponents and game circumstances can
also cause differences. The sample favors active names, mostly from 2013.

## Fitting and evaluation

We fixed the shared-style design in Beads before fitting or scoring later
moves, after inspecting the repeatability results. Seed 231226 determines
the order within ranks and action sampling. From the pinned 18,126-game
2025 training split, we selected one side per game by digest, requiring
6.5 komi and at least 100 moves. We took at most 200 games per rank.
11k supplied 171. The other ranks supplied 200 each. Each of the 2,371
games supplied 32 sampled actions. We assigned each game side five labels
by comparing its own observed frequencies to training means at its rank.
Labels at or above the mean select the higher style. The smallest group
at a rank had 58 sides. No player identifier went into training.

The model freezes the 93,756-update scratch network including its value
head. A learned projection maps a style vector onto 128 final board
channels and 16 geometric, score and pass terms. A shared offset also
applies without a vector. The style branch dropped the vector 20% of
the time. A separate population offset learned without styles on the
same 379,360 labelled examples per epoch in the same batches. Each of
75,872 moves appears five times per epoch. The two fits ran together
for ten epochs with AdamW. The style branch adds 80 vector parameters
and 1,152 projection parameters over the 144-parameter control. Both
reuse frozen features. The ledger times them together.

Five reference histories per rank supplied first-35-game frequency
means by rank and pooled within-rank scales. The other five supplied
the primary comparison. At each history length we picked the shared
style for the largest absolute standardized departure from the reference,
using its direction. No optimizer ran on historical data. Reference games
36–40 supplied 9,459 sampled diagnostic moves with styles selected from
games 1–35. Epoch ten gave 1.74035 loss and 52.06% top-move agreement on
the labelled training sample, and 1.78453 and 50.52% on this diagnostic
sample. Training labels summarize the very same games. Validation uses
earlier games and a different era. We fixed the epoch count in advance.

We [froze the policy and selector](../runs/e3-style-pilot-2026-12-23/freeze.json)
before scoring the ten strictly later games per history. All 124,416
target moves in 1,200 games were scored, with full legality replay and
the browser’s 16-action model history. Opponent ranks, clocks, identity
and values were masked or unused. The evaluation measures the raw legal
policy before sampling or search. It transfers a modern model to earlier
play. It is neither a prospective forecast nor a complete-game test.

| Policy | Held-out loss | Held-out top match | Reference loss | Reference top match |
| --- | ---: | ---: | ---: | ---: |
| Original | 1.73646 | 51.33% | 1.82423 | 49.92% |
| Continued population | 1.73279 | 51.30% | 1.82257 | 49.96% |
| Shared default | 1.73280 | 51.29% | 1.82248 | 49.96% |
| Rotated same-rank style | 1.73479 | 51.31% | 1.82519 | 49.77% |
| Matching style | 1.73043 | 51.33% | 1.81926 | 50.01% |

Loss is negative log probability in nats per move. Lower is better.
We average within game, then within history and rank, then across ranks.
Each cohort covers 600 games. The primary cohort has 62,255 moves,
the reference cohort 62,161. The rotated control takes the next history
within rank and cohort, wrapping to the first. At 40 games this gave the
same style for 11 held-out and three reference histories. We kept all ties.

| Held-out gain at 40 games | Mean | Descriptive 95% interval | Histories improved |
| --- | ---: | ---: | ---: |
| Against continued population | 0.00236 | 0.00095 to 0.00376 | 42/60 |
| Against shared default | 0.00237 | 0.00096 to 0.00375 | 42/60 |
| Against rotated style | 0.00436 | 0.00199 to 0.00686 | 38/60 |

| Earlier games | Held-out loss | Gain against default | Gain against rotation |
| ---: | ---: | ---: | ---: |
| 5 | 1.73149 | 0.00131 | 0.00355 |
| 10 | 1.73164 | 0.00116 | 0.00421 |
| 20 | 1.73093 | 0.00187 | 0.00451 |
| 40 | 1.73043 | 0.00237 | 0.00436 |

Intervals resample the five histories within each rank 10,000 times,
holding the fitted model, reference statistics and rotation fixed.
They omit training-seed and style-selection uncertainty. No individual
rank, opponent or clock cell has enough support for a strength claim.
[Paired results](../runs/e3-style-pilot-2026-12-23/results.json)
· [Games](../runs/e3-style-pilot-2026-12-23/games.json)
· [Context coverage](../runs/e3-style-pilot-2026-12-23/cells.json)

## Reproduction and costs

Use the [GPU workspace](../docs/gpu_workspace.md) with the original local
artifacts, the [browser build inputs](../web/README.md) and its CUDA test
fixtures. Use a fresh output directory at
`runs/e3-style-pilot-2026-12-23`. Keep the saved evidence intact.
From the repository root run

```bash
export PYTHONPATH="$PWD:$PWD/tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0
.venv/bin/python -m tools.persona_data history
.venv/bin/python -m tools.persona_groups
flock -n runs/.kenggo-gpu.lock .cache/venvs/cuda/bin/python -m tools.persona_policy fit
.venv/bin/python -m tools.persona_data evaluation
flock -n runs/.kenggo-gpu.lock .cache/venvs/cuda/bin/python -m tools.persona_score
flock -n runs/.kenggo-gpu.lock .cache/venvs/cuda/bin/python -m tools.persona_oracle
.venv/bin/python -m tools.persona_site
.venv/bin/python -m tools.persona_review
```

The [GPU ledger](../runs/e3-style-pilot-2026-12-23/costs.jsonl) records
37.62 seconds for the paired fit including feature extraction, and 23.38
seconds for evaluation on an RTX 3090. Avoid adding the nested feature
and optimizer times again. Probes, the manual example search and GPU
browser tests including retries kept the total under three minutes of
the two GPU hours. Processing used about 1,056 CPU seconds of four CPU
hours. The experiment retained under 1 GiB of 32 GiB locally.

The private site serves only the four static game files on a separate
tailnet port. The package uses WebGL 2. The lead evaluator and search
rules are unchanged. The ordinary build omits style data. The private
game and its saved browser history have a separate origin. Downloaded
and offline copies can persist after the server stops.
