# Anonymous KGS profiles in the private game

**Forty earlier games helped predict later moves for 56 of 60 new
profiles.** The gain over the default was 0.01503 nats per move. We set
a target of 0.02 against each of three controls. The new profiles cleared
that target only against a different profile at the same rank. Keep the
experiment private. These results measure move prediction. Playing
strength and whether people recognize the styles remain untested.

[Interactive review and learning curves](../runs/e3-anonymous-pilot-2026-12-23/review.html)
· [Paired results](../runs/e3-anonymous-pilot-2026-12-23/results.json)
· [Earlier shared styles](e3_persona_pilot_2026-12-23.md)

## Manual comparison

The private Tailscale game on port 8445 offers ten profiles at each of
the twelve rank inputs. The earlier shared-style game stays on 8444.

1. Pick Black, 6k and Advanced → Top move. Open at Q10 in separate games
   with A and H. In the [browser test](../runs/e3-anonymous-pilot-2026-12-23/tailnet-browser.log),
   A replied Q16 and H replied D4. We chose an example where the replies
   differ. The pair gave different top replies on [92 of 361 possible
   first placements](../runs/e3-anonymous-pilot-2026-12-23/example.json).
2. Try Varied or standard search at the same level. Compare with Default
   for the shared adjustment alone, or Original for the unmodified model.
   A–E are known profiles and F–J are newly adapted. Each letter stands for
   a different history at each rank. The menu describes patterns in the
   earlier games. It makes no claim about a person’s character.

A game keeps one profile. The saved game and exported SGF contain the
profile set fingerprint, rank and letter. A–J and Default stay unrated.
Only the four static app files are served. They contain the move weights
needed for local play, with no KGS usernames, source records or game
histories. Anyone with access can keep a copy of the model.

## Scope and controls

The owner authorized fitting anonymous vectors from the [120 historical
KGS histories](e3_persona_historical_more_2026-12-23.md) for this private
pilot. A username can change hands. This exception does not establish
account continuity or change the [E1 identity rule](../plan/e1_game_and_data_contract.md)
for production. The original archive flags, 2025 splits, production
identity masks and baseline readiness gate remain unchanged.

The [first study](e3_persona_pilot_2026-12-23.md) matched 79 of 120
histories from two sets of 20 games, against 12 expected by chance. We
kept its rank-stratified order, whole-game splits and sampled moves. Each
history has 40 earlier games at the recorded rank and ten games on later
dates. No target appears as another selected game’s opponent. The study
covers 2010–2013, mostly 2013, and favors active usernames. The backbone
was trained on more recent games. The same later games had already been
scored for shared styles, so this is exploratory retrospective evidence.

We restored the individual protocol recorded before the shared-style
run. The first five histories per rank supplied 60 known profiles. The
other five per rank supplied 60 new profiles. We froze the browser
backbone, including its value computation. The policy sees the last
16 moves. Legality uses the full replay. Clocks and opponent rank were
hidden, no results were used, and only the selected side supplied targets.

For ten fixed epochs we trained a shared policy adjustment, an
eight-dimensional vector per known history and a mapping from vectors
to 144 policy coefficients. The default was trained by dropping the
vector on 20% of examples. A separate control trained 144 population
coefficients on the same features, batches and schedule without any
identity information. The individual branch adds 480 vector and 1,152
mapping parameters. We timed the two fits together.

Games 1–35 supplied 65,850 training moves and games 36–40 supplied
9,459 validation moves, sampling up to 32 target moves per game.
At epoch ten, training loss was 1.75546 with 51.12% top agreement.
Validation loss was 1.76885 with 50.82% agreement. The [eleven saved
measurements](../runs/e3-anonymous-pilot-2026-12-23/curves.json) pool moves
and include epoch zero. No checkpoint selection used validation.

We [froze the mapping](../runs/e3-anonymous-pilot-2026-12-23/shared.json)
before estimating fresh vectors from zero for all 120 histories.
Known profiles used all 40 earlier games. New profiles used separate
fits on the first 5, 10, 20 and 40 games. Each fit used 50 Adam steps
at 0.06 with a penalty of 0.025 times the mean squared vector component.
The [adaptation curves](../runs/e3-anonymous-pilot-2026-12-23/adaptation.json)
record training loss at each step. We measured later games only for the
final vectors. No shared weight or control changed during adaptation.

## Later-game prediction

We compared raw legal move probabilities before sampling or search.
Loss is the negative log probability of the recorded move in nats. Lower
is better. Each game gets equal weight within a history, each history
within a rank and each rank overall. The rotation uses the next profile
within the same rank and cohort, wrapping around and matching the number
of earlier games. All 124,416 recorded target moves in the 1,200 later
games were scored. There were 62,255 moves for new profiles and 62,161
for known profiles.

| Policy | New loss | New top match | Known loss | Known top match |
| --- | ---: | ---: | ---: | ---: |
| Original | 1.73646 | 51.335% | 1.82423 | 49.921% |
| Continued population | 1.73113 | 51.225% | 1.81856 | 50.023% |
| Default | 1.73106 | 51.245% | 1.81883 | 50.079% |
| Rotated profile | 1.74326 | 51.030% | 1.83475 | 49.429% |
| Matching individual | 1.71603 | 51.475% | 1.78543 | 50.097% |
| Earlier shared styles | 1.73043 | 51.329% | 1.81926 | 50.009% |

The earlier shared-style run used the same evaluation positions and
trained on a different sample of 2,371 games from 2025. Its comparison
includes the change in training data. The population and default controls
above isolate the added historical training more closely.

| Cohort and control | Gain at 40 games | Descriptive 95% interval | Histories improved |
| --- | ---: | ---: | ---: |
| New vs population | 0.01509 | 0.01224 to 0.01803 | 56/60 |
| New vs default | 0.01503 | 0.01214 to 0.01794 | 56/60 |
| New vs rotation | 0.02723 | 0.02216 to 0.03274 | 58/60 |
| Known vs population | 0.03313 | 0.01821 to 0.05833 | 54/60 |
| Known vs default | 0.03340 | 0.01830 to 0.05900 | 54/60 |
| Known vs rotation | 0.04932 | 0.03565 to 0.06701 | 59/60 |

Gains subtract matching loss from control loss. Intervals resample whole
histories within rank 10,000 times, holding the fitted weights and rotation
fixed. They exclude uncertainty across training seeds. No individual rank
or [context cell](../runs/e3-anonymous-pilot-2026-12-23/cells.json) has
enough support for a strength claim.

| Earlier games per new profile | Loss | Gain vs default | Gain vs population | Gain vs rotation |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 1.73242 | −0.00136 | −0.00129 | 0.02639 |
| 10 | 1.72420 | 0.00685 | 0.00692 | 0.02646 |
| 20 | 1.71888 | 0.01218 | 0.01225 | 0.02674 |
| 40 | 1.71603 | 0.01503 | 0.01509 | 0.02723 |

**Short games matter.** Two games from a single known profile contained
only one and two target moves. The matching profile gained 3.77 and 3.38
nats per move in those games. We kept all games in the planned comparison.
As a follow-up, we omitted games with fewer than 20 recorded target moves
and kept equal weights within each history. This removed 22 known and 14
new games. Every profile retained at least eight. Gains over default fell
to 0.01867 for known profiles and 0.01418 for new ones. Giving all moves
equal weight instead yielded 0.01669 and 0.01342. The [per-game scores](../runs/e3-anonymous-pilot-2026-12-23/games.json)
retain the evidence for both checks.

## Reproduction and costs

Use the [GPU workspace](../docs/gpu_workspace.md), the earlier local
[shared-style run](e3_persona_pilot_2026-12-23.md), its original archive,
the [browser build inputs](../web/README.md) and the CUDA test fixtures.
The fit requires a fresh output path at `runs/e3-anonymous-pilot-2026-12-23`.
Keep the existing evidence intact. The [freeze record](../runs/e3-anonymous-pilot-2026-12-23/freeze.json)
pins the learned profiles and shared-fit record. Run from the project root.

```bash
export PYTHONPATH="$PWD:$PWD/tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0
flock -n runs/.kenggo-gpu.lock .cache/venvs/cuda/bin/python -m tools.persona_individual fit
flock -n runs/.kenggo-gpu.lock .cache/venvs/cuda/bin/python -m tools.persona_individual evaluate
.venv/bin/python -m tools.persona_individual_site build
flock -n runs/.kenggo-gpu.lock .cache/venvs/cuda/bin/python -m tools.persona_individual_site oracle
.venv/bin/python -m tools.persona_individual_review
```

The [RTX 3090 ledger](../runs/e3-anonymous-pilot-2026-12-23/costs.jsonl)
records 32.12 seconds for fitting including extraction and adaptation,
22.54 seconds for evaluation, and 16.01 seconds for the CUDA browser
reference and example. The named fit stages are included in the total.
The individual run reused the existing replay cache. Both pilots together,
including probes and browser checks, stayed below five GPU minutes,
four CPU hours of preprocessing and 32 GiB of saved output. Nothing in
this pilot trains B, changes the search evaluator or publishes the app.
