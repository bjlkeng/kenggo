# Matching all 120 private opponents

For kenggo-kv3.2.9, all **120 players** reached the observed 40–60%
target against each of two engines. We kept 86 passes from the
[first study](e3_persona_calibration_2026-12-24.md). Of the 34 earlier
misses, 30 passed the first new check and four passed a second. Each
player uses one move rule against everyone. No network weights, rank
inputs or player embeddings changed.

Only **nine** have both individual 95% intervals inside the band. The
lineup combines results from successive rounds and has no independent
confirmation as a whole. These matches measure balance against fixed
engines. Human strength remains unknown.

## Inspect the result

1. Open the [local review](../runs/e3-persona-refine-2026-12-27/published/review.html).
   Choose a player under **Find a player** to compare both score ranges,
   their uncertainty, settings, color counts and every attempt. Select
   **Worse on matched starts** to see where the first change cost balance.
   The original peer games and earlier learning curves remain available.
2. In the [private game](https://ubuntu-desktop.taila88fc6.ts.net:8446/),
   leave **Player mix** selected for a named or Random opponent.
   **Style details** gives its engine results. At 6k, compare Asha and
   Casey to try two different settings at the same rank input.
   **Advanced** lets you switch to Standard or an earlier Player trial
   where available. Games stay unrated. Style descriptions still use
   Standard games and the opening policy before search.

## How much of the change held up?

We compared each player separately with raw KataGo Human SL and the
earlier calibrated KengGo without a personality at the same model input.
A win earns one point and a draw half. Both endpoints must fall in
40–60% inclusive when counting every undecided game first as a loss,
then as a win. The [protocol](../plan/e3_persona_refine_v2.md) also
limits faults to 5% and undecided games to 20% per series. The largest
values in the selected series were 3.13% and 8.33%.

We tried three settings per miss and
[estimated](../plan/e3_persona_refit_v2.md) how the sampling and search
rates affect each score. The fit borrows information from nearby levels
and targets the worse reference. Search compares five or eight candidate
moves with the unchanged lead evaluator. The remaining turns take the
most probable move. All rates apply per turn. We fixed the settings and
sample sizes before each check.

The first check used 300 games per player per reference. On the first
100 we also ran the earlier rule with the same seeds and colors for the
33 changes. Delia kept the same rule and contributes zero change. This
matched comparison gives each player and reference equal weight. Error
is the farther score endpoint’s distance from 50%, in percentage points.

| Reference | Earlier error | New error | Reduction | Paired 95% interval |
|---|---:|---:|---:|---:|
| KataGo Human SL | 6.88 | 6.09 | 0.79 | −1.15 to 2.65 |
| Earlier KengGo | 8.59 | 6.56 | 2.03 | 0.09 to 3.85 |
| Both | 7.74 | 6.32 | 1.41 | 0.04 to 2.72 |

The average reduction **missed the planned two-point goal**. Error
fell for 19 players, rose for 14 and stayed the same for one on those
matched starts. The intervals resample whole color pairs 10,000 times
within each matchup, sharing draws across settings. They describe one
checkpoint and these engines. A separate [ledger tally](../runs/e3-persona-refine-2026-12-27/validation/tally.log)
checked both colors, receipts and distinct streams. Its 20,000 draws
gave a combined interval of 0.03 to 2.69 points.

The four misses each had one score range just outside the target.
We used their earlier results for fitting and froze new settings for
446 fresh games per reference. These attempts replace their first
scores in the lineup. No player needed another round.

| Player | First miss | New Human SL | New KengGo | Sample / top / search |
|---|---|---:|---:|---:|
| Jonah, 10k | Human SL 39.0–39.3% | 42.8% | 47.3–48.9% | 29.5 / 46.5 / 24% |
| Frances, 7k | KengGo 39.3–40.7% | 51.6–51.8% | 48.0–50.0% | 6.5 / 72 / 21.5% |
| Asha, 6k | KengGo 39.3–40.0% | 48.0–48.7% | 48.7–48.9% | 30.5 / 20 / 49.5% |
| Casey, 6k | Human SL 61.3–61.7% | 49.8–50.2% | 40.8–42.4% | 25 / 33 / 42% |

Use the [score table](../runs/e3-persona-refine-2026-12-27/published/scores.csv)
for unrounded scores and the separate five- and eight-candidate rates.
Some passes are close. Delia reached 59–60% against KengGo and cleared
both targets on a new sample without a change of settings. Cora against
Human SL and Fern against KengGo each reached a 40.33% lower endpoint.
Sampling variation contributes to the pass count.

## Match record

| Stage | Games | Decided | Unresolved | Capped | Faults | Active hours |
|---|---:|---:|---:|---:|---:|---:|
| Exploration | 9,792 | 9,688 | 83 | 7 | 14 | 13.06 |
| First check with controls | 27,000 | 26,686 | 231 | 12 | 71 | 36.06 |
| Second check | 3,568 | 3,538 | 26 | 2 | 2 | 4.73 |
| Total | 40,360 | 39,912 | 340 | 21 | 87 | 53.84 |

The [ledger](../runs/e3-persona-refine-2026-12-27/published/games.csv)
counts every assignment once, including all 448 undecided outcomes.
Verified play recorded 11,117,131 policy calls and 19,344,358 lead
queries, excluding referee work. Games started empty at 6.5 komi on
19×19. Both colors used the same random starts. We kept full legality
history, the original rank and clock masks, pass audits and end checks.
The earlier peer matches describe the earlier lineup only.

On 28 December at 16:15 UTC the service stopped after a cluster of
referee CPU faults. The [recovery record](../plan/e3_persona_recovery_v2.md)
covers 9,000 sealed games and 371 more attempts. Native replay checked
361 signed records. We counted nine unfinished games and one unsigned
fault as unverified and undecided. This partial batch has no aggregate
GPU dispatch counters. We found the stop at 03:25 UTC on 29 December
and resumed at 03:27 UTC on the 17,629 untouched starts. No attempted
game was repeated. The cause of the cluster is unknown.

The owner extended the original deadline by up to 72 hours, through
30 December at 19:07 UTC. Matches ran from 27 December 14:43 UTC to
30 December 07:55 UTC, including the idle gap. They used one RTX 3090
and CPUs 0–9. The four match services used 495.80 CPU hours in all.
The [manifest](../manifests/e3_persona_refine_v2.json) records both
invocations of the first check, input pins, budgets, and file hashes.

## Verification and rebuild

The [published files](../runs/e3-persona-refine-2026-12-27/validation/publication.log)
match a second build. The policy, lead, player vectors and earlier trial
settings match the previous installation. The
[live browser test](../runs/e3-persona-refine-2026-12-27/validation/live-persona.log)
checked 150 GPU fixtures, random and named opponents, reload, undo, SGF
export and unrated games. All [120 cards](../runs/e3-persona-refine-2026-12-27/validation/live-cards.log)
matched the results at 320 pixels wide. An
[old trial](../runs/e3-persona-refine-2026-12-27/validation/live-old-save.log)
continued offline. [HTTPS and loopback](../runs/e3-persona-refine-2026-12-27/validation/https.log)
served the same four files. The existing private route stayed on port
8446 with no public Funnel.

The [CPU suite](../runs/e3-persona-refine-2026-12-27/validation/suite.log)
ran 1,245 tests with three GPU skips. All three passed in the
[44-test CUDA run](../runs/e3-persona-refine-2026-12-27/validation/cuda.log).
TypeScript, 49 Node tests, six web packaging checks and 38 browser
SGF replays also passed.

Use the pinned CPU workspace and the installed web build dependencies
from the repository root. Keep both local study directories, including
the original fitting source archived at the interruption. This command
checks the selection history and receipts and builds a new copy. It
does no inference or training.

```bash
export PYTHONPATH="$PWD:$PWD/tools"
export KENGGO_MATCH_STUDY=e4-step-tune-2026-12-21
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0-9 .venv/bin/python -B -m tools.persona_refine_report repair1 \
  993f07cfb259ba0bba975604afc01484e7d38ecbb51ce28eb32dae184da890d5 \
  runs/e3-persona-refine-2026-12-27/check-again
```

Use a new output directory each time. Compare its manifest with the
[publication record](../runs/e3-persona-refine-2026-12-27/published/manifest.json).
Raw matches, HTML and model files remain local.
