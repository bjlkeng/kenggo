# Five players returned to the 40–60% band

All five passed on the first fresh check for kenggo-kv3.2.11.
Even counting every undecided game as a loss and then as a win,
their scores against the full field, KataGo Human SL and the
calibrated KengGo without a personality each stayed inside 40–60%.
The private game uses these settings for new games.

## Read the results

1. In the [local review](../runs/e3-persona-five-2026-12-31/published/review.html),
   select Jasper to see his score against KengGo. This is the
   closest of the 15 observed ranges to either limit.
2. Under **Matched controls**, check how much of the change survives
   when both settings play the same starts. Under **Player details**,
   compare Casey with the two engines and with Fern.

| Level and player | Earlier field | Fresh field | Field 95% interval | Human SL | KengGo | Five-candidate search |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12k Jasper | 39.8% | 53.9–54.4% | 50.4–57.8% | 49.7% | 57.5–59.4% | 10 → 18% |
| 8k Amir | 65.3% | 47.1–48.0% | 43.5–51.5% | 52.8–53.1% | 49.1–50.3% | 22.4 → 17.9% |
| 8k Isla | 38.1–39.2% | 53.6–54.4% | 50.0–58.0% | 47.2–47.5% | 44.7–45.0% | 22.4 → 28.4% |
| 7k Jamie | 36.9–37.5% | 49.0–50.3% | 45.5–53.9% | 55.9–56.3% | 55.0–55.6% | 28 → 37.5% |
| 6k Casey | 35.2–38.6% | 44.5–46.9% | 40.9–50.5% | 55.0–55.3% | 43.8–46.3% | 30.3 → 36.3% |

The field gives each of nine named peers and the two reference
engines equal weight. Each player had 1,144 fresh games with the
new mix, 56 per peer and 320 per engine. The five field intervals
also lie within the band. Only four of ten individual engine
intervals do. Jasper's KengGo interval reaches 64.7%. These are
pointwise intervals from 10,000 resamples of color pairs within
opponent. They do not guarantee all 15 results simultaneously or
establish human rank.

## What changed

The [round robin](e3_persona_round_robin_2026-12-30.md) selected
these players from a small sample. In the [screen](../plan/e3_persona_five_v1.md)
we played 3,024 games with three search settings. We [fitted](../plan/e3_persona_five_fit_v1.md)
the response against peers and each engine and locked the settings
before the fresh check. Only the probability of taking the top move
versus scoring five candidates changed. We chose the two 8k settings
together. Casey still searches eight candidates on a separate 11.7%
of turns. No training occurred. The model weights, player vectors,
sampling rates and 115 other settings stayed fixed.

We played 5,664 fresh games for the chosen lineup and another
2,256 with the old settings on matching seeds, colors and opponents.
Each shared Amir–Isla game counted once for cost and from both seats
for scores. Across the five players the average distance of the
farther field endpoint from 50% fell from **9.38 to 5.52 percentage
points** on the matched subset. The reduction of 3.86 points
(paired 95% interval 0.35 to 7.12) met the predeclared two-point
threshold with a positive lower bound.

Three old settings already passed the field check on those starts.
Jasper moved 1.14 points farther from 50% in the matched subset.
Only Jamie's individual improvement interval excluded zero. The
earlier and fresh field columns alone overstate what can be
attributed to tuning.

**Watch Fern at 6k.** We examined all 35 unchanged peers at the
four affected levels after the decision. Replacing just the games
against the changed players in the old round robin moved only
Fern outside the band, from 37.5–40.9% to 35.7–38.6%. Fern won 24
of 56 games against the new Casey. This [sensitivity check](../runs/e3-persona-five-2026-12-31/validation/peers.log)
mixes old and new samples. It provides no fresh full-field result
for Fern. We left her settings alone and recorded a future check
under kenggo-kv3.2.12.

## Accounting and reproduction

The one-day limit started 31 December 2026 at 14:49 UTC. Match play
ended 1 January 2027 at 03:40:38 UTC, 12 hours 52 minutes later.
The [screen](../runs/e3-persona-five-2026-12-31/screen-end.service)
and [check](../runs/e3-persona-five-2026-12-31/check-end.service)
used 12.78 active hours on cores 0–9 and one RTX 3090. Each of
44 batches used a fresh worker. No interrupted batches or retries.

Of [10,944 starts](../runs/e3-persona-five-2026-12-31/published/games.csv),
10,833 resolved. Of the 111 undecided, 52 ran out of cleanup
moves, 51 had conflicting cleanup winners, four ended in recurrence
and four lacked a valid pass audit. We included all of them.
Both the match runner and [separate tally](../runs/e3-persona-five-2026-12-31/validation/tally.log)
preserve the failed starts.

[Two builds](../runs/e3-persona-five-2026-12-31/validation/release.log)
matched. The four private files on loopback and Tailscale
[match those builds](../runs/e3-persona-five-2026-12-31/validation/served.log).
Routing stayed private and unchanged. [Browser checks](../runs/e3-persona-five-2026-12-31/validation/live-persona.log)
covered all five new mixes on the GPU. [Saved games](../runs/e3-persona-five-2026-12-31/validation/live-preserve.log)
from the preceding version kept their original moves, settings,
profiles, score cards and SGF metadata through an offline upgrade.

To reproduce the [measurements](../runs/e3-persona-five-2026-12-31/published/summary.json)
and page from the sealed local receipts, use the pinned Python
workspace, Node 24.22.3, installed web dependencies and the local
model and build artifacts. This checks the schedules, selection,
hashes and native replay records without starting new games.
Choose an unused output name in the same run folder.

```bash
export PYTHONPATH="$PWD:$PWD/tools"
export KENGGO_MATCH_STUDY=e4-step-tune-2026-12-21
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run=runs/e3-persona-five-2026-12-31
taskset -c 0-9 .venv/bin/python -B -m tools.persona_five_report check \
  a19f6367c94ca202f51e962092c6a7be82768edafd5d06371976453b93b63c46 \
  "$run/reproduced"
diff -qr "$run/published" "$run/reproduced"
```

The [manifest](../runs/e3-persona-five-2026-12-31/published/manifest.json)
has SHA-256 `e28f6c13b3d6c8bac67a954d190213beb5610ab3521822a65bdb6dddd8ca59f2`.
Raw games, run logs, private site and previous release remain local.
