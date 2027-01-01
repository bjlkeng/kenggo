# All eight player intervals include 50%

Six players met the new rule on their first check. Caleb and
Blake scored too high. Both passed after a second adjustment and
912 more games each. We used the new settings for the eight players
in the private game. The other 112 settings stayed fixed.

For kenggo-kv3.2.12 we tested the **whole field** at each player's
level. Each of nine named peers, raw KataGo Human SL and calibrated
KengGo without a personality had weight 1/11. Each field interval
had to contain 50%. The observed score ranges against the field and
each engine separately also had to stay within 40–60%. These are
engine-relative checks. They do not establish human rank or prove
the players are equally strong.

## What to inspect

1. Open the [local review](../runs/e3-persona-eight-2027-01-01/published/review.html).
   Select Caleb or Blake under **Player checks** to see the initial
   miss and the second adjustment. Select Fern to see her new
   full-field check after the earlier mixed result against Casey.
2. Under **Matched games**, compare the original lineup with the
   first attempt. Under **Other players**, check why Arlo and Celia
   merit a fresh evaluation before any changes.

| Player | Search five | Field score | Field 95% interval | Human SL | KengGo |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12k Jasper | 18 → 14.5% | 50.15–50.83% | 46.10–54.85% | 47.50–47.92% | 50.00–50.83% |
| 10k Caleb | 16.2 → 16.7% | 49.47–50.08% | 45.49–54.02% | 55.83% | 48.75–49.17% |
| 9k Eve | 16.8 → 10.8% | 47.05–48.30% | 43.07–52.31% | 50.00–50.42% | 46.67–47.50% |
| 9k Gia | 8.8 → 4.3% | 52.54–54.32% | 48.71–58.11% | 55.83–56.67% | 51.25% |
| 8k Isla | 28.4 → 27.4% | 48.03–48.67% | 44.17–52.54% | 50.00% | 42.92–43.75% |
| 7k Blake | 28 → 27% | 49.47–50.49% | 45.83–54.13% | 57.08–57.50% | 49.58–52.08% |
| 6k Fern | 13.8 → 20.8% | 49.09–50.91% | 45.23–54.73% | 51.67% | 44.58–45.83% |
| 3k Irene | 9.3 → 12.8% | 47.88–49.47% | 44.05–53.37% | 47.50–48.33% | 45.83–47.92% |

Search five is the chance of evaluating five candidates instead of
taking the top move. Sampling and eight-candidate search were fixed.
No training took place. All eight field intervals also fit inside
40–60%. Fifteen of 16 separate engine intervals contain 50%. Blake
against Human SL was the exception at 50.83–63.75%.

## How much did tuning help?

The [screen](../plan/e3_persona_eight_v1.md) used 3,552 games to
compare two settings. We [fitted search rates](../plan/e3_persona_eight_fit_v1.md),
including a joint choice for Eve and Gia, then locked them before
the fresh games. There were 7,248 first-check games with the new
settings and 1,904 controls with the older settings. Eve and Gia's
direct games counted once in costs and from both seats in scores.
Caleb and Blake's follow-up used 1,824 additional games. Caleb's
five-candidate search fell from 18.7% on the first check to 16.7%.
Blake's fell from 29.5% to 27%.

On the matched subset the mean distance of the farther score endpoint
from 50% was 5.47 points for the old settings and 4.21 for the first
adjustment. Using unrounded scores, the reduction was **1.25 points**
with a paired 95% interval of **−1.30 to +3.69**. This missed our
threshold of a two-point gain with a positive lower limit. Seven
old settings already had intervals containing 50% on this smaller
subset. The two second attempts have no fresh controls. Selection,
sampling noise and repeated attempts all limit what we can attribute
to the changes.

Each full check used 24 color pairs per peer and 120 per reference.
Intervals use the 2.5th and 97.5th percentiles of the bootstrap
distribution, keeping pairs together within opponent. We summed
resampling probabilities directly to avoid simulation noise near 50%.
[Independent integer counts](../runs/e3-persona-eight-2027-01-01/validation/intervals.log)
reproduced all 30 check intervals. Ranges score undecided games first
as losses, then as wins. The paired gain comparison used 10,000
joint resamples. Intervals are pointwise and use unrounded limits.

## What about the other players?

The [round robin](e3_persona_round_robin_2026-12-30.md) and
[five-player update](e3_persona_five_2026-12-31.md) supply older
games. Replacing each affected series with its latest result and
using the same exact calculation throughout gives **118 of 120**
intervals covering 50%, up from 112. Only the eight players above
received complete new checks. For 62 others one or two series changed.
Fifty had no new games.

Arlo at 10k now has an estimated interval of 36.55–49.05% after
updating Caleb's series. Celia at 9k has 52.27–66.67% after updating
Eve's and Gia's. These estimates combine samples. We left both
settings alone and recorded a future check under kenggo-kv3.2.13.

## Costs, reproducibility and private play

We started from `15748aa` on 1 January 2027 at 04:54 UTC. Match
play ended at 21:52:05 UTC. Sixty batches used 16.89 active hours
on one RTX 3090 and CPU cores 0–9. The [screen](../runs/e3-persona-eight-2027-01-01/screen-end.service),
[first check](../runs/e3-persona-eight-2027-01-01/check-end.service)
and [second check](../runs/e3-persona-eight-2027-01-01/repair1-end.service)
finished without interruption. Of [14,528 starts](../runs/e3-persona-eight-2027-01-01/published/games.csv),
14,386 resolved. The remaining 142 include 60 exhausted cleanup
budgets, 72 cleanup disagreements, three recurrences and seven
incomplete pass audits. The [separate tally](../runs/e3-persona-eight-2027-01-01/validation/tally.log)
includes every attempt.

The [repeated build](../runs/e3-persona-eight-2027-01-01/validation/release.log)
and [served files](../runs/e3-persona-eight-2027-01-01/validation/served.log)
match. We kept the existing private Tailscale route, networks,
profiles and trial choices. New saves for these eight record the
mix version. [Earlier saves](../runs/e3-persona-eight-2027-01-01/validation/live-preserve.log)
and [older Jasper and Isla games](../runs/e3-persona-eight-2027-01-01/validation/live-preserve-v2.log)
kept their original moves, settings, score cards and SGF recipe
through an offline upgrade.

To reproduce the [measurements](../runs/e3-persona-eight-2027-01-01/published/summary.json)
from the saved games, use the pinned Python environment and Node
24.22.3 with installed web dependencies, local model files and
earlier releases. Run from the repository root into an unused folder.
This checks the schedule, decisions, receipts and saved replay results
without new games.

```bash
export PYTHONPATH="$PWD:$PWD/tools"
export KENGGO_MATCH_STUDY=e4-step-tune-2026-12-21
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run=runs/e3-persona-eight-2027-01-01
taskset -c 0-9 .venv/bin/python -B -m tools.persona_eight_report repair1 \
  44415dfd83ae4cabde400645815ebc9fd24e05625ff31133d890540a4ff65c9e \
  "$run/reproduced"
diff -qr "$run/published" "$run/reproduced"
```

The [manifest](../runs/e3-persona-eight-2027-01-01/published/manifest.json)
has SHA-256 `8a2ee9d0ca572ee7556fe21d612a1ffb6ed4a6eebbd2788de3b9f95b2fd7a32b`.
