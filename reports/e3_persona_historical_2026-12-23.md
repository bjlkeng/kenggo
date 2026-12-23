# Older KGS games for 11k and 12k players

**Five new usernames at 11k and five at 12k each have 40 earlier games
and ten games on later dates.** The [local ZIP](../runs/e3-persona-historical-2026-12-22/historical-kgs.zip)
contains 500 distinct original SGFs, split into history and evaluation
folders for each username. The games span 15 December 2012 to 10 May 2013.

The [previous search](e3_persona_kyu_search_2026-12-22.md) required ten
games during September and October 2025. This historical study uses each
player's own dates. The 2025 benchmark remains unchanged at 143 of 265
usernames meeting both targets, including zero of 23 at 11k and three
of 19 at 12k. Keep the two studies separate.

## How the sample was chosen

I followed opponents from saved monthly listings into the
[KGS archives](https://www.gokgs.com/archives.jsp). A March 2013 listing
for one 12k player gave leads at both ranks. I looked up adjacent months
when one month had too few usable games. The table counts usernames
whose ZIPs I downloaded. The players are a sample of active accounts
connected through opponents.

| Recorded rank | Usernames downloaded | Games passing file checks | Games after opponent exclusions | Complete usernames | History | Evaluation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11k | 7 | 446 | 366 | 5 | 200 | 50 |
| 12k | 8 | 447 | 375 | 5 | 200 | 50 |
| Total | 15 | 893 | 741 | 10 | 400 | 100 |

I checked ranked, even 19×19 games with Japanese rules, 6.5 komi and
the existing time limits. I matched the listings to the original SGFs,
replayed the moves and checked source IDs, file hashes and move sequences
against the previous collections. Each username has one chosen rank.
I excluded known bots, protected groups and reserved groups. I also set
aside one username with 2,116 starts in March 2013, including 80 to 94
in each hour of the day across the month. This suggests possible automation.
Its listing supplied leads only.

Of the 893 games, 83 involved a training opponent and 69 involved another
candidate. I excluded those games. Neither player in any of the selected
games belongs to the 3,312 groups in the 2025 training data. The
[five incomplete histories](../runs/e3-persona-historical-2026-12-22/summary.json)
have 24 and 29 games at 11k and 3, 19 and 44 games at 12k.

For each qualifying username I kept the first 40 eligible games, skipped
any others on the 40th game's date and reserved the next ten games. Each
set of 50 fits within 365 days. The archive gives calendar dates, so this
rule avoids guessing the order of games on the same day. Both colors of
each game stay together. The [date ranges](../runs/e3-persona-historical-2026-12-22/review.html)
show each cutoff. The [index](../runs/e3-persona-historical-2026-12-22/selected.jsonl)
records the target color, recorded rank, source and hashes.

## What these games can test

I recommend using this as a separate historical pilot. Freeze the shared
model and adaptation procedure before using the ten later games per name.
Compare changes in move prediction with the correct username, the default
profile and a different username of the same rank on the same positions.
Keep the evaluation games out of fitting and tuning.

The current model learned from games played years after this sample.
Results with that model would describe how well it transfers to an older
period. A test of prediction into the future needs a model trained before
the evaluation period. A KGS username can change hands. Identity remains
unverified and all training flags remain disabled. No model was trained
or evaluated.

## Cost and checks

The manual session ran for 27.3 minutes across 56 monthly listings and
32 ZIPs totaling 16,047,579 bytes. All 91 deliberate actions started at
least 12.4 seconds apart, excluding browser asset requests. The
[session record](../runs/e3-persona-historical-2026-12-22/session.json)
includes sign-out. The selected ZIP has SHA-256
`d04a504db404e5ed24249acefee42f18a1d98b43d3558dbd1b25c42216a595b2`.
Run these checks from the repository root with the local evidence.

```bash
(
    set -e
    run=runs/e3-persona-historical-2026-12-22
    for step in seed prior check export
    do
        uv run --locked python "$run/$step.py" --check-only
    done
    uv run --locked python "$run/verify.py"
)
```
