# Searching KGS for more 11k and 12k players

**None of the 30 new usernames checked at 11k and 12k reached ten
evaluation games in the records examined.** At other ranks, six more
usernames reached ten. Five also have enough history. That brings the
roster from [138 of 259](e3_persona_evaluation_first_2026-12-22.md)
to **143 of 265**.

## Where the search fell short

I used opponents in saved KGS listings to find players active around
September 2025. I checked 15 new names per rank on the
[KGS archive website](https://www.gokgs.com/archives.jsp), including
12 names outside the existing training and held-out groups. Those 12
remained outside the study. I checked a second month for the most
promising available name at each rank.

| Rank | Monthly listings | Game rows | New possible games across all names | Most possible for one name | Existing names meeting both targets |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11k | 16 | 577 | 17 | 5 | 0 of 23 |
| 12k | 16 | 1,340 | 6 | 4 | 3 of 19 |

The [screening counts](../runs/e3-persona-kyu-2026-12-22/screen-stats.json)
exclude previously seen games, wrong ranks, handicap games, known bots and
ineligible opponents. The maximum for one name adds its previously verified
evaluation games and assumes every remaining new game passes file checks.
Even that maximum fell short. I skipped ZIPs for these names. The counts
cover the months checked. Other months could contain more games.

I recommend keeping the current evaluation dates fixed. For a broader
search at these ranks, first find more opponents through independent
listings. Check both evaluation months when the first month shows
same-rank activity. Older games alone cannot fill the evaluation gaps.

## Six more histories

I checked saved games for both players and looked up earlier months only
after confirming ten fresh games at one recorded rank in September and
October 2025 combined. All six names had appeared in the training corpus.
They need 40 earlier games at that rank through August 2025. A held-out
name would need 20. Letters replace usernames in the
[individual counts](../runs/e3-persona-kyu-2026-12-22/review.html).

| Username | Earlier on file | Earlier downloaded | Earlier total | Evaluation total | Earlier still needed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9k A | 1 | 3 | 4 | 12 | 36 |
| 8k A | 29 | 47 | 76 | 29 | 0 |
| 8k B | 27 | 19 | 46 | 18 | 0 |
| 6k A | 7 | 129 | 136 | 11 | 0 |
| 4k A | 58 | 0 | 58 | 73 | 0 |
| 4k B | 23 | 148 | 171 | 10 | 0 |

The [download ZIP](../runs/e3-persona-kyu-2026-12-22/kgs-kyu-search.zip)
contains 392 distinct new SGF game records, including 346 earlier games
and 46 evaluation games. The [six histories](../runs/e3-persona-kyu-2026-12-22/new-histories.jsonl)
also use 252 previously saved games. One 4k history came entirely from
saved records. The 9k player often played at 8k in earlier months, so
those games could not fill the 9k gap.

Of the 252 saved games, 31 were new to the username index. The downloads
also contributed 74 opponent sides for 13 previous names without filling
any of their gaps. The [combined index](../runs/e3-persona-kyu-2026-12-22/complete-index.jsonl)
now covers 13,367 player sides in 11,377 distinct games. Ten usernames
need only earlier games, 67 need only evaluation games and 45 need both.
The [coverage record](../runs/e3-persona-kyu-2026-12-22/coverage.json)
gives the remaining counts by name and rank.

## Collection checks

The manual session covered 39 names and 48 monthly listings in 17.8 minutes.
The 61 deliberate actions started at least 12.4 seconds apart, excluding
browser asset requests. Nine ZIPs totaled 4,035,644 saved bytes. One further
download, August for 4k B, returned no completed file. I counted the attempt,
skipped that month and used July. The numbers above exclude that missing ZIP.

I compared source IDs, file hashes and move sequences against previous
records, checked rank and date against the original SGFs, and replayed
every retained game. Protected final groups stayed out. No held-out games
entered these six histories. A username may change hands. Identity masks
remain in place. No training or model evaluation occurred.

The [download summary](../runs/e3-persona-kyu-2026-12-22/summary.json)
records the source files and hashes. The combined index has SHA-256
`088c98dcf069ceb1788f4f4a9fe06fba7282e6fd189fc739ee100df1121f8f76`.
Run the following checks from the repository root with the local archives.

```bash
(
    set -e
    run=runs/e3-persona-kyu-2026-12-22
    for step in discover wider baseline prepare more august screen_stats check export reconcile profiles
    do
        uv run --locked python "$run/$step.py" --check-only
    done
    uv run --locked python "$run/verify_pack.py"
)
```
