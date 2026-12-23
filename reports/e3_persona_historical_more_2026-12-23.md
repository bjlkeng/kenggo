# Ten historical KGS players at each rank from 12k to 1k

**120 distinct KGS usernames now have 40 earlier games and ten games
on later dates at one recorded rank.** The [local archive](../runs/e3-persona-historical-more-2026-12-23/historical-kgs.zip)
contains 4,800 history games and 1,200 evaluation games. The
[rank viewer](../runs/e3-persona-historical-more-2026-12-23/review.html)
shows the dates and opponent counts for each player.

We kept the [first ten histories](e3_persona_historical_2026-12-23.md)
and their 500 original files unchanged. This search added 110 usernames
and 5,500 games. None of the 120 usernames belongs to the separate
[2025 benchmark](e3_persona_kyu_search_2026-12-22.md), where 143 of 265
usernames meet the targets. That benchmark still uses September and
October 2025 for evaluation. The historical sample uses dates specific
to each player, spanning 1 November 2010 to 10 May 2013 overall.

## Coverage

The first four numeric columns cover this search only. Downloads count
usernames whose monthly ZIPs we saved. Usable games passed the file checks
and opponent exclusions. We kept 50 games per qualifying username.

| Rank | Downloads | Games passing file checks | Usable games | Players added | Historical players |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12k | 18 | 553 | 466 | 5 | 10 |
| 11k | 14 | 561 | 450 | 5 | 10 |
| 10k | 11 | 868 | 686 | 10 | 10 |
| 9k | 14 | 886 | 687 | 10 | 10 |
| 8k | 10 | 1,026 | 785 | 10 | 10 |
| 7k | 13 | 1,198 | 918 | 10 | 10 |
| 6k | 10 | 895 | 710 | 10 | 10 |
| 5k | 10 | 889 | 699 | 10 | 10 |
| 4k | 11 | 1,005 | 812 | 10 | 10 |
| 3k | 10 | 841 | 720 | 10 | 10 |
| 2k | 10 | 898 | 762 | 10 | 10 |
| 1k | 11 | 1,023 | 795 | 10 | 10 |
| Total | 142 | 10,643 | 8,490 | 110 | 120 |

The [candidate counts](../runs/e3-persona-historical-more-2026-12-23/coverage.json)
include checked months and shortfalls for the 32 other usernames. These
counts cover only the months examined. We stopped once every rank had ten
complete histories.

## Selection and limits

We followed opponents from saved [KGS listings](https://www.gokgs.com/archives.jsp),
favoring repeated appearances at the target rank and checking nearby
months for incomplete histories. We used ranked, even 19×19 games with
Japanese rules, 6.5 komi and the existing time limits. We matched original
SGFs to listings, replayed the moves and checked source IDs, file hashes
and move sequences against earlier collections and within this search.

We excluded known bots and protected or reserved groups on either side.
We also excluded earlier historical participants as new targets. Of the
10,643 games passing file checks, 1,332 involved another candidate,
801 a training opponent and 20 a possible automated opponent. We set
aside all 2,153. One new listing showed 428 starts spread across all 24
hours of the day over a month. We used it only for leads. Activity alone
cannot establish automation. Neither side of any selected game belongs
to the 3,312 groups in the 2025 training data.

For each player we took the first 40 usable games, skipped any other
games on the 40th game's date and kept the next ten. Each set fits within
365 days. The ZIP index records the target color, rank, dates, provenance
and hashes. Keep both sides of each evaluation game out of fitting.

The sample favors active players connected through opponents. Of the
6,000 selected games, 5,191 come from 2013. A KGS username can change
hands. Identity remains unverified and training remains disabled. No
model was trained or evaluated. This sample can support a historical
comparison of a player's own history with another same-rank player's
history. A model fit on 2025 games cannot establish prediction into the
future on these earlier games.

## Cost and verification

The [request ledger](../runs/e3-persona-historical-more-2026-12-23/session.json)
records two batches over 129.0 minutes. The project client made 586
serial requests, including authentication, 349 monthly listings and
233 ZIPs totaling 100,482,638 bytes. Starts were at least 12.35 seconds
apart. No request failed. The two batches stayed within 360 listings,
650 requests, 512 MiB of ZIPs and six hours.

The second replay reproduced the [accepted game index](../runs/e3-persona-historical-more-2026-12-23/accepted.jsonl).
The [final index](../runs/e3-persona-historical-more-2026-12-23/selected.jsonl)
and archive contain 6,000 distinct games. The ZIP has SHA-256
`e59422757b4e73a98b51a3fc0cb73d804db14b80dddc030716b538181a9e6116`.
Run these offline checks from the repository root with the local evidence.

```bash
(
    set -e
    run=runs/e3-persona-historical-more-2026-12-23
    for step in prior leads ledger check export coverage review
    do
        uv run --locked python "$run/$step.py" --check-only
    done
    uv run --locked python "$run/verify.py"
)
```
