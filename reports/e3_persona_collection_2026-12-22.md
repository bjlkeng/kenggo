# KGS player-personality game collection by rank

Downloaded **1,788 usable games** from 380 new KGS
monthly archives. These supplied 1,837 target game sides across
12 of the 12 recorded ranks. The saved cache supplied another
1,969 games. Originals and validated game references stay in the
local run directory. No model training took place.

The first audit proposed 5k–8k. This collection extends the same history targets
to the 12k–1k browser range. We selected 120 account groups represented in
existing training and 112 groups from the existing validation reservation.
The reserved roster has 6 at 12k and 6 at 11k. The target is ten at
each rank. The game-side shortfall covers the selected roster. The earlier
targets include eligible games already admitted in December. The table shows
additions to that corpus.
[First data audit](e3_persona_data_2026-12-22.md)

## Coverage

| Rank | Cached sides | Newly downloaded sides | Earlier sides needed | Later sides needed | Known groups with both windows filled | Reserved groups with both windows filled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12k | 42 | 51 | 112 | 123 | 2/10 | 1/6 |
| 11k | 13 | 88 | 275 | 137 | 0/10 | 0/6 |
| 10k | 53 | 207 | 84 | 116 | 4/10 | 1/10 |
| 9k | 112 | 228 | 25 | 80 | 7/10 | 3/10 |
| 8k | 125 | 139 | 86 | 110 | 9/10 | 0/10 |
| 7k | 177 | 141 | 52 | 87 | 9/10 | 2/10 |
| 6k | 219 | 99 | 33 | 80 | 5/10 | 6/10 |
| 5k | 142 | 244 | 21 | 35 | 7/10 | 7/10 |
| 4k | 300 | 250 | 20 | 19 | 8/10 | 9/10 |
| 3k | 299 | 99 | 12 | 43 | 6/10 | 8/10 |
| 2k | 243 | 146 | 20 | 39 | 8/10 | 6/10 |
| 1k | 256 | 145 | 0 | 17 | 9/10 | 8/10 |

There are **1,626 game sides still needed**
in the selected roster, including 740 earlier and
886 later sides. A game can fill a slot for each qualifying
player. Targets are 40 earlier games for known groups, 20 earlier games for
reserved groups, and 10 later games per group for evaluation. Counts credit
games at the target recorded rank in both windows.
The archive records cover every account-month for the selected groups still short of games.

## Scope and costs

The run uses ordinary ranked KGS games on a 19×19 board with Japanese rules,
6.5 komi, and the established time-control limits. January–August 2025 supplies
earlier games. September–October supplies later games. Earlier games for
reserved accounts go to their adaptation prefix. Games with protected final
groups stay out of both fitting and this intake. Raw archives can contain extra
members. The collector reads only the selected game originals.

The source made 651 new listing-page retrievals and
1,052 HTTP requests and recorded 189.7 MiB of
responses. The online collection spanned 2.6
hours and used 5.0 CPU minutes. The minimum time
between request starts was 5.000 seconds. The first attempt paused after a ZIP
body timed out. The continuation reused the saved pages, kept the original
request budget and extended ZIP reading to 90 seconds. A second interruption left no byte count. The recovery charged 8 MiB against the budget and verified the archives saved before the failure.

The collector ran out of eligible account-months to query. Network and intake resource costs are in the local record.

Record checks match SGF dates, players, ranks, source IDs, ZIP members and
hashes. The existing admission checks and full-history legal replay ran before
crediting a game. The archive provides historical handles. Account continuity
across the two windows remains unverified for the selected groups.

## Evidence

The local pool lists each accepted ZIP member and the target sides it supplies.
The account coverage file records the remaining shortages by date window, rank,
color and distinct opponents. The report counts a game as a download when its
original archive is inside this collection, including archives reused in later
waves.

Collection plan SHA-256 `6caddde86d2e200912f76cf32bcd96f405fdde17e6b470c3f8576478c036f98c`.
Accepted game index SHA-256 `f9c3bdbdfe99e1fac261c9089bb981db2ea62927bb6c61458451380902262535`.

From the repository root, run `uv run --locked python runs/e3-persona-collection-2026-12-22/verify.py --check-only`
to check the saved evidence against the original game files.

[Review page](../runs/e3-persona-collection-2026-12-22/review.html) ·
[Verified totals](../runs/e3-persona-collection-2026-12-22/verified.json) ·
[Accepted game index](../runs/e3-persona-collection-2026-12-22/accepted-games.jsonl) ·
[Account coverage](../runs/e3-persona-collection-2026-12-22/account-coverage.json)
