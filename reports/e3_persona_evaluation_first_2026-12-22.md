# Finding KGS players with enough evaluation games

**Ten more usernames meet both game counts.** The
[previous search](e3_persona_coverage_gaps_2026-12-22.md) left 128 of
247 usernames with enough games. The expanded roster has **138 of 259**.
Nine of the ten additions are known to the training corpus. One is a
held-out 4k username.

I checked 28 new usernames in the [KGS archives](https://www.gokgs.com/archives.jsp).
Before looking up earlier months, I required ten usable games from September
and October 2025 combined at the chosen rank. Twelve usernames qualified.
Known usernames need 40 games through August 2025 at that rank. Held-out
usernames need 20. The [individual counts](../runs/e3-persona-evaluation-first-2026-12-22/review.html)
show the two remaining gaps. One 10k and one 8k username each need 34 more
earlier games.

## Games added

The [local ZIP](../runs/e3-persona-evaluation-first-2026-12-22/kgs-evaluation-first.zip)
contains **1,553 distinct new games** for the twelve usernames, with the
original SGF files and an index. Each SGF records one game. There are 208
games from 2024, 685 from January through August 2025 and 660 from the
evaluation period. Six other games passed the game checks but belonged
to candidates below the evaluation threshold. I left them out of the ZIP
and roster.

Either player can contribute a history or evaluation example when their
rank and group qualify. The downloads contributed 1,590 player sides for
the twelve names. Saved games supplied 220 more sides, including 80 games
that were already on disk but new to the username index. Checking opponents
in the ZIP added 382 sides for 38 names on the previous roster. One filled
an earlier gap at 11k. The rest added games where the count was already met.

The [combined index](../runs/e3-persona-evaluation-first-2026-12-22/complete-index.jsonl)
now has **12,649 player sides in 10,954 games**. Of 121 incomplete usernames,
nine need earlier games only, 67 need evaluation games only and 45 need both.
Each missing game below is one player's shortfall. Extra games for another
player cannot fill it.

| Rank | New names | New meeting both | Total meeting both | Missing earlier games | Missing evaluation games |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12k | 0 | 0 | 3 of 19 | 170 | 145 |
| 11k | 0 | 0 | 0 of 23 | 477 | 204 |
| 10k | 1 | 0 | 5 of 23 | 157 | 116 |
| 9k | 1 | 1 | 13 of 23 | 20 | 80 |
| 8k | 4 | 3 | 13 of 25 | 120 | 110 |
| 7k | 1 | 1 | 12 of 21 | 48 | 87 |
| 6k | 1 | 1 | 12 of 21 | 21 | 80 |
| 5k | 1 | 1 | 15 of 21 | 21 | 35 |
| 4k | 2 | 2 | 19 of 22 | 20 | 19 |
| 3k | 0 | 0 | 14 of 20 | 12 | 43 |
| 2k | 0 | 0 | 14 of 20 | 20 | 39 |
| 1k | 1 | 1 | 18 of 21 | 0 | 17 |
| **All** | **12** | **10** | **138 of 259** | **1,086** | **975** |

None of the eight 11k or six 12k candidates reached ten evaluation games
in the records checked. The roster also still lacks four held-out names
at each of those ranks. I recommend keeping the ten complete additions and
targeting different 11k and 12k opponents who appear repeatedly in saved
September and October listings. Check their evaluation games before
requesting older months. Keep the evaluation dates fixed for this study.

## Checks and cost

I fixed each candidate's rank and group before downloading games, checked
the archive listings against the SGFs and replayed the moves. The checks
exclude duplicate sources, files and move sequences. Earlier archives keep
their original date exclusions from the 2025 training data. Held-out games
can contribute only the held-out player's side. Protected final groups stay
out. A [KGS username can change hands](e3_persona_username_histories_2026-12-22.md).
Identity verification and training remain disabled. No model was trained
or evaluated.

The manual session took 30.4 minutes. I opened 60 monthly listings and
downloaded 35 ZIPs totaling 12,189,160 bytes. The 98 deliberate actions
started at least 12.3 seconds apart, excluding browser asset requests.
The [download summary](../runs/e3-persona-evaluation-first-2026-12-22/summary.json)
and [coverage by username](../runs/e3-persona-evaluation-first-2026-12-22/coverage.json)
record the inputs and file hashes. The combined index has SHA-256
`d4add38cdd0cb8636880c0b9b1577c45fecff209156fb3448334c7726fc0de4d`.
To check the local records from the repository root, run the following.

```bash
run=runs/e3-persona-evaluation-first-2026-12-22
uv run --locked python "$run/inventory.py" --check-only
uv run --locked python "$run/prepare.py" --check-only
uv run --locked python "$run/check.py" --check-only
uv run --locked python "$run/export.py" --check-only
uv run --locked python "$run/reconcile.py" --check-only
```
