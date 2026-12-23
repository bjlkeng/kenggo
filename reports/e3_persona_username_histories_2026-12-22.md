# KGS histories by username

The manual search added **618 distinct games** from 2 November 2022 through
31 December 2024. They cover all twelve ranks from 12k to 1k. The two
older searches now supply **712 games**. All 712 are in the local username
index alongside the relevant 2025 games.

## What a username means

Use the lowercase KGS name to group games at the player's recorded rank.
Keep the same name in one cohort across years. [KGS account help](https://www.gokgs.com/help/_vi_VN/Accounts.html)
explains that expired names can be registered again while old games remain
in the archive. A history describes play under that name. It cannot establish
who played every game.

The username study extends the history window back to November 2022 and
ends it in August 2025. September and October 2025 remain separate for
evaluation. Earlier games involving a reserved username supply history
only for the reserved side. Protected final groups stay out. The existing
2025 intake and [identity masks](../plan/e1_game_and_data_contract.md)
are unchanged. No model was trained or evaluated.

## Coverage

Fourteen searched names supplied games. Counting eligible opponents too,
the new games supply 709 player sides for 46 usernames. A side counts when
the player's rank matches the chosen rank for that name. Known usernames
need 40 earlier games, reserved usernames need 20, and both need 10 later
games. Surplus games deepen one history without filling another name's gap.

| Username set | New sides | Earlier gaps filled | Earlier gaps left | Later gaps left | Names meeting both targets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 232 | 638 | 13 | 657 | 886 | 125 |
| 15 additional known names | 71 | 36 | 371 | 92 | 3 |

The [first older search](e3_persona_earlier_archives_2026-12-22.md) filled
70 of the original 740 earlier slots. This search filled another 13.
One reserved 6k name and one additional known 12k name reached their earlier
targets. Each still needs eight later games. No new name reached both targets.
The original roster still lacks four reserved names at 11k and four at 12k.

## Downloads and checks

I checked 45 monthly listings for 30 usernames in the
[KGS archives](https://www.gokgs.com/archives.jsp). I started with gaps,
then used January activity and available evaluation games to find deeper
histories across the ranks. I saved 24 ZIPs totaling 7,844,985 bytes.
The session took 18.3 minutes. The 73 deliberate site actions started at
least 12.5 seconds apart. This excludes automatic browser asset requests.

Of 1,852 matching rows, 15 games from 2022, 16 from 2023 and 587 from 2024
passed. Checks matched each listing to its original SGF, excluded bots
identified by the project and deduplicated source IDs, bytes and move
sequences against prior holdings. Games passed full legal replay, ranked
even 19×19, Japanese rules, 6.5 komi and clock checks. The only remaining
production exclusion for these games is their date.

## Local data

The [original collection](e3_persona_collection_2026-12-22.md) and
[additional search](e3_persona_manual_search_2026-12-22.md) supplied 4,141
distinct 2025 candidates. With the older games, the candidate pool contains
4,853 games. The username index uses 4,031 of the 2025 candidates that
match the study's selections and cohort rules, all 712 older games, and
4,577 existing corpus games. It covers 9,320 distinct games and 235 of
247 selected names.

The [username index](../runs/e3-persona-handles-2026-12-22/username-histories.jsonl)
records the date, rank, color, source and role of each player side.
The [new game index](../runs/e3-persona-handles-2026-12-22/historical-games.jsonl)
points to the original ZIPs and SGF members. Its SHA-256 is
`4ca83eaba3f12020d09878686f10a0e2c3b6e01e1442bd29416631984b6bf37e`.
The [coverage record](../runs/e3-persona-handles-2026-12-22/username-coverage.json)
pins the inputs and index. The [rank breakdown](../runs/e3-persona-handles-2026-12-22/review.html)
shows games and remaining gaps. These files stay local.

To reproduce the checks from the repository root, run each command with
the saved archives and the locked Python environment.

```bash
uv run --locked python runs/e3-persona-handles-2026-12-22/baseline.py --check-only
uv run --locked python runs/e3-persona-handles-2026-12-22/intake.py --check-only
uv run --locked python runs/e3-persona-handles-2026-12-22/usernames.py --check-only
```
