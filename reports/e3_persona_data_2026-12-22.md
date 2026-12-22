# Data for the first player-personality study

Start by filling game histories for specific accounts. The December release has
22,759 admitted games, but just 59 early games for accounts reserved for
unseen-player validation. The current data marks every player identity
unverified. More games and evidence that they belong to the same account over
time are both needed. [December data release](e2_rank_gap_followup_2026-12-12.md)
· [E3 plan](../plan/go_project_plan_v0.5.md#e3-test-history-and-individual-players)

## Games we have

The audit joined the December release to its saved split memberships and counted
both colors in training. For reserved validation games it counted only the
reserved account's side, or both sides when both accounts were reserved. An
account group is a set of source handles used to prevent leakage between splits.
It does not prove that one person played those games.

| Use | Games | Account groups counted | Median games per group | Groups with 20+ | Groups with 50+ |
| --- | ---: | ---: | ---: | ---: | ---: |
| January–August training | 18,213 | 3,312 | 3 | 422 | 166 |
| September–October population development | 2,245 | 991 | 1 | 39 | 19 |
| January–August reserved validation | 59 | 34 | 1 | 0 | 0 |
| September–October reserved validation | 2,301 | 112 | 17 | 43 | 8 |

The 59 early validation games are outside the 22,759-game release total.
Only three reserved groups have even five early games and five later games
when all ranks and both komi settings are pooled. None has 20 early games.
The 18,213 training games include 7,940 at 6.5 komi and 10,273 at 0.5 komi.
Komi is White's point bonus. Browser play uses 6.5.

| Recorded rank | 6.5-komi groups with 20+ early training games | With 40+ early | With 20 early and 10 later at that rank |
| --- | ---: | ---: | ---: |
| 8k | 15 | 4 | 5 |
| 7k | 16 | 6 | 2 |
| 6k | 18 | 5 | 1 |
| 5k | 18 | 3 | 0 |

Counts are game sides by recorded rank. The last column uses existing
development games to show coverage. The proposed pilot reserves fresh later
games. All reserved evaluation phases keep their current restrictions.

## Pilot size

Start with 5k–8k, where several rank groups already have deep histories.
Use 6.5 komi to match browser play. Aim for 10 distinct accounts per rank in
each of two groups. Use 40 earlier games per
known account to teach the model how to use an identity, 20 earlier games to
adapt each unseen account, and 10 fresh later games per account in both
groups. Treat these as starting sizes and measure adaptation using 5, 10 and
20 of the same earlier games. The target is an exploratory pooled result.
Exact-rank promotion needs the plan's minimum coverage and independent
confirmation. [Evaluation rules](../plan/e0_evaluation_protocol.md#move-prediction-and-recorded-game-outcomes)
· [Chess adaptation precedent](https://www.cs.toronto.edu/~ashton/pubs/maia4all-preprint2025.pdf)

| Group | Target accounts | Earlier game sides still needed | Fresh later game sides needed |
| --- | ---: | ---: | ---: |
| Accounts seen in model A's training | 40 | 188 | 400 |
| Accounts reserved from model A's training | 40 | 794 | 400 |
| Total | 80 | 982 | 800 |

Plan for **about 1,800 additional usable games**, budgeting one useful side
per game. One game can fill two slots when both players qualify for the same
cohort. The table is a worked example with distinct groups assigned to one rank
each. Existing games fill 1,418 of 2,400 earlier slots if the identities check
out. The shortage can grow if some of those accounts fail the continuity check.

The cache audit checked 401,513 listing rows, including the 2,000 pages saved
in the December rank-gap collections, against 2,536 monthly ZIPs. For the
example roster, exact file matches could cover up to 1,066 of the 1,782
missing sides before screening. This comprises 188 earlier sides for known
accounts, 717 earlier sides for unseen accounts and 161 later sides for
unseen accounts. The other 716 sides had no match in the audited holdings.
Screen the matches and check any other local archive copies before sizing
a download.

Listing fields alone cannot confirm komi, clocks, legality or identity.
At an illustrative 20% yield and one useful side per accepted game, 100
slots left after the cache pass would take about 500 candidate files to
screen. Use the probe to measure the actual yield. The previous rank-gap
run targeted different matchups.
[Previous collection results](e2_rank_gap_followup_2026-12-12.md)

## Collect from KGS

1. **Establish account continuity first.** KGS says expired handles can be
   reused. Ask whether a permitted export can provide a stable account
   identifier or account-generation dates. A smaller pilot can use players
   who confirm their own historical games and supply records. Keep unresolved
   identities masked. Preserve alias groups for split checks, keep handle
   mappings local, and publish aggregate results. [KGS account help](https://www.gokgs.com/help/_vi_VN/Accounts.html)
   · [Project identity policy](e1_kgs_eligibility_2026-11-10.md#handle-groups-and-personalization)
2. **Freeze the target lists before opening game records.** Assign each
   target account one study rank. Use the rank shown when the game was played.
   Prioritize early account-months for the reserved players and uninspected
   September–October games for both groups. Reserve later game IDs before
   fitting. Exclude E7's protected groups and games, and keep games involving
   reserved validation accounts out of shared training regardless of color.
   For the first pass use the existing 2025 dates, even ranked 19×19 games,
   Japanese rules, 10–30 minutes of main time and three to five overtime
   periods of 20–60 seconds.
   Reuse the archive reader with an account-based queue. The rank-gap
   collector skips earlier games for validation accounts. Route those
   games to the existing validation prefix in the persona intake so they can
   supply adaptation moves for the reserved player.
   [Data and split contract](../plan/e1_game_and_data_contract.md)
   · [Rank-gap routing](../src/kenggo/cached_coverage_audit.py#L150)
3. **Use the local monthly archives first.** Look for the exact game original
   in either player's saved ZIP. For gaps use the KGS account-month listings
   and monthly archives with the existing authorized route if its permission
   covers this collection, or use a KGS-provided export. Prior collectors
   already check archive provenance and keep request receipts. The KGS help
   describes automated-download restrictions, so confirm the route and budget
   before a new run. [KGS archive help](https://www.gokgs.com/help/_de_DE/faq_en.html)
   · [Previous collection procedure](../plan/e2_rank_gap_followup_v1.md)
4. **Measure yield before scaling.** Propose 50 new account-month pages after the
   cache pass, up to 120 total HTTP requests, 128 MiB and two hours. Use one
   stream and at least five seconds between request starts under the permitted
   route. Stop on an access restriction. Count usable additions and remaining
   shortages separately by rank, account and date window. Scale only the
   windows with verified identities and enough additions to justify the next
   budget. If account depth or continuity remains too thin, narrow the pilot
   or seek the export.
5. **Check every admitted record.** Match the archive listing and ZIP member,
   preserve the original SGF, and deduplicate by source ID, bytes and move
   sequence. Apply the existing source, bot, rules, komi, clock and legal
   replay checks. Report both colors and distinct opponents so a few repeated
   matchups do not dominate. Keep earlier adaptation games out of later
   evaluation. Use the same recorded moves to compare the correct identity,
   default identity and a shuffled identity at the same rank against the
   matched extra-training population control. [Source checks](../docs/e1_source_audit.md)
   · [E3 comparison](../plan/go_project_plan_v0.5.md#e3-test-history-and-individual-players)

## Reproduce the audit

Run these with the saved December inputs in the locked CPU workspace.

```bash
uv run --locked python runs/e3-persona-coverage-2026-12-22/audit.py
uv run --locked python runs/e3-persona-coverage-2026-12-22/cache_audit.py
```

The corpus audit checks the pinned December membership and canonical data and
reconciles 18,213 training games, 4,546 development games and 4,017,837 training
moves. It reads the validation prefix separately. The cache audit reads saved
listing fields and ZIP directories and excludes previously opened game IDs in
the available exposure records. No new games were downloaded and no training
occurred. Learning curves and training or validation loss are inapplicable.
The source files and aggregate results are local to this checkout.
[Corpus counts](../runs/e3-persona-coverage-2026-12-22/coverage.json)
· [Cache counts and quota calculation](../runs/e3-persona-coverage-2026-12-22/cache.json)
· [Single-page review](../runs/e3-persona-coverage-2026-12-22/review.html)
