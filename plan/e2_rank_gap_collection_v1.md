# KGS collection for thin rank pairings

The owner approved this collection on 12 December 2026 under `kenggo-ydo.22`. The light-direct evaluation scored 70–73% for 6k against 7k. Its target was 59.35%. Only six training games paired those ranks under the evaluation’s rules, and 6k had Black once. At 8k the model scored 60% against same-rank Human SL with a 50% target. There were 520 matching same-rank games in training, but only ten in the reused unseen-account move-prediction sample. Both targets fell inside the intervals adjusted for testing multiple matchups. This study measures how many fresh human records can fill those gaps. [Coverage audit](../reports/e4_light_direct_coverage_2026-12-12.md)

## Games and splits

Use ordinary ranked KGS 2025 games on a 19×19 board, Japanese rules, 6.5 komi, no handicap or setup stones, 10–30 minutes of main time and three to five Japanese overtime periods of 20–60 seconds. Apply the existing presumed-human, account-alias, bot, owner-exclusion and full-history legality checks. Keep the previously accepted masks for missing clocks and unsupported results. [KGS admission](../manifests/e1_kgs_admission_policy_v2.json) · [Split definition](../manifests/e1_split_config_v2.json)

| Use | Matchup | Target additions |
| --- | --- | ---: |
| January–August training | 6k against 7k | 25 with 6k Black and 25 with 6k White |
| January–August training | 7k against 8k | 15 per stronger-player color |
| January–August training | 1k against 2k, 2k against 3k, 3k against 4k | 10 per stronger-player color per matchup |
| September–October development | 8k against 8k | 40 games with a reserved, unseen-account mover |

Only reserved players’ moves count in development. Check both players against the reserved cohorts before using training records. Exclude past training, stopping, diagnostic and opening games, previous rejected duplicate records, and protected finals. Check source ID, SGF bytes and move sequence. Accept up to two games for an unordered pair of account groups across the batch. The six targets are collection goals. Engine strength is outside this data intake.

## Pilot and expansion

Freeze 200 new account-month pages for the pilot and up to 800 further pages for a conditional expansion. Choose accounts by historical rank, color, month and prior examples under matching rules. Give extra weight to accounts that previously played 6k Black against 7k White. Consult local archive copies first. Freeze game IDs and their order before consulting results for validation. Keep source files and canonical records locally.

The expansion needs at least five new, accepted 6k–7k games listed on the pilot’s newly queried pages. At least two must have 6k Black and two must have 6k White. A verified cached copy can supply the SGF for a newly listed game. Previously cached listings alone cannot open the expansion. If the gate fails, report the yield and stop. Keep all original pilot decisions when expanding.

| Limit | Pilot | Including expansion |
| --- | ---: | ---: |
| New account-month pages | 200 | 1,000 |
| HTTP requests including login, redirects and retries | 450 | 2,200 |
| Response bytes | Shared | 512 MiB |
| Request spacing | ≥5 seconds, one stream | Same stream limit |
| Resources | Up to four physical CPU cores | Zero GPU |

The collection window closes at 10:47 UTC on 12 December. Validation and reporting must finish by 04:47 UTC on 13 December. The source base is `ab4b602bb4b951d4db07aa063a6277dff2812dbd`. [Frozen settings](../configs/e2_rank_gap_collection_v1.json)
