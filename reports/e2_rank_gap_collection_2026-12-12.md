# KGS rank-gap collection

The pilot found 17 fresh, eligible 6k–7k games on its new pages, 7 with 6k Black and 10 with 6k White. That met the expansion rule.

The collection added 41 training games and 40 unseen-account development games. Newly downloaded archives supplied 81 accepted games and verified local archives supplied 0. Training contributed 9,065 moves. Development contributed 5,137 moves from 3 reserved mover accounts. Each partnership contributes at most two games. The pilot accepted 73 games. After checking 800 more pages, the expansion added 8.

| Matchup | Accepted / goal | Stronger Black / White | Eligible moves | Mover accounts |
| --- | ---: | ---: | ---: | ---: |
| 6k-7k | 20 / 50 | 8 / 12 | 3,926 | 22 |
| 7k-8k | 18 / 30 | 3 / 15 | 4,435 | 20 |
| 1k-2k | 0 / 20 | 0 / 0 | 0 | 0 |
| 2k-3k | 0 / 20 | 0 / 0 | 0 | 0 |
| 3k-4k | 3 / 20 | 1 / 2 | 704 | 6 |
| 8k-8k | 40 / 40 | — | 5,137 | 3 |

Across new and cached listings, 8,535 fresh candidate records paired 6k with 7k. The SGF audit recorded 0.5 komi in 8,471 and 6.5 komi in 49. Of those with recorded 6.5 komi, 12 had 6k Black and 37 had 6k White. The replay and eligibility checks determine which of these games count. The evaluated checkpoint used 6 matching training games. The combined pool for a future fit now has 26, with 6k Black in 9 and White in 17.

The archives contained 3 candidates at 1k–2k and 10 at 2k–3k with recorded 6.5 komi. Of these 13, 13 had a missing or out-of-scope time control. The collector could not retrieve one monthly archive. 246 candidates lacked a verified archive and were excluded.

The source returned 267,111,714 bytes (254.74 MiB) across 1,896 HTTP requests and 1,000 parsed account-month pages. The interval from the first request to the last response was 197.4 minutes. Collection services used 46.517635 CPU seconds on four physical cores. GPU use was zero. Timed replay, verification and test commands used another 1,497.80 CPU seconds through the publication snapshot, 3.88 hours after approval. This excludes untimed preparation, inspection and review.

This collection measures coverage. Testing whether the additions improve KengGo’s playing calibration requires a separate comparison with a fixed training budget, move rule and fresh evaluation games.

The independent check replayed all 81 accepted originals, matched the intake to the frozen listings, and checked source IDs, fingerprints, date splits, eligible moves and partnership limits. The retained local records carry their SGF provenance and outcome masks.

[Coverage review](e2_rank_gap_collection_2026-12-12.html) · [Acquisition plan](../plan/e2_rank_gap_collection_v1.md) · [Reproducibility manifest](../manifests/e2_rank_gap_collection_v1.json) · [Earlier evaluation](e4_light_direct_coverage_2026-12-12.md)
