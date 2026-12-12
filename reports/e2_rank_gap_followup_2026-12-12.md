# Follow-up KGS collection for the five training gaps

The follow-up added **46 training games** with 8,775 eligible moves from 54 player groups. The two collections have filled 87 of the 140 training slots. 53 remain open.

| Stronger vs weaker | Added with stronger Black | Added with stronger White | Still needed, Black / White | All training games at 6.5 komi |
| --- | ---: | ---: | ---: | ---: |
| 6k vs 7k | 11 | 6 | 6 / 7 | 43 |
| 7k vs 8k | 0 | 0 | 12 / 0 | 30 |
| 1k vs 2k | 1 | 2 | 9 / 8 | 4 |
| 2k vs 3k | 5 | 4 | 5 / 6 | 11 |
| 3k vs 4k | 9 | 8 | 0 / 0 | 21 |

## What the original game records showed

| Matchup | Originals inspected | Recorded 6.5 komi | Of those, missing or out-of-scope clock |
| --- | ---: | ---: | ---: |
| 6k vs 7k | 2,798 | 44 | 21 |
| 7k vs 8k | 2 | 1 | 1 |
| 1k vs 2k | 7,802 | 6 | 2 |
| 2k vs 3k | 6,209 | 22 | 12 |
| 3k vs 4k | 415 | 25 | 5 |

The human KGS pool now contains 18,213 training games and 4,546 held-out development games, 22,759 in total. The existing checkpoint used 18,126 training games. The first collection filled the separate 40-game 8k development quota.

The collector read 1,000 of 1,000 attempted new account-month pages. It made 1,679 requests and received 220,278,409 bytes. 2 archive routes failed after any transport retries. Of 17,467 distinct candidate games, 241 still lacked a verified archive. The recorded stopping reason was `all_planned_pages_checked`.

The source service used 111.863333 CPU seconds over 2.96 elapsed hours, with zero GPU use. Independent source reconstruction and replay used 95.87 CPU seconds. These figures cover the named operations. Preparation, tests and project review are separate.

The collection used the original clocks, ranks, 6.5 komi, split and two-game partnership limit. Each accepted original was replayed and checked against its ZIP member, source listing, duplicate history and canonical training record. Playing calibration has not been measured on the new data.

[Coverage chart](e2_rank_gap_followup_2026-12-12.html) · [First collection](e2_rank_gap_collection_2026-12-12.md) · [Data selection](../plan/e2_rank_gap_followup_v1.md) · [Reproducibility manifest](../manifests/e2_rank_gap_followup_v1.json)
