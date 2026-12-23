# Which KGS coverage gaps can older games fill?

**128 of 247 usernames meet both targets.** Seven more could qualify
through older games alone. They need 108 player sides between them.
The other 112 incomplete names lack games in September–October 2025.
Even perfect history coverage would leave the study at 135 qualifying
usernames under this split.

| Missing games | Usernames |
| --- | ---: |
| History only | 7 |
| Evaluation only | 67 |
| Both | 45 |
| Neither | 128 |

The [username study](e3_persona_username_histories_2026-12-22.md) requires
40 earlier games for known usernames and 20 for held-out usernames. Both
need 10 evaluation games at the same recorded rank. Earlier games run
through August 2025. Each eligible player in a game can fill one slot.
The counts below exclude the eight missing held-out names, four each
at 11k and 12k.

| Selected names | Meet both targets | Missing history slots | Missing evaluation slots |
| --- | ---: | ---: | ---: |
| Original 232 | 125 | 657 | 886 |
| Additional 15 | 3 | 362 | 89 |
| All 247 | 128 | 1,019 | 975 |

The [rank breakdown](../runs/e3-persona-gaps-2026-12-22/review.html)
shows the largest gap at 11k, with zero of 23 names meeting both targets.
At 12k, three of 19 qualify. One name each at 11k, 5k and 1k needs
just one more evaluation game.

## What another search found

I targeted the seven usernames that already had enough evaluation games.
After checking the saved listings, I visited 18 unsearched monthly pages
for six names in the [KGS archives](https://www.gokgs.com/archives.jsp).
The remaining 11k name had no pre-2025 months listed. Its original 2025
search already covered the history window.

The four ZIPs contained 319 matching listing rows. The checks excluded
103 previously seen games, 130 for rules or komi, 76 for time controls
and nine for an unclear played variation. One 10k game from 18 June 2025
passed the original-file and legal replay checks. It added two player
sides and filled one missing slot. The other player already had enough
history. No pre-2025 game passed this time.

The original collection credited only the colors it targeted. I checked
the other color in those games against the 15 additional known usernames
selected later. The original SGFs confirmed 17 earlier and 19 later sides.
Eight filled history gaps and three filled evaluation gaps. All 36 stayed
in the same date window as the originally credited player. No reserved
or protected games entered this additional set.

This leaves history-only gaps of 30 games at 11k, 25, 17 and two at 10k,
20 at 2k, 12 at 3k and two at 5k. I recommend checking evaluation coverage
first when looking for new usernames, especially at 11k and 12k. Search
older months for players with enough evaluation games and evidence of play
at the target rank. A separate study could reserve a later period within
an older archive before training. It would need its own split and results.

## Local evidence

The manual session lasted 7.9 minutes. Its 25 deliberate actions started
at least 12.3 seconds apart, excluding browser asset requests. ZIP downloads
totaled 3,081,131 bytes. No training or model evaluation took place. A
username may change hands. The existing identity masks remain in effect.

The [updated index](../runs/e3-persona-gaps-2026-12-22/complete-index.jsonl)
has 10,457 player sides in 9,321 distinct games. Its SHA-256 is
`378e733ccf3bb7b5e06690db117f571aff0943dbcc86bb70b3ab31161d560704`.
The [gap summary](../runs/e3-persona-gaps-2026-12-22/gap-summary.json)
pins the input records. To reproduce the checks with the local archives,
run these commands from the repository root.

```bash
uv run --locked python runs/e3-persona-gaps-2026-12-22/intake.py --check-only
uv run --locked python runs/e3-persona-gaps-2026-12-22/reconcile.py --check-only
```
