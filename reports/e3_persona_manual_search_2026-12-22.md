# Additional KGS players found through the website

The manual search added **384 distinct candidate games** from 11 account
groups outside the original roster. The new ZIPs supplied 381 games. Matching
the players against previously saved ZIPs supplied three more. Together with
the [first collection](e3_persona_collection_2026-12-22.md), the two indexes
contain 4,141 distinct games.

## Where the games came from

I followed opponents listed in the KGS archives, starting with 11k and 12k.
I checked 21 additional accounts and chose months using historical ranks,
activity around the September cutoff and gaps in the saved archives.
The last visit checked July for one 9k account that still needed seven
earlier games. Fourteen July games passed the checks.

| Recorded rank of the account searched | Jan–Aug 2025 | Sep–Oct 2025 | Games |
| --- | ---: | ---: | ---: |
| 12k | 6 | 6 | 12 |
| 11k | 2 | 6 | 8 |
| 10k | 19 | 50 | 69 |
| 9k | 122 | 42 | 164 |
| 8k | 30 | 101 | 131 |
| Total | 179 | 205 | 384 |

Each game appears once at the searched player's recorded rank for that game.
The eligibility checks used ranked even 19×19 games, Japanese rules, 6.5 komi,
the established clock limits and full legal replay. The checks matched each
listing to its original SGF and excluded prior source IDs, file hashes and
move sequences. Protected final groups and dates stayed out of the selection.

## Histories that reached both targets

Three additional account groups already represented in training reached
40 earlier and 10 later games at one rank. The counts below include earlier
games from the existing corpus. They exclude games involving reserved
validation groups. The full candidate index flags 101 such games.

| Account | Earlier in corpus | Earlier added | Earlier total | Later added |
| --- | ---: | ---: | ---: | ---: |
| 8k | 26 | 29 | 55 | 100 |
| 9k A | 8 | 39 | 47 | 13 |
| 9k B | 18 | 25 | 43 | 14 |

These candidates are separate from the frozen roster. The first collection's
1,626 missing game sides and eight unfilled reserved account slots remain open.
The website supplied handles with no verified identity across dates. All
identity masks remain false. No training took place.

## Website use and local evidence

Two manual sessions on the [KGS archives](https://www.gokgs.com/archives.jsp)
covered 45 monthly listings and 29 ZIPs totaling 9,321,959 bytes. The sessions
lasted about 24 minutes combined. Page and download actions ran one at a time,
at least 12 seconds apart. This measures deliberate actions and excludes
browser requests for page assets.

The [game index](../runs/e3-persona-manual-2026-12-22/additional-games.jsonl)
points to each local ZIP, member, listing and hash. Its SHA-256 is
`ec2fbf35fd09afe7a5f767d50ab852e0de21f34944bf2f8bbf08b522ddfde4b4`.
The [coverage record](../runs/e3-persona-manual-2026-12-22/manual-coverage.json)
and [review page](../runs/e3-persona-manual-2026-12-22/review.html) are local.
