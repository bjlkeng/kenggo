# Calibrating 120 private KengGo opponents

For kenggo-kv3.2.7 we tested all ten personalities at each input from 12k
to 1k. Each faced raw KataGo Human SL, the earlier calibrated KengGo
without personalities and all nine peers at that input. We changed only
how often KengGo searches. The [joint output model](e3_joint_output_demo_2026-12-24.md)
and its player vectors stayed fixed. All games remain private and
unrated. Each profile represents a 40-game account history. We did
not verify who played under each username.

## What the fresh games showed

We used the [study plan](../plan/e3_persona_calibration_v1.md) to choose
settings once, then tested them on fresh games. The practical target was
a score of 40–60% against **each** reference, including the full range
of possible scores for undecided games.

| Measure on fresh games | Standard | Selected settings |
|---|---:|---:|
| Players inside both bands | 77 of 120 | 86 of 120 |
| Score against Human SL, all players | 51.4–52.4% | 49.4–50.3% |
| Score against earlier KengGo, all players | 53.5–54.9% | 51.4–52.8% |
| Mean error against Human SL, 30 changed players | 11.04 points | 5.42 points |
| Mean error against earlier KengGo, 30 changed players | 12.40 points | 8.06 points |
| Mean error across both, 30 changed players | 11.72 points | 6.74 points |

For each player and reference we measured the distance from 50% to
the **farther** end of its score range. We averaged these distances
equally. The reduction was **4.98 percentage points** (paired 95% interval
2.71 to 5.73 points). This met the planned two-point target with a
positive lower limit. No reference series exceeded the limits on
unverified or undecided games. The point estimate improved for 25 of
the 30 players and worsened for five. The [separate tally](../runs/e3-persona-calibration-2026-12-24/independent-check.log)
also resampled pairs 20,000 times with a different seed as a cross-check.

None of the 120 players had both 95% intervals fully inside 40–60%.
For 34 players even the observed ranges missed the target. The intervals
apply to one checkpoint and specific engines. We did not correct for the number of players. The
scores cannot establish a human rank. For example, at 3k the selected
players scored 42.9–44.4% against Human SL and 50.8–52.8% against
KengGo. Matching one reference can still leave a gap against the other.
At 6k and 5k, one fewer player per level met both targets.

## Try the players

1. Open the private site on Tailscale HTTPS port 8446. Under **Opponent
   personality** choose a name in place of **Random**. Open **Style
   details** before or during a game. Names are fictional and preserve
   the earlier A–J initials. Random chooses one of the ten at game start.
   Default keeps the joint network with no player adjustment.
2. Compare Hana and Juno at 6k. Before search, Hana places 98.9% of
   Black’s opening probability on the four 4–4 points. Juno puts 73.2%
   on the 3–4 points. In the first 60 moves, Juno played on lines 1–3 on 56.5%
   of eligible turns, compared with Hana’s 49.5%. On moves 21–180, Juno made contact
   on 66.7% of plays and Hana on 63.0%. A single game can play out differently.
3. Select Ada at 12k. Use **Advanced → Search → Player trial** to try
   the new 3% search rate. Standard uses 10%. Only the 30 changed
   players offer a trial. Standard stays the default because the
   improvement varies by player and this is one exploratory study.
   Changing the player or level resets the trial. A saved game keeps
   its exact mix and player key. SGF export includes both.
4. In the [local review](../runs/e3-persona-calibration-2026-12-24/release/review.html)
   choose a rank and player to see the two reference scores, color
   splits, separate peer matchups and uncertainty. Compare the initial
   screen and the fresh check separately. The learning curves come from
   the [previous experiment](e3_persona_input_2026-12-23.md). There was
   no training in this study.

The cards combine model opening probabilities with measured play from
96 to 98 verified Standard games per player in the first round. Passes
and referee cleanup are excluded. We compare each move rate with the mean of the other nine
players at that input. The text highlights the largest difference in
each of two groups, line height and contact or switching, when the gap
reaches two percentage points. This threshold is descriptive.

## Match accounting

| Stage | Games | Decided | Cleanup unresolved | Recurrence | Incomplete audit |
|---|---:|---:|---:|---:|---:|
| Initial screen | 10,680 | 10,524 | 127 | 12 | 17 |
| Fresh games at selected settings | 27,360 | 27,018 | 272 | 25 | 45 |
| Matched Standard controls | 5,760 | 5,714 | 36 | 2 | 8 |
| Total | 43,800 | 43,256 | 435 | 39 | 70 |

* The screen used 40 games per reference and two per peer for each
  player. The [selection](../runs/e3-persona-calibration-2026-12-24/matches/selection.json)
  lowered search for 29 players, raised it for one and kept 90 settings.
  The sampling probability stayed fixed. Peer outcomes had no role in
  choosing settings.
* The fresh check used 96 games per reference and eight per peer per
  player. There were 540 distinct peer pairings. We counted each game
  once and scored both participants. The changed players also used
  Standard against both references with the same seeds and colors.
  Unchanged players reuse one result for both columns. A peer row
  describes the whole lineup at that stage. Eight games give little
  evidence about any one pairing.
* All games started empty on 19×19 with 6.5 komi. We swapped colors
  within each pair. Both KengGo models used the mover’s rank, unknown
  opponent rank and masked clocks. Search looked one move ahead with a
  separate KataGo lead evaluator. Human SL sampled its raw policy.
  The browser uses its own randomness and manual counting.
* We checked each game through the E4 replay path. Incomplete pass
  audits have verified prefixes only. The 544 undecided games include
  298 exhausted cleanup budgets and 137 cleanup winner disagreements.
  We counted every undecided game as a loss for the lower endpoint and
  a win for the upper endpoint. A draw scores half. Intervals resample
  full color pairs 10,000 times per fixed matchup, using the same draws
  for matched settings and the planned fallback for constant endpoints.

The [scores](../runs/e3-persona-calibration-2026-12-24/release/scores.csv)
give both colors and raw counts. In the [game ledger](../runs/e3-persona-calibration-2026-12-24/release/games.csv)
the result belongs to the indicated color. Game paths are relative
to the ledger. The 70 incomplete audits remain marked unverified.

## Resources and checks

The [match service](../runs/e3-persona-calibration-2026-12-24/matches-end.service)
ran from 24 December 19:19:53 UTC through 27 December 05:33:57 UTC,
58 hours 14 minutes and about 535 CPU hours. Affinity was CPUs 0–9,
with one RTX 3090 running FP32 inference. Both stages matched 138 saved
policy outputs within 0.000010. The service checked and replayed 74
blocks. The first timing probe stopped before play because its startup
record lacked the process identity. The corrected 60-game probe took
292.4 seconds with one recurrence. Neither probe contributed scores.
The owner’s 72-hour window started 24 December at 19:07 UTC.

Ubuntu updated the NVIDIA libraries while the running driver stayed at
595.99.02. Match play continued in the existing process. For new GPU
checks we extracted the matching libraries locally from the signed
Ubuntu archive snapshot of 1 November 2026. No system packages were
changed by this task and no reboot was needed for the checks.

The [Python suite](../runs/e3-persona-calibration-2026-12-24/check-release/suite-komi.log)
ran 1,237 tests with three CUDA skips. All 36 personality tests passed
[in CUDA](../runs/e3-persona-calibration-2026-12-24/check-release/cuda-fixture.log).
The synthetic gradient test initially hit the previous study’s deadline.
We fixed its clock inside that test only. The actual deadlines stayed fixed.
The final focused checks covered scheduling, scoring, paired intervals
and card generation. TypeScript, 48 Node tests, six browser packaging
tests, 38 browser SGF replays and both earlier game builds passed.
The [second build](../runs/e3-persona-calibration-2026-12-24/repeated.log)
gave the same publication hashes.

The [live check](../runs/e3-persona-calibration-2026-12-24/check-release/live-trial.log)
matched all 150 GPU fixtures and confirmed trial play, reset, reload and
SGF export. The [card check](../runs/e3-persona-calibration-2026-12-24/check-release/cards.log)
covered all 120 cards at 320 pixels. An [older save](../runs/e3-persona-calibration-2026-12-24/check-release/old-save.log)
resumed offline with the original moves and profile. The private site
keeps the existing Random option and loading screen. Its [four files](../runs/e3-persona-calibration-2026-12-24/check-release/https.log)
match the local build. The service still listens on 127.0.0.1 port 8034.
Tailscale routing stayed unchanged with no Funnel. Only the game and
its display data are served. The detailed report and SGFs stay local.

## Rebuild the evidence

The [manifest](../manifests/e3_persona_calibration_v1.json) pins the inputs,
completed stages and output files. Keep the local run directories and
the browser build dependencies. The play scripts are time-limited and
the rebuild uses only saved games. The archived source under the run’s
`source/` folder matches the current match files except for one removed
blank line at the end of `persona_match_gpu.py`. The reader checks the
original bytes against the frozen hashes. The environment variable below
selects the earlier ten-core placement used to verify worker records.

```bash
export PYTHONPATH="$PWD:$PWD/tools"
export KENGGO_MATCH_STUDY=e4-step-tune-2026-12-21
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0-9 .venv/bin/python -B -m tools.persona_match_report \
  runs/e3-persona-calibration-2026-12-24/check-again
```

Use a fresh output directory. Compare the resulting hashes with the
[publication record](../runs/e3-persona-calibration-2026-12-24/release/manifest.json).
The local review and raw game evidence stay outside Git.
