# Resuming the first check

The [first recheck](e3_persona_refine_v2.md) stopped at 16:15 UTC on
28 December when a batch exceeded the live service's fault limit.
Twenty attempted games hit the referee CPU budget in that batch.
We found the stop during the next check at 03:25 UTC on 29 December.
The exact cause of the cluster is unknown. Keep the original limits.

Freeze the service logs, all 15 sealed blocks, and the original files
in the interrupted block before restarting. The first 9,371 starts all
have an attempt on disk. Recover the 361 signed games in the unfinished
block by native replay against the original schedule and inference
receipts. The remaining ten starts have no block signature. Nine ended
midgame and one already had a CPU fault receipt. Count all ten as
unverified and undecided. The unfinished block lost aggregate broker
counters. Report that gap and the time between services.

Start the remaining 17,629 games in their original order in a new
directory. Recheck the GPU and keep the exact policies, settings, seeds,
colors, rules and 27,000 total assignments. No player result is used
to resume or stop. No started game can be attempted twice. Retain the
same [selection rule](e3_persona_refit_v2.md). Use active match time for
seconds per game and charge the idle gap to the wall clock deadline.
