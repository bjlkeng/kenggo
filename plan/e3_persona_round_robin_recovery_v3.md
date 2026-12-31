# Restore standard execution for the remaining games

The [synchronous run](e3_persona_round_robin_recovery_v2.md) reached
50 starts at 05:26:52 UTC on 31 December. The first 40 games averaged
27 seconds each. Four end checks timed out and the existing live
fault guard stopped the run. Leave the referee limits and guard intact.

Preserve these 50 attempts. Check the 40 signed games by native replay.
Nine starts lack a receipt. One has a receipt but no worker signature.
Count all ten as undecided and unverified regardless of the unsigned
result. The three interruptions together account for 30 such starts.
No started game can be repeated.

Restore the original asynchronous CUDA setting. Run only the untouched
242 and 292 starts, in order in separate processes. Freeze both earlier
recovery programs and all interrupted evidence. Keep the original
deadlines, every scheduled assignment, the quality flags and the
comparison that excludes the entire interrupted round.
