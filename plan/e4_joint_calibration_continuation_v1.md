# Finish the interrupted joint KengGo calibration

On 7 December 2026 the owner authorized playing the rest of the [joint calibration](e4_joint_calibration_v1.md). The RTX 3090 reported a misaligned address during the original screen. The historical records do not establish whether a second GPU job was active at the time. The [interrupted-run report](../reports/e4_joint_calibration_2026-12-06.md) remains the record of that first invocation.

## Games and decision

All 4,416 screening games were admitted before the interruption. The original records cover 1,675 started games. Fifteen unsigned results and four unfinished games stay unresolved. The continuation plays the 2,741 slots with no original attempt, using the same openings, ranks, player seeds, colors, move rules and block boundaries. The first continued block contains 73 games, followed by 29 blocks of 92. The eight completed technical games remain separate.

The owner saw the exploratory results on four complete opening pairs before requesting the continuation. Selection still uses the original eligibility tests, losses and tie breaks across the entire screen. Each of the eight methods is tested under the same two panels. The screen decision and its budget are written before admitting fresh confirmation openings and seeds. Confirmation includes both original controls and the eligible challenger with the smallest registered loss, if one qualifies.

The allowance still ends at 19:35 UTC on 9 December, with games ending at 13:35 UTC. Confirmation sizing uses the original screening clock, including the time the service was down, the retained methods’ share of measured worker time, the frozen 1.30 safety factor and the original pair-count grid. The six hours after the game cutoff are reserved for native replay, publication and review.

## Execution and records

The new service uses the frozen production checkout at `b828951514599b11496f89e60bb6d7c270149dfd`, its local checkpoint and its CUDA FP32 engines. A separate reviewed checkout supplies the continuation controller. Four workers share the single-position KengGo policy on the RTX 3090. Every local compute job and its descendants use logical CPUs 0–3 and 6–9.

The controller checks both run directories before dispatching a game. It checks the learned policy, Human SL and the neural scorer on a separate test position before dispatch. It holds a cooperative GPU lock and samples GPU compute processes once per minute. At block boundaries it waits for other compute jobs to release the GPU, within the original deadline.

Original artifacts stay in `runs/e4-joint-calibration-2026-12-06`. The continuation writes to `runs/e4-joint-calibration-2026-12-07-continuation`. The results combine the hash-pinned native verification of the first invocation with native replay of the second. All admitted games enter the denominators, including faulty, unsigned or unstarted slots. Combined costs include both service invocations and measured preparations and checks. New output versions preserve the earlier report, review page and snapshots.
