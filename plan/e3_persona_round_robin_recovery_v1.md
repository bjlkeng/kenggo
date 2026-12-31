# Recover the interrupted round

The [same-level study](e3_persona_round_robin_v1.md) stopped at 00:17:46 UTC
on 31 December during round six. CUDA reported an illegal memory access.
The call that reported the error may have run after the cause. Keep
the same model, budget and rules. A new process passed the GPU checks
and began the untouched rounds seven and eight.

The first 510 assignments in round six have attempt records. Freeze
the interrupted files and logs. Recover the 500 signed records by
offline native replay against the original inputs. The incomplete
block lost its aggregate dispatch counters. Ten games have no final
receipt. Count them as unverified and undecided even if partial move
records exist. Include them in the score ranges and fault screens.
Never replay an attempted game for a new result.

Run the remaining 1,074 assignments once in their original order with
the same seeds and colors in a separate directory. Check the GPU again.
Reject any duplicate assignment or missing attempt. Charge all time
to the original one-day limit. Use all eight rounds if all 12,672
assignments have starts. As for other faults, count only verified
games for behavior. Also repeat the primary comparison without any
games from round six to check sensitivity to the interruption.
